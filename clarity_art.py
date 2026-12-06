"""
Clarity Art for ComfyUI
Universal Paired Sampler & Native-Calibrated Spectral Scheduler

Components:
  - Registered into standard KSampler / KSamplerAdvanced / KSamplerSelect / BasicScheduler:
      * Sampler:   clarity_art
      * Scheduler: clarity_art
  - Optional Custom Sampling nodes (for SamplerCustomAdvanced):
      * Clarity Art Sampler   (ClarityArtSampler)
      * Clarity Art Scheduler (ClarityArtScheduler)
"""

from __future__ import annotations

import math
from typing import Any

import torch
from tqdm.auto import trange

import comfy.k_diffusion.sampling as k_diffusion_sampling
import comfy.model_sampling
import comfy.samplers


# ============================================================================
# 1. COMFYUI MODEL & ARCHITECTURE INSPECTION
# ============================================================================

def _extract_model_sampling(obj: Any) -> Any:
    """Extracts ComfyUI's model_sampling object from ModelPatcher, CFGGuider, KSamplerX0Inpaint, or direct instance."""
    if obj is None:
        return None

    ms_types = (
        comfy.model_sampling.CONST,
        comfy.model_sampling.EPS,
        comfy.model_sampling.V_PREDICTION,
        comfy.model_sampling.V_PREDICTION_DDPM,
        comfy.model_sampling.EDM,
        comfy.model_sampling.COSMOS_RFLOW,
        comfy.model_sampling.ModelSamplingDiscrete,
        comfy.model_sampling.ModelSamplingContinuousEDM,
        comfy.model_sampling.ModelSamplingDiscreteFlow,
        comfy.model_sampling.ModelSamplingFlux,
    )
    if isinstance(obj, ms_types):
        return obj

    if hasattr(obj, "get_model_object") and callable(obj.get_model_object):
        try:
            ms = obj.get_model_object("model_sampling")
            if ms is not None:
                return ms
        except Exception:
            pass

    seen: set[int] = set()
    curr = obj
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))

        patcher = getattr(curr, "model_patcher", None)
        if patcher is not None and hasattr(patcher, "get_model_object"):
            try:
                ms = patcher.get_model_object("model_sampling")
                if ms is not None:
                    return ms
            except Exception:
                pass

        ms = getattr(curr, "model_sampling", None)
        if ms is not None:
            return ms

        curr = getattr(curr, "inner_model", None) or getattr(curr, "model", None)

    return None


def _is_const_flow(model_sampling: Any, sigma_max: float | None = None) -> bool:
    """
    Accurately distinguishes Flow Matching / Rectified Flow (CONST, sigma in [0, 1])
    from Classic Diffusion (EPS / V-Pred / EDM, e.g. SDXL / SD 1.5), even on low-denoise img2img.
    """
    if model_sampling is not None:
        return isinstance(model_sampling, comfy.model_sampling.CONST)

    if sigma_max is not None:
        val = float(sigma_max)
        if val > 1.5:
            return False
        if val <= 1.05:
            return True

    return True


def _is_pdd_grid_model(model_sampling: Any) -> bool:
    """Returns True for piecewise-distilled discrete-grid models (e.g. MiniMax-H3-Image PDD)."""
    return (
        model_sampling is not None
        and (hasattr(model_sampling, "grid") or hasattr(model_sampling, "_grid"))
        and callable(getattr(model_sampling, "sigma", None))
    )


def _is_flow_map_model(model: Any) -> bool:
    """Returns True when the underlying DiT exposes a distilled target-time flow_map head."""
    candidates: list[Any] = []
    seen: set[int] = set()

    def _push(obj: Any) -> None:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            candidates.append(obj)

    _push(model)
    if model is not None:
        _push(getattr(model, "model", None))
        _push(getattr(model, "inner_model", None))
        mp = getattr(model, "model_patcher", None)
        _push(mp)
        if mp is not None:
            _push(getattr(mp, "model", None))
        inner = getattr(model, "inner_model", None)
        if inner is not None:
            _push(getattr(inner, "inner_model", None))
            _push(getattr(inner, "model_patcher", None))
            _push(getattr(inner, "diffusion_model", None))
            inner2 = getattr(inner, "inner_model", None)
            if inner2 is not None:
                _push(getattr(inner2, "diffusion_model", None))

    for holder in candidates:
        if bool(getattr(holder, "flow_map", False)):
            return True
        dm = getattr(holder, "diffusion_model", None)
        if dm is not None and bool(getattr(dm, "flow_map", False)):
            return True
    return False


def _infer_shift_from_sigmas(model_sampling: Any) -> float | None:
    """
    Recovers the linear Mobius shift s from a precomputed sigma table via the midpoint identity:
      sigma(t) = s * t / (1 + (s - 1) * t)  =>  s = sigma * (1 - t) / (t * (1 - sigma))
    """
    if model_sampling is None:
        return None
    sigmas = getattr(model_sampling, "sigmas", None)
    if not isinstance(sigmas, torch.Tensor) or len(sigmas) < 4:
        return None

    if float(sigmas[0].item()) <= float(sigmas[-1].item()):
        i = len(sigmas) // 2 - 1
        t = (i + 1) / len(sigmas)
        s = float(sigmas[i].item())
    else:
        i = len(sigmas) // 2
        t = 1.0 - (i / max(1, len(sigmas) - 1))
        s = float(sigmas[i].item())

    if 0.0 < s < 1.0 and 0.0 < t < 1.0:
        alpha = s * (1.0 - t) / (t * (1.0 - s))
        if math.isfinite(alpha) and alpha >= 0.5:
            return float(alpha)
    return None


# ============================================================================
# 2. NATIVE-CALIBRATED SHIFT RESOLVER
# ============================================================================

def _compute_empirical_flux2_mu(width: int, height: int, num_steps: int) -> float:
    """Empirical log-SNR shift mu for FLUX.2 / Klein architectures."""
    seq_len = max(64.0, (width * height) / 256.0)
    if seq_len > 4300:
        return float(0.00016927 * seq_len + 0.45666666)
    m_200 = 0.00016927 * seq_len + 0.45666666
    m_10 = 8.73809524e-05 * seq_len + 1.89833333
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def _compute_qwen21_shift(width: int, height: int) -> float:
    """Dynamic resolution shift for Qwen-Image 2.1."""
    seq_len = max(256.0, (width * height) / 256.0)
    mu = 0.5 + (0.9 - 0.5) * (seq_len - 256.0) / (8192.0 - 256.0)
    mu = max(0.35, min(1.85, mu))
    return float(math.exp(mu))


def _compute_fibo2_shift(width: int, height: int) -> float:
    """Dynamic resolution shift for FIBO 2 (16x spatial tokenization)."""
    tokens = max(1, (int(height) // 16) * (int(width) // 16))
    m = (1.15 - 0.5) / (4096.0 - 256.0)
    mu = max(0.25, tokens * m + 0.5 - m * 256.0)
    return float(math.exp(mu))


def _resolve_base_model_name(model: Any) -> str:
    """Extracts lowercase BaseModel class name across ModelPatcher, CFGGuider, and inner wrappers."""
    if model is None:
        return ""
    for candidate in (
        getattr(getattr(model, "model_patcher", None), "model", None),
        getattr(model, "model", None),
        getattr(getattr(model, "inner_model", None), "inner_model", None),
        getattr(model, "inner_model", None),
        model,
    ):
        if candidate is not None:
            name = type(candidate).__name__.lower()
            if name not in ("_m", "cfg_guider", "cfgguider", "modelpatcher", "ksamplerx0inpaint"):
                return name
    base = getattr(model, "model", model)
    return type(base).__name__.lower()


def _detect_optimal_shift(
    model_sampling: Any,
    *,
    steps: int = 20,
    width: int = 1024,
    height: int = 1024,
    shift_mode: str = "auto",
    shift_override: float = 0.0,
    model: Any = None,
) -> float:
    """
    Resolves the linear Mobius shift factor s for Flow Matching models in ComfyUI:
      - Respects manual override when shift_mode == "manual" (and shift_override > 0)
      - Respects ModelSamplingFlux / ModelSamplingSD3 / ModelSamplingAuraFlow patches automatically
      - Supports dynamic resolution shifts for FIBO 2, Qwen 2.1, and FLUX.2 / Klein
      - Reads exact native shift directly from ModelSamplingFlux (exp(mu)) and ModelSamplingDiscreteFlow (shift)
    """
    if shift_mode == "manual" and shift_override > 0.0:
        return float(max(0.5, shift_override))

    if shift_mode == "flux2_dynamic":
        mu = _compute_empirical_flux2_mu(width, height, steps)
        return float(min(32.0, math.exp(max(0.1, mu))))

    if shift_mode == "qwen21_dynamic":
        return _compute_qwen21_shift(width, height)

    if shift_mode == "auto" and model is not None:
        cls_name = _resolve_base_model_name(model)

        if cls_name == "qwenimage21" and isinstance(model_sampling, comfy.model_sampling.ModelSamplingFlux):
            cur_mu = float(getattr(model_sampling, "shift", 0.69))
            if abs(cur_mu - 0.69) < 1e-4:
                return _compute_qwen21_shift(width, height)

        if cls_name == "flux2" and isinstance(model_sampling, comfy.model_sampling.ModelSamplingFlux):
            cur_mu = float(getattr(model_sampling, "shift", 2.02))
            if abs(cur_mu - 2.02) < 1e-4:
                mu = _compute_empirical_flux2_mu(width, height, steps)
                return float(min(32.0, math.exp(max(0.1, mu))))

        if "fibo2" in cls_name:
            if isinstance(model_sampling, comfy.model_sampling.ModelSamplingFlux):
                cur_mu = float(getattr(model_sampling, "shift", 1.15))
                if abs(cur_mu - 1.15) > 1e-4:
                    return float(max(0.5, math.exp(cur_mu)))
            return _compute_fibo2_shift(width, height)

    if model_sampling is not None:
        if isinstance(model_sampling, comfy.model_sampling.ModelSamplingFlux):
            mu = float(getattr(model_sampling, "shift", 1.15))
            return float(max(0.5, math.exp(mu)))

        if isinstance(model_sampling, comfy.model_sampling.ModelSamplingDiscreteFlow):
            val = float(getattr(model_sampling, "shift", 1.0))
            return float(max(0.5, val))

        if hasattr(model_sampling, "shift") and model_sampling.shift is not None:
            val = float(model_sampling.shift)
            if val >= 0.5:
                return val

    inferred = _infer_shift_from_sigmas(model_sampling)
    if inferred is not None:
        return float(max(0.5, inferred))

    return 3.158193


# ============================================================================
# 3. CLARITY ART SCHEDULER (FLOW S-DETAIL + CLASSIC BETA-KARRAS)
# ============================================================================

def clarity_art_scheduler(
    model_sampling: Any,
    steps: int,
    *,
    detail_curve: float = 0.25,
    shift_mode: str = "auto",
    shift_override: float = 0.0,
    width: int = 1024,
    height: int = 1024,
    model: Any = None,
    sigma_min: float | None = None,
    sigma_max: float | None = None,
    rho: float = 7.0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Clarity Art Scheduler for ComfyUI:
      - Strictly monotonic float64 -> float32 grid of length (steps + 1), ending at 0.0.
      - Reads each model's native shift (ModelSamplingFlux / ModelSamplingDiscreteFlow / patches).
      - Preserves piecewise-distilled grids (e.g. MiniMax-H3-Image PDD).
      - Applies a gentle analytical S-detail curve across all step counts, smoothly softening
        the terminal cliff on both low/mid-shift and high-shift checkpoints (FLUX.3 shift=16).
      - Uses a smooth Beta-Karras schedule for classic diffusion models (SDXL / SD 1.5 / V-Pred / EDM).
    """
    steps = max(1, int(steps))
    ms = _extract_model_sampling(model_sampling)
    is_flow = _is_const_flow(ms, sigma_max=sigma_max)

    if is_flow:
        if _is_pdd_grid_model(ms):
            mult = float(getattr(ms, "multiplier", 1000.0))
            ts = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device=device)[:-1] * mult
            sigs = ms.sigma(ts).to(device=device, dtype=torch.float32)
            return torch.cat([sigs, torch.zeros(1, dtype=torch.float32, device=device)])

        if steps == 1:
            sigmas = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)
        else:
            u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64, device=device)
            shift = _detect_optimal_shift(
                ms,
                steps=steps,
                width=width,
                height=height,
                shift_mode=shift_mode,
                shift_override=shift_override,
                model=model,
            )

            c_base = 0.16 if shift < 10.0 else 0.30
            c_tail = c_base * (max(0.0, min(0.50, float(detail_curve))) / 0.25)
            if c_tail > 0.0:
                u = u + c_tail * (u ** 2) * (1.0 - u)
                u[0] = 0.0
                u[-1] = 1.0

            raw_sigma = 1.0 - u
            sigmas = (shift * raw_sigma) / (1.0 + (shift - 1.0) * raw_sigma)
            sigmas[0] = 1.0
            sigmas[-1] = 0.0

        m_smin, m_smax = 0.0, 1.0
        tbl = getattr(ms, "sigmas", None) if ms is not None else None
        if isinstance(tbl, torch.Tensor) and len(tbl) >= 2:
            m_smin = float(min(tbl[0].item(), tbl[-1].item()))
            m_smax = float(max(tbl[0].item(), tbl[-1].item()))

        s_hi = 1.0
        if sigma_max is not None and abs(float(sigma_max) - m_smax) > 1e-4 and 0.05 < float(sigma_max) < 0.999:
            s_hi = float(sigma_max)

        s_lo = 0.0
        if sigma_min is not None and abs(float(sigma_min) - m_smin) > 1e-4 and 0.001 < float(sigma_min) < s_hi - 1e-3:
            s_lo = float(sigma_min)

        if s_hi < 0.999 or s_lo > 0.0:
            active = sigmas[:-1]
            if len(active) > 1:
                a_min = float(active[-1].item())
                a_max = float(active[0].item())
                span = max(a_max - a_min, 1e-6)
                normed = (active - a_min) / span
                rescaled = s_lo + normed * (s_hi - s_lo)
                sigmas = torch.cat([rescaled, torch.zeros(1, dtype=torch.float64, device=device)])
            else:
                sigmas[0] = s_hi

        return sigmas.to(torch.float32)

    # Classic Diffusion (SDXL / SD 1.5 / V-Pred / EDM)
    s_max = 14.6146
    s_min = 0.0292

    if ms is not None:
        if hasattr(ms, "sigma_max") and ms.sigma_max is not None:
            s_max = float(ms.sigma_max)
        if hasattr(ms, "sigma_min") and ms.sigma_min is not None:
            s_min = max(1e-4, float(ms.sigma_min))

    if sigma_max is not None and float(sigma_max) > 0.0:
        s_max = float(sigma_max)
    if sigma_min is not None and float(sigma_min) > 0.0:
        s_min = float(sigma_min)
    if s_min >= s_max:
        s_min = max(1e-4, s_max * 0.01)

    if steps == 1:
        return torch.tensor([s_max, 0.0], dtype=torch.float32, device=device)

    t = torch.linspace(0.0, 1.0, steps, dtype=torch.float64, device=device)
    alpha_b, beta_b = 1.08, 1.02
    tc = t.clamp(1e-8, 1.0 - 1e-8)
    pow_a = tc.pow(alpha_b)
    tw = pow_a / (pow_a + (1.0 - tc).pow(beta_b))
    tw[0], tw[-1] = 0.0, 1.0

    rho_val = max(2.0, min(12.0, float(rho or 7.0)))
    s_max_inv = s_max ** (1.0 / rho_val)
    s_min_inv = s_min ** (1.0 / rho_val)
    sigmas = (s_max_inv + tw * (s_min_inv - s_max_inv)) ** rho_val

    return torch.cat([sigmas.to(torch.float32), torch.zeros(1, dtype=torch.float32, device=device)])


# ============================================================================
# 4. CLARITY ART SOLVER (TAPERED ANCESTRAL RF + CLASSIC DPM++ 2M SDE)
# ============================================================================

def _cosine_directional_gate(
    v_cur: torch.Tensor,
    v_prev: torch.Tensor,
    threshold: float = 0.85,
) -> torch.Tensor:
    """
    Per-sample cosine similarity gate in [0.0, 1.0].
    Suppresses 2nd-order correction when consecutive denoised predictions diverge.
    Works for 3D, 4D image, and 5D video latents.
    """
    b = v_cur.shape[0]
    vc = v_cur.reshape(b, -1).to(torch.float32)
    vp = v_prev.reshape(b, -1).to(torch.float32)

    dot = (vc * vp).sum(dim=-1)
    norm = vc.norm(dim=-1).clamp_min(1e-6) * vp.norm(dim=-1).clamp_min(1e-6)
    cos_sim = torch.nan_to_num(dot / norm, nan=1.0).clamp(-1.0, 1.0)

    denom = max(1.0 - threshold, 1e-6)
    gate = ((cos_sim - threshold) / denom).clamp(0.0, 1.0)
    view_shape = [b] + [1] * (v_cur.ndim - 1)
    return gate.to(torch.float32).view(*view_shape)


def _rms_clamp_delta(delta: torch.Tensor, max_rms_mult: float = 2.2) -> torch.Tensor:
    """Clamps difference vectors relative to their per-sample RMS magnitude in float32."""
    b = delta.shape[0]
    flat = delta.reshape(b, -1).to(torch.float32)
    rms = torch.sqrt(torch.mean(flat * flat, dim=-1, keepdim=True) + 1e-8)
    view_shape = [b] + [1] * (delta.ndim - 1)
    limit = (rms * max_rms_mult).to(delta.dtype).view(*view_shape)
    return torch.clamp(delta, -limit, limit)


def _smoothstep_taper(val: float, threshold: float) -> float:
    """Cubic Hermite taper: 1.0 above threshold, smoothly converging to 0.0 as val -> 0."""
    if threshold <= 1e-6 or val >= threshold:
        return 1.0
    if val <= 0.0:
        return 0.0
    u = val / threshold
    return u * u * (3.0 - 2.0 * u)


def _flow_half_log_snr(sigma: float) -> float:
    """Exact half-log-SNR lambda = log((1 - sigma) / sigma) for Rectified Flow."""
    s = max(1e-5, min(1.0 - 1e-5, sigma))
    return math.log((1.0 - s) / s)


def _sample_independent_noise(
    x_ref: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
    noise_sampler: Any,
    seed: int | None,
    step_idx: int,
) -> torch.Tensor:
    """
    Phase-decoupled, seed-reproducible exact i.i.d. N(0, I) Gaussian noise in float32:
      Draws two independent samples z1, z2 and forms 0.6*z1 - 0.8*z2 (exact unit variance
      since 0.6^2 + (-0.8)^2 == 1.0), preserving pure white-noise spectral fidelity.
    """
    if noise_sampler is not None:
        try:
            z1 = noise_sampler(sigma, sigma_next)
            z2 = noise_sampler(sigma, sigma_next)
            if (
                isinstance(z1, torch.Tensor)
                and isinstance(z2, torch.Tensor)
                and z1.shape == x_ref.shape
                and z2.shape == x_ref.shape
            ):
                return (
                    0.6 * z1.to(device=x_ref.device, dtype=torch.float32)
                    - 0.8 * z2.to(device=x_ref.device, dtype=torch.float32)
                )
        except Exception:
            pass

    gen1 = None
    gen2 = None
    if seed is not None:
        gen1 = torch.Generator(device=x_ref.device)
        gen1.manual_seed(int(seed) + 1009 + 2 * step_idx)
        gen2 = torch.Generator(device=x_ref.device)
        gen2.manual_seed(int(seed) + 1009 + 2 * step_idx + 1)

    z1 = torch.randn(x_ref.shape, device=x_ref.device, dtype=torch.float32, generator=gen1)
    z2 = torch.randn(x_ref.shape, device=x_ref.device, dtype=torch.float32, generator=gen2)
    return 0.6 * z1 - 0.8 * z2


def _resolve_second_order_flag(second_order: bool | str, num_steps: int) -> bool:
    if isinstance(second_order, str):
        mode = second_order.strip().lower()
        return mode in ("always", "force", "on")
    return False


@torch.no_grad()
def sample_clarity_art(
    model,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: dict | None = None,
    callback: Any = None,
    disable: bool | None = None,
    eta: float | None = 1.0,
    s_noise: float | None = 1.0,
    noise_sampler: Any = None,
    eta_taper_sigma: float = 0.35,
    second_order: bool | str = "auto (16+ steps)",
    segment_handoff: float = 0.50,
    **kwargs,
) -> torch.Tensor:
    """
    Clarity Art Universal Sampler for ComfyUI:
      - Float32 internal latent accumulation for high-shift stability and crisp high-res detail.
      - Phase-decoupled i.i.d. N(0, I) stochastic stream with exact seed reproducibility.
      - Flow Matching: shift-invariant unshifted-time smoothstep taper supporting FLUX.3 (shift=16),
        distilled flow_map checkpoints, PDD grids, and safe intermediate stage boundaries.
      - Classic Diffusion (SDXL / SD 1.5 / V-Pred / EDM): cosine-gated float32 DPM++ 2M SDE.
    """
    extra_args = {} if extra_args is None else extra_args
    sigmas = sigmas.to(device=x.device, dtype=torch.float32)
    s_in = x.new_ones([x.shape[0]], dtype=torch.float32)
    num_steps = len(sigmas) - 1

    if num_steps <= 0:
        return x

    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)

    seed = extra_args.get("seed", None)
    if noise_sampler is None:
        noise_sampler = k_diffusion_sampling.default_noise_sampler(x, seed=seed)

    model_sampling = _extract_model_sampling(model)
    is_flow = _is_const_flow(model_sampling, sigma_max=float(sigmas[0].item()))
    is_pdd_grid = _is_pdd_grid_model(model_sampling)
    is_flow_map = _is_flow_map_model(model)

    eta_base = 1.0 if eta is None else max(0.0, min(1.0, float(eta)))
    noise_scale = float(getattr(model_sampling, "noise_scale", 1.0)) if model_sampling is not None else 1.0
    s_noise_val = (1.0 if s_noise is None else float(s_noise)) * noise_scale

    taper_sigma = max(0.0, min(0.60, float(eta_taper_sigma)))
    segment_handoff_mult = max(0.0, min(1.0, float(segment_handoff)))

    # Phase-decouple the initial stochastic draw while keeping pure white-noise stats
    if eta_base > 1e-6 and s_noise_val != 0.0 and not is_pdd_grid and noise_sampler is not None:
        try:
            _ = noise_sampler(sigmas[0], sigmas[1])
        except Exception:
            pass

    if is_flow:
        # ====================================================================
        # RECTIFIED FLOW / FLOW MATCHING INTEGRATOR (Float32 Accumulator)
        # ====================================================================
        shift = _detect_optimal_shift(model_sampling, steps=num_steps, model=model)
        allow_2m = _resolve_second_order_flag(second_order, num_steps) and (not is_pdd_grid) and (not is_flow_map)
        t_thresh = 0.14 * (taper_sigma / 0.35)

        old_denoised: torch.Tensor | None = None
        h_last: float | None = None

        for i in trange(num_steps, disable=disable):
            s_cur = float(sigmas[i].item())
            s_next = float(sigmas[i + 1].item())

            x_model_in = x_f32.to(orig_dtype)
            denoised_raw = model(x_model_in, sigmas[i] * s_in, **extra_args)
            denoised = torch.nan_to_num(denoised_raw.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

            if callback is not None:
                callback({
                    "x": x_model_in,
                    "i": i,
                    "sigma": sigmas[i],
                    "sigma_hat": sigmas[i],
                    "denoised": denoised.to(orig_dtype),
                })

            if s_next <= 1e-6:
                x_f32 = denoised
                break

            if abs(s_cur - s_next) <= 1e-7:
                continue

            s_cur_c = max(s_cur, 1e-5)
            t_next = s_next / max(shift - (shift - 1.0) * s_next, 1e-8)

            is_segment_handoff = (i == num_steps - 1) and (s_next > 1e-6)
            eta_step = 0.0 if is_pdd_grid else (eta_base * _smoothstep_taper(t_next, t_thresh))
            if is_flow_map:
                eta_step *= 0.25
            if is_segment_handoff:
                eta_step *= segment_handoff_mult

            if eta_step <= 1e-6:
                eta_step = 0.0
                sigma_down = s_next
            else:
                sigma_down = s_next * (1.0 + (s_next / s_cur_c - 1.0) * eta_step)
                sigma_down = max(0.0, min(s_next, sigma_down))

            h_cur: float | None = None
            if allow_2m and 1e-4 < s_cur_c < 1.0 - 1e-4 and 1e-4 < sigma_down < 1.0 - 1e-4:
                h_cur = _flow_half_log_snr(sigma_down) - _flow_half_log_snr(s_cur_c)

            d_eff = denoised
            if (
                allow_2m
                and i > 0
                and old_denoised is not None
                and old_denoised.shape == denoised.shape
                and h_cur is not None
                and h_last is not None
                and abs(h_cur) > 1e-4
                and abs(h_last) > 1e-4
                and s_cur_c <= 0.94
                and s_next >= 0.02
            ):
                r_h = max(0.35, min(3.0, h_last / h_cur))
                stoch_damp = 1.0 - 0.65 * eta_step
                w_2m = min(0.30, 0.5 / r_h) * stoch_damp
                if w_2m > 1e-3:
                    gate = _cosine_directional_gate(denoised, old_denoised, threshold=0.90)
                    diff = _rms_clamp_delta(denoised - old_denoised, max_rms_mult=1.8)
                    d_eff = denoised + (w_2m * gate) * diff

            r_step = sigma_down / s_cur_c
            x_f32 = r_step * x_f32 + (1.0 - r_step) * d_eff

            if eta_step > 0.0:
                alpha_next = 1.0 - s_next
                alpha_down = max(1.0 - sigma_down, 1e-6)
                renoise_sq = s_next ** 2 - (sigma_down ** 2) * (alpha_next ** 2) / (alpha_down ** 2)
                renoise = math.sqrt(max(0.0, renoise_sq))
                x_f32 = (alpha_next / alpha_down) * x_f32
                if renoise > 0.0 and s_noise_val != 0.0:
                    noise = _sample_independent_noise(x_f32, sigmas[i], sigmas[i + 1], noise_sampler, seed, i)
                    x_f32 = x_f32 + noise * (s_noise_val * renoise)

            x_f32 = torch.nan_to_num(x_f32, nan=0.0, posinf=0.0, neginf=0.0)

            old_denoised = denoised
            h_last = h_cur

        return x_f32.to(orig_dtype)

    # ====================================================================
    # CLASSIC DIFFUSION INTEGRATOR (SDXL / SD 1.5 - Float32 DPM++ 2M SDE)
    # ====================================================================
    old_denoised = None
    h_last = None
    classic_taper_sigma = taper_sigma * 2.0

    for i in trange(num_steps, disable=disable):
        s_cur = float(sigmas[i].item())
        s_next = float(sigmas[i + 1].item())

        x_model_in = x_f32.to(orig_dtype)
        denoised_raw = model(x_model_in, sigmas[i] * s_in, **extra_args)
        denoised = torch.nan_to_num(denoised_raw.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)

        if callback is not None:
            callback({
                "x": x_model_in,
                "i": i,
                "sigma": sigmas[i],
                "sigma_hat": sigmas[i],
                "denoised": denoised.to(orig_dtype),
            })

        if s_next <= 1e-6:
            x_f32 = denoised
            break

        if abs(s_cur - s_next) <= 1e-7:
            continue

        s_cur_c = max(s_cur, 1e-6)
        lambda_cur = -math.log(s_cur_c)
        lambda_next = -math.log(max(s_next, 1e-6))
        h = lambda_next - lambda_cur

        if abs(h) <= 1e-6:
            continue

        is_segment_handoff = (i == num_steps - 1) and (s_next > 1e-6)
        eta_step = 0.0 if is_pdd_grid else (eta_base * _smoothstep_taper(s_next, classic_taper_sigma))
        if is_segment_handoff:
            eta_step *= segment_handoff_mult
        if eta_step <= 1e-6:
            eta_step = 0.0

        if (
            old_denoised is None
            or h_last is None
            or abs(h_last) <= 1e-6
            or old_denoised.shape != denoised.shape
            or i == 0
        ):
            d_eff = denoised
        else:
            r = max(0.25, min(4.0, h_last / h))
            diff = _rms_clamp_delta(denoised - old_denoised, max_rms_mult=2.2)
            gate = _cosine_directional_gate(denoised, old_denoised, threshold=0.85)
            d_eff = denoised + (gate / (2.0 * r)) * diff

        h_eta = h * (eta_step + 1.0)
        x_f32 = (s_next / s_cur_c) * math.exp(-h * eta_step) * x_f32 - math.expm1(-h_eta) * d_eff

        if eta_step > 0.0 and s_noise_val != 0.0:
            noise_std = s_next * math.sqrt(max(0.0, -math.expm1(-2.0 * h * eta_step)))
            if noise_std > 0.0:
                noise = _sample_independent_noise(x_f32, sigmas[i], sigmas[i + 1], noise_sampler, seed, i)
                x_f32 = x_f32 + noise * (s_noise_val * noise_std)

        x_f32 = torch.nan_to_num(x_f32, nan=0.0, posinf=0.0, neginf=0.0)

        old_denoised = denoised
        h_last = h

    return x_f32.to(orig_dtype)


# ============================================================================
# 5. COMFYUI CORE REGISTRATION (KSampler / KSamplerAdvanced / BasicScheduler)
# ============================================================================

def register_clarity_art() -> None:
    """Idempotently registers clarity_art into ComfyUI's built-in sampler and scheduler registries."""
    name = "clarity_art"

    setattr(k_diffusion_sampling, f"sample_{name}", sample_clarity_art)

    if name not in comfy.samplers.KSAMPLER_NAMES:
        comfy.samplers.KSAMPLER_NAMES.append(name)
    if name not in comfy.samplers.SAMPLER_NAMES:
        comfy.samplers.SAMPLER_NAMES.append(name)
    if name not in comfy.samplers.KSampler.SAMPLERS:
        comfy.samplers.KSampler.SAMPLERS.append(name)

    comfy.samplers.SCHEDULER_HANDLERS[name] = comfy.samplers.SchedulerHandler(clarity_art_scheduler)
    if name not in comfy.samplers.SCHEDULER_NAMES:
        comfy.samplers.SCHEDULER_NAMES.append(name)
    if name not in comfy.samplers.KSampler.SCHEDULERS:
        comfy.samplers.KSampler.SCHEDULERS.append(name)


# ============================================================================
# 6. CUSTOM SAMPLING NODES (for SamplerCustomAdvanced workflows)
# ============================================================================

class ClarityArtSampler:
    """Configurable Clarity Art SAMPLER node for SamplerCustomAdvanced workflows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eta": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Ancestral / SDE stochasticity strength. 1.0 = full Clarity Art tapered ancestral; 0.0 = deterministic.",
                    },
                ),
                "s_noise": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.01,
                        "tooltip": "Multiplier for injected ancestral / SDE noise.",
                    },
                ),
                "eta_taper_sigma": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 0.60,
                        "step": 0.01,
                        "tooltip": "Shift-invariant stochastic taper strength (scaled relative to native diffusion time). 0.0 disables taper.",
                    },
                ),
                "second_order": (
                    ["auto (16+ steps)", "always", "off"],
                    {
                        "default": "auto (16+ steps)",
                        "tooltip": "1st-order clean flow integration in auto/off modes; set to 'always' to enable log-SNR 2nd-order flow refinement.",
                    },
                ),
                "segment_handoff": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Ancestral eta multiplier on the final step of an intermediate multi-stage segment (when sigma_next > 0).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "sampling/custom_sampling/samplers"
    DESCRIPTION = "Clarity Art universal sampler with float32 accumulation, shift-invariant native-time tapering, phase-decoupled Gaussian stream, and SDXL/SD1.5 DPM++ 2M SDE support."

    def get_sampler(self, eta, s_noise, eta_taper_sigma, second_order, segment_handoff):
        sampler = comfy.samplers.KSAMPLER(
            sample_clarity_art,
            extra_options={
                "eta": eta,
                "s_noise": s_noise,
                "eta_taper_sigma": eta_taper_sigma,
                "second_order": second_order,
                "segment_handoff": segment_handoff,
            },
        )
        return (sampler,)


class ClarityArtScheduler:
    """Configurable Clarity Art SIGMAS scheduler node for SamplerCustomAdvanced workflows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Target diffusion model used to read native flow shift and sigma bounds."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "tooltip": "Number of denoising steps."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Denoising strength (use < 1.0 for img2img / second pass)."}),
                "detail_curve": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 0.50,
                        "step": 0.05,
                        "tooltip": "Analytical S-detail curve strength for softening the terminal sigma drop across step counts. 0.0 = pure Mobius.",
                    },
                ),
                "shift_mode": (
                    ["auto", "model_native", "flux2_dynamic", "qwen21_dynamic", "manual"],
                    {
                        "default": "auto",
                        "tooltip": "How Flow Matching time shift is resolved. 'auto' reads the model's native shift and applies dynamic resolution shifts unless overridden by a ModelSampling patch.",
                    },
                ),
                "shift_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 32.0,
                        "step": 0.05,
                        "tooltip": "Linear Mobius shift factor used when shift_mode is 'manual' (e.g., 3.16 for FLUX.1/Krea 2, 5.0 for MOSS, 16.0 for FLUX.3).",
                    },
                ),
                "width": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 64, "tooltip": "Generation width in pixels (used for dynamic resolution shifts)."}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 64, "tooltip": "Generation height in pixels (used for dynamic resolution shifts)."}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "get_sigmas"
    CATEGORY = "sampling/custom_sampling/schedulers"
    DESCRIPTION = "Clarity Art native-calibrated spectral scheduler for Flow Matching (FLUX.1/2/3, Krea 2, Qwen 2.1, FIBO 2, MOSS, Wan, Z-Image, MiniMax H3) and Classic Diffusion (SDXL / SD 1.5)."

    def get_sigmas(self, model, steps, denoise, detail_curve, shift_mode, shift_override, width, height):
        if denoise <= 0.0:
            return (torch.FloatTensor([]),)

        total_steps = steps if denoise >= 0.9999 else max(steps, int(steps / denoise))
        model_sampling = model.get_model_object("model_sampling")
        sigmas = clarity_art_scheduler(
            model_sampling,
            total_steps,
            detail_curve=detail_curve,
            shift_mode=shift_mode,
            shift_override=shift_override,
            width=width,
            height=height,
            model=model,
            device="cpu",
        )
        sigmas = sigmas[-(steps + 1):].cpu()
        return (sigmas,)
