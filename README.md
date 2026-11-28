# Clarity Art — Sampler & Scheduler for ComfyUI

<p align="center">
  <a href="#english">English</a> • <a href="#русский">Русский</a>
</p>

![Clarity Art Preview](preview.jpg)

---

## English

**Clarity Art** is a unified paired **Sampler** and **Scheduler** custom node pack for **ComfyUI**, designed for consistent, reliable results across modern Flow Matching and classic diffusion architectures without manual tuning.

Once installed, `clarity_art` is registered directly into ComfyUI's built-in **KSampler**, **KSampler (Advanced)**, **KSamplerSelect**, and **BasicScheduler** dropdowns — plus two optional fine-tuning nodes (**Clarity Art Sampler** and **Clarity Art Scheduler**) for **SamplerCustomAdvanced** workflows.

### Key Features

- **Drop-In Native Integration** — pick `clarity_art` as both `sampler_name` and `scheduler` right inside standard `KSampler` or `KSampler (Advanced)` nodes.
- **Automatic Architecture & Native Shift Calibration** — automatically inspects ComfyUI's `model_sampling` (`Krea 2`, `FLUX.3`, `FLUX.2 / Klein`, `FLUX.1`, `MOSS-Image`, `Qwen 2.1`, `FIBO 2`, `Wan 2.1`, `Z-Image`, `MiniMax H3` PDD, `SD3`, `SDXL` / `SD 1.5`) and honors `ModelSamplingFlux` / `ModelSamplingSD3` / `ModelSamplingAuraFlow` patches.
- **Float32 Internal Accumulation** — avoids bfloat16 rounding drift at high resolutions and high shift values.
- **Tapered Ancestral Rectified Flow** — preserves natural anatomy, skin texture, and fabric during early/mid sampling, then smoothly tapers stochasticity toward zero near the finish so eyes, fine textures, and typography lock in cleanly without oversharpening.
- **Adaptive 2nd-Order Refinement** — engages cosine-gated, RMS-clamped log-SNR 2nd-order exponential refinement on multi-step runs (`16+` steps), while staying pure 1st-order on few-step distilled/Turbo runs (`< 16` steps).
- **Classic Diffusion Support (`SDXL` / `SD 1.5` / `V-Pred`)** — automatically switches to a refined float32 `DPM++ 2M SDE` solver (with low-sigma noise taper and high-CFG directional gating), safe for `img2img`, `Hires Fix`, and multi-stage pipelines.
- **Custom Sampling Nodes** — **Clarity Art Sampler** (`eta`, `s_noise`, `eta_taper_sigma`, `second_order`, `segment_handoff`) and **Clarity Art Scheduler** (`detail_curve`, `shift_mode`, `shift_override`, `width`, `height`, `denoise`) for full control in `SamplerCustomAdvanced`.

### Installation

#### Option 1: ComfyUI Manager
1. Open **Manager → Install via Git URL** in ComfyUI.
2. Paste `https://github.com/CjBloodZ/ComfyUI-Clarity-Art` and click **OK**.
3. Restart ComfyUI.

#### Option 2: Manual (`git clone`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/CjBloodZ/ComfyUI-Clarity-Art.git
```
No extra Python packages are required beyond core ComfyUI. Restart ComfyUI and select `clarity_art` in your KSampler!

---

## Русский

**Clarity Art** — универсальная связка **семплера** и **шедулера** для **ComfyUI**, созданная для стабильного и предсказуемого результата на современных Flow Matching и классических диффузионных архитектурах без ручного подбора настроек.

После установки `clarity_art` автоматически появляется в стандартных списках **KSampler**, **KSampler (Advanced)**, **KSamplerSelect** и **BasicScheduler**, а для продвинутых воркфлоу с **SamplerCustomAdvanced** доступны две отдельные ноды тонкой настройки: **Clarity Art Sampler** и **Clarity Art Scheduler**.

### Главные особенности

- **Работает прямо в стандартном KSampler** — просто выберите `clarity_art` в полях `sampler_name` и `scheduler` без переделки воркфлоу.
- **Автоопределение архитектуры и родного сдвига (`shift`)** — напрямую читает `model_sampling` в ComfyUI (`Krea 2`, `FLUX.3`, `FLUX.2 / Klein`, `FLUX.1`, `MOSS-Image`, `Qwen 2.1`, `FIBO 2`, `Wan 2.1`, `Z-Image`, `MiniMax H3` PDD, `SD3`, `SDXL` / `SD 1.5`) и уважает ноды `ModelSamplingFlux` / `ModelSamplingSD3` / `ModelSamplingAuraFlow`.
- **Внутренний расчёт в `float32`** — исключает потерю точности и дрейф цвета на высоких разрешениях и больших значениях `shift`.
- **Плавное затухание стохастичности (Tapered Ancestral RF)** — на ранних и средних шагах сохраняет живую анатомию, кожу и ткани, а ближе к финалу плавно гасит шум, благодаря чему глаза, мелкие детали и текст выходят чёткими без перешарпа.
- **Адаптивный 2-й порядок** — автоматически подключает косинусно-ограниченное уточнение 2-го порядка в log-SNR на многошаговых прогонах (`16+` шагов) и остаётся чистым 1-м порядком на быстрых Turbo/дистиллированных моделях (`< 16` шагов).
- **Поддержка классических моделей (`SDXL` / `SD 1.5` / `V-Pred`)** — автоматически переключается на усовершенствованную float32-ветку `DPM++ 2M SDE` с плавным затуханием шума и защитой от перешарпа на высоком CFG (безопасно для `img2img` и многоэтапных пайплайнов).
- **Ноды для `SamplerCustomAdvanced`** — **Clarity Art Sampler** (`eta`, `s_noise`, `eta_taper_sigma`, `second_order`, `segment_handoff`) и **Clarity Art Scheduler** (`detail_curve`, `shift_mode`, `shift_override`, `width`, `height`, `denoise`).

### Установка

#### Способ 1: Через ComfyUI Manager
1. Откройте **Manager → Install via Git URL** в ComfyUI.
2. Вставьте ссылку `https://github.com/CjBloodZ/ComfyUI-Clarity-Art` и нажмите **OK**.
3. Перезапустите ComfyUI.

#### Способ 2: Вручную (`git clone`)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/CjBloodZ/ComfyUI-Clarity-Art.git
```
Дополнительные зависимости не требуются. Перезапустите ComfyUI и выберите `clarity_art` в KSampler.

---
**Author:** Cj
