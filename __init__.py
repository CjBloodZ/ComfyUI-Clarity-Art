from .clarity_art import (
    ClarityArtSampler,
    ClarityArtScheduler,
    register_clarity_art,
)

register_clarity_art()

NODE_CLASS_MAPPINGS = {
    "ClarityArtSampler": ClarityArtSampler,
    "ClarityArtScheduler": ClarityArtScheduler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ClarityArtSampler": "Clarity Art Sampler",
    "ClarityArtScheduler": "Clarity Art Scheduler",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
