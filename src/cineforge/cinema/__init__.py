"""Custom Cinematic Library: Filmic Color/LUTs, Lens Physics, and Motion/Spring Curves."""

from .color import (
    COLOR_PRESETS,
    CinemaColorPipeline,
    CubeLUT,
    apply_film_grain,
    apply_halation,
    tone_map_aces,
    tone_map_agx,
    tone_map_reinhard,
)
from .lens import apply_depth_of_field, apply_vignette, breathing_zoom, handheld_offset
from .motion import (
    KeyframeTrack,
    SecondaryMotionLag,
    SpringDamper,
    cubic_bezier,
    ease_value,
)

__all__ = [
    "COLOR_PRESETS",
    "CinemaColorPipeline",
    "CubeLUT",
    "KeyframeTrack",
    "SecondaryMotionLag",
    "SpringDamper",
    "apply_depth_of_field",
    "apply_film_grain",
    "apply_halation",
    "apply_vignette",
    "breathing_zoom",
    "cubic_bezier",
    "ease_value",
    "handheld_offset",
    "tone_map_aces",
    "tone_map_agx",
    "tone_map_reinhard",
]
