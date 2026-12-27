"""Custom Cinematic Library: Filmic Color/LUTs, Lens Physics, and Motion/Spring Curves."""

from .color import (
    COLOR_PRESETS,
    CinemaColorPipeline,
    CubeLUT,
    apply_film_grain,
    apply_halation,
    match_color_lab,
    tone_map_aces,
    tone_map_agx,
    tone_map_reinhard,
)
from .lens import (
    apply_depth_of_field,
    apply_lens_effects,
    apply_vignette,
    breathing_zoom,
    evaluate_lens_at,
    handheld_offset,
)
from .motion import (
    EASING_PRESETS,
    KeyframeTrack,
    SecondaryMotionLag,
    SpringDamper,
    VectorKeyframeTrack,
    cubic_bezier,
    ease_value,
    normalize_ease_spec,
)

__all__ = [
    "COLOR_PRESETS",
    "EASING_PRESETS",
    "CinemaColorPipeline",
    "CubeLUT",
    "KeyframeTrack",
    "SecondaryMotionLag",
    "SpringDamper",
    "VectorKeyframeTrack",
    "apply_depth_of_field",
    "apply_film_grain",
    "apply_halation",
    "apply_lens_effects",
    "apply_vignette",
    "breathing_zoom",
    "cubic_bezier",
    "ease_value",
    "evaluate_lens_at",
    "handheld_offset",
    "match_color_lab",
    "normalize_ease_spec",
    "tone_map_aces",
    "tone_map_agx",
    "tone_map_reinhard",
]
