"""2.5D/3D Scene Compositor, Hybrid Depth/Normal Synthesis, and 3D Cinematic Lighting."""

from .compositor import Scene3DCompositor, SceneLayer
from .gpu_backend import GPUContext, is_gpu_available
from .lighting import (
    apply_volumetric_shafts,
    compute_linework_mask,
    flicker_factor,
    kelvin_to_rgb,
    relight_layer,
    render_cast_shadows,
)
from .maps import (
    decode_normal_map,
    encode_normal_map,
    estimate_background_maps,
    estimate_character_maps,
)

__all__ = [
    "GPUContext",
    "Scene3DCompositor",
    "SceneLayer",
    "apply_volumetric_shafts",
    "compute_linework_mask",
    "decode_normal_map",
    "encode_normal_map",
    "estimate_background_maps",
    "estimate_character_maps",
    "flicker_factor",
    "is_gpu_available",
    "kelvin_to_rgb",
    "relight_layer",
    "render_cast_shadows",
]
