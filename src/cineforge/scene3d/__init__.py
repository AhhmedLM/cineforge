"""2.5D/3D Scene Compositor, HingedPlane, Hybrid Depth/Normal Synthesis, and 3D Cinematic Lighting."""

from .compositor import Scene3DCompositor, SceneLayer
from .gpu_backend import GPUContext, is_gpu_available
from .hinged import HingedFrameState, HingedPlane, apply_directional_motion_blur
from .lighting import (
    apply_volumetric_shafts,
    build_portal_mask,
    compute_linework_mask,
    evaluate_light_at,
    evaluate_lights_at,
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
    "HingedFrameState",
    "HingedPlane",
    "Scene3DCompositor",
    "SceneLayer",
    "apply_directional_motion_blur",
    "apply_volumetric_shafts",
    "build_portal_mask",
    "compute_linework_mask",
    "decode_normal_map",
    "encode_normal_map",
    "estimate_background_maps",
    "estimate_character_maps",
    "evaluate_light_at",
    "evaluate_lights_at",
    "flicker_factor",
    "is_gpu_available",
    "kelvin_to_rgb",
    "relight_layer",
    "render_cast_shadows",
]
