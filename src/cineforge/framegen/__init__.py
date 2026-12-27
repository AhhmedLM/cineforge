"""CineForge pure-algorithmic Frame Generation (Rig-Guided TPS + Residual DIS Optical Flow)."""

from .config import FRAMEGEN_PRESETS, FrameGenConfig
from .keyframe_select import KeyframeSelectionResult, select_framegen_keyframes
from .rig_flow import (
    FRAMEGEN_JOINTS,
    InterpolatedLayerResult,
    compute_bidirectional_dis_flow,
    compute_tps_displacement_field,
    interpolate_bgr_pair,
    interpolate_joints_2d,
    interpolate_rgba_pair,
)
from .video import FrameGenVideoResult, detect_scene_cut, interpolate_video

__all__ = [
    "FRAMEGEN_JOINTS",
    "FRAMEGEN_PRESETS",
    "FrameGenConfig",
    "FrameGenVideoResult",
    "InterpolatedLayerResult",
    "KeyframeSelectionResult",
    "compute_bidirectional_dis_flow",
    "compute_tps_displacement_field",
    "detect_scene_cut",
    "interpolate_bgr_pair",
    "interpolate_joints_2d",
    "interpolate_rgba_pair",
    "interpolate_video",
    "select_framegen_keyframes",
]
