"""3D Skeleton & Pose Studio, Animated Timeline, Light Blockout, and Rig-Driven Pose Deduplication."""

from .camera3d import CAMERA_PRESETS, Camera3D
from .cycles import LOCOMOTION_CYCLES, build_locomotion_keyframes, get_cycle_lock_mode
from .dedup import PoseDedupResult, compute_pose_distance, run_pose_dedup
from .ik import lock_feet_to_ground, solve_fabrik, solve_two_bone_ik
from .light_blockout import draw_light_blockout_overlay, resolve_light_blockout
from .presets import POSE_PRESETS, get_pose_preset
from .renderer import PoseRenderOutputs, render_pose_scene
from .rig_bridge import export_rig_from_pose
from .skeleton import (
    JOINT_ALIASES,
    PROPORTION_PRESETS,
    HumanoidSkeleton,
    PosedCharacter,
    resolve_joint_name,
    slerp_euler_deg,
)
from .timeline import evaluate_pose_scene_at, render_animatic

__all__ = [
    "CAMERA_PRESETS",
    "JOINT_ALIASES",
    "LOCOMOTION_CYCLES",
    "POSE_PRESETS",
    "PROPORTION_PRESETS",
    "Camera3D",
    "HumanoidSkeleton",
    "PoseDedupResult",
    "PoseRenderOutputs",
    "PosedCharacter",
    "build_locomotion_keyframes",
    "compute_pose_distance",
    "draw_light_blockout_overlay",
    "evaluate_pose_scene_at",
    "export_rig_from_pose",
    "get_cycle_lock_mode",
    "get_pose_preset",
    "lock_feet_to_ground",
    "render_animatic",
    "render_pose_scene",
    "resolve_joint_name",
    "resolve_light_blockout",
    "run_pose_dedup",
    "slerp_euler_deg",
    "solve_fabrik",
    "solve_two_bone_ik",
]
