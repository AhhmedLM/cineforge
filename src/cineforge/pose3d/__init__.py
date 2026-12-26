"""3D Skeleton & Pose Studio for AI-guided Image Generation and Auto-Rigging."""

from .camera3d import CAMERA_PRESETS, Camera3D
from .ik import lock_feet_to_ground, solve_fabrik, solve_two_bone_ik
from .presets import POSE_PRESETS, get_pose_preset
from .renderer import PoseRenderOutputs, render_pose_scene
from .rig_bridge import export_rig_from_pose
from .skeleton import PROPORTION_PRESETS, HumanoidSkeleton, PosedCharacter

__all__ = [
    "CAMERA_PRESETS",
    "POSE_PRESETS",
    "PROPORTION_PRESETS",
    "Camera3D",
    "HumanoidSkeleton",
    "PoseRenderOutputs",
    "PosedCharacter",
    "export_rig_from_pose",
    "get_pose_preset",
    "lock_feet_to_ground",
    "render_pose_scene",
    "solve_fabrik",
    "solve_two_bone_ik",
]
