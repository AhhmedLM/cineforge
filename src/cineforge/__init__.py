"""CineForge v7.0 — Headless AI-native 2D/2.5D/3D Cinema Engine."""

__version__ = "7.0.0"

from .audio.ambience import AMBIENCE_PRESETS, generate_ambience_wav
from .audio.editor import AssemblyResult, assemble_sequence
from .cinema.color import COLOR_PRESETS, CinemaColorPipeline, CubeLUT
from .core.config import (
    dump_manifest,
    load_manifest,
    parse_pose_scene,
    parse_sequence_config,
    parse_shot_config,
)
from .core.types import (
    AudioConfig,
    Camera3DConfig,
    CharacterRigSpec,
    CineForgeError,
    ColorGradeConfig,
    LensConfig,
    LightSpec,
    PoseCharacterSpec,
    PoseSceneConfig,
    PropLayerSpec,
    SequenceConfig,
    ShotConfig,
)
from .pipeline import RenderShotResult, render_shot
from .pose3d.camera3d import CAMERA_PRESETS, Camera3D
from .pose3d.presets import POSE_PRESETS
from .pose3d.renderer import PoseRenderOutputs, render_pose_scene
from .pose3d.skeleton import PROPORTION_PRESETS, HumanoidSkeleton
from .qa.inspector import QAReport, inspect_video

__all__ = [
    "AMBIENCE_PRESETS",
    "CAMERA_PRESETS",
    "COLOR_PRESETS",
    "POSE_PRESETS",
    "PROPORTION_PRESETS",
    "AssemblyResult",
    "AudioConfig",
    "Camera3D",
    "Camera3DConfig",
    "CharacterRigSpec",
    "CineForgeError",
    "CinemaColorPipeline",
    "ColorGradeConfig",
    "CubeLUT",
    "HumanoidSkeleton",
    "LensConfig",
    "LightSpec",
    "PoseCharacterSpec",
    "PoseRenderOutputs",
    "PoseSceneConfig",
    "PropLayerSpec",
    "QAReport",
    "RenderShotResult",
    "SequenceConfig",
    "ShotConfig",
    "__version__",
    "assemble_sequence",
    "dump_manifest",
    "generate_ambience_wav",
    "inspect_video",
    "load_manifest",
    "parse_pose_scene",
    "parse_sequence_config",
    "parse_shot_config",
    "render_pose_scene",
    "render_shot",
]
