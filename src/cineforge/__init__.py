"""CineForge v8.1 — Headless AI-native 2D/2.5D/3D Cinema Engine (with pluggable SoniForge audio bridge)."""

__version__ = "8.1.0"

from .audio.ambience import AMBIENCE_PRESETS, generate_ambience_wav, synthesize_ambience_array
from .audio.editor import AssemblyResult, assemble_sequence
from .audio.mixer import (
    AudioDiagnostics,
    analyze_audio_dynamics,
    apply_soft_knee_compressor,
    assert_finite_audio,
    load_wav_mono,
    mix_audio_tracks,
    mux_video_and_audio,
    write_wav_pcm16,
)
from .audio.soniforge_bridge import (
    get_soniforge_presets,
    get_soniforge_version,
    is_soniforge_available,
    spot_cineforge_audio,
    uses_soniforge_features,
)
from .cinema.color import COLOR_PRESETS, CinemaColorPipeline, CubeLUT, match_color_lab
from .cinema.lens import apply_lens_effects, breathing_zoom, evaluate_lens_at, handheld_offset
from .cinema.motion import (
    EASING_PRESETS,
    KeyframeTrack,
    SecondaryMotionLag,
    SpringDamper,
    VectorKeyframeTrack,
    cubic_bezier,
    ease_value,
)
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
    LightBlockoutConfig,
    LightSpec,
    PoseCharacterSpec,
    PoseSceneConfig,
    PropLayerSpec,
    SequenceConfig,
    ShotConfig,
    ValidationError,
)
from .core.validator import ValidationReport, export_json_schema, validate_manifest
from .pipeline import RenderShotResult, render_shot
from .pose3d.camera3d import CAMERA_PRESETS, Camera3D
from .pose3d.cycles import LOCOMOTION_CYCLES, build_locomotion_keyframes
from .pose3d.dedup import PoseDedupResult, compute_pose_distance, run_pose_dedup
from .pose3d.light_blockout import draw_light_blockout_overlay, resolve_light_blockout
from .pose3d.presets import POSE_PRESETS
from .pose3d.renderer import PoseRenderOutputs, render_pose_scene
from .pose3d.skeleton import PROPORTION_PRESETS, HumanoidSkeleton
from .pose3d.timeline import evaluate_pose_scene_at, render_animatic
from .qa.inspector import QAReport, inspect_video
from .rig2d.sprite_align import (
    SpriteAlignResult,
    align_sprites_to_pose_map,
    apply_contact_socket,
    build_ground_check_overlay,
    build_pose_qa_strip,
    clean_sprite_alpha,
    measure_sprite_anchors,
)
from .scene3d.hinged import HingedFrameState, HingedPlane, apply_directional_motion_blur

__all__ = [
    "AMBIENCE_PRESETS",
    "CAMERA_PRESETS",
    "COLOR_PRESETS",
    "EASING_PRESETS",
    "LOCOMOTION_CYCLES",
    "POSE_PRESETS",
    "PROPORTION_PRESETS",
    "AssemblyResult",
    "AudioConfig",
    "AudioDiagnostics",
    "Camera3D",
    "Camera3DConfig",
    "CharacterRigSpec",
    "CineForgeError",
    "CinemaColorPipeline",
    "ColorGradeConfig",
    "CubeLUT",
    "HingedFrameState",
    "HingedPlane",
    "HumanoidSkeleton",
    "KeyframeTrack",
    "LensConfig",
    "LightBlockoutConfig",
    "LightSpec",
    "PoseCharacterSpec",
    "PoseDedupResult",
    "PoseRenderOutputs",
    "PoseSceneConfig",
    "PropLayerSpec",
    "QAReport",
    "RenderShotResult",
    "SecondaryMotionLag",
    "SequenceConfig",
    "ShotConfig",
    "SpringDamper",
    "SpriteAlignResult",
    "ValidationError",
    "ValidationReport",
    "VectorKeyframeTrack",
    "__version__",
    "align_sprites_to_pose_map",
    "analyze_audio_dynamics",
    "apply_contact_socket",
    "apply_directional_motion_blur",
    "apply_lens_effects",
    "apply_soft_knee_compressor",
    "assemble_sequence",
    "assert_finite_audio",
    "breathing_zoom",
    "build_ground_check_overlay",
    "build_locomotion_keyframes",
    "build_pose_qa_strip",
    "clean_sprite_alpha",
    "compute_pose_distance",
    "cubic_bezier",
    "draw_light_blockout_overlay",
    "dump_manifest",
    "ease_value",
    "evaluate_lens_at",
    "evaluate_pose_scene_at",
    "export_json_schema",
    "generate_ambience_wav",
    "get_soniforge_presets",
    "get_soniforge_version",
    "handheld_offset",
    "inspect_video",
    "is_soniforge_available",
    "load_manifest",
    "load_wav_mono",
    "match_color_lab",
    "measure_sprite_anchors",
    "mix_audio_tracks",
    "mux_video_and_audio",
    "parse_pose_scene",
    "parse_sequence_config",
    "parse_shot_config",
    "render_animatic",
    "render_pose_scene",
    "render_shot",
    "resolve_light_blockout",
    "run_pose_dedup",
    "spot_cineforge_audio",
    "synthesize_ambience_array",
    "uses_soniforge_features",
    "validate_manifest",
    "write_wav_pcm16",
]
