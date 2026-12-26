"""Typed configuration dataclasses and custom errors for CineForge v7.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CineForgeError(Exception):
    """Base exception for all CineForge errors."""


class ValidationError(CineForgeError):
    """Raised when a manifest, rig, pose, or parameter fails validation."""


class AssetError(CineForgeError):
    """Raised when an input image, audio, or LUT file is missing or malformed."""


class RenderError(CineForgeError):
    """Raised when rendering, compositing, or FFmpeg encoding fails."""


@dataclass
class Camera3DConfig:
    """True 3D pinhole camera parameters (coordinates in meters, Y-up, -Z forward)."""

    position: tuple[float, float, float] = (0.0, 1.45, 3.6)
    target: tuple[float, float, float] = (0.0, 1.15, 0.0)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    focal_mm: float = 50.0
    sensor_w_mm: float = 36.0
    roll_deg: float = 0.0
    width: int = 1920
    height: int = 1080
    preset: str | None = None

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValidationError(f"Camera dimensions must be positive, got {self.width}x{self.height}")
        if self.focal_mm <= 0 or self.sensor_w_mm <= 0:
            raise ValidationError("Camera focal_mm and sensor_w_mm must be > 0")


@dataclass
class PoseCharacterSpec:
    """Specification for a single articulated 3D character in the Pose Studio."""

    name: str = "character_1"
    preset: str = "standing_hero"
    proportions: str | dict[str, float] = "adult"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    height_m: float = 1.75
    joint_rotations: dict[str, list[float]] = field(default_factory=dict)
    ik_targets: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock_feet_to_ground: bool = True


@dataclass
class PoseSceneConfig:
    """Manifest for staging and rendering a 3D pose reference package."""

    camera: Camera3DConfig = field(default_factory=Camera3DConfig)
    characters: list[PoseCharacterSpec] = field(default_factory=lambda: [PoseCharacterSpec()])
    outputs: list[str] = field(
        default_factory=lambda: ["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"]
    )
    key_light_dir: tuple[float, float, float] = (0.55, 0.75, 0.65)
    show_ground_grid: bool = True
    grid_extent_m: float = 4.0
    grid_step_m: float = 0.5
    background_color: tuple[int, int, int] = (24, 26, 30)


@dataclass
class LightSpec:
    """3D light source definition for the scene lighting engine."""

    kind: str = "directional"  # directional | point | spot | rim | ambient
    color_kelvin: float | None = 5600.0
    color_rgb: tuple[float, float, float] | None = None
    intensity: float = 1.0
    direction: tuple[float, float, float] = (0.45, 0.65, 0.60)
    position: tuple[float, float, float] = (0.5, 0.3, 0.8)  # normalized screen x,y + depth z
    target: tuple[float, float, float] = (0.5, 0.5, 0.0)
    radius: float = 0.85
    inner_cone_deg: float = 18.0
    outer_cone_deg: float = 35.0
    flicker_amp: float = 0.0
    flicker_hz: float = 6.5
    flicker_seed: int = 42
    cast_shadow: bool = False
    shadow_opacity: float = 0.38
    shadow_softness: float = 18.0
    volumetric: float = 0.0
    rim_power: float = 2.6
    rim_preserve_lines: bool = True


@dataclass
class ColorGradeConfig:
    """Custom cinematic color grading & film pipeline settings."""

    tone_mapper: str = "aces"  # none | aces | agx | reinhard
    preset: str | None = None  # desert_warm | noir_teal_orange | moonlit_blue | painterly_neutral
    lut_path: str | None = None
    lut_strength: float = 1.0
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    lift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gamma: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    halation_strength: float = 0.0
    halation_threshold: float = 0.78
    halation_radius: float = 18.0
    grain_strength: float = 0.0
    grain_size: float = 1.2


@dataclass
class LensConfig:
    """Camera lens, parallax, and organic camera motion settings."""

    vignette_strength: float = 0.14
    vignette_softness: float = 0.65
    handheld_amp_px: float = 0.0
    handheld_freq_hz: float = 0.65
    handheld_seed: int = 101
    breathing_amp: float = 0.0
    dof_enabled: bool = False
    focus_depth: float = 0.5
    dof_aperture: float = 0.0


@dataclass
class CharacterRigSpec:
    """Single 2D rigged character inside a shot."""

    name: str
    char_rgba: str
    master: str | None = None
    z_depth: float = 0.5
    rig: dict[str, Any] = field(default_factory=dict)
    visemes: dict[str, str] = field(default_factory=dict)  # half, round, open, wide, fv
    eyes_closed: str | None = None
    audio: str | None = None
    lead_in: float = 0.22
    shadow_ellipse: list[float] | None = None
    motion: dict[str, Any] = field(default_factory=dict)
    mesh_deform: dict[str, Any] = field(default_factory=dict)
    depth_map: str | None = None
    normal_map: str | None = None
    pose_depth_map: str | None = None
    pose_normal_map: str | None = None


@dataclass
class PropLayerSpec:
    """Additional 2.5D plane (midground/foreground prop, parallax element, occluder)."""

    name: str
    image: str
    z_depth: float = 0.25
    opacity: float = 1.0
    offset: tuple[float, float] = (0.0, 0.0)
    motion: dict[str, Any] = field(default_factory=dict)
    depth_map: str | None = None
    normal_map: str | None = None


@dataclass
class AudioConfig:
    """Audio mixing & loudness mastering configuration for a shot or sequence."""

    dialogue_tracks: list[dict[str, Any]] = field(default_factory=list)
    ambience_kind: str | None = None  # desert_wind | hearth_interior | high_wind | rain_soft | night_air
    ambience_gain: float = 1.0
    sfx_tracks: list[dict[str, Any]] = field(default_factory=list)
    sample_rate: int = 44100
    target_lufs: float = -16.0
    aac_bitrate: str = "192k"
    duck_ambience_db: float = -4.0


@dataclass
class ShotConfig:
    """Full shot specification for CineForge v7.0."""

    duration: float
    bg_clean: str
    master: str | None = None
    bg_z_depth: float = 1.0
    bg_depth_map: str | None = None
    bg_normal_map: str | None = None
    bg_horizon_y: float = 0.55
    width: int = 1920
    height: int = 1080
    fps: int = 24
    crf: int = 15
    preset: str = "medium"
    backend: str = "cpu"  # cpu | gpu | auto
    workers: int = 1
    characters: list[CharacterRigSpec] = field(default_factory=list)
    props: list[PropLayerSpec] = field(default_factory=list)
    camera_motion: dict[str, Any] = field(default_factory=dict)
    lights: list[LightSpec] = field(default_factory=list)
    lighting_strength: float = 1.0
    color_grade: ColorGradeConfig = field(default_factory=ColorGradeConfig)
    lens: LensConfig = field(default_factory=LensConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)

    def validate(self) -> None:
        if self.duration <= 0:
            raise ValidationError(f"Shot duration must be > 0, got {self.duration}")
        if self.width <= 0 or self.height <= 0:
            raise ValidationError(f"Output resolution must be positive, got {self.width}x{self.height}")
        if self.fps <= 0:
            raise ValidationError(f"FPS must be > 0, got {self.fps}")
        if self.backend not in {"cpu", "gpu", "auto"}:
            raise ValidationError(f"Invalid backend '{self.backend}'; expected 'cpu', 'gpu', or 'auto'")


@dataclass
class SequenceConfig:
    """Multi-shot film assembly manifest."""

    shots: list[dict[str, Any]] = field(default_factory=list)
    ambience_spans: list[dict[str, Any]] = field(default_factory=list)
    target_lufs: float = -16.0
    crf: int = 15
    preset: str = "medium"
    fps: int = 24
    width: int = 1920
    height: int = 1080
