"""Typed configuration dataclasses and custom errors for CineForge v8.0."""

from __future__ import annotations

import math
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
class LightBlockoutConfig:
    """
    Scene-wide world-space key light direction blockout for consistent lighting, rim lights,
    and projected silhouette shadows across multiple camera angles.
    """

    world_dir: tuple[float, float, float] | None = None
    azimuth_deg: float | None = None  # 0 = +Z front, +90 = +X left, -90 = -X right, 180 = backlit
    elevation_deg: float = 42.0       # 0 = horizon, 90 = overhead
    color_kelvin: float = 4200.0
    ambient_kelvin: float = 6500.0
    intensity: float = 0.85
    ambient_intensity: float = 0.42
    rim_intensity: float = 0.55
    shadow_opacity: float = 0.36
    shadow_softness: float = 16.0
    show_arrow: bool = True

    def resolved_world_dir(self) -> tuple[float, float, float]:
        """Return unit world-space vector pointing toward the key light source."""
        if self.world_dir is not None:
            x, y, z = float(self.world_dir[0]), float(self.world_dir[1]), float(self.world_dir[2])
            n = math.sqrt(x * x + y * y + z * z)
            if n > 1e-6:
                return (x / n, y / n, z / n)
        az = math.radians(float(self.azimuth_deg if self.azimuth_deg is not None else 40.0))
        el = math.radians(max(2.0, min(88.0, float(self.elevation_deg))))
        ce = math.cos(el)
        return (math.sin(az) * ce, math.sin(el), math.cos(az) * ce)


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
    """Specification for a single articulated 3D character in the Pose Studio (static or animated timeline)."""

    name: str = "character_1"
    preset: str = "standing_hero"
    proportions: str | dict[str, float] = "adult"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    height_m: float = 1.75
    joint_rotations: dict[str, list[float]] = field(default_factory=dict)
    ik_targets: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock_feet_to_ground: bool | str = True  # True/'pin' | 'clamp' | False/'off'
    cycle: str | dict[str, Any] | None = None  # walk | jog | run | sprint | sneak (or config dict)
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    contacts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PoseSceneConfig:
    """Manifest for staging and rendering a 3D pose reference package or animated 3D timeline."""

    camera: Camera3DConfig = field(default_factory=Camera3DConfig)
    characters: list[PoseCharacterSpec] = field(default_factory=lambda: [PoseCharacterSpec()])
    outputs: list[str] = field(
        default_factory=lambda: ["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"]
    )
    key_light_dir: tuple[float, float, float] = (0.55, 0.75, 0.65)
    light_blockout: LightBlockoutConfig | None = None
    show_ground_grid: bool = True
    grid_extent_m: float = 4.0
    grid_step_m: float = 0.5
    background_color: tuple[int, int, int] = (24, 26, 30)
    duration: float = 0.0  # >0 enables animated timeline for pose-dedup & animatic
    fps: int = 24
    fps_sample: int = 12
    camera_keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class LightSpec:
    """3D light source definition for the scene lighting engine (supports keyframes & unified portal sweep)."""

    kind: str = "directional"  # directional | point | spot | rim | ambient
    name: str | None = None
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
    shadow_color_rgb: tuple[float, float, float] | None = None
    volumetric: float = 0.0
    rim_power: float = 2.6
    rim_preserve_lines: bool = True
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    portal_quad: list[list[float]] | None = None
    sweep_anchor: str | None = None  # e.g. "door.far_edge" linked to a HingedPlane prop
    sweep_side: str = "left"         # left | right | top | bottom
    sweep_softness_px: float = 28.0


@dataclass
class ColorGradeConfig:
    """Custom cinematic color grading & film pipeline settings (supports cross-angle color_match_ref)."""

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
    color_match_ref: str | None = None
    color_match_strength: float = 0.0
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class LensConfig:
    """Camera lens, parallax, and organic camera motion settings (supports keyframed rack-focus/vignette)."""

    vignette_strength: float = 0.14
    vignette_softness: float = 0.65
    handheld_amp_px: float = 0.0
    handheld_freq_hz: float = 0.65
    handheld_seed: int = 101
    breathing_amp: float = 0.0
    dof_enabled: bool = False
    focus_depth: float = 0.5
    dof_aperture: float = 0.0
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class CharacterRigSpec:
    """Single 2D rigged character (or pose_map cel-replacement character) inside a shot."""

    name: str
    char_rgba: str = ""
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
    # v8.0 pose-dedup / cel-swap & contact socket fields
    pose_map: str | None = None
    poses_dir: str | None = None
    pose_images: dict[str, str] = field(default_factory=dict)
    ground_y: float | None = None
    casts_shadow: bool = True
    contact_socket_mode: str = "x_only"  # off | x_only | rigid_2d | tps_micro_reach
    motion_blur: dict[str, Any] = field(default_factory=dict)


@dataclass
class PropLayerSpec:
    """Additional 2.5D/3D plane (midground/foreground prop, HingedPlane door/window, parallax element)."""

    name: str
    image: str
    z_depth: float = 0.25
    opacity: float = 1.0
    offset: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    rotation_deg: float = 0.0
    pivot: tuple[float, float] | None = None
    casts_shadow: bool = False
    ground_y: float | None = None
    motion: dict[str, Any] = field(default_factory=dict)
    keyframes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    hinged: dict[str, Any] | None = None
    motion_blur: dict[str, Any] = field(default_factory=dict)
    depth_map: str | None = None
    normal_map: str | None = None


@dataclass
class AudioConfig:
    """Audio mixing, Foley events, optional SoniForge bridge, soft-knee dynamics, and -16 LUFS mastering."""

    dialogue_tracks: list[dict[str, Any]] = field(default_factory=list)
    ambience_kind: str | None = None  # desert_wind | hearth_interior | high_wind | rain_soft | night_air
    ambience_gain: float = 1.0
    sfx_tracks: list[dict[str, Any]] = field(default_factory=list)
    foley_events: list[dict[str, Any]] = field(default_factory=list)
    sample_rate: int = 44100
    channels: int = 1  # 1 = mono (default), 2 = stereo with panning
    target_lufs: float = -16.0
    aac_bitrate: str = "192k"
    duck_ambience_db: float = -4.0
    soft_knee_compressor: dict[str, Any] = field(default_factory=dict)
    loudnorm_mode: str = "two_pass"  # two_pass | single_pass | off
    auto_level_transients: bool = False
    dynamic_jump_warn_db: float = 20.0
    skip_loudnorm: bool = False
    # v8.1 optional SoniForge pluggable audio engine fields
    soniforge_manifest: str | None = None
    soundscape: str | dict[str, Any] | None = None
    soundscape_gain: float = 1.0
    room_preset: str | None = None
    room_mix: float = 0.25
    voice_fx: str | dict[str, Any] | None = None
    export_stems_dir: str | None = None


@dataclass
class ShotConfig:
    """Full shot specification for CineForge v8.1."""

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
    light_blockout: LightBlockoutConfig | None = None
    lighting_strength: float = 1.0
    depth_composite: bool = False
    color_grade: ColorGradeConfig = field(default_factory=ColorGradeConfig)
    lens: LensConfig = field(default_factory=LensConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    expected_light_dir: tuple[float, float, float] | None = None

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
    """Multi-shot film assembly manifest with cross-angle color_lock and unified mastering."""

    shots: list[dict[str, Any]] = field(default_factory=list)
    ambience_spans: list[dict[str, Any]] = field(default_factory=list)
    soundscape_spans: list[dict[str, Any]] = field(default_factory=list)
    audio_master_manifest: str | None = None
    color_lock: ColorGradeConfig | None = None
    lens_lock: LensConfig | None = None
    light_blockout: LightBlockoutConfig | None = None
    target_lufs: float = -16.0
    loudnorm_mode: str = "two_pass"
    channels: int = 1
    crf: int = 15
    preset: str = "medium"
    fps: int = 24
    width: int = 1920
    height: int = 1080
