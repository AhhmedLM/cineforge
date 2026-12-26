"""YAML and JSON manifest loading, path resolution, and dataclass hydration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .types import (
    AudioConfig,
    Camera3DConfig,
    CharacterRigSpec,
    ColorGradeConfig,
    LensConfig,
    LightSpec,
    PoseCharacterSpec,
    PoseSceneConfig,
    PropLayerSpec,
    SequenceConfig,
    ShotConfig,
    ValidationError,
)


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON manifest dictionary from disk."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Manifest file does not exist: {p}")
    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except Exception as exc:
        raise ValidationError(f"Failed to parse manifest {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"Manifest root must be a mapping/object in {p}")
    return data


def dump_manifest(path: str | Path, data: dict[str, Any]) -> Path:
    """Write a dictionary to JSON or YAML based on file extension."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


def resolve_path(value: str | None, base_dir: Path | None) -> str | None:
    """Resolve relative asset paths against the manifest directory."""
    if value is None:
        return None
    p = Path(value)
    if p.is_absolute() or base_dir is None:
        return str(p)
    return str((base_dir / p).resolve())


def _tuple3(val: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if val is None:
        return default
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValidationError(f"Expected 3-element vector, got {val!r}")
    return (float(val[0]), float(val[1]), float(val[2]))


def _tuple3_int(val: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if val is None:
        return default
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValidationError(f"Expected 3-element integer RGB tuple, got {val!r}")
    return (int(val[0]), int(val[1]), int(val[2]))


def parse_pose_scene(data: dict[str, Any]) -> PoseSceneConfig:
    """Hydrate a PoseSceneConfig from a raw manifest dictionary."""
    cam_d = data.get("camera", {}) or {}
    camera = Camera3DConfig(
        position=_tuple3(cam_d.get("position"), (0.0, 1.45, 3.6)),
        target=_tuple3(cam_d.get("target"), (0.0, 1.15, 0.0)),
        up=_tuple3(cam_d.get("up"), (0.0, 1.0, 0.0)),
        focal_mm=float(cam_d.get("focal_mm", 50.0)),
        sensor_w_mm=float(cam_d.get("sensor_w_mm", 36.0)),
        roll_deg=float(cam_d.get("roll_deg", 0.0)),
        width=int(cam_d.get("width", 1920)),
        height=int(cam_d.get("height", 1080)),
        preset=cam_d.get("preset"),
    )
    camera.validate()

    chars_raw = data.get("characters", [{}])
    if not isinstance(chars_raw, list) or not chars_raw:
        raise ValidationError("Pose manifest must specify at least one character in 'characters'")
    characters: list[PoseCharacterSpec] = []
    for idx, c in enumerate(chars_raw):
        characters.append(
            PoseCharacterSpec(
                name=str(c.get("name", f"character_{idx + 1}")),
                preset=str(c.get("preset", "standing_hero")),
                proportions=c.get("proportions", "adult"),
                position=_tuple3(c.get("position"), (0.0, 0.0, 0.0)),
                rotation_deg=_tuple3(c.get("rotation_deg"), (0.0, 0.0, 0.0)),
                height_m=float(c.get("height_m", 1.75)),
                joint_rotations=dict(c.get("joint_rotations", {}) or {}),
                ik_targets=dict(c.get("ik_targets", {}) or {}),
                lock_feet_to_ground=bool(c.get("lock_feet_to_ground", True)),
            )
        )

    outputs = list(
        data.get("outputs", ["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"])
    )
    return PoseSceneConfig(
        camera=camera,
        characters=characters,
        outputs=outputs,
        key_light_dir=_tuple3(data.get("key_light_dir"), (0.55, 0.75, 0.65)),
        show_ground_grid=bool(data.get("show_ground_grid", True)),
        grid_extent_m=float(data.get("grid_extent_m", 4.0)),
        grid_step_m=float(data.get("grid_step_m", 0.5)),
        background_color=_tuple3_int(data.get("background_color"), (24, 26, 30)),
    )


def parse_shot_config(data: dict[str, Any], base_dir: Path | None = None) -> ShotConfig:
    """Hydrate a ShotConfig from a raw YAML/JSON dictionary."""
    if "duration" not in data:
        raise ValidationError("Shot manifest requires 'duration' (seconds)")
    if "bg_clean" not in data:
        raise ValidationError("Shot manifest requires 'bg_clean' image path")

    characters: list[CharacterRigSpec] = []
    for idx, c in enumerate(data.get("characters", []) or []):
        if "char_rgba" not in c:
            raise ValidationError(f"Character #{idx + 1} missing required 'char_rgba' path")
        rig_data = c.get("rig", {})
        if isinstance(rig_data, str):
            rig_path = resolve_path(rig_data, base_dir)
            assert rig_path is not None
            rig_data = load_manifest(rig_path)
            # If auto-rig json contains top-level 'characters', extract matching or first
            if "characters" in rig_data and isinstance(rig_data["characters"], dict):
                cname = c.get("name")
                if cname and cname in rig_data["characters"]:
                    rig_data = rig_data["characters"][cname]
                else:
                    rig_data = next(iter(rig_data["characters"].values()))

        visemes = {
            k: str(resolve_path(v, base_dir))
            for k, v in (c.get("visemes", {}) or {}).items()
            if v is not None
        }
        characters.append(
            CharacterRigSpec(
                name=str(c.get("name", f"character_{idx + 1}")),
                char_rgba=str(resolve_path(c["char_rgba"], base_dir)),
                master=resolve_path(c.get("master", data.get("master")), base_dir),
                z_depth=float(c.get("z_depth", 0.5)),
                rig=dict(rig_data or {}),
                visemes=visemes,
                eyes_closed=resolve_path(c.get("eyes_closed"), base_dir),
                audio=resolve_path(c.get("audio"), base_dir),
                lead_in=float(c.get("lead_in", 0.22)),
                shadow_ellipse=c.get("shadow_ellipse"),
                motion=dict(c.get("motion", {}) or {}),
                mesh_deform=dict(c.get("mesh_deform", {}) or {}),
                depth_map=resolve_path(c.get("depth_map"), base_dir),
                normal_map=resolve_path(c.get("normal_map"), base_dir),
                pose_depth_map=resolve_path(c.get("pose_depth_map"), base_dir),
                pose_normal_map=resolve_path(c.get("pose_normal_map"), base_dir),
            )
        )

    props: list[PropLayerSpec] = []
    for idx, p in enumerate(data.get("props", []) or []):
        if "image" not in p:
            raise ValidationError(f"Prop #{idx + 1} missing required 'image' path")
        off = p.get("offset", (0.0, 0.0))
        props.append(
            PropLayerSpec(
                name=str(p.get("name", f"prop_{idx + 1}")),
                image=str(resolve_path(p["image"], base_dir)),
                z_depth=float(p.get("z_depth", 0.25)),
                opacity=float(p.get("opacity", 1.0)),
                offset=(float(off[0]), float(off[1])),
                motion=dict(p.get("motion", {}) or {}),
                depth_map=resolve_path(p.get("depth_map"), base_dir),
                normal_map=resolve_path(p.get("normal_map"), base_dir),
            )
        )

    lights: list[LightSpec] = []
    for ld in data.get("lights", []) or []:
        rgb = ld.get("color_rgb")
        lights.append(
            LightSpec(
                kind=str(ld.get("kind", "directional")),
                color_kelvin=None if ld.get("color_kelvin") is None and rgb is not None else float(ld.get("color_kelvin", 5600.0)),
                color_rgb=_tuple3(rgb, (1.0, 1.0, 1.0)) if rgb is not None else None,
                intensity=float(ld.get("intensity", 1.0)),
                direction=_tuple3(ld.get("direction"), (0.45, 0.65, 0.60)),
                position=_tuple3(ld.get("position"), (0.5, 0.3, 0.8)),
                target=_tuple3(ld.get("target"), (0.5, 0.5, 0.0)),
                radius=float(ld.get("radius", 0.85)),
                inner_cone_deg=float(ld.get("inner_cone_deg", 18.0)),
                outer_cone_deg=float(ld.get("outer_cone_deg", 35.0)),
                flicker_amp=float(ld.get("flicker_amp", 0.0)),
                flicker_hz=float(ld.get("flicker_hz", 6.5)),
                flicker_seed=int(ld.get("flicker_seed", 42)),
                cast_shadow=bool(ld.get("cast_shadow", False)),
                shadow_opacity=float(ld.get("shadow_opacity", 0.38)),
                shadow_softness=float(ld.get("shadow_softness", 18.0)),
                volumetric=float(ld.get("volumetric", 0.0)),
                rim_power=float(ld.get("rim_power", 2.6)),
                rim_preserve_lines=bool(ld.get("rim_preserve_lines", True)),
            )
        )

    cg = data.get("color_grade", {}) or {}
    color_grade = ColorGradeConfig(
        tone_mapper=str(cg.get("tone_mapper", "aces")),
        preset=cg.get("preset"),
        lut_path=resolve_path(cg.get("lut_path"), base_dir),
        lut_strength=float(cg.get("lut_strength", 1.0)),
        exposure=float(cg.get("exposure", 0.0)),
        contrast=float(cg.get("contrast", 1.0)),
        saturation=float(cg.get("saturation", 1.0)),
        lift=_tuple3(cg.get("lift"), (0.0, 0.0, 0.0)),
        gamma=_tuple3(cg.get("gamma"), (1.0, 1.0, 1.0)),
        gain=_tuple3(cg.get("gain"), (1.0, 1.0, 1.0)),
        halation_strength=float(cg.get("halation_strength", 0.0)),
        halation_threshold=float(cg.get("halation_threshold", 0.78)),
        halation_radius=float(cg.get("halation_radius", 18.0)),
        grain_strength=float(cg.get("grain_strength", 0.0)),
        grain_size=float(cg.get("grain_size", 1.2)),
    )

    ld_cfg = data.get("lens", {}) or {}
    lens = LensConfig(
        vignette_strength=float(ld_cfg.get("vignette_strength", 0.14)),
        vignette_softness=float(ld_cfg.get("vignette_softness", 0.65)),
        handheld_amp_px=float(ld_cfg.get("handheld_amp_px", 0.0)),
        handheld_freq_hz=float(ld_cfg.get("handheld_freq_hz", 0.65)),
        handheld_seed=int(ld_cfg.get("handheld_seed", 101)),
        breathing_amp=float(ld_cfg.get("breathing_amp", 0.0)),
        dof_enabled=bool(ld_cfg.get("dof_enabled", False)),
        focus_depth=float(ld_cfg.get("focus_depth", 0.5)),
        dof_aperture=float(ld_cfg.get("dof_aperture", 0.0)),
    )

    au = data.get("audio", {}) or {}
    dialogue_tracks = []
    for dt in au.get("dialogue_tracks", []) or []:
        dt_copy = dict(dt)
        if "path" in dt_copy:
            dt_copy["path"] = resolve_path(dt_copy["path"], base_dir)
        dialogue_tracks.append(dt_copy)
    sfx_tracks = []
    for st in au.get("sfx_tracks", []) or []:
        st_copy = dict(st)
        if "path" in st_copy:
            st_copy["path"] = resolve_path(st_copy["path"], base_dir)
        sfx_tracks.append(st_copy)

    audio = AudioConfig(
        dialogue_tracks=dialogue_tracks,
        ambience_kind=au.get("ambience_kind"),
        ambience_gain=float(au.get("ambience_gain", 1.0)),
        sfx_tracks=sfx_tracks,
        sample_rate=int(au.get("sample_rate", 44100)),
        target_lufs=float(au.get("target_lufs", -16.0)),
        aac_bitrate=str(au.get("aac_bitrate", "192k")),
        duck_ambience_db=float(au.get("duck_ambience_db", -4.0)),
    )

    shot = ShotConfig(
        duration=float(data["duration"]),
        bg_clean=str(resolve_path(data["bg_clean"], base_dir)),
        master=resolve_path(data.get("master"), base_dir),
        bg_z_depth=float(data.get("bg_z_depth", 1.0)),
        bg_depth_map=resolve_path(data.get("bg_depth_map"), base_dir),
        bg_normal_map=resolve_path(data.get("bg_normal_map"), base_dir),
        bg_horizon_y=float(data.get("bg_horizon_y", 0.55)),
        width=int(data.get("width", 1920)),
        height=int(data.get("height", 1080)),
        fps=int(data.get("fps", 24)),
        crf=int(data.get("crf", 15)),
        preset=str(data.get("preset", "medium")),
        backend=str(data.get("backend", "cpu")),
        workers=int(data.get("workers", 1)),
        characters=characters,
        props=props,
        camera_motion=dict(data.get("camera_motion", {}) or {}),
        lights=lights,
        lighting_strength=float(data.get("lighting_strength", 1.0)),
        color_grade=color_grade,
        lens=lens,
        audio=audio,
    )
    shot.validate()
    return shot


def parse_sequence_config(data: dict[str, Any], base_dir: Path | None = None) -> SequenceConfig:
    """Hydrate a SequenceConfig from a raw YAML/JSON dictionary."""
    shots = []
    for entry in data.get("shots", []) or []:
        e = dict(entry)
        if "manifest" in e:
            e["manifest"] = resolve_path(e["manifest"], base_dir)
        if "video" in e:
            e["video"] = resolve_path(e["video"], base_dir)
        shots.append(e)
    if not shots:
        raise ValidationError("Sequence manifest must contain at least one shot in 'shots'")
    return SequenceConfig(
        shots=shots,
        ambience_spans=list(data.get("ambience_spans", []) or []),
        target_lufs=float(data.get("target_lufs", -16.0)),
        crf=int(data.get("crf", 15)),
        preset=str(data.get("preset", "medium")),
        fps=int(data.get("fps", 24)),
        width=int(data.get("width", 1920)),
        height=int(data.get("height", 1080)),
    )
