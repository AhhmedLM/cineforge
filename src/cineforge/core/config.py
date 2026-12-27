"""YAML and JSON manifest loading, path resolution, and dataclass hydration."""

from __future__ import annotations

import copy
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
    LightBlockoutConfig,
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


def _tuple2(val: Any, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValidationError(f"Expected 2-element vector, got {val!r}")
    return (float(val[0]), float(val[1]))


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


def _parse_light_blockout(raw: dict[str, Any] | None) -> LightBlockoutConfig | None:
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValidationError(f"light_blockout must be a mapping, got {raw!r}")
    wdir_raw = raw.get("world_dir", raw.get("key_light_dir"))
    wdir = _tuple3(wdir_raw, (0.55, 0.75, 0.65)) if wdir_raw is not None else None
    az = raw.get("azimuth_deg")
    return LightBlockoutConfig(
        world_dir=wdir,
        azimuth_deg=float(az) if az is not None else None,
        elevation_deg=float(raw.get("elevation_deg", 42.0)),
        color_kelvin=float(raw.get("color_kelvin", 4200.0)),
        ambient_kelvin=float(raw.get("ambient_kelvin", 6500.0)),
        intensity=float(raw.get("intensity", 0.85)),
        ambient_intensity=float(raw.get("ambient_intensity", 0.42)),
        rim_intensity=float(raw.get("rim_intensity", 0.55)),
        shadow_opacity=float(raw.get("shadow_opacity", 0.36)),
        shadow_softness=float(raw.get("shadow_softness", 16.0)),
        show_arrow=bool(raw.get("show_arrow", True)),
    )


def _parse_color_grade(cg: dict[str, Any] | None, base_dir: Path | None) -> ColorGradeConfig:
    cg = cg or {}
    match_ref = resolve_path(cg.get("color_match_ref"), base_dir)
    default_match_strength = 0.65 if match_ref else 0.0
    return ColorGradeConfig(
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
        color_match_ref=match_ref,
        color_match_strength=float(cg.get("color_match_strength", default_match_strength)),
        keyframes=dict(cg.get("keyframes", {}) or {}),
    )


def _parse_lens(ld_cfg: dict[str, Any] | None) -> LensConfig:
    ld_cfg = ld_cfg or {}
    return LensConfig(
        vignette_strength=float(ld_cfg.get("vignette_strength", 0.14)),
        vignette_softness=float(ld_cfg.get("vignette_softness", 0.65)),
        handheld_amp_px=float(ld_cfg.get("handheld_amp_px", 0.0)),
        handheld_freq_hz=float(ld_cfg.get("handheld_freq_hz", 0.65)),
        handheld_seed=int(ld_cfg.get("handheld_seed", 101)),
        breathing_amp=float(ld_cfg.get("breathing_amp", 0.0)),
        dof_enabled=bool(ld_cfg.get("dof_enabled", False)),
        focus_depth=float(ld_cfg.get("focus_depth", 0.5)),
        dof_aperture=float(ld_cfg.get("dof_aperture", 0.0)),
        keyframes=dict(ld_cfg.get("keyframes", {}) or {}),
    )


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
        cycle_raw = c.get("cycle")
        if "lock_feet_to_ground" in c:
            lock_raw = c["lock_feet_to_ground"]
            lock_val: bool | str = lock_raw.strip().lower() if isinstance(lock_raw, str) else bool(lock_raw)
        elif cycle_raw:
            from ..pose3d.cycles import get_cycle_lock_mode

            lock_val = get_cycle_lock_mode(cycle_raw) or "clamp"
        else:
            lock_val = True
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
                lock_feet_to_ground=lock_val,
                cycle=copy.deepcopy(cycle_raw) if isinstance(cycle_raw, dict) else cycle_raw,
                keyframes=dict(c.get("keyframes", {}) or {}),
                contacts=list(c.get("contacts", []) or []),
            )
        )

    outputs = list(
        data.get("outputs", ["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"])
    )
    lb = _parse_light_blockout(data.get("light_blockout"))
    kld = lb.resolved_world_dir() if (lb is not None and "key_light_dir" not in data) else _tuple3(
        data.get("key_light_dir"), (0.55, 0.75, 0.65)
    )
    cam_kf = dict(data.get("camera_keyframes", cam_d.get("keyframes", {})) or {})
    fg_raw = data.get("framegen")
    fg_dict: dict[str, Any] = {}
    if fg_raw is not None:
        from dataclasses import asdict

        from ..framegen.config import FrameGenConfig

        fg_dict = asdict(FrameGenConfig.from_dict(fg_raw))

    return PoseSceneConfig(
        camera=camera,
        characters=characters,
        outputs=outputs,
        key_light_dir=kld,
        light_blockout=lb,
        show_ground_grid=bool(data.get("show_ground_grid", True)),
        grid_extent_m=float(data.get("grid_extent_m", 4.0)),
        grid_step_m=float(data.get("grid_step_m", 0.5)),
        background_color=_tuple3_int(data.get("background_color"), (24, 26, 30)),
        duration=float(data.get("duration", 0.0)),
        fps=int(data.get("fps", 24)),
        fps_sample=int(data.get("fps_sample", 12)),
        camera_keyframes=cam_kf,
        framegen=fg_dict,
    )


def parse_shot_config(
    data: dict[str, Any],
    base_dir: Path | None = None,
    load_external_rigs: bool = True,
) -> ShotConfig:
    """Hydrate a ShotConfig from a raw YAML/JSON dictionary."""
    if "duration" not in data:
        raise ValidationError("Shot manifest requires 'duration' (seconds)")
    if "bg_clean" not in data:
        raise ValidationError("Shot manifest requires 'bg_clean' image path")

    characters: list[CharacterRigSpec] = []
    for idx, c in enumerate(data.get("characters", []) or []):
        pose_map_path = resolve_path(c.get("pose_map"), base_dir)
        if "char_rgba" not in c and not pose_map_path:
            raise ValidationError(
                f"Character #{idx + 1} requires either 'char_rgba' path or 'pose_map' path"
            )
        rig_data = c.get("rig", {})
        if isinstance(rig_data, str):
            rig_path = resolve_path(rig_data, base_dir)
            assert rig_path is not None
            if load_external_rigs:
                rig_data = load_manifest(rig_path)
                if "characters" in rig_data and isinstance(rig_data["characters"], dict):
                    cname = c.get("name")
                    if cname and cname in rig_data["characters"]:
                        rig_data = rig_data["characters"][cname]
                    else:
                        rig_data = next(iter(rig_data["characters"].values()))
            else:
                rig_data = {}

        visemes = {
            k: str(resolve_path(v, base_dir))
            for k, v in (c.get("visemes", {}) or {}).items()
            if v is not None
        }
        pose_images = {
            str(k): str(resolve_path(v, base_dir))
            for k, v in (c.get("pose_images", {}) or {}).items()
            if v is not None
        }
        gy = c.get("ground_y")
        c_fg_raw = c.get("framegen")
        c_fg_dict: dict[str, Any] = {}
        if c_fg_raw is not None:
            from dataclasses import asdict

            from ..framegen.config import FrameGenConfig

            c_fg_dict = asdict(FrameGenConfig.from_dict(c_fg_raw))
        characters.append(
            CharacterRigSpec(
                name=str(c.get("name", f"character_{idx + 1}")),
                char_rgba=str(resolve_path(c["char_rgba"], base_dir)) if c.get("char_rgba") else "",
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
                pose_map=pose_map_path,
                poses_dir=resolve_path(c.get("poses_dir"), base_dir),
                pose_images=pose_images,
                ground_y=float(gy) if gy is not None else None,
                casts_shadow=bool(c.get("casts_shadow", True)),
                contact_socket_mode=str(c.get("contact_socket_mode", "x_only")),
                motion_blur=dict(c.get("motion_blur", {}) or {}),
                framegen=c_fg_dict,
            )
        )

    props: list[PropLayerSpec] = []
    for idx, p in enumerate(data.get("props", []) or []):
        if "image" not in p:
            raise ValidationError(f"Prop #{idx + 1} missing required 'image' path")
        off = p.get("offset", (0.0, 0.0))
        piv = p.get("pivot")
        hinged_raw = p.get("hinged")
        hinged_cfg = dict(hinged_raw) if isinstance(hinged_raw, dict) else None
        if hinged_cfg and hinged_cfg.get("edge_texture"):
            hinged_cfg["edge_texture"] = resolve_path(hinged_cfg["edge_texture"], base_dir)
        prop_kf = dict(p.get("keyframes", {}) or {})
        # Also allow keyframes nested inside motion.keyframes for ergonomics
        pm_raw = dict(p.get("motion", {}) or {})
        if isinstance(pm_raw.get("keyframes"), dict):
            merged_kf = dict(pm_raw["keyframes"])
            merged_kf.update(prop_kf)
            prop_kf = merged_kf
        pgy = p.get("ground_y")
        props.append(
            PropLayerSpec(
                name=str(p.get("name", f"prop_{idx + 1}")),
                image=str(resolve_path(p["image"], base_dir)),
                z_depth=float(p.get("z_depth", 0.25)),
                opacity=float(p.get("opacity", 1.0)),
                offset=(float(off[0]), float(off[1])),
                scale=float(p.get("scale", 1.0)),
                rotation_deg=float(p.get("rotation_deg", 0.0)),
                pivot=_tuple2(piv, (0.0, 0.0)) if piv is not None else None,
                casts_shadow=bool(p.get("casts_shadow", False)),
                ground_y=float(pgy) if pgy is not None else None,
                motion=pm_raw,
                keyframes=prop_kf,
                hinged=hinged_cfg,
                motion_blur=dict(p.get("motion_blur", {}) or {}),
                depth_map=resolve_path(p.get("depth_map"), base_dir),
                normal_map=resolve_path(p.get("normal_map"), base_dir),
            )
        )

    lights: list[LightSpec] = []
    for ld in data.get("lights", []) or []:
        rgb = ld.get("color_rgb")
        sh_rgb = ld.get("shadow_color_rgb")
        portal_q = ld.get("portal_quad")
        lights.append(
            LightSpec(
                kind=str(ld.get("kind", "directional")),
                name=ld.get("name"),
                color_kelvin=(
                    None
                    if ld.get("color_kelvin") is None and rgb is not None
                    else float(ld.get("color_kelvin", 5600.0))
                ),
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
                shadow_color_rgb=_tuple3(sh_rgb, (0.0, 0.0, 0.0)) if sh_rgb is not None else None,
                volumetric=float(ld.get("volumetric", 0.0)),
                rim_power=float(ld.get("rim_power", 2.6)),
                rim_preserve_lines=bool(ld.get("rim_preserve_lines", True)),
                keyframes=dict(ld.get("keyframes", {}) or {}),
                portal_quad=[[float(pt[0]), float(pt[1])] for pt in portal_q] if portal_q else None,
                sweep_anchor=ld.get("sweep_anchor", ld.get("light_sweep_anchor")),
                sweep_side=str(ld.get("sweep_side", "left")),
                sweep_softness_px=float(ld.get("sweep_softness_px", 28.0)),
            )
        )

    color_grade = _parse_color_grade(data.get("color_grade"), base_dir)
    lens = _parse_lens(data.get("lens"))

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
        elif "sample" in st_copy:
            st_copy["sample"] = resolve_path(st_copy["sample"], base_dir)
        sfx_tracks.append(st_copy)
    foley_events = []
    for fe in au.get("foley_events", []) or []:
        fe_copy = dict(fe)
        if "sample" in fe_copy:
            fe_copy["sample"] = resolve_path(fe_copy["sample"], base_dir)
        elif "path" in fe_copy:
            fe_copy["path"] = resolve_path(fe_copy["path"], base_dir)
        foley_events.append(fe_copy)

    audio = AudioConfig(
        dialogue_tracks=dialogue_tracks,
        ambience_kind=au.get("ambience_kind"),
        ambience_gain=float(au.get("ambience_gain", 1.0)),
        sfx_tracks=sfx_tracks,
        foley_events=foley_events,
        sample_rate=int(au.get("sample_rate", 44100)),
        channels=int(au.get("channels", 1)),
        target_lufs=float(au.get("target_lufs", -16.0)),
        aac_bitrate=str(au.get("aac_bitrate", "192k")),
        duck_ambience_db=float(au.get("duck_ambience_db", -4.0)),
        soft_knee_compressor=dict(au.get("soft_knee_compressor", {}) or {}),
        loudnorm_mode=str(au.get("loudnorm_mode", "two_pass")),
        auto_level_transients=bool(au.get("auto_level_transients", False)),
        dynamic_jump_warn_db=float(au.get("dynamic_jump_warn_db", 20.0)),
        skip_loudnorm=bool(au.get("skip_loudnorm", False)),
    )

    lb = _parse_light_blockout(data.get("light_blockout"))
    exp_ld = data.get("expected_light_dir")
    exp_ld_tuple = _tuple3(exp_ld, (0.55, 0.75, 0.65)) if exp_ld is not None else None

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
        light_blockout=lb,
        lighting_strength=float(data.get("lighting_strength", 1.0)),
        depth_composite=bool(data.get("depth_composite", False)),
        color_grade=color_grade,
        lens=lens,
        audio=audio,
        expected_light_dir=exp_ld_tuple,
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

    # Support either `color_lock:` or `shot_grade:` alias
    cl_raw = data.get("color_lock") or data.get("shot_grade")
    color_lock = _parse_color_grade(cl_raw, base_dir) if cl_raw else None
    ll_raw = data.get("lens_lock")
    lens_lock = _parse_lens(ll_raw) if ll_raw else None
    lb = _parse_light_blockout(data.get("light_blockout"))

    return SequenceConfig(
        shots=shots,
        ambience_spans=list(data.get("ambience_spans", []) or []),
        color_lock=color_lock,
        lens_lock=lens_lock,
        light_blockout=lb,
        target_lufs=float(data.get("target_lufs", -16.0)),
        loudnorm_mode=str(data.get("loudnorm_mode", "two_pass")),
        channels=int(data.get("channels", 1)),
        crf=int(data.get("crf", 15)),
        preset=str(data.get("preset", "medium")),
        fps=int(data.get("fps", 24)),
        width=int(data.get("width", 1920)),
        height=int(data.get("height", 1080)),
    )
