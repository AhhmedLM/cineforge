"""Preflight manifest validation, typo detection, asset/alpha checks, and JSON Schema export."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..cinema.motion import EASING_PRESETS, KeyframeTrack, VectorKeyframeTrack, normalize_ease_spec
from .config import (
    load_manifest,
    parse_pose_scene,
    parse_sequence_config,
    parse_shot_config,
    resolve_path,
)
from .types import CineForgeError, ValidationError

_SHOT_TOP_KEYS = {
    "duration", "bg_clean", "master", "bg_z_depth", "bg_depth_map", "bg_normal_map",
    "bg_horizon_y", "width", "height", "fps", "crf", "preset", "backend", "workers",
    "characters", "props", "camera_motion", "lights", "light_blockout", "lighting_strength",
    "depth_composite", "color_grade", "lens", "audio", "expected_light_dir",
}

_POSE_TOP_KEYS = {
    "camera", "characters", "outputs", "key_light_dir", "light_blockout",
    "show_ground_grid", "grid_extent_m", "grid_step_m", "background_color",
    "duration", "fps", "fps_sample", "camera_keyframes",
}

_SEQ_TOP_KEYS = {
    "shots", "ambience_spans", "color_lock", "shot_grade", "lens_lock", "light_blockout",
    "target_lufs", "loudnorm_mode", "channels", "crf", "preset", "fps", "width", "height",
}

_CHAR_KEYS = {
    "name", "char_rgba", "master", "z_depth", "rig", "visemes", "eyes_closed", "audio",
    "lead_in", "shadow_ellipse", "motion", "mesh_deform", "depth_map", "normal_map",
    "pose_depth_map", "pose_normal_map", "pose_map", "poses_dir", "pose_images",
    "ground_y", "casts_shadow", "contact_socket_mode", "motion_blur",
}

_PROP_KEYS = {
    "name", "image", "z_depth", "opacity", "offset", "scale", "rotation_deg", "pivot",
    "casts_shadow", "ground_y", "motion", "keyframes", "hinged", "motion_blur",
    "depth_map", "normal_map",
}

_LIGHT_KEYS = {
    "kind", "name", "color_kelvin", "color_rgb", "intensity", "direction", "position",
    "target", "radius", "inner_cone_deg", "outer_cone_deg", "flicker_amp", "flicker_hz",
    "flicker_seed", "cast_shadow", "shadow_opacity", "shadow_softness", "shadow_color_rgb",
    "volumetric", "rim_power", "rim_preserve_lines", "keyframes", "portal_quad",
    "sweep_anchor", "light_sweep_anchor", "sweep_side", "sweep_softness_px",
}

_AUDIO_KEYS = {
    "dialogue_tracks", "ambience_kind", "ambience_gain", "sfx_tracks", "foley_events",
    "sample_rate", "channels", "target_lufs", "aac_bitrate", "duck_ambience_db",
    "soft_knee_compressor", "loudnorm_mode", "auto_level_transients",
    "dynamic_jump_warn_db", "skip_loudnorm",
}

_COLOR_KEYS = {
    "tone_mapper", "preset", "lut_path", "lut_strength", "exposure", "contrast", "saturation",
    "lift", "gamma", "gain", "halation_strength", "halation_threshold", "halation_radius",
    "grain_strength", "grain_size", "color_match_ref", "color_match_strength", "keyframes",
}

_LENS_KEYS = {
    "vignette_strength", "vignette_softness", "handheld_amp_px", "handheld_freq_hz",
    "handheld_seed", "breathing_amp", "dof_enabled", "focus_depth", "dof_aperture", "keyframes",
}


@dataclass
class ValidationReport:
    """Structured preflight manifest validation result for AI agents."""

    kind: str
    status: str  # pass | warn | fail
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def _check_unknown_keys(
    mapping: dict[str, Any],
    allowed: set[str],
    context: str,
    warnings: list[str],
) -> None:
    for k in mapping:
        if k not in allowed:
            close = difflib.get_close_matches(k, sorted(allowed), n=2)
            hint = f" (did you mean {close}?)" if close else ""
            warnings.append(f"Unknown key '{k}' in {context}{hint}")


def _check_keyframe_dict(
    kf_dict: dict[str, Any],
    duration: float | None,
    context: str,
    errors: list[str],
    warnings: list[str],
) -> None:
    for ch_name, entries in (kf_dict or {}).items():
        if not isinstance(entries, list) or not entries:
            errors.append(f"{context}.keyframes.{ch_name} must be a non-empty list of {{t, v, ease}} dicts")
            continue
        is_vec = isinstance(entries[0].get("v"), (list, tuple)) if isinstance(entries[0], dict) else False
        try:
            track: KeyframeTrack | VectorKeyframeTrack = (
                VectorKeyframeTrack(entries) if is_vec else KeyframeTrack(entries)
            )
            if track.has_trailing_ease:
                warnings.append(
                    f"{context}.keyframes.{ch_name}: 'ease' on the final keyframe has no effect "
                    "(KeyframeTrack uses outgoing easing on segment start keyframe)."
                )
            for kf in entries:
                if duration is not None and duration > 0:
                    t_val = float(kf["t"])
                    if t_val < -1e-6 or t_val > duration + 1e-4:
                        warnings.append(
                            f"{context}.keyframes.{ch_name}: keyframe t={t_val:.3f}s is outside [0, {duration:.3f}s]"
                        )
        except CineForgeError as exc:
            errors.append(f"{context}.keyframes.{ch_name}: {exc}")


def _check_rgba_asset(path: str, context: str, errors: list[str], warnings: list[str]) -> None:
    p = Path(path)
    if not p.exists():
        errors.append(f"{context}: missing RGBA file '{p}'")
        return
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        errors.append(f"{context}: failed to decode image '{p}'")
        return
    if img.ndim != 3 or img.shape[2] != 4:
        warnings.append(
            f"{context}: '{p.name}' has {img.shape[2] if img.ndim == 3 else 1} channels (expected 4-channel Native RGBA PNG)."
        )
        return
    alpha = img[:, :, 3]
    if int(np.min(alpha)) >= 250:
        # Check if user accidentally provided a green-screen chroma sheet
        bgr = img[:, :, :3]
        green_dom = (bgr[:, :, 1] > 180) & (bgr[:, :, 0] < 90) & (bgr[:, :, 2] < 90)
        if float(np.mean(green_dom)) > 0.15:
            warnings.append(
                f"{context}: '{p.name}' appears to use green-screen chroma (#00FF00) with opaque alpha; "
                "CineForge v8.0 requires Native RGBA transparent PNGs."
            )
        else:
            warnings.append(
                f"{context}: '{p.name}' has completely opaque alpha (min alpha={int(np.min(alpha))}); "
                "verify character isolation."
            )


def _detect_manifest_kind(data: dict[str, Any]) -> str:
    if "shots" in data:
        return "sequence"
    if "bg_clean" in data:
        return "shot"
    if "camera" in data or ("characters" in data and "bg_clean" not in data):
        return "pose"
    return "shot"


def validate_manifest(
    manifest: str | Path | dict[str, Any],
    kind: str = "auto",
    base_dir: Path | None = None,
    check_assets: bool = True,
) -> ValidationReport:
    """
    Validate a CineForge pose, shot, or sequence manifest before rendering:
      - Checks unknown YAML/JSON keys with close-match typo suggestions
      - Validates easing presets and custom 4-float cubic-bezier coordinates
      - Warns on trailing-keyframe ease or out-of-range timestamps
      - Verifies asset existence and Native RGBA transparency on character/prop PNGs
    """
    if isinstance(manifest, (str, Path)):
        mpath = Path(manifest)
        data = load_manifest(mpath)
        if base_dir is None:
            base_dir = mpath.parent
    else:
        data = manifest

    resolved_kind = _detect_manifest_kind(data) if kind == "auto" else kind.lower()
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}

    if resolved_kind == "shot":
        _check_unknown_keys(data, _SHOT_TOP_KEYS, "shot", warnings)
        try:
            cfg = parse_shot_config(data, base_dir=base_dir, load_external_rigs=check_assets)
            stats["duration_s"] = cfg.duration
            stats["total_frames"] = max(1, int(round(cfg.duration * cfg.fps)))
            stats["characters"] = len(cfg.characters)
            stats["props"] = len(cfg.props)
            stats["lights"] = len(cfg.lights)
        except CineForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)

        if check_assets and not Path(cfg.bg_clean).exists():
            errors.append(f"shot.bg_clean: file not found '{cfg.bg_clean}'")

        # Camera motion easing & keyframes
        cm = data.get("camera_motion") or {}
        if "ease" in cm:
            try:
                normalize_ease_spec(cm["ease"])
            except ValidationError as exc:
                errors.append(f"camera_motion.ease: {exc}")
        if isinstance(cm.get("keyframes"), dict):
            _check_keyframe_dict(cm["keyframes"], cfg.duration, "camera_motion", errors, warnings)

        # Characters
        for i, c_raw in enumerate(data.get("characters") or []):
            _check_unknown_keys(c_raw, _CHAR_KEYS, f"characters[{i}]", warnings)
        for i, c in enumerate(cfg.characters):
            if check_assets and c.char_rgba:
                _check_rgba_asset(c.char_rgba, f"characters[{i}] ({c.name})", errors, warnings)
            if check_assets and c.pose_map and not Path(c.pose_map).exists():
                errors.append(f"characters[{i}].pose_map: file not found '{c.pose_map}'")
            if isinstance(c.motion.get("keyframes"), dict):
                _check_keyframe_dict(c.motion["keyframes"], cfg.duration, f"characters[{i}].motion", errors, warnings)
            if "beat_ease" in c.motion:
                try:
                    normalize_ease_spec(c.motion["beat_ease"])
                except ValidationError as exc:
                    errors.append(f"characters[{i}].motion.beat_ease: {exc}")

        # Props
        prop_names = {p.name for p in cfg.props}
        for i, p_raw in enumerate(data.get("props") or []):
            _check_unknown_keys(p_raw, _PROP_KEYS, f"props[{i}]", warnings)
        for i, p in enumerate(cfg.props):
            if check_assets:
                _check_rgba_asset(p.image, f"props[{i}] ({p.name})", errors, warnings)
            if p.keyframes:
                _check_keyframe_dict(p.keyframes, cfg.duration, f"props[{i}] ({p.name})", errors, warnings)
            if p.hinged and isinstance(p.hinged.get("keyframes"), dict):
                _check_keyframe_dict(p.hinged["keyframes"], cfg.duration, f"props[{i}].hinged", errors, warnings)

        # Lights
        for i, l_raw in enumerate(data.get("lights") or []):
            _check_unknown_keys(l_raw, _LIGHT_KEYS, f"lights[{i}]", warnings)
        for i, lt in enumerate(cfg.lights):
            if lt.keyframes:
                _check_keyframe_dict(lt.keyframes, cfg.duration, f"lights[{i}]", errors, warnings)
            if lt.sweep_anchor:
                anchor_prop = lt.sweep_anchor.split(".", 1)[0]
                if anchor_prop not in prop_names:
                    errors.append(
                        f"lights[{i}].sweep_anchor references unknown prop '{anchor_prop}' (defined props: {sorted(prop_names)})"
                    )

        # Color grade, Lens, Audio
        if isinstance(data.get("color_grade"), dict):
            _check_unknown_keys(data["color_grade"], _COLOR_KEYS, "color_grade", warnings)
            if cfg.color_grade.keyframes:
                _check_keyframe_dict(cfg.color_grade.keyframes, cfg.duration, "color_grade", errors, warnings)
            if check_assets and cfg.color_grade.lut_path and not Path(cfg.color_grade.lut_path).exists():
                errors.append(f"color_grade.lut_path: file not found '{cfg.color_grade.lut_path}'")
            if check_assets and cfg.color_grade.color_match_ref and not Path(cfg.color_grade.color_match_ref).exists():
                errors.append(f"color_grade.color_match_ref: file not found '{cfg.color_grade.color_match_ref}'")
        if isinstance(data.get("lens"), dict):
            _check_unknown_keys(data["lens"], _LENS_KEYS, "lens", warnings)
            if cfg.lens.keyframes:
                _check_keyframe_dict(cfg.lens.keyframes, cfg.duration, "lens", errors, warnings)
        if isinstance(data.get("audio"), dict):
            _check_unknown_keys(data["audio"], _AUDIO_KEYS, "audio", warnings)
            if check_assets:
                for idx, ev in enumerate(cfg.audio.foley_events):
                    sp = ev.get("sample") or ev.get("path")
                    if not sp:
                        errors.append(f"audio.foley_events[{idx}] missing 'sample' path")
                    elif not Path(sp).exists():
                        errors.append(f"audio.foley_events[{idx}]: missing audio file '{sp}'")
                for idx, st in enumerate(cfg.audio.sfx_tracks):
                    sp = st.get("path") or st.get("sample")
                    if sp and not Path(sp).exists():
                        errors.append(f"audio.sfx_tracks[{idx}]: missing audio file '{sp}'")

    elif resolved_kind == "pose":
        _check_unknown_keys(data, _POSE_TOP_KEYS, "pose", warnings)
        try:
            pcfg = parse_pose_scene(data)
            stats["characters"] = len(pcfg.characters)
            stats["duration_s"] = pcfg.duration
            stats["fps_sample"] = pcfg.fps_sample
            if pcfg.duration > 0:
                stats["estimated_sample_frames"] = max(1, int(round(pcfg.duration * pcfg.fps_sample)))
        except CineForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)

        if pcfg.camera_keyframes:
            _check_keyframe_dict(pcfg.camera_keyframes, pcfg.duration or None, "camera_keyframes", errors, warnings)
        for i, c in enumerate(pcfg.characters):
            if c.keyframes:
                _check_keyframe_dict(c.keyframes, pcfg.duration or None, f"characters[{i}] ({c.name})", errors, warnings)

    elif resolved_kind == "sequence":
        _check_unknown_keys(data, _SEQ_TOP_KEYS, "sequence", warnings)
        try:
            scfg = parse_sequence_config(data, base_dir=base_dir)
            stats["shots"] = len(scfg.shots)
        except CineForgeError as exc:
            errors.append(str(exc))
            return ValidationReport(kind=resolved_kind, status="fail", errors=errors, warnings=warnings, stats=stats)

        for idx, sh in enumerate(scfg.shots):
            if check_assets:
                if sh.get("video") and not Path(sh["video"]).exists():
                    errors.append(f"shots[{idx}].video: file not found '{sh['video']}'")
                if sh.get("manifest"):
                    mp = resolve_path(sh["manifest"], base_dir)
                    if mp and not Path(mp).exists():
                        errors.append(f"shots[{idx}].manifest: file not found '{mp}'")
    else:
        errors.append(f"Unsupported manifest kind '{resolved_kind}'. Expected: pose | shot | sequence")

    status = "fail" if errors else ("warn" if warnings else "pass")
    return ValidationReport(kind=resolved_kind, status=status, errors=errors, warnings=warnings, stats=stats)


def export_json_schema(kind: str) -> dict[str, Any]:
    """Return a concise, AI-readable JSON Schema describing a CineForge v8.0 manifest."""
    k = kind.strip().lower()
    ease_schema = {
        "oneOf": [
            {"type": "string", "enum": list(EASING_PRESETS)},
            {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        ],
        "description": "Named preset or 4-float cubic-bezier [p1x, p1y, p2x, p2y] with p1x,p2x in [0,1].",
    }
    keyframe_list = {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["t", "v"],
            "properties": {
                "t": {"type": "number"},
                "v": {"oneOf": [{"type": "number"}, {"type": "array", "items": {"type": "number"}}]},
                "ease": ease_schema,
            },
        },
    }
    if k == "shot":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "CineForge v8.0 Shot Manifest",
            "type": "object",
            "required": ["duration", "bg_clean"],
            "properties": {
                "duration": {"type": "number", "exclusiveMinimum": 0},
                "bg_clean": {"type": "string"},
                "master": {"type": "string"},
                "width": {"type": "integer", "default": 1920},
                "height": {"type": "integer", "default": 1080},
                "fps": {"type": "integer", "default": 24},
                "depth_composite": {"type": "boolean", "default": False},
                "light_blockout": {"type": "object"},
                "characters": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_CHAR_KEYS)}}},
                "props": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_PROP_KEYS)}}},
                "lights": {"type": "array", "items": {"type": "object", "properties": {k_: {} for k_ in sorted(_LIGHT_KEYS)}}},
                "color_grade": {"type": "object", "properties": {k_: {} for k_ in sorted(_COLOR_KEYS)}},
                "lens": {"type": "object", "properties": {k_: {} for k_ in sorted(_LENS_KEYS)}},
                "audio": {"type": "object", "properties": {k_: {} for k_ in sorted(_AUDIO_KEYS)}},
                "camera_motion": {
                    "type": "object",
                    "properties": {
                        "z0": {"type": "number"},
                        "z1": {"type": "number"},
                        "c0": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "c1": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                        "ease": ease_schema,
                        "parallax": {"type": "number"},
                        "keyframes": {"type": "object", "additionalProperties": keyframe_list},
                    },
                },
            },
        }
    if k == "pose":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "CineForge v8.0 Pose / Timeline Manifest",
            "type": "object",
            "required": ["characters"],
            "properties": {
                "duration": {"type": "number", "default": 0.0, "description": ">0 enables 3D timeline for pose-dedup & animatic"},
                "fps": {"type": "integer", "default": 24},
                "fps_sample": {"type": "integer", "default": 12},
                "camera": {"type": "object"},
                "camera_keyframes": {"type": "object", "additionalProperties": keyframe_list},
                "light_blockout": {
                    "type": "object",
                    "properties": {
                        "world_dir": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                        "azimuth_deg": {"type": "number"},
                        "elevation_deg": {"type": "number"},
                        "color_kelvin": {"type": "number"},
                        "ambient_kelvin": {"type": "number"},
                        "show_arrow": {"type": "boolean"},
                    },
                },
                "characters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "preset": {"type": "string"},
                            "proportions": {},
                            "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "rotation_deg": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                            "lock_feet_to_ground": {"oneOf": [{"type": "boolean"}, {"type": "string", "enum": ["pin", "clamp", "off"]}]},
                            "joint_rotations": {"type": "object"},
                            "ik_targets": {"type": "object"},
                            "keyframes": {"type": "object", "additionalProperties": keyframe_list},
                            "contacts": {"type": "array", "items": {"type": "object"}},
                        },
                    },
                },
                "outputs": {"type": "array", "items": {"type": "string"}},
            },
        }
    if k == "sequence":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "CineForge v8.0 Sequence Assembly Manifest",
            "type": "object",
            "required": ["shots"],
            "properties": {
                "shots": {"type": "array", "items": {"type": "object"}},
                "color_lock": {"type": "object", "description": "Alias: shot_grade. Unified grade across all shots."},
                "lens_lock": {"type": "object"},
                "light_blockout": {"type": "object"},
                "ambience_spans": {"type": "array", "items": {"type": "object"}},
                "target_lufs": {"type": "number", "default": -16.0},
                "loudnorm_mode": {"type": "string", "enum": ["two_pass", "single_pass", "off"]},
                "channels": {"type": "integer", "enum": [1, 2]},
            },
        }
    if k == "pose_map":
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "CineForge v8.0 pose_map.json Schema",
            "type": "object",
            "required": ["schema_version", "fps", "total_frames", "resolution", "characters"],
            "properties": {
                "schema_version": {"type": "string", "const": "8.0"},
                "fps": {"type": "integer"},
                "fps_sample": {"type": "integer"},
                "total_frames": {"type": "integer"},
                "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "light_blockout": {"type": "object"},
                "characters": {"type": "object"},
            },
        }
    raise ValidationError(f"Unknown schema kind '{kind}'. Expected: pose | shot | sequence | pose_map")
