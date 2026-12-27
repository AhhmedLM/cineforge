"""Optional pluggable SoniForge audio bridge and frame-locked CineForge audio spotting."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import dump_manifest, load_manifest, resolve_path
from ..core.types import AudioConfig, RenderError, ValidationError


def is_soniforge_available() -> bool:
    """Return True if the optional `soniforge` audio engine package is importable."""
    try:
        importlib.import_module("soniforge")
        return True
    except ImportError:
        return False


def get_soniforge_version() -> str | None:
    """Return installed SoniForge version string, or None if not installed."""
    try:
        mod = importlib.import_module("soniforge")
        return str(getattr(mod, "__version__", "unknown"))
    except ImportError:
        return None


def get_soniforge_presets() -> dict[str, Any]:
    """Return SoniForge preset lists if installed, else empty mapping."""
    if not is_soniforge_available():
        return {}
    sf = importlib.import_module("soniforge")
    return {
        "sfx_presets": sorted(sf.SFX_PRESETS),
        "sfx_categories": sf.SFX_CATEGORIES,
        "soundscapes": sorted(sf.SOUNDSCAPE_PRESETS),
        "rooms": sorted(sf.ROOM_PRESETS),
        "voice_fx": list(sf.VOICE_FX_PRESETS),
        "mastering_presets": sorted(sf.MASTERING_PRESETS),
    }


def _event_uses_soniforge(ev: dict[str, Any]) -> bool:
    return bool(
        ev.get("sfx")
        or ev.get("layers")
        or ev.get("recipe")
        or (ev.get("provider") and str(ev.get("provider")).lower() not in ("sample", ""))
    )


def uses_soniforge_features(audio_cfg: AudioConfig) -> bool:
    """Return True if AudioConfig requests any SoniForge capability."""
    if (
        audio_cfg.soniforge_manifest
        or audio_cfg.soundscape
        or audio_cfg.room_preset
        or audio_cfg.voice_fx
        or audio_cfg.export_stems_dir
    ):
        return True
    for ev in list(audio_cfg.foley_events) + list(audio_cfg.sfx_tracks):
        if _event_uses_soniforge(ev):
            return True
    return False


def _require_soniforge(feature_desc: str) -> Any:
    try:
        return importlib.import_module("soniforge")
    except ImportError as exc:
        raise ValidationError(
            f"Audio configuration uses SoniForge feature ({feature_desc}), but 'soniforge' is not installed. "
            "Install it via `pip install soniforge` or `pip install cineforge[audio]`."
        ) from exc


def render_audio_via_soniforge(
    duration: float,
    audio_cfg: AudioConfig,
    character_dialogues: list[tuple[str, float]] | None = None,
    out_wav: str | Path | None = None,
    diagnostics_out: list[Any] | None = None,
) -> np.ndarray | None:
    """
    Render CineForge shot audio through SoniForge's 5-bus physical synthesis,
    3D spatialization, convolution reverb, voice FX, and sidechain ducking engine.
    """
    from .mixer import (
        AudioDiagnostics,
        analyze_audio_dynamics,
        assert_finite_audio,
        write_wav_pcm16,
    )

    sf = _require_soniforge("soniforge audio bridge")
    sr = int(audio_cfg.sample_rate)
    channels = 2 if int(audio_cfg.channels) >= 2 else 1

    try:
        if audio_cfg.soniforge_manifest:
            mpath = Path(audio_cfg.soniforge_manifest)
            raw_doc = sf.load_manifest(mpath)
            raw_doc["duration"] = float(duration)
            raw_doc["sample_rate"] = sr
            raw_doc["channels"] = channels
            scene_cfg = sf.parse_scene_audio(raw_doc, base_dir=mpath.parent)
        else:
            # Build SoniForge scene dict dynamically from CineForge AudioConfig fields
            dialogue_entries: list[dict[str, Any]] = []
            default_vfx = audio_cfg.voice_fx or "voice_clean"
            for path, start_s in character_dialogues or []:
                if path:
                    dialogue_entries.append({"path": str(path), "at": float(start_s), "voice_fx": default_vfx})
            for dt in audio_cfg.dialogue_tracks:
                p_path = dt.get("path") or dt.get("sample")
                if p_path:
                    entry = {
                        "path": str(p_path),
                        "at": float(dt.get("at", dt.get("start_s", 0.0))),
                        "pan": float(dt.get("pan", 0.0)),
                        "voice_fx": dt.get("voice_fx", default_vfx),
                    }
                    if "gain_db" in dt:
                        entry["gain_db"] = float(dt["gain_db"])
                    dialogue_entries.append(entry)

            foley_list: list[dict[str, Any]] = []
            for idx, ev in enumerate(audio_cfg.foley_events):
                ev_c = dict(ev)
                ev_c.setdefault("variation", idx)
                foley_list.append(ev_c)

            sfx_list: list[dict[str, Any]] = []
            for idx, ev in enumerate(audio_cfg.sfx_tracks):
                ev_c = dict(ev)
                ev_c.setdefault("variation", idx)
                sfx_list.append(ev_c)

            sc_spec: Any = audio_cfg.soundscape
            if sc_spec is None and audio_cfg.ambience_kind:
                # Map CineForge legacy ambience_kind cleanly into SoniForge soundscape
                gain_db = -14.0 if audio_cfg.ambience_gain >= 0.8 else -18.0
                sc_spec = {"kind": str(audio_cfg.ambience_kind), "gain_db": gain_db}
            elif isinstance(sc_spec, str):
                sc_spec = {"kind": sc_spec, "gain_db": -14.0}

            room_spec: Any = None
            if audio_cfg.room_preset:
                room_spec = {"preset": str(audio_cfg.room_preset), "wet_mix": float(audio_cfg.room_mix)}

            scene_doc: dict[str, Any] = {
                "duration": float(duration),
                "sample_rate": sr,
                "channels": channels,
                "soundscape": sc_spec,
                "room": room_spec,
                "dialogue": dialogue_entries,
                "foley": foley_list,
                "sfx": sfx_list,
                "mastering": {
                    "preset": "cinema_stream",
                    "target_lufs": float(audio_cfg.target_lufs),
                    "loudnorm_mode": str(audio_cfg.loudnorm_mode),
                    "duck_dialogue_db": float(audio_cfg.duck_ambience_db),
                    "soft_knee_compressor": dict(audio_cfg.soft_knee_compressor or {}),
                    "skip_loudnorm": True,  # CineForge mux_video_and_audio owns final 2-pass loudnorm
                },
                "export_stems_dir": audio_cfg.export_stems_dir,
                "allow_dry_scene": True,
            }
            scene_cfg = sf.parse_scene_audio(scene_doc)

        # Also merge character dialogues into manifest mode if manifest omitted them
        if audio_cfg.soniforge_manifest and character_dialogues and not scene_cfg.dialogue:
            default_vfx = audio_cfg.voice_fx or "voice_clean"
            for path, start_s in character_dialogues:
                if path:
                    scene_cfg.dialogue.append(
                        sf.DialogueTrackSpec(path=str(path), at=float(start_s), voice_fx=default_vfx)
                    )

        mix_res = sf.mix_scene_buses(scene_cfg)
    except sf.ValidationError as exc:
        raise ValidationError(str(exc)) from exc
    except sf.SoniForgeError as exc:
        raise RenderError(str(exc)) from exc
    if not mix_res.has_audio:
        return None

    mix = np.asarray(mix_res.master, dtype=np.float32)
    assert_finite_audio(mix, context="SoniForge bridge mix")

    # Export optional isolated stems if requested
    if audio_cfg.export_stems_dir:
        sdir = Path(audio_cfg.export_stems_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        for sname, sbuf in mix_res.stems.items():
            if float(np.max(np.abs(sbuf))) > 1e-6:
                sf.write_wav_pcm24(sdir / f"{sname}.wav", sbuf, sr=sr)

    diag: AudioDiagnostics = analyze_audio_dynamics(
        mix, sr=sr, jump_warn_db=audio_cfg.dynamic_jump_warn_db
    )
    if diagnostics_out is not None:
        diagnostics_out.append(diag)

    if out_wav is not None:
        write_wav_pcm16(out_wav, mix, sr=sr)
    return mix


def render_sequence_soundscapes_via_soniforge(
    total_dur: float,
    soundscape_spans: list[dict[str, Any]],
    out_wav: str | Path,
    sr: int = 44100,
    channels: int = 2,
) -> Path:
    """Render sequence-wide multi-layer soundscape spans via SoniForge for assemble_sequence."""
    sf = _require_soniforge("sequence soundscape_spans")
    spans = [
        sf.SoundscapeSpanSpec(
            kind=str(s.get("kind", s.get("preset", "room_tone_quiet"))),
            start=float(s.get("start", 0.0)),
            end=float(s.get("end", total_dur)),
            gain_db=float(s.get("gain_db", -14.0)),
            density=float(s.get("density", 1.0)),
            brightness=float(s.get("brightness", 0.5)),
            stereo_width=float(s.get("stereo_width", 1.0)),
            crossfade_s=float(s.get("crossfade_s", 0.5)),
            seed=int(s.get("seed", 2026)),
        )
        for s in soundscape_spans
    ]
    buf = sf.generate_soundscape_spans(total_dur, spans, sr=sr)
    out_arr = sf.core.audio_io.ensure_channels(buf, 2 if channels >= 2 else 1)
    return sf.write_wav_pcm16(out_wav, out_arr, sr=sr)


def render_sequence_master_via_soniforge(
    manifest_path: str | Path,
    out_wav: str | Path,
    sr: int = 44100,
    channels: int = 2,
) -> Path:
    """Render a dedicated sequence-level SoniForge audio master manifest for assemble_sequence."""
    sf = _require_soniforge("sequence audio_master_manifest")
    mp = Path(manifest_path)
    data = sf.load_manifest(mp)
    data["sample_rate"] = sr
    data["channels"] = 2 if channels >= 2 else 1
    if "scenes" in data:
        sc = sf.parse_sequence_audio(data, base_dir=mp.parent)
        sc.mastering.skip_loudnorm = True
        res = sf.render_sequence(sc, out_path=out_wav)
        return Path(res.output_path)
    sc_cfg = sf.parse_scene_audio(data, base_dir=mp.parent)
    sc_cfg.mastering.skip_loudnorm = True
    res = sf.render_scene(sc_cfg, out_path=out_wav)
    return Path(res.output_path)


def validate_soniforge_audio_config(
    audio_cfg: AudioConfig,
    duration: float,
    check_assets: bool,
    errors: list[str],
    warnings: list[str],
) -> None:
    """Validate SoniForge-specific fields inside a CineForge shot manifest."""
    if not uses_soniforge_features(audio_cfg):
        return
    if not is_soniforge_available():
        errors.append(
            "audio uses SoniForge features (soniforge_manifest / soundscape / room_preset / voice_fx / sfx:) "
            "but 'soniforge' is not installed. Run `pip install soniforge` or `pip install cineforge[audio]`."
        )
        return

    sf = importlib.import_module("soniforge")
    if audio_cfg.soniforge_manifest:
        mp = Path(audio_cfg.soniforge_manifest)
        if check_assets and not mp.exists():
            errors.append(f"audio.soniforge_manifest: file not found '{mp}'")
        elif mp.exists():
            rep = sf.validate_manifest(mp, kind="scene", check_assets=check_assets)
            for e in rep.errors:
                errors.append(f"audio.soniforge_manifest: {e}")
            for w in rep.warnings:
                warnings.append(f"audio.soniforge_manifest: {w}")

    if audio_cfg.soundscape:
        sc_name = audio_cfg.soundscape.get("kind", "") if isinstance(audio_cfg.soundscape, dict) else str(audio_cfg.soundscape)
        valid_sc = set(sf.SOUNDSCAPE_PRESETS) | {"rain_soft", "night_air"}
        if sc_name.strip().lower() not in valid_sc:
            errors.append(
                f"audio.soundscape: unknown preset '{sc_name}'. Available: {sorted(sf.SOUNDSCAPE_PRESETS)}"
            )

    if audio_cfg.room_preset and audio_cfg.room_preset.strip().lower() not in sf.ROOM_PRESETS:
        errors.append(
            f"audio.room_preset: unknown room '{audio_cfg.room_preset}'. Available: {sorted(sf.ROOM_PRESETS)}"
        )

    if audio_cfg.voice_fx:
        vname = audio_cfg.voice_fx.get("preset", "") if isinstance(audio_cfg.voice_fx, dict) else str(audio_cfg.voice_fx)
        if vname.strip().lower() not in sf.VOICE_FX_PRESETS:
            errors.append(
                f"audio.voice_fx: unknown voice_fx '{vname}'. Available: {list(sf.VOICE_FX_PRESETS)}"
            )

    for bucket_name, items in (("foley_events", audio_cfg.foley_events), ("sfx_tracks", audio_cfg.sfx_tracks)):
        for idx, ev in enumerate(items):
            if ev.get("sfx"):
                sname = str(ev["sfx"]).strip().lower()
                if sname not in sf.SFX_PRESETS:
                    errors.append(f"audio.{bucket_name}[{idx}].sfx: unknown SoniForge preset '{sname}'")
            elif ev.get("layers"):
                rep = sf.validate_manifest(
                    {"name": f"{bucket_name}_{idx}", "layers": ev["layers"]},
                    kind="sfx",
                    check_assets=check_assets,
                )
                for e in rep.errors:
                    errors.append(f"audio.{bucket_name}[{idx}]: {e}")
                for w in rep.warnings:
                    warnings.append(f"audio.{bucket_name}[{idx}]: {w}")


def spot_cineforge_audio(
    input_path: str | Path,
    out_manifest: str | Path | None = None,
    surface: str = "concrete",
    room_preset: str | None = None,
    soundscape: str | None = None,
) -> dict[str, Any]:
    """
    Auto-spot footsteps (from pose_map.json feet_contact rising edges), HingedPlane door swings/slams,
    character screen-X stereo panning, and dialogue into a ready-to-validate SoniForge YAML manifest.
    Delegates to `soniforge.spot_from_cineforge` when installed, with a pure-CineForge fallback so
    `cineforge audio-spot` works even before SoniForge is installed.
    """
    if is_soniforge_available():
        sf = importlib.import_module("soniforge")
        return sf.spot_from_cineforge(
            input_path,
            out_manifest=out_manifest,
            surface=surface,
            room_preset=room_preset,
            soundscape=soundscape,
        )

    # Pure-CineForge lightweight spotting fallback (generates identical SoniForge-compatible YAML)
    p = Path(input_path)
    data = load_manifest(p)
    base_dir = p.parent
    surf = surface.strip().lower()
    step_preset = f"footstep_{surf}"
    foley: list[dict[str, Any]] = []
    sfx: list[dict[str, Any]] = []
    dialogue: list[dict[str, Any]] = []

    def _spot_pm(pm_doc: dict[str, Any], z_depth: float = 1.0) -> float:
        fps = max(1, int(pm_doc.get("fps", 24)))
        res = pm_doc.get("resolution") or [1920, 1080]
        w = float(res[0]) if res else 1920.0
        dur_local = float(pm_doc.get("total_frames", 0)) / float(fps)
        var_i = len(foley)
        for cname, cdata in (pm_doc.get("characters") or {}).items():
            frames = cdata.get("frames") or []
            prev_l, prev_r = False, False
            last_t = -1.0
            for idx, fr in enumerate(frames):
                t = float(fr.get("time_s", idx / float(fps)))
                dur_local = max(dur_local, t + 1.0 / fps)
                fc = fr.get("feet_contact") or {}
                cur_l, cur_r = bool(fc.get("left", False)), bool(fc.get("right", False))
                if ((cur_l and not prev_l) or (cur_r and not prev_r)) and (t - last_t) >= 0.11:
                    rx = float(fr.get("root_x", w * 0.5))
                    pan = round(max(-0.85, min(0.85, ((rx / max(1.0, w)) * 2.0 - 1.0) * 0.85)), 3)
                    foley.append(
                        {
                            "at": round(t, 4),
                            "sfx": step_preset,
                            "gain_db": -4.0,
                            "pan": pan,
                            "distance_m": round(max(1.0, 1.4 + z_depth * 1.8), 2),
                            "variation": var_i,
                            "pitch_jitter_st": 0.45,
                            "timbre_jitter": 0.08,
                            "gain_jitter_db": 0.8,
                            "label": f"{cname}_step",
                        }
                    )
                    var_i += 1
                    last_t = t
                prev_l, prev_r = cur_l, cur_r
        return max(0.5, dur_local)

    if "schema_version" in data and isinstance(data.get("characters"), dict):
        duration = _spot_pm(data)
    elif "duration" in data or "bg_clean" in data:
        duration = float(data.get("duration", 3.0))
        for ch in data.get("characters") or []:
            if ch.get("pose_map"):
                pm_p = resolve_path(str(ch["pose_map"]), base_dir)
                if pm_p and Path(pm_p).exists():
                    _spot_pm(load_manifest(pm_p), z_depth=float(ch.get("z_depth", 1.0)))
            if ch.get("audio"):
                ap = resolve_path(str(ch["audio"]), base_dir)
                if ap:
                    dialogue.append(
                        {"path": ap, "at": float(ch.get("lead_in", 0.22)), "voice_fx": "voice_cinematic_warm"}
                    )
    else:
        raise RenderError(f"Unrecognized CineForge manifest for audio spotting: {p}")

    sc = soundscape or "room_tone_quiet"
    rm = room_preset or "small_room"
    manifest = {
        "duration": round(duration, 4),
        "sample_rate": 48000,
        "channels": 2,
        "soundscape": {"kind": sc, "gain_db": -16.0},
        "room": {"preset": rm, "wet_mix": 0.24},
        "dialogue": dialogue,
        "foley": sorted(foley, key=lambda e: float(e["at"])),
        "sfx": sfx,
        "cinema_fx": [],
        "mastering": {"preset": "cinema_stream", "target_lufs": -16.0, "loudnorm_mode": "two_pass", "duck_dialogue_db": -5.5},
        "metadata": {"spotted_from": str(p), "surface": surf, "engine": "cineforge-audio-spot"},
    }
    if out_manifest is not None:
        dump_manifest(out_manifest, manifest)
    return manifest
