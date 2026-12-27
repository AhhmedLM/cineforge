"""Tests for CineForge v8.1 pluggable SoniForge bridge (both standalone fallback and full live integration)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from cineforge.audio.editor import assemble_sequence
from cineforge.audio.mixer import mix_audio_tracks
from cineforge.audio.soniforge_bridge import (
    is_soniforge_available,
    spot_cineforge_audio,
    uses_soniforge_features,
)
from cineforge.cli import main as cli_main
from cineforge.core.config import dump_manifest, parse_shot_config
from cineforge.core.types import AudioConfig, SequenceConfig, ValidationError
from cineforge.core.validator import validate_manifest
from cineforge.pipeline import render_shot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from generate_demo_assets import build_demo_assets  # noqa: E402


def test_audio_spot_works_even_without_soniforge(tmp_path: Path, monkeypatch, capsys) -> None:
    """cineforge audio-spot must produce valid SoniForge manifests even when SoniForge is absent."""
    monkeypatch.setattr("cineforge.audio.soniforge_bridge.is_soniforge_available", lambda: False)
    frames = [
        {
            "frame": fi,
            "time_s": round(fi / 24.0, 4),
            "root_x": 300.0 + fi * 24.0,
            "foot_y": 930.0,
            "feet_contact": {"left": (fi % 12) in (0, 1, 2), "right": (fi % 12) in (6, 7, 8)},
        }
        for fi in range(36)
    ]
    pm_p = dump_manifest(
        tmp_path / "pose_map.json",
        {
            "schema_version": "8.0",
            "fps": 24,
            "total_frames": 36,
            "resolution": [1920, 1080],
            "characters": {"runner": {"unique_pose_count": 8, "frames": frames}},
        },
    )
    out_m = tmp_path / "spotted.yaml"
    rc = cli_main(["audio-spot", str(pm_p), "--out", str(out_m), "--surface", "wood"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["foley_events_spotted"] >= 4
    assert out_m.exists()

    # Clear actionable error if SoniForge keys are validated/rendered without soniforge installed
    shot_doc = {
        "duration": 1.5,
        "bg_clean": str(tmp_path / "bg.png"),
        "audio": {"soundscape": "night_city", "foley_events": [{"at": 0.2, "sfx": "door_wood_slam"}]},
    }
    rep = validate_manifest(shot_doc, kind="shot", check_assets=False)
    assert rep.status == "fail"
    assert any("pip install soniforge" in e for e in rep.errors)

    # Native CineForge audio MUST still work with zero SoniForge dependency
    native_cfg = AudioConfig(ambience_kind="desert_wind")
    assert uses_soniforge_features(native_cfg) is False
    mix = mix_audio_tracks(0.6, native_cfg)
    assert mix is not None and np.all(np.isfinite(mix))


@pytest.mark.skipif(not is_soniforge_available(), reason="soniforge optional package not installed")
def test_live_soniforge_inline_sfx_manifest_and_sequence_assembly(tmp_path: Path, capsys) -> None:
    """Full end-to-end joint CineForge + SoniForge test: audio-spot -> strict validate -> render -> assemble."""
    import soniforge as sf

    build_demo_assets(out_dir=tmp_path / "assets", width=640, height=360)

    # 1. Inline procedural SoniForge SFX + soundscape + room + voice_fx inside CineForge shot.yaml
    shot_dict = {
        "duration": 1.6,
        "bg_clean": "assets/bg_clean.png",
        "master": "assets/master.png",
        "width": 640,
        "height": 360,
        "fps": 24,
        "crf": 18,
        "preset": "ultrafast",
        "characters": [
            {
                "name": "hero",
                "char_rgba": "assets/char_rgba.png",
                "rig": "assets/rig.json",
                "audio": "assets/dialogue.wav",
            }
        ],
        "audio": {
            "channels": 2,
            "sample_rate": 48000,
            "soundscape": "rain_storm",
            "room_preset": "alley_slapback",
            "room_mix": 0.26,
            "voice_fx": "voice_cinematic_warm",
            "export_stems_dir": "out_stems",
            "foley_events": [
                {"at": 0.15, "sfx": "footstep_water", "pan": -0.35, "variation": 0, "pitch_jitter_st": 0.45, "gain_db": -3.5},
                {"at": 0.55, "sfx": "footstep_water", "pan": 0.0, "variation": 1, "pitch_jitter_st": 0.45, "gain_db": -3.5},
                {"at": 0.95, "sfx": "footstep_water", "pan": 0.35, "variation": 2, "pitch_jitter_st": 0.45, "gain_db": -3.5},
            ],
            "sfx_tracks": [
                {"at": 0.80, "sfx": "sword_unsheathe", "pan": 0.2, "gain_db": -2.5},
            ],
        },
    }
    shot_p = dump_manifest(tmp_path / "shot_inline.yaml", shot_dict)
    vrep = validate_manifest(shot_p, kind="shot")
    assert vrep.status == "pass", f"Expected strict pass, got {vrep}"

    shot_cfg = parse_shot_config(shot_dict, base_dir=tmp_path)
    out_mp4 = tmp_path / "shot_inline.mp4"
    res = render_shot(shot_cfg, out_mp4=out_mp4, qa_dir=tmp_path / "qa_inline", qa_frames=4)
    assert Path(res.output_mp4).exists()
    assert res.has_audio is True
    assert (tmp_path / "out_stems" / "foley.wav").exists()
    assert (tmp_path / "out_stems" / "ambience.wav").exists()

    # Inspect rendered CineForge MP4 directly with SoniForge Visual Audio QA!
    sf_qa = sf.inspect_audio(out_mp4, out_dir=tmp_path / "sf_audio_qa", target_lufs=-16.0)
    assert sf_qa.status != "fail"
    assert sf_qa.qa_sheet_path is not None and Path(sf_qa.qa_sheet_path).exists()

    # 2. Dedicated soniforge_manifest mode via spot_cineforge_audio
    spotted_p = tmp_path / "spotted_audio.yaml"
    spot_cineforge_audio(shot_p, out_manifest=spotted_p, surface="concrete", room_preset="alley_slapback", soundscape="night_city")
    assert sf.validate_manifest(spotted_p, kind="scene").status == "pass"

    shot_m_dict = dict(shot_dict)
    shot_m_dict["audio"] = {"soniforge_manifest": spotted_p.name, "channels": 2}
    shot_m_p = dump_manifest(tmp_path / "shot_manifest.yaml", shot_m_dict)
    assert validate_manifest(shot_m_p, kind="shot").status == "pass"

    # 3. Sequence assembly with SoniForge multi-layer soundscape_spans
    seq = SequenceConfig(
        shots=[
            {"video": str(out_mp4), "transition": "cut"},
            {"video": str(out_mp4), "transition": "crossfade", "transition_dur": 0.35},
        ],
        soundscape_spans=[{"start": 0.0, "end": 3.0, "kind": "cyberpunk_alley", "gain_db": -16.0}],
        channels=2,
        width=640,
        height=360,
        fps=24,
        preset="ultrafast",
        crf=18,
    )
    asm = assemble_sequence(seq, out_mp4=tmp_path / "film_sf.mp4")
    assert Path(asm.output_mp4).exists()

    # 4. cineforge presets exposes SoniForge catalog
    assert cli_main(["presets"]) == 0
    pre = json.loads(capsys.readouterr().out)
    assert pre["soniforge_installed"] is True
    assert len(pre["soniforge"]["sfx_presets"]) == 64

    # 5. Unknown SoniForge preset fails CineForge validation cleanly
    bad_shot = dict(shot_dict)
    bad_shot["audio"] = {"foley_events": [{"at": 0.2, "sfx": "totally_fake_sfx"}]}
    bad_rep = validate_manifest(bad_shot, kind="shot", check_assets=False)
    assert bad_rep.status == "fail"
    with pytest.raises(ValidationError):
        mix_audio_tracks(1.0, AudioConfig(foley_events=[{"at": 0.2, "sfx": "totally_fake_sfx"}]))
