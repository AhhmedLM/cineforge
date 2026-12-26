"""End-to-end tests for audio synthesis, mixing, shot rendering, QA inspection, CLI, and sequence assembly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cineforge.audio.ambience import generate_ambience_wav
from cineforge.audio.editor import assemble_sequence
from cineforge.cli import main as cli_main
from cineforge.core.config import dump_manifest, parse_shot_config
from cineforge.core.types import SequenceConfig
from cineforge.pipeline import render_shot

# Allow importing examples/generate_demo_assets.py in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from generate_demo_assets import build_demo_assets  # noqa: E402


def test_chunked_ambience_wav_generation(tmp_path) -> None:
    wav_p = generate_ambience_wav(
        total_dur=5.0,
        scene_spans=[(0.0, 2.5, "desert_wind"), (2.5, 5.0, "hearth_interior")],
        out_wav=tmp_path / "amb.wav",
    )
    assert wav_p.exists()
    assert wav_p.stat().st_size > 100_000


def test_end_to_end_shot_render_qa_and_sequence_assembly(tmp_path) -> None:
    assets_dir = build_demo_assets(out_dir=tmp_path / "assets", width=640, height=360)

    shot_dict = {
        "duration": 1.2,
        "bg_clean": "assets/bg_clean.png",
        "master": "assets/master.png",
        "width": 640,
        "height": 360,
        "fps": 24,
        "crf": 18,
        "preset": "ultrafast",
        "workers": 2,
        "characters": [
            {
                "name": "hero",
                "char_rgba": "assets/char_rgba.png",
                "rig": "assets/rig.json",
                "pose_depth_map": "assets/pose_depth.png",
                "pose_normal_map": "assets/pose_normal.png",
                "visemes": {
                    "half": "assets/mouth_half.png",
                    "round": "assets/mouth_round.png",
                    "open": "assets/mouth_open.png",
                },
                "eyes_closed": "assets/eyes_closed.png",
                "audio": "assets/dialogue.wav",
                "mesh_deform": {"enabled": True, "sway_px": 3.0},
            }
        ],
        "props": [{"name": "arch", "image": "assets/fg_prop.png", "z_depth": 0.25}],
        "camera_motion": {"z0": 1.02, "z1": 1.08, "c0": [0.5, 0.5], "c1": [0.52, 0.49], "parallax": 0.35},
        "lights": [
            {"kind": "ambient", "color_kelvin": 6500, "intensity": 0.45},
            {"kind": "directional", "color_kelvin": 3600, "intensity": 0.85, "cast_shadow": True},
            {"kind": "point", "color_kelvin": 2100, "intensity": 0.65, "flicker_amp": 0.12, "volumetric": 0.25},
            {"kind": "rim", "color_kelvin": 4000, "intensity": 0.55},
        ],
        "color_grade": {"preset": "desert_warm"},
        "lens": {"vignette_strength": 0.14, "handheld_amp_px": 1.8},
        "audio": {"ambience_kind": "desert_wind"},
    }
    manifest_p = dump_manifest(tmp_path / "shot.yaml", shot_dict)
    shot_cfg = parse_shot_config(shot_dict, base_dir=tmp_path)

    out_mp4 = tmp_path / "shot_01.mp4"
    qa_dir = tmp_path / "qa"
    res = render_shot(shot_cfg, out_mp4=out_mp4, qa_dir=qa_dir, qa_frames=4)

    assert Path(res.output_mp4).exists()
    assert res.total_frames == int(round(1.2 * 24))
    assert res.has_audio is True
    assert res.qa_report is not None
    assert res.qa_report.status == "pass"
    assert res.qa_report.video_codec == "h264"
    assert res.qa_report.pix_fmt == "yuv420p"
    assert res.qa_report.has_audio is True
    assert Path(res.qa_report.contact_sheet_path).exists()

    # Sequence assembly with crossfade
    seq = SequenceConfig(
        shots=[
            {"video": str(out_mp4), "transition": "cut"},
            {"video": str(out_mp4), "transition": "crossfade", "transition_dur": 0.35},
        ],
        ambience_spans=[{"start": 0.0, "end": 2.1, "kind": "desert_wind"}],
        width=640,
        height=360,
        fps=24,
        preset="ultrafast",
        crf=18,
    )
    asm = assemble_sequence(seq, out_mp4=tmp_path / "film.mp4")
    assert Path(asm.output_mp4).exists()
    assert asm.shot_count == 2
    assert 1.7 <= asm.total_duration_s <= 2.3

    # CLI smoke test (`presets` and `init`)
    rc_init = cli_main(["init", str(tmp_path / "scaffold")])
    assert rc_init == 0
    assert (tmp_path / "scaffold" / "pose.yaml").exists()
    assert (tmp_path / "scaffold" / "shot.yaml").exists()
    assert assets_dir.exists()
    _ = manifest_p
    _ = json
    _ = np
