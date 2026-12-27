"""Tests for 8-phase locomotion cycles, pixel-locked ground_y, ground_check_overlay, and --strict anti-slacking validation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cineforge import (
    LOCOMOTION_CYCLES,
    CharacterRigSpec,
    PoseSceneConfig,
    align_sprites_to_pose_map,
    build_locomotion_keyframes,
    dump_manifest,
    evaluate_pose_scene_at,
    measure_sprite_anchors,
    parse_pose_scene,
    run_pose_dedup,
    validate_manifest,
)
from cineforge.cli import main as cli_main
from cineforge.pipeline import _PoseMapCharacterPlayer


def test_locomotion_cycles_full_8_phase_anatomy_and_pose_dedup(tmp_path: Path) -> None:
    # Verify all built-in cycles satisfy anatomical knee (>=0) & elbow (<=0) sign invariants
    for kind in LOCOMOTION_CYCLES:
        kfs = build_locomotion_keyframes(kind, duration=1.5, base_rotation_deg=(0.0, 90.0, 0.0))
        for j in ("l_knee", "r_knee"):
            assert all(entry["v"][0] >= 0.0 for entry in kfs[j]), f"{kind}.{j} has negative knee bend!"
        for j in ("l_elbow", "r_elbow"):
            assert all(entry["v"][0] <= 0.0 for entry in kfs[j]), f"{kind}.{j} has positive elbow bend!"
        # Facing +90 deg (+X): world travel translates along +X with zero Z drift
        assert kfs["root_x"][-1]["v"] > kfs["root_x"][0]["v"] + 0.5
        assert abs(kfs["root_z"][-1]["v"] - kfs["root_z"][0]["v"]) < 1e-3

    # In-place tracking cycle produces zero root_x/root_z tracks
    in_place = build_locomotion_keyframes({"kind": "sprint", "travel": "in_place"}, duration=1.2)
    assert "root_x" not in in_place and "root_z" not in in_place

    # Full run timeline parses via YAML, auto-selects clamp lock, preserves airborne flight, and extracts >=8 unique poses!
    pose_yaml = {
        "duration": 1.5,
        "fps": 24,
        "fps_sample": 12,
        "camera": {"position": [0.0, 1.3, 5.8], "target": [0.0, 1.0, 0.0], "focal_mm": 40.0, "width": 320, "height": 180},
        "characters": [
            {
                "name": "runner",
                "position": [-2.0, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "run", "speed_mps": 3.6, "travel": "world"},
                "keyframes": {
                    "head": [{"t": 0.0, "v": [-14.0, -20.0, 0.0], "ease": "linear"}, {"t": 1.5, "v": [-14.0, 20.0, 0.0]}]
                },
            }
        ],
    }
    pcfg: PoseSceneConfig = parse_pose_scene(pose_yaml)
    assert pcfg.characters[0].lock_feet_to_ground == "clamp"

    # Head override track took precedence over cycle default
    _, _, fscene0 = evaluate_pose_scene_at(pcfg, 0.0)
    assert abs(fscene0.characters[0].joint_rotations["head"][1] - (-20.0)) < 1e-2

    dres = run_pose_dedup(pcfg, out_dir=tmp_path / "dedup", threshold=0.13, fps_sample=12)
    assert dres.unique_pose_counts["runner"] >= 8
    frames = dres.pose_map["characters"]["runner"]["frames"]
    # Must contain BOTH grounded contact frames AND airborne flight frames!
    has_grounded = any(f["feet_contact"]["left"] or f["feet_contact"]["right"] for f in frames)
    has_airborne = any((not f["feet_contact"]["left"]) and (not f["feet_contact"]["right"]) for f in frames)
    assert has_grounded and has_airborne


def test_ground_y_alignment_overlay_and_pose_map_player_grounding(tmp_path: Path, capsys) -> None:
    pose_yaml = {
        "duration": 1.0,
        "fps": 24,
        "fps_sample": 12,
        "camera": {"position": [0.0, 1.3, 4.8], "target": [0.0, 1.0, 0.0], "focal_mm": 42.0, "width": 320, "height": 180},
        "characters": [
            {
                "name": "runner",
                "position": [-1.0, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "run", "speed_mps": 3.0, "travel": "world"},
            }
        ],
    }
    pcfg = parse_pose_scene(pose_yaml)
    dres = run_pose_dedup(pcfg, out_dir=tmp_path / "dedup", threshold=0.14, fps_sample=12)

    gen_dir = tmp_path / "gen_rgba"
    gen_dir.mkdir()
    for pid in dres.pose_map["characters"]["runner"]["unique_poses"]:
        sp = np.zeros((180, 320, 4), dtype=np.uint8)
        cv2.circle(sp, (160, 40), 12, (200, 210, 230, 255), -1)
        cv2.rectangle(sp, (150, 52), (170, 130), (80, 130, 190, 255), -1)
        cv2.imwrite(str(gen_dir / f"{pid}.png"), sp)

    bg_path = tmp_path / "bg_clean.png"
    bg = np.full((180, 320, 3), (90, 95, 105), dtype=np.uint8)
    cv2.rectangle(bg, (0, 154), (320, 180), (65, 68, 72), -1)  # concrete floor starting around y=154
    cv2.imwrite(str(bg_path), bg)

    target_gy = 158.0
    ares = align_sprites_to_pose_map(
        dres.pose_map_path,
        gen_dir,
        tmp_path / "aligned",
        ground_y=target_gy,
        ref_height_px=90.0,
        bg_image=bg_path,
    )
    assert ares.ground_check_overlay_path is not None and Path(ares.ground_check_overlay_path).exists()
    assert ares.max_grounded_drift_px["runner"] <= 3.5

    # Verify _PoseMapCharacterPlayer actually anchors grounded feet to spec.ground_y (no floating!)
    override_gy = 162.0
    player = _PoseMapCharacterPlayer(
        CharacterRigSpec(name="runner", pose_map=ares.aligned_pose_map_path, ground_y=override_gy),
        canvas_size=(320, 180),
        fps=24,
    )
    grounded_idx = next(
        i for i, fr in enumerate(player.frames) if fr["feet_contact"]["left"] or fr["feet_contact"]["right"]
    )
    rgba, _, _, gy_out, _ = player.render_frame_layer(grounded_idx, grounded_idx / 24.0)
    assert gy_out == override_gy
    meas = measure_sprite_anchors(rgba)
    assert abs(meas["foot_y"] - override_gy) <= 3.5

    # CLI smoke test for sprite-align --ground-y --bg
    rc = cli_main([
        "sprite-align",
        dres.pose_map_path,
        "--generated-dir",
        str(gen_dir),
        "--out-dir",
        str(tmp_path / "aligned_cli"),
        "--ground-y",
        "156",
        "--bg",
        str(bg_path),
    ])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ground_check_overlay"] is not None
    assert "runner" in cli_out["max_grounded_drift_px"]


def test_strict_validator_blocks_slacking_floating_and_uniform_3s_slideshows(tmp_path: Path, capsys) -> None:
    bg = tmp_path / "bg.png"
    cv2.imwrite(str(bg), np.full((180, 320, 3), 100, dtype=np.uint8))
    char_png = tmp_path / "char.png"
    cimg = np.zeros((180, 320, 4), dtype=np.uint8)
    cv2.rectangle(cimg, (120, 40), (180, 150), (120, 140, 200, 255), -1)
    cv2.imwrite(str(char_png), cimg)

    # 1. Pose timeline translating root with ZERO limb animation & no cycle -> warn / fail --strict!
    lazy_pose = dump_manifest(
        tmp_path / "lazy_pose.yaml",
        {
            "duration": 2.0,
            "characters": [
                {
                    "name": "slider",
                    "preset": "running",
                    "keyframes": {"root_x": [{"t": 0.0, "v": -1.0, "ease": "linear"}, {"t": 2.0, "v": 1.0}]},
                }
            ],
        },
    )
    rep_pose = validate_manifest(lazy_pose)
    assert rep_pose.status == "warn"
    assert any("sliding mannequin" in w for w in rep_pose.warnings)
    assert cli_main(["validate", str(lazy_pose), "--strict"]) == 2
    _ = capsys.readouterr()

    # 2. Moving pose_map with only 2 poses + parallax ground detachment -> warn / fail --strict!
    lazy_pm = dump_manifest(
        tmp_path / "lazy_pm.json",
        {
            "schema_version": "8.0",
            "fps": 24,
            "total_frames": 48,
            "resolution": [320, 180],
            "characters": {
                "runner": {
                    "unique_pose_count": 2,
                    "unique_poses": {"p0": {}, "p1": {}},
                    "frames": [{"frame": i, "root_x": 60.0 + i * 4.0, "foot_y": 155.0} for i in range(48)],
                }
            },
        },
    )
    bad_grounded_shot = dump_manifest(
        tmp_path / "bad_grounded_shot.yaml",
        {
            "duration": 2.0,
            "bg_clean": "bg.png",
            "bg_z_depth": 1.0,
            "camera_motion": {"z0": 1.0, "z1": 1.08, "parallax": 0.35},
            "characters": [
                {"name": "runner", "pose_map": str(lazy_pm), "z_depth": 0.5, "ground_y": 155.0},
                {
                    "name": "cutout_slider",
                    "char_rgba": "char.png",
                    "motion": {"keyframes": {"offset_x": [{"t": 0.0, "v": 0.0, "ease": "linear"}, {"t": 2.0, "v": 220.0}]}},
                },
            ],
        },
    )
    rep_shot = validate_manifest(bad_grounded_shot)
    assert rep_shot.status == "warn"
    assert any("only 2 unique pose" in w for w in rep_shot.warnings)
    assert any("detach from the ground plane" in w for w in rep_shot.warnings)
    assert any("static char_rgba cutout" in w for w in rep_shot.warnings)
    assert cli_main(["validate", str(bad_grounded_shot), "--strict"]) == 2
    _ = capsys.readouterr()

    # 3. Sequence with 4 identical 3.0s shots & no color_lock -> warn / fail --strict!
    sh_paths = []
    for idx in range(4):
        sh_paths.append(
            dump_manifest(tmp_path / f"s{idx}.yaml", {"duration": 3.0, "bg_clean": "bg.png"})
        )
    mono_seq = dump_manifest(
        tmp_path / "mono_seq.yaml",
        {"shots": [{"manifest": str(p), "transition": "cut"} for p in sh_paths]},
    )
    rep_seq = validate_manifest(mono_seq)
    assert rep_seq.status == "warn"
    assert any("monotonous slideshow" in w for w in rep_seq.warnings)
    assert any("color_lock" in w for w in rep_seq.warnings)
    assert cli_main(["validate", str(mono_seq), "--strict"]) == 2
    _ = capsys.readouterr()

    # Varied rhythm + color_lock passes --strict cleanly!
    varied_durs = [1.2, 3.4, 1.5, 4.8]
    v_paths = [
        dump_manifest(tmp_path / f"v{idx}.yaml", {"duration": d, "bg_clean": "bg.png"})
        for idx, d in enumerate(varied_durs)
    ]
    good_seq = dump_manifest(
        tmp_path / "good_seq.yaml",
        {
            "color_lock": {"preset": "desert_warm"},
            "shots": [{"manifest": str(p), "transition": "cut"} for p in v_paths],
        },
    )
    assert cli_main(["validate", str(good_seq), "--strict"]) == 0
    _ = capsys.readouterr()

    # 4. Presets CLI exposes locomotion_cycles
    assert cli_main(["presets"]) == 0
    pre_out = json.loads(capsys.readouterr().out)
    assert "run" in pre_out["locomotion_cycles"] and "sprint" in pre_out["locomotion_cycles"]
