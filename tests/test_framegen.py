"""Comprehensive tests for CineForge pure-algorithmic Frame Generation (RigFlow TPS + DIS Optical Flow)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from cineforge import (
    FRAMEGEN_JOINTS,
    FRAMEGEN_PRESETS,
    CharacterRigSpec,
    FrameGenConfig,
    ShotConfig,
    ValidationError,
    align_sprites_to_pose_map,
    detect_scene_cut,
    dump_manifest,
    interpolate_bgr_pair,
    interpolate_joints_2d,
    interpolate_rgba_pair,
    interpolate_video,
    measure_sprite_anchors,
    parse_pose_scene,
    parse_shot_config,
    render_shot,
    run_pose_dedup,
    validate_manifest,
)
from cineforge.cli import main as cli_main
from cineforge.pipeline import _PoseMapCharacterPlayer
from cineforge.scene3d.maps import estimate_character_maps


def _draw_articulated_sprite(
    w: int,
    h: int,
    arm_angle_deg: float,
    leg_stride_px: float,
    cx: float = 160.0,
    foot_y: float = 156.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Draw a crisp articulated RGBA character + exact matching 2D skeleton joints."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    pelvis = (cx, foot_y - 46.0)
    chest = (cx, foot_y - 76.0)
    head = (cx, foot_y - 98.0)
    head_top = (cx, foot_y - 110.0)
    r_sh = (cx + 10.0, foot_y - 74.0)
    l_sh = (cx - 10.0, foot_y - 74.0)

    rad = math.radians(arm_angle_deg)
    r_el = (r_sh[0] + 16.0 * math.cos(rad), r_sh[1] + 16.0 * math.sin(rad))
    r_wr = (r_el[0] + 16.0 * math.cos(rad - 0.3), r_el[1] + 16.0 * math.sin(rad - 0.3))
    l_el = (l_sh[0] - 12.0, l_sh[1] + 12.0)
    l_wr = (l_el[0] - 8.0, l_el[1] + 14.0)

    l_hip = (cx - 6.0, foot_y - 44.0)
    r_hip = (cx + 6.0, foot_y - 44.0)
    l_knee = (cx - 6.0 - leg_stride_px * 0.5, foot_y - 22.0)
    r_knee = (cx + 6.0 + leg_stride_px * 0.5, foot_y - 22.0)
    l_foot = (cx - 6.0 - leg_stride_px, foot_y)
    r_foot = (cx + 6.0 + leg_stride_px, foot_y)

    # Torso & head with crisp dark outline + colorful fill
    cv2.rectangle(rgba, (int(cx - 12), int(chest[1] - 4)), (int(cx + 12), int(pelvis[1] + 4)), (180, 120, 70, 255), -1)
    cv2.rectangle(rgba, (int(cx - 12), int(chest[1] - 4)), (int(cx + 12), int(pelvis[1] + 4)), (20, 20, 25, 255), 2)
    cv2.circle(rgba, (int(head[0]), int(head[1])), 11, (200, 215, 235, 255), -1)
    cv2.circle(rgba, (int(head[0]), int(head[1])), 11, (20, 20, 25, 255), 2)

    # Limbs
    for p0, p1, col in [
        (l_sh, l_el, (120, 160, 220, 255)),
        (l_el, l_wr, (140, 180, 240, 255)),
        (r_sh, r_el, (70, 190, 240, 255)),
        (r_el, r_wr, (60, 220, 255, 255)),
        (l_hip, l_knee, (90, 100, 150, 255)),
        (l_knee, l_foot, (80, 90, 140, 255)),
        (r_hip, r_knee, (110, 120, 175, 255)),
        (r_knee, r_foot, (100, 110, 165, 255)),
    ]:
        cv2.line(rgba, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), col, 7, cv2.LINE_AA)

    joints = {
        "pelvis": [pelvis[0], pelvis[1]],
        "spine_lower": [cx, foot_y - 58.0],
        "chest": [chest[0], chest[1]],
        "neck": [cx, foot_y - 84.0],
        "head": [head[0], head[1]],
        "head_top": [head_top[0], head_top[1]],
        "l_shoulder": [l_sh[0], l_sh[1]],
        "l_elbow": [l_el[0], l_el[1]],
        "l_wrist": [l_wr[0], l_wr[1]],
        "l_hand": [l_wr[0], l_wr[1]],
        "r_shoulder": [r_sh[0], r_sh[1]],
        "r_elbow": [r_el[0], r_el[1]],
        "r_wrist": [r_wr[0], r_wr[1]],
        "r_hand": [r_wr[0], r_wr[1]],
        "l_hip": [l_hip[0], l_hip[1]],
        "l_knee": [l_knee[0], l_knee[1]],
        "l_ankle": [l_foot[0], l_foot[1] - 2.0],
        "l_foot": [l_foot[0], l_foot[1]],
        "r_hip": [r_hip[0], r_hip[1]],
        "r_knee": [r_knee[0], r_knee[1]],
        "r_ankle": [r_foot[0], r_foot[1] - 2.0],
        "r_foot": [r_foot[0], r_foot[1]],
    }
    return rgba, joints


def test_framegen_config_presets_and_validation() -> None:
    assert set(FRAMEGEN_PRESETS) == {"fast", "balanced", "quality", "aggressive"}
    assert FrameGenConfig.from_dict(None).enabled is False
    assert FrameGenConfig.from_dict(False).enabled is False
    assert FrameGenConfig.from_dict(True).enabled is True
    assert FrameGenConfig.from_dict("off").enabled is False

    q_cfg = FrameGenConfig.from_dict("quality")
    assert q_cfg.enabled is True
    assert q_cfg.preset == "quality"
    assert q_cfg.dis_preset == "medium"
    assert q_cfg.flow_scale == 1.0

    custom = FrameGenConfig.from_dict({"preset": "fast", "cadence": "twos", "max_inbetween_gap": 2})
    assert custom.enabled is True
    assert custom.cadence == "twos"
    assert custom.max_inbetween_gap == 2

    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict("nonexistent_preset")
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"cadence": "fours"})
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"flow_scale": 0.1})
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"max_inbetween_gap": 0})


def test_hierarchical_bone_interpolation_preserves_limb_length() -> None:
    # Arm swings 120 degrees around a fixed elbow: linear interpolation would shrink forearm by 50%!
    arm_len = 40.0
    ja = {
        "pelvis": [100.0, 200.0],
        "spine_lower": [100.0, 175.0],
        "chest": [100.0, 150.0],
        "r_shoulder": [120.0, 150.0],
        "r_elbow": [120.0, 190.0],
        "r_wrist": [120.0 + arm_len * math.cos(math.radians(30)), 190.0 + arm_len * math.sin(math.radians(30))],
    }
    jb = {
        "pelvis": [100.0, 200.0],
        "spine_lower": [100.0, 175.0],
        "chest": [100.0, 150.0],
        "r_shoulder": [120.0, 150.0],
        "r_elbow": [120.0, 190.0],
        "r_wrist": [120.0 + arm_len * math.cos(math.radians(-90)), 190.0 + arm_len * math.sin(math.radians(-90))],
    }
    mid = interpolate_joints_2d(ja, jb, 0.5)
    ex, ey = mid["r_elbow"]
    wx, wy = mid["r_wrist"]
    mid_len = math.hypot(wx - ex, wy - ey)
    assert abs(mid_len - arm_len) < 0.35


def test_interpolate_rgba_pair_skeleton_warp_residual_flow_and_depth_normal() -> None:
    w, h = 320, 180
    rgba_a, ja = _draw_articulated_sprite(w, h, arm_angle_deg=50.0, leg_stride_px=-14.0)
    rgba_b, jb = _draw_articulated_sprite(w, h, arm_angle_deg=-35.0, leg_stride_px=14.0)
    da, na = estimate_character_maps(rgba_a)
    db, nb = estimate_character_maps(rgba_b)

    # Exact endpoints short-circuit cleanly
    r0 = interpolate_rgba_pair(rgba_a, rgba_b, 0.0, joints_a=ja, joints_b=jb, depth_a=da, depth_b=db, normal_a=na, normal_b=nb)
    r1 = interpolate_rgba_pair(rgba_a, rgba_b, 1.0, joints_a=ja, joints_b=jb, depth_a=da, depth_b=db, normal_a=na, normal_b=nb)
    assert np.array_equal(r0.rgba, rgba_a)
    assert np.array_equal(r1.rgba, rgba_b)

    # Midpoint synthesis uses BOTH skeleton TPS and residual DIS optical flow
    mid = interpolate_rgba_pair(
        rgba_a,
        rgba_b,
        0.5,
        joints_a=ja,
        joints_b=jb,
        depth_a=da,
        depth_b=db,
        normal_a=na,
        normal_b=nb,
        config=FrameGenConfig.from_dict("balanced"),
    )
    assert mid.used_skeleton_warp is True
    assert mid.used_optical_flow is True
    assert mid.rgba.shape == (h, w, 4)
    assert int(np.max(mid.rgba[:, :, 3])) >= 245
    # Zero premultiplied color leakage in transparent pixels
    assert int(np.max(mid.rgba[mid.rgba[:, :, 3] == 0, :3])) == 0
    # Depth and unit-length Normal maps warped cleanly
    assert mid.depth_map is not None and mid.normal_map is not None
    assert float(np.max(mid.depth_map[mid.rgba[:, :, 3] > 200])) > 0.1
    n_norms = np.linalg.norm(mid.normal_map, axis=-1)
    assert np.allclose(n_norms, 1.0, atol=1e-3)

    # Pure DIS optical-flow motion fidelity test (no skeleton): translating textured disk by +24px
    sp_a = np.zeros((160, 240, 4), dtype=np.uint8)
    sp_b = np.zeros((160, 240, 4), dtype=np.uint8)
    cv2.circle(sp_a, (80, 80), 22, (60, 150, 230, 255), -1)
    cv2.circle(sp_a, (75, 74), 6, (240, 240, 255, 255), -1)
    cv2.circle(sp_b, (104, 80), 22, (60, 150, 230, 255), -1)
    cv2.circle(sp_b, (99, 74), 6, (240, 240, 255, 255), -1)
    mid_flow = interpolate_rgba_pair(sp_a, sp_b, 0.5, config=FrameGenConfig.from_dict("quality"))
    assert mid_flow.used_skeleton_warp is False and mid_flow.used_optical_flow is True
    _, xs = np.nonzero(mid_flow.rgba[:, :, 3] > 180)
    assert len(xs) > 400
    assert abs(float(np.mean(xs)) - 92.0) < 3.0


def test_pose_dedup_framegen_reduces_poses_and_passes_strict_validation(tmp_path: Path) -> None:
    pose_doc = {
        "duration": 1.5,
        "fps": 24,
        "fps_sample": 12,
        "camera": {"position": [0.0, 1.3, 5.4], "target": [0.0, 1.0, 0.0], "focal_mm": 40.0, "width": 320, "height": 180},
        "characters": [
            {
                "name": "hero",
                "position": [-1.8, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "walk", "speed_mps": 1.6, "travel": "world"},
            }
        ],
    }
    pcfg = parse_pose_scene(pose_doc)
    base_res = run_pose_dedup(pcfg, out_dir=tmp_path / "dedup_std", threshold=0.13, fps_sample=12, framegen=False)
    fg_res = run_pose_dedup(pcfg, out_dir=tmp_path / "dedup_fg", threshold=0.13, fps_sample=12, framegen=True, framegen_preset="balanced")

    assert fg_res.framegen_enabled is True
    assert fg_res.inbetween_frame_counts["hero"] > 0
    # FrameGen must reduce required generated pose PNGs on BOTH walk and faster run cycles!
    assert fg_res.unique_pose_counts["hero"] < base_res.unique_pose_counts["hero"]
    assert fg_res.baseline_pose_counts["hero"] == base_res.unique_pose_counts["hero"]

    run_doc = dict(
        pose_doc,
        characters=[
            {
                "name": "sprinter",
                "position": [-2.0, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "run", "travel": "world"},
            }
        ],
    )
    run_cfg = parse_pose_scene(run_doc)
    run_std = run_pose_dedup(run_cfg, out_dir=tmp_path / "run_std", threshold=0.13, fps_sample=12, outputs=["silhouette"])
    run_fg = run_pose_dedup(
        run_cfg,
        out_dir=tmp_path / "run_fg",
        threshold=0.13,
        fps_sample=12,
        outputs=["silhouette"],
        framegen=True,
        framegen_preset="balanced",
    )
    assert run_fg.unique_pose_counts["sprinter"] <= int(run_std.unique_pose_counts["sprinter"] * 0.72)

    # Every unique pose and every frame exports 2D projected joints for skeleton-guided TPS
    c_fg = fg_res.pose_map["characters"]["hero"]
    assert c_fg["framegen_enabled"] is True
    assert c_fg["framegen_pose_reduction_pct"] > 0.0
    first_pose = next(iter(c_fg["unique_poses"].values()))
    assert set(FRAMEGEN_JOINTS).issubset(set(first_pose["joints_2d"].keys()))
    assert any(isinstance(fr.get("framegen"), dict) for fr in c_fg["frames"])

    # Strict validation passes cleanly on a FrameGen-reduced moving pose_map (while still blocking 2-pose slacking)
    bg_path = tmp_path / "bg.png"
    cv2.imwrite(str(bg_path), np.full((180, 320, 3), 100, dtype=np.uint8))
    good_shot = dump_manifest(
        tmp_path / "shot_fg.yaml",
        {
            "duration": 1.5,
            "bg_clean": str(bg_path),
            "bg_z_depth": 1.0,
            "width": 320,
            "height": 180,
            "fps": 24,
            "characters": [
                {
                    "name": "hero",
                    "pose_map": fg_res.pose_map_path,
                    "z_depth": 1.0,
                    "ground_y": 156.0,
                    "framegen": {"enabled": True, "preset": "balanced", "cadence": "ones"},
                }
            ],
        },
    )
    vrep = validate_manifest(good_shot)
    assert vrep.status == "pass", f"Unexpected warnings/errors: {vrep.warnings} {vrep.errors}"

    # Verify manifest-level framegen in pose_timeline.yaml parses and validates cleanly
    pose_doc_fg = dict(pose_doc, framegen={"enabled": True, "preset": "balanced", "max_inbetween_gap": 2})
    pose_yaml_path = dump_manifest(tmp_path / "pose_fg.yaml", pose_doc_fg)
    assert validate_manifest(pose_yaml_path).status == "pass"
    parsed_fg = parse_pose_scene(pose_doc_fg)
    assert parsed_fg.framegen["enabled"] is True


def test_end_to_end_framegen_render_grounding_12fps_24fps_and_cache(tmp_path: Path) -> None:
    pose_doc = {
        "duration": 1.0,
        "fps": 24,
        "fps_sample": 12,
        "camera": {"position": [0.0, 1.3, 4.8], "target": [0.0, 1.0, 0.0], "focal_mm": 42.0, "width": 320, "height": 180},
        "characters": [
            {
                "name": "runner",
                "position": [-0.8, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "walk", "speed_mps": 1.5, "travel": "world"},
            }
        ],
    }
    pcfg = parse_pose_scene(pose_doc)
    fg_res = run_pose_dedup(pcfg, out_dir=tmp_path / "dedup_fg", threshold=0.13, fps_sample=12, framegen=True, framegen_preset="balanced")

    # Generate distinct Native RGBA sprites matching each key pose's silhouette
    gen_dir = tmp_path / "gen_rgba"
    gen_dir.mkdir()
    for idx, (pid, pinfo) in enumerate(fg_res.pose_map["characters"]["runner"]["unique_poses"].items()):
        ang = -30.0 + (idx % 5) * 18.0
        stride = -14.0 + (idx % 4) * 9.0
        sp, _ = _draw_articulated_sprite(320, 180, arm_angle_deg=ang, leg_stride_px=stride)
        cv2.imwrite(str(gen_dir / f"{pid}.png"), sp)

    bg_path = tmp_path / "bg_clean.png"
    bg = np.full((180, 320, 3), (85, 92, 102), dtype=np.uint8)
    cv2.rectangle(bg, (0, 152), (320, 180), (62, 65, 70), -1)
    cv2.imwrite(str(bg_path), bg)

    target_gy = 158.0
    ares = align_sprites_to_pose_map(
        fg_res.pose_map_path,
        gen_dir,
        tmp_path / "aligned",
        ground_y=target_gy,
        ref_height_px=96.0,
        bg_image=bg_path,
    )
    aligned_pm = json.loads(Path(ares.aligned_pose_map_path).read_text(encoding="utf-8"))
    first_aligned = next(iter(aligned_pm["characters"]["runner"]["unique_poses"].values()))
    assert "aligned_joints_2d" in first_aligned

    # 1. Verify grounded inbetween frame stays pixel-locked to ground_y (ZERO floating!)
    player_ones = _PoseMapCharacterPlayer(
        CharacterRigSpec(
            name="runner",
            pose_map=ares.aligned_pose_map_path,
            ground_y=target_gy,
            framegen={"enabled": True, "preset": "fast", "cadence": "ones"},
        ),
        canvas_size=(320, 180),
        fps=24,
    )
    inb_idx = next(
        i for i, fr in enumerate(player_ones.frames)
        if isinstance(fr.get("framegen"), dict) and (fr["feet_contact"]["left"] or fr["feet_contact"]["right"])
    )
    rgba_inb, d_inb, n_inb, gy_out, _ = player_ones.render_frame_layer(inb_idx, inb_idx / 24.0)
    assert player_ones.synthesized_frames >= 1
    assert gy_out == target_gy
    meas_inb = measure_sprite_anchors(rgba_inb)
    assert abs(meas_inb["foot_y"] - target_gy) <= 4.0
    assert d_inb.shape == (180, 320) and n_inb.shape == (180, 320, 3)

    # 2. Verify 12fps anime On-Twos cadence inside 24fps hits LRU cache on held frames!
    player_twos = _PoseMapCharacterPlayer(
        CharacterRigSpec(
            name="runner",
            pose_map=ares.aligned_pose_map_path,
            ground_y=target_gy,
            framegen={"enabled": True, "preset": "fast", "cadence": "twos"},
        ),
        canvas_size=(320, 180),
        fps=24,
    )
    for fi in range(len(player_twos.frames)):
        player_twos.render_frame_layer(fi, fi / 24.0)
    assert player_twos.synthesized_frames >= 1
    assert player_twos.cache_hits >= 1

    # 3. Full end-to-end shot renders at 24fps and native 12fps via render_shot()
    shot_24 = parse_shot_config(
        {
            "duration": 0.75,
            "bg_clean": str(bg_path),
            "bg_z_depth": 1.0,
            "width": 320,
            "height": 180,
            "fps": 24,
            "preset": "ultrafast",
            "characters": [
                {
                    "name": "runner",
                    "pose_map": ares.aligned_pose_map_path,
                    "z_depth": 1.0,
                    "ground_y": target_gy,
                    "framegen": "fast",
                }
            ],
        }
    )
    r24 = render_shot(shot_24, tmp_path / "shot_24.mp4")
    assert Path(r24.output_mp4).exists()
    assert r24.fps == 24
    assert r24.framegen_synthesized_frames > 0

    shot_12 = ShotConfig(
        duration=0.75,
        bg_clean=str(bg_path),
        bg_z_depth=1.0,
        width=320,
        height=180,
        fps=12,
        preset="ultrafast",
        characters=[
            CharacterRigSpec(
                name="runner",
                pose_map=ares.aligned_pose_map_path,
                z_depth=1.0,
                ground_y=target_gy,
                framegen={"enabled": True, "preset": "fast"},
            )
        ],
    )
    r12 = render_shot(shot_12, tmp_path / "shot_12.mp4")
    assert Path(r12.output_mp4).exists()
    assert r12.fps == 12
    assert r12.total_frames == 9


def test_framegen_auto_smooths_standard_non_framegen_pose_map(tmp_path: Path) -> None:
    pose_doc = {
        "duration": 0.75,
        "fps": 24,
        "fps_sample": 12,
        "camera": {"position": [0.0, 1.3, 4.8], "target": [0.0, 1.0, 0.0], "focal_mm": 42.0, "width": 320, "height": 180},
        "characters": [
            {
                "name": "walker",
                "position": [-0.5, 0.0, 0.0],
                "rotation_deg": [0.0, 90.0, 0.0],
                "cycle": {"kind": "walk", "speed_mps": 1.5, "travel": "world"},
            }
        ],
    }
    pcfg = parse_pose_scene(pose_doc)
    std_res = run_pose_dedup(pcfg, out_dir=tmp_path / "std", threshold=0.13, fps_sample=12, framegen=False)

    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    for idx, pid in enumerate(std_res.pose_map["characters"]["walker"]["unique_poses"]):
        sp, _ = _draw_articulated_sprite(320, 180, arm_angle_deg=-20.0 + idx * 12.0, leg_stride_px=-10.0 + idx * 4.0)
        cv2.imwrite(str(gen_dir / f"{pid}.png"), sp)

    ares = align_sprites_to_pose_map(std_res.pose_map_path, gen_dir, tmp_path / "aligned", ground_y=158.0)

    # Turning framegen ON in shot spec auto-infers transitions across On-Twos pose swaps!
    player = _PoseMapCharacterPlayer(
        CharacterRigSpec(
            name="walker",
            pose_map=ares.aligned_pose_map_path,
            ground_y=158.0,
            framegen={"enabled": True, "preset": "fast"},
        ),
        canvas_size=(320, 180),
        fps=24,
    )
    for fi in range(len(player.frames)):
        player.render_frame_layer(fi, fi / 24.0)
    assert player.synthesized_frames > 0


def test_video_framegen_12_to_24fps_scene_cut_and_cli(tmp_path: Path, capsys) -> None:
    # Build a synthetic 12fps MP4: 6 frames cool-blue moving circle + hard cut + 6 frames warm-orange moving square
    w, h = 240, 144
    src_mp4 = tmp_path / "src_12fps.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", "12", "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(src_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frames_in: list[np.ndarray] = []
    for i in range(6):
        fr = np.full((h, w, 3), (140, 70, 30), dtype=np.uint8)
        cv2.circle(fr, (45 + i * 22, 72), 20, (240, 220, 180), -1)
        frames_in.append(fr)
        proc.stdin.write(fr.tobytes())
    for i in range(6):
        fr = np.full((h, w, 3), (35, 95, 195), dtype=np.uint8)
        cv2.rectangle(fr, (180 - i * 22, 48), (212 - i * 22, 96), (220, 245, 255), -1)
        frames_in.append(fr)
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0

    # Scene-cut detector catches the exact cut without false positives
    assert detect_scene_cut(frames_in[0], frames_in[1]) is False
    assert detect_scene_cut(frames_in[5], frames_in[6]) is True

    # Direct BGR interpolation moves the object smoothly to midpoint
    mid_bgr = interpolate_bgr_pair(frames_in[0], frames_in[1], 0.5, config=FrameGenConfig.from_dict("fast"))
    assert mid_bgr.shape == (h, w, 3)

    # Upsample 12fps -> 24fps via interpolate_video
    out_24 = tmp_path / "out_24fps.mp4"
    vres = interpolate_video(src_mp4, out_24, target_fps=24.0, config=FrameGenConfig.from_dict("fast"), preset="ultrafast")
    assert Path(vres.output_mp4).exists()
    assert vres.target_fps == 24.0
    assert vres.output_frames == 24
    assert vres.synthesized_frames >= 8
    assert vres.detected_cuts == 1

    # CLI smoke test: cineforge framegen (pair mode RGBA)
    a_png = tmp_path / "a.png"
    b_png = tmp_path / "b.png"
    sp_a, _ = _draw_articulated_sprite(160, 120, arm_angle_deg=40.0, leg_stride_px=-8.0, cx=80.0, foot_y=108.0)
    sp_b, _ = _draw_articulated_sprite(160, 120, arm_angle_deg=-20.0, leg_stride_px=8.0, cx=80.0, foot_y=108.0)
    cv2.imwrite(str(a_png), sp_a)
    cv2.imwrite(str(b_png), sp_b)

    rc_pair = cli_main([
        "framegen",
        "--a", str(a_png),
        "--b", str(b_png),
        "--out-dir", str(tmp_path / "pair_out"),
        "--steps", "2",
        "--preset", "fast",
    ])
    assert rc_pair == 0
    pair_payload = json.loads(capsys.readouterr().out)
    assert pair_payload["mode"] == "rgba_pair"
    assert len(pair_payload["outputs"]) == 2
    assert all(Path(o["path"]).exists() for o in pair_payload["outputs"])

    # CLI smoke test: cineforge framegen (video mode)
    rc_vid = cli_main([
        "framegen",
        "--video", str(src_mp4),
        "--out", str(tmp_path / "cli_24.mp4"),
        "--target-fps", "24",
        "--preset", "fast",
        "--enc-preset", "ultrafast",
    ])
    assert rc_vid == 0
    vid_payload = json.loads(capsys.readouterr().out)
    assert vid_payload["output_frames"] == 24
    assert vid_payload["detected_cuts"] == 1

    # CLI smoke test: cineforge framegen with anti-ghost & hard-snap flags
    rc_ag = cli_main([
        "framegen",
        "--a", str(a_png),
        "--b", str(b_png),
        "--out-dir", str(tmp_path / "pair_ag"),
        "--steps", "1",
        "--preset", "fast",
        "--blend-mode", "single_warp",
        "--hard-snap-mode", "nearest_warped",
        "--hard-snap-occlusion", "0.35",
        "--hard-snap-iou", "0.65",
    ])
    assert rc_ag == 0
    ag_payload = json.loads(capsys.readouterr().out)
    assert ag_payload["blend_mode"] == "single_warp"
    assert ag_payload["hard_snap_mode"] == "nearest_warped"
    assert "snapped" in ag_payload["outputs"][0]
    assert "warped_iou" in ag_payload["outputs"][0]

    # CLI smoke test: cineforge presets lists framegen_presets, cadences, blend & hard-snap modes
    assert cli_main(["presets"]) == 0
    pre_payload = json.loads(capsys.readouterr().out)
    assert set(pre_payload["framegen_presets"]) == {"fast", "balanced", "quality", "aggressive"}
    assert pre_payload["framegen_cadences"] == ["auto", "ones", "twos"]
    assert pre_payload["framegen_blend_modes"] == ["anti_ghost", "single_warp", "smooth"]
    assert pre_payload["framegen_hard_snap_modes"] == ["nearest", "nearest_warped", "off"]


def test_anti_ghost_single_warp_and_hard_snap_fallback() -> None:
    # 1. Config validation for new anti-ghost / hard-snap fields
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"blend_mode": "invalid_blend"})
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"hard_snap_mode": "invalid_snap"})
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"anti_ghost_strength": 1.5})
    with pytest.raises(ValidationError):
        FrameGenConfig.from_dict({"hard_snap_iou": -0.1})

    # 2. Local Winner-Takes-All Anti-Ghosting: eliminates double hands even when misaligned
    h, w = 160, 220
    sp_a = np.zeros((h, w, 4), dtype=np.uint8)
    sp_b = np.zeros((h, w, 4), dtype=np.uint8)
    # Shared opaque torso (ensures high IoU so global hard-snap doesn't fire; tests local anti-ghosting!)
    cv2.rectangle(sp_a, (80, 35), (140, 140), (160, 110, 80, 255), -1)
    cv2.rectangle(sp_b, (80, 35), (140, 140), (160, 110, 80, 255), -1)
    # Misaligned protruding hand: left side in A, right side in B
    cv2.rectangle(sp_a, (36, 70), (62, 92), (80, 200, 240, 255), -1)
    cv2.rectangle(sp_b, (158, 70), (184, 92), (80, 200, 240, 255), -1)

    smooth_cfg = FrameGenConfig.from_dict({
        "enabled": True,
        "blend_mode": "smooth",
        "use_optical_flow": False,
        "hard_snap_mode": "off",
    })
    ag_cfg = FrameGenConfig.from_dict({
        "enabled": True,
        "blend_mode": "anti_ghost",
        "anti_ghost_strength": 0.9,
        "use_optical_flow": False,
        "hard_snap_mode": "off",
    })

    # Classic smooth blend produces translucent double hands on BOTH sides
    res_smooth = interpolate_rgba_pair(sp_a, sp_b, 0.35, config=smooth_cfg)
    assert int(np.mean(res_smooth.rgba[75:87, 42:56, 3])) > 100
    assert int(np.mean(res_smooth.rgba[75:87, 164:178, 3])) > 50  # ghost right hand!

    # Anti-ghost at t=0.35 (closer to A): keeps left hand 100% crisp, ERASES ghost right hand!
    res_ag_a = interpolate_rgba_pair(sp_a, sp_b, 0.35, config=ag_cfg)
    assert res_ag_a.snapped is False
    assert int(np.mean(res_ag_a.rgba[75:87, 42:56, 3])) >= 250
    assert int(np.max(res_ag_a.rgba[75:87, 164:178, 3])) == 0

    # Anti-ghost at t=0.65 (closer to B): keeps right hand 100% crisp, ERASES ghost left hand!
    res_ag_b = interpolate_rgba_pair(sp_a, sp_b, 0.65, config=ag_cfg)
    assert int(np.max(res_ag_b.rgba[75:87, 42:56, 3])) == 0
    assert int(np.mean(res_ag_b.rgba[75:87, 164:178, 3])) >= 250

    # 3. Single-warp mode: smoothly warps ONLY nearest frame with matched depth/normal (zero ghosting possible)
    art_a, ja = _draw_articulated_sprite(320, 180, arm_angle_deg=45.0, leg_stride_px=-12.0)
    art_b, jb = _draw_articulated_sprite(320, 180, arm_angle_deg=-30.0, leg_stride_px=12.0)
    da, na = estimate_character_maps(art_a)
    db, nb = estimate_character_maps(art_b)
    sw_cfg = FrameGenConfig.from_dict({"enabled": True, "preset": "fast", "blend_mode": "single_warp", "hard_snap_mode": "off"})
    res_sw = interpolate_rgba_pair(
        art_a, art_b, 0.35, joints_a=ja, joints_b=jb, depth_a=da, depth_b=db, normal_a=na, normal_b=nb, config=sw_cfg
    )
    assert res_sw.snapped is False
    assert res_sw.used_skeleton_warp is True
    assert not np.array_equal(res_sw.rgba, art_a)  # genuinely warped toward target t!
    assert res_sw.depth_map is not None and res_sw.normal_map is not None

    # 4. Global Hard-Snap Fallback: severe silhouette mismatch (disjoint flip -> warped_iou ~ 0)
    flip_a = np.zeros((160, 240, 4), dtype=np.uint8)
    flip_b = np.zeros((160, 240, 4), dtype=np.uint8)
    cv2.rectangle(flip_a, (20, 40), (70, 130), (200, 120, 70, 255), -1)
    cv2.rectangle(flip_b, (170, 40), (220, 130), (70, 140, 220, 255), -1)
    fda, fna = estimate_character_maps(flip_a)
    fdb, fnb = estimate_character_maps(flip_b)

    snap_near_cfg = FrameGenConfig.from_dict({
        "enabled": True,
        "preset": "fast",
        "hard_snap_mode": "nearest",
        "hard_snap_iou": 0.65,
    })
    snap_a = interpolate_rgba_pair(flip_a, flip_b, 0.30, depth_a=fda, depth_b=fdb, normal_a=fna, normal_b=fnb, config=snap_near_cfg)
    snap_b = interpolate_rgba_pair(flip_a, flip_b, 0.70, depth_a=fda, depth_b=fdb, normal_a=fna, normal_b=fnb, config=snap_near_cfg)
    assert snap_a.snapped is True and snap_a.warped_iou < 0.65
    assert np.array_equal(snap_a.rgba, flip_a)
    assert snap_a.depth_map is not None and np.array_equal(snap_a.depth_map, fda)
    assert snap_b.snapped is True
    assert np.array_equal(snap_b.rgba, flip_b)

    snap_warp_cfg = FrameGenConfig.from_dict({
        "enabled": True,
        "preset": "fast",
        "hard_snap_mode": "nearest_warped",
        "hard_snap_iou": 0.65,
    })
    snap_w = interpolate_rgba_pair(flip_a, flip_b, 0.30, config=snap_warp_cfg)
    assert snap_w.snapped is True
    # Only the left side (warped A) should have pixels; right side (B) is completely absent!
    assert int(np.max(snap_w.rgba[45:125, 175:215, 3])) == 0

