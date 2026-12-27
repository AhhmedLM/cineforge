"""Comprehensive unit & end-to-end tests for all CineForge v8.0 upgrades."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import cineforge as cf
from cineforge import (
    AudioConfig,
    Camera3D,
    Camera3DConfig,
    CharacterRigSpec,
    CinemaColorPipeline,
    ColorGradeConfig,
    HingedPlane,
    HumanoidSkeleton,
    KeyframeTrack,
    LensConfig,
    LightBlockoutConfig,
    LightSpec,
    PoseCharacterSpec,
    PoseSceneConfig,
    PropLayerSpec,
    SequenceConfig,
    ShotConfig,
    ValidationError,
    VectorKeyframeTrack,
    align_sprites_to_pose_map,
    analyze_audio_dynamics,
    apply_contact_socket,
    apply_directional_motion_blur,
    apply_lens_effects,
    apply_soft_knee_compressor,
    assemble_sequence,
    clean_sprite_alpha,
    compute_pose_distance,
    dump_manifest,
    ease_value,
    export_json_schema,
    inspect_video,
    match_color_lab,
    measure_sprite_anchors,
    mix_audio_tracks,
    parse_shot_config,
    render_animatic,
    render_pose_scene,
    render_shot,
    resolve_light_blockout,
    run_pose_dedup,
    validate_manifest,
    write_wav_pcm16,
)
from cineforge.cli import main as cli_main
from cineforge.pose3d.skeleton import slerp_euler_deg
from cineforge.scene3d.compositor import Scene3DCompositor, SceneLayer
from cineforge.scene3d.lighting import build_portal_mask, evaluate_lights_at, render_cast_shadows
from cineforge.scene3d.maps import estimate_background_maps, estimate_character_maps


def test_motion_custom_bezier_hold_validation_and_vectors() -> None:
    # Custom 4-float cubic-bezier matches named ease_in
    assert np.isclose(ease_value(0.5, [0.42, 0.0, 1.0, 1.0]), ease_value(0.5, "ease_in"), atol=1e-4)
    assert ease_value(0.5, "hold") == 0.0
    assert ease_value(1.0, "hold") == 1.0

    # Invalid easing name or non-monotonic X raises ValidationError
    with pytest.raises(ValidationError):
        ease_value(0.5, "nonexistent_curve")
    with pytest.raises(ValidationError):
        ease_value(0.5, [-0.2, 0.0, 1.0, 1.0])

    track = KeyframeTrack(
        [
            {"t": 0.0, "v": 0.0, "ease": [0.42, 0.0, 1.0, 1.0]},
            {"t": 2.0, "v": 100.0, "ease": "ease_in"},
        ]
    )
    assert track.has_trailing_ease is True
    assert 0.0 < track.evaluate(1.0) < 50.0  # ease_in stays below linear midpoint
    assert track.velocity(1.5) > track.velocity(0.5) > 0.0

    vtrack = VectorKeyframeTrack(
        [
            {"t": 0.0, "v": [0.0, 170.0, 0.0], "ease": "linear"},
            {"t": 1.0, "v": [0.0, -170.0, 0.0]},
        ],
        wrap_deg=True,
    )
    mid = vtrack.evaluate(0.5)
    # Shortest wrap from 170 -> -170 passes through 180, not 0!
    assert abs(abs(mid[1]) - 180.0) < 1e-3

    # Verify top-level SDK exports requested in upgrade notes
    assert hasattr(cf, "apply_lens_effects")
    assert hasattr(cf, "mux_video_and_audio")
    assert hasattr(cf, "write_wav_pcm16")
    assert hasattr(cf, "KeyframeTrack")


def test_audio_nan_guard_foley_stereo_compressor_and_dynamics(tmp_path: Path) -> None:
    # NaN guard raises immediately before PCM int16 conversion
    bad = np.array([0.0, float("nan"), 0.1], dtype=np.float32)
    with pytest.raises(ValidationError):
        write_wav_pcm16(tmp_path / "bad.wav", bad, sr=44100)

    # Create short dramatic thud Foley sample
    sr = 44100
    t_thud = np.linspace(0.0, 0.25, int(sr * 0.25), dtype=np.float32)
    thud = np.sin(2.0 * math.pi * 85.0 * t_thud) * np.exp(-t_thud * 18.0) * 0.92
    thud_wav = write_wav_pcm16(tmp_path / "door_thud.wav", thud.astype(np.float32), sr=sr)

    # Soft-knee compressor controls high peaks cleanly
    comp = apply_soft_knee_compressor(thud.astype(np.float32), sr=sr, threshold_db=-12.0, ratio=3.0)
    assert float(np.max(np.abs(comp))) < float(np.max(np.abs(thud)))

    # Stereo Foley mix with dynamic jump detection
    diags = []
    cfg = AudioConfig(
        ambience_kind="hearth_interior",
        ambience_gain=0.12,
        channels=2,
        foley_events=[
            {"at": 0.60, "sample": str(thud_wav), "gain_db": 0.0, "pan": 0.85, "pitch_jitter_st": 0.5},
        ],
        soft_knee_compressor={"enabled": True, "threshold_db": -8.0, "ratio": 2.0},
        dynamic_jump_warn_db=15.0,
    )
    mix = mix_audio_tracks(1.2, cfg, out_wav=tmp_path / "stereo_mix.wav", diagnostics_out=diags)
    assert mix is not None and mix.ndim == 2 and mix.shape[1] == 2
    # Right channel should be louder at pan=+0.85 around t=0.60..0.75s
    s0, s1 = int(0.60 * sr), int(0.75 * sr)
    assert float(np.mean(np.abs(mix[s0:s1, 1]))) > float(np.mean(np.abs(mix[s0:s1, 0]))) * 1.4
    assert len(diags) == 1 and not diags[0].has_nan_or_inf
    # Quiet ambience -> loud slam triggers dynamic jump metric
    assert diags[0].max_dynamic_jump_db > 10.0

    # Direct silence / jump check
    silent_diag = analyze_audio_dynamics(np.zeros(4096, dtype=np.float32), sr=sr)
    assert silent_diag.is_silent is True


def test_hinged_plane_light_sweep_motion_blur_and_synced_shadows(tmp_path: Path) -> None:
    w, h = 320, 180
    door_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.rectangle(door_rgba, (100, 20), (220, 160), (60, 90, 140, 255), -1)

    hp = HingedPlane(
        src_rgba=door_rgba,
        cfg={
            "mode": "hinge_3d",
            "hinge_edge": "left",
            "rest_quad": [[100, 20], [220, 20], [220, 160], [100, 160]],
            "edge_thickness_px": 14.0,
            "keyframes": {
                "angle_deg": [
                    {"t": 0.0, "v": 0.0, "ease": "ease_in"},
                    {"t": 1.0, "v": 65.0},
                ]
            },
        },
        canvas_size=(w, h),
    )
    st0 = hp.render_at(0.0, fps=24)
    st1 = hp.render_at(0.85, fps=24)
    # Normal rotates as door swings (+X component grows with angle)
    assert float(st1.normal_map[90, 130, 0]) > float(st0.normal_map[90, 130, 0]) + 0.3
    # Far edge moves horizontally & produces velocity for motion blur
    assert st1.far_edge[0][0] != st0.far_edge[0][0]
    assert math.hypot(*st1.far_edge_vel_px_per_frame) > 0.5

    # Unified light_sweep_anchor portal mask moves smoothly with far_edge
    lt_sweep = LightSpec(kind="directional", sweep_anchor="door.far_edge", sweep_side="right", sweep_softness_px=16.0)
    m0 = build_portal_mask(h, w, lt_sweep, prop_anchors={"door.far_edge": st0.far_edge})
    m1 = build_portal_mask(h, w, lt_sweep, prop_anchors={"door.far_edge": st1.far_edge})
    assert m0 is not None and m1 is not None
    assert float(np.mean(m1)) > float(np.mean(m0))  # as door swings closed/left, right opening widens

    # Directional motion blur blurs fast layers cleanly without dark fringe corruption
    blurred = apply_directional_motion_blur(st1.rgba, vx_px=18.0, vy_px=0.0, shutter_fraction=0.5, min_speed_px=5.0)
    assert blurred.shape == st1.rgba.shape
    assert not np.array_equal(blurred, st1.rgba)

    # Thread-safe animated light evaluation does not mutate original spec
    lt_anim = LightSpec(
        kind="point",
        intensity=0.2,
        color_kelvin=3000.0,
        keyframes={
            "intensity": [{"t": 0.0, "v": 0.2, "ease": "linear"}, {"t": 1.0, "v": 1.4}],
            "color_kelvin": [{"t": 0.0, "v": 2500.0, "ease": "linear"}, {"t": 1.0, "v": 6500.0}],
        },
    )
    ev = evaluate_lights_at([lt_anim], t=0.5)[0]
    assert np.isclose(ev.intensity, 0.8, atol=1e-3)
    assert np.isclose(ev.color_kelvin or 0.0, 4500.0, atol=1.0)
    assert lt_anim.intensity == 0.2  # original untouched!

    # Synced cast shadows follow offset_xy & support backlit forward projection + ground_y!
    bg = np.full((h, w, 3), 180, dtype=np.uint8)
    bg_d, bg_n = estimate_background_maps(bg)
    char = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.rectangle(char, (40, 40), (80, 120), (100, 130, 160, 255), -1)
    cd, cn = estimate_character_maps(char)
    backlit = [LightSpec(kind="directional", direction=(0.3, 0.6, -0.7), cast_shadow=True, shadow_opacity=0.60, shadow_softness=8.0)]
    comp = Scene3DCompositor(w, h, lights=backlit, lighting_strength=0.0)
    frame_shifted, _ = comp.compose_frame(
        bg_layer=SceneLayer("bg", bg, 1.0, bg_d, bg_n),
        fg_layers=[SceneLayer("c", char, 0.5, cd, cn, offset_xy=(160.0, 0.0), casts_shadow=True, ground_y=120.0)],
        t=0.0,
    )
    frame_airborne, _ = comp.compose_frame(
        bg_layer=SceneLayer("bg", bg, 1.0, bg_d, bg_n),
        fg_layers=[SceneLayer("c", char, 0.5, cd, cn, offset_xy=(160.0, 0.0), casts_shadow=True, ground_y=150.0)],
        t=0.0,
    )
    comp.close()
    # Grounded backlit shadow appears below shifted character (x=175..255), NOT at original x=20..95!
    assert float(np.mean(frame_shifted[122:155, 175:255])) < float(np.mean(frame_shifted[122:155, 20:95])) - 15.0
    # Airborne jump softens & fades shadow while keeping it anchored on ground_y=150
    assert float(np.mean(frame_airborne[150:176, 175:255])) < float(np.mean(frame_airborne[150:176, 20:95])) - 4.0

    # Direct backlit forward shadow check
    sh_fwd = render_cast_shadows(bg, [char[:, :, 3]], backlit, shadow_ground_ys=[130.0])
    assert float(np.mean(sh_fwd[132:175, 20:100])) < 175.0


def test_pose3d_timeline_slerp_clamp_light_blockout_dedup_align_and_render(tmp_path: Path) -> None:
    from cineforge.pose3d.skeleton import euler_deg_to_matrix

    # 1. SLERP shortest-path check (exact 3D rotation matrix equivalence at 180 deg, NOT 0 deg!)
    mid_e = slerp_euler_deg([0.0, 170.0, 0.0], [0.0, -170.0, 0.0], 0.5)
    assert np.allclose(euler_deg_to_matrix(*mid_e), euler_deg_to_matrix(0.0, 180.0, 0.0), atol=1e-4)

    # 2. Clamp ground lock allows airborne jump above y=0 while clamping floor penetration
    skel = HumanoidSkeleton(height_m=1.75)
    air = skel.pose(PoseCharacterSpec(name="jumper", position=(0.0, 0.35, 0.0), lock_feet_to_ground="clamp"))
    min_y_air = min(float(air.joints_world[k][1]) for k in ("l_foot", "r_foot", "l_ankle", "r_ankle"))
    assert min_y_air > 0.30
    sunk = skel.pose(PoseCharacterSpec(name="sunk", position=(0.0, -0.5, 0.0), lock_feet_to_ground="clamp"))
    min_y_sunk = min(float(sunk.joints_world[k][1]) for k in ("l_foot", "r_foot", "l_ankle", "r_ankle"))
    assert min_y_sunk >= 0.02

    # 3. Light Direction Blockout adapts world light automatically across camera angles
    lb = LightBlockoutConfig(world_dir=(0.8, 0.5, 0.3), color_kelvin=3800)
    cam_front = Camera3D(Camera3DConfig(position=(0.0, 1.4, 3.6), target=(0.0, 1.1, 0.0), width=320, height=180))
    cam_reverse = Camera3D(Camera3DConfig(position=(0.0, 1.4, -3.6), target=(0.0, 1.1, 0.0), width=320, height=180))
    info_front = resolve_light_blockout(lb, cam_front)
    info_rev = resolve_light_blockout(lb, cam_reverse)
    # Reversing camera 180 deg flips screen-space X lighting side!
    assert info_front["camera_space_dir"][0] * info_rev["camera_space_dir"][0] < 0.0
    assert info_front["rim_side"] != info_rev["rim_side"]
    assert "3800K" in info_front["prompt_directive"]

    # 4. Animated 3D timeline -> pose-dedup (with Contact Lock) + animatic
    pose_scene = PoseSceneConfig(
        camera=Camera3DConfig(position=(0.0, 1.35, 4.2), target=(0.0, 1.05, 0.0), width=320, height=180),
        light_blockout=lb,
        duration=1.0,
        fps=24,
        fps_sample=12,
        characters=[
            PoseCharacterSpec(
                name="runner",
                preset="running",
                position=(-0.5, 0.0, 0.0),
                rotation_deg=(0.0, 90.0, 0.0),
                lock_feet_to_ground="clamp",
                keyframes={
                    "root_x": [{"t": 0.0, "v": -0.5, "ease": "linear"}, {"t": 1.0, "v": 0.5}],
                    "r_shoulder": [
                        {"t": 0.0, "v": [-50.0, 0.0, -14.0], "ease": "ease_in_out"},
                        {"t": 0.5, "v": [45.0, 0.0, -14.0], "ease": "ease_in_out"},
                        {"t": 1.0, "v": [-50.0, 0.0, -14.0]},
                    ],
                },
                contacts=[
                    {"t": 0.5, "type": "hand_to_shoulder", "joint": "r_hand", "target_char": "rival", "target_joint": "l_shoulder"}
                ],
            ),
            PoseCharacterSpec(
                name="rival",
                preset="standing_hero",
                position=(0.6, 0.0, 0.0),
                rotation_deg=(0.0, -90.0, 0.0),
            ),
        ],
    )

    # Render fast animatic MP4
    anim_info = render_animatic(pose_scene, out_mp4=tmp_path / "animatic.mp4", scale=0.5, fps=12)
    assert Path(anim_info["output_mp4"]).exists()

    # Run pose-dedup
    dedup_dir = tmp_path / "dedup"
    dres = run_pose_dedup(pose_scene, out_dir=dedup_dir, threshold=0.16, fps_sample=12)
    assert Path(dres.pose_map_path).exists()
    assert Path(dres.prompts_path).exists()
    # Static rival collapses to 1 unique pose; moving runner has multiple unique poses including contact frame!
    assert dres.unique_pose_counts["rival"] == 1
    assert 2 <= dres.unique_pose_counts["runner"] < dres.sampled_frames
    runner_frames = dres.pose_map["characters"]["runner"]["frames"]
    assert len(runner_frames) == 24
    # Contact lock verified: frame at t=0.5s has contact_socket and its pose_id is marked is_contact=True
    contact_frames = [f for f in runner_frames if f["contact_sockets"]]
    assert len(contact_frames) >= 1
    assert all(f["is_contact"] for f in contact_frames)

    # 5. Sprite hygiene (border bleed removal + top-22% head_cx lock) + sprite-align
    gen_dir = tmp_path / "gen_rgba"
    gen_dir.mkdir()
    for cname, cdata in dres.pose_map["characters"].items():
        for pid in cdata["unique_poses"]:
            sp = np.zeros((180, 320, 4), dtype=np.uint8)
            # Draw stylized body + head centered at x=160, plus asymmetric extended leg to the right
            cv2.circle(sp, (160, 42), 16, (180, 195, 220, 255), -1)
            cv2.rectangle(sp, (148, 56), (172, 115), (90, 120, 175, 255), -1)
            cv2.line(sp, (160, 112), (245, 145), (70, 90, 140, 255), 10)  # long asymmetric leg
            # Add stray neighboring-cell fragment touching left border (must be cleaned!)
            cv2.rectangle(sp, (0, 60), (14, 95), (200, 100, 100, 255), -1)
            cv2.imwrite(str(gen_dir / f"{pid}.png"), sp)

            cleaned = clean_sprite_alpha(sp)
            assert int(np.max(cleaned[60:95, 0:14, 3])) == 0  # border bleed stripped!
            meas = measure_sprite_anchors(cleaned)
            # head_cx stays locked tightly near 160 despite long leg pulling full-body centroid right!
            assert abs(meas["head_cx"] - 160.0) < 6.0

    align_dir = tmp_path / "aligned"
    ares = align_sprites_to_pose_map(dres.pose_map_path, gen_dir, align_dir)
    assert Path(ares.aligned_pose_map_path).exists()
    assert Path(ares.pose_strip_qa_path).exists()
    assert ares.aligned_count == sum(dres.unique_pose_counts.values())

    # 6. Contact socket solver (tps_micro_reach keeps feet anchored while shifting contact effector)
    sample_png = next((align_dir / "runner").glob("*.png"))
    sample_rgba = cv2.imread(str(sample_png), cv2.IMREAD_UNCHANGED)
    m_before = measure_sprite_anchors(sample_rgba)
    snapped = apply_contact_socket(
        sample_rgba,
        source_xy=(m_before["head_cx"] + 15.0, m_before["foot_y"] - 55.0),
        target_xy=(m_before["head_cx"] + 30.0, m_before["foot_y"] - 62.0),
        mode="tps_micro_reach",
        foot_y=m_before["foot_y"],
    )
    m_after = measure_sprite_anchors(snapped)
    assert abs(m_after["foot_y"] - m_before["foot_y"]) < 4.0  # feet stay planted!

    # 7. End-to-end render_shot using pose_map_aligned.json + depth_composite + light_blockout + preview
    bg = np.full((180, 320, 3), (95, 110, 130), dtype=np.uint8)
    bg_p = tmp_path / "bg.png"
    cv2.imwrite(str(bg_p), bg)

    shot_cfg = ShotConfig(
        duration=1.0,
        bg_clean=str(bg_p),
        width=320,
        height=180,
        fps=24,
        preset="ultrafast",
        crf=20,
        depth_composite=True,
        light_blockout=lb,
        characters=[
            CharacterRigSpec(
                name="runner",
                pose_map=ares.aligned_pose_map_path,
                contact_socket_mode="tps_micro_reach",
                mesh_deform={"enabled": True, "sway_px": 2.0},
                motion_blur={"enabled": True, "min_speed_px": 2.0},
            ),
            CharacterRigSpec(
                name="rival",
                pose_map=ares.aligned_pose_map_path,
                z_depth=0.52,
            ),
        ],
        audio=AudioConfig(ambience_kind="night_air", loudnorm_mode="two_pass"),
    )
    res = render_shot(shot_cfg, out_mp4=tmp_path / "pose_map_shot.mp4", qa_dir=tmp_path / "qa", qa_frames=4)
    assert Path(res.output_mp4).exists()
    assert res.qa_report is not None
    assert res.qa_report.audio_metrics
    assert res.qa_report.light_direction_check


def test_color_lock_lab_match_validator_schema_and_cli(tmp_path: Path, capsys) -> None:
    # 1. CIE-Lab color matching shifts cool image toward warm reference
    warm_ref = np.full((120, 160, 3), (70, 130, 210), dtype=np.uint8)  # BGR warm orange
    cool_src = np.full((120, 160, 3), (200, 135, 80), dtype=np.uint8)  # BGR cool blue
    matched = match_color_lab(cool_src, warm_ref, strength=0.8)
    assert float(np.mean(matched[:, :, 2])) > float(np.mean(cool_src[:, :, 2])) + 40.0

    # 2. Sequence assembly with color_lock propagates grade & avoids double loudnorm
    bg1 = tmp_path / "bg1.png"
    bg2 = tmp_path / "bg2.png"
    cv2.imwrite(str(bg1), warm_ref)
    cv2.imwrite(str(bg2), cool_src)
    s1 = dump_manifest(
        tmp_path / "s1.yaml",
        {"duration": 0.6, "bg_clean": "bg1.png", "width": 320, "height": 180, "preset": "ultrafast", "audio": {"ambience_kind": "night_air"}},
    )
    s2 = dump_manifest(
        tmp_path / "s2.yaml",
        {"duration": 0.6, "bg_clean": "bg2.png", "width": 320, "height": 180, "preset": "ultrafast", "audio": {"ambience_kind": "night_air"}},
    )
    seq = SequenceConfig(
        shots=[
            {"manifest": str(s1), "transition": "cut"},
            {"manifest": str(s2), "transition": "cut"},
        ],
        color_lock=ColorGradeConfig(preset="desert_warm", color_match_strength=0.75),
        width=320,
        height=180,
        fps=24,
        preset="ultrafast",
        crf=20,
    )
    asm = assemble_sequence(seq, out_mp4=tmp_path / "locked_film.mp4")
    assert asm.color_lock_applied is True
    assert asm.cut_timestamps_s and len(asm.cut_timestamps_s) == 1
    qa_seq = inspect_video(asm.output_mp4, out_dir=tmp_path / "qa_seq", num_frames=4, cut_timestamps=asm.cut_timestamps_s)
    assert len(qa_seq.cut_continuity) == 1

    # 3. Validator catches typos, green-screen chroma PNG, bad sweep_anchor & trailing ease
    green = np.full((64, 64, 4), (0, 255, 0, 255), dtype=np.uint8)
    green_p = tmp_path / "green.png"
    cv2.imwrite(str(green_p), green)
    bad_shot = dump_manifest(
        tmp_path / "bad_shot.yaml",
        {
            "duration": 1.0,
            "bg_clean": "bg1.png",
            "color_grading": {"preset": "desert_warm"},  # typo!
            "characters": [{"name": "c1", "char_rgba": "green.png"}],
            "lights": [
                {
                    "kind": "directional",
                    "sweep_anchor": "missing_door.far_edge",
                    "keyframes": {"intensity": [{"t": 0.0, "v": 0.5}, {"t": 1.0, "v": 1.0, "ease": "ease_in"}]},
                }
            ],
        },
    )
    rep = validate_manifest(bad_shot)
    assert rep.status == "fail"
    assert any("missing_door" in e for e in rep.errors)
    assert any("color_grade" in w for w in rep.warnings)
    assert any("green-screen" in w for w in rep.warnings)
    assert any("final keyframe" in w for w in rep.warnings)

    # 4. Schema + CLI commands smoke test
    for kind in ("pose", "shot", "sequence", "pose_map"):
        sch = export_json_schema(kind)
        assert "$schema" in sch

    assert cli_main(["presets"]) == 0
    out_pre = json.loads(capsys.readouterr().out)
    assert "cinematic_push" in out_pre["easing_presets"]
    assert "tps_micro_reach" in out_pre["contact_socket_modes"]

    assert cli_main(["schema", "shot"]) == 0
    _ = json.loads(capsys.readouterr().out)

    assert cli_main(["validate", str(s1)]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["status"] == "pass"

    assert cli_main(["render", str(s1), "--out", str(tmp_path / "prev.mp4"), "--preview", "--validate"]) == 0
    prev_out = json.loads(capsys.readouterr().out)
    assert prev_out["fps"] == 12
    _ = (parse_shot_config, CinemaColorPipeline, LensConfig, PropLayerSpec, apply_lens_effects, render_pose_scene, compute_pose_distance)
