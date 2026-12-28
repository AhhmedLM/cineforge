"""Headless AI-native CLI for CineForge v8.0."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .audio.editor import assemble_sequence
from .core.config import (
    dump_manifest,
    load_manifest,
    parse_pose_scene,
    parse_sequence_config,
    parse_shot_config,
)
from .core.image_io import save_image
from .core.types import CineForgeError, ValidationError
from .core.validator import export_json_schema, validate_manifest
from .framegen.config import FRAMEGEN_PRESETS, FrameGenConfig
from .framegen.rig_flow import interpolate_bgr_pair, interpolate_rgba_pair
from .framegen.video import interpolate_video
from .pipeline import render_shot
from .pose3d.dedup import run_pose_dedup
from .pose3d.presets import POSE_PRESETS
from .pose3d.renderer import render_pose_scene
from .pose3d.timeline import render_animatic
from .qa.inspector import inspect_video
from .rig2d.sprite_align import align_sprites_to_pose_map


def _cmd_pose(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    cfg = parse_pose_scene(data)
    outputs = render_pose_scene(cfg, out_dir=args.out_dir)
    payload = {
        "status": "ok",
        "characters": [c.name for c in outputs.posed_characters],
        "resolution": [outputs.camera.width, outputs.camera.height],
        "saved_paths": outputs.saved_paths,
        "light_blockout": outputs.light_blockout_info,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_pose_dedup(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    cfg = parse_pose_scene(data)
    fg_flag: bool | None = True if args.framegen else (False if args.no_framegen else None)
    res = run_pose_dedup(
        cfg,
        out_dir=args.out_dir,
        threshold=args.threshold,
        fps_sample=args.fps_sample,
        framegen=fg_flag,
        framegen_preset=args.framegen_preset,
        max_inbetween_gap=args.max_inbetween_gap,
    )
    payload = {
        "status": "ok",
        "out_dir": res.out_dir,
        "pose_map": res.pose_map_path,
        "prompts": res.prompts_path,
        "unique_pose_counts": res.unique_pose_counts,
        "baseline_pose_counts": res.baseline_pose_counts,
        "framegen_enabled": res.framegen_enabled,
        "inbetween_frame_counts": res.inbetween_frame_counts,
        "sampled_frames": res.sampled_frames,
        "total_video_frames": res.total_video_frames,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_framegen(args: argparse.Namespace) -> int:
    import cv2

    fg_dict: dict[str, object] = {
        "enabled": True,
        "preset": args.preset,
        "blend_mode": args.blend_mode,
        "hard_snap_mode": args.hard_snap_mode,
    }
    if args.hard_snap_occlusion is not None:
        fg_dict["hard_snap_occlusion"] = args.hard_snap_occlusion
    if args.hard_snap_iou is not None:
        fg_dict["hard_snap_iou"] = args.hard_snap_iou
    fg_cfg = FrameGenConfig.from_dict(fg_dict)

    if args.video:
        if not args.out:
            raise ValidationError("Video framegen requires --out <output.mp4>")
        vres = interpolate_video(
            args.video,
            args.out,
            target_fps=args.target_fps,
            slowmo=args.slowmo,
            config=fg_cfg,
            cut_threshold=args.cut_threshold,
            crf=args.crf,
            preset=args.enc_preset,
        )
        print(json.dumps({"status": "ok", **asdict(vres)}, indent=2, ensure_ascii=False))
        return 0

    if not args.a or not args.b:
        raise ValidationError("Specify either --video <in.mp4> --out <out.mp4> OR --a <img_a> --b <img_b> --out-dir <dir>")
    if not args.out_dir:
        raise ValidationError("Image-pair framegen requires --out-dir <directory>")
    steps = max(1, int(args.steps))

    img_a = cv2.imread(str(args.a), cv2.IMREAD_UNCHANGED)
    img_b = cv2.imread(str(args.b), cv2.IMREAD_UNCHANGED)
    if img_a is None or img_b is None:
        raise ValidationError(f"Failed to read input images: {args.a!r}, {args.b!r}")
    if img_a.shape[:2] != img_b.shape[:2]:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_CUBIC)

    joints_a = None
    joints_b = None
    if args.pose_map and args.pose_a and args.pose_b:
        pm = load_manifest(args.pose_map)
        for cdata in (pm.get("characters") or {}).values():
            up = cdata.get("unique_poses") or {}
            if args.pose_a in up and args.pose_b in up:
                joints_a = up[args.pose_a].get("aligned_joints_2d") or up[args.pose_a].get("joints_2d")
                joints_b = up[args.pose_b].get("aligned_joints_2d") or up[args.pose_b].get("joints_2d")
                break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_rgba = img_a.ndim == 3 and img_a.shape[2] == 4 and img_b.ndim == 3 and img_b.shape[2] == 4
    saved: list[dict[str, object]] = []
    for k in range(1, steps + 1):
        t_val = k / float(steps + 1)
        out_file = out_dir / f"inbetween_{k:03d}.png"
        if is_rgba:
            ires = interpolate_rgba_pair(img_a, img_b, t_val, joints_a=joints_a, joints_b=joints_b, config=fg_cfg)
            save_image(out_file, ires.rgba)
            saved.append(
                {
                    "path": str(out_file),
                    "t": round(t_val, 4),
                    "used_skeleton_warp": ires.used_skeleton_warp,
                    "mean_flow_px": ires.mean_flow_px,
                    "occlusion_ratio": ires.occlusion_ratio,
                    "warped_iou": ires.warped_iou,
                    "snapped": ires.snapped,
                }
            )
        else:
            bgr_a = img_a[:, :, :3] if img_a.ndim == 3 else cv2.cvtColor(img_a, cv2.COLOR_GRAY2BGR)
            bgr_b = img_b[:, :, :3] if img_b.ndim == 3 else cv2.cvtColor(img_b, cv2.COLOR_GRAY2BGR)
            mid = interpolate_bgr_pair(bgr_a, bgr_b, t_val, config=fg_cfg)
            save_image(out_file, mid)
            saved.append({"path": str(out_file), "t": round(t_val, 4)})

    print(
        json.dumps(
            {
                "status": "ok",
                "mode": "rgba_pair" if is_rgba else "bgr_pair",
                "preset": args.preset,
                "blend_mode": args.blend_mode,
                "hard_snap_mode": args.hard_snap_mode,
                "steps": steps,
                "outputs": saved,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_animatic(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    cfg = parse_pose_scene(data)
    audio_cfg = None
    if args.audio_manifest:
        am_path = Path(args.audio_manifest)
        shot_cfg = parse_shot_config(load_manifest(am_path), base_dir=am_path.parent)
        audio_cfg = shot_cfg.audio
    info = render_animatic(
        cfg,
        out_mp4=args.out,
        audio_cfg=audio_cfg,
        scale=args.scale,
        fps=args.fps,
    )
    print(json.dumps({"status": "ok", **info}, indent=2, ensure_ascii=False))
    return 0


def _cmd_sprite_align(args: argparse.Namespace) -> int:
    res = align_sprites_to_pose_map(
        pose_map_path=args.pose_map,
        generated_dir=args.generated_dir,
        out_dir=args.out_dir,
        uniform_scale=not args.pose_matched_scale,
        ref_height_px=args.ref_height,
        clean_alpha=not args.no_clean_alpha,
        ground_y=args.ground_y,
        bg_image=args.bg,
    )
    payload = {
        "status": "ok",
        "out_dir": res.out_dir,
        "aligned_pose_map": res.aligned_pose_map_path,
        "pose_strip_qa": res.pose_strip_qa_path,
        "ground_check_overlay": res.ground_check_overlay_path,
        "aligned_count": res.aligned_count,
        "uniform_scales": res.uniform_scales,
        "max_grounded_drift_px": res.max_grounded_drift_px,
        "warnings": res.warnings,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    if args.validate:
        vrep = validate_manifest(data, kind="shot", base_dir=mpath.parent)
        if vrep.status == "fail":
            print(json.dumps(asdict(vrep), indent=2, ensure_ascii=False), file=sys.stderr)
            return 2

    cfg = parse_shot_config(data, base_dir=mpath.parent)
    if args.workers is not None:
        cfg.workers = args.workers
    if args.backend is not None:
        cfg.backend = args.backend
    qa_dir = args.qa_dir
    if args.qa and not qa_dir:
        qa_dir = str(Path(args.out).with_suffix("")) + "_qa"

    res = render_shot(
        cfg,
        out_mp4=args.out,
        qa_dir=qa_dir,
        qa_frames=args.qa_frames,
        preview=bool(args.preview),
    )
    payload = {
        "status": "ok",
        "output_mp4": res.output_mp4,
        "total_frames": res.total_frames,
        "resolution": [res.width, res.height],
        "fps": res.fps,
        "has_audio": res.has_audio,
        "framegen_synthesized_frames": res.framegen_synthesized_frames,
        "framegen_snapped_frames": res.framegen_snapped_frames,
        "audio_diagnostics": asdict(res.audio_diagnostics) if res.audio_diagnostics else None,
        "qa_status": res.qa_report.status if res.qa_report else None,
        "contact_sheet": res.qa_report.contact_sheet_path if res.qa_report else None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    seq_cfg = parse_sequence_config(data, base_dir=mpath.parent)
    res = assemble_sequence(seq_cfg, out_mp4=args.out)
    payload = {
        "status": "ok",
        "output_mp4": res.output_mp4,
        "shot_count": res.shot_count,
        "total_duration_s": round(res.total_duration_s, 3),
        "cut_timestamps_s": res.cut_timestamps_s,
        "color_lock_applied": res.color_lock_applied,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    exp_ld = tuple(float(v) for v in args.expected_light_dir) if args.expected_light_dir else None
    cuts = [float(v) for v in args.cuts] if args.cuts else None
    report = inspect_video(
        args.video,
        out_dir=args.out_dir,
        num_frames=args.frames,
        expected_light_dir=exp_ld,  # type: ignore[arg-type]
        cut_timestamps=cuts,
    )
    payload = {
        "status": report.status,
        "contact_sheet": report.contact_sheet_path,
        "resolution": [report.width, report.height],
        "fps": report.fps,
        "duration_s": report.duration_s,
        "video_codec": report.video_codec,
        "has_audio": report.has_audio,
        "frozen_transitions": report.frozen_transitions,
        "mean_frame_diff": report.mean_frame_diff,
        "audio_metrics": report.audio_metrics,
        "light_direction_check": report.light_direction_check,
        "cut_continuity": report.cut_continuity,
        "warnings": report.warnings,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    rep = validate_manifest(args.manifest, kind=args.kind, check_assets=not args.no_assets)
    print(json.dumps(asdict(rep), indent=2, ensure_ascii=False))
    if args.strict:
        return 0 if rep.status == "pass" else 2
    return 0 if rep.status != "fail" else 2


def _cmd_schema(args: argparse.Namespace) -> int:
    schema = export_json_schema(args.kind)
    print(json.dumps(schema, indent=2, ensure_ascii=False))
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    proj = Path(args.directory)
    proj.mkdir(parents=True, exist_ok=True)
    pose_sample = {
        "camera": {"preset": "medium", "width": 1920, "height": 1080},
        "light_blockout": {
            "azimuth_deg": 42.0,
            "elevation_deg": 38.0,
            "color_kelvin": 3800,
            "ambient_kelvin": 6200,
            "show_arrow": True,
        },
        "characters": [
            {
                "name": "hero",
                "preset": "talking_expressive",
                "proportions": "adult",
                "position": [0.0, 0.0, 0.0],
                "rotation_deg": [0.0, -8.0, 0.0],
                "lock_feet_to_ground": "pin",
            }
        ],
        "outputs": ["mannequin", "openpose", "depth", "normal", "silhouette", "light_blockout", "rig_json"],
    }
    shot_sample = {
        "duration": 3.0,
        "bg_clean": "assets/bg_clean.png",
        "master": "assets/master.png",
        "characters": [
            {
                "name": "hero",
                "char_rgba": "assets/char_rgba.png",
                "rig": "pose_out/rig.json",
                "pose_depth_map": "pose_out/depth.png",
                "pose_normal_map": "pose_out/normal.png",
                "visemes": {
                    "half": "assets/mouth_half.png",
                    "round": "assets/mouth_round.png",
                    "open": "assets/mouth_open.png",
                },
                "eyes_closed": "assets/eyes_closed.png",
            }
        ],
        "camera_motion": {
            "z0": 1.02,
            "z1": 1.09,
            "c0": [0.50, 0.50],
            "c1": [0.51, 0.49],
            "ease": "cinematic_push",
            "parallax": 0.35,
        },
        "lights": [
            {"kind": "ambient", "color_kelvin": 6200, "intensity": 0.48},
            {"kind": "directional", "color_kelvin": 3800, "intensity": 0.85, "direction": [0.55, 0.65, 0.55], "cast_shadow": True},
            {"kind": "rim", "color_kelvin": 4200, "intensity": 0.55, "direction": [-0.7, 0.4, 0.3]},
        ],
        "color_grade": {"preset": "desert_warm"},
        "lens": {"vignette_strength": 0.14, "handheld_amp_px": 2.0},
        "audio": {"ambience_kind": "desert_wind", "loudnorm_mode": "two_pass"},
    }
    p1 = dump_manifest(proj / "pose.yaml", pose_sample)
    p2 = dump_manifest(proj / "shot.yaml", shot_sample)
    print(json.dumps({"status": "ok", "created": [str(p1), str(p2)]}, indent=2))
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    from .audio.ambience import AMBIENCE_PRESETS
    from .cinema.color import COLOR_PRESETS
    from .cinema.motion import EASING_PRESETS
    from .pose3d.camera3d import CAMERA_PRESETS
    from .pose3d.cycles import LOCOMOTION_CYCLES
    from .pose3d.skeleton import PROPORTION_PRESETS

    print(
        json.dumps(
            {
                "pose_presets": sorted(POSE_PRESETS),
                "locomotion_cycles": sorted(LOCOMOTION_CYCLES),
                "camera_presets": sorted(CAMERA_PRESETS),
                "proportion_presets": sorted(PROPORTION_PRESETS),
                "color_presets": sorted(COLOR_PRESETS),
                "tone_mappers": ["aces", "agx", "reinhard", "none"],
                "easing_presets": list(EASING_PRESETS),
                "ambience_presets": sorted(AMBIENCE_PRESETS),
                "contact_socket_modes": ["off", "x_only", "rigid_2d", "tps_micro_reach"],
                "ground_lock_modes": ["pin", "clamp", "off"],
                "loudnorm_modes": ["two_pass", "single_pass", "off"],
                "framegen_presets": sorted(FRAMEGEN_PRESETS),
                "framegen_cadences": ["auto", "ones", "twos"],
                "framegen_blend_modes": ["anti_ghost", "single_warp", "smooth"],
                "framegen_hard_snap_modes": ["nearest", "nearest_warped", "off"],
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cineforge",
        description="CineForge v8.0 — Headless AI-native 2D/2.5D/3D Cinema Engine",
    )
    parser.add_argument("--version", action="version", version=f"cineforge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pose = sub.add_parser("pose", help="Render 3D skeleton poses (Mannequin/OpenPose/Depth/Normal/Silhouette/LightBlockout + rig.json)")
    p_pose.add_argument("manifest", help="Path to pose YAML/JSON manifest")
    p_pose.add_argument("--out-dir", "-o", required=True, help="Output directory for pose references & rig.json")
    p_pose.set_defaults(func=_cmd_pose)

    p_dedup = sub.add_parser("pose-dedup", help="Sample 3D timeline (On Twos), deduplicate poses with Contact/Extremes Lock, export unique_poses/ & pose_map.json")
    p_dedup.add_argument("manifest", help="Path to animated pose YAML/JSON manifest")
    p_dedup.add_argument("--out-dir", "-o", required=True, help="Output directory for unique_poses/, prompts.json & pose_map.json")
    p_dedup.add_argument("--threshold", type=float, default=0.14, help="Pose distance deduplication threshold (default: 0.14)")
    p_dedup.add_argument("--fps-sample", type=int, default=None, help="Override sampling rate (default: manifest fps_sample=12)")
    p_dedup.add_argument("--framegen", action="store_true", help="Enable Douglas-Peucker key-pose reduction for algorithmic RigFlow FrameGen (~40-55% fewer generated PNGs)")
    p_dedup.add_argument("--no-framegen", action="store_true", help="Disable key-pose reduction even if enabled in manifest")
    p_dedup.add_argument("--framegen-preset", choices=sorted(FRAMEGEN_PRESETS), default=None, help="Algorithmic FrameGen keyframe reduction preset (default: balanced)")
    p_dedup.add_argument("--max-inbetween-gap", type=int, default=None, help="Maximum consecutive inbetween samples between key poses")
    p_dedup.set_defaults(func=_cmd_pose_dedup)

    p_fg = sub.add_parser("framegen", help="Pure-algorithmic Frame Generation (RigFlow TPS + DIS Optical Flow) for RGBA sprite pairs or MP4 videos (12->24fps / slow-motion)")
    p_fg.add_argument("--a", default=None, help="First image path (RGBA or BGR) for pair inbetweening")
    p_fg.add_argument("--b", default=None, help="Second image path (RGBA or BGR) for pair inbetweening")
    p_fg.add_argument("--out-dir", "-d", default=None, help="Output directory for synthesized inbetween PNGs (pair mode)")
    p_fg.add_argument("--steps", type=int, default=1, help="Number of intermediate frames to generate between --a and --b (default: 1)")
    p_fg.add_argument("--pose-map", default=None, help="Optional pose_map.json for skeleton-guided TPS alignment in pair mode")
    p_fg.add_argument("--pose-a", default=None, help="Pose ID in --pose-map corresponding to --a")
    p_fg.add_argument("--pose-b", default=None, help="Pose ID in --pose-map corresponding to --b")
    p_fg.add_argument("--video", default=None, help="Input MP4 path for algorithmic video interpolation (12->24fps / slow-motion)")
    p_fg.add_argument("--out", "-o", default=None, help="Output MP4 path (video mode)")
    p_fg.add_argument("--target-fps", type=float, default=None, help="Target output FPS for video mode (e.g. 24)")
    p_fg.add_argument("--slowmo", type=float, default=1.0, help="Slow-motion time stretch factor for video mode (default: 1.0)")
    p_fg.add_argument("--preset", choices=sorted(FRAMEGEN_PRESETS), default="balanced", help="Algorithmic quality preset (default: balanced)")
    p_fg.add_argument("--blend-mode", choices=["anti_ghost", "single_warp", "smooth"], default="anti_ghost", help="Blending strategy: anti_ghost (default), single_warp (zero double-exposure), or smooth")
    p_fg.add_argument("--hard-snap-mode", choices=["nearest", "nearest_warped", "off"], default="nearest", help="Fallback when occlusion is high or silhouette IoU drops (default: nearest)")
    p_fg.add_argument("--hard-snap-occlusion", type=float, default=None, help="Occlusion ratio threshold in (0,1) triggering hard-snap fallback (default: 0.35)")
    p_fg.add_argument("--hard-snap-iou", type=float, default=None, help="Minimum warped silhouette IoU in [0,1] before hard-snap fallback (default: 0.65)")
    p_fg.add_argument("--cut-threshold", type=float, default=0.36, help="Scene-cut detection sensitivity for video mode (default: 0.36)")
    p_fg.add_argument("--crf", type=int, default=15, help="H.264 CRF quality for video mode (default: 15)")
    p_fg.add_argument("--enc-preset", default="medium", help="FFmpeg x264 encoding preset (default: medium)")
    p_fg.set_defaults(func=_cmd_framegen)

    p_anim = sub.add_parser("animatic", help="Render fast 3D blockout animatic MP4 from animated pose timeline before image generation")
    p_anim.add_argument("manifest", help="Path to animated pose YAML/JSON manifest")
    p_anim.add_argument("--out", "-o", required=True, help="Output animatic MP4 path")
    p_anim.add_argument("--audio-manifest", default=None, help="Optional shot.yaml manifest to mix its audio/Foley into animatic")
    p_anim.add_argument("--scale", type=float, default=0.5, help="Resolution scale factor (default: 0.5)")
    p_anim.add_argument("--fps", type=int, default=12, help="Animatic frame rate (default: 12)")
    p_anim.set_defaults(func=_cmd_animatic)

    p_align = sub.add_parser("sprite-align", help="Clean Native RGBA generated poses, align to pose_map.json with uniform scale & ground_y lock, and render pose_strip_qa.png")
    p_align.add_argument("pose_map", help="Path to pose_map.json from cineforge pose-dedup")
    p_align.add_argument("--generated-dir", "-g", required=True, help="Directory containing generated Native RGBA <pose_id>.png files")
    p_align.add_argument("--out-dir", "-o", required=True, help="Output directory for aligned PNGs, pose_map_aligned.json & pose_strip_qa.png")
    p_align.add_argument("--ref-height", type=float, default=None, help="Optional explicit target height in px for tallest pose")
    p_align.add_argument("--ground-y", type=float, default=None, help="Pixel-measured floor Y on bg_clean.png to lock grounded feet (preserves airborne jumps)")
    p_align.add_argument("--bg", default=None, help="Optional bg_clean.png path to render ground_check_overlay.png visual contact QA")
    p_align.add_argument("--pose-matched-scale", action="store_true", help="Scale each pose to its pose3d projected height instead of single uniform sheet scale")
    p_align.add_argument("--no-clean-alpha", action="store_true", help="Skip connected-component alpha cleanup")
    p_align.set_defaults(func=_cmd_sprite_align)

    p_render = sub.add_parser("render", help="Render a full 2.5D/3D relit rigged or pose_map cinematic shot to MP4")
    p_render.add_argument("manifest", help="Path to shot YAML/JSON manifest")
    p_render.add_argument("--out", "-o", required=True, help="Output MP4 file path")
    p_render.add_argument("--qa", action="store_true", help="Run automated Visual & Audio QA after rendering")
    p_render.add_argument("--qa-dir", default=None, help="Directory for QA contact sheet and qa_report.json")
    p_render.add_argument("--qa-frames", type=int, default=12, help="Number of frames in QA contact sheet (default: 12)")
    p_render.add_argument("--workers", type=int, default=None, help="Override worker threads for frame compositing")
    p_render.add_argument("--backend", choices=["cpu", "gpu", "auto"], default=None, help="Override lighting backend")
    p_render.add_argument("--preview", action="store_true", help="Fast low-res draft render (<=960px, 12fps, ultrafast)")
    p_render.add_argument("--validate", action="store_true", help="Run strict preflight manifest & asset validation before rendering")
    p_render.set_defaults(func=_cmd_render)

    p_asm = sub.add_parser("assemble", help="Assemble multiple shots with color_lock, cuts/crossfades, and 2-pass -16 LUFS mastering")
    p_asm.add_argument("manifest", help="Path to sequence YAML/JSON manifest")
    p_asm.add_argument("--out", "-o", required=True, help="Output assembled MP4 path")
    p_asm.set_defaults(func=_cmd_assemble)

    p_qa = sub.add_parser("qa", help="Generate Visual & Audio QA contact sheet & diagnostics JSON for any MP4")
    p_qa.add_argument("video", help="Path to MP4 video")
    p_qa.add_argument("--out-dir", "-o", required=True, help="Output directory for contact_sheet.png & qa_report.json")
    p_qa.add_argument("--frames", type=int, default=12, help="Number of frames to sample (default: 12)")
    p_qa.add_argument("--expected-light-dir", nargs=3, type=float, default=None, metavar=("LX", "LY", "LZ"), help="Expected camera-space light vector for lighting continuity QA")
    p_qa.add_argument("--cuts", nargs="*", type=float, default=None, help="Cut timestamps (seconds) to check cross-cut CIE-Lab color continuity")
    p_qa.set_defaults(func=_cmd_qa)

    p_val = sub.add_parser("validate", help="Preflight validate a pose, shot, or sequence manifest (keys, curves, Native RGBA, paths, anti-slacking)")
    p_val.add_argument("manifest", help="Path to YAML/JSON manifest")
    p_val.add_argument("--kind", choices=["auto", "pose", "shot", "sequence"], default="auto", help="Manifest kind (default: auto)")
    p_val.add_argument("--no-assets", action="store_true", help="Skip checking asset files on disk")
    p_val.add_argument("--strict", action="store_true", help="Fail (exit code 2) on ANY warning as well as error")
    p_val.set_defaults(func=_cmd_validate)

    p_sch = sub.add_parser("schema", help="Export machine-readable JSON Schema for pose, shot, sequence, or pose_map manifests")
    p_sch.add_argument("kind", choices=["pose", "shot", "sequence", "pose_map"], help="Manifest schema kind")
    p_sch.set_defaults(func=_cmd_schema)

    p_init = sub.add_parser("init", help="Scaffold a starter CineForge v8.0 project with sample manifests")
    p_init.add_argument("directory", help="Target directory to create")
    p_init.set_defaults(func=_cmd_init)

    p_pre = sub.add_parser("presets", help="List all built-in pose, locomotion cycle, camera, proportion, color, easing, and audio presets")
    p_pre.set_defaults(func=_cmd_presets)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except CineForgeError as exc:
        print(json.dumps({"status": "error", "error": type(exc).__name__, "message": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
