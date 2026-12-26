"""Headless AI-native CLI for CineForge v7.0."""

from __future__ import annotations

import argparse
import json
import sys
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
from .core.types import CineForgeError
from .pipeline import render_shot
from .pose3d.presets import POSE_PRESETS
from .pose3d.renderer import render_pose_scene
from .qa.inspector import inspect_video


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
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    mpath = Path(args.manifest)
    data = load_manifest(mpath)
    cfg = parse_shot_config(data, base_dir=mpath.parent)
    if args.workers is not None:
        cfg.workers = args.workers
    if args.backend is not None:
        cfg.backend = args.backend
    qa_dir = args.qa_dir
    if args.qa and not qa_dir:
        qa_dir = str(Path(args.out).with_suffix("")) + "_qa"

    res = render_shot(cfg, out_mp4=args.out, qa_dir=qa_dir, qa_frames=args.qa_frames)
    payload = {
        "status": "ok",
        "output_mp4": res.output_mp4,
        "total_frames": res.total_frames,
        "resolution": [res.width, res.height],
        "fps": res.fps,
        "has_audio": res.has_audio,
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
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_qa(args: argparse.Namespace) -> int:
    report = inspect_video(args.video, out_dir=args.out_dir, num_frames=args.frames)
    payload = {
        "status": report.status,
        "contact_sheet": report.contact_sheet_path,
        "resolution": [report.width, report.height],
        "fps": report.fps,
        "duration_s": report.duration_s,
        "video_codec": report.video_codec,
        "has_audio": report.has_audio,
        "warnings": report.warnings,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    proj = Path(args.directory)
    proj.mkdir(parents=True, exist_ok=True)
    pose_sample = {
        "camera": {"preset": "medium", "width": 1920, "height": 1080},
        "characters": [
            {
                "name": "hero",
                "preset": "talking_expressive",
                "proportions": "adult",
                "position": [0.0, 0.0, 0.0],
                "rotation_deg": [0.0, -8.0, 0.0],
            }
        ],
        "outputs": ["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"],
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
        "camera_motion": {"z0": 1.02, "z1": 1.09, "c0": [0.50, 0.50], "c1": [0.51, 0.49], "parallax": 0.35},
        "lights": [
            {"kind": "ambient", "color_kelvin": 6200, "intensity": 0.48},
            {"kind": "directional", "color_kelvin": 3800, "intensity": 0.85, "direction": [0.55, 0.65, 0.55], "cast_shadow": True},
            {"kind": "rim", "color_kelvin": 4200, "intensity": 0.55, "direction": [-0.7, 0.4, 0.3]},
        ],
        "color_grade": {"preset": "desert_warm"},
        "lens": {"vignette_strength": 0.14, "handheld_amp_px": 2.0},
        "audio": {"ambience_kind": "desert_wind"},
    }
    p1 = dump_manifest(proj / "pose.yaml", pose_sample)
    p2 = dump_manifest(proj / "shot.yaml", shot_sample)
    print(json.dumps({"status": "ok", "created": [str(p1), str(p2)]}, indent=2))
    return 0


def _cmd_presets(args: argparse.Namespace) -> int:
    from .audio.ambience import AMBIENCE_PRESETS
    from .cinema.color import COLOR_PRESETS
    from .pose3d.camera3d import CAMERA_PRESETS
    from .pose3d.skeleton import PROPORTION_PRESETS

    print(
        json.dumps(
            {
                "pose_presets": sorted(POSE_PRESETS),
                "camera_presets": sorted(CAMERA_PRESETS),
                "proportion_presets": sorted(PROPORTION_PRESETS),
                "color_presets": sorted(COLOR_PRESETS),
                "ambience_presets": sorted(AMBIENCE_PRESETS),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cineforge",
        description="CineForge v7.0 — Headless AI-native 2D/2.5D/3D Cinema Engine",
    )
    parser.add_argument("--version", action="version", version=f"cineforge {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pose = sub.add_parser("pose", help="Render 3D skeleton poses (Mannequin/OpenPose/Depth/Normal/Silhouette + rig.json)")
    p_pose.add_argument("manifest", help="Path to pose YAML/JSON manifest")
    p_pose.add_argument("--out-dir", "-o", required=True, help="Output directory for pose references & rig.json")
    p_pose.set_defaults(func=_cmd_pose)

    p_render = sub.add_parser("render", help="Render a full 2.5D/3D relit rigged cinematic shot to MP4")
    p_render.add_argument("manifest", help="Path to shot YAML/JSON manifest")
    p_render.add_argument("--out", "-o", required=True, help="Output MP4 file path")
    p_render.add_argument("--qa", action="store_true", help="Run automated Visual QA after rendering")
    p_render.add_argument("--qa-dir", default=None, help="Directory for QA contact sheet and qa_report.json")
    p_render.add_argument("--qa-frames", type=int, default=12, help="Number of frames in QA contact sheet (default: 12)")
    p_render.add_argument("--workers", type=int, default=None, help="Override worker threads for frame compositing")
    p_render.add_argument("--backend", choices=["cpu", "gpu", "auto"], default=None, help="Override lighting backend")
    p_render.set_defaults(func=_cmd_render)

    p_asm = sub.add_parser("assemble", help="Assemble multiple shots with cuts/crossfades and -16 LUFS mastering")
    p_asm.add_argument("manifest", help="Path to sequence YAML/JSON manifest")
    p_asm.add_argument("--out", "-o", required=True, help="Output assembled MP4 path")
    p_asm.set_defaults(func=_cmd_assemble)

    p_qa = sub.add_parser("qa", help="Generate Visual QA contact sheet & diagnostics JSON for any MP4")
    p_qa.add_argument("video", help="Path to MP4 video")
    p_qa.add_argument("--out-dir", "-o", required=True, help="Output directory for contact_sheet.png & qa_report.json")
    p_qa.add_argument("--frames", type=int, default=12, help="Number of frames to sample (default: 12)")
    p_qa.set_defaults(func=_cmd_qa)

    p_init = sub.add_parser("init", help="Scaffold a starter CineForge project with sample manifests")
    p_init.add_argument("directory", help="Target directory to create")
    p_init.set_defaults(func=_cmd_init)

    p_pre = sub.add_parser("presets", help="List all built-in pose, camera, proportion, color, and ambience presets")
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
