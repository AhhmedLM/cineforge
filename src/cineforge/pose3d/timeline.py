"""Animated 3D pose timeline evaluator (SLERP + camera keyframes) and fast 3D blockout animatic renderer."""

from __future__ import annotations

import copy
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2

from ..audio.mixer import mix_audio_tracks, mux_video_and_audio
from ..cinema.motion import KeyframeTrack, VectorKeyframeTrack, ease_value, normalize_ease_spec
from ..core.types import (
    AudioConfig,
    Camera3DConfig,
    PoseCharacterSpec,
    PoseSceneConfig,
    RenderError,
)
from .camera3d import Camera3D
from .light_blockout import draw_light_blockout_overlay
from .renderer import render_pose_scene
from .skeleton import (
    JOINT_PARENTS,
    HumanoidSkeleton,
    PosedCharacter,
    resolve_joint_name,
    slerp_euler_deg,
)


def _eval_slerp_euler_track(entries: list[dict[str, Any]], t: float) -> list[float]:
    """Evaluate a keyframed Euler [rx, ry, rz] track using gimbal-safe quaternion SLERP."""
    frames = sorted(
        [(float(kf["t"]), [float(v) for v in kf["v"]], normalize_ease_spec(kf.get("ease", "ease_in_out"))) for kf in entries],
        key=lambda item: item[0],
    )
    if not frames:
        return [0.0, 0.0, 0.0]
    if t <= frames[0][0]:
        return list(frames[0][1])
    if t >= frames[-1][0]:
        return list(frames[-1][1])
    for i in range(len(frames) - 1):
        t0, e0, ease_spec = frames[i]
        t1, e1, _ = frames[i + 1]
        if t0 <= t <= t1:
            if abs(t1 - t0) < 1e-9:
                return list(e1 if t >= t1 else e0)
            u = ease_value((t - t0) / (t1 - t0), ease_spec)
            return slerp_euler_deg(e0, e1, u)
    return list(frames[-1][1])


def evaluate_camera_at(config: PoseSceneConfig, t: float) -> Camera3DConfig:
    """Evaluate animated camera_keyframes at time t."""
    cam_cfg = copy.copy(config.camera)
    ckf = config.camera_keyframes or {}
    if not ckf:
        return cam_cfg

    # When animated camera keyframes exist, resolve preset into explicit base position/target/focal first
    if cam_cfg.preset:
        base_cam = Camera3D(cam_cfg)
        cam_cfg.position = (float(base_cam.position[0]), float(base_cam.position[1]), float(base_cam.position[2]))
        cam_cfg.target = (float(base_cam.target[0]), float(base_cam.target[1]), float(base_cam.target[2]))
        cam_cfg.focal_mm = float(base_cam.focal_mm)
        cam_cfg.preset = None

    if "position" in ckf and ckf["position"]:
        v = VectorKeyframeTrack(ckf["position"], default_value=cam_cfg.position).evaluate(t)
        cam_cfg.position = (float(v[0]), float(v[1]), float(v[2]))
    else:
        px = KeyframeTrack(ckf["pos_x"], cam_cfg.position[0]).evaluate(t) if "pos_x" in ckf else cam_cfg.position[0]
        py = KeyframeTrack(ckf["pos_y"], cam_cfg.position[1]).evaluate(t) if "pos_y" in ckf else cam_cfg.position[1]
        pz = KeyframeTrack(ckf["pos_z"], cam_cfg.position[2]).evaluate(t) if "pos_z" in ckf else cam_cfg.position[2]
        cam_cfg.position = (float(px), float(py), float(pz))

    if "target" in ckf and ckf["target"]:
        v = VectorKeyframeTrack(ckf["target"], default_value=cam_cfg.target).evaluate(t)
        cam_cfg.target = (float(v[0]), float(v[1]), float(v[2]))
    if "focal_mm" in ckf and ckf["focal_mm"]:
        cam_cfg.focal_mm = max(10.0, KeyframeTrack(ckf["focal_mm"], cam_cfg.focal_mm).evaluate(t))
    if "roll_deg" in ckf and ckf["roll_deg"]:
        cam_cfg.roll_deg = KeyframeTrack(ckf["roll_deg"], cam_cfg.roll_deg).evaluate(t)
    return cam_cfg


def _resolved_character_keyframes(
    spec: PoseCharacterSpec,
    duration: float,
) -> dict[str, list[dict[str, Any]]]:
    """Merge built-in locomotion `cycle` keyframes (if set) with explicit user `keyframes` overrides."""
    if not spec.cycle:
        return spec.keyframes
    from .cycles import build_locomotion_keyframes

    eff_dur = float(duration) if duration > 0.0 else 1.0
    merged = build_locomotion_keyframes(
        spec.cycle,
        duration=eff_dur,
        base_position=spec.position,
        base_rotation_deg=spec.rotation_deg,
        height_m=spec.height_m,
    )
    if spec.keyframes:
        # If user provides explicit position, drop auto root_x/y/z overrides
        if "position" in spec.keyframes:
            for rk in ("root_x", "root_y", "root_z"):
                merged.pop(rk, None)
        merged.update(spec.keyframes)
    return merged


def evaluate_character_spec_at(
    spec: PoseCharacterSpec,
    t: float,
    duration: float = 0.0,
) -> PoseCharacterSpec:
    """Evaluate all character position, root rotation, cycle, joint SLERP, and IK target keyframes at time t."""
    kf = _resolved_character_keyframes(spec, duration=duration)
    if not kf:
        return copy.deepcopy(spec)

    out = copy.deepcopy(spec)

    # Root world position (supports `position` vec3 OR scalar `root_x`/`root_y`/`root_z`)
    if "position" in kf and kf["position"]:
        v = VectorKeyframeTrack(kf["position"], default_value=out.position).evaluate(t)
        out.position = (float(v[0]), float(v[1]), float(v[2]))
    else:
        rx = KeyframeTrack(kf["root_x"], out.position[0]).evaluate(t) if "root_x" in kf else out.position[0]
        ry = KeyframeTrack(kf["root_y"], out.position[1]).evaluate(t) if "root_y" in kf else out.position[1]
        rz = KeyframeTrack(kf["root_z"], out.position[2]).evaluate(t) if "root_z" in kf else out.position[2]
        out.position = (float(rx), float(ry), float(rz))

    # Root world rotation (supports `rotation_deg` vec3 OR scalar `yaw_deg`/`pitch_deg`/`roll_deg`)
    if "rotation_deg" in kf and kf["rotation_deg"]:
        rot = _eval_slerp_euler_track(kf["rotation_deg"], t)
        out.rotation_deg = (rot[0], rot[1], rot[2])
    else:
        pitch = KeyframeTrack(kf["pitch_deg"], out.rotation_deg[0]).evaluate(t) if "pitch_deg" in kf else out.rotation_deg[0]
        yaw = KeyframeTrack(kf["yaw_deg"], out.rotation_deg[1]).evaluate(t) if "yaw_deg" in kf else out.rotation_deg[1]
        roll = KeyframeTrack(kf["roll_deg"], out.rotation_deg[2]).evaluate(t) if "roll_deg" in kf else out.rotation_deg[2]
        out.rotation_deg = (float(pitch), float(yaw), float(roll))

    # Joint rotations (SLERP) & animated IK targets
    for ch_name, entries in kf.items():
        if not isinstance(entries, list) or not entries:
            continue
        if ch_name in {"position", "root_x", "root_y", "root_z", "rotation_deg", "yaw_deg", "pitch_deg", "roll_deg"}:
            continue
        if ch_name.startswith("ik:") or ch_name.startswith("ik_targets."):
            eff = ch_name.split(":", 1)[1] if ":" in ch_name else ch_name.split(".", 1)[1]
            v = VectorKeyframeTrack(entries).evaluate(t)
            base_ik = dict(out.ik_targets.get(eff, {}))
            base_ik["target"] = [float(v[0]), float(v[1]), float(v[2])]
            out.ik_targets[eff] = base_ik
            continue
        jname = resolve_joint_name(ch_name)
        if jname in JOINT_PARENTS:
            out.joint_rotations[jname] = _eval_slerp_euler_track(entries, t)

    return out


def evaluate_pose_scene_at(
    config: PoseSceneConfig,
    t: float,
) -> tuple[Camera3D, list[PosedCharacter], PoseSceneConfig]:
    """Evaluate camera and all articulated 3D skeletons at timestamp t."""
    cam_cfg = evaluate_camera_at(config, t)
    cam = Camera3D(cam_cfg)
    eval_specs = [evaluate_character_spec_at(c, t, duration=config.duration) for c in config.characters]
    posed_chars: list[PosedCharacter] = []
    for cspec in eval_specs:
        skel = HumanoidSkeleton(height_m=cspec.height_m, proportions=cspec.proportions)
        posed_chars.append(skel.pose(cspec))

    frame_scene = copy.copy(config)
    frame_scene.camera = cam_cfg
    frame_scene.characters = eval_specs
    return cam, posed_chars, frame_scene


def render_animatic(
    config: PoseSceneConfig,
    out_mp4: str | Path,
    audio_cfg: AudioConfig | None = None,
    scale: float = 0.5,
    fps: int = 12,
) -> dict[str, Any]:
    """
    Render a fast 3D blockout animatic MP4 directly from an animated PoseSceneConfig
    (mannequin + light blockout arrow + timecode HUD + optional audio/Foley mix) so timing,
    framing, and contact beats are verified in seconds before generating final art.
    """
    dur = float(config.duration) if config.duration > 0.0 else 1.0
    eff_fps = max(1, int(fps))
    total_frames = max(1, int(round(dur * eff_fps)))
    w = max(160, int(round(config.camera.width * float(scale))) & ~1)
    h = max(90, int(round(config.camera.height * float(scale))) & ~1)

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cineforge_animatic_") as tmpdir:
        tmp = Path(tmpdir)
        raw_mp4 = tmp / "animatic_raw.mp4"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}",
            "-r", str(eff_fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(raw_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        try:
            for fi in range(total_frames):
                t = fi / float(eff_fps)
                cam, _, frame_scene = evaluate_pose_scene_at(config, t)
                frame_scene.camera = copy.copy(frame_scene.camera)
                frame_scene.camera.width = w
                frame_scene.camera.height = h
                frame_scene.outputs = ["mannequin"]
                res = render_pose_scene(frame_scene, out_dir=None)
                img = res.mannequin
                assert img is not None
                if config.light_blockout is not None and config.light_blockout.show_arrow:
                    img = draw_light_blockout_overlay(img, res.camera, config.light_blockout)
                # Timecode & beat HUD
                cv2.rectangle(img, (8, 8), (220, 34), (16, 18, 22), -1)
                cv2.putText(
                    img,
                    f"ANIMATIC F{fi:03d} | {t:.2f}s",
                    (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (235, 240, 245),
                    1,
                    cv2.LINE_AA,
                )
                proc.stdin.write(img.tobytes())
        finally:
            proc.stdin.close()
            err = proc.stderr.read()
            proc.wait()

        if proc.returncode != 0:
            raise RenderError(f"Animatic FFmpeg encode failed: {err.decode('utf-8', errors='replace').strip()}")

        audio_wav: Path | None = None
        if audio_cfg is not None:
            mix = mix_audio_tracks(dur, audio_cfg, out_wav=tmp / "animatic_mix.wav")
            if mix is not None:
                audio_wav = tmp / "animatic_mix.wav"
        mux_video_and_audio(
            raw_mp4,
            audio_wav,
            out_path,
            target_lufs=audio_cfg.target_lufs if audio_cfg else -16.0,
            loudnorm_mode=audio_cfg.loudnorm_mode if audio_cfg else "two_pass",
        )

    return {
        "output_mp4": str(out_path),
        "total_frames": total_frames,
        "resolution": [w, h],
        "fps": eff_fps,
        "duration_s": round(dur, 3),
        "has_audio": audio_wav is not None,
    }
