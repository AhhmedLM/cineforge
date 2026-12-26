"""End-to-end CineForge v7.0 shot rendering pipeline."""

from __future__ import annotations

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio.mixer import mix_audio_tracks, mux_video_and_audio
from .cinema.color import CinemaColorPipeline
from .cinema.lens import apply_lens_effects, breathing_zoom, handheld_offset
from .cinema.motion import KeyframeTrack, ease_value
from .core.image_io import (
    AlignmentResult,
    load_bgr,
    load_grayscale,
    load_rgba,
    preserve_contact_shadow,
)
from .core.types import RenderError, ShotConfig
from .qa.inspector import QAReport, inspect_video
from .rig2d.hierarchy import HierarchicalCharacterRig
from .scene3d.compositor import Scene3DCompositor, SceneLayer
from .scene3d.maps import estimate_background_maps, estimate_character_maps


@dataclass
class RenderShotResult:
    """Structured result returned by render_shot for SDK and CLI consumers."""

    output_mp4: str
    total_frames: int
    width: int
    height: int
    fps: int
    has_audio: bool
    alignment_metrics: dict[str, dict[str, AlignmentResult]] = field(default_factory=dict)
    qa_report: QAReport | None = None


def _eval_cam_param(
    cam_cfg: dict[str, Any],
    tracks: dict[str, KeyframeTrack],
    key: str,
    t: float,
    ease: float,
    start_key: str,
    end_key: str,
    default_start: float,
    default_end: float,
) -> float:
    if key in tracks:
        return tracks[key].evaluate(t)
    v0 = float(cam_cfg.get(start_key, default_start))
    v1 = float(cam_cfg.get(end_key, default_end))
    return v0 + (v1 - v0) * ease


def render_shot(
    shot_cfg: ShotConfig,
    out_mp4: str | Path,
    qa_dir: str | Path | None = None,
    qa_frames: int = 12,
) -> RenderShotResult:
    """
    Render a complete CineForge v7.0 shot:
      1. Preserves artist ground-contact shadows from master onto clean background.
      2. Builds hierarchical 2D rigs (+ MLS mesh deform & ECC-aligned visemes) for all characters.
      3. Synthesizes or loads hybrid 3D Depth/Normal maps for background, characters, and props.
      4. Composites Z-sorted 2.5D/3D scene with parallax camera, 3D lighting, cast shadows & shafts.
      5. Applies Custom Cinematic Library (ACES/AgX, LUTs, halation, film grain, lens vignette/handheld).
      6. Encodes crisp H.264 CRF 15 (+faststart) and muxes mastered -16 LUFS audio automatically.
      7. Optionally generates Visual QA contact sheet + JSON diagnostics report.
    """
    shot_cfg.validate()
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg_clean = load_bgr(shot_cfg.bg_clean)
    src_h, src_w = bg_clean.shape[:2]
    master_bgr = load_bgr(shot_cfg.master, expected_size=(src_w, src_h)) if shot_cfg.master else None

    # Preserve artist contact shadows under every character with a shadow_ellipse
    bg_grounded = bg_clean.copy()
    for cspec in shot_cfg.characters:
        c_master = (
            load_bgr(cspec.master, expected_size=(src_w, src_h))
            if cspec.master and cspec.master != shot_cfg.master
            else master_bgr
        )
        sh_ell = cspec.shadow_ellipse or cspec.rig.get("shadow_ellipse")
        if sh_ell and c_master is not None:
            bg_grounded = preserve_contact_shadow(bg_grounded, c_master, sh_ell)

    # Background depth & normal maps
    bg_ext_d = load_grayscale(shot_cfg.bg_depth_map, expected_size=(src_w, src_h)) if shot_cfg.bg_depth_map else None
    bg_ext_n = load_bgr(shot_cfg.bg_normal_map, expected_size=(src_w, src_h)) if shot_cfg.bg_normal_map else None
    bg_depth, bg_normal = estimate_background_maps(
        bg_grounded,
        horizon_y=shot_cfg.bg_horizon_y,
        external_depth=bg_ext_d,
        external_normal=bg_ext_n,
    )
    bg_layer = SceneLayer(
        name="background",
        image=bg_grounded,
        z_depth=shot_cfg.bg_z_depth,
        depth_map=bg_depth,
        normal_map=bg_normal,
    )

    total_frames = max(1, int(round(shot_cfg.duration * shot_cfg.fps)))

    # Initialize character rigs and character depth/normal maps
    char_entries: list[tuple[HierarchicalCharacterRig, float, np.ndarray, np.ndarray]] = []
    alignment_metrics: dict[str, dict[str, AlignmentResult]] = {}
    char_dialogues: list[tuple[str, float]] = []

    for cspec in shot_cfg.characters:
        c_rgba = load_rgba(cspec.char_rgba, expected_size=(src_w, src_h))
        c_master = (
            load_bgr(cspec.master, expected_size=(src_w, src_h))
            if cspec.master and cspec.master != shot_cfg.master
            else master_bgr
        )
        rig = HierarchicalCharacterRig(
            spec=cspec,
            char_rgba=c_rgba,
            master_bgr=c_master,
            total_frames=total_frames,
            fps=shot_cfg.fps,
        )
        if rig.facial.alignment_metrics:
            alignment_metrics[cspec.name] = rig.facial.alignment_metrics
        if cspec.audio:
            char_dialogues.append((cspec.audio, cspec.lead_in))

        c_ext_d = load_grayscale(cspec.depth_map, expected_size=(src_w, src_h)) if cspec.depth_map else None
        c_ext_n = load_bgr(cspec.normal_map, expected_size=(src_w, src_h)) if cspec.normal_map else None
        c_pose_d = load_grayscale(cspec.pose_depth_map, expected_size=(src_w, src_h)) if cspec.pose_depth_map else None
        c_pose_n = load_bgr(cspec.pose_normal_map, expected_size=(src_w, src_h)) if cspec.pose_normal_map else None
        c_depth, c_normal = estimate_character_maps(
            c_rgba,
            pose_depth=c_pose_d,
            pose_normal=c_pose_n,
            external_depth=c_ext_d,
            external_normal=c_ext_n,
        )
        char_entries.append((rig, cspec.z_depth, c_depth, c_normal))

    # Pre-load prop layers
    prop_entries: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = []
    for pspec in shot_cfg.props:
        p_rgba = load_rgba(pspec.image, expected_size=(src_w, src_h))
        p_ext_d = load_grayscale(pspec.depth_map, expected_size=(src_w, src_h)) if pspec.depth_map else None
        p_ext_n = load_bgr(pspec.normal_map, expected_size=(src_w, src_h)) if pspec.normal_map else None
        p_depth, p_normal = estimate_character_maps(p_rgba, external_depth=p_ext_d, external_normal=p_ext_n)
        prop_entries.append((pspec, p_rgba, p_depth, p_normal))

    # Compositor & Cinema pipelines
    compositor = Scene3DCompositor(
        width=shot_cfg.width,
        height=shot_cfg.height,
        lights=shot_cfg.lights,
        lighting_strength=shot_cfg.lighting_strength,
        backend=shot_cfg.backend,
    )
    color_pipe = CinemaColorPipeline(shot_cfg.color_grade)

    cam_cfg = shot_cfg.camera_motion or {}
    cam_kf_raw = cam_cfg.get("keyframes", {}) or {}
    cam_tracks = {
        k: KeyframeTrack(v) for k, v in cam_kf_raw.items() if isinstance(v, list)
    }
    cam_ease_kind = str(cam_cfg.get("ease", "ease_in_out"))
    parallax_strength = float(cam_cfg.get("parallax", 0.35))
    c0 = cam_cfg.get("c0", (0.50, 0.50))
    c1 = cam_cfg.get("c1", (0.50, 0.50))

    def _compute_camera_state(fi: int) -> tuple[float, float, float, float, float]:
        t = fi / float(shot_cfg.fps)
        p = t / max(0.01, shot_cfg.duration)
        e = ease_value(p, cam_ease_kind)

        zoom = _eval_cam_param(cam_cfg, cam_tracks, "zoom", t, e, "z0", "z1", 1.02, 1.08)
        pan_x = cam_tracks["pan_x"].evaluate(t) if "pan_x" in cam_tracks else float(c0[0]) + (float(c1[0]) - float(c0[0])) * e
        pan_y = cam_tracks["pan_y"].evaluate(t) if "pan_y" in cam_tracks else float(c0[1]) + (float(c1[1]) - float(c0[1])) * e
        roll = _eval_cam_param(cam_cfg, cam_tracks, "roll_deg", t, e, "roll0", "roll1", 0.0, 0.0)

        # Lens handheld drift + focus breathing
        hx, hy, hroll = handheld_offset(
            t,
            amp_px=shot_cfg.lens.handheld_amp_px,
            freq_hz=shot_cfg.lens.handheld_freq_hz,
            seed=shot_cfg.lens.handheld_seed,
        )
        pan_x += hx / max(1.0, float(shot_cfg.width))
        pan_y += hy / max(1.0, float(shot_cfg.height))
        roll += hroll
        zoom *= breathing_zoom(t, amp=shot_cfg.lens.breathing_amp)
        return t, zoom, pan_x, pan_y, roll

    def _build_fg_layers(fi: int, t: float) -> list[SceneLayer]:
        fg: list[SceneLayer] = []
        for rig, z_d, c_d, c_n in char_entries:
            puppet = rig.render_frame(fi, duration=shot_cfg.duration)
            fg.append(
                SceneLayer(
                    name=rig.spec.name,
                    image=puppet,
                    z_depth=z_d,
                    depth_map=c_d,
                    normal_map=c_n,
                    opacity=1.0,
                    casts_shadow=True,
                )
            )
        for pspec, p_rgba, p_d, p_n in prop_entries:
            pm = pspec.motion or {}
            ox = pspec.offset[0] + float(pm.get("drift_x_px", 0.0)) * t
            oy = pspec.offset[1] + float(pm.get("drift_y_px", 0.0)) * t
            fg.append(
                SceneLayer(
                    name=pspec.name,
                    image=p_rgba,
                    z_depth=pspec.z_depth,
                    depth_map=p_d,
                    normal_map=p_n,
                    opacity=pspec.opacity,
                    offset_xy=(ox, oy),
                    casts_shadow=False,
                )
            )
        return fg

    def _finish_frame(fi: int, t: float, fg_layers: list[SceneLayer], cam_state: tuple[float, float, float, float]) -> bytes:
        zoom, pan_x, pan_y, roll = cam_state
        frame, comp_depth = compositor.compose_frame(
            bg_layer=bg_layer,
            fg_layers=fg_layers,
            t=t,
            zoom=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            roll_deg=roll,
            parallax_strength=parallax_strength,
        )
        frame = color_pipe.process(frame, frame_index=fi)
        frame = apply_lens_effects(frame, shot_cfg.lens, depth_map=comp_depth)
        return frame.tobytes()

    with tempfile.TemporaryDirectory(prefix="cineforge_shot_") as tmpdir:
        tmp = Path(tmpdir)
        raw_mp4 = tmp / "video_only.mp4"

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{shot_cfg.width}x{shot_cfg.height}",
            "-r", str(shot_cfg.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", shot_cfg.preset,
            "-crf", str(shot_cfg.crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(raw_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        try:
            workers = max(1, int(shot_cfg.workers))
            if workers == 1 or compositor.gpu.active:
                for fi in range(total_frames):
                    t, zoom, pan_x, pan_y, roll = _compute_camera_state(fi)
                    fg_layers = _build_fg_layers(fi, t)
                    proc.stdin.write(_finish_frame(fi, t, fg_layers, (zoom, pan_x, pan_y, roll)))
            else:
                # Step rigs sequentially (preserves spring physics determinism), parallelize compositing + grading
                batch_size = workers * 2
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for b0 in range(0, total_frames, batch_size):
                        b1 = min(total_frames, b0 + batch_size)
                        futures = []
                        for fi in range(b0, b1):
                            t, zoom, pan_x, pan_y, roll = _compute_camera_state(fi)
                            fg_layers = _build_fg_layers(fi, t)
                            futures.append(pool.submit(_finish_frame, fi, t, fg_layers, (zoom, pan_x, pan_y, roll)))
                        for fut in futures:
                            proc.stdin.write(fut.result())
        finally:
            proc.stdin.close()
            stderr_bytes = proc.stderr.read()
            proc.wait()
            compositor.close()

        if proc.returncode != 0:
            err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RenderError(f"FFmpeg video encode failed ({proc.returncode}): {err_text}")

        # Audio mixing + automatic -16 LUFS muxing
        audio_wav_path: Path | None = None
        mix = mix_audio_tracks(
            duration=shot_cfg.duration,
            audio_cfg=shot_cfg.audio,
            character_dialogues=char_dialogues,
            out_wav=tmp / "mix.wav",
        )
        if mix is not None:
            audio_wav_path = tmp / "mix.wav"

        mux_video_and_audio(
            video_mp4=raw_mp4,
            audio_wav=audio_wav_path,
            out_mp4=out_path,
            target_lufs=shot_cfg.audio.target_lufs,
            aac_bitrate=shot_cfg.audio.aac_bitrate,
        )

    qa_report: QAReport | None = None
    if qa_dir is not None:
        qa_report = inspect_video(
            out_path,
            out_dir=qa_dir,
            num_frames=qa_frames,
            alignment_metrics=alignment_metrics,
        )

    return RenderShotResult(
        output_mp4=str(out_path),
        total_frames=total_frames,
        width=shot_cfg.width,
        height=shot_cfg.height,
        fps=shot_cfg.fps,
        has_audio=audio_wav_path is not None,
        alignment_metrics=alignment_metrics,
        qa_report=qa_report,
    )
