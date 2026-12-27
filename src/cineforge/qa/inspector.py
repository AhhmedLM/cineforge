"""Visual & Audio QA inspector: contact sheets, audio dynamics/NaN guard, light-direction & cut-color continuity."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..audio.mixer import AudioDiagnostics, analyze_audio_dynamics
from ..core.config import dump_manifest
from ..core.image_io import AlignmentResult, save_image
from ..core.types import RenderError


@dataclass
class QAReport:
    """Structured QA inspection output for automated AI review."""

    video_path: str
    contact_sheet_path: str
    status: str  # pass | warn | fail
    width: int
    height: int
    fps: float
    duration_s: float
    video_codec: str
    pix_fmt: str
    has_audio: bool
    audio_codec: str | None
    sampled_frames: int
    black_frames: int
    frozen_transitions: int
    clipped_highlight_pct: float
    mean_frame_diff: float = 0.0
    alignment_drift: dict[str, dict[str, Any]] = field(default_factory=dict)
    audio_metrics: dict[str, Any] = field(default_factory=dict)
    light_direction_check: dict[str, Any] = field(default_factory=dict)
    cut_continuity: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _ffprobe_info(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"ffprobe failed on {video_path}: {res.stderr.strip()}")
    return json.loads(res.stdout)


def _parse_fps(rate_str: str) -> float:
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        return float(num) / max(1.0, float(den))
    return float(rate_str)


def _decode_video_audio_f32(video_path: Path, sr: int = 44100) -> np.ndarray | None:
    """Extract mono float32 audio stream from an MP4 via FFmpeg pipe for waveform QA."""
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or not res.stdout:
        return None
    n_bytes = len(res.stdout) - (len(res.stdout) % 4)
    if n_bytes == 0:
        return None
    return np.frombuffer(res.stdout[:n_bytes], dtype=np.float32).copy()


def _estimate_light_bias_x(frames_bgr: list[np.ndarray]) -> float:
    """
    Estimate dominant horizontal lighting side from frame luminance balance & rim gradients.
    Returns value in [-1, 1] where +1 = brighter on right (+X), -1 = brighter on left (-X).
    """
    if not frames_bgr:
        return 0.0
    scores: list[float] = []
    for fr in frames_bgr:
        small = cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # Measure horizontal gradient weighted by bright highlights (captures directional key & rim)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        bright_mask = gray > np.percentile(gray, 65)
        left_mean = float(np.mean(gray[:, :80]))
        right_mean = float(np.mean(gray[:, 80:]))
        side_bal = (right_mean - left_mean) / max(0.05, right_mean + left_mean)
        grad_bal = float(np.mean(gx[bright_mask])) * 2.5 if np.any(bright_mask) else 0.0
        scores.append(float(np.clip(side_bal * 1.8 + grad_bal, -1.0, 1.0)))
    return float(np.mean(scores))


def _check_cut_continuity(
    cap: cv2.VideoCapture,
    fps: float,
    total_frames: int,
    cut_timestamps: list[float],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Measure CIE-Lab color/exposure delta across shot cuts to catch cross-angle grade mismatches."""
    results: list[dict[str, Any]] = []
    warns: list[str] = []
    for ct in cut_timestamps:
        fi = int(round(ct * fps))
        f_before = max(0, min(total_frames - 1, fi - 2))
        f_after = max(0, min(total_frames - 1, fi + 2))
        if f_before == f_after:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_before)
        ok1, img1 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_after)
        ok2, img2 = cap.read()
        if not (ok1 and ok2 and img1 is not None and img2 is not None):
            continue
        lab1 = cv2.cvtColor(cv2.resize(img1, (160, 90)), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(cv2.resize(img2, (160, 90)), cv2.COLOR_BGR2LAB).astype(np.float32)
        m1 = lab1.mean(axis=(0, 1))
        m2 = lab2.mean(axis=(0, 1))
        delta_e = float(np.linalg.norm(m2 - m1))
        luma_delta = float(abs(m2[0] - m1[0]))
        chroma_delta = float(math.hypot(m2[1] - m1[1], m2[2] - m1[2]))
        entry = {
            "cut_time_s": round(ct, 3),
            "frame_before": f_before,
            "frame_after": f_after,
            "delta_lab": round(delta_e, 2),
            "luma_delta": round(luma_delta, 2),
            "chroma_delta": round(chroma_delta, 2),
        }
        results.append(entry)
        if chroma_delta > 16.0 or luma_delta > 32.0:
            warns.append(
                f"Cut at {ct:.2f}s has noticeable color/exposure jump "
                f"(luma_delta={luma_delta:.1f}, chroma_delta={chroma_delta:.1f}); consider enabling color_lock + color_match_ref"
            )
    return results, warns


def inspect_video(
    video_path: str | Path,
    out_dir: str | Path,
    num_frames: int = 12,
    alignment_metrics: dict[str, dict[str, AlignmentResult]] | None = None,
    audio_diagnostics: AudioDiagnostics | None = None,
    expected_light_dir: tuple[float, float, float] | None = None,
    cut_timestamps: list[float] | None = None,
    dynamic_jump_warn_db: float = 20.0,
) -> QAReport:
    """
    Inspect a rendered MP4 video:
      1. Probes codec, resolution, fps, pixel format, and audio stream.
      2. Extracts `num_frames` evenly distributed frames into a labeled contact_sheet.png.
      3. Runs automated video & audio diagnostics (black/frozen frames, clipping, ECC drift,
         NaN/Inf & >20dB dynamic jumps, light-direction alignment, and cut color continuity).
      4. Saves qa_report.json and returns QAReport.
    """
    vpath = Path(video_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    info = _ffprobe_info(vpath)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RenderError(f"No video stream found in {vpath}")

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    fps = _parse_fps(str(v_stream.get("r_frame_rate", "24/1")))
    duration = float(info.get("format", {}).get("duration", 0.0))
    video_codec = str(v_stream.get("codec_name", "unknown"))
    pix_fmt = str(v_stream.get("pix_fmt", "unknown"))

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RenderError(f"OpenCV could not open video for QA: {vpath}")

    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    n_pick = max(1, min(int(num_frames), total_frames))
    indices = np.linspace(0, total_frames - 1, n_pick).round().astype(int).tolist()

    thumbs: list[np.ndarray] = []
    sampled_bgrs: list[np.ndarray] = []
    black_frames = 0
    frozen_transitions = 0
    frame_diffs: list[float] = []
    clip_pcts: list[float] = []
    prev_small: np.ndarray | None = None

    thumb_w, thumb_h = 480, 270
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        sampled_bgrs.append(frame)
        mean_luma = float(np.mean(frame))
        if mean_luma < 3.0:
            black_frames += 1
        clip_pcts.append(float(np.mean(frame >= 253)) * 100.0)

        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is not None:
            diff = float(np.mean(np.abs(small - prev_small)))
            frame_diffs.append(diff)
            if diff < 0.08:
                frozen_transitions += 1
        prev_small = small

        th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        t_sec = fi / max(1.0, fps)
        label = f"F{fi:04d} | {t_sec:.2f}s"
        cv2.rectangle(th, (6, 6), (176, 30), (16, 18, 22), -1)
        cv2.putText(th, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        thumbs.append(th)

    cut_continuity: list[dict[str, Any]] = []
    warnings: list[str] = []
    if cut_timestamps:
        cut_continuity, cut_warns = _check_cut_continuity(cap, fps, total_frames, cut_timestamps)
        warnings.extend(cut_warns)
    cap.release()

    cols = 2 if n_pick <= 4 else 4
    rows = max(1, int(math.ceil(len(thumbs) / float(cols))))
    sheet = np.full((rows * thumb_h, cols * thumb_w, 3), 18, dtype=np.uint8)
    for idx, th in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = th
    sheet_path = save_image(out / "contact_sheet.png", sheet)

    if black_frames > 0:
        warnings.append(f"Detected {black_frames} near-black sampled frame(s)")
    if n_pick >= 4 and frozen_transitions == len(thumbs) - 1:
        warnings.append("All sampled frames appear static (zero inter-frame motion detected)")
    elif n_pick >= 6 and frozen_transitions >= max(3, (len(thumbs) - 1) // 2):
        warnings.append(
            f"Excessive static holds detected ({frozen_transitions}/{max(1, len(thumbs) - 1)} transitions frozen); "
            "check animation cadence or pose_map timeline."
        )
    if pix_fmt != "yuv420p":
        warnings.append(f"Non-standard pixel format '{pix_fmt}' (recommended: yuv420p)")

    # Audio QA diagnostics (waveform analysis + NaN/Inf + >20 dB dynamic jump warning)
    audio_metrics_dict: dict[str, Any] = {}
    audio_fail = False
    if audio_diagnostics is not None:
        audio_metrics_dict = asdict(audio_diagnostics)
        warnings.extend(audio_diagnostics.warnings)
        if audio_diagnostics.has_nan_or_inf:
            audio_fail = True
    elif a_stream is not None:
        samples = _decode_video_audio_f32(vpath, sr=44100)
        if samples is not None:
            diag = analyze_audio_dynamics(samples, sr=44100, jump_warn_db=dynamic_jump_warn_db)
            audio_metrics_dict = asdict(diag)
            warnings.extend(diag.warnings)
            if diag.has_nan_or_inf:
                audio_fail = True

    # Light direction consistency check against Light Blockout expected direction
    light_check: dict[str, Any] = {}
    if expected_light_dir is not None and sampled_bgrs:
        exp_x = float(expected_light_dir[0])
        meas_x = _estimate_light_bias_x(sampled_bgrs)
        consistent = True
        if abs(exp_x) > 0.25 and abs(meas_x) > 0.14 and (exp_x * meas_x < 0.0):
            consistent = False
            exp_side = "right (+X)" if exp_x > 0 else "left (-X)"
            meas_side = "right (+X)" if meas_x > 0 else "left (-X)"
            warnings.append(
                f"Light direction mismatch: expected key light from {exp_side} "
                f"(dir_x={exp_x:.2f}), but frame luminance/rim favors {meas_side} (bias={meas_x:.2f})"
            )
        light_check = {
            "expected_dir": [round(float(v), 3) for v in expected_light_dir],
            "measured_x_bias": round(meas_x, 3),
            "consistent": consistent,
        }

    drift_summary: dict[str, dict[str, Any]] = {}
    if alignment_metrics:
        for cname, metrics in alignment_metrics.items():
            drift_summary[cname] = {}
            for state_name, res in metrics.items():
                mag = float(math.hypot(res.dx, res.dy))
                drift_summary[cname][state_name] = {
                    "dx": round(res.dx, 3),
                    "dy": round(res.dy, 3),
                    "shift_px": round(mag, 3),
                    "correlation": round(res.correlation, 4),
                    "converged": res.converged,
                }
                if not res.converged:
                    warnings.append(f"ECC alignment did not converge for {cname}.{state_name}")
                elif res.correlation < 0.75:
                    warnings.append(
                        f"Low ECC correlation ({res.correlation:.2f}) for {cname}.{state_name}"
                    )

    if black_frames == len(thumbs) or audio_fail:
        status = "fail"
    elif warnings:
        status = "warn"
    else:
        status = "pass"

    report = QAReport(
        video_path=str(vpath),
        contact_sheet_path=str(sheet_path),
        status=status,
        width=width,
        height=height,
        fps=round(fps, 3),
        duration_s=round(duration, 3),
        video_codec=video_codec,
        pix_fmt=pix_fmt,
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
        sampled_frames=len(thumbs),
        black_frames=black_frames,
        frozen_transitions=frozen_transitions,
        clipped_highlight_pct=round(float(np.mean(clip_pcts)) if clip_pcts else 0.0, 2),
        mean_frame_diff=round(float(np.mean(frame_diffs)) if frame_diffs else 0.0, 3),
        alignment_drift=drift_summary,
        audio_metrics=audio_metrics_dict,
        light_direction_check=light_check,
        cut_continuity=cut_continuity,
        warnings=warnings,
    )
    dump_manifest(out / "qa_report.json", asdict(report))
    return report
