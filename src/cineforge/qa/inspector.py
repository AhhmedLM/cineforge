"""Visual QA inspector generating 4/12-frame contact sheets and machine-readable JSON reports for AI agents."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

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
    alignment_drift: dict[str, dict[str, Any]] = field(default_factory=dict)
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


def inspect_video(
    video_path: str | Path,
    out_dir: str | Path,
    num_frames: int = 12,
    alignment_metrics: dict[str, dict[str, AlignmentResult]] | None = None,
) -> QAReport:
    """
    Inspect a rendered MP4 video:
      1. Probes codec, resolution, fps, pixel format, and audio stream.
      2. Extracts `num_frames` (4 or 12) evenly distributed frames into a labeled contact_sheet.png.
      3. Runs automated diagnostics (black frames, frozen frames, highlight clipping, ECC drift).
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
    black_frames = 0
    frozen_transitions = 0
    clip_pcts: list[float] = []
    prev_small: np.ndarray | None = None

    thumb_w, thumb_h = 480, 270
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        mean_luma = float(np.mean(frame))
        if mean_luma < 3.0:
            black_frames += 1
        clip_pcts.append(float(np.mean(frame >= 253)) * 100.0)

        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is not None:
            diff = float(np.mean(np.abs(small - prev_small)))
            if diff < 0.08:
                frozen_transitions += 1
        prev_small = small

        th = cv2.resize(frame, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        t_sec = fi / max(1.0, fps)
        label = f"F{fi:04d} | {t_sec:.2f}s"
        cv2.rectangle(th, (6, 6), (176, 30), (16, 18, 22), -1)
        cv2.putText(th, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        thumbs.append(th)
    cap.release()

    cols = 2 if n_pick <= 4 else 4
    rows = max(1, int(math.ceil(len(thumbs) / float(cols))))
    sheet = np.full((rows * thumb_h, cols * thumb_w, 3), 18, dtype=np.uint8)
    for idx, th in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = th
    sheet_path = save_image(out / "contact_sheet.png", sheet)

    warnings: list[str] = []
    if black_frames > 0:
        warnings.append(f"Detected {black_frames} near-black sampled frame(s)")
    if n_pick >= 4 and frozen_transitions == len(thumbs) - 1:
        warnings.append("All sampled frames appear static (zero inter-frame motion detected)")
    if pix_fmt != "yuv420p":
        warnings.append(f"Non-standard pixel format '{pix_fmt}' (recommended: yuv420p)")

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

    status = "fail" if black_frames == len(thumbs) else ("warn" if warnings else "pass")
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
        alignment_drift=drift_summary,
        warnings=warnings,
    )
    dump_manifest(out / "qa_report.json", asdict(report))
    return report
