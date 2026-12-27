"""Standalone pure-algorithmic video frame generation (12->24fps / slow-motion) with scene-cut detection."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..core.types import RenderError, ValidationError
from .config import FrameGenConfig
from .rig_flow import interpolate_bgr_pair


@dataclass
class FrameGenVideoResult:
    """Structured summary returned by interpolate_video."""

    output_mp4: str
    source_fps: float
    target_fps: float
    slowmo: float
    source_frames: int
    output_frames: int
    synthesized_frames: int
    detected_cuts: int
    width: int
    height: int
    audio_preserved: bool


def detect_scene_cut(
    bgr_a: np.ndarray,
    bgr_b: np.ndarray,
    threshold: float = 0.36,
) -> bool:
    """
    Fast, deterministic scene-cut detector combining HSV color histogram Bhattacharyya
    distance and downscaled structural MAD so video framegen never morphs across hard cuts.
    """
    sa = cv2.resize(bgr_a, (160, 90), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(bgr_b, (160, 90), interpolation=cv2.INTER_AREA)

    mad = float(np.mean(np.abs(sa.astype(np.float32) - sb.astype(np.float32)))) / 255.0
    hsv_a = cv2.cvtColor(sa, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(sb, cv2.COLOR_BGR2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [24, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    bhatt = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))

    score = 0.60 * bhatt + 0.40 * mad
    return score >= float(threshold)


def _has_audio_stream(video_path: Path) -> bool:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0 and bool(probe.stdout.strip())


def interpolate_video(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    target_fps: float | None = None,
    slowmo: float = 1.0,
    config: FrameGenConfig | None = None,
    cut_threshold: float = 0.36,
    crf: int = 15,
    preset: str = "medium",
) -> FrameGenVideoResult:
    """
    Pure-algorithmic video frame interpolation (e.g. 12fps -> 24fps or 2x slow-motion):
      - Reads frames sequentially via OpenCV.
      - Automatically detects hard camera cuts and avoids cross-cut morphing.
      - Synthesizes intermediate frames via bidirectional DIS Optical Flow + occlusion-aware blending.
      - Encodes H.264 CRF 15 (+faststart) and preserves original audio when `slowmo == 1.0`.
    """
    in_path = Path(input_mp4)
    if not in_path.exists():
        raise ValidationError(f"Input video does not exist: {in_path}")
    if float(slowmo) <= 0.0:
        raise ValidationError(f"slowmo factor must be > 0, got {slowmo}")

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RenderError(f"Failed to open video for framegen: {in_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if src_fps <= 0.0:
        src_fps = 24.0
    out_fps = float(target_fps) if target_fps is not None else src_fps
    if out_fps <= 0.0:
        cap.release()
        raise ValidationError(f"target_fps must be > 0, got {out_fps}")

    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RenderError(f"Video contains zero readable frames: {in_path}")

    h, w = frames[0].shape[:2]
    src_count = len(frames)
    src_dur = src_count / src_fps
    out_dur = src_dur * float(slowmo)
    out_count = max(1, int(round(out_dur * out_fps)))
    cfg = config or FrameGenConfig(enabled=True)

    # Pre-detect hard cuts between consecutive source frames
    cut_flags = [False] * max(0, src_count - 1)
    detected_cuts = 0
    for i in range(src_count - 1):
        if detect_scene_cut(frames[i], frames[i + 1], threshold=cut_threshold):
            cut_flags[i] = True
            detected_cuts += 1

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preserve_audio = abs(float(slowmo) - 1.0) < 1e-3 and _has_audio_stream(in_path)

    synthesized = 0
    with tempfile.TemporaryDirectory(prefix="cineforge_fg_") as tmpdir:
        raw_out = Path(tmpdir) / "fg_video.mp4" if preserve_audio else out_path
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(raw_out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        try:
            for oi in range(out_count):
                t_out = oi / out_fps
                t_src = t_out / float(slowmo)
                f_pos = t_src * src_fps
                idx_a = int(min(src_count - 1, max(0, int(np.floor(f_pos)))))
                idx_b = min(src_count - 1, idx_a + 1)
                frac = float(np.clip(f_pos - idx_a, 0.0, 1.0))

                if idx_a == idx_b or frac <= 0.015:
                    out_frame = frames[idx_a]
                elif frac >= 0.985:
                    out_frame = frames[idx_b]
                elif cut_flags[idx_a]:
                    # Never morph across a hard scene cut!
                    out_frame = frames[idx_a] if frac < 0.5 else frames[idx_b]
                else:
                    out_frame = interpolate_bgr_pair(frames[idx_a], frames[idx_b], frac, config=cfg)
                    synthesized += 1

                proc.stdin.write(out_frame.tobytes())
        finally:
            proc.stdin.close()
            stderr_bytes = proc.stderr.read()
            proc.wait()

        if proc.returncode != 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RenderError(f"FFmpeg framegen video encode failed ({proc.returncode}): {err}")

        if preserve_audio:
            mux = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_out),
                    "-i",
                    str(in_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
            )
            if mux.returncode != 0:
                raise RenderError(f"FFmpeg audio mux after framegen failed: {mux.stderr.strip()}")

    return FrameGenVideoResult(
        output_mp4=str(out_path),
        source_fps=round(src_fps, 3),
        target_fps=round(out_fps, 3),
        slowmo=float(slowmo),
        source_frames=src_count,
        output_frames=out_count,
        synthesized_frames=synthesized,
        detected_cuts=detected_cuts,
        width=w,
        height=h,
        audio_preserved=preserve_audio,
    )
