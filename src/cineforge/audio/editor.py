"""Multi-shot nonlinear timeline editor with hard cuts, crossfades, ambience beds, and -16 LUFS mastering."""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..core.types import RenderError, SequenceConfig
from .ambience import generate_ambience_wav


@dataclass
class AssemblyResult:
    """Summary of an assembled multi-shot film export."""

    output_mp4: str
    shot_count: int
    total_duration_s: float


def probe_duration(media_path: str | Path) -> float:
    """Return exact duration in seconds of a media file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"ffprobe failed on {media_path}: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    return float(data["format"]["duration"])


def _has_audio_stream(media_path: str | Path) -> bool:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "json",
        str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return False
    data = json.loads(res.stdout)
    return bool(data.get("streams"))


def assemble_sequence(
    seq_cfg: SequenceConfig,
    out_mp4: str | Path,
) -> AssemblyResult:
    """
    Assemble multiple shots (manifests or pre-rendered MP4s) with hard cuts or crossfades,
    optional sequence-level organic ambience spans, H.264 CRF 15 +faststart, and -16 LUFS mastering.
    """
    from ..core.config import load_manifest, parse_shot_config
    from ..pipeline import render_shot

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cineforge_seq_") as tmpdir:
        tmp = Path(tmpdir)
        resolved_videos: list[tuple[Path, float, str, float]] = []

        for idx, entry in enumerate(seq_cfg.shots):
            transition = str(entry.get("transition", "cut")).lower()
            trans_dur = float(entry.get("transition_dur", 0.45)) if transition != "cut" else 0.0
            if entry.get("video"):
                vid = Path(entry["video"])
            elif entry.get("manifest"):
                mpath = Path(entry["manifest"])
                shot_cfg = parse_shot_config(load_manifest(mpath), base_dir=mpath.parent)
                vid = tmp / f"shot_{idx:03d}.mp4"
                render_shot(shot_cfg, vid)
            else:
                raise RenderError(f"Sequence shot #{idx + 1} must define either 'video' or 'manifest'")

            # Ensure every clip has a clean uniform audio stream (silent pad if video-only)
            dur = probe_duration(vid)
            if not _has_audio_stream(vid):
                padded = tmp / f"shot_aud_{idx:03d}.mp4"
                cmd_pad = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(vid),
                    "-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=44100:cl=mono",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    str(padded),
                ]
                r = subprocess.run(cmd_pad, capture_output=True, text=True)
                if r.returncode != 0:
                    raise RenderError(f"Failed adding silent track to {vid}: {r.stderr.strip()}")
                vid = padded
            resolved_videos.append((vid, dur, transition, trans_dur))

        # Build FFmpeg filter_complex chain for cuts + xfade/acrossfade transitions
        cmd: list[str] = ["ffmpeg", "-y", "-loglevel", "error"]
        for vid, _, _, _ in resolved_videos:
            cmd.extend(["-i", str(vid)])

        n_clips = len(resolved_videos)
        if n_clips == 1:
            v_label = "[0:v]"
            a_label = "[0:a]"
            filter_parts: list[str] = []
            total_dur = resolved_videos[0][1]
        else:
            filter_parts = []
            # Normalize SAR/timebase/fps before chaining xfade/concat
            for i in range(n_clips):
                filter_parts.append(
                    f"[{i}:v]fps={seq_cfg.fps},scale={seq_cfg.width}:{seq_cfg.height},setsar=1,format=yuv420p[v{i}];"
                    f"[{i}:a]aresample=44100,aformat=channel_layouts=mono[a{i}]"
                )
            cur_v = "[v0]"
            cur_a = "[a0]"
            cur_dur = resolved_videos[0][1]

            for i in range(1, n_clips):
                _, d_i, trans, td = resolved_videos[i]
                next_v = f"[vm{i}]"
                next_a = f"[am{i}]"
                if trans == "crossfade" and td > 0.05 and td < min(cur_dur, d_i) * 0.8:
                    offset = max(0.0, cur_dur - td)
                    filter_parts.append(
                        f"{cur_v}[v{i}]xfade=transition=fade:duration={td:.3f}:offset={offset:.3f}{next_v};"
                        f"{cur_a}[a{i}]acrossfade=d={td:.3f}:c1=tri:c2=tri{next_a}"
                    )
                    cur_dur = cur_dur + d_i - td
                else:
                    filter_parts.append(
                        f"{cur_v}[v{i}]concat=n=2:v=1:a=0{next_v};"
                        f"{cur_a}[a{i}]concat=n=2:v=0:a=1{next_a}"
                    )
                    cur_dur = cur_dur + d_i
                cur_v, cur_a = next_v, next_a
            v_label, a_label = cur_v, cur_a
            total_dur = cur_dur

        # Optional sequence-wide ambience overlay
        if seq_cfg.ambience_spans:
            spans = [
                (float(s["start"]), float(s["end"]), str(s["kind"]))
                for s in seq_cfg.ambience_spans
            ]
            amb_wav = generate_ambience_wav(total_dur, spans, tmp / "seq_ambience.wav", sr=44100)
            amb_idx = n_clips
            cmd.extend(["-i", str(amb_wav)])
            filter_parts.append(
                f"{a_label}[{amb_idx}:a]amix=inputs=2:duration=first:dropout_transition=0.2[a_mixed]"
            )
            a_label = "[a_mixed]"

        # Final -16 LUFS loudnorm mastering
        filter_parts.append(f"{a_label}loudnorm=I={seq_cfg.target_lufs:.1f}:TP=-1.5:LRA=11[a_final]")
        filter_str = ";".join(filter_parts)

        cmd.extend([
            "-filter_complex", filter_str,
            "-map", v_label,
            "-map", "[a_final]",
            "-c:v", "libx264",
            "-preset", seq_cfg.preset,
            "-crf", str(seq_cfg.crf),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(out_path),
        ])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RenderError(f"FFmpeg sequence assembly failed: {res.stderr.strip()}")

    final_dur = probe_duration(out_path)
    return AssemblyResult(
        output_mp4=str(out_path),
        shot_count=len(seq_cfg.shots),
        total_duration_s=final_dur,
    )
