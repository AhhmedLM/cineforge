"""Multi-shot nonlinear timeline editor with color_lock, hard cuts, crossfades, and 2-pass -16 LUFS mastering."""

from __future__ import annotations

import copy
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..core.types import RenderError, SequenceConfig
from .ambience import generate_ambience_wav
from .mixer import build_loudnorm_filter


@dataclass
class AssemblyResult:
    """Summary of an assembled multi-shot film export."""

    output_mp4: str
    shot_count: int
    total_duration_s: float
    cut_timestamps_s: list[float] | None = None
    color_lock_applied: bool = False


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
    sequence-wide color_lock / shot_grade & lens_lock propagation (no double-grading or
    double-loudnorm), optional ambience spans, H.264 CRF 15 +faststart, and 2-pass -16 LUFS mastering.
    """
    from ..core.config import load_manifest, parse_shot_config
    from ..pipeline import render_shot

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ch_layout = "stereo" if int(seq_cfg.channels) >= 2 else "mono"
    color_lock_applied = False

    with tempfile.TemporaryDirectory(prefix="cineforge_seq_") as tmpdir:
        tmp = Path(tmpdir)
        resolved_videos: list[tuple[Path, float, str, float]] = []
        first_shot_ref_bg: str | None = None

        for idx, entry in enumerate(seq_cfg.shots):
            transition = str(entry.get("transition", "cut")).lower()
            trans_dur = float(entry.get("transition_dur", 0.45)) if transition != "cut" else 0.0
            if entry.get("video"):
                vid = Path(entry["video"])
            elif entry.get("manifest"):
                mpath = Path(entry["manifest"])
                shot_cfg = parse_shot_config(load_manifest(mpath), base_dir=mpath.parent)
                if first_shot_ref_bg is None:
                    first_shot_ref_bg = shot_cfg.master or shot_cfg.bg_clean

                # Propagate unified shot_grade / color_lock across all angles cleanly before render
                if seq_cfg.color_lock is not None:
                    locked_cg = copy.deepcopy(seq_cfg.color_lock)
                    # Optional auto color-match subsequent angles to shot 0 raw plate
                    if (
                        idx > 0
                        and locked_cg.color_match_strength > 1e-4
                        and not locked_cg.color_match_ref
                        and first_shot_ref_bg is not None
                    ):
                        locked_cg.color_match_ref = first_shot_ref_bg
                    shot_cfg.color_grade = locked_cg
                    color_lock_applied = True
                if seq_cfg.lens_lock is not None:
                    shot_cfg.lens = copy.deepcopy(seq_cfg.lens_lock)
                if seq_cfg.light_blockout is not None and shot_cfg.light_blockout is None:
                    shot_cfg.light_blockout = copy.deepcopy(seq_cfg.light_blockout)

                # Prevent double loudnorm compression when assembling manifest shots
                shot_cfg.audio.skip_loudnorm = True
                if int(seq_cfg.channels) >= 2:
                    shot_cfg.audio.channels = 2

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
                    "-f", "lavfi", "-t", f"{dur:.4f}", "-i", f"anullsrc=r=44100:cl={ch_layout}",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    str(padded),
                ]
                r = subprocess.run(cmd_pad, capture_output=True, text=True)
                if r.returncode != 0:
                    raise RenderError(f"Failed adding silent track to {vid}: {r.stderr.strip()}")
                vid = padded
            resolved_videos.append((vid, dur, transition, trans_dur))

        # Build FFmpeg filter_complex chain for cuts + xfade/acrossfade transitions
        cmd_pre: list[str] = ["ffmpeg", "-y", "-loglevel", "error"]
        for vid, _, _, _ in resolved_videos:
            cmd_pre.extend(["-i", str(vid)])

        n_clips = len(resolved_videos)
        cut_timestamps: list[float] = []
        if n_clips == 1:
            v_label = "[0:v]"
            a_label = "[0:a]"
            filter_parts: list[str] = []
            total_dur = resolved_videos[0][1]
        else:
            filter_parts = []
            for i in range(n_clips):
                filter_parts.append(
                    f"[{i}:v]fps={seq_cfg.fps},scale={seq_cfg.width}:{seq_cfg.height},setsar=1,format=yuv420p[v{i}];"
                    f"[{i}:a]aresample=44100,aformat=channel_layouts={ch_layout}[a{i}]"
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
                    cut_timestamps.append(round(offset + td * 0.5, 3))
                    filter_parts.append(
                        f"{cur_v}[v{i}]xfade=transition=fade:duration={td:.3f}:offset={offset:.3f}{next_v};"
                        f"{cur_a}[a{i}]acrossfade=d={td:.3f}:c1=tri:c2=tri{next_a}"
                    )
                    cur_dur = cur_dur + d_i - td
                else:
                    cut_timestamps.append(round(cur_dur, 3))
                    filter_parts.append(
                        f"{cur_v}[v{i}]concat=n=2:v=1:a=0{next_v};"
                        f"{cur_a}[a{i}]concat=n=2:v=0:a=1{next_a}"
                    )
                    cur_dur = cur_dur + d_i
                cur_v, cur_a = next_v, next_a
            v_label, a_label = cur_v, cur_a
            total_dur = cur_dur

        # Optional sequence-wide ambience or SoniForge soundscape/master overlay
        extra_idx = n_clips
        if seq_cfg.audio_master_manifest:
            from .soniforge_bridge import render_sequence_master_via_soniforge

            sf_master_wav = render_sequence_master_via_soniforge(
                seq_cfg.audio_master_manifest,
                tmp / "seq_soniforge_master.wav",
                sr=44100,
                channels=int(seq_cfg.channels),
            )
            cmd_pre.extend(["-i", str(sf_master_wav)])
            filter_parts.append(
                f"[{extra_idx}:a]aresample=44100,aformat=channel_layouts={ch_layout}[sf_master]"
            )
            a_label = "[sf_master]"
            extra_idx += 1
        elif seq_cfg.soundscape_spans:
            from .soniforge_bridge import render_sequence_soundscapes_via_soniforge

            sc_wav = render_sequence_soundscapes_via_soniforge(
                total_dur,
                seq_cfg.soundscape_spans,
                tmp / "seq_soundscape.wav",
                sr=44100,
                channels=int(seq_cfg.channels),
            )
            cmd_pre.extend(["-i", str(sc_wav)])
            filter_parts.append(
                f"[{extra_idx}:a]aresample=44100,aformat=channel_layouts={ch_layout}[sc_fmt];"
                f"{a_label}[sc_fmt]amix=inputs=2:duration=first:dropout_transition=0.2[a_sc_mixed]"
            )
            a_label = "[a_sc_mixed]"
            extra_idx += 1
        elif seq_cfg.ambience_spans:
            spans = [
                (float(s["start"]), float(s["end"]), str(s["kind"]))
                for s in seq_cfg.ambience_spans
            ]
            amb_wav = generate_ambience_wav(total_dur, spans, tmp / "seq_ambience.wav", sr=44100)
            cmd_pre.extend(["-i", str(amb_wav)])
            filter_parts.append(
                f"[{extra_idx}:a]aresample=44100,aformat=channel_layouts={ch_layout}[amb_fmt];"
                f"{a_label}[amb_fmt]amix=inputs=2:duration=first:dropout_transition=0.2[a_mixed]"
            )
            a_label = "[a_mixed]"
            extra_idx += 1

        # For true 2-pass linear loudnorm, render pre-master audio WAV when loudnorm_mode == two_pass
        loud_filter: str | None
        if seq_cfg.loudnorm_mode.lower() == "two_pass":
            pre_wav = tmp / "pre_master.wav"
            cmd_wav = list(cmd_pre)
            if filter_parts:
                cmd_wav.extend(["-filter_complex", ";".join(filter_parts), "-map", a_label])
            else:
                cmd_wav.extend(["-map", "0:a"])
            cmd_wav.extend(["-vn", "-c:a", "pcm_s16le", str(pre_wav)])
            r_wav = subprocess.run(cmd_wav, capture_output=True, text=True)
            if r_wav.returncode == 0 and pre_wav.exists():
                loud_filter = build_loudnorm_filter(pre_wav, seq_cfg.target_lufs, "two_pass")
            else:
                loud_filter = build_loudnorm_filter(None, seq_cfg.target_lufs, "single_pass")
        else:
            loud_filter = build_loudnorm_filter(None, seq_cfg.target_lufs, seq_cfg.loudnorm_mode)

        if loud_filter:
            filter_parts.append(f"{a_label}{loud_filter}[a_final]")
            a_out = "[a_final]"
        else:
            a_out = a_label

        cmd = list(cmd_pre)
        if filter_parts:
            cmd.extend(["-filter_complex", ";".join(filter_parts)])
        cmd.extend([
            "-map", v_label,
            "-map", a_out,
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
        cut_timestamps_s=cut_timestamps,
        color_lock_applied=color_lock_applied,
    )
