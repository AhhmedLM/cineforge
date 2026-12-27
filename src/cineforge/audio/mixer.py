"""Multi-track audio mixer with Foley events, soft-knee compression, NaN guards, and 2-pass -16 LUFS mastering."""

from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ..core.types import AssetError, AudioConfig, RenderError, ValidationError
from .ambience import synthesize_ambience_array


@dataclass
class AudioDiagnostics:
    """Quantitative audio safety and dynamics diagnostics."""

    peak_dbfs: float
    rms_dbfs: float
    crest_db: float
    max_dynamic_jump_db: float
    clipped_samples: int
    is_silent: bool
    has_nan_or_inf: bool
    warnings: list[str] = field(default_factory=list)


def assert_finite_audio(samples: np.ndarray, context: str = "audio") -> None:
    """Raise ValidationError immediately if any NaN or Inf exists in an audio array."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return
    if not np.all(np.isfinite(arr)):
        n_nan = int(np.sum(np.isnan(arr)))
        n_inf = int(np.sum(np.isinf(arr)))
        raise ValidationError(
            f"Non-finite audio samples detected in {context} (NaN={n_nan}, Inf={n_inf}) before PCM conversion"
        )


def db_to_linear(db: float) -> float:
    return float(10.0 ** (float(db) / 20.0))


def load_wav_mono(path: str | Path, target_sr: int = 44100) -> np.ndarray:
    """Load a PCM WAV file as float32 mono [-1, 1], resampling cleanly to target_sr if needed."""
    p = Path(path)
    if not p.exists():
        raise AssetError(f"Audio WAV file not found: {p}")
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AssetError(f"Unsupported WAV sample width {sw} bytes in {p}")

    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)

    if sr != target_sr and len(arr) > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        arr = resample_poly(arr, up, down).astype(np.float32)

    assert_finite_audio(arr, context=str(p))
    return arr.astype(np.float32)


def write_wav_pcm16(path: str | Path, samples: np.ndarray, sr: int = 44100) -> Path:
    """Write float32 mono (N,) or stereo (N, 2) array in [-1, 1] to a 16-bit PCM WAV file."""
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context=str(path))
    if arr.ndim == 1:
        nch = 1
        flat = arr
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        nch = int(arr.shape[1])
        flat = arr.reshape(-1)
    else:
        raise ValidationError(f"write_wav_pcm16 expects shape (N,) or (N, 2), got {arr.shape}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(flat * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return p


def _pitch_shift_resample(clip: np.ndarray, semitones: float) -> np.ndarray:
    """Lightweight pitch shift via smooth resampling (ideal for footsteps & organic Foley variation)."""
    if abs(semitones) < 1e-3 or len(clip) < 8:
        return clip
    factor = 2.0 ** (float(semitones) / 12.0)
    new_len = max(4, int(round(len(clip) / factor)))
    x_old = np.linspace(0.0, 1.0, len(clip), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
    return np.interp(x_new, x_old, clip).astype(np.float32)


def _apply_clip_fades(clip: np.ndarray, sr: int, fade_in_ms: float = 0.0, fade_out_ms: float = 0.0) -> np.ndarray:
    out = clip.copy()
    n = len(out)
    if n == 0:
        return out
    fi = min(n // 2, int(round(max(0.0, fade_in_ms) * sr / 1000.0)))
    fo = min(n // 2, int(round(max(0.0, fade_out_ms) * sr / 1000.0)))
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return out


def apply_soft_knee_compressor(
    samples: np.ndarray,
    sr: int = 44100,
    threshold_db: float = -10.0,
    ratio: float = 2.5,
    knee_db: float = 6.0,
    attack_ms: float = 8.0,
    release_ms: float = 90.0,
    makeup_db: float = 0.0,
) -> np.ndarray:
    """
    Gentle musical soft-knee dynamic range compressor that controls peaks while preserving
    dramatic transient impact (door slams, footsteps, hits).
    Supports mono (N,) or stereo (N, 2) float32 arrays.
    """
    arr = np.asarray(samples, dtype=np.float32)
    assert_finite_audio(arr, context="soft_knee_compressor input")
    if arr.size == 0 or ratio <= 1.01:
        return arr.copy()

    is_stereo = arr.ndim == 2
    detector = np.max(np.abs(arr), axis=1) if is_stereo else np.abs(arr)

    # Compute smooth envelope in 2ms hops for fast vectorized execution
    hop = max(1, int(round(0.002 * sr)))
    n = len(detector)
    n_blocks = max(1, (n + hop - 1) // hop)
    padded = np.zeros(n_blocks * hop, dtype=np.float32)
    padded[:n] = detector
    blk_peak = np.max(padded.reshape(n_blocks, hop), axis=1)

    hop_s = hop / float(sr)
    att_a = math.exp(-hop_s / max(1e-4, attack_ms / 1000.0))
    rel_a = math.exp(-hop_s / max(1e-4, release_ms / 1000.0))
    env_blk = np.zeros(n_blocks, dtype=np.float32)
    cur = 0.0
    for i in range(n_blocks):
        x = float(blk_peak[i])
        if x > cur:
            cur = att_a * cur + (1.0 - att_a) * x
        else:
            cur = rel_a * cur + (1.0 - rel_a) * x
        env_blk[i] = cur

    # Soft-knee gain computer in dB
    env_db = 20.0 * np.log10(np.maximum(env_blk, 1e-6))
    t_db = float(threshold_db)
    w_db = max(0.1, float(knee_db))
    r = max(1.0, float(ratio))

    over = env_db - t_db
    gain_red_db = np.zeros_like(env_db)
    in_knee = (over > -0.5 * w_db) & (over < 0.5 * w_db)
    above_knee = over >= 0.5 * w_db

    gain_red_db[in_knee] = (1.0 / r - 1.0) * ((over[in_knee] + 0.5 * w_db) ** 2) / (2.0 * w_db)
    gain_red_db[above_knee] = (1.0 / r - 1.0) * over[above_knee]

    gain_blk = np.power(10.0, (gain_red_db + float(makeup_db)) / 20.0).astype(np.float32)
    # Upsample block gain curve linearly to sample rate
    xs_blk = (np.arange(n_blocks, dtype=np.float32) + 0.5) * hop
    xs_full = np.arange(n, dtype=np.float32)
    gain_full = np.interp(xs_full, xs_blk, gain_blk).astype(np.float32)

    out = arr * gain_full[:, None] if is_stereo else arr * gain_full
    assert_finite_audio(out, context="soft_knee_compressor output")
    return out.astype(np.float32)


def analyze_audio_dynamics(
    samples: np.ndarray,
    sr: int = 44100,
    window_ms: float = 50.0,
    jump_warn_db: float = 20.0,
) -> AudioDiagnostics:
    """Analyze peak, RMS, crest factor, silence, clipping, NaN/Inf, and sudden dynamic jumps."""
    arr = np.asarray(samples, dtype=np.float32)
    has_bad = bool(arr.size > 0 and not np.all(np.isfinite(arr)))
    if has_bad:
        return AudioDiagnostics(
            peak_dbfs=0.0,
            rms_dbfs=-120.0,
            crest_db=0.0,
            max_dynamic_jump_db=0.0,
            clipped_samples=0,
            is_silent=False,
            has_nan_or_inf=True,
            warnings=["Non-finite (NaN/Inf) samples detected in audio track"],
        )

    # For stereo tracks use channel-max magnitude so hard-panned impacts aren't attenuated by mono summing
    env_sig = np.max(np.abs(arr), axis=1) if arr.ndim == 2 else np.abs(arr)
    if env_sig.size == 0:
        return AudioDiagnostics(
            peak_dbfs=-120.0,
            rms_dbfs=-120.0,
            crest_db=0.0,
            max_dynamic_jump_db=0.0,
            clipped_samples=0,
            is_silent=True,
            has_nan_or_inf=False,
            warnings=["Audio track is empty"],
        )

    peak = float(np.max(env_sig))
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-6))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    crest_db = max(0.0, peak_dbfs - rms_dbfs)
    clipped = int(np.sum(env_sig >= 0.995))
    is_silent = peak < 1e-4

    # Windowed RMS jump detection for loud impact transients (> -18 dBFS) over active bed (> -58 dBFS)
    win = max(64, int(round(window_ms * sr / 1000.0)))
    n_win = len(env_sig) // win
    max_jump = 0.0
    if n_win >= 2:
        blocks = env_sig[: n_win * win].reshape(n_win, win)
        blk_rms = np.sqrt(np.mean(blocks * blocks, axis=1))
        blk_db = 20.0 * np.log10(np.maximum(blk_rms, 1e-6))
        for i in range(1, n_win):
            if blk_db[i - 1] > -58.0 and blk_db[i] > -18.0:
                jump = float(blk_db[i] - blk_db[i - 1])
                if jump > max_jump:
                    max_jump = jump

    warnings: list[str] = []
    if is_silent:
        warnings.append("Audio stream is effectively silent (peak < -80 dBFS)")
    if clipped > 16:
        warnings.append(f"Audio clipping detected ({clipped} samples >= -0.04 dBFS)")
    if max_jump > float(jump_warn_db):
        warnings.append(
            f"Sudden dynamic jump of +{max_jump:.1f} dB exceeds {jump_warn_db:.1f} dB threshold "
            "(consider enabling soft_knee_compressor or auto_level_transients)"
        )

    return AudioDiagnostics(
        peak_dbfs=round(peak_dbfs, 2),
        rms_dbfs=round(rms_dbfs, 2),
        crest_db=round(crest_db, 2),
        max_dynamic_jump_db=round(max_jump, 2),
        clipped_samples=clipped,
        is_silent=is_silent,
        has_nan_or_inf=False,
        warnings=warnings,
    )


def mix_audio_tracks(
    duration: float,
    audio_cfg: AudioConfig,
    character_dialogues: list[tuple[str, float]] | None = None,
    out_wav: str | Path | None = None,
    diagnostics_out: list[AudioDiagnostics] | None = None,
) -> np.ndarray | None:
    """
    Mix character dialogues, extra dialogue tracks, SFX tracks, Foley event tracks, and organic
    ambience with smooth sidechain ducking, optional soft-knee compression, stereo panning,
    optional pluggable SoniForge delegation, and strict NaN/Inf safety guards.

    Returns float32 mono (N,) or stereo (N, 2) mix array, or None if no audio is configured.
    """
    from .soniforge_bridge import render_audio_via_soniforge, uses_soniforge_features

    if uses_soniforge_features(audio_cfg):
        return render_audio_via_soniforge(
            duration=duration,
            audio_cfg=audio_cfg,
            character_dialogues=character_dialogues,
            out_wav=out_wav,
            diagnostics_out=diagnostics_out,
        )

    sr = int(audio_cfg.sample_rate)
    channels = 2 if int(audio_cfg.channels) >= 2 else 1
    n = max(1, int(round(duration * sr)))

    bus_shape: tuple[int, ...] = (n, 2) if channels == 2 else (n,)
    dialogue_bus = np.zeros(bus_shape, dtype=np.float32)
    sfx_bus = np.zeros(bus_shape, dtype=np.float32)
    has_any = False

    def _add_clip(
        bus: np.ndarray,
        wav_path: str,
        start_s: float,
        gain_lin: float = 1.0,
        pan: float = 0.0,
        pitch_st: float = 0.0,
        fade_in_ms: float = 0.0,
        fade_out_ms: float = 0.0,
    ) -> None:
        nonlocal has_any
        clip = load_wav_mono(wav_path, target_sr=sr)
        if abs(pitch_st) > 1e-3:
            clip = _pitch_shift_resample(clip, pitch_st)
        if fade_in_ms > 0.0 or fade_out_ms > 0.0:
            clip = _apply_clip_fades(clip, sr, fade_in_ms=fade_in_ms, fade_out_ms=fade_out_ms)
        clip = clip * float(gain_lin)
        assert_finite_audio(clip, context=f"clip '{wav_path}'")

        # Handle negative start_s cleanly by trimming clip head
        start_idx = int(round(start_s * sr))
        if start_idx < 0:
            skip = -start_idx
            if skip >= len(clip):
                return
            clip = clip[skip:]
            start_idx = 0

        if start_idx >= n or len(clip) == 0:
            return
        end_idx = min(n, start_idx + len(clip))
        seg = clip[: end_idx - start_idx]

        if channels == 2:
            p = float(np.clip(pan, -1.0, 1.0))
            ang = (p + 1.0) * 0.25 * math.pi  # equal-power panning
            bus[start_idx:end_idx, 0] += seg * math.cos(ang)
            bus[start_idx:end_idx, 1] += seg * math.sin(ang)
        else:
            bus[start_idx:end_idx] += seg
        has_any = True

    for path, start_s in character_dialogues or []:
        if path:
            _add_clip(dialogue_bus, path, start_s, gain_lin=1.0)

    for dt in audio_cfg.dialogue_tracks:
        p_path = dt.get("path") or dt.get("sample")
        if p_path:
            g = db_to_linear(float(dt["gain_db"])) if "gain_db" in dt else float(dt.get("gain", 1.0))
            _add_clip(
                dialogue_bus,
                str(p_path),
                float(dt.get("start_s", dt.get("at", 0.0))),
                gain_lin=g,
                pan=float(dt.get("pan", 0.0)),
            )

    # Unified SFX + Foley event processing (accepts both {path, start_s, gain} and {sample, at, gain_db})
    combined_events: list[dict[str, Any]] = list(audio_cfg.sfx_tracks) + list(audio_cfg.foley_events)
    for idx, ev in enumerate(combined_events):
        p_path = ev.get("sample") or ev.get("path")
        if not p_path:
            continue
        rng = np.random.RandomState(int(ev.get("seed", 9001)) + idx * 131)
        at_s = float(ev.get("at", ev.get("start_s", 0.0)))
        if "gain_db" in ev and ev["gain_db"] is not None:
            g_db = float(ev["gain_db"])
            if float(ev.get("gain_jitter_db", 0.0)) > 0.0:
                g_db += float(rng.uniform(-float(ev["gain_jitter_db"]), float(ev["gain_jitter_db"])))
            g_lin = db_to_linear(g_db)
        else:
            g_lin = float(ev.get("gain", 1.0))
            if float(ev.get("gain_jitter_db", 0.0)) > 0.0:
                g_lin *= db_to_linear(float(rng.uniform(-float(ev["gain_jitter_db"]), float(ev["gain_jitter_db"]))))

        pitch_st = float(ev.get("pitch_semitones", 0.0))
        if float(ev.get("pitch_jitter_st", 0.0)) > 0.0:
            pitch_st += float(rng.uniform(-float(ev["pitch_jitter_st"]), float(ev["pitch_jitter_st"])))

        _add_clip(
            sfx_bus,
            str(p_path),
            at_s,
            gain_lin=g_lin,
            pan=float(ev.get("pan", 0.0)),
            pitch_st=pitch_st,
            fade_in_ms=float(ev.get("fade_in_ms", 2.0)),
            fade_out_ms=float(ev.get("fade_out_ms", 4.0)),
        )

    amb_bus = np.zeros(bus_shape, dtype=np.float32)
    if audio_cfg.ambience_kind:
        amb_mono = synthesize_ambience_array(
            duration, [(0.0, duration, audio_cfg.ambience_kind)], sr=sr
        ) * float(audio_cfg.ambience_gain)
        if channels == 2:
            # Subtle stereo decorrelation (3ms micro-delay on right channel) for organic spatial width
            amb_bus[:, 0] = amb_mono
            shift = min(len(amb_mono) - 1, int(0.003 * sr))
            amb_bus[shift:, 1] = amb_mono[: len(amb_mono) - shift] if shift > 0 else amb_mono
            amb_bus[:shift, 1] = amb_mono[:shift]
        else:
            amb_bus = amb_mono
        has_any = True

    if not has_any:
        return None

    # Smooth sidechain ducking: dip ambience gently when dialogue RMS is active
    dlg_mono = dialogue_bus.mean(axis=1) if channels == 2 else dialogue_bus
    if audio_cfg.ambience_kind and float(np.max(np.abs(dlg_mono))) > 1e-4:
        win = max(1, int(0.12 * sr))
        env = np.convolve(np.abs(dlg_mono), np.ones(win, dtype=np.float32) / win, mode="same")
        voice_active = np.clip(env / 0.04, 0.0, 1.0)
        duck_linear = db_to_linear(float(audio_cfg.duck_ambience_db))
        duck_curve = 1.0 - voice_active * (1.0 - duck_linear)
        amb_bus = amb_bus * (duck_curve[:, None] if channels == 2 else duck_curve)

    mix = dialogue_bus + sfx_bus + amb_bus
    assert_finite_audio(mix, context="mixed audio bus")

    # Optional gentle soft-knee compressor
    skc = audio_cfg.soft_knee_compressor or {}
    if skc.get("enabled", False):
        mix = apply_soft_knee_compressor(
            mix,
            sr=sr,
            threshold_db=float(skc.get("threshold_db", -10.0)),
            ratio=float(skc.get("ratio", 2.5)),
            knee_db=float(skc.get("knee_db", 6.0)),
            attack_ms=float(skc.get("attack_ms", 8.0)),
            release_ms=float(skc.get("release_ms", 90.0)),
            makeup_db=float(skc.get("makeup_db", 0.0)),
        )

    # Analyze dynamics & optionally balance excessive jumps (> dynamic_jump_warn_db)
    diag = analyze_audio_dynamics(mix, sr=sr, jump_warn_db=audio_cfg.dynamic_jump_warn_db)
    if audio_cfg.auto_level_transients and diag.max_dynamic_jump_db > float(audio_cfg.dynamic_jump_warn_db):
        mix = apply_soft_knee_compressor(
            mix,
            sr=sr,
            threshold_db=-12.0,
            ratio=2.2,
            knee_db=8.0,
            attack_ms=6.0,
            release_ms=110.0,
            makeup_db=0.0,
        )
        diag = analyze_audio_dynamics(mix, sr=sr, jump_warn_db=audio_cfg.dynamic_jump_warn_db)

    if diagnostics_out is not None:
        diagnostics_out.append(diag)

    peak = float(np.max(np.abs(mix)))
    if peak > 0.96:
        mix = mix * (0.96 / peak)

    assert_finite_audio(mix, context="final mix output")
    if out_wav is not None:
        write_wav_pcm16(out_wav, mix, sr=sr)
    return mix


def _measure_loudnorm_stats(audio_path: Path, target_lufs: float) -> dict[str, float] | None:
    """Run FFmpeg loudnorm Pass 1 to extract integrated loudness stats for distortion-free linear Pass 2."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner",
        "-i", str(audio_path),
        "-af", f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr, flags=re.DOTALL)
    if not matches:
        return None
    try:
        stats = json.loads(matches[-1])
        vals = {
            "measured_I": float(stats["input_i"]),
            "measured_TP": float(stats["input_tp"]),
            "measured_LRA": float(stats["input_lra"]),
            "measured_thresh": float(stats["input_thresh"]),
            "offset": float(stats["target_offset"]),
        }
        if not all(math.isfinite(v) for v in vals.values()):
            return None
        # Very quiet / near-silent tracks produce -inf or < -65 LUFS -> fallback safely
        if vals["measured_I"] < -65.0:
            return None
        return vals
    except Exception:
        return None


def build_loudnorm_filter(
    audio_path: Path | None,
    target_lufs: float = -16.0,
    loudnorm_mode: str = "two_pass",
) -> str | None:
    """Build FFmpeg loudnorm filter string using 2-pass linear mastering when possible."""
    mode = loudnorm_mode.lower()
    if mode == "off":
        return None
    base = f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
    if mode == "two_pass" and audio_path is not None and audio_path.exists():
        st = _measure_loudnorm_stats(audio_path, target_lufs)
        if st is not None:
            return (
                f"{base}:measured_I={st['measured_I']:.2f}:measured_LRA={st['measured_LRA']:.2f}:"
                f"measured_TP={st['measured_TP']:.2f}:measured_thresh={st['measured_thresh']:.2f}:"
                f"offset={st['offset']:.2f}:linear=true"
            )
    return base


def mux_video_and_audio(
    video_mp4: str | Path,
    audio_wav: str | Path | None,
    out_mp4: str | Path,
    target_lufs: float = -16.0,
    aac_bitrate: str = "192k",
    loudnorm_mode: str = "two_pass",
    skip_loudnorm: bool = False,
) -> Path:
    """
    Mux H.264 video with mastered AAC audio normalized to target_lufs (-16 LUFS default,
    using 2-pass linear loudnorm so short dramatic transients are preserved) and +faststart.
    """
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if audio_wav is None:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_mp4),
            "-c:v", "copy",
            "-movflags", "+faststart",
            str(out_p),
        ]
    else:
        af = None if skip_loudnorm else build_loudnorm_filter(Path(audio_wav), target_lufs, loudnorm_mode)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_mp4),
            "-i", str(audio_wav),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", str(aac_bitrate),
        ]
        if af:
            cmd.extend(["-af", af])
        cmd.extend(["-shortest", "-movflags", "+faststart", str(out_p)])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"FFmpeg audio/video mux failed ({res.returncode}): {res.stderr.strip()}")
    return out_p
