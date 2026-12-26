"""Multi-track audio mixer with automatic dialogue sidechain ducking and FFmpeg -16 LUFS muxing."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..core.types import AssetError, AudioConfig, RenderError
from .ambience import synthesize_ambience_array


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
    return arr.astype(np.float32)


def write_wav_pcm16(path: str | Path, samples: np.ndarray, sr: int = 44100) -> Path:
    """Write float32 mono [-1, 1] array to a 16-bit PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return p


def mix_audio_tracks(
    duration: float,
    audio_cfg: AudioConfig,
    character_dialogues: list[tuple[str, float]] | None = None,
    out_wav: str | Path | None = None,
) -> np.ndarray | None:
    """
    Mix character dialogues, extra dialogue tracks, SFX tracks, and organic ambience with
    smooth sidechain ducking on the ambient bed whenever dialogue is speaking.

    Returns float32 mono mix array, or None if no audio tracks/ambience are configured.
    """
    sr = int(audio_cfg.sample_rate)
    n = max(1, int(round(duration * sr)))

    dialogue_bus = np.zeros(n, dtype=np.float32)
    sfx_bus = np.zeros(n, dtype=np.float32)
    has_any = False

    def _add_clip(bus: np.ndarray, wav_path: str, start_s: float, gain: float = 1.0) -> None:
        nonlocal has_any
        clip = load_wav_mono(wav_path, target_sr=sr) * float(gain)
        i0 = max(0, int(round(start_s * sr)))
        if i0 >= n or len(clip) == 0:
            return
        i1 = min(n, i0 + len(clip))
        bus[i0:i1] += clip[: i1 - i0]
        has_any = True

    for path, start_s in character_dialogues or []:
        if path:
            _add_clip(dialogue_bus, path, start_s, gain=1.0)

    for dt in audio_cfg.dialogue_tracks:
        if dt.get("path"):
            _add_clip(dialogue_bus, str(dt["path"]), float(dt.get("start_s", 0.0)), float(dt.get("gain", 1.0)))

    for st in audio_cfg.sfx_tracks:
        if st.get("path"):
            _add_clip(sfx_bus, str(st["path"]), float(st.get("start_s", 0.0)), float(st.get("gain", 1.0)))

    amb_bus = np.zeros(n, dtype=np.float32)
    if audio_cfg.ambience_kind:
        amb_bus = synthesize_ambience_array(
            duration, [(0.0, duration, audio_cfg.ambience_kind)], sr=sr
        ) * float(audio_cfg.ambience_gain)
        has_any = True

    if not has_any:
        return None

    # Smooth sidechain ducking: dip ambience gently when dialogue RMS is active
    if audio_cfg.ambience_kind and float(np.max(np.abs(dialogue_bus))) > 1e-4:
        win = max(1, int(0.12 * sr))
        env = np.convolve(np.abs(dialogue_bus), np.ones(win, dtype=np.float32) / win, mode="same")
        voice_active = np.clip(env / 0.04, 0.0, 1.0)
        duck_linear = 10.0 ** (float(audio_cfg.duck_ambience_db) / 20.0)
        amb_bus = amb_bus * (1.0 - voice_active * (1.0 - duck_linear))

    mix = dialogue_bus + sfx_bus + amb_bus
    peak = float(np.max(np.abs(mix)))
    if peak > 0.96:
        mix = mix * (0.96 / peak)

    if out_wav is not None:
        write_wav_pcm16(out_wav, mix, sr=sr)
    return mix


def mux_video_and_audio(
    video_mp4: str | Path,
    audio_wav: str | Path | None,
    out_mp4: str | Path,
    target_lufs: float = -16.0,
    aac_bitrate: str = "192k",
) -> Path:
    """
    Mux H.264 video with mastered AAC audio normalized to target_lufs (-16 LUFS default)
    and +faststart moov atom optimization.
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
        af = f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_mp4),
            "-i", str(audio_wav),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", str(aac_bitrate),
            "-af", af,
            "-shortest",
            "-movflags", "+faststart",
            str(out_p),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RenderError(f"FFmpeg audio/video mux failed ({res.returncode}): {res.stderr.strip()}")
    return out_p
