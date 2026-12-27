"""Memory-safe chunked overlap-add organic ambience synthesizer (zero synthetic beeps/creaks)."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from ..core.types import ValidationError

# Organic spectral band recipes: list of (center_hz, bandwidth_hz, weight)
AMBIENCE_PRESETS: dict[str, dict[str, object]] = {
    "desert_wind": {
        "bands": [(205.0, 135.0, 1.0), (450.0, 170.0, 0.30)],
        "gain": 0.18,
        "mod_rates": [(0.14, 0.25, 0.0), (0.31, 0.10, 0.7)],
    },
    "hearth_interior": {
        "bands": [(85.0, 55.0, 1.0), (210.0, 120.0, 0.28)],
        "gain": 0.11,
        "mod_rates": [(0.19, 0.22, 0.3)],
    },
    "high_wind": {
        "bands": [(340.0, 240.0, 1.0), (820.0, 300.0, 0.45)],
        "gain": 0.26,
        "mod_rates": [(0.24, 0.18, 0.2), (0.53, 0.09, 1.4)],
    },
    "rain_soft": {
        "bands": [(1100.0, 900.0, 0.75), (3200.0, 1800.0, 0.55), (260.0, 160.0, 0.35)],
        "gain": 0.16,
        "mod_rates": [(0.09, 0.10, 0.0)],
    },
    "night_air": {
        "bands": [(140.0, 90.0, 0.85), (380.0, 180.0, 0.22)],
        "gain": 0.10,
        "mod_rates": [(0.11, 0.18, 0.9)],
    },
}


def _synthesize_preset_chunked(
    total_samples: int,
    kind: str,
    sr: int,
    seed: int = 2026,
    block_sec: float = 4.0,
) -> np.ndarray:
    """
    Generate organic filtered noise in constant-memory 4-second Hann overlap-add chunks.
    Avoids allocating giant full-film FFT buffers for long sequences.
    """
    if kind not in AMBIENCE_PRESETS:
        raise ValidationError(
            f"Unknown ambience preset '{kind}'. Available: {sorted(AMBIENCE_PRESETS)}"
        )
    spec = AMBIENCE_PRESETS[kind]
    bands: list[tuple[float, float, float]] = spec["bands"]  # type: ignore[assignment]
    gain = float(spec["gain"])  # type: ignore[arg-type]
    mod_rates: list[tuple[float, float, float]] = spec["mod_rates"]  # type: ignore[assignment]

    # Power-of-two block size with 50% overlap (hop = block // 2)
    block = 1
    while block < int(block_sec * sr):
        block <<= 1
    hop = block // 2
    window = np.hanning(block).astype(np.float32)

    freqs = np.fft.rfftfreq(block, d=1.0 / sr).astype(np.float32)
    shape = np.zeros_like(freqs)
    for center, bw, w in bands:
        shape += float(w) * np.exp(-0.5 * ((freqs - float(center)) / max(5.0, float(bw))) ** 2)
    shape[0] = 0.0  # Remove DC offset

    import zlib

    rng = np.random.RandomState(seed + zlib.crc32(kind.encode("utf-8")) % 10000)
    out = np.zeros(total_samples + block, dtype=np.float32)

    pos = 0
    while pos < total_samples:
        white = rng.randn(block).astype(np.float32)
        filtered = np.fft.irfft(np.fft.rfft(white) * shape, n=block).astype(np.float32)
        out[pos : pos + block] += filtered * window
        pos += hop

    sig = out[:total_samples]
    peak = float(np.percentile(np.abs(sig), 99.5)) if total_samples > 0 else 1.0
    if peak > 1e-6:
        sig = sig / peak

    # Apply slow organic gust / room-tone modulation
    t_arr = np.arange(total_samples, dtype=np.float32) / float(sr)
    base_mod = 1.0 - sum(amp for _, amp, _ in mod_rates)
    mod = np.full(total_samples, max(0.3, base_mod), dtype=np.float32)
    for hz, amp, phase in mod_rates:
        mod += float(amp) * np.sin(2.0 * math.pi * float(hz) * t_arr + float(phase))
    return (sig * mod * gain).astype(np.float32)


def synthesize_ambience_array(
    total_dur: float,
    scene_spans: list[tuple[float, float, str]],
    sr: int = 44100,
    crossfade_s: float = 0.40,
) -> np.ndarray:
    """Synthesize a continuous float32 mono ambience array covering one or more timed scene spans."""
    n = max(1, int(round(total_dur * sr)))
    bed = np.zeros(n, dtype=np.float32)
    xfade = int(round(crossfade_s * sr))

    # Cache synthesized presets only for kinds actually requested
    cache: dict[str, np.ndarray] = {}
    for t0, t1, kind in scene_spans:
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n, int(round(t1 * sr)))
        if i1 <= i0:
            continue
        if kind not in cache:
            cache[kind] = _synthesize_preset_chunked(n, kind, sr=sr)
        seg = cache[kind][i0:i1]
        env = np.ones(i1 - i0, dtype=np.float32)
        fl = min(xfade, len(env) // 3)
        if fl > 0:
            env[:fl] = np.linspace(0.0, 1.0, fl, dtype=np.float32)
            env[-fl:] = np.linspace(1.0, 0.0, fl, dtype=np.float32)
        bed[i0:i1] += seg * env
    return np.clip(bed, -0.98, 0.98)


def generate_ambience_wav(
    total_dur: float,
    scene_spans: list[tuple[float, float, str]],
    out_wav: str | Path,
    sr: int = 44100,
) -> Path:
    """Write an organic ambient WAV bed to disk using chunked overlap-add synthesis."""
    bed = synthesize_ambience_array(total_dur, scene_spans, sr=sr)
    if not np.all(np.isfinite(bed)):
        raise ValidationError("Synthesized ambience contains NaN or Inf values")
    pcm = np.clip(bed * 32767.0, -32767, 32767).astype(np.int16)
    p = Path(out_wav)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return p
