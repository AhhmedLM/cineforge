"""Phonetic lip-sync analyzer (4-viseme + optional 6-viseme) and ECC-aligned FacialRig."""

from __future__ import annotations

import math
import os
import wave
from dataclasses import dataclass

import numpy as np

from ..core.image_io import AlignmentResult, ecc_align, load_bgr, make_soft_ellipse_mask


@dataclass
class PhoneticCurves:
    """Spring-damped per-frame speech curves extracted from a dialogue WAV file."""

    amp: np.ndarray      # Overall jaw aperture [0..1]
    roundness: np.ndarray  # Rounded vowels O/U [0..1]
    width: np.ndarray    # Wide/spread vowels I/E [0..1]


def analyze_phonetic_curves(
    wav_path: str | None,
    total_frames: int,
    lead_frames: int = 0,
    fps: int = 24,
) -> PhoneticCurves:
    """
    Extract spring-damped speech amplitude, vowel roundness (O/U), and vowel width (I/E).
    Uses an asymmetric spring damper (fast 0.52 syllable attack, silky 0.26 jaw release).
    """
    if not wav_path or not os.path.exists(wav_path):
        z = np.zeros(total_frames, dtype=np.float32)
        return PhoneticCurves(amp=z, roundness=z.copy(), width=z.copy())

    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        s = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        s = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        s = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        s = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    if nch > 1:
        s = s.reshape(-1, nch).mean(axis=1)

    spf = sr / float(max(1, fps))
    raw_amp = np.zeros(total_frames, dtype=np.float32)
    raw_round = np.zeros(total_frames, dtype=np.float32)
    raw_wide = np.zeros(total_frames, dtype=np.float32)

    for fi in range(total_frames):
        ai = fi - lead_frames
        if ai < 0:
            continue
        i0 = max(0, int((ai - 0.3) * spf))
        i1 = min(len(s), int((ai + 1.3) * spf))
        if i1 - i0 < 64:
            continue
        chunk = s[i0:i1]
        raw_amp[fi] = float(np.sqrt(np.mean(chunk * chunk)))
        win = chunk * np.hanning(len(chunk))
        spec = np.abs(np.fft.rfft(win))
        freqs = np.fft.rfftfreq(len(win), d=1.0 / sr)

        low_e = float(np.sum(spec[(freqs >= 150) & (freqs <= 650)] ** 2)) + 1e-8
        mid_e = float(np.sum(spec[(freqs >= 750) & (freqs <= 2600)] ** 2)) + 1e-8
        hi_e = float(np.sum(spec[(freqs >= 1800) & (freqs <= 3800)] ** 2)) + 1e-8

        ratio_round = low_e / (low_e + mid_e)
        raw_round[fi] = float(np.clip((ratio_round - 0.55) / 0.35, 0.0, 1.0))

        ratio_wide = hi_e / (low_e + hi_e)
        raw_wide[fi] = float(np.clip((ratio_wide - 0.35) / 0.40, 0.0, 1.0))

    mx = float(np.percentile(raw_amp, 96)) if np.max(raw_amp) > 0 else 1.0
    if mx > 1e-5:
        raw_amp = np.clip(raw_amp / mx, 0.0, 1.0)

    amp = np.zeros_like(raw_amp)
    rnd = np.zeros_like(raw_round)
    wide = np.zeros_like(raw_wide)
    cur_a, cur_r, cur_w = 0.0, 0.0, 0.0
    for i in range(total_frames):
        alpha_a = 0.52 if raw_amp[i] > cur_a else 0.26
        cur_a = cur_a + alpha_a * (float(raw_amp[i]) - cur_a)
        cur_r = cur_r + 0.30 * (float(raw_round[i]) - cur_r)
        cur_w = cur_w + 0.30 * (float(raw_wide[i]) - cur_w)
        amp[i] = cur_a
        rnd[i] = cur_r
        wide[i] = cur_w

    return PhoneticCurves(amp=amp, roundness=rnd, width=wide)


def blend_visemes(
    v_closed: np.ndarray,
    v_half: np.ndarray | None,
    v_round: np.ndarray | None,
    v_open: np.ndarray | None,
    amp: float,
    rnd: float,
    wide: float = 0.0,
    v_wide: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth 4-viseme (or 5/6-viseme) phonetic blend in float32 RGBA space."""
    if amp < 0.08 or (v_half is None and v_open is None and v_round is None):
        return v_closed.copy()

    vh = v_half if v_half is not None else (v_open if v_open is not None else v_closed)
    vr = v_round if v_round is not None else vh
    vo = v_open if v_open is not None else vh

    if amp < 0.42:
        u = (amp - 0.08) / 0.34
        u = u * u * (3.0 - 2.0 * u)
        mid = vh * (1.0 - rnd * 0.45) + vr * (rnd * 0.45)
        if v_wide is not None and wide > 0.1:
            mid = mid * (1.0 - wide * 0.35) + v_wide * (wide * 0.35)
        return v_closed * (1.0 - u) + mid * u

    u = min(1.0, (amp - 0.42) / 0.48)
    u = u * u * (3.0 - 2.0 * u)
    mid = vh * (1.0 - rnd * 0.45) + vr * (rnd * 0.45)
    full = vo * (1.0 - rnd * 0.65) + vr * (rnd * 0.65)
    if v_wide is not None and wide > 0.1:
        full = full * (1.0 - wide * 0.35) + v_wide * (wide * 0.35)
    return mid * (1.0 - u) + full * u


class FacialRig:
    """Manages ECC-aligned drawn viseme states and natural blink blending on a character head layer."""

    def __init__(
        self,
        head_rgba: np.ndarray,
        master_bgr: np.ndarray | None,
        rig_cfg: dict,
        viseme_paths: dict[str, str],
        eyes_closed_path: str | None = None,
    ) -> None:
        h, w = head_rgba.shape[:2]
        self.full_shape = (h, w, 4)
        self.alignment_metrics: dict[str, AlignmentResult] = {}

        # Restrict facial blending strictly to the tight non-zero head bounding box
        import cv2

        nz = cv2.findNonZero(head_rgba[:, :, 3])
        if nz is not None:
            bx, by, bw, bh = cv2.boundingRect(nz)
            x0, y0 = max(0, bx - 4), max(0, by - 4)
            x1, y1 = min(w, bx + bw + 4), min(h, by + bh + 4)
        else:
            x0, y0, x1, y1 = 0, 0, w, h
        self._roi = (x0, y0, x1, y1)
        self.v_closed = head_rgba[y0:y1, x0:x1].astype(np.float32)

        align_box = rig_cfg.get("align_box")
        mouth_ell = rig_cfg.get("mouth_ellipse")
        eyes_ell = rig_cfg.get("eyes_ellipse")

        self.mouth_mask: np.ndarray | None = None
        if mouth_ell:
            mx, my, mrx, mry = [float(v) for v in mouth_ell]
            self.mouth_mask = make_soft_ellipse_mask(h, w, mx, my, mrx, mry, feather=8.0)[y0:y1, x0:x1, None]

        self.eyes_mask: np.ndarray | None = None
        if eyes_ell:
            ex, ey, erx, ery = [float(v) for v in eyes_ell]
            self.eyes_mask = make_soft_ellipse_mask(h, w, ex, ey, erx, ery, feather=5.0)[y0:y1, x0:x1, None]

        def _load_aligned(label: str, path: str | None) -> np.ndarray | None:
            if not path:
                return None
            img = load_bgr(path, expected_size=(w, h))
            if master_bgr is not None and align_box:
                res = ecc_align(master_bgr, img, align_box)
                self.alignment_metrics[label] = res
                return res.image
            return img

        def _make_viseme(label: str, path: str | None) -> np.ndarray | None:
            if self.mouth_mask is None:
                return None
            aligned = _load_aligned(label, path)
            if aligned is None:
                return None
            out = self.v_closed.copy()
            aligned_roi = aligned[y0:y1, x0:x1].astype(np.float32)
            out[:, :, :3] = out[:, :, :3] * (1.0 - self.mouth_mask) + aligned_roi * self.mouth_mask
            return out

        self.v_half = _make_viseme("mouth_half", viseme_paths.get("half"))
        self.v_round = _make_viseme("mouth_round", viseme_paths.get("round"))
        self.v_open = _make_viseme("mouth_open", viseme_paths.get("open"))
        self.v_wide = _make_viseme("mouth_wide", viseme_paths.get("wide"))

        blink_aligned = _load_aligned("eyes_closed", eyes_closed_path)
        self.blink_rgb = blink_aligned[y0:y1, x0:x1].astype(np.float32) if blink_aligned is not None else None

    def render_head(
        self,
        t: float,
        amp: float,
        rnd: float,
        wide: float,
        blinks: list[float],
    ) -> np.ndarray:
        """Return uint8 BGRA head layer for time t with lip-sync and smooth eye blinks."""
        hf = blend_visemes(
            self.v_closed,
            self.v_half,
            self.v_round,
            self.v_open,
            amp=amp,
            rnd=rnd,
            wide=wide,
            v_wide=self.v_wide,
        )
        if self.blink_rgb is not None and self.eyes_mask is not None and blinks:
            bw = 0.0
            for bt_c in blinks:
                if abs(t - bt_c) < 0.08:
                    bw = max(bw, math.cos(math.pi * (t - bt_c) / 0.16) ** 1.3)
            if bw > 0.02:
                bm = self.eyes_mask * bw
                hf[:, :, :3] = hf[:, :, :3] * (1.0 - bm) + self.blink_rgb * bm
        x0, y0, x1, y1 = self._roi
        out = np.zeros(self.full_shape, dtype=np.uint8)
        out[y0:y1, x0:x1] = np.clip(hf, 0, 255).astype(np.uint8)
        return out
