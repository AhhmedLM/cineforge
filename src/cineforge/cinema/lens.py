"""Optical lens physics: subtle vignette, organic handheld drift, focus breathing, and optional depth-aware DoF."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.types import LensConfig


def handheld_offset(
    t: float,
    amp_px: float,
    freq_hz: float = 0.65,
    seed: int = 101,
) -> tuple[float, float, float]:
    """
    Generate smooth, band-limited organic handheld camera micro-drift (dx_px, dy_px, roll_deg).
    Uses layered irrational frequencies so motion feels like a human camera operator, never jitter.
    """
    if amp_px <= 1e-5:
        return (0.0, 0.0, 0.0)
    s1 = seed * 0.731
    s2 = seed * 1.417
    s3 = seed * 2.193
    dx = amp_px * (
        0.55 * math.sin(2.0 * math.pi * freq_hz * 0.61 * t + s1)
        + 0.30 * math.sin(2.0 * math.pi * freq_hz * 1.37 * t + s2)
        + 0.15 * math.sin(2.0 * math.pi * freq_hz * 2.29 * t + s3)
    )
    dy = amp_px * 0.78 * (
        0.58 * math.sin(2.0 * math.pi * freq_hz * 0.49 * t + s2 + 1.1)
        + 0.28 * math.sin(2.0 * math.pi * freq_hz * 1.19 * t + s3)
        + 0.14 * math.sin(2.0 * math.pi * freq_hz * 2.03 * t + s1)
    )
    roll = (amp_px * 0.018) * math.sin(2.0 * math.pi * freq_hz * 0.37 * t + s3)
    return (float(dx), float(dy), float(roll))


def breathing_zoom(t: float, amp: float = 0.004, hz: float = 0.25) -> float:
    """Return subtle focal-length breathing zoom multiplier around 1.0."""
    if amp <= 1e-6:
        return 1.0
    return 1.0 + float(amp) * math.sin(2.0 * math.pi * hz * t)


def apply_vignette(
    bgr: np.ndarray,
    strength: float = 0.14,
    softness: float = 0.65,
) -> np.ndarray:
    """Apply subtle natural optical lens vignette around frame edges."""
    if strength <= 1e-5:
        return bgr
    h, w = bgr.shape[:2]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    r2 = xs * xs + ys * ys
    s = max(0.15, float(softness))
    falloff = np.clip((r2 - (1.0 - s)) / (s + 0.65), 0.0, 1.0)
    mask = 1.0 - float(np.clip(strength, 0.0, 0.85)) * (falloff * falloff)
    out = bgr.astype(np.float32) * mask[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_depth_of_field(
    bgr: np.ndarray,
    depth_map: np.ndarray,
    focus_depth: float = 0.5,
    aperture: float = 0.35,
) -> np.ndarray:
    """
    Optional subtle depth-aware rack focus (OFF by default to preserve crisp 1080p linework).
    Blends between crisp, mild-blur, and soft-blur bands smoothly by circle-of-confusion |depth - focus|.
    """
    if aperture <= 1e-4:
        return bgr
    coc = np.clip(np.abs(depth_map.astype(np.float32) - float(focus_depth)) * 2.2 * float(aperture), 0.0, 1.0)
    if float(np.max(coc)) < 0.03:
        return bgr
    mild = cv2.GaussianBlur(bgr, (0, 0), 2.2).astype(np.float32)
    far = cv2.GaussianBlur(bgr, (0, 0), 5.5).astype(np.float32)
    base = bgr.astype(np.float32)

    w1 = np.clip(coc * 2.0, 0.0, 1.0)[:, :, None]
    w2 = np.clip((coc - 0.5) * 2.0, 0.0, 1.0)[:, :, None]
    mid = base * (1.0 - w1) + mild * w1
    out = mid * (1.0 - w2) + far * w2
    return np.clip(out, 0, 255).astype(np.uint8)


def evaluate_lens_at(lens: LensConfig, t: float) -> LensConfig:
    """Return a frame-evaluated LensConfig with optional keyframe tracks resolved at time t."""
    if not lens.keyframes:
        return lens
    import copy

    from .motion import KeyframeTrack

    out = copy.copy(lens)
    kf = lens.keyframes
    for attr in ("vignette_strength", "vignette_softness", "focus_depth", "dof_aperture", "handheld_amp_px"):
        entries = kf.get(attr)
        if isinstance(entries, list) and entries:
            setattr(out, attr, KeyframeTrack(entries, default_value=float(getattr(out, attr))).evaluate(t))
    return out


def apply_lens_effects(
    bgr: np.ndarray,
    lens: LensConfig,
    depth_map: np.ndarray | None = None,
) -> np.ndarray:
    """Apply configured post-composite lens optics (optional DoF + subtle vignette)."""
    out = bgr
    if lens.dof_enabled and lens.dof_aperture > 1e-4 and depth_map is not None:
        out = apply_depth_of_field(out, depth_map, focus_depth=lens.focus_depth, aperture=lens.dof_aperture)
    if lens.vignette_strength > 1e-5:
        out = apply_vignette(out, strength=lens.vignette_strength, softness=lens.vignette_softness)
    return out
