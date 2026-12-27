"""Filmic color science: ACES/AgX tone mapping, .cube 3D LUTs, 3-way grading, halation, and film grain."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..core.types import AssetError, ColorGradeConfig

# Curated built-in cinematic color presets
COLOR_PRESETS: dict[str, dict[str, object]] = {
    "painterly_neutral": {
        "tone_mapper": "aces",
        "exposure": 0.0,
        "contrast": 1.03,
        "saturation": 1.02,
        "lift": (0.0, 0.0, 0.0),
        "gamma": (1.0, 1.0, 1.0),
        "gain": (1.0, 1.0, 1.0),
        "halation_strength": 0.06,
        "grain_strength": 0.015,
    },
    "desert_warm": {
        "tone_mapper": "aces",
        "exposure": 0.05,
        "contrast": 1.08,
        "saturation": 1.06,
        "lift": (-0.01, 0.0, 0.015),  # cool shadows (R, G, B)
        "gamma": (1.03, 1.00, 0.96),
        "gain": (1.08, 1.01, 0.91),   # golden sunlit highlights
        "halation_strength": 0.14,
        "grain_strength": 0.022,
    },
    "noir_teal_orange": {
        "tone_mapper": "agx",
        "exposure": -0.04,
        "contrast": 1.15,
        "saturation": 0.96,
        "lift": (-0.025, 0.005, 0.025),
        "gamma": (0.98, 1.00, 1.03),
        "gain": (1.10, 1.01, 0.90),
        "halation_strength": 0.16,
        "grain_strength": 0.028,
    },
    "moonlit_blue": {
        "tone_mapper": "agx",
        "exposure": -0.10,
        "contrast": 1.10,
        "saturation": 0.88,
        "lift": (-0.02, -0.005, 0.03),
        "gamma": (0.93, 0.99, 1.08),
        "gain": (0.92, 0.98, 1.10),
        "halation_strength": 0.10,
        "grain_strength": 0.024,
    },
}


def tone_map_aces(rgb: np.ndarray) -> np.ndarray:
    """Narkowicz fitted ACES filmic tone curve operating on linear float32 RGB in [0, inf)."""
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    x = np.maximum(rgb, 0.0)
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def tone_map_agx(rgb: np.ndarray) -> np.ndarray:
    """AgX-inspired smooth highlight rolloff with natural chromatic desaturation near peak luminance."""
    x = np.maximum(rgb, 0.0)
    # Inset matrix gently converges bright primaries before sigmoid curve
    inset = np.array(
        [
            [0.84247906, 0.07843360, 0.07922375],
            [0.04232824, 0.87846864, 0.07916613],
            [0.04237565, 0.07843360, 0.87914297],
        ],
        dtype=np.float32,
    )
    outset = np.linalg.inv(inset).astype(np.float32)
    v = x @ inset.T
    # Log2-like smooth S-curve mapping
    eps = 1e-6
    log_v = np.clip((np.log2(np.maximum(v, eps)) + 10.0) / 14.0, 0.0, 1.0)
    # 6th-order polynomial contrast S-curve
    y = log_v * log_v * (3.0 - 2.0 * log_v)
    y = 0.5 * y + 0.5 * (y * y * (3.0 - 2.0 * y))
    out = y @ outset.T
    return np.clip(out, 0.0, 1.0)


def tone_map_reinhard(rgb: np.ndarray) -> np.ndarray:
    """Extended Reinhard luminance-preserving tone map."""
    x = np.maximum(rgb, 0.0)
    return np.clip(x / (1.0 + x), 0.0, 1.0)


class CubeLUT:
    """Adobe/Resolve .cube 3D LUT loader and vectorized trilinear interpolator."""

    def __init__(
        self,
        table: np.ndarray,
        domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
        domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.table = table.astype(np.float32)  # shape (N, N, N, 3) indexed [r, g, b]
        self.size = int(table.shape[0])
        self.domain_min = np.array(domain_min, dtype=np.float32)
        self.domain_max = np.array(domain_max, dtype=np.float32)

    @classmethod
    def from_file(cls, path: str | Path) -> CubeLUT:
        p = Path(path)
        if not p.exists():
            raise AssetError(f".cube LUT file not found: {p}")
        size = None
        dmin = (0.0, 0.0, 0.0)
        dmax = (1.0, 1.0, 1.0)
        rows: list[list[float]] = []

        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            upper = line.upper()
            if upper.startswith("TITLE"):
                continue
            if upper.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            if upper.startswith("DOMAIN_MIN"):
                parts = line.split()[1:4]
                dmin = (float(parts[0]), float(parts[1]), float(parts[2]))
                continue
            if upper.startswith("DOMAIN_MAX"):
                parts = line.split()[1:4]
                dmax = (float(parts[0]), float(parts[1]), float(parts[2]))
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])

        if size is None or len(rows) != size ** 3:
            raise AssetError(
                f"Invalid .cube 3D LUT '{p}': expected {size**3 if size else 'LUT_3D_SIZE'} entries, got {len(rows)}"
            )
        # In .cube spec, Red changes fastest, then Green, then Blue -> reshape (B, G, R, 3) then transpose to (R, G, B, 3)
        arr = np.array(rows, dtype=np.float32).reshape((size, size, size, 3)).transpose((2, 1, 0, 3))
        return cls(arr, domain_min=dmin, domain_max=dmax)

    def apply(self, rgb: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Apply trilinear 3D LUT interpolation to float32 RGB image in [0, 1]."""
        s = float(np.clip(strength, 0.0, 1.0))
        if s <= 1e-5:
            return rgb
        span = np.maximum(self.domain_max - self.domain_min, 1e-6)
        u = np.clip((rgb - self.domain_min) / span, 0.0, 1.0) * (self.size - 1)

        r0 = np.floor(u[:, :, 0]).astype(np.int32)
        g0 = np.floor(u[:, :, 1]).astype(np.int32)
        b0 = np.floor(u[:, :, 2]).astype(np.int32)
        r1 = np.minimum(r0 + 1, self.size - 1)
        g1 = np.minimum(g0 + 1, self.size - 1)
        b1 = np.minimum(b0 + 1, self.size - 1)

        dr = (u[:, :, 0] - r0)[:, :, None]
        dg = (u[:, :, 1] - g0)[:, :, None]
        db = (u[:, :, 2] - b0)[:, :, None]

        t = self.table
        c000 = t[r0, g0, b0]
        c100 = t[r1, g0, b0]
        c010 = t[r0, g1, b0]
        c110 = t[r1, g1, b0]
        c001 = t[r0, g0, b1]
        c101 = t[r1, g0, b1]
        c011 = t[r0, g1, b1]
        c111 = t[r1, g1, b1]

        c00 = c000 * (1.0 - dr) + c100 * dr
        c10 = c010 * (1.0 - dr) + c110 * dr
        c01 = c001 * (1.0 - dr) + c101 * dr
        c11 = c011 * (1.0 - dr) + c111 * dr

        c0 = c00 * (1.0 - dg) + c10 * dg
        c1 = c01 * (1.0 - dg) + c11 * dg
        mapped = c0 * (1.0 - db) + c1 * db
        return np.clip(rgb * (1.0 - s) + mapped * s, 0.0, 1.0)


def apply_halation(
    rgb: np.ndarray,
    strength: float = 0.12,
    threshold: float = 0.78,
    radius: float = 18.0,
) -> np.ndarray:
    """Add authentic 35mm optical halation (warm red-orange glow bleeding around bright highlights)."""
    if strength <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    scale = 0.25 if max(h, w) >= 960 else 0.5
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)

    luma = 0.2126 * small[:, :, 0] + 0.7152 * small[:, :, 1] + 0.0722 * small[:, :, 2]
    hl_mask = np.clip((luma - threshold) / max(0.05, 1.0 - threshold), 0.0, 1.0)[:, :, None]
    bright = small * hl_mask
    sigma = max(0.8, float(radius) * scale)
    blur_tight = cv2.GaussianBlur(bright, (0, 0), max(0.6, sigma * 0.45))
    blur_wide = cv2.GaussianBlur(bright, (0, 0), sigma)
    halo_s = 0.55 * blur_tight + 0.45 * blur_wide
    halo = cv2.resize(halo_s, (w, h), interpolation=cv2.INTER_LINEAR)
    # Authentic film halation scatters preferentially in red/orange emulsion layer
    tint = np.array([1.0, 0.42, 0.16], dtype=np.float32)[None, None, :]
    return np.clip(rgb + halo * tint * float(strength), 0.0, 1.0)


def apply_film_grain(
    rgb: np.ndarray,
    strength: float = 0.02,
    frame_index: int = 0,
    grain_size: float = 1.2,
) -> np.ndarray:
    """Apply subtle luminance-weighted organic film grain (peaks in midtones, quiet in blacks/whites)."""
    if strength <= 1e-5:
        return rgb
    h, w = rgb.shape[:2]
    rng = np.random.RandomState(1337 + frame_index * 7919)
    gs = max(1.0, float(grain_size))
    gh = max(4, int(round(h / gs)))
    gw = max(4, int(round(w / gs)))
    noise = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
    if gh != h or gw != w:
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)

    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    # Bell curve peaking in midtones so ink outlines stay clean
    weight = 4.0 * luma * (1.0 - luma)
    delta = (noise * weight * float(strength))[:, :, None]
    return np.clip(rgb + delta, 0.0, 1.0)


def match_color_lab(
    bgr: np.ndarray,
    ref_bgr: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    """
    Softly align a frame's exposure, warmth, and contrast to a reference angle in CIE-Lab space
    so consecutive cuts share consistent color balance before filmic tone mapping.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return bgr
    src_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    src_mean = src_lab.mean(axis=(0, 1), keepdims=True)
    src_std = np.maximum(src_lab.std(axis=(0, 1), keepdims=True), 4.0)
    ref_mean = ref_lab.mean(axis=(0, 1), keepdims=True)
    ref_std = np.maximum(ref_lab.std(axis=(0, 1), keepdims=True), 4.0)

    # Clamp std ratio so extreme close-ups don't over-stretch shadows or blow highlights
    ratio = np.clip(ref_std / src_std, 0.72, 1.38)
    matched = (src_lab - src_mean) * ratio + ref_mean
    blended = np.clip(src_lab * (1.0 - s) + matched * s, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_LAB2BGR)


class CinemaColorPipeline:
    """End-to-end cinematic color grading pipeline (ColorMatch -> Preset -> Exposure -> 3-way -> ToneMap -> LUT -> Halation -> Grain)."""

    def __init__(self, config: ColorGradeConfig) -> None:
        from ..core.image_io import load_bgr
        from .motion import KeyframeTrack

        self.config = self._resolve_preset(config)
        self.lut = CubeLUT.from_file(self.config.lut_path) if self.config.lut_path else None
        self._match_ref_stats: tuple[np.ndarray, np.ndarray] | None = None
        if self.config.color_match_ref and self.config.color_match_strength > 1e-4:
            ref_img = load_bgr(self.config.color_match_ref)
            ref_small = cv2.resize(ref_img, (320, 180), interpolation=cv2.INTER_AREA)
            ref_lab = cv2.cvtColor(ref_small, cv2.COLOR_BGR2LAB).astype(np.float32)
            self._match_ref_stats = (
                ref_lab.mean(axis=(0, 1), keepdims=True),
                np.maximum(ref_lab.std(axis=(0, 1), keepdims=True), 4.0),
            )

        self._tracks: dict[str, KeyframeTrack] = {
            k: KeyframeTrack(v)
            for k, v in (self.config.keyframes or {}).items()
            if isinstance(v, list) and v
        }
        # Precompute 256-entry per-channel float32 LUT for exposure + lift/gamma/gain + ACES/Reinhard/contrast!
        # Disabled when exposure or contrast is animated via keyframes.
        has_dynamic_curve = "exposure" in self._tracks or "contrast" in self._tracks
        self._channel_lut = None if has_dynamic_curve else self._build_1d_lut()

    def _apply_cached_color_match(self, bgr: np.ndarray) -> np.ndarray:
        if self._match_ref_stats is None:
            return bgr
        s = float(np.clip(self.config.color_match_strength, 0.0, 1.0))
        ref_mean, ref_std = self._match_ref_stats
        src_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_mean = src_lab.mean(axis=(0, 1), keepdims=True)
        src_std = np.maximum(src_lab.std(axis=(0, 1), keepdims=True), 4.0)
        ratio = np.clip(ref_std / src_std, 0.72, 1.38)
        matched = (src_lab - src_mean) * ratio + ref_mean
        blended = np.clip(src_lab * (1.0 - s) + matched * s, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(blended, cv2.COLOR_LAB2BGR)

    def _build_1d_lut(self) -> np.ndarray | None:
        cfg = self.config
        tm = cfg.tone_mapper.lower()
        if tm == "agx":
            return None
        ramp = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        out = np.zeros((256, 3), dtype=np.float32)
        exp_mult = float(2.0 ** cfg.exposure)
        for ch in range(3):
            v = ramp * exp_mult
            v = np.maximum(v * float(cfg.gain[ch]) + float(cfg.lift[ch]), 0.0)
            g = max(0.1, float(cfg.gamma[ch]))
            if abs(g - 1.0) > 1e-4:
                v = np.power(np.clip(v, 0.0, 4.0), 1.0 / g)
            if tm == "aces":
                lin = np.power(np.clip(v, 0.0, 4.0), 2.2)
                mapped = tone_map_aces(lin * 1.18)
                v = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
            elif tm == "reinhard":
                lin = np.power(np.clip(v, 0.0, 4.0), 2.2)
                mapped = tone_map_reinhard(lin * 1.35)
                v = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
            else:
                v = np.clip(v, 0.0, 1.0)
            if abs(cfg.contrast - 1.0) > 1e-4:
                v = np.clip((v - 0.5) * float(cfg.contrast) + 0.5, 0.0, 1.0)
            out[:, ch] = v
        return out

    @staticmethod
    def _resolve_preset(cfg: ColorGradeConfig) -> ColorGradeConfig:
        if not cfg.preset:
            return cfg
        if cfg.preset not in COLOR_PRESETS:
            raise AssetError(
                f"Unknown color preset '{cfg.preset}'. Available: {sorted(COLOR_PRESETS)}"
            )
        p = COLOR_PRESETS[cfg.preset]
        return ColorGradeConfig(
            tone_mapper=cfg.tone_mapper if cfg.tone_mapper != "aces" else str(p["tone_mapper"]),
            preset=cfg.preset,
            lut_path=cfg.lut_path,
            lut_strength=cfg.lut_strength,
            exposure=cfg.exposure if cfg.exposure != 0.0 else float(p["exposure"]),
            contrast=cfg.contrast if cfg.contrast != 1.0 else float(p["contrast"]),
            saturation=cfg.saturation if cfg.saturation != 1.0 else float(p["saturation"]),
            lift=cfg.lift if cfg.lift != (0.0, 0.0, 0.0) else tuple(p["lift"]),  # type: ignore[arg-type]
            gamma=cfg.gamma if cfg.gamma != (1.0, 1.0, 1.0) else tuple(p["gamma"]),  # type: ignore[arg-type]
            gain=cfg.gain if cfg.gain != (1.0, 1.0, 1.0) else tuple(p["gain"]),  # type: ignore[arg-type]
            halation_strength=cfg.halation_strength if cfg.halation_strength != 0.0 else float(p["halation_strength"]),
            halation_threshold=cfg.halation_threshold,
            halation_radius=cfg.halation_radius,
            grain_strength=cfg.grain_strength if cfg.grain_strength != 0.0 else float(p["grain_strength"]),
            grain_size=cfg.grain_size,
            color_match_ref=cfg.color_match_ref,
            color_match_strength=cfg.color_match_strength,
            keyframes=dict(cfg.keyframes or {}),
        )

    def process(self, bgr: np.ndarray, frame_index: int = 0, t: float | None = None) -> np.ndarray:
        """Process a uint8 BGR frame through the full cinema color pipeline."""
        cfg = self.config
        if self._match_ref_stats is not None:
            bgr = self._apply_cached_color_match(bgr)

        eval_t = float(t) if t is not None else float(frame_index) / 24.0
        exposure = self._tracks["exposure"].evaluate(eval_t) if "exposure" in self._tracks else cfg.exposure
        contrast = self._tracks["contrast"].evaluate(eval_t) if "contrast" in self._tracks else cfg.contrast
        saturation = self._tracks["saturation"].evaluate(eval_t) if "saturation" in self._tracks else cfg.saturation
        halation_str = (
            self._tracks["halation_strength"].evaluate(eval_t)
            if "halation_strength" in self._tracks
            else cfg.halation_strength
        )

        if self._channel_lut is not None:
            rgb = np.empty(bgr.shape, dtype=np.float32)
            rgb[:, :, 0] = self._channel_lut[bgr[:, :, 2], 0]
            rgb[:, :, 1] = self._channel_lut[bgr[:, :, 1], 1]
            rgb[:, :, 2] = self._channel_lut[bgr[:, :, 0], 2]
        else:
            rgb = bgr[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
            if abs(exposure) > 1e-5:
                rgb = rgb * float(2.0 ** exposure)
            lift = np.array(cfg.lift, dtype=np.float32)[None, None, :]
            gamma = np.maximum(np.array(cfg.gamma, dtype=np.float32)[None, None, :], 0.1)
            gain = np.array(cfg.gain, dtype=np.float32)[None, None, :]
            rgb = np.maximum(rgb * gain + lift, 0.0)
            if np.any(np.abs(gamma - 1.0) > 1e-4):
                rgb = np.power(np.clip(rgb, 0.0, 4.0), 1.0 / gamma)
            tm = cfg.tone_mapper.lower()
            if tm == "agx":
                lin = np.power(np.clip(rgb, 0.0, 4.0), 2.2)
                mapped = tone_map_agx(lin * 1.15)
                rgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
            elif tm == "aces":
                lin = np.power(np.clip(rgb, 0.0, 4.0), 2.2)
                mapped = tone_map_aces(lin * 1.18)
                rgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
            elif tm == "reinhard":
                lin = np.power(np.clip(rgb, 0.0, 4.0), 2.2)
                mapped = tone_map_reinhard(lin * 1.35)
                rgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
            else:
                rgb = np.clip(rgb, 0.0, 1.0)
            if abs(contrast - 1.0) > 1e-4:
                rgb = np.clip((rgb - 0.5) * float(contrast) + 0.5, 0.0, 1.0)

        # Saturation around mid-gray luma
        if abs(saturation - 1.0) > 1e-4:
            luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])[:, :, None]
            rgb = np.clip(luma + (rgb - luma) * float(saturation), 0.0, 1.0)

        # Optional .cube 3D LUT
        if self.lut is not None:
            rgb = self.lut.apply(rgb, strength=cfg.lut_strength)

        # Optical halation
        if halation_str > 1e-5:
            rgb = apply_halation(
                rgb,
                strength=halation_str,
                threshold=cfg.halation_threshold,
                radius=cfg.halation_radius,
            )

        # Organic film grain
        if cfg.grain_strength > 1e-5:
            rgb = apply_film_grain(
                rgb,
                strength=cfg.grain_strength,
                frame_index=frame_index,
                grain_size=cfg.grain_size,
            )

        out_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        return out_u8[:, :, ::-1].copy()
