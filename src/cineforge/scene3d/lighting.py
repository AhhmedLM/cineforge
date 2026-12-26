"""3D Cinematic Lighting Engine: Kelvin blackbody colors, Key/Fill/Rim/Point/Spot, flicker, shadows, god-rays."""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..core.types import LightSpec


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """
    Convert blackbody color temperature in Kelvin (1000K-15000K) to normalized RGB (0..1).
    Examples: 1900K candle/firelight, 3200K tungsten, 5600K daylight, 8500K cool moonlight.
    """
    temp = float(np.clip(kelvin, 1000.0, 15000.0)) / 100.0
    if temp <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(max(1.0, temp)) - 161.1195681661
        if temp <= 19.0:
            b = 0.0
        else:
            b = 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        b = 255.0
    return (
        float(np.clip(r, 0.0, 255.0) / 255.0),
        float(np.clip(g, 0.0, 255.0) / 255.0),
        float(np.clip(b, 0.0, 255.0) / 255.0),
    )


def _light_color_bgr(light: LightSpec) -> np.ndarray:
    if light.color_rgb is not None:
        r, g, b = light.color_rgb
    elif light.color_kelvin is not None:
        r, g, b = kelvin_to_rgb(light.color_kelvin)
    else:
        r, g, b = (1.0, 1.0, 1.0)
    return np.array([b, g, r], dtype=np.float32)


def flicker_factor(t: float, amp: float, hz: float = 6.5, seed: int = 42) -> float:
    """Deterministic organic multi-octave flame/lantern flicker multiplier around 1.0."""
    if amp <= 1e-6:
        return 1.0
    p1 = (seed * 1.6180339) % (2.0 * math.pi)
    p2 = (seed * 2.7182818) % (2.0 * math.pi)
    p3 = (seed * 3.1415926) % (2.0 * math.pi)
    wave = (
        0.52 * math.sin(2.0 * math.pi * hz * 0.55 * t + p1)
        + 0.31 * math.sin(2.0 * math.pi * hz * 1.13 * t + p2)
        + 0.17 * math.sin(2.0 * math.pi * hz * 2.27 * t + p3)
    )
    return float(max(0.15, 1.0 + amp * wave))


def compute_linework_mask(bgr: np.ndarray) -> np.ndarray:
    """
    Detect crisp dark hand-drawn ink outlines [0..1] (1 = ink line, 0 = painted interior)
    so 3D rim lighting and additive shading never wash out 2D drawn linework.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    dark = np.clip((0.26 - gray) / 0.18, 0.0, 1.0)
    # Local dark valley detection (ink strokes darker than immediate neighborhood)
    local_mean = cv2.GaussianBlur(gray, (0, 0), 3.0)
    valley = np.clip((local_mean - gray - 0.06) / 0.14, 0.0, 1.0)
    return np.clip(np.maximum(dark * 0.85, valley * 0.90), 0.0, 1.0)


def relight_layer(
    bgr: np.ndarray,
    normals: np.ndarray,
    depth: np.ndarray,
    lights: list[LightSpec],
    t: float = 0.0,
    alpha: np.ndarray | None = None,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Apply physically inspired 3D multi-light shading to a 2D painterly layer (BGR uint8)
    using its view-space normal map [H,W,3] and depth map [H,W].

    Preserves hand-drawn ink outlines and restricts computation to tight alpha ROI when alpha is given.
    """
    if not lights or strength <= 1e-5:
        return bgr.copy()

    full_h, full_w = bgr.shape[:2]
    x0, y0, x1, y1 = 0, 0, full_w, full_h
    if alpha is not None:
        a_u8 = alpha if alpha.dtype == np.uint8 else np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        nz = cv2.findNonZero(a_u8)
        if nz is None:
            return bgr.copy()
        bx, by, bw, bh = cv2.boundingRect(nz)
        x0 = max(0, bx - 6)
        y0 = max(0, by - 6)
        x1 = min(full_w, bx + bw + 6)
        y1 = min(full_h, by + bh + 6)

    sub_bgr = bgr[y0:y1, x0:x1]
    sub_n = normals[y0:y1, x0:x1]
    sub_d = depth[y0:y1, x0:x1]
    h, w = sub_bgr.shape[:2]

    albedo = sub_bgr.astype(np.float32) * (1.0 / 255.0)
    nx, ny, nz_n = sub_n[:, :, 0], sub_n[:, :, 1], sub_n[:, :, 2]

    # Normalized full-frame screen coordinates inside the ROI
    xs = (np.arange(x0, x1, dtype=np.float32) / max(1.0, float(full_w - 1)))[None, :]
    ys = (np.arange(y0, y1, dtype=np.float32) / max(1.0, float(full_h - 1)))[:, None]
    aspect = float(full_w) / max(1.0, float(full_h))

    linework = compute_linework_mask(sub_bgr)[:, :, None]
    if alpha is not None:
        sub_a = alpha[y0:y1, x0:x1]
        a_f = sub_a.astype(np.float32) * (1.0 / 255.0) if sub_a.dtype == np.uint8 else sub_a.astype(np.float32)
        eroded = cv2.erode(a_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        edge_band = np.clip(a_f - cv2.GaussianBlur(eroded, (0, 0), 3.5), 0.0, 1.0)
    else:
        edge_band = np.zeros((h, w), dtype=np.float32)

    diffuse_accum = np.zeros((h, w, 3), dtype=np.float32)
    rim_accum = np.zeros((h, w, 3), dtype=np.float32)
    has_ambient = False

    for light in lights:
        col = _light_color_bgr(light)
        inten = float(light.intensity) * flicker_factor(t, light.flicker_amp, light.flicker_hz, light.flicker_seed)
        kind = light.kind.lower()

        if kind == "ambient":
            has_ambient = True
            hemi = 0.80 + 0.20 * np.clip(ny * 0.5 + 0.5, 0.0, 1.0)
            diffuse_accum += hemi[:, :, None] * (col * inten)[None, None, :]

        elif kind == "directional":
            ld = np.array(light.direction, dtype=np.float32)
            ld /= max(1e-6, float(np.linalg.norm(ld)))
            ndotl = nx * ld[0] + ny * ld[1] + nz_n * ld[2]
            wrap = np.clip((ndotl + 0.28) * (1.0 / 1.28), 0.0, 1.0)
            diffuse_accum += wrap[:, :, None] * (col * inten)[None, None, :]

        elif kind == "point":
            lx, ly, lz = [float(v) for v in light.position]
            vx = (lx - xs) * aspect
            vy = -(ly - ys)
            vz = lz - (sub_d * 0.45)
            dist2 = vx * vx + vy * vy + vz * vz + 1e-6
            inv_dist = 1.0 / np.sqrt(dist2)
            ndotl = (nx * vx + ny * vy + nz_n * vz) * inv_dist
            wrap = np.clip((ndotl + 0.25) * (1.0 / 1.25), 0.0, 1.0)
            inv_r2 = 1.0 / (max(0.08, float(light.radius)) ** 2)
            atten = 1.0 / (1.0 + dist2 * inv_r2)
            diffuse_accum += (wrap * atten)[:, :, None] * (col * inten)[None, None, :]

        elif kind == "spot":
            lx, ly, lz = [float(v) for v in light.position]
            tx, ty, tz = [float(v) for v in light.target]
            vx = (lx - xs) * aspect
            vy = -(ly - ys)
            vz = lz - (sub_d * 0.45)
            dist2 = vx * vx + vy * vy + vz * vz + 1e-6
            inv_dist = 1.0 / np.sqrt(dist2)
            dx_l, dy_l, dz_l = vx * inv_dist, vy * inv_dist, vz * inv_dist

            sdir = np.array([(tx - lx) * aspect, -(ty - ly), tz - lz], dtype=np.float32)
            sdir /= max(1e-6, float(np.linalg.norm(sdir)))
            cos_ang = -(dx_l * sdir[0] + dy_l * sdir[1] + dz_l * sdir[2])
            c_in = math.cos(math.radians(light.inner_cone_deg))
            c_out = math.cos(math.radians(max(light.inner_cone_deg + 1.0, light.outer_cone_deg)))
            cone = np.clip((cos_ang - c_out) / max(1e-5, c_in - c_out), 0.0, 1.0)
            cone = cone * cone * (3.0 - 2.0 * cone)

            ndotl = nx * dx_l + ny * dy_l + nz_n * dz_l
            wrap = np.clip((ndotl + 0.22) * (1.0 / 1.22), 0.0, 1.0)
            inv_r2 = 1.0 / (max(0.10, float(light.radius)) ** 2)
            atten = 1.0 / (1.0 + dist2 * inv_r2)
            diffuse_accum += (wrap * atten * cone)[:, :, None] * (col * inten)[None, None, :]

        elif kind == "rim":
            ld = np.array(light.direction, dtype=np.float32)
            ld /= max(1e-6, float(np.linalg.norm(ld)))
            # Fast quadratic/cubic fresnel approximation when rim_power ~ 2..3
            one_minus_nz = np.clip(1.0 - np.clip(nz_n, 0.0, 1.0), 0.0, 1.0)
            fresnel = np.power(one_minus_nz, float(light.rim_power))
            side_gate = np.clip(nx * ld[0] + ny * ld[1] + 0.35, 0.0, 1.0)
            rim_val = np.clip(fresnel * side_gate * 1.15 + edge_band * side_gate * 0.55, 0.0, 1.0)
            rim_layer = rim_val[:, :, None] * (col * inten)[None, None, :]
            if light.rim_preserve_lines:
                rim_layer *= (1.0 - linework * 0.85)
            rim_accum += rim_layer

    if not has_ambient:
        diffuse_accum += 0.24

    lit = albedo * diffuse_accum + rim_accum * (0.45 + 0.55 * albedo)
    lit = lit * (1.0 - linework * 0.25) + albedo * (linework * 0.25)

    s = float(np.clip(strength, 0.0, 1.0))
    res_roi = np.clip((albedo * (1.0 - s) + lit * s) * 255.0, 0, 255).astype(np.uint8)
    if x0 == 0 and y0 == 0 and x1 == full_w and y1 == full_h:
        return res_roi
    out = bgr.copy()
    out[y0:y1, x0:x1] = res_roi
    return out


def render_cast_shadows(
    bg_bgr: np.ndarray,
    foreground_alphas: list[np.ndarray],
    lights: list[LightSpec],
    t: float = 0.0,
) -> np.ndarray:
    """
    Project soft directional/point cast shadows from foreground character silhouettes onto
    the background ground plane anchored at each character's bottom-most foot pixel.
    Uses quarter-resolution Gaussian feathering for 16x speed at 1080p with identical softness.
    """
    shadow_lights = [lt for lt in lights if lt.cast_shadow and lt.kind.lower() in {"directional", "point", "spot"}]
    if not shadow_lights or not foreground_alphas:
        return bg_bgr

    h, w = bg_bgr.shape[:2]
    scale = 0.25 if max(h, w) >= 960 else 0.5
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    total_shadow_s = np.zeros((sh, sw), dtype=np.float32)

    for alpha in foreground_alphas:
        a_u8 = alpha if alpha.dtype == np.uint8 else np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        a_small = cv2.resize(a_u8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        ys, xs = np.nonzero(a_small > 0.25)
        if len(ys) < 4:
            continue
        foot_y = float(np.percentile(ys, 98.5))
        foot_x = float(np.mean(xs[ys >= foot_y - 6.0])) if np.any(ys >= foot_y - 6.0) else float(np.mean(xs))

        for light in shadow_lights:
            if light.kind.lower() == "directional":
                lx, ly = float(light.direction[0]), float(light.direction[1])
            else:
                lx = float(light.position[0]) - (foot_x / max(1.0, float(sw)))
                ly = max(0.15, (foot_y / max(1.0, float(sh))) - float(light.position[1]))

            skew_x = float(np.clip(-lx / max(0.25, abs(ly) + 0.35), -1.8, 1.8))
            scale_y = float(np.clip(0.24 + 0.16 * (1.0 - min(1.0, abs(ly))), 0.16, 0.42))

            m_sh = np.array(
                [
                    [1.0, skew_x, -skew_x * foot_y],
                    [0.0, scale_y, foot_y * (1.0 - scale_y)],
                ],
                dtype=np.float32,
            )
            proj = cv2.warpAffine(a_small, m_sh, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            soft = max(1.0, float(light.shadow_softness) * scale)
            proj = cv2.GaussianBlur(proj, (0, 0), soft)
            flk = flicker_factor(t, light.flicker_amp * 0.4, light.flicker_hz, light.flicker_seed)
            total_shadow_s = np.maximum(total_shadow_s, proj * float(light.shadow_opacity) * flk)

    total_shadow = cv2.resize(total_shadow_s, (w, h), interpolation=cv2.INTER_LINEAR)
    out = bg_bgr.astype(np.float32) * (1.0 - np.clip(total_shadow, 0.0, 0.78)[:, :, None])
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_volumetric_shafts(
    frame_bgr: np.ndarray,
    lights: list[LightSpec],
    t: float = 0.0,
) -> np.ndarray:
    """Add smooth atmospheric volumetric glow / light shafts evaluated at quarter resolution for speed."""
    vol_lights = [lt for lt in lights if lt.volumetric > 1e-4]
    if not vol_lights:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    scale = 0.25 if max(h, w) >= 960 else 0.5
    sh, sw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    xs = np.linspace(0.0, 1.0, sw, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, sh, dtype=np.float32)[:, None]
    aspect = float(w) / max(1.0, float(h))

    accum_s = np.zeros((sh, sw, 3), dtype=np.float32)
    for light in vol_lights:
        col = _light_color_bgr(light)
        flk = flicker_factor(t, light.flicker_amp, light.flicker_hz, light.flicker_seed)
        if light.kind.lower() == "directional":
            lx = 0.5 + float(light.direction[0]) * 0.6
            ly = 0.5 - float(light.direction[1]) * 0.6
        else:
            lx, ly = float(light.position[0]), float(light.position[1])

        dx = (xs - lx) * aspect
        dy = ys - ly
        dist2 = dx * dx + dy * dy
        glow = np.exp(-dist2 / max(0.04, float(light.radius) * 0.35))
        if light.kind.lower() == "spot":
            dist = np.sqrt(dist2) + 1e-5
            tx, ty = float(light.target[0]), float(light.target[1])
            bdir = np.array([(tx - lx) * aspect, ty - ly], dtype=np.float32)
            bdir /= max(1e-6, float(np.linalg.norm(bdir)))
            cos_b = (dx * bdir[0] + dy * bdir[1]) / dist
            beam = np.clip((cos_b - 0.65) / 0.35, 0.0, 1.0) ** 2
            glow = glow * (0.35 + 0.65 * beam)
        accum_s += glow[:, :, None] * (col * float(light.volumetric) * flk * 0.35)[None, None, :]

    accum = cv2.resize(np.clip(accum_s, 0.0, 0.85), (w, h), interpolation=cv2.INTER_LINEAR)
    base = frame_bgr.astype(np.float32) * (1.0 / 255.0)
    out = 1.0 - (1.0 - base) * (1.0 - accum)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)
