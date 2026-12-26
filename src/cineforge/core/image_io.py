"""Validated image I/O, subpixel ECC alignment, masks, and ROI-accelerated alpha compositing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .types import AssetError, ValidationError


@dataclass
class AlignmentResult:
    """Result of subpixel ECC alignment with quantitative drift metrics."""

    image: np.ndarray
    dx: float
    dy: float
    correlation: float
    converged: bool


def load_bgr(path: str | Path, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a 3-channel uint8 BGR image with strict existence and channel validation."""
    p = Path(path)
    if not p.exists():
        raise AssetError(f"Image file not found: {p}")
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise AssetError(f"Failed to decode image as BGR: {p}")
    if expected_size is not None:
        ew, eh = expected_size
        if img.shape[1] != ew or img.shape[0] != eh:
            img = cv2.resize(img, (ew, eh), interpolation=cv2.INTER_CUBIC)
    return img


def load_rgba(path: str | Path, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a 4-channel uint8 BGRA image (OpenCV channel order) with alpha validation."""
    p = Path(path)
    if not p.exists():
        raise AssetError(f"RGBA image file not found: {p}")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise AssetError(f"Failed to decode RGBA image: {p}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    elif img.shape[2] != 4:
        raise AssetError(f"Unsupported channel count {img.shape[2]} for {p}")
    if expected_size is not None:
        ew, eh = expected_size
        if img.shape[1] != ew or img.shape[0] != eh:
            img = cv2.resize(img, (ew, eh), interpolation=cv2.INTER_CUBIC)
    return img


def load_grayscale(path: str | Path, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Load a normalized float32 [0, 1] single-channel map (e.g., depth map)."""
    p = Path(path)
    if not p.exists():
        raise AssetError(f"Map file not found: {p}")
    img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise AssetError(f"Failed to decode grayscale map: {p}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        arr = img.astype(np.float32) / 65535.0
    else:
        arr = img.astype(np.float32) / 255.0
    if expected_size is not None:
        ew, eh = expected_size
        if arr.shape[1] != ew or arr.shape[0] != eh:
            arr = cv2.resize(arr, (ew, eh), interpolation=cv2.INTER_LINEAR)
    return np.clip(arr, 0.0, 1.0)


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Save a BGR or BGRA uint8 image, creating parent directories automatically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(p), image)
    if not ok:
        raise AssetError(f"Failed to write image: {p}")
    return p


def make_soft_ellipse_mask(
    h: int,
    w: int,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    feather: float = 8.0,
) -> np.ndarray:
    """Create a smooth float32 [0, 1] elliptical mask."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / max(1.0, float(rx))) ** 2 + ((yy - cy) / max(1.0, float(ry))) ** 2)
    mask = np.clip((1.0 - dist) * (max(1.0, float(rx)) / max(1.0, float(feather))) + 0.5, 0.0, 1.0)
    sigma = max(0.1, float(feather) * 0.4)
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def poly_mask(
    h: int,
    w: int,
    pts: list[list[float]] | np.ndarray,
    blur_k: int = 7,
    sigma: float = 2.0,
) -> np.ndarray:
    """Create a softly feathered polygon mask in float32 [0, 1]."""
    if len(pts) < 3:
        raise ValidationError(f"Polygon mask needs at least 3 vertices, got {len(pts)}")
    m = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 1.0)
    if blur_k > 1:
        k = blur_k if blur_k % 2 == 1 else blur_k + 1
        m = cv2.GaussianBlur(m, (k, k), sigma)
    return m


def ecc_align(
    base_bgr: np.ndarray,
    var_bgr: np.ndarray,
    align_box: tuple[int, int, int, int] | list[int],
    max_iterations: int = 80,
    eps: float = 1e-5,
) -> AlignmentResult:
    """Subpixel-align variant scene to master scene using ECC on the upper face box (x, y, w, h)."""
    h, w = base_bgr.shape[:2]
    ax, ay, aw, ah = [int(round(v)) for v in align_box]
    ax = max(0, min(w - 2, ax))
    ay = max(0, min(h - 2, ay))
    aw = max(2, min(w - ax, aw))
    ah = max(2, min(h - ay, ah))

    gb = cv2.cvtColor(base_bgr[ay : ay + ah, ax : ax + aw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gv = cv2.cvtColor(var_bgr[ay : ay + ah, ax : ax + aw], cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            gb,
            gv,
            warp,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iterations, eps),
        )
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        m_mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
        aligned = cv2.warpAffine(
            var_bgr,
            m_mat,
            (var_bgr.shape[1], var_bgr.shape[0]),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return AlignmentResult(image=aligned, dx=dx, dy=dy, correlation=float(cc), converged=True)
    except cv2.error:
        return AlignmentResult(image=var_bgr.copy(), dx=0.0, dy=0.0, correlation=0.0, converged=False)


def _alpha_bbox(alpha: np.ndarray, pad: int = 0) -> tuple[int, int, int, int] | None:
    """Return tight (x0, y0, x1, y1) bounding box of non-zero alpha pixels, or None if empty."""
    nz = cv2.findNonZero(alpha)
    if nz is None:
        return None
    x, y, bw, bh = cv2.boundingRect(nz)
    h, w = alpha.shape[:2]
    return (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))


def transform_rgba(
    rgba: np.ndarray,
    pivot: tuple[float, float],
    angle_deg: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
) -> np.ndarray:
    """Affine-transform an RGBA image around a pixel pivot on its tight ROI using premultiplied alpha."""
    if (
        abs(angle_deg) < 1e-4
        and abs(tx) < 1e-3
        and abs(ty) < 1e-3
        and abs(sx - 1.0) < 1e-4
        and abs(sy - 1.0) < 1e-4
    ):
        return rgba.copy()

    h, w = rgba.shape[:2]
    src_box = _alpha_bbox(rgba[:, :, 3], pad=2)
    if src_box is None:
        return np.zeros_like(rgba)

    sx0, sy0, sx1, sy1 = src_box
    px, py = float(pivot[0]), float(pivot[1])
    ang = math.radians(-angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    m_mat = np.array(
        [
            [ca * sx, -sa * sy, px - ca * sx * px + sa * sy * py + tx],
            [sa * sx, ca * sy, py - sa * sx * px - ca * sy * py + ty],
        ],
        dtype=np.float32,
    )

    corners = np.array(
        [[sx0, sy0, 1.0], [sx1, sy0, 1.0], [sx1, sy1, 1.0], [sx0, sy1, 1.0]],
        dtype=np.float32,
    )
    dst_c = corners @ m_mat.T
    dx0 = max(0, int(math.floor(float(np.min(dst_c[:, 0])))) - 3)
    dy0 = max(0, int(math.floor(float(np.min(dst_c[:, 1])))) - 3)
    dx1 = min(w, int(math.ceil(float(np.max(dst_c[:, 0])))) + 3)
    dy1 = min(h, int(math.ceil(float(np.max(dst_c[:, 1])))) + 3)
    if dx1 <= dx0 or dy1 <= dy0:
        return np.zeros_like(rgba)

    sub = rgba[sy0:sy1, sx0:sx1].astype(np.float32)
    a = sub[:, :, 3:4] * (1.0 / 255.0)
    premul = np.empty_like(sub)
    premul[:, :, :3] = sub[:, :, :3] * a
    premul[:, :, 3:4] = sub[:, :, 3:4]

    m_roi = m_mat.copy()
    m_roi[0, 2] = m_mat[0, 0] * sx0 + m_mat[0, 1] * sy0 + m_mat[0, 2] - dx0
    m_roi[1, 2] = m_mat[1, 0] * sx0 + m_mat[1, 1] * sy0 + m_mat[1, 2] - dy0

    warped = cv2.warpAffine(
        premul,
        m_roi,
        (dx1 - dx0, dy1 - dy0),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
    wa_norm = np.maximum(wa * (1.0 / 255.0), 1e-5)
    roi_out = np.empty((dy1 - dy0, dx1 - dx0, 4), dtype=np.uint8)
    roi_out[:, :, :3] = np.clip(warped[:, :, :3] / wa_norm, 0, 255).astype(np.uint8)
    roi_out[:, :, 3:4] = wa.astype(np.uint8)
    roi_out[roi_out[:, :, 3] == 0, :3] = 0

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[dy0:dy1, dx0:dx1] = roi_out
    return out


def over_rgba(dst_rgba: np.ndarray, src_rgba: np.ndarray) -> np.ndarray:
    """Porter-Duff source-over compositing restricted to src_rgba's tight non-zero alpha ROI."""
    box = _alpha_bbox(src_rgba[:, :, 3], pad=0)
    if box is None:
        return dst_rgba.copy()
    x0, y0, x1, y1 = box
    out = dst_rgba.copy()

    src_sub = src_rgba[y0:y1, x0:x1]
    dst_sub = dst_rgba[y0:y1, x0:x1]
    a = src_sub[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    da = dst_sub[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    inv_a = 1.0 - a
    out_a = a + da * inv_a
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (
        src_sub[:, :, :3].astype(np.float32) * a
        + dst_sub[:, :, :3].astype(np.float32) * da * inv_a
    ) / safe_a
    sub_out = np.empty_like(src_sub)
    sub_out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    sub_out[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1] = sub_out
    return out


def composite_over_bgr(bg_bgr: np.ndarray, fg_rgba: np.ndarray, opacity: float = 1.0) -> np.ndarray:
    """Composite a uint8 BGRA foreground over a uint8 BGR background restricted to tight alpha ROI."""
    box = _alpha_bbox(fg_rgba[:, :, 3], pad=0)
    if box is None or opacity <= 1e-5:
        return bg_bgr.copy()
    x0, y0, x1, y1 = box
    out = bg_bgr.copy()
    fg_sub = fg_rgba[y0:y1, x0:x1]
    bg_sub = bg_bgr[y0:y1, x0:x1]
    a = (fg_sub[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)) * float(np.clip(opacity, 0.0, 1.0))
    blended = fg_sub[:, :, :3].astype(np.float32) * a + bg_sub.astype(np.float32) * (1.0 - a)
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def preserve_contact_shadow(
    bg_clean: np.ndarray,
    master: np.ndarray | None,
    shadow_ellipse: list[float] | tuple[float, float, float, float] | None,
    strength: float = 0.85,
) -> np.ndarray:
    """Preserve artist-painted contact shadows from the master plate under feet/props."""
    if master is None or not shadow_ellipse:
        return bg_clean.copy()
    h, w = bg_clean.shape[:2]
    cx, cy, rx, ry = [float(v) for v in shadow_ellipse]
    zone = make_soft_ellipse_mask(h, w, cx, cy, rx, ry, feather=18.0)[:, :, None] * float(strength)
    bg_f = bg_clean.astype(np.float32)
    m_f = master.astype(np.float32)
    out = bg_f * (1.0 - zone) + np.minimum(bg_f, m_f) * zone
    return np.clip(out, 0, 255).astype(np.uint8)
