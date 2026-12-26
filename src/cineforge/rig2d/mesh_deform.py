"""Smooth 2D Thin-Plate Spline (TPS) cage mesh deformation for isolated RGBA layers."""

from __future__ import annotations

import cv2
import numpy as np


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    """Thin-plate spline radial basis function U(r) = r^2 * log(r) = 0.5 * r^2 * log(r^2)."""
    safe = np.where(r2 > 1e-12, r2, 1.0)
    return np.where(r2 > 1e-12, 0.5 * r2 * np.log(safe), 0.0)


def deform_rgba_mls(
    rgba: np.ndarray,
    src_pts: np.ndarray | list[list[float]],
    dst_pts: np.ndarray | list[list[float]],
    grid_step: int = 16,
    regularization: float = 1e-3,
) -> np.ndarray:
    """
    Deform an isolated BGRA uint8 character/cloth layer smoothly using inverse
    Thin-Plate Spline (TPS) cage deformation evaluated on a coarse grid and bicubic-remapped.

    Guarantees exact zero-drift pinning at stationary anchor points while smoothly
    handling translation, rotation, scaling, and cloth/torso shear without lifting anchors.
    Safe ONLY for isolated RGBA sprites (never pass merged background images).
    """
    p_src = np.asarray(src_pts, dtype=np.float64)
    q_dst = np.asarray(dst_pts, dtype=np.float64)
    if p_src.shape != q_dst.shape or len(p_src) < 3:
        return rgba.copy()
    if float(np.max(np.abs(q_dst - p_src))) < 0.05:
        return rgba.copy()

    h, w = rgba.shape[:2]
    k = len(q_dst)

    # Normalize coordinates to [0, 1] for optimal numerical conditioning
    scale = float(max(w, h))
    qn = q_dst / scale
    pn = p_src / scale
    disp = pn - qn  # inverse displacement: at destination qn, sample source qn + disp = pn

    # Build TPS linear system: [[K + lam*I, P], [P^T, 0]] [W; A] = [disp; 0]
    diff_qq = qn[:, None, :] - qn[None, :, :]
    r2_qq = np.sum(diff_qq * diff_qq, axis=-1)
    k_mat = _tps_kernel(r2_qq) + np.eye(k, dtype=np.float64) * float(regularization)
    p_mat = np.concatenate([np.ones((k, 1), dtype=np.float64), qn], axis=1)  # (K, 3)

    lhs = np.zeros((k + 3, k + 3), dtype=np.float64)
    lhs[:k, :k] = k_mat
    lhs[:k, k:] = p_mat
    lhs[k:, :k] = p_mat.T

    rhs = np.zeros((k + 3, 2), dtype=np.float64)
    rhs[:k, :] = disp

    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)

    weights = sol[:k, :]  # (K, 2)
    affine = sol[k:, :]   # (3, 2)

    nz = cv2.findNonZero(rgba[:, :, 3])
    if nz is None:
        return rgba.copy()
    bx, by, bw, bh = cv2.boundingRect(nz)
    max_disp = int(np.ceil(float(np.max(np.abs(q_dst - p_src))))) + 8
    rx0 = max(0, bx - max_disp)
    ry0 = max(0, by - max_disp)
    rx1 = min(w, bx + bw + max_disp)
    ry1 = min(h, by + bh + max_disp)
    rw, rh = rx1 - rx0, ry1 - ry0

    step = max(4, int(grid_step))
    gh = max(4, (rh + step - 1) // step + 1)
    gw = max(4, (rw + step - 1) // step + 1)

    # Match cv2.resize pixel-center convention within the ROI so upsampling has zero edge shrinkage
    gx = rx0 + (np.arange(gw, dtype=np.float64) + 0.5) * (float(rw) / float(gw)) - 0.5
    gy = ry0 + (np.arange(gh, dtype=np.float64) + 0.5) * (float(rh) / float(gh)) - 0.5
    vx, vy = np.meshgrid(gx, gy)
    v_norm = np.stack([vx, vy], axis=-1).reshape(-1, 2) / scale  # (M, 2)

    diff_vq = v_norm[:, None, :] - qn[None, :, :]
    r2_vq = np.sum(diff_vq * diff_vq, axis=-1)
    u_vq = _tps_kernel(r2_vq)  # (M, K)

    v_poly = np.concatenate([np.ones((len(v_norm), 1), dtype=np.float64), v_norm], axis=1)
    d_grid = (u_vq @ weights + v_poly @ affine) * scale  # (M, 2) displacement in pixels

    dx_c = d_grid[:, 0].reshape(gh, gw).astype(np.float32)
    dy_c = d_grid[:, 1].reshape(gh, gw).astype(np.float32)

    dx_full = cv2.resize(dx_c, (rw, rh), interpolation=cv2.INTER_CUBIC)
    dy_full = cv2.resize(dy_c, (rw, rh), interpolation=cv2.INTER_CUBIC)

    yy_f, xx_f = np.mgrid[0:rh, 0:rw].astype(np.float32)
    map_x = (xx_f + dx_full).astype(np.float32)
    map_y = (yy_f + dy_full).astype(np.float32)

    # Premultiply RGBA strictly inside the ROI
    f = rgba[ry0:ry1, rx0:rx1].astype(np.float32)
    a = f[:, :, 3:4] * (1.0 / 255.0)
    premul = np.empty_like(f)
    premul[:, :, :3] = f[:, :, :3] * a
    premul[:, :, 3:4] = f[:, :, 3:4]

    warped = cv2.remap(
        premul,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
    wa_norm = np.maximum(wa * (1.0 / 255.0), 1e-5)
    roi_out = np.empty((rh, rw, 4), dtype=np.uint8)
    roi_out[:, :, :3] = np.clip(warped[:, :, :3] / wa_norm, 0.0, 255.0).astype(np.uint8)
    roi_out[:, :, 3:4] = wa.astype(np.uint8)
    roi_out[roi_out[:, :, 3] == 0, :3] = 0

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[ry0:ry1, rx0:rx1] = roi_out
    return out


def apply_sway_deform(
    rgba: np.ndarray,
    sway_x_px: float,
    sway_y_px: float = 0.0,
    anchor_y: float | None = None,
    grid_step: int = 20,
) -> np.ndarray:
    """
    Apply an organic anchored 3x3 cage bend (e.g. cloak sway, breathing torso flex, hair billow)
    while keeping pixels at/below anchor_y locked firmly in place.
    """
    if abs(sway_x_px) < 0.08 and abs(sway_y_px) < 0.08:
        return rgba
    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha > 20)
    if len(xs) < 16:
        return rgba

    x0, x1 = float(np.min(xs)), float(np.max(xs))
    y0, y1 = float(np.min(ys)), float(np.max(ys))
    ay = float(anchor_y) if anchor_y is not None else y1
    ym = 0.5 * (y0 + ay)
    xm = 0.5 * (x0 + x1)

    src_pts = [
        [x0, y0], [xm, y0], [x1, y0],
        [x0, ym], [xm, ym], [x1, ym],
        [x0, ay], [xm, ay], [x1, ay],
    ]
    dst_pts = [
        [x0 + sway_x_px, y0 + sway_y_px],
        [xm + sway_x_px, y0 + sway_y_px],
        [x1 + sway_x_px, y0 + sway_y_px],
        [x0 + sway_x_px * 0.45, ym + sway_y_px * 0.45],
        [xm + sway_x_px * 0.45, ym + sway_y_px * 0.45],
        [x1 + sway_x_px * 0.45, ym + sway_y_px * 0.45],
        [x0, ay], [xm, ay], [x1, ay],
    ]
    return deform_rgba_mls(rgba, src_pts, dst_pts, grid_step=grid_step)
