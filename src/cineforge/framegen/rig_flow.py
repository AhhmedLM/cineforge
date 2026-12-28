"""Pure-algorithmic Rig-Guided TPS + Residual DIS Optical Flow Frame Generator (Zero AI models)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import FrameGenConfig

# 20 primary anatomical joints exported in pose_map.json for skeleton-guided inbetweening
FRAMEGEN_JOINTS: tuple[str, ...] = (
    "pelvis",
    "spine_lower",
    "chest",
    "neck",
    "head",
    "head_top",
    "l_shoulder",
    "l_elbow",
    "l_wrist",
    "l_hand",
    "r_shoulder",
    "r_elbow",
    "r_wrist",
    "r_hand",
    "l_hip",
    "l_knee",
    "l_ankle",
    "l_foot",
    "r_hip",
    "r_knee",
    "r_ankle",
    "r_foot",
)

# Topological parent chains for arc-preserving 2D bone interpolation when target joints are omitted
_BONE_CHAINS: tuple[tuple[str, str], ...] = (
    ("pelvis", "spine_lower"),
    ("spine_lower", "chest"),
    ("chest", "neck"),
    ("neck", "head"),
    ("head", "head_top"),
    ("chest", "l_shoulder"),
    ("l_shoulder", "l_elbow"),
    ("l_elbow", "l_wrist"),
    ("l_wrist", "l_hand"),
    ("chest", "r_shoulder"),
    ("r_shoulder", "r_elbow"),
    ("r_elbow", "r_wrist"),
    ("r_wrist", "r_hand"),
    ("pelvis", "l_hip"),
    ("l_hip", "l_knee"),
    ("l_knee", "l_ankle"),
    ("l_ankle", "l_foot"),
    ("pelvis", "r_hip"),
    ("r_hip", "r_knee"),
    ("r_knee", "r_ankle"),
    ("r_ankle", "r_foot"),
)


@dataclass
class InterpolatedLayerResult:
    """Result of algorithmic RGBA + Depth/Normal inbetween synthesis."""

    rgba: np.ndarray
    depth_map: np.ndarray | None
    normal_map: np.ndarray | None
    t: float
    used_skeleton_warp: bool
    used_optical_flow: bool
    mean_flow_px: float
    occlusion_ratio: float
    snapped: bool = False
    warped_iou: float = 1.0


def _tps_kernel(r2: np.ndarray) -> np.ndarray:
    safe = np.where(r2 > 1e-12, r2, 1.0)
    return np.where(r2 > 1e-12, 0.5 * r2 * np.log(safe), 0.0)


def interpolate_joints_2d(
    joints_a: dict[str, list[float] | tuple[float, float]],
    joints_b: dict[str, list[float] | tuple[float, float]],
    t: float,
) -> dict[str, list[float]]:
    """
    Arc-preserving hierarchical 2D bone interpolation between two joint dictionaries.
    Preserves rigid bone lengths during fast limb swings (avoids linear chord shrinkage).
    """
    t = float(np.clip(t, 0.0, 1.0))
    common = [k for k in joints_a if k in joints_b]
    if not common:
        return {}

    out: dict[str, np.ndarray] = {}

    def _pt(d: dict[str, Any], k: str) -> np.ndarray:
        return np.array([float(d[k][0]), float(d[k][1])], dtype=np.float64)

    # Interpolate root linearly
    if "pelvis" in joints_a and "pelvis" in joints_b:
        out["pelvis"] = (1.0 - t) * _pt(joints_a, "pelvis") + t * _pt(joints_b, "pelvis")

    # Traverse bone chains in polar (angle + length) coordinates
    for parent, child in _BONE_CHAINS:
        if child not in joints_a or child not in joints_b:
            continue
        if parent in out and parent in joints_a and parent in joints_b:
            va = _pt(joints_a, child) - _pt(joints_a, parent)
            vb = _pt(joints_b, child) - _pt(joints_b, parent)
            la = float(np.linalg.norm(va))
            lb = float(np.linalg.norm(vb))
            if la > 2.5 and lb > 2.5:
                ang_a = math.atan2(float(va[1]), float(va[0]))
                ang_b = math.atan2(float(vb[1]), float(vb[0]))
                dang = ((ang_b - ang_a + math.pi) % (2.0 * math.pi)) - math.pi
                if abs(dang) < 0.85 * math.pi:
                    lt = (1.0 - t) * la + t * lb
                    ang_t = ang_a + t * dang
                    out[child] = out[parent] + np.array([lt * math.cos(ang_t), lt * math.sin(ang_t)], dtype=np.float64)
                    continue
        out[child] = (1.0 - t) * _pt(joints_a, child) + t * _pt(joints_b, child)

    # Any remaining unmatched joints fall back to linear interpolation
    for k in common:
        if k not in out:
            out[k] = (1.0 - t) * _pt(joints_a, k) + t * _pt(joints_b, k)

    return {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in out.items()}


def _filter_control_pairs(
    src_dict: dict[str, Any],
    dst_dict: dict[str, Any],
    roi_x0: int,
    roi_y0: int,
    rw: int,
    rh: int,
    min_dist_px: float = 4.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract well-conditioned, non-duplicate (src, dst) joint pairs in ROI-local pixel coordinates."""
    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []

    keys = [k for k in FRAMEGEN_JOINTS if k in src_dict and k in dst_dict]
    for k in src_dict:
        if k in dst_dict and k not in keys:
            keys.append(k)

    for k in keys:
        sp = src_dict[k]
        dp = dst_dict[k]
        if not (isinstance(sp, (list, tuple)) and isinstance(dp, (list, tuple)) and len(sp) >= 2 and len(dp) >= 2):
            continue
        sx, sy = float(sp[0]) - roi_x0, float(sp[1]) - roi_y0
        dx, dy = float(dp[0]) - roi_x0, float(dp[1]) - roi_y0
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(dx) and math.isfinite(dy)):
            continue
        # Reject wild off-canvas projections
        if sx < -rw or sx > 2 * rw or sy < -rh or sy > 2 * rh:
            continue
        if dx < -rw or dx > 2 * rw or dy < -rh or dy > 2 * rh:
            continue
        # Enforce minimum spacing in destination space so TPS system is well-conditioned
        too_close = False
        for ex, ey in dst_pts:
            if math.hypot(dx - ex, dy - ey) < min_dist_px:
                too_close = True
                break
        if too_close:
            continue
        src_pts.append([sx, sy])
        dst_pts.append([dx, dy])

    if not src_pts:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    return np.asarray(src_pts, dtype=np.float64), np.asarray(dst_pts, dtype=np.float64)


def compute_tps_displacement_field(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    roi_h: int,
    roi_w: int,
    grid_step: int = 16,
    regularization: float = 2e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute inverse Thin-Plate Spline (TPS) dense displacement field `(disp_x, disp_y)` over an ROI:
    sampling `src` at `(x + disp_x[y, x], y + disp_y[y, x])` moves `src_pts` onto `dst_pts`.
    """
    if len(src_pts) < 3 or len(dst_pts) != len(src_pts):
        z = np.zeros((roi_h, roi_w), dtype=np.float32)
        return z, z.copy()

    max_delta = float(np.max(np.abs(dst_pts - src_pts)))
    if max_delta < 0.25:
        z = np.zeros((roi_h, roi_w), dtype=np.float32)
        return z, z.copy()

    k = len(dst_pts)
    scale = float(max(roi_w, roi_h, 16))
    qn = dst_pts / scale
    pn = src_pts / scale
    disp = pn - qn  # inverse displacement at destination qn -> sample pn

    diff_qq = qn[:, None, :] - qn[None, :, :]
    r2_qq = np.sum(diff_qq * diff_qq, axis=-1)
    k_mat = _tps_kernel(r2_qq) + np.eye(k, dtype=np.float64) * float(regularization)
    p_mat = np.concatenate([np.ones((k, 1), dtype=np.float64), qn], axis=1)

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

    weights = sol[:k, :]
    affine = sol[k:, :]

    step = max(4, int(grid_step))
    gh = max(4, (roi_h + step - 1) // step + 1)
    gw = max(4, (roi_w + step - 1) // step + 1)

    gx = (np.arange(gw, dtype=np.float64) + 0.5) * (float(roi_w) / float(gw)) - 0.5
    gy = (np.arange(gh, dtype=np.float64) + 0.5) * (float(roi_h) / float(gh)) - 0.5
    vx, vy = np.meshgrid(gx, gy)
    v_norm = np.stack([vx, vy], axis=-1).reshape(-1, 2) / scale

    diff_vq = v_norm[:, None, :] - qn[None, :, :]
    r2_vq = np.sum(diff_vq * diff_vq, axis=-1)
    u_vq = _tps_kernel(r2_vq)
    v_poly = np.concatenate([np.ones((len(v_norm), 1), dtype=np.float64), v_norm], axis=1)
    d_grid = (u_vq @ weights + v_poly @ affine) * scale

    # Clamp far-field extrapolation smoothly so empty corners never explode numerically
    clamp_lim = max(40.0, max_delta * 2.2)
    dx_c = np.clip(d_grid[:, 0].reshape(gh, gw), -clamp_lim, clamp_lim).astype(np.float32)
    dy_c = np.clip(d_grid[:, 1].reshape(gh, gw), -clamp_lim, clamp_lim).astype(np.float32)

    dx_full = cv2.resize(dx_c, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)
    dy_full = cv2.resize(dy_c, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)
    return dx_full, dy_full


def _make_dis_flow(preset: str) -> Any:
    p = preset.strip().lower()
    if p == "ultrafast":
        code = cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST
    elif p == "medium":
        code = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    else:
        code = cv2.DISOPTICAL_FLOW_PRESET_FAST
    if hasattr(cv2, "DISOpticalFlow") and hasattr(cv2.DISOpticalFlow, "create"):
        dis = cv2.DISOpticalFlow.create(code)
    else:
        dis = cv2.DISOpticalFlow_create(code)
    dis.setUseSpatialPropagation(True)
    return dis


def _rgba_to_flow_gray(rgba: np.ndarray) -> np.ndarray:
    """
    Convert BGRA sprite to uint8 luminance for DIS Optical Flow with silhouette boost so dark
    anime outlines/clothing stay strongly contrasted against transparent background (0).
    """
    luma = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    alpha = rgba[:, :, 3].astype(np.float32) * (1.0 / 255.0)
    boosted = (52.0 + 0.79 * luma) * alpha
    return np.clip(boosted, 0.0, 255.0).astype(np.uint8)


def compute_bidirectional_dis_flow(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    dis_preset: str = "fast",
    flow_scale: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward (A->B) and backward (B->A) dense optical flow using OpenCV DIS."""
    h, w = gray_a.shape[:2]
    sc = float(np.clip(flow_scale, 0.25, 1.0))
    if sc < 0.99 and min(h, w) >= 64:
        sw = max(32, int(round(w * sc)))
        sh = max(32, int(round(h * sc)))
        ga = cv2.resize(gray_a, (sw, sh), interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gray_b, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        ga, gb = gray_a, gray_b

    dis = _make_dis_flow(dis_preset)
    flow_ab_s = dis.calc(ga, gb, None)
    flow_ba_s = dis.calc(gb, ga, None)

    if sw != w or sh != h:
        sx = float(w) / float(sw)
        sy = float(h) / float(sh)
        flow_ab = cv2.resize(flow_ab_s, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_ba = cv2.resize(flow_ba_s, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_ab[:, :, 0] *= sx
        flow_ab[:, :, 1] *= sy
        flow_ba[:, :, 0] *= sx
        flow_ba[:, :, 1] *= sy
        return flow_ab.astype(np.float32), flow_ba.astype(np.float32)

    return flow_ab_s.astype(np.float32), flow_ba_s.astype(np.float32)


def _forward_backward_consistency(
    flow_ab: np.ndarray,
    flow_ba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward-backward flow inconsistency magnitude (px) in A space and B space."""
    h, w = flow_ab.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    ba_at_ab = cv2.remap(
        flow_ba,
        xx + flow_ab[:, :, 0],
        yy + flow_ab[:, :, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    err_a = np.hypot(flow_ab[:, :, 0] + ba_at_ab[:, :, 0], flow_ab[:, :, 1] + ba_at_ab[:, :, 1]).astype(np.float32)

    ab_at_ba = cv2.remap(
        flow_ab,
        xx + flow_ba[:, :, 0],
        yy + flow_ba[:, :, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    err_b = np.hypot(flow_ba[:, :, 0] + ab_at_ba[:, :, 0], flow_ba[:, :, 1] + ab_at_ba[:, :, 1]).astype(np.float32)
    return err_a, err_b


def _splat_flow_to_time(
    flow: np.ndarray,
    dt: float,
    fb_err: np.ndarray,
    fg_weight: np.ndarray | None,
    occ_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized O(N) forward-splat of `flow` from source frame onto intermediate time offset `dt`
    using `np.bincount` weighted by consistency reliability and foreground alpha, with normalized
    Gaussian hole-filling for sub-pixel disocclusion cracks.

    Returns `(flow_at_t, occ_at_t, splat_coverage)`.
    """
    h, w = flow.shape[:2]
    n_px = h * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    tx = np.rint(xx + dt * flow[:, :, 0]).astype(np.int32)
    ty = np.rint(yy + dt * flow[:, :, 1]).astype(np.int32)

    # Consistency reliability: consistent foreground pixels dominate occluded/empty ones
    rel = np.exp(-fb_err / max(0.5, float(occ_sigma))).astype(np.float32)
    if fg_weight is not None:
        w_src = rel * (0.05 + 0.95 * fg_weight)
    else:
        w_src = rel + 1e-3

    valid = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
    flat_idx = (ty[valid] * w + tx[valid]).ravel()
    w_v = w_src[valid].ravel().astype(np.float64)
    fx_v = flow[:, :, 0][valid].ravel().astype(np.float64)
    fy_v = flow[:, :, 1][valid].ravel().astype(np.float64)
    er_v = fb_err[valid].ravel().astype(np.float64)

    acc_w = np.bincount(flat_idx, weights=w_v, minlength=n_px).reshape(h, w).astype(np.float32)
    acc_fx = np.bincount(flat_idx, weights=w_v * fx_v, minlength=n_px).reshape(h, w).astype(np.float32)
    acc_fy = np.bincount(flat_idx, weights=w_v * fy_v, minlength=n_px).reshape(h, w).astype(np.float32)
    acc_er = np.bincount(flat_idx, weights=w_v * er_v, minlength=n_px).reshape(h, w).astype(np.float32)

    hit = acc_w > 1e-4
    fx_out = np.zeros((h, w), dtype=np.float32)
    fy_out = np.zeros((h, w), dtype=np.float32)
    er_out = np.full((h, w), float(occ_sigma) * 2.0, dtype=np.float32)

    fx_out[hit] = acc_fx[hit] / acc_w[hit]
    fy_out[hit] = acc_fy[hit] / acc_w[hit]
    er_out[hit] = acc_er[hit] / acc_w[hit]

    # Normalized multi-scale Gaussian hole-fill for small cracks left by integer forward splatting
    holes = ~hit
    if np.any(holes):
        for ksize in (7, 19):
            if not np.any(holes):
                break
            bw = cv2.GaussianBlur(acc_w, (ksize, ksize), 0)
            fill = holes & (bw > 1e-4)
            if np.any(fill):
                bfx = cv2.GaussianBlur(acc_fx, (ksize, ksize), 0)
                bfy = cv2.GaussianBlur(acc_fy, (ksize, ksize), 0)
                ber = cv2.GaussianBlur(acc_er, (ksize, ksize), 0)
                fx_out[fill] = bfx[fill] / bw[fill]
                fy_out[fill] = bfy[fill] / bw[fill]
                er_out[fill] = ber[fill] / bw[fill]
                holes = holes & (~fill)
        if np.any(holes):
            fx_out[holes] = flow[:, :, 0][holes]
            fy_out[holes] = flow[:, :, 1][holes]
            er_out[holes] = fb_err[holes]

    # Smooth coverage confidence in [0, 1]
    cov = np.clip(cv2.GaussianBlur(hit.astype(np.float32), (5, 5), 0), 0.0, 1.0)
    return np.stack([fx_out, fy_out], axis=-1), er_out, cov


def _remap_rgba_premul(rgba: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
    """Premultiplied BGRA remap preventing dark edge halos on transparent outlines."""
    f = rgba.astype(np.float32)
    a = f[:, :, 3:4] * (1.0 / 255.0)
    premul = np.empty_like(f)
    premul[:, :, :3] = f[:, :, :3] * a
    premul[:, :, 3:4] = f[:, :, 3:4]

    warped = cv2.remap(
        premul,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
    wa_norm = np.maximum(wa * (1.0 / 255.0), 1e-5)
    out = np.empty_like(rgba)
    out[:, :, :3] = np.clip(warped[:, :, :3] / wa_norm, 0.0, 255.0).astype(np.uint8)
    out[:, :, 3:4] = wa.astype(np.uint8)
    out[out[:, :, 3] == 0, :3] = 0
    return out


def _compose_tps_and_lookup(
    tps_dx: np.ndarray,
    tps_dy: np.ndarray,
    lookup_x: np.ndarray,
    lookup_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose TPS displacement + residual optical-flow lookup into ONE crisp remap coordinate pair."""
    sampled_dx = cv2.remap(tps_dx, lookup_x, lookup_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sampled_dy = cv2.remap(tps_dy, lookup_x, lookup_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (lookup_x + sampled_dx).astype(np.float32), (lookup_y + sampled_dy).astype(np.float32)


def _compute_warped_iou(alpha_a: np.ndarray, alpha_b: np.ndarray, thresh: float = 0.25) -> float:
    """Compute foreground silhouette IoU between two warped alpha masks in [0, 1]."""
    ma = alpha_a > float(thresh)
    mb = alpha_b > float(thresh)
    union = int(np.count_nonzero(ma | mb))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(ma & mb))
    return float(inter) / float(union)


def _compute_blend_weights(
    t: float,
    occ_a: np.ndarray,
    occ_b: np.ndarray,
    cov_a: np.ndarray,
    cov_b: np.ndarray,
    alpha_a: np.ndarray,
    alpha_b: np.ndarray,
    occlusion_aware: bool,
    occ_sigma: float,
    *,
    rgb_a: np.ndarray | None = None,
    rgb_b: np.ndarray | None = None,
    blend_mode: str = "anti_ghost",
    anti_ghost_strength: float = 0.85,
    photometric_threshold: float = 28.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute per-pixel blend weights `(w_a, w_b)` with `w_a + w_b == 1` and foreground `occlusion_ratio`:
      - `single_warp`: crisp single-source nearest frame (zero double-exposure possible).
      - `anti_ghost`: local Winner-Takes-All suppression whenever alpha silhouettes, lineart/color
        (`photometric_threshold`), or forward-backward flow disagree — eliminates double hands/limbs!
      - `smooth`: classic occlusion-aware soft cross-blend.
    """
    sig = max(0.5, float(occ_sigma))
    a_has = alpha_a > 0.06
    b_has = alpha_b > 0.06
    fg_union = a_has | b_has
    if np.any(fg_union):
        occ_ratio = float(np.mean((np.maximum(occ_a, occ_b) > sig)[fg_union]))
    else:
        occ_ratio = 0.0

    mode = blend_mode.strip().lower()
    nearest_b = 0.0 if float(t) < 0.5 else 1.0

    if mode == "single_warp":
        wb = np.full_like(alpha_a, nearest_b, dtype=np.float32)
        return (1.0 - wb).astype(np.float32), wb, occ_ratio

    if not occlusion_aware:
        wb = np.full_like(alpha_a, float(t), dtype=np.float32)
    else:
        rel_a = np.exp(-occ_a / sig) * (0.25 + 0.75 * cov_a)
        rel_b = np.exp(-occ_b / sig) * (0.25 + 0.75 * cov_b)
        num_a = (1.0 - float(t)) * rel_a
        num_b = float(t) * rel_b

        if mode == "smooth":
            only_a = a_has & (~b_has)
            only_b = b_has & (~a_has)
            num_a = np.where(only_a & (occ_b > sig * 0.8), num_a * 1.8 + 0.08 * (1.0 - float(t)), num_a)
            num_b = np.where(only_b & (occ_a > sig * 0.8), num_b * 1.8 + 0.08 * float(t), num_b)

        denom = np.maximum(num_a + num_b, 1e-6)
        wb = np.clip(num_b / denom, 0.0, 1.0).astype(np.float32)

    if mode == "anti_ghost" and float(anti_ghost_strength) > 0.0:
        # 1. Silhouette mismatch: limb present in only one warped sprite -> never draw both!
        alpha_mismatch = np.clip((np.abs(alpha_a - alpha_b) - 0.12) / 0.38, 0.0, 1.0)

        # 2. Photometric / lineart disagreement in overlapping pixels
        if rgb_a is not None and rgb_b is not None:
            color_err = np.mean(np.abs(rgb_a - rgb_b), axis=-1)
            p_thr = max(4.0, float(photometric_threshold))
            photo_mismatch = np.clip((color_err - p_thr * 0.55) / (p_thr * 0.85), 0.0, 1.0)
            photo_mismatch = np.where(a_has & b_has, photo_mismatch, 0.0)
        else:
            photo_mismatch = np.zeros_like(alpha_a, dtype=np.float32)

        # 3. Forward-backward flow occlusion disagreement
        occ_mismatch = np.clip((np.maximum(occ_a, occ_b) - sig * 0.75) / (sig * 0.90), 0.0, 1.0)
        disagree = np.maximum(np.maximum(alpha_mismatch, photo_mismatch), occ_mismatch)

        # Winner selection:
        # - In silhouette mismatch regions, snap strictly to nearest keyframe so only ONE limb renders.
        # - In overlapping regions with strongly asymmetric flow reliability, pick the reliable side.
        wb_win = np.full_like(alpha_a, nearest_b, dtype=np.float32)
        both_fg = a_has & b_has
        a_much_cleaner = both_fg & ((occ_b - occ_a) > sig * 0.65) & (occ_a < sig * 0.85)
        b_much_cleaner = both_fg & ((occ_a - occ_b) > sig * 0.65) & (occ_b < sig * 0.85)
        wb_win = np.where(a_much_cleaner, 0.0, wb_win)
        wb_win = np.where(b_much_cleaner, 1.0, wb_win)

        snap_mix = np.clip(disagree * float(anti_ghost_strength) * 1.25, 0.0, 1.0).astype(np.float32)
        wb_hard = wb * (1.0 - snap_mix) + wb_win * snap_mix

        # Tiny 3x3 feather prevents jagged transitions along internal cut boundaries without reintroducing ghosts
        wb = np.clip(cv2.GaussianBlur(wb_hard.astype(np.float32), (3, 3), 0), 0.0, 1.0)
        # Keep pure silhouette-only ghost regions completely clean (0 or 1)
        pure_mismatch = (alpha_mismatch > 0.85) & (snap_mix > 0.92)
        wb = np.where(pure_mismatch, wb_win, wb).astype(np.float32)

    wa = (1.0 - wb).astype(np.float32)
    return wa, wb, occ_ratio


def _fast_alpha_bbox(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    """Fast OpenCV SIMD O(H+W) bounding box of non-zero alpha pixels (~10x faster at 1080p)."""
    row_max = cv2.reduce(alpha, 1, cv2.REDUCE_MAX).ravel()
    nz_y = np.flatnonzero(row_max)
    if nz_y.size == 0:
        return None
    col_max = cv2.reduce(alpha, 0, cv2.REDUCE_MAX).ravel()
    nz_x = np.flatnonzero(col_max)
    x0, x1 = int(nz_x[0]), int(nz_x[-1])
    y0, y1 = int(nz_y[0]), int(nz_y[-1])
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _compute_midpoint_flow_and_occ(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    t: float,
    cfg: FrameGenConfig,
    fg_a: np.ndarray | None = None,
    fg_b: np.ndarray | None = None,
    union_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Run bidirectional DIS Optical Flow, forward-backward consistency, and vectorized bincount
    midpoint splatting at `cfg.flow_scale`, then bilinearly upsample smooth flow/occlusion fields
    to full ROI resolution for crisp single-pass bicubic RGB remapping.
    """
    h, w = gray_a.shape[:2]
    sc = float(np.clip(cfg.flow_scale, 0.25, 1.0))
    down = sc < 0.99 and min(h, w) >= 64
    if down:
        sw = max(32, int(round(w * sc)))
        sh = max(32, int(round(h * sc)))
        ga = cv2.resize(gray_a, (sw, sh), interpolation=cv2.INTER_AREA)
        gb = cv2.resize(gray_b, (sw, sh), interpolation=cv2.INTER_AREA)
        fga_s = cv2.resize(fg_a, (sw, sh), interpolation=cv2.INTER_AREA) if fg_a is not None else None
        fgb_s = cv2.resize(fg_b, (sw, sh), interpolation=cv2.INTER_AREA) if fg_b is not None else None
        um_s = cv2.resize(union_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if union_mask is not None else None
    else:
        sw, sh = w, h
        ga, gb = gray_a, gray_b
        fga_s, fgb_s, um_s = fg_a, fg_b, union_mask

    dis = _make_dis_flow(cfg.dis_preset)
    flow_ab = dis.calc(ga, gb, None).astype(np.float32)
    flow_ba = dis.calc(gb, ga, None).astype(np.float32)

    if um_s is not None:
        dil = cv2.dilate(um_s, np.ones((7, 7), dtype=np.uint8), iterations=1).astype(np.float32)
        dil = cv2.GaussianBlur(dil, (5, 5), 0)
        flow_ab *= dil[:, :, None]
        flow_ba *= dil[:, :, None]

    err_a, err_b = _forward_backward_consistency(flow_ab, flow_ba)
    sig_s = max(0.5, float(cfg.occlusion_sigma) * (float(sw) / float(w)))
    f_t_ab, occ_a, cov_a = _splat_flow_to_time(flow_ab, t, err_a, fga_s, sig_s)
    f_t_ba, occ_b, cov_b = _splat_flow_to_time(flow_ba, 1.0 - t, err_b, fgb_s, sig_s)

    sx = float(w) / float(sw)
    sy = float(h) / float(sh)
    if um_s is not None and np.any(um_s > 0):
        mean_flow = float(np.mean(np.hypot(flow_ab[:, :, 0] * sx, flow_ab[:, :, 1] * sy)[um_s > 0]))
    else:
        mean_flow = float(np.mean(np.hypot(flow_ab[:, :, 0] * sx, flow_ab[:, :, 1] * sy)))

    if down:
        f_t_ab = cv2.resize(f_t_ab, (w, h), interpolation=cv2.INTER_LINEAR)
        f_t_ba = cv2.resize(f_t_ba, (w, h), interpolation=cv2.INTER_LINEAR)
        f_t_ab[:, :, 0] *= sx
        f_t_ab[:, :, 1] *= sy
        f_t_ba[:, :, 0] *= sx
        f_t_ba[:, :, 1] *= sy
        occ_scale = 0.5 * (sx + sy)
        occ_a = cv2.resize(occ_a, (w, h), interpolation=cv2.INTER_LINEAR) * occ_scale
        occ_b = cv2.resize(occ_b, (w, h), interpolation=cv2.INTER_LINEAR) * occ_scale
        cov_a = np.clip(cv2.resize(cov_a, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        cov_b = np.clip(cv2.resize(cov_b, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    return f_t_ab, f_t_ba, occ_a, occ_b, cov_a, cov_b, mean_flow


def interpolate_rgba_pair(
    rgba_a: np.ndarray,
    rgba_b: np.ndarray,
    t: float,
    *,
    joints_a: dict[str, Any] | None = None,
    joints_b: dict[str, Any] | None = None,
    joints_target: dict[str, Any] | None = None,
    depth_a: np.ndarray | None = None,
    depth_b: np.ndarray | None = None,
    normal_a: np.ndarray | None = None,
    normal_b: np.ndarray | None = None,
    config: FrameGenConfig | None = None,
) -> InterpolatedLayerResult:
    """
    Synthesize an intermediate Native RGBA character layer (plus matching Depth & Normal maps)
    at interpolation phase `t in [0, 1]` using CineForge's pure-algorithmic 4-stage RigFlow engine:
      1. Tight union-alpha ROI cropping (fast 1080p execution).
      2. Skeleton-Guided Thin-Plate Spline (TPS) coarse limb alignment (with arc-preserving 2D bones).
      3. Residual Bidirectional DIS Optical Flow + vectorized `bincount` midpoint forward-splatting.
      4. Single-pass composed premultiplied bicubic remap + occlusion-aware alpha/lineart blending
         + matched Depth/Normal warping.
    """
    cfg = config or FrameGenConfig(enabled=True)
    t_clamped = float(np.clip(t, 0.0, 1.0))

    if t_clamped <= 0.015:
        return InterpolatedLayerResult(
            rgba=rgba_a.copy(),
            depth_map=depth_a.copy() if depth_a is not None else None,
            normal_map=normal_a.copy() if normal_a is not None else None,
            t=t_clamped,
            used_skeleton_warp=False,
            used_optical_flow=False,
            mean_flow_px=0.0,
            occlusion_ratio=0.0,
        )
    if t_clamped >= 0.985:
        return InterpolatedLayerResult(
            rgba=rgba_b.copy(),
            depth_map=depth_b.copy() if depth_b is not None else None,
            normal_map=normal_b.copy() if normal_b is not None else None,
            t=t_clamped,
            used_skeleton_warp=False,
            used_optical_flow=False,
            mean_flow_px=0.0,
            occlusion_ratio=0.0,
        )

    h, w = rgba_a.shape[:2]
    box_a = _fast_alpha_bbox(rgba_a[:, :, 3])
    box_b = _fast_alpha_bbox(rgba_b[:, :, 3])
    if box_a is None and box_b is None:
        return InterpolatedLayerResult(
            rgba=np.zeros_like(rgba_a),
            depth_map=np.zeros((h, w), dtype=np.float32) if depth_a is not None else None,
            normal_map=np.dstack([np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.ones((h, w), np.float32)])
            if normal_a is not None
            else None,
            t=t_clamped,
            used_skeleton_warp=False,
            used_optical_flow=False,
            mean_flow_px=0.0,
            occlusion_ratio=0.0,
        )
    if box_a is None:
        out = rgba_b.copy()
        out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * t_clamped, 0, 255).astype(np.uint8)
        out[out[:, :, 3] == 0, :3] = 0
        return InterpolatedLayerResult(out, depth_b.copy() if depth_b is not None else None, normal_b.copy() if normal_b is not None else None, t_clamped, False, False, 0.0, 1.0)
    if box_b is None:
        out = rgba_a.copy()
        out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * (1.0 - t_clamped), 0, 255).astype(np.uint8)
        out[out[:, :, 3] == 0, :3] = 0
        return InterpolatedLayerResult(out, depth_a.copy() if depth_a is not None else None, normal_a.copy() if normal_a is not None else None, t_clamped, False, False, 0.0, 1.0)

    # 1. Union ROI bounding box with margin for motion & TPS displacement
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    pad = 24
    rx0 = max(0, min(ax, bx) - pad)
    ry0 = max(0, min(ay, by) - pad)
    rx1 = min(w, max(ax + aw, bx + bw) + pad)
    ry1 = min(h, max(ay + ah, by + bh) + pad)
    rw, rh = rx1 - rx0, ry1 - ry0

    sub_a = rgba_a[ry0:ry1, rx0:rx1]
    sub_b = rgba_b[ry0:ry1, rx0:rx1]

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)

    # 2. Stage 1 — Skeleton-Guided TPS Coarse Alignment
    tps_dx_a = np.zeros((rh, rw), dtype=np.float32)
    tps_dy_a = np.zeros((rh, rw), dtype=np.float32)
    tps_dx_b = np.zeros((rh, rw), dtype=np.float32)
    tps_dy_b = np.zeros((rh, rw), dtype=np.float32)
    used_skel = False

    if cfg.use_skeleton_warp and joints_a and joints_b and min(rw, rh) >= 16:
        j_tgt = joints_target if joints_target else interpolate_joints_2d(joints_a, joints_b, t_clamped)
        src_a_pts, dst_a_pts = _filter_control_pairs(joints_a, j_tgt, rx0, ry0, rw, rh)
        src_b_pts, dst_b_pts = _filter_control_pairs(joints_b, j_tgt, rx0, ry0, rw, rh)
        if len(src_a_pts) >= 3 and len(src_b_pts) >= 3:
            tps_dx_a, tps_dy_a = compute_tps_displacement_field(
                src_a_pts, dst_a_pts, rh, rw, grid_step=cfg.tps_grid_step, regularization=cfg.tps_regularization
            )
            tps_dx_b, tps_dy_b = compute_tps_displacement_field(
                src_b_pts, dst_b_pts, rh, rw, grid_step=cfg.tps_grid_step, regularization=cfg.tps_regularization
            )
            used_skel = True

    # 3. Stage 2 — Residual Bidirectional DIS Optical Flow + Midpoint Forward-Splatting
    used_flow = False
    mean_flow_px = 0.0
    occ_a = np.zeros((rh, rw), dtype=np.float32)
    occ_b = np.zeros((rh, rw), dtype=np.float32)
    cov_a = np.ones((rh, rw), dtype=np.float32)
    cov_b = np.ones((rh, rw), dtype=np.float32)
    lookup_a_x, lookup_a_y = xx.copy(), yy.copy()
    lookup_b_x, lookup_b_y = xx.copy(), yy.copy()

    if cfg.use_optical_flow and min(rw, rh) >= 16:
        gray_a_raw = _rgba_to_flow_gray(sub_a)
        gray_b_raw = _rgba_to_flow_gray(sub_b)
        if used_skel:
            ga_mx = (xx + tps_dx_a).astype(np.float32)
            ga_my = (yy + tps_dy_a).astype(np.float32)
            gb_mx = (xx + tps_dx_b).astype(np.float32)
            gb_my = (yy + tps_dy_b).astype(np.float32)
            gray_a = cv2.remap(gray_a_raw, ga_mx, ga_my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            gray_b = cv2.remap(gray_b_raw, gb_mx, gb_my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            al_a_u8 = cv2.remap(sub_a[:, :, 3], ga_mx, ga_my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            al_b_u8 = cv2.remap(sub_b[:, :, 3], gb_mx, gb_my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            gray_a, gray_b = gray_a_raw, gray_b_raw
            al_a_u8, al_b_u8 = sub_a[:, :, 3], sub_b[:, :, 3]

        union_mask = ((al_a_u8 > 8) | (al_b_u8 > 8)).astype(np.uint8)
        alpha_a_al = al_a_u8.astype(np.float32) * (1.0 / 255.0)
        alpha_b_al = al_b_u8.astype(np.float32) * (1.0 / 255.0)

        f_t_ab, f_t_ba, occ_a, occ_b, cov_a, cov_b, mean_flow_px = _compute_midpoint_flow_and_occ(
            gray_a, gray_b, t_clamped, cfg, fg_a=alpha_a_al, fg_b=alpha_b_al, union_mask=union_mask
        )

        lookup_a_x = xx - t_clamped * f_t_ab[:, :, 0]
        lookup_a_y = yy - t_clamped * f_t_ab[:, :, 1]
        lookup_b_x = xx - (1.0 - t_clamped) * f_t_ba[:, :, 0]
        lookup_b_y = yy - (1.0 - t_clamped) * f_t_ba[:, :, 1]
        used_flow = True

    # 4. Stage 3 — Single-Pass Composed Remap (Zero Double-Resampling Blur!)
    if used_skel:
        final_map_a_x, final_map_a_y = _compose_tps_and_lookup(tps_dx_a, tps_dy_a, lookup_a_x, lookup_a_y)
        final_map_b_x, final_map_b_y = _compose_tps_and_lookup(tps_dx_b, tps_dy_b, lookup_b_x, lookup_b_y)
    else:
        final_map_a_x, final_map_a_y = lookup_a_x, lookup_a_y
        final_map_b_x, final_map_b_y = lookup_b_x, lookup_b_y

    warped_a = _remap_rgba_premul(sub_a, final_map_a_x, final_map_a_y, interp=cv2.INTER_CUBIC)
    warped_b = _remap_rgba_premul(sub_b, final_map_b_x, final_map_b_y, interp=cv2.INTER_CUBIC)

    # 5. Stage 4 — Anti-Ghost Blending + Optional Hard-Snap Fallback
    af = warped_a.astype(np.float32)
    bf = warped_b.astype(np.float32)
    aa = af[:, :, 3] * (1.0 / 255.0)
    ab = bf[:, :, 3] * (1.0 / 255.0)
    warped_iou = _compute_warped_iou(aa, ab)

    wa, wb, occ_ratio = _compute_blend_weights(
        t_clamped,
        occ_a,
        occ_b,
        cov_a,
        cov_b,
        aa,
        ab,
        cfg.occlusion_aware,
        cfg.occlusion_sigma,
        rgb_a=af[:, :, :3],
        rgb_b=bf[:, :, :3],
        blend_mode=cfg.blend_mode,
        anti_ghost_strength=cfg.anti_ghost_strength,
        photometric_threshold=cfg.photometric_threshold,
    )

    snapped = False
    occ_trip = 0.0 < float(cfg.hard_snap_occlusion) < 1.0 and occ_ratio > float(cfg.hard_snap_occlusion)
    iou_trip = float(cfg.hard_snap_iou) > 0.0 and warped_iou < float(cfg.hard_snap_iou)
    if cfg.hard_snap_mode != "off" and (occ_trip or iou_trip):
        pick_a = t_clamped < 0.5
        snapped = True
        if cfg.hard_snap_mode == "nearest":
            return InterpolatedLayerResult(
                rgba=rgba_a.copy() if pick_a else rgba_b.copy(),
                depth_map=(depth_a.copy() if depth_a is not None else None)
                if pick_a
                else (depth_b.copy() if depth_b is not None else None),
                normal_map=(normal_a.copy() if normal_a is not None else None)
                if pick_a
                else (normal_b.copy() if normal_b is not None else None),
                t=t_clamped,
                used_skeleton_warp=used_skel,
                used_optical_flow=used_flow,
                mean_flow_px=round(mean_flow_px, 3),
                occlusion_ratio=round(occ_ratio, 4),
                snapped=True,
                warped_iou=round(warped_iou, 4),
            )
        # nearest_warped: keep smooth warped motion of the closer sprite with zero double exposure
        wa = np.ones((rh, rw), dtype=np.float32) if pick_a else np.zeros((rh, rw), dtype=np.float32)
        wb = (1.0 - wa).astype(np.float32)

    premul_a = af[:, :, :3] * aa[:, :, None]
    premul_b = bf[:, :, :3] * ab[:, :, None]
    premul_out = premul_a * wa[:, :, None] + premul_b * wb[:, :, None]
    alpha_out = np.clip(aa * wa + ab * wb, 0.0, 1.0)

    # Subtle alpha fringe sharpening prevents washed-out semi-transparent anime outlines
    if cfg.lineart_sharpen > 0.0 and cfg.blend_mode != "single_warp" and not snapped:
        s = float(cfg.lineart_sharpen)
        tight = np.clip((alpha_out - 0.5) * (1.0 + s * 1.4) + 0.5, 0.0, 1.0)
        blend_sharp = np.where((alpha_out > 0.04) & (alpha_out < 0.96), (1.0 - s * 0.6) * alpha_out + (s * 0.6) * tight, alpha_out)
        scale_fix = np.where(alpha_out > 1e-4, blend_sharp / np.maximum(alpha_out, 1e-4), 0.0)
        premul_out *= scale_fix[:, :, None]
        alpha_out = blend_sharp

    rgb_out = np.clip(premul_out / np.maximum(alpha_out[:, :, None], 1e-5), 0.0, 255.0)
    roi_rgba = np.empty((rh, rw, 4), dtype=np.uint8)
    roi_rgba[:, :, :3] = rgb_out.astype(np.uint8)
    roi_rgba[:, :, 3] = np.clip(alpha_out * 255.0, 0.0, 255.0).astype(np.uint8)
    roi_rgba[roi_rgba[:, :, 3] == 0, :3] = 0

    full_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    full_rgba[ry0:ry1, rx0:rx1] = roi_rgba

    # 6. Matched Depth & Normal Map Warping for consistent 3D relighting
    out_depth: np.ndarray | None = None
    if depth_a is not None and depth_b is not None:
        da_sub = depth_a[ry0:ry1, rx0:rx1].astype(np.float32)
        db_sub = depth_b[ry0:ry1, rx0:rx1].astype(np.float32)
        wda = cv2.remap(da_sub, final_map_a_x, final_map_a_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        wdb = cv2.remap(db_sub, final_map_b_x, final_map_b_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        roi_d = np.where(roi_rgba[:, :, 3] > 0, wda * wa + wdb * wb, 0.0).astype(np.float32)
        out_depth = np.zeros((h, w), dtype=np.float32)
        out_depth[ry0:ry1, rx0:rx1] = roi_d

    out_normal: np.ndarray | None = None
    if normal_a is not None and normal_b is not None:
        na_sub = normal_a[ry0:ry1, rx0:rx1].astype(np.float32)
        nb_sub = normal_b[ry0:ry1, rx0:rx1].astype(np.float32)
        wna = cv2.remap(na_sub, final_map_a_x, final_map_a_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 1.0))
        wnb = cv2.remap(nb_sub, final_map_b_x, final_map_b_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 1.0))
        roi_n = wna * wa[:, :, None] + wnb * wb[:, :, None]
        n_norm = np.sqrt(np.sum(roi_n * roi_n, axis=-1, keepdims=True))
        roi_n = np.where(n_norm > 1e-5, roi_n / np.maximum(n_norm, 1e-5), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        roi_n[roi_rgba[:, :, 3] == 0] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        out_normal = np.zeros((h, w, 3), dtype=np.float32)
        out_normal[:, :, 2] = 1.0
        out_normal[ry0:ry1, rx0:rx1] = roi_n

    return InterpolatedLayerResult(
        rgba=full_rgba,
        depth_map=out_depth,
        normal_map=out_normal,
        t=t_clamped,
        used_skeleton_warp=used_skel,
        used_optical_flow=used_flow,
        mean_flow_px=round(mean_flow_px, 3),
        occlusion_ratio=round(occ_ratio, 4),
        snapped=snapped,
        warped_iou=round(warped_iou, 4),
    )


def interpolate_bgr_pair(
    bgr_a: np.ndarray,
    bgr_b: np.ndarray,
    t: float,
    *,
    config: FrameGenConfig | None = None,
) -> np.ndarray:
    """
    Pure-algorithmic BGR full-frame interpolation (12fps -> 24fps or slow-motion) using
    bidirectional DIS Optical Flow, vectorized midpoint forward-splatting, anti-ghost
    photometric winner-takes-all blending, and optional hard-snap fallback on high occlusion.
    """
    cfg = config or FrameGenConfig(enabled=True)
    t_clamped = float(np.clip(t, 0.0, 1.0))
    if t_clamped <= 0.015:
        return bgr_a.copy()
    if t_clamped >= 0.985:
        return bgr_b.copy()

    h, w = bgr_a.shape[:2]
    gray_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2GRAY)

    f_t_ab, f_t_ba, occ_a, occ_b, cov_a, cov_b, _ = _compute_midpoint_flow_and_occ(
        gray_a, gray_b, t_clamped, cfg
    )

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_a_x = xx - t_clamped * f_t_ab[:, :, 0]
    map_a_y = yy - t_clamped * f_t_ab[:, :, 1]
    map_b_x = xx - (1.0 - t_clamped) * f_t_ba[:, :, 0]
    map_b_y = yy - (1.0 - t_clamped) * f_t_ba[:, :, 1]

    warped_a = cv2.remap(bgr_a, map_a_x, map_a_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    warped_b = cv2.remap(bgr_b, map_b_x, map_b_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    af = warped_a.astype(np.float32)
    bf = warped_b.astype(np.float32)
    ones = np.ones((h, w), dtype=np.float32)
    wa, wb, occ_ratio = _compute_blend_weights(
        t_clamped,
        occ_a,
        occ_b,
        cov_a,
        cov_b,
        ones,
        ones,
        cfg.occlusion_aware,
        cfg.occlusion_sigma,
        rgb_a=af,
        rgb_b=bf,
        blend_mode=cfg.blend_mode,
        anti_ghost_strength=cfg.anti_ghost_strength,
        photometric_threshold=cfg.photometric_threshold,
    )

    if cfg.hard_snap_mode != "off" and 0.0 < float(cfg.hard_snap_occlusion) < 1.0 and occ_ratio > float(cfg.hard_snap_occlusion):
        pick_a = t_clamped < 0.5
        if cfg.hard_snap_mode == "nearest":
            return bgr_a.copy() if pick_a else bgr_b.copy()
        return warped_a if pick_a else warped_b

    blended = af * wa[:, :, None] + bf * wb[:, :, None]
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)
