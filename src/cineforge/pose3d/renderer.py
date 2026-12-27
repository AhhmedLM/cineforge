"""Headless analytical 3D Pose Studio renderer (Mannequin, OpenPose, Depth, Normal, Silhouette)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.image_io import save_image
from ..core.types import PoseSceneConfig
from .camera3d import Camera3D
from .light_blockout import draw_light_blockout_overlay, resolve_light_blockout
from .rig_bridge import export_rig_from_pose
from .skeleton import HumanoidSkeleton, PosedCharacter


@dataclass
class PoseRenderOutputs:
    """In-memory and on-disk outputs produced by render_pose_scene."""

    posed_characters: list[PosedCharacter]
    camera: Camera3D
    mannequin: np.ndarray | None = None
    openpose: np.ndarray | None = None
    depth: np.ndarray | None = None
    normal: np.ndarray | None = None
    silhouette: np.ndarray | None = None
    light_blockout: np.ndarray | None = None
    light_blockout_info: dict[str, Any] | None = None
    rig_data: dict[str, Any] | None = None
    saved_paths: dict[str, str] | None = None


@dataclass
class _TaperedCapsule:
    p0: np.ndarray  # camera-space endpoint A
    p1: np.ndarray  # camera-space endpoint B
    r0: float
    r1: float
    color_bgr: tuple[float, float, float]


@dataclass
class _Ellipsoid:
    center: np.ndarray  # camera-space center
    rot: np.ndarray  # 3x3 camera-space orientation (columns = local axes)
    radii: tuple[float, float, float]
    color_bgr: tuple[float, float, float]


# Standard OpenPose COCO-18 inspired color palette (BGR for OpenCV)
_OPENPOSE_LIMBS: list[tuple[str, str, tuple[int, int, int]]] = [
    ("chest", "r_shoulder", (0, 85, 255)),
    ("r_shoulder", "r_elbow", (0, 170, 255)),
    ("r_elbow", "r_wrist", (0, 255, 255)),
    ("chest", "l_shoulder", (0, 255, 85)),
    ("l_shoulder", "l_elbow", (0, 255, 170)),
    ("l_elbow", "l_wrist", (0, 255, 0)),
    ("chest", "r_hip", (85, 255, 0)),
    ("r_hip", "r_knee", (170, 255, 0)),
    ("r_knee", "r_ankle", (255, 255, 0)),
    ("chest", "l_hip", (255, 170, 0)),
    ("l_hip", "l_knee", (255, 85, 0)),
    ("l_knee", "l_ankle", (255, 0, 0)),
    ("chest", "neck", (0, 0, 255)),
    ("neck", "nose", (0, 0, 255)),
    ("nose", "r_eye", (255, 0, 170)),
    ("r_eye", "r_ear", (255, 0, 255)),
    ("nose", "l_eye", (170, 0, 255)),
    ("l_eye", "l_ear", (85, 0, 255)),
    ("r_ankle", "r_foot", (255, 220, 80)),
    ("l_ankle", "l_foot", (255, 110, 60)),
    ("r_wrist", "r_hand", (80, 255, 255)),
    ("l_wrist", "l_hand", (80, 255, 140)),
]

_OPENPOSE_KEYPOINTS: list[tuple[str, tuple[int, int, int]]] = [
    ("nose", (0, 0, 255)),
    ("neck", (0, 85, 255)),
    ("r_shoulder", (0, 170, 255)),
    ("r_elbow", (0, 255, 255)),
    ("r_wrist", (0, 255, 170)),
    ("l_shoulder", (0, 255, 85)),
    ("l_elbow", (0, 255, 0)),
    ("l_wrist", (85, 255, 0)),
    ("r_hip", (170, 255, 0)),
    ("r_knee", (255, 255, 0)),
    ("r_ankle", (255, 170, 0)),
    ("l_hip", (255, 85, 0)),
    ("l_knee", (255, 0, 0)),
    ("l_ankle", (255, 0, 85)),
    ("r_eye", (255, 0, 170)),
    ("l_eye", (255, 0, 255)),
    ("r_ear", (170, 0, 255)),
    ("l_ear", (85, 0, 255)),
]


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _basis_from_y(y_axis: np.ndarray, hint_x: np.ndarray) -> np.ndarray:
    y = _normalize(y_axis)
    x = hint_x - np.dot(hint_x, y) * y
    if float(np.linalg.norm(x)) < 1e-5:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(fallback, y))) > 0.9:
            fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x = fallback - np.dot(fallback, y) * y
    x = _normalize(x)
    z = _normalize(np.cross(x, y))
    return np.column_stack([x, y, z])


def _collect_primitives(
    char: PosedCharacter,
    cam: Camera3D,
    char_idx: int = 0,
) -> tuple[list[_TaperedCapsule], list[_Ellipsoid]]:
    """Build articulated wooden/clay mannequin primitives in camera space for a posed character."""
    jw = char.joints_world
    jc = {k: cam.world_to_camera(v) for k, v in jw.items()}
    s = char.height_scale
    th = char.proportions.get("thickness", 1.0) * s
    hs = char.proportions.get("head_scale", 1.0) * s

    # Subtle per-character tint so multi-character scenes read clearly to image_gen
    tints = [
        (184.0, 206.0, 224.0),  # warm clay/wood (BGR)
        (214.0, 202.0, 186.0),  # cool stone/blue-grey
        (190.0, 214.0, 194.0),  # sage clay
        (212.0, 192.0, 218.0),  # muted lavender clay
    ]
    body_col = tints[char_idx % len(tints)]
    joint_col = (body_col[0] * 0.68, body_col[1] * 0.68, body_col[2] * 0.68)
    chest_col = (body_col[0] * 0.94, body_col[1] * 0.96, body_col[2] * 1.00)

    capsules: list[_TaperedCapsule] = []
    ellipsoids: list[_Ellipsoid] = []

    def add_cap(a: str, b: str, ra: float, rb: float, col: tuple[float, float, float] = body_col) -> None:
        capsules.append(_TaperedCapsule(jc[a], jc[b], ra * th, rb * th, col))

    # Torso & neck (clean anatomical waist -> ribcage -> trapezius/collar)
    add_cap("pelvis", "spine_upper", 0.098, 0.092, chest_col)
    add_cap("spine_upper", "chest", 0.094, 0.088, chest_col)
    add_cap("chest", "neck", 0.050, 0.045, body_col)
    add_cap("l_clavicle", "l_shoulder", 0.048, 0.044, chest_col)
    add_cap("r_clavicle", "r_shoulder", 0.048, 0.044, chest_col)

    # Arms
    add_cap("l_shoulder", "l_elbow", 0.044, 0.036)
    add_cap("l_elbow", "l_wrist", 0.035, 0.026)
    add_cap("l_wrist", "l_hand", 0.027, 0.019, joint_col)
    add_cap("r_shoulder", "r_elbow", 0.044, 0.036)
    add_cap("r_elbow", "r_wrist", 0.035, 0.026)
    add_cap("r_wrist", "r_hand", 0.027, 0.019, joint_col)

    # Legs & feet
    add_cap("l_hip", "l_knee", 0.072, 0.050)
    add_cap("l_knee", "l_ankle", 0.048, 0.033)
    add_cap("l_ankle", "l_foot", 0.036, 0.028, joint_col)
    add_cap("r_hip", "r_knee", 0.072, 0.050)
    add_cap("r_knee", "r_ankle", 0.048, 0.033)
    add_cap("r_ankle", "r_foot", 0.036, 0.028, joint_col)

    # Cranium (oriented ellipsoid) + subtle nose bridge marker so facing direction is unmistakable
    head_rot_c = cam.R_w2c @ char.rotations_world["head"]
    head_center = jc["head"] + head_rot_c @ np.array([0.0, 0.03 * hs, 0.005 * hs])
    ellipsoids.append(
        _Ellipsoid(
            center=head_center,
            rot=head_rot_c,
            radii=(0.086 * hs, 0.114 * hs, 0.096 * hs),
            color_bgr=body_col,
        )
    )
    ellipsoids.append(
        _Ellipsoid(
            center=jc["nose"],
            rot=head_rot_c,
            radii=(0.014 * hs, 0.020 * hs, 0.016 * hs),
            color_bgr=joint_col,
        )
    )

    # Sculpted chest ribcage & pelvis blocks (oriented ellipsoids matching anatomical proportions)
    chest_y = jc["chest"] - jc["spine_lower"]
    chest_x = jc["l_shoulder"] - jc["r_shoulder"]
    chest_rot = _basis_from_y(chest_y, chest_x)
    ellipsoids.append(
        _Ellipsoid(
            center=0.52 * jc["spine_upper"] + 0.48 * jc["chest"],
            rot=chest_rot,
            radii=(
                0.158 * char.proportions.get("shoulder_width", 1.0) * s,
                0.142 * char.proportions.get("torso_len", 1.0) * s,
                0.104 * th,
            ),
            color_bgr=chest_col,
        )
    )
    pelvis_rot = _basis_from_y(jc["spine_lower"] - jc["pelvis"], jc["l_hip"] - jc["r_hip"])
    ellipsoids.append(
        _Ellipsoid(
            center=jc["pelvis"],
            rot=pelvis_rot,
            radii=(
                0.132 * char.proportions.get("hip_width", 1.0) * s,
                0.092 * s,
                0.092 * th,
            ),
            color_bgr=chest_col,
        )
    )

    # Articulation ball joints (slightly darker so joints read clearly for image_gen)
    joint_spheres = [
        ("l_shoulder", 0.050),
        ("r_shoulder", 0.050),
        ("l_elbow", 0.039),
        ("r_elbow", 0.039),
        ("l_wrist", 0.029),
        ("r_wrist", 0.029),
        ("l_hip", 0.068),
        ("r_hip", 0.068),
        ("l_knee", 0.053),
        ("r_knee", 0.053),
        ("l_ankle", 0.038),
        ("r_ankle", 0.038),
    ]
    eye3 = np.eye(3, dtype=np.float64)
    for jname, r in joint_spheres:
        rr = r * th
        ellipsoids.append(_Ellipsoid(center=jc[jname], rot=eye3, radii=(rr, rr, rr), color_bgr=joint_col))

    return capsules, ellipsoids


def _aabb_for_sphere(
    center_c: np.ndarray,
    radius: float,
    cam: Camera3D,
) -> tuple[int, int, int, int] | None:
    z = float(center_c[2])
    if z + radius <= 0.05:
        return None
    z_near = max(0.05, z - radius)
    r_px = (radius / z_near) * cam.fx + 4.0
    u = cam.cx + (float(center_c[0]) / max(0.05, z)) * cam.fx
    v = cam.cy - (float(center_c[1]) / max(0.05, z)) * cam.fy
    x0 = max(0, int(np.floor(u - r_px)))
    x1 = min(cam.width, int(np.ceil(u + r_px)))
    y0 = max(0, int(np.floor(v - r_px)))
    y1 = min(cam.height, int(np.ceil(v + r_px)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, x1, y0, y1


def _ray_dirs_for_box(
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    cam: Camera3D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = (np.arange(x0, x1, dtype=np.float32) + 0.5 - np.float32(cam.cx)) / np.float32(cam.fx)
    ys = (np.float32(cam.cy) - (np.arange(y0, y1, dtype=np.float32) + 0.5)) / np.float32(cam.fy)
    dx, dy = np.meshgrid(xs, ys)
    dz = np.ones_like(dx)
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + 1.0)
    return dx * inv_len, dy * inv_len, dz * inv_len


def _rasterize_ellipsoid(
    ell: _Ellipsoid,
    cam: Camera3D,
    zbuf: np.ndarray,
    nbuf: np.ndarray,
    cbuf: np.ndarray,
    mask: np.ndarray,
) -> None:
    max_r = max(ell.radii)
    box = _aabb_for_sphere(ell.center, max_r, cam)
    if box is None:
        return
    x0, x1, y0, y1 = box
    dx, dy, dz = _ray_dirs_for_box(x0, x1, y0, y1, cam)

    inv_r = np.array([1.0 / max(1e-5, r) for r in ell.radii], dtype=np.float32)
    m_mat = (inv_r[:, None] * ell.rot.T.astype(np.float32))  # S @ R.T
    o_local = m_mat @ (-ell.center.astype(np.float32))

    dlx = m_mat[0, 0] * dx + m_mat[0, 1] * dy + m_mat[0, 2] * dz
    dly = m_mat[1, 0] * dx + m_mat[1, 1] * dy + m_mat[1, 2] * dz
    dlz = m_mat[2, 0] * dx + m_mat[2, 1] * dy + m_mat[2, 2] * dz

    a = dlx * dlx + dly * dly + dlz * dlz
    b = dlx * o_local[0] + dly * o_local[1] + dlz * o_local[2]
    c = float(np.dot(o_local, o_local)) - 1.0
    disc = b * b - a * c

    hit = disc >= 0.0
    if not np.any(hit):
        return

    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    t = (-b - sqrt_d) / np.maximum(a, 1e-8)
    z_hit = t * dz
    sub_z = zbuf[y0:y1, x0:x1]
    closer = hit & (t > 0.02) & (z_hit < sub_z)
    if not np.any(closer):
        return

    # Local unit-sphere hit coordinates -> analytical surface normal in camera space
    qx = (o_local[0] + t * dlx) * inv_r[0]
    qy = (o_local[1] + t * dly) * inv_r[1]
    qz = (o_local[2] + t * dlz) * inv_r[2]
    rot = ell.rot.astype(np.float32)
    nx = rot[0, 0] * qx + rot[0, 1] * qy + rot[0, 2] * qz
    ny = rot[1, 0] * qx + rot[1, 1] * qy + rot[1, 2] * qz
    nz = rot[2, 0] * qx + rot[2, 1] * qy + rot[2, 2] * qz
    n_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nx /= n_len
    ny /= n_len
    nz /= n_len

    sub_z[closer] = z_hit[closer]
    sub_n = nbuf[y0:y1, x0:x1]
    sub_n[closer, 0] = nx[closer]
    sub_n[closer, 1] = ny[closer]
    sub_n[closer, 2] = nz[closer]
    sub_c = cbuf[y0:y1, x0:x1]
    sub_c[closer] = ell.color_bgr
    mask[y0:y1, x0:x1][closer] = True


def _rasterize_tapered_capsule(
    cap: _TaperedCapsule,
    cam: Camera3D,
    zbuf: np.ndarray,
    nbuf: np.ndarray,
    cbuf: np.ndarray,
    mask: np.ndarray,
) -> None:
    mid = 0.5 * (cap.p0 + cap.p1)
    seg_vec = cap.p1 - cap.p0
    seg_len = float(np.linalg.norm(seg_vec))
    bound_r = 0.5 * seg_len + max(cap.r0, cap.r1)
    box = _aabb_for_sphere(mid, bound_r, cam)
    if box is None:
        return

    x0, x1, y0, y1 = box
    dx, dy, dz = _ray_dirs_for_box(x0, x1, y0, y1, cam)

    best_t = np.full(dx.shape, np.inf, dtype=np.float32)
    best_nx = np.zeros_like(dx)
    best_ny = np.zeros_like(dx)
    best_nz = np.zeros_like(dx)

    # 1. End-cap spheres at p0 and p1
    for p_end, r_end in ((cap.p0, cap.r0), (cap.p1, cap.r1)):
        cx, cy, cz = float(p_end[0]), float(p_end[1]), float(p_end[2])
        b = dx * cx + dy * cy + dz * cz
        c = (cx * cx + cy * cy + cz * cz) - float(r_end * r_end)
        disc = b * b - c
        hit = disc >= 0.0
        if np.any(hit):
            t_s = b - np.sqrt(np.maximum(disc, 0.0))
            upd = hit & (t_s > 0.02) & (t_s < best_t)
            if np.any(upd):
                best_t[upd] = t_s[upd]
                inv_r = 1.0 / max(1e-5, float(r_end))
                best_nx[upd] = (t_s[upd] * dx[upd] - cx) * inv_r
                best_ny[upd] = (t_s[upd] * dy[upd] - cy) * inv_r
                best_nz[upd] = (t_s[upd] * dz[upd] - cz) * inv_r

    # 2. Exact tapered frustum/cylinder side connecting the two tangent circles
    if seg_len > 1e-5 and abs(cap.r0 - cap.r1) < seg_len * 0.98:
        u = seg_vec / seg_len
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(ref, u))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = _normalize(np.cross(u, ref))
        e2 = _normalize(np.cross(u, e1))

        basis = np.vstack([e1, e2, u]).astype(np.float32)  # rows: e1, e2, u
        o_loc = basis @ (-cap.p0.astype(np.float32))
        ox, oy, oz = float(o_loc[0]), float(o_loc[1]), float(o_loc[2])

        dlx = basis[0, 0] * dx + basis[0, 1] * dy + basis[0, 2] * dz
        dly = basis[1, 0] * dx + basis[1, 1] * dy + basis[1, 2] * dz
        dlz = basis[2, 0] * dx + basis[2, 1] * dy + basis[2, 2] * dz

        sin_th = float((cap.r0 - cap.r1) / seg_len)
        cos_th = float(np.sqrt(max(1e-6, 1.0 - sin_th * sin_th)))
        r0_eff = float(cap.r0 / cos_th)
        k = float(-sin_th / cos_th)
        z_a = float(cap.r0 * sin_th)
        z_b = float(seg_len + cap.r1 * sin_th)

        a_q = dlx * dlx + dly * dly - (k * k) * dlz * dlz
        r_oz = r0_eff + k * oz
        b_q = ox * dlx + oy * dly - k * r_oz * dlz
        c_q = ox * ox + oy * oy - r_oz * r_oz
        disc = b_q * b_q - a_q * c_q

        valid_a = np.abs(a_q) > 1e-7
        hit = valid_a & (disc >= 0.0)
        if np.any(hit):
            t_c = (-b_q - np.sqrt(np.maximum(disc, 0.0))) / np.where(valid_a, a_q, 1.0)
            z_loc = oz + t_c * dlz
            r_loc = r0_eff + k * z_loc
            upd = hit & (t_c > 0.02) & (t_c < best_t) & (z_loc >= z_a) & (z_loc <= z_b) & (r_loc > 1e-4)
            if np.any(upd):
                best_t[upd] = t_c[upd]
                xh = ox + t_c[upd] * dlx[upd]
                yh = oy + t_c[upd] * dly[upd]
                rh = np.maximum(r_loc[upd], 1e-5)
                nlx = (xh / rh) * cos_th
                nly = (yh / rh) * cos_th
                nlz = np.full_like(nlx, sin_th)
                best_nx[upd] = basis[0, 0] * nlx + basis[1, 0] * nly + basis[2, 0] * nlz
                best_ny[upd] = basis[0, 1] * nlx + basis[1, 1] * nly + basis[2, 1] * nlz
                best_nz[upd] = basis[0, 2] * nlx + basis[1, 2] * nly + basis[2, 2] * nlz

    z_hit = best_t * dz
    sub_z = zbuf[y0:y1, x0:x1]
    closer = np.isfinite(best_t) & (z_hit < sub_z)
    if not np.any(closer):
        return

    sub_z[closer] = z_hit[closer]
    sub_n = nbuf[y0:y1, x0:x1]
    sub_n[closer, 0] = best_nx[closer]
    sub_n[closer, 1] = best_ny[closer]
    sub_n[closer, 2] = best_nz[closer]
    sub_c = cbuf[y0:y1, x0:x1]
    sub_c[closer] = cap.color_bgr
    mask[y0:y1, x0:x1][closer] = True


def _draw_ground_grid(
    canvas: np.ndarray,
    cam: Camera3D,
    extent_m: float,
    step_m: float,
    line_color: tuple[int, int, int],
    axis_color: tuple[int, int, int],
    horizon_color: tuple[int, int, int] | None = None,
) -> None:
    """Draw a perspective 3D ground grid on y = 0 and optional eye-level horizon line."""
    steps = max(1, int(round(extent_m / max(0.1, step_m))))
    coords = [i * step_m for i in range(-steps, steps + 1)]
    samples = 48

    def draw_segment(p_a: np.ndarray, p_b: np.ndarray, col: tuple[int, int, int], thickness: int) -> None:
        ts = np.linspace(0.0, 1.0, samples)
        pts = p_a[None, :] * (1.0 - ts[:, None]) + p_b[None, :] * ts[:, None]
        uv, z = cam.project_points(pts)
        valid = z > 0.15
        for i in range(samples - 1):
            if valid[i] and valid[i + 1]:
                p1 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
                p2 = (int(round(uv[i + 1, 0])), int(round(uv[i + 1, 1])))
                cv2.line(canvas, p1, p2, col, thickness, cv2.LINE_AA)

    for v in coords:
        is_axis = abs(v) < 1e-5
        col = axis_color if is_axis else line_color
        thick = 2 if is_axis else 1
        draw_segment(np.array([-extent_m, 0.0, v]), np.array([extent_m, 0.0, v]), col, thick)
        draw_segment(np.array([v, 0.0, -extent_m]), np.array([v, 0.0, extent_m]), col, thick)

    if horizon_color is not None:
        hy = cam.horizon_y_px()
        if np.isfinite(hy) and 0 <= hy < cam.height:
            y_int = int(round(hy))
            for x in range(0, cam.width, 28):
                cv2.line(canvas, (x, y_int), (min(cam.width - 1, x + 14), y_int), horizon_color, 1, cv2.LINE_AA)


def _draw_ground_shadows(
    canvas: np.ndarray,
    posed_chars: list[PosedCharacter],
    cam: Camera3D,
) -> None:
    """Draw soft projected ground-contact shadow ellipses beneath each character."""
    h, w = canvas.shape[:2]
    shadow_layer = np.zeros((h, w), dtype=np.float32)
    for char in posed_chars:
        foot_pts = [char.joints_world[k] for k in ("l_ankle", "r_ankle", "l_foot", "r_foot")]
        center = np.mean(foot_pts, axis=0)
        center[1] = 0.0
        u, v, z = cam.project_point(center)
        if not np.isfinite(u) or z <= 0.1:
            continue
        rx = max(12, int(round(cam.project_radius_px(0.36 * char.height_scale, z))))
        ry = max(6, int(round(rx * 0.28)))
        cv2.ellipse(shadow_layer, (int(round(u)), int(round(v))), (rx, ry), 0, 0, 360, 0.42, -1, cv2.LINE_AA)
    if np.max(shadow_layer) > 0:
        shadow_layer = cv2.GaussianBlur(shadow_layer, (0, 0), 12.0)
        canvas[:] = np.clip(canvas.astype(np.float32) * (1.0 - shadow_layer[:, :, None]), 0, 255).astype(np.uint8)


def _render_openpose(posed_chars: list[PosedCharacter], cam: Camera3D) -> np.ndarray:
    """Render standard color-coded OpenPose skeleton stick figure on pure black canvas."""
    img = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
    draw_cmds: list[tuple[float, str, Any]] = []

    for char in posed_chars:
        proj: dict[str, tuple[float, float, float]] = {
            k: cam.project_point(v) for k, v in char.joints_world.items()
        }
        for a, b, col in _OPENPOSE_LIMBS:
            ua, va, za = proj[a]
            ub, vb, zb = proj[b]
            if not (np.isfinite(ua) and np.isfinite(ub)) or za <= 0.05 or zb <= 0.05:
                continue
            avg_z = 0.5 * (za + zb)
            thick = max(3, int(round(cam.project_radius_px(0.015 * char.height_scale, avg_z))))
            draw_cmds.append((avg_z, "limb", ((ua, va), (ub, vb), col, thick)))
        for k, col in _OPENPOSE_KEYPOINTS:
            u, v, z = proj[k]
            if not np.isfinite(u) or z <= 0.05:
                continue
            rad = max(4, int(round(cam.project_radius_px(0.019 * char.height_scale, z))))
            draw_cmds.append((z - 0.01, "joint", (u, v, col, rad)))

    # Painter's algorithm: farthest first so closer limbs cleanly overlap farther ones
    draw_cmds.sort(key=lambda item: item[0], reverse=True)
    for _, kind, payload in draw_cmds:
        if kind == "limb":
            (ua, va), (ub, vb), col, thick = payload
            p1 = (int(round(ua)), int(round(va)))
            p2 = (int(round(ub)), int(round(vb)))
            cv2.line(img, p1, p2, col, thick, cv2.LINE_AA)
        else:
            u, v, col, rad = payload
            cv2.circle(img, (int(round(u)), int(round(v))), rad, col, -1, cv2.LINE_AA)
    return img


def render_pose_scene(
    config: PoseSceneConfig,
    out_dir: str | Path | None = None,
) -> PoseRenderOutputs:
    """
    Stage all characters in 3D, render requested AI image-gen references, and export Auto-Rig 2D JSON.

    Supported entries in config.outputs:
      - 'mannequin'  : Clay/wood articulated 3D doll with studio lighting & ground grid
      - 'openpose'   : Color-coded OpenPose stick skeleton
      - 'depth'      : 8-bit/normalized camera-space depth map (bright = closer)
      - 'normal'     : Camera-space RGB normal map (standard tangent/view normal encoding)
      - 'silhouette' : Clean figure silhouette + perspective ground grid + eye-level horizon
      - 'rig_json'   : Automatic 2D pixel rig coordinates projected from the 3D skeleton
    """
    cam = Camera3D(config.camera)
    posed_chars: list[PosedCharacter] = []
    for cspec in config.characters:
        skel = HumanoidSkeleton(height_m=cspec.height_m, proportions=cspec.proportions)
        posed_chars.append(skel.pose(cspec))

    h, w = cam.height, cam.width
    req = set(config.outputs)
    need_3d = bool(req & {"mannequin", "depth", "normal", "silhouette", "light_blockout"})

    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    nbuf = np.zeros((h, w, 3), dtype=np.float32)
    cbuf = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)

    if need_3d:
        for idx, char in enumerate(posed_chars):
            caps, ells = _collect_primitives(char, cam, char_idx=idx)
            for cap in caps:
                _rasterize_tapered_capsule(cap, cam, zbuf, nbuf, cbuf, mask)
            for ell in ells:
                _rasterize_ellipsoid(ell, cam, zbuf, nbuf, cbuf, mask)

    outputs = PoseRenderOutputs(posed_characters=posed_chars, camera=cam, saved_paths={})
    effective_key_dir = (
        config.light_blockout.resolved_world_dir()
        if config.light_blockout is not None
        else config.key_light_dir
    )
    if config.light_blockout is not None:
        outputs.light_blockout_info = resolve_light_blockout(config.light_blockout, cam)

    # 1. Mannequin studio render (also used as base for light_blockout pass)
    if "mannequin" in req or "light_blockout" in req:
        bg_b, bg_g, bg_r = config.background_color[2], config.background_color[1], config.background_color[0]
        grad = np.linspace(1.18, 0.78, h, dtype=np.float32)[:, None, None]
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[:, :, 0] = bg_b
        bg[:, :, 1] = bg_g
        bg[:, :, 2] = bg_r
        mannequin = np.clip(bg * grad, 0, 255).astype(np.uint8)
        if config.show_ground_grid:
            _draw_ground_grid(
                mannequin,
                cam,
                config.grid_extent_m,
                config.grid_step_m,
                line_color=(62, 66, 74),
                axis_color=(98, 108, 126),
                horizon_color=(85, 92, 104),
            )
        _draw_ground_shadows(mannequin, posed_chars, cam)

        if np.any(mask):
            key_c = _normalize(cam.world_dir_to_camera(np.array(effective_key_dir, dtype=np.float64))).astype(np.float32)
            fill_c = _normalize(np.array([-key_c[0], 0.35, 0.65], dtype=np.float64)).astype(np.float32)
            view_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)

            nx, ny, nz = nbuf[:, :, 0], nbuf[:, :, 1], nbuf[:, :, 2]
            ndotl_key = np.clip(nx * key_c[0] + ny * key_c[1] + nz * key_c[2], 0.0, 1.0)
            ndotl_fill = np.clip(nx * fill_c[0] + ny * fill_c[1] + nz * fill_c[2], 0.0, 1.0)
            ndotv = np.clip(nx * view_dir[0] + ny * view_dir[1] + nz * view_dir[2], 0.0, 1.0)
            rim = np.power(1.0 - ndotv, 2.5) * 0.28

            shade_b = 0.22 + 0.68 * ndotl_key * 0.94 + 0.26 * ndotl_fill * 1.10 + rim * 1.05
            shade_g = 0.21 + 0.68 * ndotl_key * 0.99 + 0.26 * ndotl_fill * 1.02 + rim * 1.02
            shade_r = 0.20 + 0.68 * ndotl_key * 1.06 + 0.26 * ndotl_fill * 0.92 + rim * 0.98
            shaded = np.empty_like(cbuf)
            shaded[:, :, 0] = cbuf[:, :, 0] * shade_b
            shaded[:, :, 1] = cbuf[:, :, 1] * shade_g
            shaded[:, :, 2] = cbuf[:, :, 2] * shade_r

            alpha_f = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), 0.7)[:, :, None]
            mannequin_f = mannequin.astype(np.float32) * (1.0 - alpha_f) + shaded * alpha_f
            mannequin = np.clip(mannequin_f, 0, 255).astype(np.uint8)
        if "mannequin" in req:
            outputs.mannequin = mannequin
        if "light_blockout" in req:
            from ..core.types import LightBlockoutConfig

            lb = config.light_blockout or LightBlockoutConfig(world_dir=effective_key_dir)
            outputs.light_blockout = draw_light_blockout_overlay(mannequin, cam, lb)
            if outputs.light_blockout_info is None:
                outputs.light_blockout_info = resolve_light_blockout(lb, cam)

    # 2. OpenPose
    if "openpose" in req:
        outputs.openpose = _render_openpose(posed_chars, cam)

    # 3. Depth map (bright = closer, 0 = background; standard ControlNet / Depth convention)
    if "depth" in req:
        depth_img = np.zeros((h, w), dtype=np.uint8)
        if np.any(mask):
            valid_z = zbuf[mask]
            z_min = float(np.min(valid_z))
            z_max = float(np.max(valid_z))
            span = max(0.25, z_max - z_min)
            norm_d = np.clip(1.0 - (zbuf - z_min) / span, 0.0, 1.0)
            depth_img[mask] = np.clip(35.0 + norm_d[mask] * 220.0, 0, 255).astype(np.uint8)
        outputs.depth = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2BGR)

    # 4. Normal map (OpenCV BGR encoding of RGB=(nx*0.5+0.5, ny*0.5+0.5, (-nz)*0.5+0.5))
    if "normal" in req:
        normal_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        normal_bgr[:, :, 0] = 255
        normal_bgr[:, :, 1] = 128
        normal_bgr[:, :, 2] = 128
        if np.any(mask):
            r_ch = np.clip((nbuf[:, :, 0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            g_ch = np.clip((nbuf[:, :, 1] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            b_ch = np.clip(((-nbuf[:, :, 2]) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            normal_bgr[mask, 2] = r_ch[mask]
            normal_bgr[mask, 1] = g_ch[mask]
            normal_bgr[mask, 0] = b_ch[mask]
        outputs.normal = normal_bgr

    # 5. Silhouette + perspective ground grid + eye-level horizon line
    if "silhouette" in req:
        sil = np.full((h, w, 3), 240, dtype=np.uint8)
        _draw_ground_grid(
            sil,
            cam,
            config.grid_extent_m,
            config.grid_step_m,
            line_color=(188, 194, 202),
            axis_color=(125, 138, 158),
            horizon_color=(70, 95, 210),
        )
        sil[mask] = (28, 30, 36)
        outputs.silhouette = sil

    # 6. Auto-Rig Bridge JSON
    if "rig_json" in req:
        rig_data = export_rig_from_pose(posed_chars, cam)
        if outputs.light_blockout_info is not None:
            rig_data["light_blockout"] = outputs.light_blockout_info
        outputs.rig_data = rig_data

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}
        for name, img in (
            ("mannequin", outputs.mannequin),
            ("openpose", outputs.openpose),
            ("depth", outputs.depth),
            ("normal", outputs.normal),
            ("silhouette", outputs.silhouette),
            ("light_blockout", outputs.light_blockout),
        ):
            if img is not None:
                p = save_image(out_path / f"{name}.png", img)
                saved[name] = str(p)
        if outputs.rig_data is not None:
            from ..core.config import dump_manifest

            rp = dump_manifest(out_path / "rig.json", outputs.rig_data)
            saved["rig_json"] = str(rp)
        outputs.saved_paths = saved

    return outputs
