"""Auto-Rig Bridge: projects 3D skeleton poses into ready-to-use 2D CineForge rig JSON."""

from __future__ import annotations

from typing import Any

import numpy as np

from .camera3d import Camera3D
from .skeleton import PosedCharacter


def _clamp_pt(x: float, y: float, w: int, h: int) -> list[int]:
    return [int(round(np.clip(x, 0, w - 1))), int(round(np.clip(y, 0, h - 1)))]


def _capsule_polygon(
    p0: tuple[float, float],
    p1: tuple[float, float],
    r0: float,
    r1: float,
    w: int,
    h: int,
    pad_scale: float = 1.45,
) -> list[list[int]]:
    """Build an 8-point oriented capsule polygon around a 2D limb segment."""
    a = np.array(p0, dtype=np.float64)
    b = np.array(p1, dtype=np.float64)
    v = b - a
    length = float(np.linalg.norm(v))
    if length < 1e-3:
        d = np.array([1.0, 0.0], dtype=np.float64)
    else:
        d = v / length
    n = np.array([-d[1], d[0]], dtype=np.float64)
    rr0 = max(14.0, r0 * pad_scale)
    rr1 = max(12.0, r1 * pad_scale)

    pts = [
        a - d * (rr0 * 0.65) + n * (rr0 * 0.65),
        a + n * rr0,
        b + n * rr1,
        b + d * (rr1 * 0.65) + n * (rr1 * 0.65),
        b + d * (rr1 * 0.65) - n * (rr1 * 0.65),
        b - n * rr1,
        a - n * rr0,
        a - d * (rr0 * 0.65) - n * (rr0 * 0.65),
    ]
    return [_clamp_pt(float(p[0]), float(p[1]), w, h) for p in pts]


def _circle_polygon(
    center: tuple[float, float],
    rx: float,
    ry: float,
    w: int,
    h: int,
    sides: int = 12,
) -> list[list[int]]:
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    return [
        _clamp_pt(center[0] + rx * float(np.cos(a)), center[1] + ry * float(np.sin(a)), w, h)
        for a in angles
    ]


def export_rig_from_pose(
    posed_characters: list[PosedCharacter],
    cam: Camera3D,
) -> dict[str, Any]:
    """
    Project 3D character skeletons into exact 2D pixel pivots, polygons, facial boxes,
    and ground-contact shadow ellipses for direct consumption by `cineforge.rig2d`.
    """
    w, h = cam.width, cam.height
    result: dict[str, Any] = {
        "schema_version": "7.0",
        "resolution": [w, h],
        "camera": {
            "position": [round(float(v), 4) for v in cam.position],
            "target": [round(float(v), 4) for v in cam.target],
            "focal_mm": round(float(cam.focal_mm), 2),
            "horizon_y": round(float(cam.horizon_y_px()), 1),
        },
        "characters": {},
    }

    for char in posed_characters:
        proj: dict[str, tuple[float, float, float]] = {
            k: cam.project_point(v) for k, v in char.joints_world.items()
        }
        s = char.height_scale
        hs = char.proportions.get("head_scale", 1.0) * s
        th = char.proportions.get("thickness", 1.0) * s

        def xy(name: str) -> tuple[float, float]:
            u, v, _ = proj[name]
            return (float(np.clip(u, 0, w - 1)), float(np.clip(v, 0, h - 1)))

        def rad(meters: float, name: str) -> float:
            _, _, z = proj[name]
            return cam.project_radius_px(meters, max(0.2, z))

        head_c = xy("head")
        head_rx = max(22.0, rad(0.115 * hs, "head"))
        head_ry = max(28.0, rad(0.145 * hs, "head"))
        neck_xy = xy("neck")
        waist_xy = xy("spine_lower")

        # Facial landmarks
        l_eye, r_eye = xy("l_eye"), xy("r_eye")
        eye_cx = 0.5 * (l_eye[0] + r_eye[0])
        eye_cy = 0.5 * (l_eye[1] + r_eye[1])
        eye_rx = max(14.0, abs(l_eye[0] - r_eye[0]) * 1.15 + head_rx * 0.25)
        eye_ry = max(8.0, head_ry * 0.22)

        nose_xy = xy("nose")
        mouth_cx = 0.65 * nose_xy[0] + 0.35 * neck_xy[0]
        mouth_cy = nose_xy[1] + head_ry * 0.34
        mouth_rx = max(12.0, head_rx * 0.42)
        mouth_ry = max(10.0, head_ry * 0.28)

        align_w = int(round(max(44.0, head_rx * 2.3)))
        align_y_top = int(round(np.clip(eye_cy - head_ry * 1.15, 0, h - 24)))
        align_y_bot = int(round(np.clip(min(mouth_cy - mouth_ry * 1.15, eye_cy + head_ry * 0.25), align_y_top + 20, h - 1)))
        align_h = max(20, align_y_bot - align_y_top)
        align_x = int(round(np.clip(eye_cx - align_w * 0.5, 0, w - align_w)))
        align_y = align_y_top

        # Ground contact shadow ellipse
        l_ft, r_ft = xy("l_foot"), xy("r_foot")
        l_an, r_an = xy("l_ankle"), xy("r_ankle")
        foot_xs = [l_ft[0], r_ft[0], l_an[0], r_an[0]]
        foot_ys = [l_ft[1], r_ft[1], l_an[1], r_an[1]]
        sh_cx = float(np.mean(foot_xs))
        sh_cy = float(np.max(foot_ys)) + 4.0
        sh_rx = max(36.0, (max(foot_xs) - min(foot_xs)) * 0.72 + rad(0.22 * s, "l_ankle"))
        sh_ry = max(14.0, sh_rx * 0.26)

        # Limb polygons (both full-arm and segmented upper/forearm for v7.0 hierarchical rig)
        r_sh, r_el, r_wr, r_ha = xy("r_shoulder"), xy("r_elbow"), xy("r_wrist"), xy("r_hand")
        l_sh, l_el, l_wr, l_ha = xy("l_shoulder"), xy("l_elbow"), xy("l_wrist"), xy("l_hand")
        r_hi, r_kn, r_an_xy = xy("r_hip"), xy("r_knee"), xy("r_ankle")
        l_hi, l_kn, l_an_xy = xy("l_hip"), xy("l_knee"), xy("l_ankle")

        char_rig: dict[str, Any] = {
            "waist_y": int(round(waist_xy[1])),
            "waist_pivot": _clamp_pt(*waist_xy, w, h),
            "neck_pivot": _clamp_pt(*neck_xy, w, h),
            "r_shoulder_pivot": _clamp_pt(*r_sh, w, h),
            "r_elbow_pivot": _clamp_pt(*r_el, w, h),
            "r_wrist_pivot": _clamp_pt(*r_wr, w, h),
            "l_shoulder_pivot": _clamp_pt(*l_sh, w, h),
            "l_elbow_pivot": _clamp_pt(*l_el, w, h),
            "l_wrist_pivot": _clamp_pt(*l_wr, w, h),
            "r_hip_pivot": _clamp_pt(*r_hi, w, h),
            "r_knee_pivot": _clamp_pt(*r_kn, w, h),
            "l_hip_pivot": _clamp_pt(*l_hi, w, h),
            "l_knee_pivot": _clamp_pt(*l_kn, w, h),
            # Polygons
            "head_poly": _circle_polygon((head_c[0], head_c[1] - head_ry * 0.10), head_rx * 1.25, head_ry * 1.25, w, h),
            "collar_poly": _circle_polygon(neck_xy, head_rx * 1.15, max(14.0, head_ry * 0.38), w, h, sides=8),
            "r_upper_arm_poly": _capsule_polygon(r_sh, r_el, rad(0.055 * th, "r_shoulder"), rad(0.045 * th, "r_elbow"), w, h),
            "r_forearm_poly": _capsule_polygon(r_el, r_ha, rad(0.045 * th, "r_elbow"), rad(0.038 * th, "r_wrist"), w, h),
            "l_upper_arm_poly": _capsule_polygon(l_sh, l_el, rad(0.055 * th, "l_shoulder"), rad(0.045 * th, "l_elbow"), w, h),
            "l_forearm_poly": _capsule_polygon(l_el, l_ha, rad(0.045 * th, "l_elbow"), rad(0.038 * th, "l_wrist"), w, h),
            "r_leg_poly": _capsule_polygon(r_hi, r_an_xy, rad(0.085 * th, "r_hip"), rad(0.055 * th, "r_ankle"), w, h),
            "l_leg_poly": _capsule_polygon(l_hi, l_an_xy, rad(0.085 * th, "l_hip"), rad(0.055 * th, "l_ankle"), w, h),
            # Facial & shadow boxes
            "align_box": [align_x, align_y, align_w, align_h],
            "eyes_ellipse": [int(round(eye_cx)), int(round(eye_cy)), int(round(eye_rx)), int(round(eye_ry))],
            "mouth_ellipse": [int(round(mouth_cx)), int(round(mouth_cy)), int(round(mouth_rx)), int(round(mouth_ry))],
            "shadow_ellipse": [int(round(sh_cx)), int(round(sh_cy)), int(round(sh_rx)), int(round(sh_ry))],
            # Full 2D joint projection table for custom AI tooling
            "joints_2d": {
                k: [round(float(u), 1), round(float(v), 1), round(float(z), 4)]
                for k, (u, v, z) in proj.items()
            },
        }
        result["characters"][char.name] = char_rig

    return result
