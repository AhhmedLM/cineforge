"""Native HingedPlane / Prop3D perspective swings (with 3D edge thickness & dynamic normals) and directional motion blur."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..cinema.motion import KeyframeTrack
from ..core.image_io import _alpha_bbox
from ..core.types import ValidationError


@dataclass
class HingedFrameState:
    """Per-frame output of a HingedPlane / Prop3D evaluation."""

    rgba: np.ndarray            # uint8 (H, W, 4)
    depth_map: np.ndarray       # float32 (H, W) in [0, 1]
    normal_map: np.ndarray      # float32 (H, W, 3) unit vectors
    quad: np.ndarray            # float32 (4, 2) [TL, TR, BR, BL]
    far_edge: tuple[tuple[float, float], tuple[float, float]]
    far_edge_vel_px_per_frame: tuple[float, float]
    angle_deg: float
    progress: float


def apply_directional_motion_blur(
    rgba: np.ndarray,
    vx_px: float,
    vy_px: float,
    shutter_fraction: float = 0.5,
    min_speed_px: float = 6.0,
    max_blur_px: float = 28.0,
) -> np.ndarray:
    """
    Apply velocity-driven directional motion blur to an isolated RGBA layer strictly in
    premultiplied alpha space (zero dark edge halos, zero background smearing).
    """
    speed = math.hypot(float(vx_px), float(vy_px))
    if speed < float(min_speed_px) or shutter_fraction <= 1e-4:
        return rgba

    blur_len = min(float(max_blur_px), speed * float(shutter_fraction))
    if blur_len < 1.5:
        return rgba

    box = _alpha_bbox(rgba[:, :, 3], pad=2)
    if box is None:
        return rgba

    h, w = rgba.shape[:2]
    pad = int(math.ceil(blur_len * 0.6)) + 3
    x0 = max(0, box[0] - pad)
    y0 = max(0, box[1] - pad)
    x1 = min(w, box[2] + pad)
    y1 = min(h, box[3] + pad)

    # Build normalized 1D directional line kernel
    ksize = max(3, int(round(blur_len)) | 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    c = ksize // 2
    ux = float(vx_px) / max(1e-6, speed)
    uy = float(vy_px) / max(1e-6, speed)
    half = (ksize - 1) * 0.5
    p0 = (int(round(c - ux * half)), int(round(c - uy * half)))
    p1 = (int(round(c + ux * half)), int(round(c + uy * half)))
    cv2.line(kernel, p0, p1, 1.0, 1, cv2.LINE_AA)
    ksum = float(np.sum(kernel))
    if ksum <= 1e-6:
        return rgba
    kernel /= ksum

    sub = rgba[y0:y1, x0:x1].astype(np.float32)
    a = sub[:, :, 3:4] * (1.0 / 255.0)
    premul = np.empty_like(sub)
    premul[:, :, :3] = sub[:, :, :3] * a
    premul[:, :, 3:4] = sub[:, :, 3:4]

    blurred = cv2.filter2D(premul, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    ba = np.clip(blurred[:, :, 3:4], 0.0, 255.0)
    ba_norm = np.maximum(ba * (1.0 / 255.0), 1e-5)
    roi_out = np.empty_like(rgba[y0:y1, x0:x1])
    roi_out[:, :, :3] = np.clip(blurred[:, :, :3] / ba_norm, 0, 255).astype(np.uint8)
    roi_out[:, :, 3:4] = ba.astype(np.uint8)
    roi_out[roi_out[:, :, 3] == 0, :3] = 0

    out = np.zeros_like(rgba)
    out[y0:y1, x0:x1] = roi_out
    return out


def _warp_premul_perspective(
    src_rgba: np.ndarray,
    src_quad: np.ndarray,
    dst_quad: np.ndarray,
    out_size: tuple[int, int],
) -> np.ndarray:
    """Warp an RGBA image with a perspective homography in premultiplied alpha space."""
    w, h = out_size
    sub = src_rgba.astype(np.float32)
    a = sub[:, :, 3:4] * (1.0 / 255.0)
    premul = np.empty_like(sub)
    premul[:, :, :3] = sub[:, :, :3] * a
    premul[:, :, 3:4] = sub[:, :, 3:4]

    H_mat = cv2.getPerspectiveTransform(src_quad.astype(np.float32), dst_quad.astype(np.float32))
    warped = cv2.warpPerspective(
        premul,
        H_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
    wa_norm = np.maximum(wa * (1.0 / 255.0), 1e-5)
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(warped[:, :, :3] / wa_norm, 0, 255).astype(np.uint8)
    out[:, :, 3:4] = wa.astype(np.uint8)
    out[out[:, :, 3] == 0, :3] = 0
    return out


class HingedPlane:
    """
    Native 3D/2.5D hinged door, window, or gate plane:
      - `quad_morph` mode: smoothly interpolates start_quad -> end_quad (with optional circular `arc_bulge`)
      - `hinge_3d` mode: true 3D rotation around hinge_edge (left/right/top/bottom) projected via perspective
      - Renders realistic 3D edge thickness strip (`edge_thickness_px` + `edge_texture` or `edge_color_bgr`)
      - Dynamically updates surface normal & depth maps as the plane rotates
      - Exposes `far_edge` coordinates for unified `light_sweep_anchor` portals
    """

    def __init__(
        self,
        src_rgba: np.ndarray,
        cfg: dict[str, Any],
        canvas_size: tuple[int, int],
        edge_texture_bgr: np.ndarray | None = None,
        fallback_keyframes: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.src_rgba = src_rgba
        self.canvas_w, self.canvas_h = int(canvas_size[0]), int(canvas_size[1])
        self.cfg = dict(cfg)
        self.mode = str(cfg.get("mode", "quad_morph")).lower()
        self.hinge_edge = str(cfg.get("hinge_edge", "left")).lower()
        self.edge_thickness_px = float(cfg.get("edge_thickness_px", 0.0))
        self.edge_texture_bgr = edge_texture_bgr
        ecol = cfg.get("edge_color_bgr", (42, 62, 88))
        self.edge_color_bgr = (int(ecol[0]), int(ecol[1]), int(ecol[2]))
        self.arc_bulge = float(cfg.get("arc_bulge", 0.0))
        self.focal_px = float(cfg.get("focal_mm", 45.0)) / 36.0 * float(self.canvas_w)
        self.max_angle_deg = float(cfg.get("max_angle_deg", 75.0))

        sh, sw = src_rgba.shape[:2]
        src_q_raw = cfg.get("source_quad")
        if src_q_raw is not None:
            self.src_quad = np.array(src_q_raw, dtype=np.float32)
        else:
            # Tight alpha bounding box of the door sprite
            box = _alpha_bbox(src_rgba[:, :, 3], pad=0)
            if box is not None:
                x0, y0, x1, y1 = box
                self.src_quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
            else:
                self.src_quad = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)

        start_raw = cfg.get("start_quad") or cfg.get("rest_quad")
        if start_raw is None:
            self.start_quad = self.src_quad.copy()
        else:
            self.start_quad = np.array(start_raw, dtype=np.float32)
        if self.start_quad.shape != (4, 2):
            raise ValidationError("HingedPlane start_quad/rest_quad must have shape (4, 2) [TL, TR, BR, BL]")

        end_raw = cfg.get("end_quad")
        if end_raw is not None:
            self.end_quad = np.array(end_raw, dtype=np.float32)
            if self.end_quad.shape != (4, 2):
                raise ValidationError("HingedPlane end_quad must have shape (4, 2) [TL, TR, BR, BL]")
        else:
            self.end_quad = self.start_quad.copy()

        # Resolve progress / angle KeyframeTrack
        kf_sources: dict[str, list[dict[str, Any]]] = {}
        if fallback_keyframes:
            kf_sources.update(fallback_keyframes)
        if isinstance(cfg.get("keyframes"), dict):
            kf_sources.update(cfg["keyframes"])
        if isinstance(cfg.get("progress_keyframes"), list):
            kf_sources["progress"] = cfg["progress_keyframes"]
        if isinstance(cfg.get("angle_keyframes"), list):
            kf_sources["angle_deg"] = cfg["angle_keyframes"]

        self.progress_track = (
            KeyframeTrack(kf_sources["progress"]) if "progress" in kf_sources else None
        )
        self.angle_track = (
            KeyframeTrack(kf_sources["angle_deg"]) if "angle_deg" in kf_sources else None
        )

    def _compute_quad_and_angle(self, t: float) -> tuple[np.ndarray, float, float]:
        if self.mode == "hinge_3d":
            if self.angle_track is not None:
                angle = self.angle_track.evaluate(t)
                prog = abs(angle) / max(1.0, abs(self.max_angle_deg))
            elif self.progress_track is not None:
                prog = self.progress_track.evaluate(t)
                angle = prog * self.max_angle_deg
            else:
                angle, prog = 0.0, 0.0
            quad = self._project_hinge_3d(angle)
            return quad, float(angle), float(prog)

        # quad_morph mode
        if self.progress_track is not None:
            prog = self.progress_track.evaluate(t)
        elif self.angle_track is not None:
            prog = self.angle_track.evaluate(t) / max(1.0, abs(self.max_angle_deg))
        else:
            prog = 0.0
        quad = self.start_quad * (1.0 - prog) + self.end_quad * prog
        if abs(self.arc_bulge) > 1e-4:
            # Subtle circular perspective arc bulge on the swinging far edge at mid-swing
            bulge = math.sin(math.pi * float(np.clip(prog, 0.0, 1.0))) * self.arc_bulge
            if self.hinge_edge == "left":
                quad[1, 1] -= bulge
                quad[2, 1] += bulge
            elif self.hinge_edge == "right":
                quad[0, 1] -= bulge
                quad[3, 1] += bulge
            elif self.hinge_edge == "top":
                quad[2, 0] += bulge
                quad[3, 0] -= bulge
            elif self.hinge_edge == "bottom":
                quad[0, 0] -= bulge
                quad[1, 0] += bulge
        angle = prog * self.max_angle_deg
        return quad.astype(np.float32), float(angle), float(prog)

    def _project_hinge_3d(self, angle_deg: float) -> np.ndarray:
        """Rotate rest quad in 3D around its hinge edge and project with pinhole perspective."""
        q = self.start_quad.astype(np.float64)
        cx, cy = self.canvas_w * 0.5, self.canvas_h * 0.5
        f = max(200.0, self.focal_px)
        z0 = f  # reference depth where 1 unit == 1 pixel

        rad = math.radians(angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        out = q.copy()

        if self.hinge_edge in ("left", "right"):
            hinge_idxs = (0, 3) if self.hinge_edge == "left" else (1, 2)
            far_idxs = (1, 2) if self.hinge_edge == "left" else (0, 3)
            sign = 1.0 if self.hinge_edge == "left" else -1.0
            for hi, fi in zip(hinge_idxs, far_idxs):
                hx, hy = q[hi, 0], q[hi, 1]
                fx, fy = q[fi, 0], q[fi, 1]
                w_span = fx - hx
                # Rotate horizontal arm w_span around vertical hinge line at (hx, z0)
                nx_3d = hx + w_span * c
                nz_3d = max(f * 0.18, z0 - sign * w_span * s)
                scale = z0 / nz_3d
                out[fi, 0] = cx + (nx_3d - cx) * scale
                out[fi, 1] = cy + (fy - cy) * scale
        else:
            hinge_idxs = (0, 1) if self.hinge_edge == "top" else (3, 2)
            far_idxs = (3, 2) if self.hinge_edge == "top" else (0, 1)
            sign = 1.0 if self.hinge_edge == "top" else -1.0
            for hi, fi in zip(hinge_idxs, far_idxs):
                hx, hy = q[hi, 0], q[hi, 1]
                fx, fy = q[fi, 0], q[fi, 1]
                h_span = fy - hy
                ny_3d = hy + h_span * c
                nz_3d = max(f * 0.18, z0 - sign * h_span * s)
                scale = z0 / nz_3d
                out[fi, 0] = cx + (fx - cx) * scale
                out[fi, 1] = cy + (ny_3d - cy) * scale

        return out.astype(np.float32)

    def _far_edge_points(self, quad: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.hinge_edge == "left":
            return ((float(quad[1, 0]), float(quad[1, 1])), (float(quad[2, 0]), float(quad[2, 1])))
        if self.hinge_edge == "right":
            return ((float(quad[0, 0]), float(quad[0, 1])), (float(quad[3, 0]), float(quad[3, 1])))
        if self.hinge_edge == "top":
            return ((float(quad[3, 0]), float(quad[3, 1])), (float(quad[2, 0]), float(quad[2, 1])))
        return ((float(quad[0, 0]), float(quad[0, 1])), (float(quad[1, 0]), float(quad[1, 1])))

    def _render_edge_strip(
        self,
        canvas_rgba: np.ndarray,
        quad: np.ndarray,
        angle_deg: float,
    ) -> np.ndarray:
        """Render visible 3D thickness strip along the swinging edge."""
        if self.edge_thickness_px <= 0.5:
            return canvas_rgba
        vis_factor = abs(math.sin(math.radians(angle_deg)))
        eff_thick = self.edge_thickness_px * vis_factor
        if eff_thick < 0.8:
            return canvas_rgba

        p0, p1 = self._far_edge_points(quad)
        # Outward horizontal/vertical extrusion offset away from hinge center
        q_center = np.mean(quad, axis=0)
        e_mid = np.array([0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])], dtype=np.float32)
        out_vec = e_mid - q_center
        n_v = float(np.linalg.norm(out_vec))
        if n_v < 1e-4:
            out_dir = np.array([1.0, 0.0], dtype=np.float32)
        else:
            out_dir = out_vec / n_v
        dx, dy = float(out_dir[0] * eff_thick), float(out_dir[1] * eff_thick)

        edge_quad = np.array(
            [
                [p0[0], p0[1]],
                [p0[0] + dx, p0[1] + dy],
                [p1[0] + dx, p1[1] + dy],
                [p1[0], p1[1]],
            ],
            dtype=np.float32,
        )

        if self.edge_texture_bgr is not None:
            th, tw = self.edge_texture_bgr.shape[:2]
            tex_rgba = np.concatenate(
                [self.edge_texture_bgr, np.full((th, tw, 1), 255, dtype=np.uint8)], axis=2
            )
            src_q = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
            strip = _warp_premul_perspective(tex_rgba, src_q, edge_quad, (self.canvas_w, self.canvas_h))
        else:
            strip = np.zeros((self.canvas_h, self.canvas_w, 4), dtype=np.uint8)
            cv2.fillConvexPoly(
                strip,
                np.round(edge_quad).astype(np.int32),
                (*self.edge_color_bgr, 255),
                cv2.LINE_AA,
            )

        # Composite strip cleanly underneath/adjacent to door face
        sa = strip[:, :, 3:4].astype(np.float32) / 255.0
        da = canvas_rgba[:, :, 3:4].astype(np.float32) / 255.0
        out = canvas_rgba.copy()
        # Draw strip where door face is transparent (so edge extends cleanly without overwriting face art)
        edge_vis = sa * (1.0 - da)
        out_rgb = canvas_rgba[:, :, :3].astype(np.float32) * (1.0 - edge_vis) + strip[:, :, :3].astype(np.float32) * edge_vis
        out_a = np.clip(da + edge_vis, 0.0, 1.0)
        out[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        out[:, :, 3:4] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        return out

    def render_at(self, t: float, fps: int = 24) -> HingedFrameState:
        """Render the HingedPlane at time t, returning RGBA, rotated normals, depth, and far-edge anchor."""
        dt = 1.0 / max(1.0, float(fps))
        quad, angle_deg, prog = self._compute_quad_and_angle(t)
        quad_prev, _, _ = self._compute_quad_and_angle(max(0.0, t - dt))

        rgba = _warp_premul_perspective(self.src_rgba, self.src_quad, quad, (self.canvas_w, self.canvas_h))
        rgba = self._render_edge_strip(rgba, quad, angle_deg)

        # Dynamically rotated plane normal & depth gradient matching hinge swing angle
        rad = math.radians(angle_deg)
        if self.hinge_edge == "left":
            nx, ny, nz = math.sin(rad), 0.0, math.cos(rad)
        elif self.hinge_edge == "right":
            nx, ny, nz = -math.sin(rad), 0.0, math.cos(rad)
        elif self.hinge_edge == "top":
            nx, ny, nz = 0.0, -math.sin(rad), math.cos(rad)
        else:
            nx, ny, nz = 0.0, math.sin(rad), math.cos(rad)
        nz = max(0.12, abs(nz))
        norm_len = math.sqrt(nx * nx + ny * ny + nz * nz)
        normal_map = np.empty((self.canvas_h, self.canvas_w, 3), dtype=np.float32)
        normal_map[:, :, 0] = nx / norm_len
        normal_map[:, :, 1] = ny / norm_len
        normal_map[:, :, 2] = nz / norm_len

        alpha_mask = (rgba[:, :, 3] > 10).astype(np.float32)
        # Depth varies across the door from hinge (0.5) toward swinging edge
        xs = np.linspace(0.0, 1.0, self.canvas_w, dtype=np.float32)[None, :]
        depth_ramp = np.clip(0.5 + 0.25 * math.sin(rad) * (xs - 0.5), 0.05, 0.95)
        depth_map = (np.broadcast_to(depth_ramp, (self.canvas_h, self.canvas_w)) * alpha_mask).astype(np.float32)

        fe_now = self._far_edge_points(quad)
        fe_prev = self._far_edge_points(quad_prev)
        mid_now = (0.5 * (fe_now[0][0] + fe_now[1][0]), 0.5 * (fe_now[0][1] + fe_now[1][1]))
        mid_prev = (0.5 * (fe_prev[0][0] + fe_prev[1][0]), 0.5 * (fe_prev[0][1] + fe_prev[1][1]))
        vel = (mid_now[0] - mid_prev[0], mid_now[1] - mid_prev[1])

        return HingedFrameState(
            rgba=rgba,
            depth_map=depth_map,
            normal_map=normal_map,
            quad=quad,
            far_edge=fe_now,
            far_edge_vel_px_per_frame=vel,
            angle_deg=angle_deg,
            progress=prog,
        )
