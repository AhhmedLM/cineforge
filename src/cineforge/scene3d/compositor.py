"""Multi-plane 2.5D/3D Scene Compositor with parallax camera, synced shadows, depth compositing, and motion blur."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..core.image_io import composite_over_bgr, transform_rgba
from ..core.types import LightSpec
from .gpu_backend import GPUContext
from .hinged import apply_directional_motion_blur
from .lighting import apply_volumetric_shafts, render_cast_shadows


@dataclass
class SceneLayer:
    """A single positioned 2.5D/3D plane inside the scene."""

    name: str
    image: np.ndarray  # BGR for background or BGRA for foreground/props
    z_depth: float  # 1.0 = far background, smaller = closer to camera (e.g., 0.5 char, 0.25 fg prop)
    depth_map: np.ndarray
    normal_map: np.ndarray
    opacity: float = 1.0
    offset_xy: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    rotation_deg: float = 0.0
    pivot_xy: tuple[float, float] | None = None
    casts_shadow: bool = False
    ground_y: float | None = None
    motion_blur_vel: tuple[float, float] = (0.0, 0.0)
    motion_blur_cfg: dict[str, Any] = field(default_factory=dict)


def _lights_are_static(lights: list[LightSpec]) -> bool:
    for lt in lights:
        if lt.flicker_amp > 1e-6 or lt.keyframes or lt.sweep_anchor or lt.portal_quad:
            return False
    return True


class Scene3DCompositor:
    """
    Composites background + multiple Z-sorted (or per-pixel depth-buffered) characters/props
    under a virtual 3D camera with parallax, 3D relighting, synced cast shadows, and volumetric shafts.
    """

    def __init__(
        self,
        width: int,
        height: int,
        lights: list[LightSpec] | None = None,
        lighting_strength: float = 1.0,
        backend: str = "cpu",
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.lights = list(lights or [])
        self.lighting_strength = float(lighting_strength)
        prefer_gpu = backend in {"gpu", "auto"}
        self.gpu = GPUContext(self.width, self.height, prefer_gpu=prefer_gpu)
        self._static_bg_cache: tuple[int, np.ndarray] | None = None

    def close(self) -> None:
        self.gpu.release()

    def _apply_parallax_warp(
        self,
        img: np.ndarray,
        z_depth: float,
        zoom: float,
        pan_x: float,
        pan_y: float,
        roll_deg: float,
        parallax_strength: float,
        border_mode: int,
        border_val: tuple[int, ...] = (0, 0, 0, 0),
    ) -> np.ndarray:
        """Apply camera transform scaled by layer depth for authentic 3D parallax."""
        h, w = img.shape[:2]
        depth_factor = 1.0 + (1.0 - float(np.clip(z_depth, 0.1, 1.5))) * float(parallax_strength)
        eff_zoom = max(0.5, 1.0 + (zoom - 1.0) * depth_factor)

        tx = -(pan_x - 0.5) * w * depth_factor
        ty = -(pan_y - 0.5) * h * depth_factor

        cx_in, cy_in = w * 0.5, h * 0.5
        cx_out, cy_out = self.width * 0.5, self.height * 0.5
        sx = (self.width / float(w)) * eff_zoom
        sy = (self.height / float(h)) * eff_zoom

        rad = math.radians(-roll_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        m_mat = np.array(
            [
                [ca * sx, -sa * sy, cx_out + tx * sx - (ca * sx * cx_in - sa * sy * cy_in)],
                [sa * sx, ca * sy, cy_out + ty * sy - (sa * sx * cx_in + ca * sy * cy_in)],
            ],
            dtype=np.float32,
        )
        return cv2.warpAffine(
            img,
            m_mat,
            (self.width, self.height),
            flags=cv2.INTER_CUBIC,
            borderMode=border_mode,
            borderValue=border_val,
        )

    @staticmethod
    def _transform_layer_rgba(layer: SceneLayer) -> np.ndarray:
        """Apply layer translation, rotation, scale, and optional directional motion blur."""
        rgba = layer.image
        ox, oy = float(layer.offset_xy[0]), float(layer.offset_xy[1])
        sc = float(layer.scale)
        rot = float(layer.rotation_deg)

        if abs(rot) > 1e-3 or abs(sc - 1.0) > 1e-4 or abs(ox) > 1e-3 or abs(oy) > 1e-3:
            h, w = rgba.shape[:2]
            piv = layer.pivot_xy if layer.pivot_xy is not None else (w * 0.5, h * 0.5)
            rgba = transform_rgba(rgba, piv, angle_deg=rot, tx=ox, ty=oy, sx=sc, sy=sc)
        else:
            rgba = rgba.copy()

        mb = layer.motion_blur_cfg or {}
        if mb.get("enabled", False):
            vx, vy = layer.motion_blur_vel
            rgba = apply_directional_motion_blur(
                rgba,
                vx_px=vx,
                vy_px=vy,
                shutter_fraction=float(mb.get("shutter_angle", 180.0)) / 360.0,
                min_speed_px=float(mb.get("min_speed_px", 6.0)),
                max_blur_px=float(mb.get("max_blur_px", 28.0)),
            )
        return rgba

    def compose_frame(
        self,
        bg_layer: SceneLayer,
        fg_layers: list[SceneLayer],
        t: float,
        zoom: float = 1.0,
        pan_x: float = 0.5,
        pan_y: float = 0.5,
        roll_deg: float = 0.0,
        parallax_strength: float = 0.35,
        frame_lights: list[LightSpec] | None = None,
        prop_anchors: dict[str, Any] | None = None,
        depth_composite: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Render a single composited & 3D-lit frame at (self.width, self.height).

        Returns:
            (frame_bgr [H,W,3] uint8, composite_depth [H,W] float32 in 0..1)
        """
        active_lights = frame_lights if frame_lights is not None else self.lights

        # 1. Relight background plate (cached when lights are completely static!)
        bg_bgr = bg_layer.image
        if active_lights and self.lighting_strength > 1e-5:
            if frame_lights is None and _lights_are_static(active_lights) and not prop_anchors:
                cache_key = id(bg_layer.image)
                if self._static_bg_cache is not None and self._static_bg_cache[0] == cache_key:
                    bg_bgr = self._static_bg_cache[1].copy()
                else:
                    relit = self.gpu.relight(
                        bg_bgr,
                        bg_layer.normal_map,
                        bg_layer.depth_map,
                        active_lights,
                        t=0.0,
                        alpha=None,
                        strength=self.lighting_strength,
                        prop_anchors=None,
                    )
                    self._static_bg_cache = (cache_key, relit)
                    bg_bgr = relit.copy()
            else:
                bg_bgr = self.gpu.relight(
                    bg_bgr,
                    bg_layer.normal_map,
                    bg_layer.depth_map,
                    active_lights,
                    t=t,
                    alpha=None,
                    strength=self.lighting_strength,
                    prop_anchors=prop_anchors,
                )

        # 2. Pre-transform foreground layers so cast shadows track exact layer offsets/motion!
        sorted_fg = sorted(fg_layers, key=lambda ly: ly.z_depth, reverse=True)
        prepped: list[tuple[SceneLayer, np.ndarray]] = []
        shadow_alphas: list[np.ndarray] = []
        shadow_ground_ys: list[float | None] = []

        for layer in sorted_fg:
            rgba = self._transform_layer_rgba(layer)
            if active_lights and self.lighting_strength > 1e-5:
                # Transform layer depth/normal maps if offset shifted significantly
                l_depth = layer.depth_map
                l_norm = layer.normal_map
                ox, oy = float(layer.offset_xy[0]), float(layer.offset_xy[1])
                if abs(ox) > 1.0 or abs(oy) > 1.0:
                    m_off = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy]], dtype=np.float32)
                    l_depth = cv2.warpAffine(l_depth, m_off, (l_depth.shape[1], l_depth.shape[0]), borderValue=0.0)
                    l_norm = cv2.warpAffine(l_norm, m_off, (l_norm.shape[1], l_norm.shape[0]), borderValue=(0.0, 0.0, 1.0))

                rgba[:, :, :3] = self.gpu.relight(
                    rgba[:, :, :3],
                    l_norm,
                    l_depth,
                    active_lights,
                    t=t,
                    alpha=rgba[:, :, 3],
                    strength=self.lighting_strength,
                    prop_anchors=prop_anchors,
                )
            if layer.casts_shadow and rgba.shape[2] == 4:
                shadow_alphas.append(rgba[:, :, 3])
                shadow_ground_ys.append(layer.ground_y)
            prepped.append((layer, rgba))

        # Project cast shadows onto background using transformed layer alphas & ground_y!
        if shadow_alphas and active_lights:
            bg_bgr = render_cast_shadows(
                bg_bgr,
                shadow_alphas,
                active_lights,
                t=t,
                shadow_ground_ys=shadow_ground_ys,
            )

        # Apply camera parallax warp to background and background depth
        frame = self._apply_parallax_warp(
            bg_bgr,
            bg_layer.z_depth,
            zoom,
            pan_x,
            pan_y,
            roll_deg,
            parallax_strength,
            border_mode=cv2.BORDER_REPLICATE,
        )
        comp_depth = self._apply_parallax_warp(
            bg_layer.depth_map,
            bg_layer.z_depth,
            zoom,
            pan_x,
            pan_y,
            roll_deg,
            parallax_strength,
            border_mode=cv2.BORDER_REPLICATE,
        )

        # 3. Composite foreground layers
        fg_zbuf = np.zeros((self.height, self.width), dtype=np.float32) if depth_composite else None
        for layer, rgba in prepped:
            warped_rgba = self._apply_parallax_warp(
                rgba,
                layer.z_depth,
                zoom,
                pan_x,
                pan_y,
                roll_deg,
                parallax_strength,
                border_mode=cv2.BORDER_CONSTANT,
                border_val=(0, 0, 0, 0),
            )

            if depth_composite and fg_zbuf is not None:
                warped_d = self._apply_parallax_warp(
                    layer.depth_map,
                    layer.z_depth,
                    zoom,
                    pan_x,
                    pan_y,
                    roll_deg,
                    parallax_strength,
                    border_mode=cv2.BORDER_CONSTANT,
                    border_val=(0,),
                )
                # Combine layer z_depth priority with per-pixel depth map for mutual limb occlusion
                px_closeness = float(np.clip(1.0 - layer.z_depth, 0.0, 1.0)) * 0.7 + np.clip(warped_d, 0.0, 1.0) * 0.3
                a_norm = (warped_rgba[:, :, 3].astype(np.float32) / 255.0) * layer.opacity
                closer = (px_closeness >= fg_zbuf - 0.015) & (a_norm > 0.01)
                eff_a = np.where(closer, a_norm, 0.0)[:, :, None]
                frame = np.clip(
                    warped_rgba[:, :, :3].astype(np.float32) * eff_a + frame.astype(np.float32) * (1.0 - eff_a),
                    0,
                    255,
                ).astype(np.uint8)
                fg_zbuf = np.where(closer, np.maximum(fg_zbuf, px_closeness), fg_zbuf)
                comp_depth = np.where(closer, px_closeness, comp_depth)
            else:
                frame = composite_over_bgr(frame, warped_rgba, opacity=layer.opacity)
                a_mask = (warped_rgba[:, :, 3].astype(np.float32) / 255.0) * layer.opacity
                layer_z_val = float(np.clip(1.0 - layer.z_depth, 0.0, 1.0))
                comp_depth = comp_depth * (1.0 - a_mask) + layer_z_val * a_mask

        # 4. Volumetric atmospheric shafts over final lit scene (respecting unified portal_mask!)
        if active_lights:
            frame = apply_volumetric_shafts(frame, active_lights, t=t, prop_anchors=prop_anchors)

        return frame, np.clip(comp_depth, 0.0, 1.0)
