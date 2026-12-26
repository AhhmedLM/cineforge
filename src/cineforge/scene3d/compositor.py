"""Multi-plane 2.5D/3D Scene Compositor with parallax camera, Z-depth sorting, and 3D lighting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..core.image_io import composite_over_bgr
from ..core.types import LightSpec
from .gpu_backend import GPUContext
from .lighting import apply_volumetric_shafts, render_cast_shadows


@dataclass
class SceneLayer:
    """A single positioned 2.5D plane inside the 3D scene."""

    name: str
    image: np.ndarray  # BGR for background or BGRA for foreground/props
    z_depth: float  # 1.0 = far background, smaller = closer to camera (e.g., 0.5 char, 0.25 fg prop)
    depth_map: np.ndarray
    normal_map: np.ndarray
    opacity: float = 1.0
    offset_xy: tuple[float, float] = (0.0, 0.0)
    casts_shadow: bool = False


class Scene3DCompositor:
    """
    Composites background + multiple Z-sorted characters/props under a virtual 3D camera
    with true depth-dependent parallax, 3D relighting, cast shadows, and volumetric shafts.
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
        # Far background (z=1.0) moves at 1x camera motion; closer layers scale up smoothly
        depth_factor = 1.0 + (1.0 - float(np.clip(z_depth, 0.1, 1.5))) * float(parallax_strength)
        eff_zoom = 1.0 + (zoom - 1.0) * depth_factor
        eff_zoom = max(0.5, eff_zoom)

        # Pan offset in pixels relative to center (0.5, 0.5)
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
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Render a single composited & 3D-lit frame at (self.width, self.height).

        Returns:
            (frame_bgr [H,W,3] uint8, composite_depth [H,W] float32 in 0..1)
        """
        # 1. Relight background plate
        bg_bgr = bg_layer.image
        if self.lights and self.lighting_strength > 1e-5:
            bg_bgr = self.gpu.relight(
                bg_bgr,
                bg_layer.normal_map,
                bg_layer.depth_map,
                self.lights,
                t=t,
                alpha=None,
                strength=self.lighting_strength,
            )

        # Project cast shadows onto background in canvas space before camera parallax warp
        shadow_alphas = [ly.image[:, :, 3] for ly in fg_layers if ly.casts_shadow and ly.image.shape[2] == 4]
        if shadow_alphas and self.lights:
            bg_bgr = render_cast_shadows(bg_bgr, shadow_alphas, self.lights, t=t)

        # Apply camera warp to background and background depth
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

        # 2. Sort foreground layers from farthest (largest z_depth) to closest (smallest z_depth)
        sorted_fg = sorted(fg_layers, key=lambda ly: ly.z_depth, reverse=True)
        for layer in sorted_fg:
            rgba = layer.image.copy()
            if self.lights and self.lighting_strength > 1e-5:
                lit_bgr = self.gpu.relight(
                    rgba[:, :, :3],
                    layer.normal_map,
                    layer.depth_map,
                    self.lights,
                    t=t,
                    alpha=rgba[:, :, 3],
                    strength=self.lighting_strength,
                )
                rgba[:, :, :3] = lit_bgr

            # Apply layer-specific 2D translation offset if any
            ox, oy = layer.offset_xy
            if abs(ox) > 1e-3 or abs(oy) > 1e-3:
                m_off = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy]], dtype=np.float32)
                rgba = cv2.warpAffine(
                    rgba,
                    m_off,
                    (rgba.shape[1], rgba.shape[0]),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0),
                )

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
            frame = composite_over_bgr(frame, warped_rgba, opacity=layer.opacity)

            # Update composite depth buffer for optional depth-aware DoF
            a_mask = (warped_rgba[:, :, 3].astype(np.float32) / 255.0) * layer.opacity
            layer_z_val = float(np.clip(1.0 - layer.z_depth, 0.0, 1.0))
            comp_depth = comp_depth * (1.0 - a_mask) + layer_z_val * a_mask

        # 3. Volumetric atmospheric shafts over final lit scene
        if self.lights:
            frame = apply_volumetric_shafts(frame, self.lights, t=t)

        return frame, np.clip(comp_depth, 0.0, 1.0)
