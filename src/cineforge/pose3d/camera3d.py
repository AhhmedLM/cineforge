"""True 3D pinhole camera with cinematic framing presets and 3D->2D projection."""

from __future__ import annotations

import math

import numpy as np

from ..core.types import Camera3DConfig, ValidationError

CAMERA_PRESETS: dict[str, dict[str, object]] = {
    "establishing": {
        "position": (0.0, 1.85, 6.40),
        "target": (0.0, 1.05, 0.0),
        "focal_mm": 28.0,
    },
    "wide": {
        "position": (0.0, 1.32, 4.95),
        "target": (0.0, 0.96, 0.0),
        "focal_mm": 35.0,
    },
    "medium": {
        "position": (0.0, 1.38, 3.85),
        "target": (0.0, 1.24, 0.0),
        "focal_mm": 44.0,
    },
    "medium_closeup": {
        "position": (0.0, 1.52, 2.35),
        "target": (0.0, 1.46, 0.0),
        "focal_mm": 62.0,
    },
    "closeup": {
        "position": (0.0, 1.60, 1.65),
        "target": (0.0, 1.58, 0.0),
        "focal_mm": 85.0,
    },
    "low_angle": {
        "position": (0.45, 0.55, 3.65),
        "target": (0.0, 1.22, 0.0),
        "focal_mm": 35.0,
    },
    "high_angle": {
        "position": (-0.45, 2.95, 3.60),
        "target": (0.0, 0.98, 0.0),
        "focal_mm": 38.0,
    },
    "over_shoulder": {
        "position": (-0.85, 1.55, 1.95),
        "target": (0.40, 1.40, -0.50),
        "focal_mm": 52.0,
    },
}


class Camera3D:
    """Right-handed Y-up 3D pinhole camera (-Z forward in camera space, +Z depth along view axis)."""

    def __init__(self, config: Camera3DConfig) -> None:
        config.validate()
        if config.preset:
            if config.preset not in CAMERA_PRESETS:
                raise ValidationError(
                    f"Unknown camera preset '{config.preset}'. Available: {sorted(CAMERA_PRESETS)}"
                )
            p = CAMERA_PRESETS[config.preset]
            pos = np.array(p["position"], dtype=np.float64)
            tgt = np.array(p["target"], dtype=np.float64)
            focal = float(p["focal_mm"])
        else:
            pos = np.array(config.position, dtype=np.float64)
            tgt = np.array(config.target, dtype=np.float64)
            focal = float(config.focal_mm)

        self.config = config
        self.width = int(config.width)
        self.height = int(config.height)
        self.position = pos
        self.target = tgt
        self.focal_mm = focal
        self.sensor_w_mm = float(config.sensor_w_mm)
        self.roll_deg = float(config.roll_deg)

        # Intrinsics in pixels
        self.fx = (self.focal_mm / self.sensor_w_mm) * self.width
        self.fy = self.fx  # square pixels
        self.cx = self.width * 0.5
        self.cy = self.height * 0.5

        # Camera orthonormal basis in world space:
        # forward (+Z_view) points from camera to target (depth > 0 in front of camera)
        forward = self.target - self.position
        norm_f = np.linalg.norm(forward)
        if norm_f < 1e-6:
            raise ValidationError("Camera position and target cannot be identical")
        forward /= norm_f

        up_hint = np.array(config.up, dtype=np.float64)
        up_hint /= max(1e-8, float(np.linalg.norm(up_hint)))
        right = np.cross(forward, up_hint)
        if np.linalg.norm(right) < 1e-6:
            # Looking straight up or down; pick fallback up vector
            right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        true_up = np.cross(right, forward)
        true_up /= np.linalg.norm(true_up)

        if abs(self.roll_deg) > 1e-6:
            rad = math.radians(self.roll_deg)
            c, s = math.cos(rad), math.sin(rad)
            r_rot = right * c + true_up * s
            u_rot = -right * s + true_up * c
            right, true_up = r_rot, u_rot

        self.right = right
        self.up = true_up
        self.forward = forward
        # World-to-camera rotation: rows are [right, -up (image down), forward (+depth)]
        # Wait: keep camera space right-handed with +X right, +Y up, +Z forward (depth)
        self.R_w2c = np.vstack([self.right, self.up, self.forward])

    def world_to_camera(self, pts_world: np.ndarray) -> np.ndarray:
        """Transform point(s) (..., 3) from world space to camera space (+X right, +Y up, +Z depth)."""
        arr = np.asarray(pts_world, dtype=np.float64)
        rel = arr - self.position
        return rel @ self.R_w2c.T

    def world_dir_to_camera(self, dirs_world: np.ndarray) -> np.ndarray:
        """Rotate direction vector(s) (..., 3) from world space to camera space."""
        arr = np.asarray(dirs_world, dtype=np.float64)
        return arr @ self.R_w2c.T

    def project_point(self, pt_world: np.ndarray) -> tuple[float, float, float]:
        """Project a single 3D world point to (pixel_x, pixel_y, depth_z_meters)."""
        pc = self.world_to_camera(np.asarray(pt_world, dtype=np.float64))
        z = float(pc[2])
        if z <= 1e-4:
            return (float("nan"), float("nan"), z)
        u = self.cx + (float(pc[0]) / z) * self.fx
        v = self.cy - (float(pc[1]) / z) * self.fy
        return (u, v, z)

    def project_points(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project an (N, 3) array of world points to (uv [N, 2], z [N])."""
        pc = self.world_to_camera(pts_world)
        z = pc[:, 2]
        safe_z = np.where(z > 1e-4, z, 1e-4)
        u = self.cx + (pc[:, 0] / safe_z) * self.fx
        v = self.cy - (pc[:, 1] / safe_z) * self.fy
        return np.stack([u, v], axis=-1), z

    def project_radius_px(self, radius_m: float, depth_m: float) -> float:
        """Approximate screen-space pixel radius of a sphere of radius_m at depth_m."""
        return (float(radius_m) / max(0.05, float(depth_m))) * self.fx

    def horizon_y_px(self) -> float:
        """Compute the screen-space Y coordinate of the eye-level horizon line."""
        # Horizon direction is horizontal forward component in world space
        horiz = np.array([self.forward[0], 0.0, self.forward[2]], dtype=np.float64)
        n = np.linalg.norm(horiz)
        if n < 1e-6:
            return self.cy
        horiz /= n
        far_pt = self.position + horiz * 1000.0
        _, v, _ = self.project_point(far_pt)
        return v
