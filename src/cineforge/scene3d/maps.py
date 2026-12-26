"""Hybrid Depth & Normal Map synthesis (procedural + 3D pose-guided + external map loader)."""

from __future__ import annotations

import cv2
import numpy as np


def decode_normal_map(normal_bgr: np.ndarray) -> np.ndarray:
    """Convert an 8-bit OpenCV BGR normal map (standard RGB tangent-space) into float32 unit vectors (H, W, 3) [nx, ny, nz]."""
    arr = normal_bgr.astype(np.float32) / 255.0
    nx = arr[:, :, 2] * 2.0 - 1.0
    ny = arr[:, :, 1] * 2.0 - 1.0
    nz = arr[:, :, 0] * 2.0 - 1.0
    n = np.stack([nx, ny, nz], axis=-1)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(norm, 1e-6)


def encode_normal_map(normals: np.ndarray) -> np.ndarray:
    """Convert float32 unit normals (H, W, 3) [nx, ny, nz] to 8-bit OpenCV BGR normal map."""
    r = np.clip((normals[:, :, 0] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    g = np.clip((normals[:, :, 1] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    b = np.clip((normals[:, :, 2] * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


def _height_to_normals(height: np.ndarray, strength: float = 2.4) -> np.ndarray:
    """Compute smooth unit surface normals [nx, ny, nz] from a 2D float32 height field."""
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=5) / 16.0
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=5) / 16.0
    # Image Y increases downward -> flip gy so +Y normal points upward in view space
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    n = np.stack([nx, ny, nz], axis=-1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)


def estimate_character_maps(
    char_rgba: np.ndarray,
    pose_depth: np.ndarray | None = None,
    pose_normal: np.ndarray | None = None,
    external_depth: np.ndarray | None = None,
    external_normal: np.ndarray | None = None,
    relief_strength: float = 0.16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize (depth_map [H,W] float32 in 0..1, normal_map [H,W,3] float32 unit vectors)
    for an isolated 2D RGBA character.

    Priority & hybrid fusion:
      1. If external_depth / external_normal are supplied (e.g. Depth-Anything / Lotus / ONNX), use them directly.
      2. Otherwise inflate the character's alpha silhouette via signed distance transform into a
         smooth cylindrical/pillow 3D volume + subtle luminance drapery micro-relief.
      3. If pose_depth / pose_normal from `cineforge.pose3d` are provided, fuse them with the
         alpha-inflated geometry so limbs and torso follow true 3D pose orientation.
    """
    h, w = char_rgba.shape[:2]
    alpha = char_rgba[:, :, 3].astype(np.float32) / 255.0
    binary = (alpha > 0.15).astype(np.uint8)

    if external_depth is not None:
        depth = cv2.resize(external_depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        depth = np.clip(depth, 0.0, 1.0)
    else:
        # Distance transform inside silhouette -> spherical/cylindrical 3D inflation
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        max_d = float(np.max(dist))
        if max_d > 1.0:
            # Cap normalization radius so wide robes/skirts stay smoothly curved near edges
            eff_r = max(12.0, min(max_d, max(h, w) * 0.12))
            u = np.clip(dist / eff_r, 0.0, 1.0)
            pillow = np.sqrt(np.maximum(0.0, 1.0 - (1.0 - u) ** 2))
            pillow = cv2.GaussianBlur(pillow, (0, 0), max(2.0, eff_r * 0.08))
        else:
            pillow = alpha.copy()

        # Subtle grayscale luminance micro-relief for folds/fabric/anatomy
        gray = cv2.cvtColor(char_rgba[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gray_smooth = cv2.GaussianBlur(gray, (0, 0), 3.0)
        depth = np.clip(pillow * (1.0 - relief_strength) + gray_smooth * relief_strength, 0.0, 1.0)
        depth *= (alpha > 0.02).astype(np.float32)

        if pose_depth is not None:
            pd = cv2.resize(pose_depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            pose_mask = (pd > 0.08).astype(np.float32)
            depth = depth * (1.0 - 0.55 * pose_mask) + pd * (0.55 * pose_mask)

    if external_normal is not None:
        ext_n = external_normal
        if ext_n.dtype == np.uint8:
            ext_n = decode_normal_map(ext_n)
        if ext_n.shape[:2] != (h, w):
            ext_n = cv2.resize(ext_n, (w, h), interpolation=cv2.INTER_LINEAR)
        normals = ext_n / np.maximum(np.linalg.norm(ext_n, axis=-1, keepdims=True), 1e-6)
    else:
        normals = _height_to_normals(depth, strength=3.2)
        if pose_normal is not None:
            pn = pose_normal
            if pn.dtype == np.uint8:
                pn = decode_normal_map(pn)
            if pn.shape[:2] != (h, w):
                pn = cv2.resize(pn, (w, h), interpolation=cv2.INTER_LINEAR)
            # Detect non-flat regions in pose normal map
            has_pose = (np.abs(pn[:, :, 0]) + np.abs(pn[:, :, 1]) > 0.04).astype(np.float32)[:, :, None]
            blended = normals * (1.0 - 0.50 * has_pose) + pn * (0.50 * has_pose)
            normals = blended / np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-6)

    return depth.astype(np.float32), normals.astype(np.float32)


def estimate_background_maps(
    bg_bgr: np.ndarray,
    horizon_y: float = 0.55,
    external_depth: np.ndarray | None = None,
    external_normal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesize (depth_map [H,W] float32, normal_map [H,W,3] float32) for a 2D background plate.
    Below horizon_y represents a receding ground plane (tilted upward normal); above represents
    vertical architectural backdrop / distant sky.
    """
    h, w = bg_bgr.shape[:2]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    if external_depth is not None:
        depth = cv2.resize(external_depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        depth = np.clip(depth, 0.0, 1.0)
    else:
        # 1.0 = closest (bottom foreground ground), 0.1 = far horizon/sky
        hy = float(np.clip(horizon_y, 0.1, 0.9))
        ground_t = np.clip((yy - hy) / max(0.05, 1.0 - hy), 0.0, 1.0)
        sky_t = np.clip((hy - yy) / max(0.05, hy), 0.0, 1.0)
        base_d = np.where(yy >= hy, 0.18 + 0.72 * (ground_t ** 1.25), 0.18 - 0.12 * sky_t)
        depth = np.broadcast_to(base_d, (h, w)).copy()

    if external_normal is not None:
        ext_n = external_normal
        if ext_n.dtype == np.uint8:
            ext_n = decode_normal_map(ext_n)
        if ext_n.shape[:2] != (h, w):
            ext_n = cv2.resize(ext_n, (w, h), interpolation=cv2.INTER_LINEAR)
        normals = ext_n / np.maximum(np.linalg.norm(ext_n, axis=-1, keepdims=True), 1e-6)
    else:
        hy = float(np.clip(horizon_y, 0.1, 0.9))
        ground_blend = np.clip((yy - (hy - 0.04)) / 0.08, 0.0, 1.0)
        # Ground tilts upward (+Y), backdrop faces camera (+Z)
        ny = np.broadcast_to(ground_blend * 0.72, (h, w)).copy()
        nz = np.broadcast_to(1.0 - ground_blend * 0.30, (h, w)).copy()
        nx = np.zeros((h, w), dtype=np.float32)

        # Subtle painted-surface texture micro-relief
        gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        gray_s = cv2.GaussianBlur(gray, (0, 0), 2.5)
        micro = _height_to_normals(gray_s, strength=0.65)
        n = np.stack([nx + micro[:, :, 0] * 0.25, ny + micro[:, :, 1] * 0.25, nz], axis=-1)
        normals = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)

    return depth.astype(np.float32), normals.astype(np.float32)
