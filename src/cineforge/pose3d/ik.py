"""Inverse kinematics solvers (2-bone analytical with pole vector + FABRIK) and foot ground lock."""

from __future__ import annotations

import numpy as np


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return v / n


def solve_two_bone_ik(
    root: np.ndarray,
    mid: np.ndarray,
    end: np.ndarray,
    target: np.ndarray,
    pole_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact analytical 2-bone IK solver preserving original segment lengths |mid-root| and |end-mid|.

    Args:
        root: 3D position of parent joint (e.g. shoulder or hip).
        mid: 3D position of middle joint (e.g. elbow or knee).
        end: 3D position of end effector (e.g. wrist or ankle).
        target: Desired 3D world position for end effector.
        pole_hint: Optional 3D world position (or direction hint) that the elbow/knee bends toward.

    Returns:
        (new_mid, new_end) 3D world positions.
    """
    a = np.asarray(root, dtype=np.float64)
    b = np.asarray(mid, dtype=np.float64)
    c = np.asarray(end, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)

    l1 = float(np.linalg.norm(b - a))
    l2 = float(np.linalg.norm(c - b))
    if l1 < 1e-6 or l2 < 1e-6:
        return b.copy(), c.copy()

    to_target = t - a
    dist = float(np.linalg.norm(to_target))
    min_reach = abs(l1 - l2) + 1e-4
    max_reach = (l1 + l2) - 1e-4
    clamped_dist = float(np.clip(dist, min_reach, max_reach))

    dir_at = _normalize(to_target if dist > 1e-6 else (c - a))

    # Determine bending plane normal via pole_hint (or current bend direction)
    if pole_hint is not None:
        pole_vec = np.asarray(pole_hint, dtype=np.float64) - a
    else:
        pole_vec = b - a
    # Orthogonalize pole_vec against dir_at
    bend_dir = pole_vec - np.dot(pole_vec, dir_at) * dir_at
    if float(np.linalg.norm(bend_dir)) < 1e-5:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(fallback, dir_at))) > 0.95:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        bend_dir = fallback - np.dot(fallback, dir_at) * dir_at
    bend_dir = _normalize(bend_dir)

    # Law of cosines for angle at root joint
    cos_alpha = (l1 * l1 + clamped_dist * clamped_dist - l2 * l2) / (2.0 * l1 * clamped_dist)
    cos_alpha = float(np.clip(cos_alpha, -1.0, 1.0))
    sin_alpha = float(np.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha)))

    new_mid = a + dir_at * (l1 * cos_alpha) + bend_dir * (l1 * sin_alpha)
    new_end = a + dir_at * clamped_dist
    return new_mid, new_end


def solve_fabrik(
    points: list[np.ndarray],
    target: np.ndarray,
    tolerance: float = 1e-4,
    max_iters: int = 24,
) -> list[np.ndarray]:
    """General FABRIK inverse kinematics solver for an N-joint kinematic chain."""
    pts = [np.asarray(p, dtype=np.float64).copy() for p in points]
    if len(pts) < 2:
        return pts
    lengths = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
    total_len = sum(lengths)
    root = pts[0].copy()
    tgt = np.asarray(target, dtype=np.float64)

    if float(np.linalg.norm(tgt - root)) >= total_len:
        direction = _normalize(tgt - root)
        for i in range(len(lengths)):
            pts[i + 1] = pts[i] + direction * lengths[i]
        return pts

    for _ in range(max_iters):
        if float(np.linalg.norm(pts[-1] - tgt)) <= tolerance:
            break
        # Backward reaching
        pts[-1] = tgt.copy()
        for i in range(len(pts) - 2, -1, -1):
            d = _normalize(pts[i] - pts[i + 1])
            pts[i] = pts[i + 1] + d * lengths[i]
        # Forward reaching
        pts[0] = root.copy()
        for i in range(len(pts) - 1):
            d = _normalize(pts[i + 1] - pts[i])
            pts[i + 1] = pts[i] + d * lengths[i]
    return pts


def lock_feet_to_ground(
    joints_world: dict[str, np.ndarray],
    sole_thickness: float = 0.045,
    ground_y: float = 0.0,
    mode: bool | str = "pin",
) -> dict[str, np.ndarray]:
    """
    Ground-lock a 3D skeleton vertically relative to ground_y:
      - mode='pin' (or True): always shift so lowest foot/ankle contacts ground_y.
      - mode='clamp': only shift upward when lowest foot penetrates below ground_y (preserves jumps/airborne poses).
      - mode='off' (or False): return unmodified.
    """
    if mode is False:
        return joints_world
    m = "pin" if mode is True else str(mode).strip().lower()
    if m in {"off", "none", "false"}:
        return joints_world

    foot_keys = [k for k in ("l_foot", "r_foot", "l_ankle", "r_ankle") if k in joints_world]
    if not foot_keys:
        return joints_world
    min_y = min(float(joints_world[k][1]) for k in foot_keys) - sole_thickness
    dy = ground_y - min_y
    if m == "clamp" and dy <= 0.0:
        return joints_world
    if abs(dy) < 1e-6:
        return joints_world
    shift = np.array([0.0, dy, 0.0], dtype=np.float64)
    return {k: v + shift for k, v in joints_world.items()}
