"""Douglas-Peucker 3D Pose Keyframe Selector for reducing generated poses via algorithmic FrameGen."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .config import FRAMEGEN_PRESETS

if TYPE_CHECKING:
    from ..pose3d.camera3d import Camera3D
    from ..pose3d.skeleton import PosedCharacter

_CHORD_JOINTS: dict[str, float] = {
    "head": 1.4,
    "chest": 1.0,
    "l_elbow": 1.4,
    "r_elbow": 1.4,
    "l_wrist": 1.8,
    "r_wrist": 1.8,
    "l_hand": 1.9,
    "r_hand": 1.9,
    "l_knee": 1.6,
    "r_knee": 1.6,
    "l_ankle": 1.8,
    "r_ankle": 1.8,
    "l_foot": 1.8,
    "r_foot": 1.8,
}


@dataclass
class KeyframeSelectionResult:
    """Selected key-pose sample indices and per-sample interpolation schedule."""

    key_indices: list[int]
    # For each sample i in 0..n_samples-1: (left_key_sample_idx, right_key_sample_idx, blend_t)
    sample_brackets: list[tuple[int, int, float]]
    inbetween_sample_count: int


def _local_pose_vec(char: PosedCharacter) -> dict[str, np.ndarray]:
    pelvis = char.joints_world["pelvis"]
    torso = max(0.15, float(np.linalg.norm(char.joints_world["chest"] - pelvis)))
    r_inv = char.rotations_world["pelvis"].T
    return {k: r_inv @ ((char.joints_world[k] - pelvis) / torso) for k in _CHORD_JOINTS if k in char.joints_world}


def _view_vec(char: PosedCharacter, cam: Camera3D) -> np.ndarray:
    """Camera-to-character viewing vector rotated by character root yaw (ignoring cyclic hip twist)."""
    pelvis = char.joints_world["pelvis"]
    v = cam.position - pelvis
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = v / n
    yaw = math.radians(float(char.spec.rotation_deg[1]))
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    return np.array([cy * v[0] + sy * v[2], v[1], -sy * v[0] + cy * v[2]], dtype=np.float64)


def _chord_error(
    mid_vec: dict[str, np.ndarray],
    a_vec: dict[str, np.ndarray],
    b_vec: dict[str, np.ndarray],
    u: float,
) -> float:
    num, den = 0.0, 0.0
    for jname, w in _CHORD_JOINTS.items():
        if jname in mid_vec and jname in a_vec and jname in b_vec:
            interp = (1.0 - u) * a_vec[jname] + u * b_vec[jname]
            num += w * float(np.linalg.norm(mid_vec[jname] - interp))
            den += w
    return num / max(1e-6, den)


def select_framegen_keyframes(
    seq: list[PosedCharacter],
    cams: list[Camera3D],
    sample_times: list[float],
    pose_distance_fn: Any,
    foot_sigs: list[tuple[bool, bool]],
    explicit_contacts: list[list[dict[str, Any]]],
    *,
    preset: str = "balanced",
    threshold: float = 0.14,
    max_inbetween_gap: int | None = None,
    max_inbetween_dist: float | None = None,
    max_chord_error: float | None = None,
    max_view_angle_deg: float | None = None,
) -> KeyframeSelectionResult:
    """
    Select the minimal set of Key Poses required for high-quality algorithmic Frame Generation
    using anchor-locked Douglas-Peucker recursive splitting on the 3D skeletal trajectory:
      - Always locks frame 0, final frame, explicit physical contacts, foot-landing impacts,
        and sharp motion reversals (apexes/bounces).
      - Recursively inserts additional Key Poses wherever span > `max_inbetween_gap`,
        pose distance > `max_inbetween_dist`, camera/body yaw > `max_view_angle_deg`,
        or 3D trajectory chord error > `max_chord_error`.
      - Intermediate samples become crisp algorithmic inbetweens between bracketing keys,
        typically cutting required generated pose PNGs by 40%–55%.
    """
    n = len(seq)
    if n <= 2:
        return KeyframeSelectionResult(
            key_indices=list(range(n)),
            sample_brackets=[(i, i, 0.0) for i in range(n)],
            inbetween_sample_count=0,
        )

    p_cfg = FRAMEGEN_PRESETS.get(preset.strip().lower(), FRAMEGEN_PRESETS["balanced"])
    gap_lim = int(max_inbetween_gap if max_inbetween_gap is not None else p_cfg["max_inbetween_gap"])
    dist_lim = float(max_inbetween_dist if max_inbetween_dist is not None else p_cfg["max_inbetween_dist"])
    chord_lim = float(max_chord_error if max_chord_error is not None else p_cfg["max_chord_error"])
    view_lim_deg = float(max_view_angle_deg if max_view_angle_deg is not None else p_cfg["max_view_angle_deg"])

    local_vecs = [_local_pose_vec(ch) for ch in seq]
    view_vecs = [_view_vec(seq[i], cams[i]) for i in range(n)]

    # 1. Mandatory structural anchors: endpoints + explicit contacts + true foot-landing impacts + sharp reversals
    anchors: set[int] = {0, n - 1}
    for i in range(n):
        if explicit_contacts[i]:
            anchors.add(i)
        elif i > 0:
            prev_l, prev_r = foot_sigs[i - 1]
            cur_l, cur_r = foot_sigs[i]
            # Landing impact (foot newly contacts ground: False -> True)
            if (cur_l and not prev_l) or (cur_r and not prev_r):
                anchors.add(i)

    # Sharp reversal extremes (true apex / bounce / recoil, not gentle mid-stride passing arcs)
    for i in range(1, n - 1):
        d_prev = float(pose_distance_fn(seq[i], seq[i - 1], cams[i], cams[i - 1]))
        d_next = float(pose_distance_fn(seq[i], seq[i + 1], cams[i], cams[i + 1]))
        d_span = float(pose_distance_fn(seq[i - 1], seq[i + 1], cams[i - 1], cams[i + 1]))
        if d_prev + d_next > max(float(threshold) * 1.6, d_span * 1.65):
            anchors.add(i)

    # 2. Recursive Douglas-Peucker refinement on each anchor segment [a, b]
    sorted_anchors = sorted(anchors)
    stack: list[tuple[int, int]] = [(sorted_anchors[k], sorted_anchors[k + 1]) for k in range(len(sorted_anchors) - 1)]

    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue

        span = b - a - 1
        end_dist = float(pose_distance_fn(seq[a], seq[b], cams[a], cams[b]))
        vcos = float(np.clip(np.dot(view_vecs[a], view_vecs[b]), -1.0, 1.0))
        view_deg = math.degrees(math.acos(vcos))

        dt_ab = max(1e-6, sample_times[b] - sample_times[a])
        worst_k = (a + b) // 2
        worst_err = -1.0
        for k in range(a + 1, b):
            u = (sample_times[k] - sample_times[a]) / dt_ab
            err = _chord_error(local_vecs[k], local_vecs[a], local_vecs[b], u)
            if err > worst_err:
                worst_err = err
                worst_k = k

        needs_split = (
            span > gap_lim
            or end_dist > dist_lim
            or view_deg > view_lim_deg
            or worst_err > chord_lim
        )
        if needs_split:
            # When splitting due to excessive gap/distance with near-linear chord, split near center for even pacing
            if worst_err <= chord_lim * 0.65 and span > gap_lim:
                split_k = (a + b) // 2
            else:
                split_k = worst_k
            anchors.add(split_k)
            stack.append((a, split_k))
            stack.append((split_k, b))

    key_indices = sorted(anchors)

    # 3. Map every sample 0..n-1 to its bracketing key indices and exact blend_t
    brackets: list[tuple[int, int, float]] = []
    key_set = set(key_indices)
    inb_count = 0
    k_ptr = 0
    for i in range(n):
        while k_ptr + 1 < len(key_indices) and key_indices[k_ptr + 1] <= i:
            k_ptr += 1
        if i in key_set:
            brackets.append((i, i, 0.0))
        else:
            ka = key_indices[k_ptr]
            kb = key_indices[min(len(key_indices) - 1, k_ptr + 1)]
            dt = max(1e-6, sample_times[kb] - sample_times[ka])
            bt = float(np.clip((sample_times[i] - sample_times[ka]) / dt, 0.0, 1.0))
            brackets.append((ka, kb, bt))
            inb_count += 1

    return KeyframeSelectionResult(
        key_indices=key_indices,
        sample_brackets=brackets,
        inbetween_sample_count=inb_count,
    )
