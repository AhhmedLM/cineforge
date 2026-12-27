"""Anatomically grounded 8-phase bipedal 3D locomotion cycle generator (walk, jog, run, sprint, sneak)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.types import ValidationError
from .skeleton import euler_deg_to_matrix

# 8-phase full bipedal stride specification (Left stride phases 0..3, Right stride phases 4..7).
# Verified against HumanoidSkeleton rotation convention (Rz @ Ry @ Rx, character facing +Z, +Y up):
#   - Hanging limbs (-Y): -rx swings FORWARD (+Z), +rx swings BACKWARD (-Z)
#   - Natural knee bend: +rx (shin bends backward)
#   - Natural elbow bend: -rx (forearm bends forward)
#   - Foot ankle: -rx dorsiflex (toes up on heel strike), +rx plantarflex (toes down on push-off)
#   - Trunk (+Y): +rx leans FORWARD (+Z); pelvis -ry advances left hip (+X), spine +ry counter-rotates right arm (-X)

_HALF_CYCLE_PHASES: dict[str, list[dict[str, Any]]] = {
    "walk": [
        # 0: L-Contact (left heel forward, right toe behind, right arm forward)
        {
            "root_y_off": -0.02,
            "pelvis": [3.0, -7.0, -2.0],
            "spine_upper": [3.0, 9.0, 2.0],
            "chest": [2.0, 5.0, 0.0],
            "head": [-3.0, -4.0, 0.0],
            "l_hip": [-26.0, 0.0, 2.0],
            "l_knee": [8.0, 0.0, 0.0],
            "l_ankle": [-10.0, 0.0, 0.0],
            "r_hip": [20.0, 0.0, -2.0],
            "r_knee": [18.0, 0.0, 0.0],
            "r_ankle": [14.0, 0.0, 0.0],
            "r_shoulder": [-22.0, 0.0, -10.0],
            "r_elbow": [-24.0, 0.0, 0.0],
            "l_shoulder": [20.0, 0.0, 10.0],
            "l_elbow": [-14.0, 0.0, 0.0],
        },
        # 1: L-Down (weight absorption on left leg, pelvis lowest)
        {
            "root_y_off": -0.05,
            "pelvis": [4.0, -4.0, -3.5],
            "spine_upper": [4.0, 5.0, 3.0],
            "chest": [2.0, 3.0, 0.0],
            "head": [-4.0, -2.0, 0.0],
            "l_hip": [-14.0, 0.0, 2.0],
            "l_knee": [22.0, 0.0, 0.0],
            "l_ankle": [4.0, 0.0, 0.0],
            "r_hip": [16.0, 0.0, -2.0],
            "r_knee": [42.0, 0.0, 0.0],
            "r_ankle": [18.0, 0.0, 0.0],
            "r_shoulder": [-14.0, 0.0, -10.0],
            "r_elbow": [-28.0, 0.0, 0.0],
            "l_shoulder": [14.0, 0.0, 10.0],
            "l_elbow": [-16.0, 0.0, 0.0],
        },
        # 2: L-Passing (left leg vertical under body, right leg swings through)
        {
            "root_y_off": -0.01,
            "pelvis": [3.0, 0.0, -1.0],
            "spine_upper": [3.0, 0.0, 1.0],
            "chest": [1.0, 0.0, 0.0],
            "head": [-2.0, 0.0, 0.0],
            "l_hip": [2.0, 0.0, 1.0],
            "l_knee": [8.0, 0.0, 0.0],
            "l_ankle": [0.0, 0.0, 0.0],
            "r_hip": [-12.0, 0.0, -1.0],
            "r_knee": [48.0, 0.0, 0.0],
            "r_ankle": [-4.0, 0.0, 0.0],
            "r_shoulder": [2.0, 0.0, -10.0],
            "r_elbow": [-18.0, 0.0, 0.0],
            "l_shoulder": [-2.0, 0.0, 10.0],
            "l_elbow": [-18.0, 0.0, 0.0],
        },
        # 3: L-Up / Push-off (left toe pushes off, right leg reaches forward before strike)
        {
            "root_y_off": 0.0,
            "pelvis": [3.0, 5.0, 1.5],
            "spine_upper": [3.0, -6.0, -1.5],
            "chest": [2.0, -4.0, 0.0],
            "head": [-3.0, 3.0, 0.0],
            "l_hip": [14.0, 0.0, 2.0],
            "l_knee": [12.0, 0.0, 0.0],
            "l_ankle": [18.0, 0.0, 0.0],
            "r_hip": [-22.0, 0.0, -2.0],
            "r_knee": [24.0, 0.0, 0.0],
            "r_ankle": [-8.0, 0.0, 0.0],
            "r_shoulder": [16.0, 0.0, -10.0],
            "r_elbow": [-14.0, 0.0, 0.0],
            "l_shoulder": [-18.0, 0.0, 10.0],
            "l_elbow": [-24.0, 0.0, 0.0],
        },
    ],
    "jog": [
        # 0: L-Contact
        {
            "root_y_off": -0.02,
            "pelvis": [10.0, -10.0, -3.0],
            "spine_upper": [8.0, 14.0, 2.5],
            "chest": [4.0, 6.0, 0.0],
            "head": [-12.0, -6.0, 0.0],
            "l_hip": [-36.0, 0.0, 2.0],
            "l_knee": [24.0, 0.0, 0.0],
            "l_ankle": [-10.0, 0.0, 0.0],
            "r_hip": [24.0, 0.0, -2.0],
            "r_knee": [54.0, 0.0, 0.0],
            "r_ankle": [16.0, 0.0, 0.0],
            "r_shoulder": [-36.0, 0.0, -14.0],
            "r_elbow": [-74.0, 0.0, 0.0],
            "l_shoulder": [32.0, 0.0, 14.0],
            "l_elbow": [-62.0, 0.0, 0.0],
        },
        # 1: L-Down / Passing (deep knee absorption, lowest pelvis)
        {
            "root_y_off": -0.06,
            "pelvis": [12.0, -3.0, -4.0],
            "spine_upper": [9.0, 5.0, 3.0],
            "chest": [4.0, 2.0, 0.0],
            "head": [-14.0, -2.0, 0.0],
            "l_hip": [-18.0, 0.0, 2.0],
            "l_knee": [42.0, 0.0, 0.0],
            "l_ankle": [2.0, 0.0, 0.0],
            "r_hip": [-6.0, 0.0, -2.0],
            "r_knee": [78.0, 0.0, 0.0],
            "r_ankle": [10.0, 0.0, 0.0],
            "r_shoulder": [-10.0, 0.0, -14.0],
            "r_elbow": [-78.0, 0.0, 0.0],
            "l_shoulder": [10.0, 0.0, 14.0],
            "l_elbow": [-72.0, 0.0, 0.0],
        },
        # 2: L-Push-off (left leg drives back, right knee drives forward)
        {
            "root_y_off": -0.01,
            "pelvis": [11.0, 6.0, 1.5],
            "spine_upper": [8.0, -8.0, -1.5],
            "chest": [4.0, -4.0, 0.0],
            "head": [-12.0, 4.0, 0.0],
            "l_hip": [26.0, 0.0, 2.0],
            "l_knee": [14.0, 0.0, 0.0],
            "l_ankle": [26.0, 0.0, 0.0],
            "r_hip": [-42.0, 0.0, -2.0],
            "r_knee": [74.0, 0.0, 0.0],
            "r_ankle": [-6.0, 0.0, 0.0],
            "r_shoulder": [24.0, 0.0, -14.0],
            "r_elbow": [-64.0, 0.0, 0.0],
            "l_shoulder": [-28.0, 0.0, 14.0],
            "l_elbow": [-78.0, 0.0, 0.0],
        },
        # 3: L-Airborne (flight apex before right strike)
        {
            "root_y_off": 0.065,
            "pelvis": [10.0, 11.0, 3.0],
            "spine_upper": [8.0, -14.0, -2.5],
            "chest": [4.0, -6.0, 0.0],
            "head": [-11.0, 6.0, 0.0],
            "l_hip": [34.0, 0.0, 2.0],
            "l_knee": [64.0, 0.0, 0.0],
            "l_ankle": [22.0, 0.0, 0.0],
            "r_hip": [-46.0, 0.0, -2.0],
            "r_knee": [44.0, 0.0, 0.0],
            "r_ankle": [-12.0, 0.0, 0.0],
            "r_shoulder": [36.0, 0.0, -14.0],
            "r_elbow": [-62.0, 0.0, 0.0],
            "l_shoulder": [-40.0, 0.0, 14.0],
            "l_elbow": [-80.0, 0.0, 0.0],
        },
    ],
    "run": [
        # 0: L-Contact (left foot strikes ground, torso leans into run, right arm forward)
        {
            "root_y_off": -0.02,
            "pelvis": [14.0, -13.0, -3.5],
            "spine_upper": [12.0, 18.0, 3.0],
            "chest": [6.0, 8.0, 0.0],
            "head": [-18.0, -8.0, 0.0],
            "l_hip": [-46.0, 0.0, 2.0],
            "l_knee": [28.0, 0.0, 0.0],
            "l_ankle": [-12.0, 0.0, 0.0],
            "r_hip": [32.0, 0.0, -2.0],
            "r_knee": [74.0, 0.0, 0.0],
            "r_ankle": [20.0, 0.0, 0.0],
            "r_shoulder": [-52.0, 0.0, -16.0],
            "r_elbow": [-88.0, 0.0, 0.0],
            "l_shoulder": [44.0, 0.0, 16.0],
            "l_elbow": [-74.0, 0.0, 0.0],
        },
        # 1: L-Down / Passing (compressed stance absorption, right thigh driving through)
        {
            "root_y_off": -0.07,
            "pelvis": [16.0, -4.0, -4.5],
            "spine_upper": [13.0, 6.0, 3.5],
            "chest": [6.0, 3.0, 0.0],
            "head": [-20.0, -3.0, 0.0],
            "l_hip": [-20.0, 0.0, 2.0],
            "l_knee": [48.0, 0.0, 0.0],
            "l_ankle": [4.0, 0.0, 0.0],
            "r_hip": [-14.0, 0.0, -2.0],
            "r_knee": [98.0, 0.0, 0.0],
            "r_ankle": [12.0, 0.0, 0.0],
            "r_shoulder": [-12.0, 0.0, -15.0],
            "r_elbow": [-92.0, 0.0, 0.0],
            "l_shoulder": [12.0, 0.0, 15.0],
            "l_elbow": [-84.0, 0.0, 0.0],
        },
        # 2: L-Push-off (powerful extension off left toe, high right knee drive)
        {
            "root_y_off": -0.01,
            "pelvis": [15.0, 8.0, 2.0],
            "spine_upper": [12.0, -11.0, -2.0],
            "chest": [6.0, -5.0, 0.0],
            "head": [-18.0, 5.0, 0.0],
            "l_hip": [36.0, 0.0, 2.0],
            "l_knee": [14.0, 0.0, 0.0],
            "l_ankle": [32.0, 0.0, 0.0],
            "r_hip": [-58.0, 0.0, -2.0],
            "r_knee": [92.0, 0.0, 0.0],
            "r_ankle": [-8.0, 0.0, 0.0],
            "r_shoulder": [36.0, 0.0, -16.0],
            "r_elbow": [-76.0, 0.0, 0.0],
            "l_shoulder": [-42.0, 0.0, 16.0],
            "l_elbow": [-92.0, 0.0, 0.0],
        },
        # 3: L-Airborne (full dynamic anime flight suspension before right foot strike)
        {
            "root_y_off": 0.105,
            "pelvis": [14.0, 14.0, 3.5],
            "spine_upper": [11.0, -18.0, -3.0],
            "chest": [5.0, -8.0, 0.0],
            "head": [-16.0, 8.0, 0.0],
            "l_hip": [44.0, 0.0, 2.0],
            "l_knee": [84.0, 0.0, 0.0],
            "l_ankle": [26.0, 0.0, 0.0],
            "r_hip": [-62.0, 0.0, -2.0],
            "r_knee": [50.0, 0.0, 0.0],
            "r_ankle": [-14.0, 0.0, 0.0],
            "r_shoulder": [48.0, 0.0, -16.0],
            "r_elbow": [-72.0, 0.0, 0.0],
            "l_shoulder": [-56.0, 0.0, 16.0],
            "l_elbow": [-94.0, 0.0, 0.0],
        },
    ],
    "sprint": [
        # 0: L-Contact (aggressive lean, fast forefoot strike)
        {
            "root_y_off": -0.02,
            "pelvis": [20.0, -16.0, -4.0],
            "spine_upper": [16.0, 22.0, 3.5],
            "chest": [8.0, 10.0, 0.0],
            "head": [-24.0, -10.0, 0.0],
            "l_hip": [-56.0, 0.0, 2.0],
            "l_knee": [32.0, 0.0, 0.0],
            "l_ankle": [-8.0, 0.0, 0.0],
            "r_hip": [42.0, 0.0, -2.0],
            "r_knee": [88.0, 0.0, 0.0],
            "r_ankle": [24.0, 0.0, 0.0],
            "r_shoulder": [-66.0, 0.0, -18.0],
            "r_elbow": [-98.0, 0.0, 0.0],
            "l_shoulder": [56.0, 0.0, 18.0],
            "l_elbow": [-82.0, 0.0, 0.0],
        },
        # 1: L-Down / Passing
        {
            "root_y_off": -0.075,
            "pelvis": [22.0, -5.0, -5.0],
            "spine_upper": [17.0, 7.0, 4.0],
            "chest": [8.0, 4.0, 0.0],
            "head": [-26.0, -4.0, 0.0],
            "l_hip": [-24.0, 0.0, 2.0],
            "l_knee": [54.0, 0.0, 0.0],
            "l_ankle": [6.0, 0.0, 0.0],
            "r_hip": [-20.0, 0.0, -2.0],
            "r_knee": [108.0, 0.0, 0.0],
            "r_ankle": [14.0, 0.0, 0.0],
            "r_shoulder": [-14.0, 0.0, -17.0],
            "r_elbow": [-100.0, 0.0, 0.0],
            "l_shoulder": [14.0, 0.0, 17.0],
            "l_elbow": [-92.0, 0.0, 0.0],
        },
        # 2: L-Push-off (explosive full leg drive)
        {
            "root_y_off": -0.01,
            "pelvis": [21.0, 10.0, 2.5],
            "spine_upper": [16.0, -14.0, -2.5],
            "chest": [8.0, -6.0, 0.0],
            "head": [-24.0, 6.0, 0.0],
            "l_hip": [44.0, 0.0, 2.0],
            "l_knee": [12.0, 0.0, 0.0],
            "l_ankle": [36.0, 0.0, 0.0],
            "r_hip": [-72.0, 0.0, -2.0],
            "r_knee": [102.0, 0.0, 0.0],
            "r_ankle": [-10.0, 0.0, 0.0],
            "r_shoulder": [46.0, 0.0, -18.0],
            "r_elbow": [-84.0, 0.0, 0.0],
            "l_shoulder": [-54.0, 0.0, 18.0],
            "l_elbow": [-102.0, 0.0, 0.0],
        },
        # 3: L-Airborne (maximum stride flight arc)
        {
            "root_y_off": 0.135,
            "pelvis": [19.0, 16.0, 4.0],
            "spine_upper": [15.0, -22.0, -3.5],
            "chest": [7.0, -10.0, 0.0],
            "head": [-22.0, 10.0, 0.0],
            "l_hip": [52.0, 0.0, 2.0],
            "l_knee": [96.0, 0.0, 0.0],
            "l_ankle": [30.0, 0.0, 0.0],
            "r_hip": [-74.0, 0.0, -2.0],
            "r_knee": [56.0, 0.0, 0.0],
            "r_ankle": [-14.0, 0.0, 0.0],
            "r_shoulder": [60.0, 0.0, -18.0],
            "r_elbow": [-80.0, 0.0, 0.0],
            "l_shoulder": [-68.0, 0.0, 18.0],
            "l_elbow": [-102.0, 0.0, 0.0],
        },
    ],
    "sneak": [
        # 0: L-Contact (low crouched stealth stride)
        {
            "root_y_off": -0.02,
            "pelvis": [18.0, -8.0, -2.0],
            "spine_upper": [14.0, 10.0, 2.0],
            "chest": [6.0, 4.0, 0.0],
            "head": [-24.0, -5.0, 0.0],
            "l_hip": [-50.0, 0.0, 4.0],
            "l_knee": [54.0, 0.0, 0.0],
            "l_ankle": [-6.0, 0.0, 0.0],
            "r_hip": [-8.0, 0.0, -4.0],
            "r_knee": [58.0, 0.0, 0.0],
            "r_ankle": [14.0, 0.0, 0.0],
            "r_shoulder": [-34.0, 0.0, -18.0],
            "r_elbow": [-68.0, 0.0, 0.0],
            "l_shoulder": [12.0, 0.0, 18.0],
            "l_elbow": [-52.0, 0.0, 0.0],
        },
        # 1: L-Down
        {
            "root_y_off": -0.04,
            "pelvis": [20.0, -4.0, -3.0],
            "spine_upper": [15.0, 5.0, 2.5],
            "chest": [6.0, 2.0, 0.0],
            "head": [-26.0, -2.0, 0.0],
            "l_hip": [-42.0, 0.0, 4.0],
            "l_knee": [68.0, 0.0, 0.0],
            "l_ankle": [6.0, 0.0, 0.0],
            "r_hip": [-18.0, 0.0, -4.0],
            "r_knee": [76.0, 0.0, 0.0],
            "r_ankle": [10.0, 0.0, 0.0],
            "r_shoulder": [-24.0, 0.0, -18.0],
            "r_elbow": [-74.0, 0.0, 0.0],
            "l_shoulder": [4.0, 0.0, 18.0],
            "l_elbow": [-58.0, 0.0, 0.0],
        },
        # 2: L-Passing
        {
            "root_y_off": -0.01,
            "pelvis": [18.0, 0.0, -1.0],
            "spine_upper": [14.0, 0.0, 1.0],
            "chest": [5.0, 0.0, 0.0],
            "head": [-24.0, 0.0, 0.0],
            "l_hip": [-32.0, 0.0, 3.0],
            "l_knee": [58.0, 0.0, 0.0],
            "l_ankle": [4.0, 0.0, 0.0],
            "r_hip": [-44.0, 0.0, -3.0],
            "r_knee": [82.0, 0.0, 0.0],
            "r_ankle": [-4.0, 0.0, 0.0],
            "r_shoulder": [-10.0, 0.0, -18.0],
            "r_elbow": [-64.0, 0.0, 0.0],
            "l_shoulder": [-12.0, 0.0, 18.0],
            "l_elbow": [-64.0, 0.0, 0.0],
        },
        # 3: L-Push-off
        {
            "root_y_off": 0.0,
            "pelvis": [18.0, 6.0, 1.5],
            "spine_upper": [14.0, -7.0, -1.5],
            "chest": [6.0, -3.0, 0.0],
            "head": [-24.0, 4.0, 0.0],
            "l_hip": [-14.0, 0.0, 4.0],
            "l_knee": [48.0, 0.0, 0.0],
            "l_ankle": [16.0, 0.0, 0.0],
            "r_hip": [-52.0, 0.0, -4.0],
            "r_knee": [60.0, 0.0, 0.0],
            "r_ankle": [-8.0, 0.0, 0.0],
            "r_shoulder": [6.0, 0.0, -18.0],
            "r_elbow": [-54.0, 0.0, 0.0],
            "l_shoulder": [-30.0, 0.0, 18.0],
            "l_elbow": [-68.0, 0.0, 0.0],
        },
    ],
}

# Physical gait metadata: stride_m is full Left+Right 2-step distance for a 1.75m character
LOCOMOTION_CYCLES: dict[str, dict[str, Any]] = {
    "walk": {
        "stride_m": 1.36,
        "default_cycle_hz": 0.92,
        "airborne": False,
        "default_lock_mode": "pin",
    },
    "jog": {
        "stride_m": 1.92,
        "default_cycle_hz": 1.28,
        "airborne": True,
        "default_lock_mode": "clamp",
    },
    "run": {
        "stride_m": 2.55,
        "default_cycle_hz": 1.50,
        "airborne": True,
        "default_lock_mode": "clamp",
    },
    "sprint": {
        "stride_m": 3.15,
        "default_cycle_hz": 1.80,
        "airborne": True,
        "default_lock_mode": "clamp",
    },
    "sneak": {
        "stride_m": 1.08,
        "default_cycle_hz": 0.72,
        "airborne": False,
        "default_lock_mode": "pin",
    },
}


def _mirror_phase(phase: dict[str, Any]) -> dict[str, Any]:
    """Mirror a Left-stride phase into the symmetric Right-stride phase (swap L/R limbs, flip yaw & roll)."""
    mirrored: dict[str, Any] = {"root_y_off": float(phase["root_y_off"])}
    for key, val in phase.items():
        if key == "root_y_off":
            continue
        rx, ry, rz = float(val[0]), float(val[1]), float(val[2])
        if key.startswith("l_"):
            dst = "r_" + key[2:]
            mirrored[dst] = [rx, -ry, -rz]
        elif key.startswith("r_"):
            dst = "l_" + key[2:]
            mirrored[dst] = [rx, -ry, -rz]
        else:
            # Central spine/pelvis/head: preserve pitch rx, mirror yaw ry & roll rz
            mirrored[key] = [rx, -ry, -rz]
    return mirrored


def get_cycle_lock_mode(cycle_cfg: str | dict[str, Any] | None) -> str | None:
    """Return recommended lock_feet_to_ground mode ('clamp' or 'pin') for a locomotion cycle spec."""
    if not cycle_cfg:
        return None
    kind = cycle_cfg if isinstance(cycle_cfg, str) else str(cycle_cfg.get("kind", cycle_cfg.get("type", "run")))
    kind = kind.strip().lower()
    if kind not in LOCOMOTION_CYCLES:
        raise ValidationError(
            f"Unknown locomotion cycle '{kind}'. Available: {sorted(LOCOMOTION_CYCLES)}"
        )
    return str(LOCOMOTION_CYCLES[kind]["default_lock_mode"])


def build_locomotion_keyframes(
    cycle_cfg: str | dict[str, Any],
    duration: float,
    base_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    base_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    height_m: float = 1.75,
) -> dict[str, list[dict[str, Any]]]:
    """
    Generate anatomically grounded 8-phase full-stride (Left + Right) 3D keyframes for a character.

    Supports dict fields:
      - `kind` (or `type`): 'walk' | 'jog' | 'run' | 'sprint' | 'sneak' (or string shorthand)
      - `speed_mps`: optional world travel speed in m/s (auto-locks cadence to stride length to avoid foot skating!)
      - `cycle_hz` (or `stride_hz`): optional full L+R cycles/sec
      - `travel`: 'world' (translate along character's facing +Z rotated by rotation_deg) | 'in_place'
      - `phase_offset`: optional float in [0, 1) to offset cycle start phase
      - `intensity`: optional limb swing multiplier (default 1.0, clamped to [0.5, 1.3])
    """
    if isinstance(cycle_cfg, str):
        cfg: dict[str, Any] = {"kind": cycle_cfg}
    elif isinstance(cycle_cfg, dict):
        cfg = dict(cycle_cfg)
    else:
        raise ValidationError(f"Invalid cycle specification: {cycle_cfg!r}")

    kind = str(cfg.get("kind", cfg.get("type", "run"))).strip().lower()
    if kind not in LOCOMOTION_CYCLES:
        raise ValidationError(
            f"Unknown locomotion cycle '{kind}'. Available: {sorted(LOCOMOTION_CYCLES)}"
        )

    meta = LOCOMOTION_CYCLES[kind]
    height_scale = max(0.3, float(height_m) / 1.75)
    stride_m = float(meta["stride_m"]) * height_scale

    if "speed_mps" in cfg and cfg["speed_mps"] is not None:
        speed_mps = max(0.0, float(cfg["speed_mps"]))
        cycle_hz = float(cfg.get("cycle_hz", cfg.get("stride_hz", max(0.25, speed_mps / max(0.2, stride_m)))))
    else:
        cycle_hz = max(0.25, float(cfg.get("cycle_hz", cfg.get("stride_hz", meta["default_cycle_hz"]))))
        speed_mps = stride_m * cycle_hz

    travel = str(cfg.get("travel", "world")).strip().lower()
    if travel not in {"world", "in_place"}:
        raise ValidationError(f"Unknown cycle travel mode '{travel}'. Expected: world | in_place")

    phase_offset = float(cfg.get("phase_offset", 0.0)) % 1.0
    intensity = float(np.clip(float(cfg.get("intensity", 1.0)), 0.5, 1.3))

    # Build full 8-phase cycle (4 Left-stride phases + 4 mirrored Right-stride phases)
    left_phases = _HALF_CYCLE_PHASES[kind]
    full_phases = list(left_phases) + [_mirror_phase(p) for p in left_phases]
    joint_names = [k for k in full_phases[0] if k != "root_y_off"]

    dur = max(0.1, float(duration))
    dt_phase = 1.0 / (8.0 * cycle_hz)
    # Sample every 1/8 cycle across the full duration (+1 final endpoint so curve stays smooth to dur)
    n_steps = max(2, int(math.ceil(dur / dt_phase)) + 1)
    start_phase_idx = int(round(phase_offset * 8.0)) % 8

    tracks: dict[str, list[dict[str, Any]]] = {j: [] for j in joint_names}
    root_y_track: list[dict[str, Any]] = []

    for step_i in range(n_steps):
        t = round(min(dur, step_i * dt_phase), 5)
        phase = full_phases[(start_phase_idx + step_i) % 8]
        ease_out = "ease_in_out" if step_i < n_steps - 1 else None

        for j in joint_names:
            base_ang = phase[j]
            # Scale limb swing while keeping natural torso/knee signs safe
            ang = [round(float(v) * intensity, 2) for v in base_ang]
            entry: dict[str, Any] = {"t": t, "v": ang}
            if ease_out is not None:
                entry["ease"] = ease_out
            tracks[j].append(entry)

        y_off = float(phase["root_y_off"]) * height_scale
        y_entry: dict[str, Any] = {"t": t, "v": round(float(base_position[1]) + y_off, 4)}
        if ease_out is not None:
            y_entry["ease"] = ease_out
        root_y_track.append(y_entry)
        if t >= dur - 1e-6:
            break

    tracks["root_y"] = root_y_track

    if travel == "world" and speed_mps > 1e-5:
        rot_m = euler_deg_to_matrix(*base_rotation_deg)
        fwd = rot_m @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Keep horizontal ground movement strictly on XZ plane (zero unintended vertical ramp!)
        fwd[1] = 0.0
        n_fwd = float(np.linalg.norm(fwd))
        if n_fwd > 1e-6:
            fwd /= n_fwd
        else:
            fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        dist = speed_mps * dur
        x0, z0 = float(base_position[0]), float(base_position[2])
        x1 = x0 + float(fwd[0]) * dist
        z1 = z0 + float(fwd[2]) * dist
        tracks["root_x"] = [
            {"t": 0.0, "v": round(x0, 4), "ease": "linear"},
            {"t": round(dur, 5), "v": round(x1, 4)},
        ]
        tracks["root_z"] = [
            {"t": 0.0, "v": round(z0, 4), "ease": "linear"},
            {"t": round(dur, 5), "v": round(z1, 4)},
        ]

    return tracks
