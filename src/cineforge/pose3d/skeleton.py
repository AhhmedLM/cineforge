"""Articulated 3D humanoid skeleton with forward kinematics, proportions, and IK hooks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.types import PoseCharacterSpec, ValidationError
from .ik import lock_feet_to_ground, solve_fabrik, solve_two_bone_ik
from .presets import get_pose_preset

PROPORTION_PRESETS: dict[str, dict[str, float]] = {
    "adult": {
        "shoulder_width": 1.0,
        "hip_width": 1.0,
        "torso_len": 1.0,
        "arm_len": 1.0,
        "leg_len": 1.0,
        "head_scale": 1.0,
        "thickness": 1.0,
    },
    "heroic": {
        "shoulder_width": 1.18,
        "hip_width": 0.96,
        "torso_len": 1.04,
        "arm_len": 1.04,
        "leg_len": 1.06,
        "head_scale": 0.94,
        "thickness": 1.08,
    },
    "child": {
        "shoulder_width": 0.85,
        "hip_width": 0.88,
        "torso_len": 0.92,
        "arm_len": 0.88,
        "leg_len": 0.82,
        "head_scale": 1.32,
        "thickness": 0.92,
    },
    "tall_slim": {
        "shoulder_width": 0.92,
        "hip_width": 0.90,
        "torso_len": 1.06,
        "arm_len": 1.08,
        "leg_len": 1.12,
        "head_scale": 0.96,
        "thickness": 0.84,
    },
    "bulky": {
        "shoulder_width": 1.28,
        "hip_width": 1.14,
        "torso_len": 1.00,
        "arm_len": 0.98,
        "leg_len": 0.96,
        "head_scale": 0.98,
        "thickness": 1.30,
    },
    "stylized": {
        "shoulder_width": 1.04,
        "hip_width": 0.92,
        "torso_len": 0.96,
        "arm_len": 1.04,
        "leg_len": 1.08,
        "head_scale": 1.16,
        "thickness": 0.94,
    },
}

# Parent map defining the 29-node anatomical hierarchy (25 body joints + 4 face landmarks)
JOINT_PARENTS: dict[str, str | None] = {
    "pelvis": None,
    "spine_lower": "pelvis",
    "spine_upper": "spine_lower",
    "chest": "spine_upper",
    "neck": "chest",
    "head": "neck",
    "head_top": "head",
    "nose": "head",
    "l_eye": "head",
    "r_eye": "head",
    "l_ear": "head",
    "r_ear": "head",
    "l_clavicle": "chest",
    "l_shoulder": "l_clavicle",
    "l_elbow": "l_shoulder",
    "l_wrist": "l_elbow",
    "l_hand": "l_wrist",
    "r_clavicle": "chest",
    "r_shoulder": "r_clavicle",
    "r_elbow": "r_shoulder",
    "r_wrist": "r_elbow",
    "r_hand": "r_wrist",
    "l_hip": "pelvis",
    "l_knee": "l_hip",
    "l_ankle": "l_knee",
    "l_foot": "l_ankle",
    "r_hip": "pelvis",
    "r_knee": "r_hip",
    "r_ankle": "r_knee",
    "r_foot": "r_ankle",
}

JOINT_ORDER: list[str] = list(JOINT_PARENTS.keys())


def euler_deg_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Convert Euler XYZ rotation angles in degrees to a 3x3 rotation matrix (Rz @ Ry @ Rx)."""
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


@dataclass
class PosedCharacter:
    """Evaluated 3D character pose with world-space joints, orientations, and body scale."""

    name: str
    joints_world: dict[str, np.ndarray]
    rotations_world: dict[str, np.ndarray]
    proportions: dict[str, float]
    height_scale: float
    spec: PoseCharacterSpec = field(repr=False)


class HumanoidSkeleton:
    """Parametric 3D humanoid rig supporting proportions, FK presets, overrides, and IK."""

    def __init__(self, height_m: float = 1.75, proportions: str | dict[str, float] = "adult") -> None:
        self.height_m = float(height_m)
        self.height_scale = self.height_m / 1.75
        if isinstance(proportions, str):
            if proportions not in PROPORTION_PRESETS:
                raise ValidationError(
                    f"Unknown proportion preset '{proportions}'. Available: {sorted(PROPORTION_PRESETS)}"
                )
            self.props = dict(PROPORTION_PRESETS[proportions])
        elif isinstance(proportions, dict):
            base = dict(PROPORTION_PRESETS["adult"])
            base.update({k: float(v) for k, v in proportions.items()})
            self.props = base
        else:
            raise ValidationError(f"Invalid proportions specification: {proportions!r}")

        self.base_offsets = self._build_offsets()

    def _build_offsets(self) -> dict[str, np.ndarray]:
        s = self.height_scale
        p = self.props
        sw = p["shoulder_width"]
        hw = p["hip_width"]
        tl = p["torso_len"]
        al = p["arm_len"]
        ll = p["leg_len"]
        hs = p["head_scale"]

        # Pelvis sits at ~0.95m at default 1.75m height
        pelvis_y = (0.43 + 0.43 + 0.085) * ll * s
        offsets: dict[str, tuple[float, float, float]] = {
            "pelvis": (0.0, pelvis_y, 0.0),
            "spine_lower": (0.0, 0.12 * tl * s, 0.0),
            "spine_upper": (0.0, 0.16 * tl * s, 0.0),
            "chest": (0.0, 0.18 * tl * s, 0.0),
            "neck": (0.0, 0.09 * tl * s, 0.0),
            "head": (0.0, 0.10 * hs * s, 0.01 * s),
            "head_top": (0.0, 0.145 * hs * s, 0.0),
            "nose": (0.0, 0.015 * hs * s, 0.105 * hs * s),
            "l_eye": (0.035 * hs * s, 0.042 * hs * s, 0.092 * hs * s),
            "r_eye": (-0.035 * hs * s, 0.042 * hs * s, 0.092 * hs * s),
            "l_ear": (0.082 * hs * s, 0.032 * hs * s, 0.005 * hs * s),
            "r_ear": (-0.082 * hs * s, 0.032 * hs * s, 0.005 * hs * s),
            # Left arm (+X)
            "l_clavicle": (0.075 * sw * s, 0.04 * tl * s, 0.0),
            "l_shoulder": (0.125 * sw * s, -0.01 * tl * s, 0.0),
            "l_elbow": (0.0, -0.29 * al * s, 0.0),
            "l_wrist": (0.0, -0.26 * al * s, 0.0),
            "l_hand": (0.0, -0.11 * al * s, 0.01 * s),
            # Right arm (-X)
            "r_clavicle": (-0.075 * sw * s, 0.04 * tl * s, 0.0),
            "r_shoulder": (-0.125 * sw * s, -0.01 * tl * s, 0.0),
            "r_elbow": (0.0, -0.29 * al * s, 0.0),
            "r_wrist": (0.0, -0.26 * al * s, 0.0),
            "r_hand": (0.0, -0.11 * al * s, 0.01 * s),
            # Left leg (+X)
            "l_hip": (0.102 * hw * s, -0.04 * ll * s, 0.0),
            "l_knee": (0.0, -0.43 * ll * s, 0.0),
            "l_ankle": (0.0, -0.43 * ll * s, 0.0),
            "l_foot": (0.0, -0.04 * ll * s, 0.14 * ll * s),
            # Right leg (-X)
            "r_hip": (-0.102 * hw * s, -0.04 * ll * s, 0.0),
            "r_knee": (0.0, -0.43 * ll * s, 0.0),
            "r_ankle": (0.0, -0.43 * ll * s, 0.0),
            "r_foot": (0.0, -0.04 * ll * s, 0.14 * ll * s),
        }
        return {k: np.array(v, dtype=np.float64) for k, v in offsets.items()}

    def pose(self, spec: PoseCharacterSpec) -> PosedCharacter:
        """Evaluate full FK + IK + ground lock for a PoseCharacterSpec."""
        rot_dict = get_pose_preset(spec.preset) if spec.preset else {}
        for jname, euler in spec.joint_rotations.items():
            if jname not in JOINT_PARENTS:
                raise ValidationError(
                    f"Unknown joint '{jname}' for character '{spec.name}'. "
                    f"Valid joints: {JOINT_ORDER}"
                )
            if len(euler) != 3:
                raise ValidationError(f"Joint rotation for '{jname}' must have 3 angles [rx, ry, rz]")
            rot_dict[jname] = [float(euler[0]), float(euler[1]), float(euler[2])]

        world_pos = np.array(spec.position, dtype=np.float64)
        world_rot = euler_deg_to_matrix(*spec.rotation_deg)

        joints_w: dict[str, np.ndarray] = {}
        rots_w: dict[str, np.ndarray] = {}

        for jname in JOINT_ORDER:
            parent = JOINT_PARENTS[jname]
            local_euler = rot_dict.get(jname, [0.0, 0.0, 0.0])
            local_r = euler_deg_to_matrix(*local_euler)
            if parent is None:
                rots_w[jname] = world_rot @ local_r
                joints_w[jname] = world_pos + world_rot @ self.base_offsets[jname]
            else:
                parent_r = rots_w[parent]
                joints_w[jname] = joints_w[parent] + parent_r @ self.base_offsets[jname]
                rots_w[jname] = parent_r @ local_r

        # Apply optional IK targets
        self._apply_ik_targets(joints_w, spec.ik_targets)

        if spec.lock_feet_to_ground:
            joints_w = lock_feet_to_ground(
                joints_w,
                sole_thickness=0.042 * self.height_scale,
                ground_y=float(spec.position[1]),
            )

        return PosedCharacter(
            name=spec.name,
            joints_world=joints_w,
            rotations_world=rots_w,
            proportions=dict(self.props),
            height_scale=self.height_scale,
            spec=spec,
        )

    def _apply_ik_targets(
        self,
        joints_w: dict[str, np.ndarray],
        ik_targets: dict[str, dict[str, Any]],
    ) -> None:
        limb_chains = {
            "l_wrist": ("l_shoulder", "l_elbow", "l_wrist", "l_hand", np.array([0.4, -0.2, -0.8])),
            "r_wrist": ("r_shoulder", "r_elbow", "r_wrist", "r_hand", np.array([-0.4, -0.2, -0.8])),
            "l_ankle": ("l_hip", "l_knee", "l_ankle", "l_foot", np.array([0.1, 0.0, 1.0])),
            "r_ankle": ("r_hip", "r_knee", "r_ankle", "r_foot", np.array([-0.1, 0.0, 1.0])),
        }
        for effector, cfg in ik_targets.items():
            if not isinstance(cfg, dict) or "target" not in cfg:
                raise ValidationError(
                    f"IK target for '{effector}' must be a dict containing 'target': [x, y, z]"
                )
            target = np.array(cfg["target"], dtype=np.float64)
            if effector in limb_chains:
                root_j, mid_j, end_j, tip_j, default_pole_off = limb_chains[effector]
                pole = (
                    np.array(cfg["pole"], dtype=np.float64)
                    if "pole" in cfg and cfg["pole"] is not None
                    else joints_w[root_j] + default_pole_off
                )
                old_tip_offset = joints_w[tip_j] - joints_w[end_j]
                old_forearm = joints_w[end_j] - joints_w[mid_j]
                new_mid, new_end = solve_two_bone_ik(
                    joints_w[root_j], joints_w[mid_j], joints_w[end_j], target, pole_hint=pole
                )
                joints_w[mid_j] = new_mid
                joints_w[end_j] = new_end
                # Align hand/foot smoothly with the new end segment direction
                if effector.endswith("wrist"):
                    new_dir = new_end - new_mid
                    n_dir = float(np.linalg.norm(new_dir))
                    tip_len = float(np.linalg.norm(old_tip_offset))
                    if n_dir > 1e-6:
                        joints_w[tip_j] = new_end + (new_dir / n_dir) * tip_len
                    else:
                        joints_w[tip_j] = new_end + old_tip_offset
                else:
                    # Keep foot horizontal forward relative to ankle shift
                    _ = old_forearm
                    joints_w[tip_j] = new_end + old_tip_offset
            elif effector == "head":
                chain_keys = ["pelvis", "spine_lower", "spine_upper", "chest", "neck", "head"]
                old_head = joints_w["head"].copy()
                solved = solve_fabrik([joints_w[k] for k in chain_keys], target)
                for k, pt in zip(chain_keys, solved):
                    joints_w[k] = pt
                delta = joints_w["head"] - old_head
                for face_k in ("head_top", "nose", "l_eye", "r_eye", "l_ear", "r_ear"):
                    joints_w[face_k] = joints_w[face_k] + delta
            else:
                raise ValidationError(
                    f"Unsupported IK effector '{effector}'. Supported: {sorted(list(limb_chains) + ['head'])}"
                )
