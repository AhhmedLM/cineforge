"""Built-in cinematic 3D pose presets with composable joint Euler rotations (degrees)."""

from __future__ import annotations

from ..core.types import ValidationError

# Euler rotation convention per joint: [rx_pitch, ry_yaw, rz_roll] in degrees
# Character faces +Z, +Y up, +X is character's left (viewer's right), -X is character's right (viewer's left).
# For limbs hanging along -Y (Rx(rx) @ [0, -1, 0] = [0, -cos(rx), -sin(rx)]):
#   -rx swings forward (+Z), +rx swings backward (-Z)
#   Therefore: hip forward = -rx, natural knee bend backward = +rx,
#              shoulder forward = -rx, natural elbow bend forward = -rx
#   For trunk/spine pointing along +Y: +rx leans forward (+Z), -rx leans backward (-Z)
#   For left arm (+X side): +rz abducts arm outward/upward, -rz adducts inward
#   For right arm (-X side): -rz abducts arm outward/upward, +rz adducts inward
POSE_PRESETS: dict[str, dict[str, list[float]]] = {
    "neutral": {
        "l_shoulder": [0.0, 0.0, 12.0],
        "r_shoulder": [0.0, 0.0, -12.0],
        "l_elbow": [-6.0, 0.0, 0.0],
        "r_elbow": [-6.0, 0.0, 0.0],
    },
    "standing_hero": {
        "pelvis": [0.0, -14.0, 0.0],
        "spine_upper": [3.0, 8.0, 0.0],
        "chest": [2.0, 6.0, 0.0],
        "neck": [0.0, 6.0, 0.0],
        "head": [-3.0, 6.0, -2.0],
        "l_shoulder": [8.0, 0.0, 18.0],
        "l_elbow": [-24.0, 0.0, -6.0],
        "r_shoulder": [-6.0, 0.0, -20.0],
        "r_elbow": [-32.0, 0.0, 8.0],
        "l_hip": [-8.0, 8.0, 6.0],
        "l_knee": [8.0, 0.0, 0.0],
        "r_hip": [10.0, -8.0, -5.0],
        "r_knee": [6.0, 0.0, 0.0],
    },
    "talking_expressive": {
        "pelvis": [0.0, -10.0, 0.0],
        "spine_upper": [4.0, 6.0, 0.0],
        "head": [-4.0, 8.0, 3.0],
        "r_shoulder": [-46.0, 12.0, -28.0],
        "r_elbow": [-68.0, -10.0, 12.0],
        "l_shoulder": [-18.0, -6.0, 18.0],
        "l_elbow": [-36.0, 0.0, -8.0],
        "l_hip": [-4.0, 6.0, 4.0],
        "r_hip": [6.0, -6.0, -4.0],
    },
    "pointing": {
        "pelvis": [0.0, -22.0, 0.0],
        "spine_upper": [4.0, 12.0, 0.0],
        "head": [-2.0, 12.0, 0.0],
        "r_shoulder": [-84.0, 14.0, -16.0],
        "r_elbow": [-10.0, 0.0, 0.0],
        "l_shoulder": [10.0, 0.0, 18.0],
        "l_elbow": [-35.0, 0.0, -8.0],
        "l_hip": [-10.0, 8.0, 6.0],
        "r_hip": [14.0, -6.0, -5.0],
        "r_knee": [10.0, 0.0, 0.0],
    },
    "walking_stride": {
        "pelvis": [4.0, -8.0, 0.0],
        "spine_upper": [6.0, 12.0, 0.0],
        "head": [-4.0, 4.0, 0.0],
        "l_hip": [-28.0, 0.0, 2.0],
        "l_knee": [18.0, 0.0, 0.0],
        "r_hip": [24.0, 0.0, -2.0],
        "r_knee": [34.0, 0.0, 0.0],
        "r_shoulder": [-28.0, 0.0, -14.0],
        "r_elbow": [-26.0, 0.0, 0.0],
        "l_shoulder": [26.0, 0.0, 14.0],
        "l_elbow": [-20.0, 0.0, 0.0],
    },
    "running": {
        "pelvis": [14.0, -10.0, 0.0],
        "spine_upper": [12.0, 16.0, 0.0],
        "head": [-14.0, 6.0, 0.0],
        "l_hip": [-48.0, 0.0, 2.0],
        "l_knee": [42.0, 0.0, 0.0],
        "r_hip": [36.0, 0.0, -2.0],
        "r_knee": [68.0, 0.0, 0.0],
        "r_shoulder": [-52.0, 0.0, -16.0],
        "r_elbow": [-85.0, 0.0, 0.0],
        "l_shoulder": [44.0, 0.0, 16.0],
        "l_elbow": [-75.0, 0.0, 0.0],
    },
    "seated": {
        "pelvis": [-6.0, -10.0, 0.0],
        "spine_upper": [8.0, 5.0, 0.0],
        "head": [-3.0, 8.0, 0.0],
        "l_hip": [-88.0, 6.0, 6.0],
        "l_knee": [86.0, 0.0, 0.0],
        "r_hip": [-88.0, -6.0, -6.0],
        "r_knee": [88.0, 0.0, 0.0],
        "l_shoulder": [-22.0, 0.0, 18.0],
        "l_elbow": [-58.0, 0.0, -10.0],
        "r_shoulder": [-24.0, 0.0, -18.0],
        "r_elbow": [-56.0, 0.0, 10.0],
    },
    "looking_back": {
        "pelvis": [0.0, 145.0, 0.0],
        "spine_upper": [2.0, -28.0, 0.0],
        "chest": [0.0, -24.0, 0.0],
        "neck": [0.0, -24.0, 0.0],
        "head": [-4.0, -32.0, 4.0],
        "l_shoulder": [6.0, 0.0, 16.0],
        "l_elbow": [-18.0, 0.0, 0.0],
        "r_shoulder": [-8.0, 0.0, -16.0],
        "r_elbow": [-22.0, 0.0, 0.0],
    },
    "defensive_guard": {
        "pelvis": [8.0, -35.0, 0.0],
        "spine_upper": [10.0, 15.0, 0.0],
        "head": [-8.0, 22.0, -4.0],
        "l_shoulder": [-62.0, -18.0, 24.0],
        "l_elbow": [-96.0, 0.0, -18.0],
        "r_shoulder": [-52.0, 24.0, -28.0],
        "r_elbow": [-104.0, 0.0, 22.0],
        "l_hip": [-26.0, 10.0, 12.0],
        "l_knee": [34.0, 0.0, 0.0],
        "r_hip": [18.0, -12.0, -12.0],
        "r_knee": [28.0, 0.0, 0.0],
    },
    "kneeling": {
        "pelvis": [6.0, -12.0, 0.0],
        "spine_upper": [8.0, 6.0, 0.0],
        "head": [-6.0, 6.0, 0.0],
        "l_hip": [-82.0, 6.0, 8.0],
        "l_knee": [86.0, 0.0, 0.0],
        "r_hip": [14.0, -4.0, -6.0],
        "r_knee": [102.0, 0.0, 0.0],
        "l_shoulder": [-24.0, 0.0, 18.0],
        "l_elbow": [-52.0, 0.0, 0.0],
        "r_shoulder": [-10.0, 0.0, -18.0],
        "r_elbow": [-32.0, 0.0, 0.0],
    },
}


def get_pose_preset(name: str) -> dict[str, list[float]]:
    """Return a deep copy of the named pose preset joint rotation dict."""
    if name not in POSE_PRESETS:
        raise ValidationError(f"Unknown pose preset '{name}'. Available: {sorted(POSE_PRESETS)}")
    return {k: list(v) for k, v in POSE_PRESETS[name].items()}
