"""World-space Light Direction Blockout: consistent camera-space lighting, shadows, rim side, and AI prompts across cuts."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..core.types import LightBlockoutConfig
from ..scene3d.lighting import kelvin_to_rgb
from .camera3d import Camera3D


def resolve_light_blockout(
    blockout: LightBlockoutConfig,
    cam: Camera3D,
) -> dict[str, Any]:
    """
    Transform a scene-wide world-space LightBlockoutConfig into exact camera-space lighting,
    projected ground shadow vector, rim-light side, shot.yaml lights block, and Nano Banana 3
    prompt directive for a specific camera angle.
    """
    wdir = np.array(blockout.resolved_world_dir(), dtype=np.float64)
    cdir = cam.world_dir_to_camera(wdir)
    cnorm = float(np.linalg.norm(cdir))
    if cnorm > 1e-6:
        cdir = cdir / cnorm
    # Note: camera3d uses +Z forward (away from camera into scene), whereas scene3d.lighting uses
    # +Z toward camera (viewer side). Flip Z so scene3d.lighting direction matches camera view!
    lx, ly, lz_scene = float(cdir[0]), float(cdir[1]), float(-cdir[2])

    # Shadow direction vector in 2D image coordinates (opposite of key light projection on ground)
    skew_x = float(np.clip(-lx / max(0.25, abs(ly) + 0.35), -2.0, 2.0))
    base_sy = float(np.clip(0.24 + 0.18 * (1.0 - min(1.0, abs(ly))), 0.16, 0.46))
    scale_y = -base_sy if lz_scene < -0.15 else base_sy
    shadow_dx = skew_x
    shadow_dy = -scale_y  # image Y increases downward; positive scale_y projects upward (-Y)

    # Human/AI-readable directional descriptors
    horiz_desc = "screen-right" if lx > 0.22 else ("screen-left" if lx < -0.22 else "center")
    depth_desc = "backlit (from behind subject)" if lz_scene < -0.18 else (
        "front-lit" if lz_scene > 0.25 else "side-lit"
    )
    elev_desc = "high overhead" if ly > 0.72 else ("low-angle" if ly < 0.28 else "mid-high")
    rim_side = "right" if lx > 0.18 else ("left" if lx < -0.18 else "top")
    shadow_side = "left" if lx > 0.18 else ("right" if lx < -0.18 else "underfoot")
    shadow_depth = "forward toward camera" if lz_scene < -0.15 else "away into background"

    kelvin = float(blockout.color_kelvin)
    temp_label = (
        "warm candle/golden" if kelvin < 3400 else (
            "warm late-afternoon sunlight" if kelvin < 4600 else (
                "neutral daylight" if kelvin < 6200 else "cool moonlit/overcast blue"
            )
        )
    )

    prompt_directive = (
        f"Lighting locked ({int(round(kelvin))}K {temp_label}): key light from {elev_desc} {horiz_desc} "
        f"({depth_desc}); crisp rim light along {rim_side} edges of character silhouette; "
        f"ground shadows cast toward {shadow_side} and {shadow_depth}."
    )

    # Ready-to-drop shot.yaml lights specification for this exact camera angle
    rim_dir = [round(-lx * 0.85 if abs(lx) > 0.15 else 0.0, 3), round(max(0.25, ly * 0.65), 3), round(0.25, 3)]
    shot_lights = [
        {
            "kind": "ambient",
            "color_kelvin": round(float(blockout.ambient_kelvin), 1),
            "intensity": round(float(blockout.ambient_intensity), 3),
        },
        {
            "kind": "directional",
            "color_kelvin": round(kelvin, 1),
            "intensity": round(float(blockout.intensity), 3),
            "direction": [round(lx, 4), round(ly, 4), round(lz_scene, 4)],
            "cast_shadow": True,
            "shadow_opacity": round(float(blockout.shadow_opacity), 3),
            "shadow_softness": round(float(blockout.shadow_softness), 1),
        },
        {
            "kind": "rim",
            "color_kelvin": round(kelvin, 1),
            "intensity": round(float(blockout.rim_intensity), 3),
            "direction": rim_dir,
            "rim_preserve_lines": True,
        },
    ]

    return {
        "world_dir": [round(float(v), 4) for v in wdir],
        "camera_space_dir": [round(lx, 4), round(ly, 4), round(lz_scene, 4)],
        "color_kelvin": round(kelvin, 1),
        "ambient_kelvin": round(float(blockout.ambient_kelvin), 1),
        "rim_side": rim_side,
        "shadow_vector_2d": {
            "skew_x": round(skew_x, 4),
            "scale_y": round(scale_y, 4),
            "dir_xy": [round(shadow_dx, 4), round(shadow_dy, 4)],
        },
        "prompt_directive": prompt_directive,
        "shot_lights": shot_lights,
    }


def draw_light_blockout_overlay(
    image_bgr: np.ndarray,
    cam: Camera3D,
    blockout: LightBlockoutConfig,
) -> np.ndarray:
    """
    Draw a visual Light Direction Blockout compass (key light 3D arrow, Kelvin color swatch,
    and ground shadow alignment arrow) onto a reference image for unambiguous AI/human inspection.
    """
    out = image_bgr.copy()
    h, w = out.shape[:2]
    info = resolve_light_blockout(blockout, cam)
    lx, ly, lz = info["camera_space_dir"]
    r, g, b = kelvin_to_rgb(blockout.color_kelvin)
    light_bgr = (int(round(b * 255)), int(round(g * 255)), int(round(r * 255)))

    # Top-right compact HUD box
    box_w = max(210, int(w * 0.16))
    box_h = max(118, int(h * 0.14))
    x0 = max(8, w - box_w - 14)
    y0 = 14
    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (18, 20, 24), -1)
    out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0.0)
    cv2.rectangle(out, (x0, y0), (x0 + box_w, y0 + box_h), (95, 105, 120), 1, cv2.LINE_AA)

    cx = x0 + box_w // 2
    cy = y0 + int(box_h * 0.56)
    arrow_r = max(24, int(min(box_w, box_h) * 0.30))

    # Draw target origin dot (subject)
    cv2.circle(out, (cx, cy), 4, (220, 225, 235), -1, cv2.LINE_AA)

    # Key light vector points FROM light source TOWARD subject
    src_x = int(round(cx + lx * arrow_r))
    src_y = int(round(cy - ly * arrow_r))
    cv2.circle(out, (src_x, src_y), 7, light_bgr, -1, cv2.LINE_AA)
    cv2.arrowedLine(out, (src_x, src_y), (cx, cy), light_bgr, 2, cv2.LINE_AA, tipLength=0.28)

    # Shadow alignment vector (dashed-style cool arrow extending opposite of light on ground)
    sh = info["shadow_vector_2d"]
    sdx, sdy = float(sh["dir_xy"][0]), float(sh["dir_xy"][1])
    sn = max(1e-4, math.hypot(sdx, sdy))
    sh_x = int(round(cx + (sdx / sn) * arrow_r * 0.85))
    sh_y = int(round(cy + (sdy / sn) * arrow_r * 0.55))
    cv2.arrowedLine(out, (cx, cy), (sh_x, sh_y), (140, 165, 210), 2, cv2.LINE_AA, tipLength=0.30)

    # Labels
    label = f"KEY {int(round(blockout.color_kelvin))}K | RIM:{info['rim_side'].upper()}"
    cv2.putText(out, label, (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
    depth_tag = "BACKLIT" if lz < -0.15 else ("FRONT" if lz > 0.25 else "SIDE")
    sub_lbl = f"{depth_tag} [{lx:+.2f},{ly:+.2f},{lz:+.2f}]"
    cv2.putText(out, sub_lbl, (x0 + 8, y0 + box_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
    return out
