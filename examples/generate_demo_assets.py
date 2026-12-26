#!/usr/bin/env python3
"""Generate clean synthetic painterly Master-Split assets + 3D Pose maps + speech WAV for demo & CI."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from cineforge.audio.mixer import write_wav_pcm16
from cineforge.core.config import dump_manifest
from cineforge.core.image_io import composite_over_bgr, save_image
from cineforge.core.types import Camera3DConfig, PoseCharacterSpec, PoseSceneConfig
from cineforge.pose3d.renderer import render_pose_scene


def build_demo_assets(out_dir: str | Path = "examples/demo_assets", width: int = 1920, height: int = 1080) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Stage 3D Pose first to obtain exact geometry, depth/normal maps, and Auto-Rig JSON!
    pose_cfg = PoseSceneConfig(
        camera=Camera3DConfig(preset="medium", width=width, height=height),
        characters=[
            PoseCharacterSpec(
                name="hero",
                preset="talking_expressive",
                proportions="heroic",
                rotation_deg=(0.0, -8.0, 0.0),
            )
        ],
        outputs=["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"],
    )
    pose_out = render_pose_scene(pose_cfg)
    assert pose_out.depth is not None and pose_out.normal is not None and pose_out.rig_data is not None

    save_image(out / "pose_depth.png", pose_out.depth)
    save_image(out / "pose_normal.png", pose_out.normal)
    rig = pose_out.rig_data["characters"]["hero"]
    dump_manifest(out / "rig.json", pose_out.rig_data)

    # 2. Paint a warm stylized desert courtyard background (bg_clean.png)
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    horizon_y = int(height * 0.62)
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        # Warm twilight sky gradient (BGR)
        b = int(120 - 45 * t)
        g = int(105 + 45 * t)
        r = int(95 + 115 * t)
        bg[y, :] = (b, g, r)
    for y in range(horizon_y, height):
        t = (y - horizon_y) / max(1, height - horizon_y)
        b = int(68 - 22 * t)
        g = int(98 - 28 * t)
        r = int(138 - 35 * t)
        bg[y, :] = (b, g, r)

    # Architectural silhouette arch & desert dunes
    pts_dune = np.array(
        [[0, horizon_y], [int(width * 0.28), int(horizon_y - 75)], [int(width * 0.58), int(horizon_y - 30)],
         [int(width * 0.85), int(horizon_y - 95)], [width, int(horizon_y - 40)], [width, horizon_y]],
        dtype=np.int32,
    )
    cv2.fillPoly(bg, [pts_dune], (72, 92, 128))
    # Subtle stone wall on left with warm lantern alcove
    cv2.rectangle(bg, (0, int(height * 0.14)), (int(width * 0.22), int(height * 0.72)), (58, 74, 96), -1)
    cv2.circle(bg, (int(width * 0.25), int(height * 0.56)), 26, (110, 195, 255), -1, cv2.LINE_AA)
    bg = cv2.GaussianBlur(bg, (3, 3), 0.6)

    # 3. Paint a stylized 2D hand-drawn character aligned exactly to the 3D rig joints!
    char_rgba = np.zeros((height, width, 4), dtype=np.uint8)
    j2d = rig["joints_2d"]

    def pt(name: str) -> tuple[int, int]:
        return (int(round(j2d[name][0])), int(round(j2d[name][1])))

    # Scale ink stroke and facial feature sizes cleanly to target resolution
    sc = width / 1920.0

    def draw_ink_limb(a: str, b: str, thick: int, fill_bgr: tuple[int, int, int]) -> None:
        pa, pb = pt(a), pt(b)
        t_px = max(4, int(round(thick * sc)))
        ink_px = max(2, int(round(8 * sc)))
        cv2.line(char_rgba, pa, pb, (24, 22, 26, 255), t_px + ink_px, cv2.LINE_AA)
        cv2.line(char_rgba, pa, pb, (*fill_bgr, 255), t_px, cv2.LINE_AA)

    # Legs / boots
    draw_ink_limb("l_hip", "l_knee", 56, (68, 76, 92))
    draw_ink_limb("l_knee", "l_ankle", 44, (54, 60, 74))
    draw_ink_limb("r_hip", "r_knee", 56, (68, 76, 92))
    draw_ink_limb("r_knee", "r_ankle", 44, (54, 60, 74))

    # Tunic torso
    pad_x = max(6, int(round(18 * sc)))
    pad_y = max(4, int(round(12 * sc)))
    torso_pts = np.array(
        [
            [pt("r_shoulder")[0] - pad_x, pt("r_shoulder")[1] - pad_y],
            [pt("l_shoulder")[0] + pad_x, pt("l_shoulder")[1] - pad_y],
            [pt("l_hip")[0] + pad_x, pt("l_hip")[1] + pad_y * 2],
            [pt("r_hip")[0] - pad_x, pt("r_hip")[1] + pad_y * 2],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(char_rgba, [torso_pts], (64, 96, 146, 255))
    cv2.polylines(char_rgba, [torso_pts], True, (24, 22, 26, 255), max(2, int(round(5 * sc))), cv2.LINE_AA)

    # Scarf collar
    neck_p = pt("neck")
    cv2.ellipse(char_rgba, neck_p, (max(14, int(round(58 * sc))), max(6, int(round(22 * sc)))), 0, 0, 360, (46, 62, 134, 255), -1, cv2.LINE_AA)
    cv2.ellipse(char_rgba, neck_p, (max(14, int(round(58 * sc))), max(6, int(round(22 * sc)))), 0, 0, 360, (24, 22, 26, 255), max(2, int(round(4 * sc))), cv2.LINE_AA)

    # Segmented arms
    draw_ink_limb("r_shoulder", "r_elbow", 42, (74, 108, 158))
    draw_ink_limb("r_elbow", "r_wrist", 34, (132, 168, 206))
    draw_ink_limb("l_shoulder", "l_elbow", 42, (74, 108, 158))
    draw_ink_limb("l_elbow", "l_wrist", 34, (132, 168, 206))

    # Head + hair + eyebrows + eyes + resting closed mouth
    head_p = pt("head")
    hrx, hry = max(18, int(round(62 * sc))), max(22, int(round(76 * sc)))
    hy_off = int(round(6 * sc))
    cv2.ellipse(char_rgba, (head_p[0], head_p[1] - hy_off), (hrx, hry), 0, 0, 360, (148, 178, 214, 255), -1, cv2.LINE_AA)
    cv2.ellipse(char_rgba, (head_p[0], head_p[1] - hy_off), (hrx, hry), 0, 0, 360, (24, 22, 26, 255), max(2, int(round(5 * sc))), cv2.LINE_AA)
    # Stylized dark hair crown + headband (gives rich upper-face texture for ECC alignment)
    cv2.ellipse(char_rgba, (head_p[0], head_p[1] - int(round(42 * sc))), (hrx + 2, max(12, int(round(42 * sc)))), 0, 180, 360, (34, 30, 38, 255), -1, cv2.LINE_AA)
    cv2.line(char_rgba, (head_p[0] - hrx + 4, head_p[1] - int(round(36 * sc))), (head_p[0] + hrx - 4, head_p[1] - int(round(36 * sc))), (46, 62, 134, 255), max(3, int(round(9 * sc))), cv2.LINE_AA)

    # Eyes & eyebrows (open)
    le, re = pt("l_eye"), pt("r_eye")
    erx, ery = max(3, int(round(10 * sc))), max(2, int(round(7 * sc)))
    for ep in (le, re):
        cv2.ellipse(char_rgba, ep, (erx, ery), 0, 0, 360, (245, 245, 245, 255), -1, cv2.LINE_AA)
        cv2.circle(char_rgba, ep, max(2, int(round(4 * sc))), (32, 28, 36, 255), -1, cv2.LINE_AA)
        cv2.ellipse(char_rgba, ep, (erx + 1, ery + 1), 0, 0, 360, (24, 22, 26, 255), max(1, int(round(2 * sc))), cv2.LINE_AA)
        brow_y = ep[1] - max(4, int(round(12 * sc)))
        cv2.line(char_rgba, (ep[0] - erx, brow_y), (ep[0] + erx, brow_y), (28, 24, 30, 255), max(2, int(round(3 * sc))), cv2.LINE_AA)

    mx, my, _, _ = rig["mouth_ellipse"]
    m_half_w = max(5, int(round(16 * sc)))
    cv2.line(char_rgba, (mx - m_half_w, my), (mx + m_half_w, my), (36, 28, 34, 255), max(1, int(round(3 * sc))), cv2.LINE_AA)

    # 4. Compose master.png (with painted contact shadow) & facial viseme/blink plates
    sh_cx, sh_cy, sh_rx, sh_ry = rig["shadow_ellipse"]
    bg_with_shadow = bg.copy()
    shadow_ov = bg.copy()
    cv2.ellipse(shadow_ov, (sh_cx, sh_cy), (sh_rx, sh_ry), 0, 0, 360, (24, 32, 46), -1, cv2.LINE_AA)
    bg_with_shadow = cv2.addWeighted(bg_with_shadow, 0.55, shadow_ov, 0.45, 0)
    master = composite_over_bgr(bg_with_shadow, char_rgba)

    def make_mouth_plate(rx: int, ry: int) -> np.ndarray:
        c = char_rgba.copy()
        srx, sry = max(3, int(round(rx * sc))), max(2, int(round(ry * sc)))
        cv2.ellipse(c, (mx, my), (max(7, int(round(22 * sc))), max(6, int(round(18 * sc)))), 0, 0, 360, (148, 178, 214, 255), -1, cv2.LINE_AA)
        cv2.ellipse(c, (mx, my), (srx, sry), 0, 0, 360, (44, 34, 78, 255), -1, cv2.LINE_AA)
        cv2.ellipse(c, (mx, my), (srx, sry), 0, 0, 360, (24, 22, 26, 255), max(1, int(round(2 * sc))), cv2.LINE_AA)
        return composite_over_bgr(bg_with_shadow, c)

    mouth_half = make_mouth_plate(15, 6)
    mouth_round = make_mouth_plate(10, 12)
    mouth_open = make_mouth_plate(18, 14)

    eyes_c = char_rgba.copy()
    for ep in (le, re):
        cv2.ellipse(eyes_c, ep, (erx + 2, ery + 2), 0, 0, 360, (148, 178, 214, 255), -1, cv2.LINE_AA)
        cv2.ellipse(eyes_c, ep, (erx, max(1, int(round(3 * sc)))), 0, 0, 180, (24, 22, 26, 255), max(1, int(round(3 * sc))), cv2.LINE_AA)
    eyes_closed = composite_over_bgr(bg_with_shadow, eyes_c)

    # 5. Foreground parallax arch prop (fg_prop.png)
    fg_prop = np.zeros((height, width, 4), dtype=np.uint8)
    cv2.rectangle(fg_prop, (width - 170, 0), (width, height), (36, 44, 58, 255), -1)
    cv2.rectangle(fg_prop, (width - 170, 0), (width - 160, height), (20, 22, 28, 255), -1)

    save_image(out / "bg_clean.png", bg)
    save_image(out / "master.png", master)
    save_image(out / "char_rgba.png", char_rgba)
    save_image(out / "mouth_half.png", mouth_half)
    save_image(out / "mouth_round.png", mouth_round)
    save_image(out / "mouth_open.png", mouth_open)
    save_image(out / "eyes_closed.png", eyes_closed)
    save_image(out / "fg_prop.png", fg_prop)

    # 6. Synthesize a short organic speech-like modulated formant WAV for lip-sync verification
    sr = 44100
    dur = 1.9
    t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
    # Two clear syllables: rounded vowel (~380 Hz) followed by open vowel (~1150 Hz)
    syl1 = np.exp(-0.5 * ((t - 0.45) / 0.18) ** 2)
    syl2 = np.exp(-0.5 * ((t - 1.25) / 0.22) ** 2)
    wave_sig = (
        syl1 * (0.65 * np.sin(2.0 * math.pi * 340.0 * t) + 0.25 * np.sin(2.0 * math.pi * 520.0 * t))
        + syl2 * (0.45 * np.sin(2.0 * math.pi * 1050.0 * t) + 0.35 * np.sin(2.0 * math.pi * 1650.0 * t))
    ) * 0.45
    write_wav_pcm16(out / "dialogue.wav", wave_sig.astype(np.float32), sr=sr)

    return out


if __name__ == "__main__":
    p = build_demo_assets()
    print(f"Generated CineForge demo assets in: {p.resolve()}")
