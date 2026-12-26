"""Tests for cineforge.rig2d: ECC subpixel alignment, MLS mesh deformation, phonetics, and hierarchical rig."""

from __future__ import annotations

import math

import cv2
import numpy as np

from cineforge.audio.mixer import write_wav_pcm16
from cineforge.core.image_io import ecc_align
from cineforge.core.types import CharacterRigSpec
from cineforge.rig2d.face import analyze_phonetic_curves
from cineforge.rig2d.hierarchy import HierarchicalCharacterRig
from cineforge.rig2d.mesh_deform import apply_sway_deform, deform_rgba_mls


def test_ecc_align_recovers_subpixel_shift() -> None:
    rng = np.random.RandomState(42)
    base = cv2.GaussianBlur(rng.randint(30, 225, (240, 320, 3), dtype=np.uint8), (9, 9), 2.5)
    # Shift variant by known (+2.3, -1.7) px
    m_shift = np.array([[1.0, 0.0, 2.3], [0.0, 1.0, -1.7]], dtype=np.float32)
    shifted = cv2.warpAffine(base, m_shift, (320, 240), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    res = ecc_align(base, shifted, align_box=(60, 40, 200, 140))
    assert res.converged
    assert abs(res.dx - 2.3) < 0.20
    assert abs(res.dy - (-1.7)) < 0.20
    assert res.correlation > 0.78


def test_mls_mesh_deform_and_sway_preserve_anchor() -> None:
    rgba = np.zeros((240, 320, 4), dtype=np.uint8)
    cv2.rectangle(rgba, (120, 40), (200, 210), (100, 160, 210, 255), -1)

    warped = apply_sway_deform(rgba, sway_x_px=18.0, anchor_y=210.0, grid_step=16)
    # Top row should shift noticeably right, bottom anchor stays locked
    top_xs_orig = np.mean(np.nonzero(rgba[50, :, 3] > 128)[0])
    top_xs_new = np.mean(np.nonzero(warped[50, :, 3] > 128)[0])
    bot_xs_orig = np.mean(np.nonzero(rgba[205, :, 3] > 128)[0])
    bot_xs_new = np.mean(np.nonzero(warped[205, :, 3] > 128)[0])

    assert top_xs_new - top_xs_orig > 10.0
    assert abs(bot_xs_new - bot_xs_orig) < 2.5

    # Direct MLS identity test
    pts = [[50, 50], [250, 50], [50, 200], [250, 200]]
    same = deform_rgba_mls(rgba, pts, pts)
    assert np.array_equal(same, rgba)


def test_phonetic_analyzer_distinguishes_rounded_vs_open_vowels(tmp_path) -> None:
    sr = 44100
    dur = 1.2
    t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
    # First half: low-frequency rounded vowel (350 Hz); second half: mid/high open vowel (1400 Hz)
    sig = np.where(t < 0.6, np.sin(2.0 * math.pi * 350.0 * t), np.sin(2.0 * math.pi * 1400.0 * t)) * 0.5
    wav_p = write_wav_pcm16(tmp_path / "vowel.wav", sig.astype(np.float32), sr=sr)

    curves = analyze_phonetic_curves(str(wav_p), total_frames=28, lead_frames=0, fps=24)
    assert float(np.max(curves.amp)) > 0.7
    # Roundedness should be higher in first half than second half
    assert float(np.mean(curves.roundness[4:12])) > float(np.mean(curves.roundness[18:26])) + 0.3


def test_hierarchical_rig_renders_animated_frames() -> None:
    rgba = np.zeros((360, 640, 4), dtype=np.uint8)
    # Draw simple body + head + segmented right arm
    cv2.rectangle(rgba, (280, 140), (360, 320), (80, 120, 160, 255), -1)
    cv2.circle(rgba, (320, 95), 35, (160, 185, 210, 255), -1)
    cv2.line(rgba, (275, 160), (225, 210), (90, 130, 170, 255), 24)
    cv2.line(rgba, (225, 210), (195, 260), (150, 175, 200, 255), 20)

    spec = CharacterRigSpec(
        name="tester",
        char_rgba="unused.png",
        rig={
            "waist_y": 240,
            "waist_pivot": [320, 240],
            "neck_pivot": [320, 135],
            "r_shoulder_pivot": [275, 160],
            "r_elbow_pivot": [225, 210],
            "head_poly": [[275, 50], [365, 50], [365, 138], [275, 138]],
            "r_upper_arm_poly": [[210, 145], [290, 145], [290, 225], [210, 225]],
            "r_forearm_poly": [[175, 195], [245, 195], [245, 280], [175, 280]],
        },
        motion={"beat2_t": 0.4, "beat2_dur": 0.4, "r_shoulder_delta": -25.0, "r_elbow_delta": -20.0},
    )
    rig = HierarchicalCharacterRig(spec, rgba, master_bgr=None, total_frames=24, fps=24)
    f0 = rig.render_frame(0, duration=1.0)
    f20 = rig.render_frame(20, duration=1.0)
    assert f0.shape == rgba.shape
    assert float(np.mean(np.abs(f20.astype(np.float32) - f0.astype(np.float32)))) > 0.5
