"""Tests for cineforge.cinema: ACES/AgX tone mapping, .cube 3D LUTs, halation, grain, lens, and motion curves."""

from __future__ import annotations

import numpy as np

from cineforge.cinema.color import CinemaColorPipeline, CubeLUT, tone_map_aces, tone_map_agx
from cineforge.cinema.lens import apply_vignette, handheld_offset
from cineforge.cinema.motion import KeyframeTrack, SecondaryMotionLag, SpringDamper, ease_value
from cineforge.core.types import ColorGradeConfig


def test_tone_mappers_bounded_and_monotonic() -> None:
    ramp = np.linspace(0.0, 5.0, 64, dtype=np.float32)[:, None, None]
    rgb = np.repeat(ramp, 3, axis=-1)
    aces = tone_map_aces(rgb)
    agx = tone_map_agx(rgb)
    assert float(np.min(aces)) >= 0.0 and float(np.max(aces)) <= 1.0
    assert float(np.min(agx)) >= 0.0 and float(np.max(agx)) <= 1.0
    assert np.all(np.diff(aces[:, 0, 0]) >= -1e-5)
    assert np.all(np.diff(agx[:, 0, 0]) >= -1e-5)


def test_cube_lut_parsing_and_trilinear_application(tmp_path) -> None:
    # Write a valid 2x2x2 channel-swapping .cube LUT (R->B, G->G, B->R)
    lines = ["TITLE \"SwapRB\"", "LUT_3D_SIZE 2"]
    for b in (0.0, 1.0):
        for g in (0.0, 1.0):
            for r in (0.0, 1.0):
                lines.append(f"{b:.4f} {g:.4f} {r:.4f}")
    lut_file = tmp_path / "swap.cube"
    lut_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    lut = CubeLUT.from_file(lut_file)
    img = np.zeros((16, 16, 3), dtype=np.float32)
    img[:, :, 0] = 0.8  # R
    img[:, :, 1] = 0.3  # G
    img[:, :, 2] = 0.1  # B
    mapped = lut.apply(img, strength=1.0)
    assert np.allclose(mapped[0, 0], [0.1, 0.3, 0.8], atol=1e-4)


def test_color_pipeline_preset_halation_and_grain() -> None:
    frame = np.full((120, 160, 3), (110, 130, 150), dtype=np.uint8)
    frame[40:80, 60:100] = (245, 250, 255)  # bright highlight triggers halation
    pipe = CinemaColorPipeline(ColorGradeConfig(preset="desert_warm"))
    out0 = pipe.process(frame, frame_index=0)
    out1 = pipe.process(frame, frame_index=1)
    assert out0.shape == frame.shape and out0.dtype == np.uint8
    # Different frame indices have different film grain patterns
    assert not np.array_equal(out0, out1)


def test_motion_bezier_keyframes_spring_and_lens() -> None:
    assert np.isclose(ease_value(0.0, "ease_in_out"), 0.0)
    assert np.isclose(ease_value(1.0, "ease_in_out"), 1.0)
    assert ease_value(0.5, "overshoot") > 0.5

    track = KeyframeTrack([{"t": 0.0, "v": 0.0, "ease": "linear"}, {"t": 2.0, "v": 10.0}])
    assert np.isclose(track.evaluate(1.0), 5.0, atol=1e-4)

    sp = SpringDamper(value=0.0, stiffness=50.0, damping=10.0)
    for _ in range(120):
        sp.step(1.0, dt=1.0 / 24.0)
    assert abs(sp.value - 1.0) < 0.05

    lag = SecondaryMotionLag()
    v1 = lag.update(0.0, 1.0 / 24.0)
    v2 = lag.update(10.0, 1.0 / 24.0)
    assert abs(v2 - v1) > 1e-4

    dx, dy, roll = handheld_offset(1.25, amp_px=4.0)
    assert abs(dx) <= 4.1 and abs(dy) <= 4.1 and abs(roll) <= 1.0

    vig = apply_vignette(np.full((120, 160, 3), 200, dtype=np.uint8), strength=0.35)
    assert float(np.mean(vig[55:65, 75:85])) > float(np.mean(vig[0:10, 0:10])) + 20.0
