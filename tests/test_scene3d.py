"""Tests for cineforge.scene3d: hybrid Depth/Normal maps, Kelvin 3D lighting, shadows, and parallax compositor."""

from __future__ import annotations

import cv2
import numpy as np

from cineforge.core.types import LightSpec
from cineforge.scene3d.compositor import Scene3DCompositor, SceneLayer
from cineforge.scene3d.lighting import (
    flicker_factor,
    kelvin_to_rgb,
    relight_layer,
    render_cast_shadows,
)
from cineforge.scene3d.maps import (
    decode_normal_map,
    encode_normal_map,
    estimate_background_maps,
    estimate_character_maps,
)


def test_kelvin_to_rgb_temperature_ordering() -> None:
    warm_r, _, warm_b = kelvin_to_rgb(2000.0)
    cool_r, _, cool_b = kelvin_to_rgb(9500.0)
    assert warm_r > warm_b  # candle/firelight is warm red/orange
    assert cool_b > cool_r  # moonlight is cool blue


def test_hybrid_character_and_background_maps() -> None:
    char = np.zeros((240, 320, 4), dtype=np.uint8)
    cv2.circle(char, (160, 120), 60, (120, 150, 190, 255), -1)
    depth, normals = estimate_character_maps(char)
    assert depth.shape == (240, 320)
    assert normals.shape == (240, 320, 3)
    # Center of circle is deeper/closer than edges, normals are unit-length
    assert float(depth[120, 160]) > float(depth[120, 108])
    norms = np.linalg.norm(normals, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-3)

    # Normal codec round-trip
    enc = encode_normal_map(normals)
    dec = decode_normal_map(enc)
    assert float(np.mean(np.abs(dec - normals))) < 0.02

    bg = np.full((240, 320, 3), (90, 110, 130), dtype=np.uint8)
    bg_d, bg_n = estimate_background_maps(bg, horizon_y=0.55)
    assert float(bg_d[-5, 160]) > float(bg_d[10, 160])
    assert float(bg_n[-5, 160, 1]) > float(bg_n[10, 160, 1])


def test_3d_relighting_directional_flicker_rim_and_shadows() -> None:
    char = np.zeros((240, 320, 4), dtype=np.uint8)
    cv2.circle(char, (160, 120), 60, (140, 140, 140, 255), -1)
    depth, normals = estimate_character_maps(char)

    lights_right = [
        LightSpec(kind="ambient", color_kelvin=6000, intensity=0.20),
        LightSpec(kind="directional", color_kelvin=3500, intensity=1.1, direction=(0.9, 0.1, 0.4), cast_shadow=True),
        LightSpec(kind="rim", color_kelvin=4200, intensity=0.6, direction=(-0.9, 0.2, 0.2)),
    ]
    lit = relight_layer(char[:, :, :3], normals, depth, lights_right, t=0.5, alpha=char[:, :, 3])
    # Right side of sphere faces +X directional light -> brighter than shadow side
    right_mean = float(np.mean(lit[110:130, 185:205]))
    left_mean = float(np.mean(lit[110:130, 115:135]))
    assert right_mean > left_mean

    # Flicker factor varies deterministically with time
    f0 = flicker_factor(0.0, amp=0.2, hz=5.0, seed=7)
    f1 = flicker_factor(0.12, amp=0.2, hz=5.0, seed=7)
    assert f0 != f1

    # Cast shadows darken background
    bg = np.full((240, 320, 3), 180, dtype=np.uint8)
    shadowed = render_cast_shadows(bg, [char[:, :, 3]], lights_right)
    assert float(np.mean(shadowed)) < float(np.mean(bg))


def test_scene3d_compositor_parallax_and_z_ordering() -> None:
    bg = np.full((240, 320, 3), (80, 100, 120), dtype=np.uint8)
    bg_d, bg_n = estimate_background_maps(bg)

    # Far red square at z=0.6, near green square at z=0.2 overlapping same center
    far_rgba = np.zeros((240, 320, 4), dtype=np.uint8)
    far_rgba[80:160, 120:200] = (20, 20, 220, 255)
    far_d, far_n = estimate_character_maps(far_rgba)

    near_rgba = np.zeros((240, 320, 4), dtype=np.uint8)
    near_rgba[95:145, 135:185] = (20, 220, 20, 255)
    near_d, near_n = estimate_character_maps(near_rgba)

    comp = Scene3DCompositor(width=320, height=240, lights=[], backend="cpu")
    frame, comp_depth = comp.compose_frame(
        bg_layer=SceneLayer("bg", bg, 1.0, bg_d, bg_n),
        fg_layers=[
            SceneLayer("near", near_rgba, 0.2, near_d, near_n),
            SceneLayer("far", far_rgba, 0.6, far_d, far_n),
        ],
        t=0.0,
        zoom=1.0,
        pan_x=0.5,
        pan_y=0.5,
    )
    comp.close()
    # Near green layer must occlude far red layer at center
    center_bgr = frame[120, 160]
    assert int(center_bgr[1]) > int(center_bgr[2]) + 100
    assert comp_depth.shape == (240, 320)
