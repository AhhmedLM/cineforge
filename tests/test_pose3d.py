"""Tests for cineforge.pose3d: FK, 2-bone IK, FABRIK, multi-character renderers, and Auto-Rig Bridge."""

from __future__ import annotations

import numpy as np

from cineforge.core.types import Camera3DConfig, PoseCharacterSpec, PoseSceneConfig
from cineforge.pose3d.camera3d import Camera3D
from cineforge.pose3d.ik import solve_fabrik, solve_two_bone_ik
from cineforge.pose3d.renderer import render_pose_scene
from cineforge.pose3d.skeleton import HumanoidSkeleton


def test_two_bone_ik_preserves_lengths_and_hits_target() -> None:
    root = np.array([0.0, 1.4, 0.0])
    mid = np.array([0.0, 1.1, 0.0])
    end = np.array([0.0, 0.85, 0.0])
    l1 = float(np.linalg.norm(mid - root))
    l2 = float(np.linalg.norm(end - mid))

    target = np.array([0.25, 1.35, 0.30])
    new_mid, new_end = solve_two_bone_ik(root, mid, end, target, pole_hint=np.array([0.0, 1.0, -0.5]))

    assert np.isclose(np.linalg.norm(new_mid - root), l1, atol=1e-4)
    assert np.isclose(np.linalg.norm(new_end - new_mid), l2, atol=1e-4)
    assert np.linalg.norm(new_end - target) < 1e-3


def test_fabrik_reaches_reachable_target() -> None:
    chain = [np.array([0.0, float(i) * 0.2, 0.0]) for i in range(5)]
    target = np.array([0.35, 0.55, 0.25])
    solved = solve_fabrik(chain, target)
    assert np.linalg.norm(solved[-1] - target) < 1e-3
    assert np.allclose(solved[0], chain[0])


def test_skeleton_ground_lock_and_ik() -> None:
    skel = HumanoidSkeleton(height_m=1.80, proportions="heroic")
    spec = PoseCharacterSpec(
        name="hero",
        preset="standing_hero",
        ik_targets={"r_wrist": {"target": [-0.32, 1.35, 0.38]}},
        lock_feet_to_ground=True,
    )
    posed = skel.pose(spec)
    min_foot_y = min(float(posed.joints_world[k][1]) for k in ("l_foot", "r_foot", "l_ankle", "r_ankle"))
    # Lowest foot sits at sole_thickness above ground (y=0)
    assert 0.01 < min_foot_y < 0.09
    assert np.linalg.norm(posed.joints_world["r_wrist"] - np.array([-0.32, 1.35, 0.38])) < 0.12


def test_render_pose_scene_all_outputs_and_rig_bridge(tmp_path) -> None:
    cfg = PoseSceneConfig(
        camera=Camera3DConfig(preset="medium", width=640, height=360),
        characters=[
            PoseCharacterSpec(name="lead", preset="talking_expressive", proportions="adult"),
            PoseCharacterSpec(name="ally", preset="pointing", proportions="tall_slim", position=(0.75, 0.0, -0.4)),
        ],
        outputs=["mannequin", "openpose", "depth", "normal", "silhouette", "rig_json"],
    )
    out = render_pose_scene(cfg, out_dir=tmp_path)

    assert out.mannequin is not None and out.mannequin.shape == (360, 640, 3)
    assert out.openpose is not None and out.openpose.shape == (360, 640, 3)
    assert out.depth is not None and out.depth.shape == (360, 640, 3)
    assert out.normal is not None and out.normal.shape == (360, 640, 3)
    assert out.silhouette is not None and out.silhouette.shape == (360, 640, 3)

    # Verify non-empty foreground pixels in every output
    assert int(np.sum(out.openpose > 20)) > 500
    assert int(np.sum(out.depth > 30)) > 5000
    assert out.rig_data is not None
    assert "lead" in out.rig_data["characters"] and "ally" in out.rig_data["characters"]
    lead_rig = out.rig_data["characters"]["lead"]
    for key in ("waist_pivot", "neck_pivot", "r_shoulder_pivot", "r_elbow_pivot", "head_poly", "align_box", "shadow_ellipse"):
        assert key in lead_rig

    # Verify files saved on disk
    assert (tmp_path / "mannequin.png").exists()
    assert (tmp_path / "openpose.png").exists()
    assert (tmp_path / "depth.png").exists()
    assert (tmp_path / "normal.png").exists()
    assert (tmp_path / "silhouette.png").exists()
    assert (tmp_path / "rig.json").exists()


def test_camera_projection_roundtrip_consistency() -> None:
    cam = Camera3D(Camera3DConfig(position=(0.0, 1.5, 3.0), target=(0.0, 1.5, 0.0), focal_mm=50.0, width=1920, height=1080))
    u, v, z = cam.project_point(np.array([0.0, 1.5, 0.0]))
    assert np.isclose(u, 960.0, atol=1e-2)
    assert np.isclose(v, 540.0, atol=1e-2)
    assert np.isclose(z, 3.0, atol=1e-4)
