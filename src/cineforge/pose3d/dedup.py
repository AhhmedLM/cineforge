"""Rig-Driven Pose Deduplication (On Twos 12fps): Contact Lock, Extremes Lock, unique_poses/ & pose_map.json."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import dump_manifest
from ..core.types import LightBlockoutConfig, PoseSceneConfig
from .camera3d import Camera3D
from .light_blockout import resolve_light_blockout
from .renderer import render_pose_scene
from .skeleton import PosedCharacter, resolve_joint_name
from .timeline import evaluate_pose_scene_at

# Higher weights on active limbs, hands, head, and feet for perceptually faithful pose distance
_JOINT_WEIGHTS: dict[str, float] = {
    "head": 1.6,
    "neck": 1.0,
    "chest": 1.1,
    "spine_upper": 0.9,
    "l_shoulder": 1.2,
    "r_shoulder": 1.2,
    "l_elbow": 1.5,
    "r_elbow": 1.5,
    "l_wrist": 2.0,
    "r_wrist": 2.0,
    "l_hand": 2.1,
    "r_hand": 2.1,
    "l_hip": 1.0,
    "r_hip": 1.0,
    "l_knee": 1.6,
    "r_knee": 1.6,
    "l_ankle": 1.8,
    "r_ankle": 1.8,
    "l_foot": 1.9,
    "r_foot": 1.9,
}

_ANGLE_BONES: list[tuple[str, str, float]] = [
    ("pelvis", "chest", 1.2),
    ("chest", "head", 1.5),
    ("l_shoulder", "l_elbow", 1.5),
    ("l_elbow", "l_wrist", 1.8),
    ("r_shoulder", "r_elbow", 1.5),
    ("r_elbow", "r_wrist", 1.8),
    ("l_hip", "l_knee", 1.6),
    ("l_knee", "l_ankle", 1.8),
    ("r_hip", "r_knee", 1.6),
    ("r_knee", "r_ankle", 1.8),
]


@dataclass
class PoseDedupResult:
    """Structured output returned by run_pose_dedup."""

    out_dir: str
    pose_map_path: str
    prompts_path: str
    unique_pose_counts: dict[str, int]
    total_video_frames: int
    sampled_frames: int
    pose_map: dict[str, Any]


def _normalized_local_joints(char: PosedCharacter) -> dict[str, np.ndarray]:
    """Center skeleton on pelvis (removes root_x/y/z world shift) and scale by torso length."""
    pelvis = char.joints_world["pelvis"]
    torso = float(np.linalg.norm(char.joints_world["chest"] - pelvis))
    scale = max(0.15, torso)
    # Transform into character's horizontal root orientation so pure turning is handled by view-angle term
    return {k: (v - pelvis) / scale for k, v in char.joints_world.items()}


def _view_angle_vector(char: PosedCharacter, cam: Camera3D) -> np.ndarray:
    """Unit direction vector from character pelvis toward camera, rotated into character local frame."""
    pelvis = char.joints_world["pelvis"]
    to_cam = cam.position - pelvis
    n = float(np.linalg.norm(to_cam))
    if n < 1e-6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    to_cam = to_cam / n
    pelvis_rot = char.rotations_world["pelvis"]
    # Camera vector expressed in character's local basis captures both camera orbit and character yaw!
    return pelvis_rot.T @ to_cam


def compute_pose_distance(
    char_a: PosedCharacter,
    char_b: PosedCharacter,
    cam_a: Camera3D,
    cam_b: Camera3D,
    view_angle_weight: float = 0.85,
) -> float:
    """
    Compute perceptual normalized pose distance between two 3D skeleton frames:
      1. Weighted normalized L2 joint displacement (root-centered & torso-scaled).
      2. Weighted bone-direction angular deviation (in radians).
      3. Camera-relative viewing angle delta so perspective shifts across the frame are never falsely collapsed.
    """
    ja = _normalized_local_joints(char_a)
    jb = _normalized_local_joints(char_b)

    # Rotate local vectors into each character's pelvis orientation so pure yaw doesn't double-count
    ra_inv = char_a.rotations_world["pelvis"].T
    rb_inv = char_b.rotations_world["pelvis"].T

    l2_num, l2_den = 0.0, 0.0
    for jname, w in _JOINT_WEIGHTS.items():
        if jname in ja and jname in jb:
            pa = ra_inv @ ja[jname]
            pb = rb_inv @ jb[jname]
            l2_num += w * float(np.linalg.norm(pa - pb))
            l2_den += w
    l2_term = l2_num / max(1e-6, l2_den)

    ang_num, ang_den = 0.0, 0.0
    for j0, j1, w in _ANGLE_BONES:
        va = ra_inv @ (ja[j1] - ja[j0])
        vb = rb_inv @ (jb[j1] - jb[j0])
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        if na > 1e-5 and nb > 1e-5:
            cos_v = float(np.clip(np.dot(va / na, vb / nb), -1.0, 1.0))
            ang_num += w * math.acos(cos_v)
            ang_den += w
    ang_term = (ang_num / max(1e-6, ang_den)) / math.pi  # normalized [0, 1]

    va_view = _view_angle_vector(char_a, cam_a)
    vb_view = _view_angle_vector(char_b, cam_b)
    view_cos = float(np.clip(np.dot(va_view, vb_view), -1.0, 1.0))
    view_angle_rad = math.acos(view_cos)
    view_term = (view_angle_rad / math.pi) * float(view_angle_weight)

    return float(0.55 * l2_term + 0.45 * ang_term + view_term)


def _foot_contact_signature(char: PosedCharacter, tol_m: float = 0.065) -> tuple[bool, bool]:
    """Detect whether left/right feet are contacting the floor plane (y=0 for clamp, else spec.position[1])."""
    lock_mode = str(char.spec.lock_feet_to_ground).strip().lower() if isinstance(char.spec.lock_feet_to_ground, str) else ""
    floor_y = 0.0 if lock_mode == "clamp" else float(char.spec.position[1])
    gy = floor_y + 0.042 * char.height_scale
    l_min = min(float(char.joints_world["l_foot"][1]), float(char.joints_world["l_ankle"][1]))
    r_min = min(float(char.joints_world["r_foot"][1]), float(char.joints_world["r_ankle"][1]))
    return (l_min <= gy + tol_m, r_min <= gy + tol_m)


def _active_explicit_contacts(
    char_spec_contacts: list[dict[str, Any]],
    t: float,
    dt_sample: float,
) -> list[dict[str, Any]]:
    """Return explicit contact rules active at time t (within half sample interval or [t_start, t_end])."""
    active: list[dict[str, Any]] = []
    for c in char_spec_contacts:
        if "t_start" in c or "t_end" in c:
            t0 = float(c.get("t_start", 0.0))
            t1 = float(c.get("t_end", t0 + dt_sample))
            if t0 - dt_sample * 0.5 <= t <= t1 + dt_sample * 0.5:
                active.append(c)
        elif "t" in c:
            tc = float(c["t"])
            if abs(t - tc) <= dt_sample * 0.55:
                active.append(c)
    return active


def _project_character_frame_metadata(
    char: PosedCharacter,
    all_chars: dict[str, PosedCharacter],
    cam: Camera3D,
    active_contacts: list[dict[str, Any]],
    shadow_vec: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact 2D pixel anchors (head_cx, foot_y, waist_pivot, root_x, bbox_h, contact_sockets)."""
    proj = {k: cam.project_point(v) for k, v in char.joints_world.items()}
    w, h = cam.width, cam.height

    def xy(name: str) -> list[float]:
        u, v, _ = proj[name]
        if not (math.isfinite(u) and math.isfinite(v)):
            return [w * 0.5, h * 0.5]
        return [round(float(u), 2), round(float(v), 2)]

    head_xy = xy("head")
    waist_xy = xy("spine_lower")
    pelvis_xy = xy("pelvis")

    foot_ys = [proj[k][1] for k in ("l_foot", "r_foot", "l_ankle", "r_ankle") if math.isfinite(proj[k][1])]
    foot_y = float(max(foot_ys)) if foot_ys else float(h * 0.85)
    head_top_y = float(proj["head_top"][1]) if math.isfinite(proj["head_top"][1]) else max(0.0, head_xy[1] - 40.0)
    bbox_h = max(20.0, foot_y - head_top_y)

    # Export physical contact sockets (e.g. hand gripping another character's shoulder)
    sockets: list[dict[str, Any]] = []
    for ct in active_contacts:
        src_j = resolve_joint_name(str(ct.get("joint", "r_hand")))
        if src_j not in proj:
            continue
        sock: dict[str, Any] = {
            "type": str(ct.get("type", "contact")),
            "source_joint": src_j,
            "source_xy": xy(src_j),
        }
        tgt_char_name = ct.get("target_char")
        tgt_j = resolve_joint_name(str(ct.get("target_joint", "l_shoulder")))
        if tgt_char_name and tgt_char_name in all_chars and tgt_j in all_chars[tgt_char_name].joints_world:
            tu, tv, _ = cam.project_point(all_chars[tgt_char_name].joints_world[tgt_j])
            sock["target_char"] = str(tgt_char_name)
            sock["target_joint"] = tgt_j
            sock["target_xy"] = [round(float(tu), 2), round(float(tv), 2)]
        elif "target_xy" in ct:
            sock["target_xy"] = [float(ct["target_xy"][0]), float(ct["target_xy"][1])]
        sockets.append(sock)

    l_touch, r_touch = _foot_contact_signature(char)
    return {
        "head_cx": head_xy[0],
        "head_cy": head_xy[1],
        "foot_y": round(foot_y, 2),
        "waist_pivot": waist_xy,
        "root_x": pelvis_xy[0],
        "root_y": pelvis_xy[1],
        "bbox_h": round(bbox_h, 2),
        "feet_contact": {"left": l_touch, "right": r_touch},
        "shadow_vector": shadow_vec,
        "contact_sockets": sockets,
    }


def run_pose_dedup(
    config: PoseSceneConfig,
    out_dir: str | Path,
    threshold: float = 0.14,
    fps_sample: int | None = None,
    outputs: list[str] | None = None,
) -> PoseDedupResult:
    """
    Rig-Driven Pose Deduplication pipeline:
      1. Evaluates the animated 3D skeleton timeline at `fps_sample` (default 12fps — On Twos).
      2. Locks Contact frames (Contact Lock) and local motion extremes (Key Extremes).
      3. Clusters remaining frames per character by normalized 3D + view-angle `pose_distance < threshold`.
      4. Renders `unique_poses/<char>/<pose_id>_{mannequin,openpose,depth,normal,silhouette}.png`
         plus `prompts.json` (Native RGBA transparent PNG directives + light blockout).
      5. Exports `pose_map.json` mapping every 24fps video frame 0..N-1 to canonical pose IDs,
         head_cx, foot_y, waist_pivot, root_x, shadow_vector, and contact_sockets.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    unique_root = out_root / "unique_poses"
    unique_root.mkdir(parents=True, exist_ok=True)

    dur = float(config.duration) if config.duration > 0.0 else (1.0 / max(1, config.fps))
    video_fps = max(1, int(config.fps))
    sample_fps = max(1, int(fps_sample if fps_sample is not None else config.fps_sample))
    total_video_frames = max(1, int(round(dur * video_fps)))
    n_samples = max(1, int(round(dur * sample_fps)))
    dt_sample = 1.0 / float(sample_fps)

    # 1. Sample 3D timeline
    sample_times = [min(dur, i * dt_sample) for i in range(n_samples)]
    sampled_cams: list[Camera3D] = []
    sampled_chars: list[dict[str, PosedCharacter]] = []
    sampled_scenes: list[PoseSceneConfig] = []

    for t in sample_times:
        cam, pchars, fscene = evaluate_pose_scene_at(config, t)
        sampled_cams.append(cam)
        sampled_chars.append({c.name: c for c in pchars})
        sampled_scenes.append(fscene)

    # Resolve scene-wide light blockout at t=0
    lb_cfg = config.light_blockout or LightBlockoutConfig(world_dir=config.key_light_dir)
    lb_info = resolve_light_blockout(lb_cfg, sampled_cams[0])
    shadow_vec = lb_info["shadow_vector_2d"]

    render_passes = outputs if outputs is not None else ["mannequin", "openpose", "depth", "normal", "silhouette"]
    char_names = [c.name for c in config.characters]
    spec_by_name = {c.name: c for c in config.characters}

    pose_map: dict[str, Any] = {
        "schema_version": "8.0",
        "fps": video_fps,
        "fps_sample": sample_fps,
        "duration_s": round(dur, 4),
        "total_frames": total_video_frames,
        "resolution": [config.camera.width, config.camera.height],
        "transparency_mode": "native_rgba",
        "light_blockout": lb_info,
        "characters": {},
    }
    prompts_doc: dict[str, Any] = {
        "schema_version": "8.0",
        "transparency_requirement": "true transparent RGBA PNG (NO green screen / NO #00FF00 chroma key)",
        "light_directive": lb_info["prompt_directive"],
        "characters": {},
    }
    unique_counts: dict[str, int] = {}

    # 2. Per-character deduplication with Contact Lock + Extremes Lock
    for cname in char_names:
        cspec = spec_by_name[cname]
        seq = [sampled_chars[i][cname] for i in range(n_samples)]

        # Detect contact transitions & explicit contacts
        foot_sigs = [_foot_contact_signature(ch) for ch in seq]
        explicit_per_s = [_active_explicit_contacts(cspec.contacts, sample_times[i], dt_sample) for i in range(n_samples)]
        is_contact = [False] * n_samples
        for i in range(n_samples):
            if explicit_per_s[i]:
                is_contact[i] = True
            elif i > 0 and foot_sigs[i] != foot_sigs[i - 1]:
                is_contact[i] = True

        # Detect motion extremes (local maxima of pose change speed / displacement from neighbors)
        step_dists = [0.0] * n_samples
        for i in range(1, n_samples):
            step_dists[i] = compute_pose_distance(seq[i - 1], seq[i], sampled_cams[i - 1], sampled_cams[i])
        is_extreme = [False] * n_samples
        for i in range(1, n_samples - 1):
            # Velocity peak or turning point (pose acceleration sign reversal on active joints)
            d_prev = compute_pose_distance(seq[i], seq[i - 1], sampled_cams[i], sampled_cams[i - 1])
            d_next = compute_pose_distance(seq[i], seq[i + 1], sampled_cams[i], sampled_cams[i + 1])
            d_span = compute_pose_distance(seq[i - 1], seq[i + 1], sampled_cams[i - 1], sampled_cams[i + 1])
            # Reversal: i is farther from neighbors than neighbors are from each other (apex / bounce!)
            if d_prev + d_next > max(threshold * 0.8, d_span * 1.35):
                is_extreme[i] = True

        # Build canonical pose bank
        # Each canonical entry: (pose_id, sample_idx, is_contact_flag)
        canonicals: list[tuple[str, int, bool]] = []
        sample_to_pose: list[str] = []

        for i in range(n_samples):
            force_new = False
            best_pid: str | None = None
            best_dist = float("inf")

            for pid, c_idx, c_is_contact in canonicals:
                # Contact Lock Rule: NEVER merge a contact frame with a non-contact frame!
                if is_contact[i] != c_is_contact:
                    continue
                # If explicit contact types differ, keep distinct
                if is_contact[i] and bool(explicit_per_s[i]) != bool(explicit_per_s[c_idx]):
                    continue
                d = compute_pose_distance(seq[i], seq[c_idx], sampled_cams[i], sampled_cams[c_idx])
                if d < best_dist:
                    best_dist = d
                    best_pid = pid

            if best_pid is None or best_dist >= float(threshold):
                force_new = True
            elif is_extreme[i] and best_dist >= float(threshold) * 0.65:
                # Preserve sharper anime extremes even at 65% of normal dedup threshold
                force_new = True

            if force_new:
                pid = f"{cname}_pose_{len(canonicals):03d}"
                canonicals.append((pid, i, is_contact[i]))
                sample_to_pose.append(pid)
            else:
                assert best_pid is not None
                sample_to_pose.append(best_pid)

        unique_counts[cname] = len(canonicals)

        # Render reference passes for each unique canonical pose ONLY
        char_unique_dir = unique_root / cname
        char_unique_dir.mkdir(parents=True, exist_ok=True)
        unique_pose_entries: dict[str, Any] = {}
        char_prompts: list[dict[str, Any]] = []

        for pid, s_idx, c_contact in canonicals:
            single_scene = copy.deepcopy(sampled_scenes[s_idx])
            single_scene.characters = [c for c in single_scene.characters if c.name == cname]
            single_scene.outputs = list(render_passes)
            single_scene.light_blockout = lb_cfg

            pose_dir = char_unique_dir / pid
            res = render_pose_scene(single_scene, out_dir=pose_dir)
            meta = _project_character_frame_metadata(
                seq[s_idx],
                sampled_chars[s_idx],
                sampled_cams[s_idx],
                explicit_per_s[s_idx],
                shadow_vec,
            )
            unique_pose_entries[pid] = {
                "pose_id": pid,
                "sample_index": s_idx,
                "time_s": round(sample_times[s_idx], 4),
                "is_contact": c_contact,
                "is_extreme": is_extreme[s_idx],
                "references": res.saved_paths or {},
                "expected_rgba": f"{pid}.png",
                **meta,
            }
            char_prompts.append(
                {
                    "pose_id": pid,
                    "reference_images": [
                        v for k, v in (res.saved_paths or {}).items() if k in {"mannequin", "openpose"}
                    ],
                    "prompt": (
                        f"Draw character '{cname}' matching the exact pose, silhouette, and camera perspective "
                        f"of the mannequin reference on a TRUE TRANSPARENT RGBA PNG background (no solid background, "
                        f"no green screen). {lb_info['prompt_directive']}"
                    ),
                }
            )

        # Map EVERY 24fps video frame 0..N-1 to its nearest On-Twos sampled pose + interpolated root/anchors
        video_frames: list[dict[str, Any]] = []
        for fi in range(total_video_frames):
            t_vid = fi / float(video_fps)
            s_idx = min(n_samples - 1, int(math.floor(t_vid * sample_fps + 1e-6)))
            pid = sample_to_pose[s_idx]
            # Evaluate exact frame anchors (root_x/foot_y/contact_sockets smoothly updated at video fps!)
            cam_f, pchars_f, _ = evaluate_pose_scene_at(config, t_vid)
            pdict_f = {c.name: c for c in pchars_f}
            act_c = _active_explicit_contacts(cspec.contacts, t_vid, 1.0 / float(video_fps))
            fmeta = _project_character_frame_metadata(pdict_f[cname], pdict_f, cam_f, act_c, shadow_vec)
            video_frames.append(
                {
                    "frame": fi,
                    "time_s": round(t_vid, 4),
                    "pose_id": pid,
                    "sample_index": s_idx,
                    "is_contact": is_contact[s_idx],
                    "is_extreme": is_extreme[s_idx],
                    **fmeta,
                }
            )

        pose_map["characters"][cname] = {
            "unique_pose_count": len(canonicals),
            "sampled_count": n_samples,
            "dedup_savings_pct": round((1.0 - len(canonicals) / max(1.0, float(n_samples))) * 100.0, 1),
            "unique_poses": unique_pose_entries,
            "frames": video_frames,
        }
        prompts_doc["characters"][cname] = char_prompts

    pose_map_path = dump_manifest(out_root / "pose_map.json", pose_map)
    prompts_path = dump_manifest(out_root / "prompts.json", prompts_doc)
    return PoseDedupResult(
        out_dir=str(out_root),
        pose_map_path=str(pose_map_path),
        prompts_path=str(prompts_path),
        unique_pose_counts=unique_counts,
        total_video_frames=total_video_frames,
        sampled_frames=n_samples,
        pose_map=pose_map,
    )
