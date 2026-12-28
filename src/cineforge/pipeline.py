"""End-to-end CineForge v8.0 shot rendering pipeline (rig2d + pose_map cel-swap + HingedPlane + animated 3D lighting)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio.mixer import AudioDiagnostics, mix_audio_tracks, mux_video_and_audio
from .cinema.color import CinemaColorPipeline
from .cinema.lens import apply_lens_effects, breathing_zoom, evaluate_lens_at, handheld_offset
from .cinema.motion import KeyframeTrack, SpringDamper, ease_value
from .core.config import load_manifest
from .core.image_io import (
    AlignmentResult,
    load_bgr,
    load_grayscale,
    load_rgba,
    preserve_contact_shadow,
    transform_rgba,
)
from .core.types import CharacterRigSpec, LightSpec, PropLayerSpec, RenderError, ShotConfig
from .framegen.config import FrameGenConfig
from .framegen.rig_flow import interpolate_rgba_pair
from .pose3d.camera3d import Camera3D
from .pose3d.light_blockout import resolve_light_blockout
from .qa.inspector import QAReport, inspect_video
from .rig2d.hierarchy import HierarchicalCharacterRig
from .rig2d.mesh_deform import apply_sway_deform
from .rig2d.sprite_align import apply_contact_socket
from .scene3d.compositor import Scene3DCompositor, SceneLayer
from .scene3d.hinged import HingedPlane
from .scene3d.lighting import evaluate_lights_at
from .scene3d.maps import estimate_background_maps, estimate_character_maps


@dataclass
class RenderShotResult:
    """Structured result returned by render_shot for SDK and CLI consumers."""

    output_mp4: str
    total_frames: int
    width: int
    height: int
    fps: int
    has_audio: bool
    alignment_metrics: dict[str, dict[str, AlignmentResult]] = field(default_factory=dict)
    audio_diagnostics: AudioDiagnostics | None = None
    qa_report: QAReport | None = None
    framegen_synthesized_frames: int = 0
    framegen_snapped_frames: int = 0


class _PoseMapCharacterPlayer:
    """
    Plays back a rig-driven `pose_map.json` / `pose_map_aligned.json` character sequence with:
      - Per-pose RGBA sprites + matched per-pose Depth/Normal maps
      - Pure-algorithmic RigFlow Frame Generation (Skeleton TPS + Residual DIS Optical Flow)
        with translation-invariant LRU caching for both 12fps (twos) and 24fps (ones) cadences
      - Smooth root/head translation + spring-damped bob_y + strict ground clamping
      - Hybrid cloth/breathing micro-sway on held frames
      - Automatic physical `contact_socket` snapping (x_only | rigid_2d | tps_micro_reach)
    """

    def __init__(
        self,
        spec: CharacterRigSpec,
        canvas_size: tuple[int, int],
        fps: int,
    ) -> None:
        self.spec = spec
        self.w, self.h = int(canvas_size[0]), int(canvas_size[1])
        self.fps = max(1, int(fps))
        assert spec.pose_map is not None
        pm_path = Path(spec.pose_map)
        pm = load_manifest(pm_path)
        self._pose_map_fps = max(1, int(pm.get("fps", self.fps)))
        chars_map = pm.get("characters") or {}
        if spec.name in chars_map:
            cdata = chars_map[spec.name]
        elif chars_map:
            cdata = next(iter(chars_map.values()))
        else:
            raise RenderError(f"No character entries found in pose_map '{pm_path}'")

        self.unique_meta: dict[str, dict[str, Any]] = cdata.get("unique_poses") or {}
        self.frames: list[dict[str, Any]] = cdata.get("frames") or []
        self.poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._bob_spring = SpringDamper(value=0.0, velocity=0.0, stiffness=52.0, damping=10.5)
        self._prev_xy: tuple[float, float] | None = None

        # Resolve algorithmic FrameGen configuration (explicit character spec > pose_map flag > off)
        if spec.framegen:
            self._fg_cfg = FrameGenConfig.from_dict(spec.framegen)
        elif bool(cdata.get("framegen_enabled", False)):
            self._fg_cfg = FrameGenConfig.from_dict(str(cdata.get("framegen_preset", "balanced")))
        else:
            self._fg_cfg = FrameGenConfig(enabled=False)

        self._fg_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self.synthesized_frames: int = 0
        self.snapped_frames: int = 0
        self.cache_hits: int = 0
        self._inferred_brackets: dict[int, dict[str, Any]] = {}
        self._sample_first_frame: dict[int, dict[str, Any]] = {}
        for fr in self.frames:
            si = fr.get("sample_index")
            if isinstance(si, int) and si not in self._sample_first_frame:
                self._sample_first_frame[si] = fr

        # Compute baseline grounded foot_y from grounded frames so spec.ground_y truly anchors feet to bg_clean!
        grounded_fys = [
            float(f["foot_y"])
            for f in self.frames
            if "foot_y" in f
            and isinstance(f.get("feet_contact"), dict)
            and (f["feet_contact"].get("left") or f["feet_contact"].get("right"))
        ]
        all_fys = [float(f["foot_y"]) for f in self.frames if "foot_y" in f]
        if not all_fys:
            all_fys = [float(p.get("foot_y", self.h * 0.88)) for p in self.unique_meta.values()]
        if grounded_fys:
            self._baseline_foot_y = float(np.percentile(grounded_fys, 90.0))
        elif all_fys:
            self._baseline_foot_y = float(max(all_fys))
        else:
            self._baseline_foot_y = float(self.h * 0.88)

        if spec.ground_y is not None:
            self._target_ground_y = float(spec.ground_y)
        elif cdata.get("target_ground_y") is not None:
            self._target_ground_y = float(cdata["target_ground_y"])
        else:
            self._target_ground_y = self._baseline_foot_y

        search_roots: list[Path] = []
        if spec.poses_dir:
            search_roots.append(Path(spec.poses_dir))
        search_roots.extend([pm_path.parent / spec.name, pm_path.parent])

        for pid, pinfo in self.unique_meta.items():
            png_path: Path | None = None
            if pid in spec.pose_images:
                png_path = Path(spec.pose_images[pid])
            elif pinfo.get("aligned_rgba") and Path(pinfo["aligned_rgba"]).exists():
                png_path = Path(pinfo["aligned_rgba"])
            else:
                for root in search_roots:
                    for cand in (root / f"{pid}.png", root / spec.name / f"{pid}.png"):
                        if cand.exists():
                            png_path = cand
                            break
                    if png_path is not None:
                        break
            if png_path is None:
                continue

            rgba = load_rgba(png_path, expected_size=(self.w, self.h))
            refs = pinfo.get("references") or {}
            pd = load_grayscale(refs["depth"], expected_size=(self.w, self.h)) if refs.get("depth") and Path(refs["depth"]).exists() else None
            pn = load_bgr(refs["normal"], expected_size=(self.w, self.h)) if refs.get("normal") and Path(refs["normal"]).exists() else None
            d_map, n_map = estimate_character_maps(rgba, pose_depth=pd, pose_normal=pn)
            self.poses[pid] = (rgba, d_map, n_map)

        if not self.poses:
            raise RenderError(
                f"Character '{spec.name}' using pose_map '{pm_path}' could not locate any pose PNG files "
                f"(checked poses_dir={spec.poses_dir!r} and aligned_rgba entries)"
            )
        self._default_pid = next(iter(self.poses))

        # When FrameGen is enabled on a standard (non-framegen) pose_map, auto-infer transition brackets
        # across short On-Twos/On-Threes runs so 12fps pose banks smoothly interpolate to 24fps!
        if self._fg_cfg.enabled and self.frames and not any(isinstance(fr.get("framegen"), dict) for fr in self.frames):
            runs: list[tuple[int, int, str]] = []
            start = 0
            cur_pid = str(self.frames[0].get("pose_id", self._default_pid))
            for idx in range(1, len(self.frames)):
                p_i = str(self.frames[idx].get("pose_id", self._default_pid))
                if p_i != cur_pid:
                    runs.append((start, idx, cur_pid))
                    start = idx
                    cur_pid = p_i
            runs.append((start, len(self.frames), cur_pid))

            max_transition_run = max(3, int(round(self._pose_map_fps / 6.0)))
            for r_idx in range(len(runs) - 1):
                s0, e0, pid0 = runs[r_idx]
                s1, _, pid1 = runs[r_idx + 1]
                run_len = s1 - s0
                if pid0 != pid1 and 2 <= run_len <= max_transition_run:
                    for k in range(s0 + 1, s1):
                        bt = (k - s0) / float(run_len)
                        self._inferred_brackets[k] = {
                            "pose_a": pid0,
                            "pose_b": pid1,
                            "t": round(bt, 4),
                            "pose_a_twos": pid0,
                            "pose_b_twos": pid0,
                            "t_twos": 0.0,
                        }

    def _pose_anchors(self, pid: str) -> tuple[float, float, dict[str, Any]]:
        pinfo = self.unique_meta.get(pid, {})
        ref_cx = float(pinfo.get("aligned_head_cx", pinfo.get("head_cx", self.w * 0.5)))
        ref_fy = float(pinfo.get("aligned_foot_y", pinfo.get("foot_y", self.h * 0.88)))
        joints = pinfo.get("aligned_joints_2d") or pinfo.get("joints_2d") or {}
        return ref_cx, ref_fy, joints if isinstance(joints, dict) else {}

    def _shift_layer(
        self,
        rgba: np.ndarray,
        d_map: np.ndarray,
        n_map: np.ndarray,
        dx: float,
        dy: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2

        if abs(dx) > 0.25 or abs(dy) > 0.25:
            out_rgba = transform_rgba(rgba, (self.w * 0.5, self.h * 0.5), tx=dx, ty=dy)
            if abs(dx) > 1.0 or abs(dy) > 1.0:
                m_off = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
                out_d = cv2.warpAffine(d_map, m_off, (self.w, self.h), borderValue=0.0)
                out_n = cv2.warpAffine(n_map, m_off, (self.w, self.h), borderValue=(0.0, 0.0, 1.0))
                return out_rgba, out_d, out_n
            return out_rgba, d_map, n_map
        return rgba.copy(), d_map, n_map

    @staticmethod
    def _shift_joints(joints: dict[str, Any] | None, dx: float, dy: float) -> dict[str, list[float]] | None:
        if not joints:
            return None
        return {
            k: [float(v[0]) + dx, float(v[1]) + dy]
            for k, v in joints.items()
            if isinstance(v, (list, tuple)) and len(v) >= 2
        }

    def _synthesize_inbetween(
        self,
        pid_a: str,
        pid_b: str,
        blend_t: float,
        cur_cx: float,
        cur_fy: float,
        target_fy: float,
        offset_x: float,
        finfo: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgba_a, da, na = self.poses[pid_a]
        rgba_b, db, nb = self.poses[pid_b]
        ref_cx_a, ref_fy_a, ja = self._pose_anchors(pid_a)
        ref_cx_b, ref_fy_b, jb = self._pose_anchors(pid_b)

        # In 'twos' cadence (12fps anime hold inside 24fps), lock target pose joints to the sample-grid frame
        joint_src = finfo
        if self._fg_cfg.cadence == "twos":
            si = finfo.get("sample_index")
            if isinstance(si, int) and si in self._sample_first_frame:
                joint_src = self._sample_first_frame[si]
        j_tgt_raw = joint_src.get("joints_2d") if isinstance(joint_src.get("joints_2d"), dict) else None
        j_src_cx = float(joint_src.get("head_cx", cur_cx))
        j_src_fy = float(joint_src.get("foot_y", cur_fy))

        # Use translation-invariant canonical space anchored on pose_a when away from canvas edges
        can_cache = (
            self._fg_cfg.cache_size > 0
            and (0.12 * self.w <= ref_cx_a <= 0.88 * self.w)
            and (0.18 * self.h <= ref_fy_a <= 0.96 * self.h)
        )
        if can_cache:
            j_tgt_canon = self._shift_joints(j_tgt_raw, ref_cx_a - j_src_cx, ref_fy_a - j_src_fy) if j_tgt_raw else None
            sig_pts: list[tuple[str, int, int]] = []
            if j_tgt_canon:
                for jk in ("head", "l_wrist", "r_wrist", "l_ankle", "r_ankle"):
                    if jk in j_tgt_canon:
                        sig_pts.append((jk, int(round(j_tgt_canon[jk][0] * 0.5)), int(round(j_tgt_canon[jk][1] * 0.5))))
            cache_key = (pid_a, pid_b, int(round(blend_t * 200.0)), tuple(sig_pts))
            cached = self._fg_cache.get(cache_key)
            if cached is not None:
                self._fg_cache.move_to_end(cache_key)
                self.cache_hits += 1
                syn_rgba, syn_d, syn_n = cached
            else:
                rel_dx = ref_cx_a - ref_cx_b
                rel_dy = ref_fy_a - ref_fy_b
                rgba_b_s, db_s, nb_s = self._shift_layer(rgba_b, db, nb, rel_dx, rel_dy)
                jb_s = self._shift_joints(jb, rel_dx, rel_dy)
                res = interpolate_rgba_pair(
                    rgba_a,
                    rgba_b_s,
                    blend_t,
                    joints_a=ja or None,
                    joints_b=jb_s,
                    joints_target=j_tgt_canon,
                    depth_a=da,
                    depth_b=db_s,
                    normal_a=na,
                    normal_b=nb_s,
                    config=self._fg_cfg,
                )
                syn_rgba = res.rgba
                syn_d = res.depth_map if res.depth_map is not None else da
                syn_n = res.normal_map if res.normal_map is not None else na
                self._fg_cache[cache_key] = (syn_rgba, syn_d, syn_n)
                if len(self._fg_cache) > self._fg_cfg.cache_size:
                    self._fg_cache.popitem(last=False)
                self.synthesized_frames += 1
                if res.snapped:
                    self.snapped_frames += 1

            dx = cur_cx - ref_cx_a + offset_x
            dy = target_fy - ref_fy_a
            return self._shift_layer(syn_rgba, syn_d, syn_n, dx, dy)

        # Edge-safe direct target-space synthesis
        dx_a = cur_cx - ref_cx_a + offset_x
        dy_a = target_fy - ref_fy_a
        dx_b = cur_cx - ref_cx_b + offset_x
        dy_b = target_fy - ref_fy_b
        rgba_a_s, da_s, na_s = self._shift_layer(rgba_a, da, na, dx_a, dy_a)
        rgba_b_s, db_s, nb_s = self._shift_layer(rgba_b, db, nb, dx_b, dy_b)
        ja_s = self._shift_joints(ja, dx_a, dy_a)
        jb_s = self._shift_joints(jb, dx_b, dy_b)
        j_tgt_s = self._shift_joints(j_tgt_raw, (cur_cx - j_src_cx) + offset_x, target_fy - j_src_fy) if j_tgt_raw else None
        res = interpolate_rgba_pair(
            rgba_a_s,
            rgba_b_s,
            blend_t,
            joints_a=ja_s,
            joints_b=jb_s,
            joints_target=j_tgt_s,
            depth_a=da_s,
            depth_b=db_s,
            normal_a=na_s,
            normal_b=nb_s,
            config=self._fg_cfg,
        )
        self.synthesized_frames += 1
        if res.snapped:
            self.snapped_frames += 1
        return (
            res.rgba,
            res.depth_map if res.depth_map is not None else da_s,
            res.normal_map if res.normal_map is not None else na_s,
        )

    def render_frame_layer(
        self,
        fi: int,
        t: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, tuple[float, float]]:
        """Return (rgba, depth_map, normal_map, ground_y, velocity_px_per_frame)."""
        if self.frames:
            if self.fps != self._pose_map_fps:
                src_idx = min(len(self.frames) - 1, max(0, int(round(t * self._pose_map_fps))))
            else:
                src_idx = min(fi, len(self.frames) - 1)
            finfo = self.frames[src_idx]
        else:
            src_idx = 0
            finfo = {}

        pid = str(finfo.get("pose_id", self._default_pid))
        if pid not in self.poses:
            pid = self._default_pid
        pinfo = self.unique_meta.get(pid, {})

        # Compute exact delta from canonical pose anchor to current frame's ground-anchored target!
        ref_cx = float(pinfo.get("aligned_head_cx", pinfo.get("head_cx", self.w * 0.5)))
        ref_fy = float(pinfo.get("aligned_foot_y", pinfo.get("foot_y", self.h * 0.88)))
        cur_cx = float(finfo.get("head_cx", ref_cx))
        cur_fy = float(finfo.get("foot_y", ref_fy))

        # Relative lift above baseline floor (<= 0 when airborne, ~0 when grounded)
        raw_air_offset = cur_fy - self._baseline_foot_y
        bob_scale = float(self.spec.motion.get("bob_scale", 1.0))
        if self.spec.motion.get("bob_spring", False):
            # Smooth continuous world lift (NOT pose-relative delta!) to prevent swap discontinuities
            air_offset = self._bob_spring.step(raw_air_offset * bob_scale, 1.0 / float(self.fps))
        else:
            air_offset = raw_air_offset * bob_scale

        # Ground-contact safety clamp: lock grounded stance feet cleanly to target_ground_y (zero hover/sink!)
        # Preserves large Z-depth perspective walks (>12px) and full airborne jumps (feet_contact both False).
        fc = finfo.get("feet_contact") or {}
        if isinstance(fc, dict) and (fc.get("left") or fc.get("right")) and self.spec.motion.get("strict_ground_clamp", True):
            if air_offset > 0.0 or abs(air_offset) <= 12.0:
                air_offset = 0.0

        target_fy = self._target_ground_y + air_offset
        offset_x = float(self.spec.motion.get("offset_x", 0.0))

        # Check whether this frame should be synthesized via algorithmic RigFlow FrameGen
        used_fg = False
        if self._fg_cfg.enabled:
            fg_info = finfo.get("framegen") if isinstance(finfo.get("framegen"), dict) else self._inferred_brackets.get(src_idx)
            if isinstance(fg_info, dict):
                if self._fg_cfg.cadence == "twos" and "t_twos" in fg_info:
                    pid_a = str(fg_info.get("pose_a_twos", fg_info.get("pose_a", pid)))
                    pid_b = str(fg_info.get("pose_b_twos", fg_info.get("pose_b", pid)))
                    bt = float(fg_info.get("t_twos", 0.0))
                else:
                    pid_a = str(fg_info.get("pose_a", pid))
                    pid_b = str(fg_info.get("pose_b", pid))
                    bt = float(fg_info.get("t", 0.0))

                if pid_a != pid_b and pid_a in self.poses and pid_b in self.poses and 0.02 < bt < 0.98:
                    rgba, d_map, n_map = self._synthesize_inbetween(
                        pid_a, pid_b, bt, cur_cx, cur_fy, target_fy, offset_x, finfo
                    )
                    used_fg = True

        if not used_fg:
            base_rgba, base_d, base_n = self.poses[pid]
            dx = cur_cx - ref_cx + offset_x
            dy = target_fy - ref_fy
            rgba, d_map, n_map = self._shift_layer(base_rgba, base_d, base_n, dx, dy)

        # Automatic physical Contact Socket alignment (e.g. hand gripping rival shoulder)
        sockets = finfo.get("contact_sockets") or []
        ground_shift_y = self._target_ground_y - self._baseline_foot_y
        if sockets and self.spec.contact_socket_mode.lower() not in {"off", "none"}:
            sock = sockets[0]
            if "source_xy" in sock and "target_xy" in sock:
                wp = finfo.get("waist_pivot")
                waist_xy = (float(wp[0]), float(wp[1]) + ground_shift_y) if wp is not None else None
                rgba = apply_contact_socket(
                    rgba,
                    source_xy=(float(sock["source_xy"][0]), float(sock["source_xy"][1]) + ground_shift_y),
                    target_xy=(float(sock["target_xy"][0]), float(sock["target_xy"][1]) + ground_shift_y),
                    mode=self.spec.contact_socket_mode,
                    foot_y=target_fy,
                    waist_pivot=waist_xy,
                )

        # Hybrid micro-life sway on held frames when mesh_deform is enabled
        if self.spec.mesh_deform.get("enabled", False):
            sway_amp = float(self.spec.mesh_deform.get("sway_px", 3.0))
            sway_hz = float(self.spec.mesh_deform.get("sway_hz", 0.38))
            sway = sway_amp * math.sin(2.0 * math.pi * sway_hz * t)
            rgba = apply_sway_deform(rgba, sway_x_px=sway, anchor_y=target_fy)

        # Track per-frame velocity for optional directional motion blur
        if self._prev_xy is None:
            vel = (0.0, 0.0)
        else:
            vel = (cur_cx - self._prev_xy[0], target_fy - self._prev_xy[1])
        self._prev_xy = (cur_cx, target_fy)

        return rgba, d_map, n_map, self._target_ground_y, vel


def _eval_cam_param(
    cam_cfg: dict[str, Any],
    tracks: dict[str, KeyframeTrack],
    key: str,
    t: float,
    ease: float,
    start_key: str,
    end_key: str,
    default_start: float,
    default_end: float,
) -> float:
    if key in tracks:
        return tracks[key].evaluate(t)
    v0 = float(cam_cfg.get(start_key, default_start))
    v1 = float(cam_cfg.get(end_key, default_end))
    return v0 + (v1 - v0) * ease


def _build_prop_tracks(pspec: PropLayerSpec) -> dict[str, KeyframeTrack]:
    return {
        k: KeyframeTrack(v)
        for k, v in (pspec.keyframes or {}).items()
        if isinstance(v, list) and v and not isinstance(v[0].get("v"), (list, tuple))
    }


def _resolve_shot_lights(shot_cfg: ShotConfig) -> tuple[list[LightSpec], tuple[float, float, float] | None]:
    """Use explicit shot lights, or synthesize them from light_blockout when lights list is empty."""
    lights = list(shot_cfg.lights)
    expected_dir = shot_cfg.expected_light_dir

    if shot_cfg.light_blockout is not None:
        from .core.types import Camera3DConfig

        cam = Camera3D(Camera3DConfig(width=shot_cfg.width, height=shot_cfg.height))
        lb_info = resolve_light_blockout(shot_cfg.light_blockout, cam)
        if expected_dir is None:
            cd = lb_info["camera_space_dir"]
            expected_dir = (float(cd[0]), float(cd[1]), float(cd[2]))
        if not lights:
            for ld in lb_info["shot_lights"]:
                lights.append(
                    LightSpec(
                        kind=str(ld["kind"]),
                        color_kelvin=float(ld["color_kelvin"]),
                        intensity=float(ld["intensity"]),
                        direction=tuple(float(x) for x in ld.get("direction", (0.45, 0.65, 0.60))),  # type: ignore[arg-type]
                        cast_shadow=bool(ld.get("cast_shadow", False)),
                        shadow_opacity=float(ld.get("shadow_opacity", 0.36)),
                        shadow_softness=float(ld.get("shadow_softness", 16.0)),
                        rim_preserve_lines=bool(ld.get("rim_preserve_lines", True)),
                    )
                )
    return lights, expected_dir


def render_shot(
    shot_cfg: ShotConfig,
    out_mp4: str | Path,
    qa_dir: str | Path | None = None,
    qa_frames: int = 12,
    preview: bool = False,
) -> RenderShotResult:
    """
    Render a complete CineForge v8.0 shot:
      1. Preserves artist ground-contact shadows from master onto clean background.
      2. Supports both hierarchical 2D rigs (`rig2d`) and Rig-Driven `pose_map.json` cel-swap
         characters with automatic `contact_socket` alignment and per-pose Depth/Normal maps.
      3. Evaluates animated `props:` keyframes, `HingedPlane` perspective swings (with 3D edge
         thickness & dynamic normals), directional motion blur, and `light_sweep_anchor` portals.
      4. Composites Z-sorted (or per-pixel `depth_composite`) 2.5D/3D scene with parallax camera,
         thread-safe animated 3D lights, synced cast shadows, and volumetric shafts.
      5. Applies Custom Cinematic Library (CIE-Lab color_match_ref, ACES/AgX, LUTs, halation,
         grain, keyframed lens optics).
      6. Mixes dialogues, Foley events, soft-knee compressor, and 2-pass linear -16 LUFS mastering.
      7. Optionally generates Visual & Audio QA contact sheet + JSON diagnostics report.
    """
    shot_cfg.validate()
    out_w = shot_cfg.width
    out_h = shot_cfg.height
    out_fps = shot_cfg.fps
    out_crf = shot_cfg.crf
    out_preset = shot_cfg.preset
    if preview:
        scale_p = min(1.0, 960.0 / max(1.0, float(out_w)))
        out_w = max(160, int(round(out_w * scale_p)) & ~1)
        out_h = max(90, int(round(out_h * scale_p)) & ~1)
        out_fps = min(out_fps, 12)
        out_crf = max(out_crf, 22)
        out_preset = "ultrafast"

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bg_clean = load_bgr(shot_cfg.bg_clean)
    src_h, src_w = bg_clean.shape[:2]
    master_bgr = load_bgr(shot_cfg.master, expected_size=(src_w, src_h)) if shot_cfg.master else None

    # Preserve artist contact shadows under every character with a shadow_ellipse
    bg_grounded = bg_clean.copy()
    for cspec in shot_cfg.characters:
        c_master = (
            load_bgr(cspec.master, expected_size=(src_w, src_h))
            if cspec.master and cspec.master != shot_cfg.master
            else master_bgr
        )
        sh_ell = cspec.shadow_ellipse or cspec.rig.get("shadow_ellipse")
        if sh_ell and c_master is not None:
            bg_grounded = preserve_contact_shadow(bg_grounded, c_master, sh_ell)

    # Background depth & normal maps
    bg_ext_d = load_grayscale(shot_cfg.bg_depth_map, expected_size=(src_w, src_h)) if shot_cfg.bg_depth_map else None
    bg_ext_n = load_bgr(shot_cfg.bg_normal_map, expected_size=(src_w, src_h)) if shot_cfg.bg_normal_map else None
    bg_depth, bg_normal = estimate_background_maps(
        bg_grounded,
        horizon_y=shot_cfg.bg_horizon_y,
        external_depth=bg_ext_d,
        external_normal=bg_ext_n,
    )
    bg_layer = SceneLayer(
        name="background",
        image=bg_grounded,
        z_depth=shot_cfg.bg_z_depth,
        depth_map=bg_depth,
        normal_map=bg_normal,
    )

    total_frames = max(1, int(round(shot_cfg.duration * out_fps)))

    # Initialize character rigs (both rig2d puppets AND pose_map cel-swap players)
    char_entries: list[tuple[str, Any, CharacterRigSpec, np.ndarray | None, np.ndarray | None]] = []
    alignment_metrics: dict[str, dict[str, AlignmentResult]] = {}
    char_dialogues: list[tuple[str, float]] = []

    for cspec in shot_cfg.characters:
        if cspec.audio:
            char_dialogues.append((cspec.audio, cspec.lead_in))

        if cspec.pose_map:
            player = _PoseMapCharacterPlayer(cspec, canvas_size=(src_w, src_h), fps=out_fps)
            char_entries.append(("pose_map", player, cspec, None, None))
            continue

        c_rgba = load_rgba(cspec.char_rgba, expected_size=(src_w, src_h))
        c_master = (
            load_bgr(cspec.master, expected_size=(src_w, src_h))
            if cspec.master and cspec.master != shot_cfg.master
            else master_bgr
        )
        rig = HierarchicalCharacterRig(
            spec=cspec,
            char_rgba=c_rgba,
            master_bgr=c_master,
            total_frames=total_frames,
            fps=out_fps,
        )
        if rig.facial.alignment_metrics:
            alignment_metrics[cspec.name] = rig.facial.alignment_metrics

        c_ext_d = load_grayscale(cspec.depth_map, expected_size=(src_w, src_h)) if cspec.depth_map else None
        c_ext_n = load_bgr(cspec.normal_map, expected_size=(src_w, src_h)) if cspec.normal_map else None
        c_pose_d = load_grayscale(cspec.pose_depth_map, expected_size=(src_w, src_h)) if cspec.pose_depth_map else None
        c_pose_n = load_bgr(cspec.pose_normal_map, expected_size=(src_w, src_h)) if cspec.pose_normal_map else None
        c_depth, c_normal = estimate_character_maps(
            c_rgba,
            pose_depth=c_pose_d,
            pose_normal=c_pose_n,
            external_depth=c_ext_d,
            external_normal=c_ext_n,
        )
        char_entries.append(("rig2d", rig, cspec, c_depth, c_normal))

    # Pre-load prop layers, keyframe tracks, and HingedPlane controllers
    prop_entries: list[tuple[PropLayerSpec, np.ndarray, np.ndarray, np.ndarray, dict[str, KeyframeTrack], HingedPlane | None]] = []
    for pspec in shot_cfg.props:
        p_rgba = load_rgba(pspec.image, expected_size=(src_w, src_h))
        p_ext_d = load_grayscale(pspec.depth_map, expected_size=(src_w, src_h)) if pspec.depth_map else None
        p_ext_n = load_bgr(pspec.normal_map, expected_size=(src_w, src_h)) if pspec.normal_map else None
        p_depth, p_normal = estimate_character_maps(p_rgba, external_depth=p_ext_d, external_normal=p_ext_n)
        p_tracks = _build_prop_tracks(pspec)
        hinged_obj: HingedPlane | None = None
        if pspec.hinged:
            edge_tex = load_bgr(pspec.hinged["edge_texture"]) if pspec.hinged.get("edge_texture") else None
            hinged_obj = HingedPlane(
                src_rgba=p_rgba,
                cfg=pspec.hinged,
                canvas_size=(src_w, src_h),
                edge_texture_bgr=edge_tex,
                fallback_keyframes=pspec.keyframes,
            )
        prop_entries.append((pspec, p_rgba, p_depth, p_normal, p_tracks, hinged_obj))

    base_lights, expected_light_dir = _resolve_shot_lights(shot_cfg)
    has_dynamic_lights = any(bool(lt.keyframes) for lt in base_lights)

    # Compositor & Cinema pipelines
    compositor = Scene3DCompositor(
        width=out_w,
        height=out_h,
        lights=base_lights,
        lighting_strength=shot_cfg.lighting_strength,
        backend=shot_cfg.backend,
    )
    color_pipe = CinemaColorPipeline(shot_cfg.color_grade)

    cam_cfg = shot_cfg.camera_motion or {}
    cam_kf_raw = cam_cfg.get("keyframes", {}) or {}
    cam_tracks = {
        k: KeyframeTrack(v) for k, v in cam_kf_raw.items() if isinstance(v, list)
    }
    cam_ease_kind = cam_cfg.get("ease", "ease_in_out")
    base_parallax = float(cam_cfg.get("parallax", 0.35))
    c0 = cam_cfg.get("c0", (0.50, 0.50))
    c1 = cam_cfg.get("c1", (0.50, 0.50))

    def _compute_camera_state(fi: int) -> tuple[float, float, float, float, float, float, Any]:
        t = fi / float(out_fps)
        p = t / max(0.01, shot_cfg.duration)
        e = ease_value(p, cam_ease_kind)
        frame_lens = evaluate_lens_at(shot_cfg.lens, t)

        zoom = _eval_cam_param(cam_cfg, cam_tracks, "zoom", t, e, "z0", "z1", 1.02, 1.08)
        pan_x = cam_tracks["pan_x"].evaluate(t) if "pan_x" in cam_tracks else float(c0[0]) + (float(c1[0]) - float(c0[0])) * e
        pan_y = cam_tracks["pan_y"].evaluate(t) if "pan_y" in cam_tracks else float(c0[1]) + (float(c1[1]) - float(c0[1])) * e
        roll = _eval_cam_param(cam_cfg, cam_tracks, "roll_deg", t, e, "roll0", "roll1", 0.0, 0.0)
        parallax = cam_tracks["parallax"].evaluate(t) if "parallax" in cam_tracks else base_parallax

        hx, hy, hroll = handheld_offset(
            t,
            amp_px=frame_lens.handheld_amp_px,
            freq_hz=frame_lens.handheld_freq_hz,
            seed=frame_lens.handheld_seed,
        )
        pan_x += hx / max(1.0, float(out_w))
        pan_y += hy / max(1.0, float(out_h))
        roll += hroll
        zoom *= breathing_zoom(t, amp=frame_lens.breathing_amp)
        return t, zoom, pan_x, pan_y, roll, parallax, frame_lens

    def _build_fg_layers_and_anchors(fi: int, t: float) -> tuple[list[SceneLayer], dict[str, Any]]:
        fg: list[SceneLayer] = []
        prop_anchors: dict[str, Any] = {}
        dt = 1.0 / float(out_fps)

        for mode, ctrl, cspec, c_d, c_n in char_entries:
            if mode == "pose_map":
                puppet, d_map, n_map, gy, vel = ctrl.render_frame_layer(fi, t)
                fg.append(
                    SceneLayer(
                        name=cspec.name,
                        image=puppet,
                        z_depth=cspec.z_depth,
                        depth_map=d_map,
                        normal_map=n_map,
                        opacity=1.0,
                        casts_shadow=cspec.casts_shadow,
                        ground_y=gy,
                        motion_blur_vel=vel,
                        motion_blur_cfg=cspec.motion_blur,
                    )
                )
            else:
                puppet = ctrl.render_frame(fi, duration=shot_cfg.duration)
                assert c_d is not None and c_n is not None
                fg.append(
                    SceneLayer(
                        name=cspec.name,
                        image=puppet,
                        z_depth=cspec.z_depth,
                        depth_map=c_d,
                        normal_map=c_n,
                        opacity=1.0,
                        casts_shadow=cspec.casts_shadow,
                        ground_y=cspec.ground_y,
                        motion_blur_cfg=cspec.motion_blur,
                    )
                )

        for pspec, p_rgba, p_d, p_n, p_tracks, hinged_obj in prop_entries:
            pm = pspec.motion or {}
            ox = p_tracks["x"].evaluate(t) if "x" in p_tracks else (pspec.offset[0] + float(pm.get("drift_x_px", 0.0)) * t)
            oy = p_tracks["y"].evaluate(t) if "y" in p_tracks else (pspec.offset[1] + float(pm.get("drift_y_px", 0.0)) * t)
            opacity = float(np.clip(p_tracks["opacity"].evaluate(t), 0.0, 1.0)) if "opacity" in p_tracks else pspec.opacity
            scale = p_tracks["scale"].evaluate(t) if "scale" in p_tracks else pspec.scale
            rot = p_tracks["rotation_deg"].evaluate(t) if "rotation_deg" in p_tracks else pspec.rotation_deg
            z_d = p_tracks["z_depth"].evaluate(t) if "z_depth" in p_tracks else pspec.z_depth

            if hinged_obj is not None:
                h_state = hinged_obj.render_at(t, fps=out_fps)
                prop_anchors[f"{pspec.name}.far_edge"] = h_state.far_edge
                fg.append(
                    SceneLayer(
                        name=pspec.name,
                        image=h_state.rgba,
                        z_depth=z_d,
                        depth_map=h_state.depth_map,
                        normal_map=h_state.normal_map,
                        opacity=opacity,
                        offset_xy=(ox, oy),
                        scale=scale,
                        rotation_deg=rot,
                        pivot_xy=pspec.pivot,
                        casts_shadow=pspec.casts_shadow,
                        ground_y=pspec.ground_y,
                        motion_blur_vel=h_state.far_edge_vel_px_per_frame,
                        motion_blur_cfg=pspec.motion_blur,
                    )
                )
            else:
                vx = p_tracks["x"].velocity(t, dt) * dt if "x" in p_tracks else float(pm.get("drift_x_px", 0.0)) * dt
                vy = p_tracks["y"].velocity(t, dt) * dt if "y" in p_tracks else float(pm.get("drift_y_px", 0.0)) * dt
                fg.append(
                    SceneLayer(
                        name=pspec.name,
                        image=p_rgba,
                        z_depth=z_d,
                        depth_map=p_d,
                        normal_map=p_n,
                        opacity=opacity,
                        offset_xy=(ox, oy),
                        scale=scale,
                        rotation_deg=rot,
                        pivot_xy=pspec.pivot,
                        casts_shadow=pspec.casts_shadow,
                        ground_y=pspec.ground_y,
                        motion_blur_vel=(vx, vy),
                        motion_blur_cfg=pspec.motion_blur,
                    )
                )

        return fg, prop_anchors

    def _finish_frame(
        fi: int,
        t: float,
        fg_layers: list[SceneLayer],
        prop_anchors: dict[str, Any],
        cam_state: tuple[float, float, float, float, float],
        frame_lens: Any,
        frame_lights: list[LightSpec] | None,
    ) -> bytes:
        zoom, pan_x, pan_y, roll, parallax = cam_state
        frame, comp_depth = compositor.compose_frame(
            bg_layer=bg_layer,
            fg_layers=fg_layers,
            t=t,
            zoom=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            roll_deg=roll,
            parallax_strength=parallax,
            frame_lights=frame_lights,
            prop_anchors=prop_anchors or None,
            depth_composite=shot_cfg.depth_composite,
        )
        frame = color_pipe.process(frame, frame_index=fi, t=t)
        frame = apply_lens_effects(frame, frame_lens, depth_map=comp_depth)
        return frame.tobytes()

    audio_diags: list[AudioDiagnostics] = []
    with tempfile.TemporaryDirectory(prefix="cineforge_shot_") as tmpdir:
        tmp = Path(tmpdir)
        raw_mp4 = tmp / "video_only.mp4"

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{out_w}x{out_h}",
            "-r", str(out_fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", out_preset,
            "-crf", str(out_crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(raw_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None

        try:
            workers = max(1, int(shot_cfg.workers))
            if workers == 1 or compositor.gpu.active:
                for fi in range(total_frames):
                    t, zoom, pan_x, pan_y, roll, parallax, flens = _compute_camera_state(fi)
                    fg_layers, prop_anchors = _build_fg_layers_and_anchors(fi, t)
                    flts = evaluate_lights_at(base_lights, t) if has_dynamic_lights else None
                    proc.stdin.write(
                        _finish_frame(fi, t, fg_layers, prop_anchors, (zoom, pan_x, pan_y, roll, parallax), flens, flts)
                    )
            else:
                # Step rigs/springs sequentially, parallelize compositing + grading safely with immutable per-frame lights!
                batch_size = workers * 2
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for b0 in range(0, total_frames, batch_size):
                        b1 = min(total_frames, b0 + batch_size)
                        futures = []
                        for fi in range(b0, b1):
                            t, zoom, pan_x, pan_y, roll, parallax, flens = _compute_camera_state(fi)
                            fg_layers, prop_anchors = _build_fg_layers_and_anchors(fi, t)
                            flts = evaluate_lights_at(base_lights, t) if has_dynamic_lights else None
                            futures.append(
                                pool.submit(
                                    _finish_frame,
                                    fi,
                                    t,
                                    fg_layers,
                                    prop_anchors,
                                    (zoom, pan_x, pan_y, roll, parallax),
                                    flens,
                                    flts,
                                )
                            )
                        for fut in futures:
                            proc.stdin.write(fut.result())
        finally:
            proc.stdin.close()
            stderr_bytes = proc.stderr.read()
            proc.wait()
            compositor.close()

        if proc.returncode != 0:
            err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RenderError(f"FFmpeg video encode failed ({proc.returncode}): {err_text}")

        # Audio mixing + Foley + NaN guard + automatic 2-pass linear -16 LUFS muxing
        audio_wav_path: Path | None = None
        mix = mix_audio_tracks(
            duration=shot_cfg.duration,
            audio_cfg=shot_cfg.audio,
            character_dialogues=char_dialogues,
            out_wav=tmp / "mix.wav",
            diagnostics_out=audio_diags,
        )
        if mix is not None:
            audio_wav_path = tmp / "mix.wav"

        mux_video_and_audio(
            video_mp4=raw_mp4,
            audio_wav=audio_wav_path,
            out_mp4=out_path,
            target_lufs=shot_cfg.audio.target_lufs,
            aac_bitrate=shot_cfg.audio.aac_bitrate,
            loudnorm_mode=shot_cfg.audio.loudnorm_mode,
            skip_loudnorm=shot_cfg.audio.skip_loudnorm,
        )

    qa_report: QAReport | None = None
    audio_diag = audio_diags[0] if audio_diags else None
    if qa_dir is not None:
        qa_report = inspect_video(
            out_path,
            out_dir=qa_dir,
            num_frames=qa_frames,
            alignment_metrics=alignment_metrics,
            audio_diagnostics=audio_diag,
            expected_light_dir=expected_light_dir,
            dynamic_jump_warn_db=shot_cfg.audio.dynamic_jump_warn_db,
        )

    total_fg_synth = sum(
        int(getattr(ctrl, "synthesized_frames", 0)) for mode, ctrl, _, _, _ in char_entries if mode == "pose_map"
    )
    total_fg_snapped = sum(
        int(getattr(ctrl, "snapped_frames", 0)) for mode, ctrl, _, _, _ in char_entries if mode == "pose_map"
    )
    return RenderShotResult(
        output_mp4=str(out_path),
        total_frames=total_frames,
        width=out_w,
        height=out_h,
        fps=out_fps,
        has_audio=audio_wav_path is not None,
        alignment_metrics=alignment_metrics,
        audio_diagnostics=audio_diag,
        qa_report=qa_report,
        framegen_synthesized_frames=total_fg_synth,
        framegen_snapped_frames=total_fg_snapped,
    )
