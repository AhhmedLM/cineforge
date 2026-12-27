"""Native RGBA Sprite Hygiene, Pose-Map Alignment (sprite-align), Pose QA Strip, and Contact Socket Solver."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.config import dump_manifest, load_manifest
from ..core.image_io import _alpha_bbox, load_bgr, load_rgba, save_image, transform_rgba
from ..core.types import AssetError, ValidationError
from .mesh_deform import deform_rgba_mls


@dataclass
class SpriteAlignResult:
    """Summary returned by align_sprites_to_pose_map."""

    out_dir: str
    aligned_pose_map_path: str
    pose_strip_qa_path: str
    aligned_count: int
    uniform_scales: dict[str, float]
    warnings: list[str]
    ground_check_overlay_path: str | None = None
    max_grounded_drift_px: dict[str, float] = field(default_factory=dict)


def clean_sprite_alpha(
    rgba: np.ndarray,
    alpha_threshold: int = 12,
    min_secondary_ratio: float = 0.015,
    drop_border_fragments: bool = True,
) -> np.ndarray:
    """
    Clean a Native RGBA sprite PNG (zero chroma-key assumptions):
      - Removes faint stray alpha dust (< alpha_threshold).
      - Keeps the largest connected body component PLUS valid interior secondary accessories
        (area >= min_secondary_ratio * main_area), while stripping stray fragments that bleed
        in from neighboring sprite-sheet cells (components touching the image border and
        disconnected from the main body).
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValidationError(f"clean_sprite_alpha requires 4-channel RGBA image, got shape {rgba.shape}")

    out = rgba.copy()
    alpha = out[:, :, 3]
    binary = (alpha >= int(alpha_threshold)).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        return out

    h, w = alpha.shape[:2]
    areas = stats[1:, cv2.CC_STAT_AREA]
    main_idx = int(np.argmax(areas)) + 1
    main_area = float(areas[main_idx - 1])
    min_keep = max(12.0, main_area * float(min_secondary_ratio))

    keep_mask = labels == main_idx
    for lbl in range(1, n_labels):
        if lbl == main_idx:
            continue
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_keep:
            continue
        if drop_border_fragments:
            lx = int(stats[lbl, cv2.CC_STAT_LEFT])
            ly = int(stats[lbl, cv2.CC_STAT_TOP])
            lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            lh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            touches_border = lx <= 1 or ly <= 1 or (lx + lw) >= w - 1 or (ly + lh) >= h - 1
            if touches_border:
                continue
        keep_mask |= labels == lbl

    out[~keep_mask, 3] = 0
    out[~keep_mask, :3] = 0
    out[out[:, :, 3] < int(alpha_threshold), :] = 0
    return out


def measure_sprite_anchors(
    rgba: np.ndarray,
    head_top_frac: float = 0.22,
    alpha_threshold: int = 20,
) -> dict[str, Any]:
    """
    Measure ground-contact foot_y, raw bounding height, and head horizontal anchor (head_cx)
    strictly from the top `head_top_frac` (default 22%) of the silhouette so swinging limbs
    never cause horizontal head jitter.
    """
    alpha = rgba[:, :, 3]
    ys, xs = np.nonzero(alpha >= int(alpha_threshold))
    if len(xs) == 0:
        h, w = alpha.shape[:2]
        return {
            "empty": True,
            "head_cx": w * 0.5,
            "foot_y": h * 0.85,
            "raw_h": 0.0,
            "raw_w": 0.0,
            "bbox": [0, 0, 0, 0],
        }
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    raw_h = max(1.0, float(y1 - y0 + 1))
    raw_w = max(1.0, float(x1 - x0 + 1))

    # Lock horizontal center to top 22% (head zone) instead of full-body mean(xs)
    head_cutoff = y0 + raw_h * float(np.clip(head_top_frac, 0.10, 0.40))
    head_xs = xs[ys <= head_cutoff]
    head_cx = float(np.mean(head_xs)) if len(head_xs) > 0 else float(np.mean(xs))
    foot_y = float(np.percentile(ys, 99.2))

    return {
        "empty": False,
        "head_cx": round(head_cx, 2),
        "foot_y": round(foot_y, 2),
        "raw_h": round(raw_h, 2),
        "raw_w": round(raw_w, 2),
        "bbox": [x0, y0, x1, y1],
    }


def apply_contact_socket(
    rgba: np.ndarray,
    source_xy: tuple[float, float],
    target_xy: tuple[float, float],
    mode: str = "x_only",
    foot_y: float | None = None,
    waist_pivot: tuple[float, float] | None = None,
    max_reach_px: float = 45.0,
) -> np.ndarray:
    """
    Snap a character's physical contact joint (e.g. grabbing hand) to its contact_socket target:
      - `off`: no change.
      - `x_only`: translate horizontally only (preserves grounded feet on floor!).
      - `rigid_2d`: translate in (dx, dy) cleanly.
      - `tps_micro_reach`: pin feet & waist/torso firmly in place and smoothly bend ONLY the
        contact limb tip onto target_xy using Thin-Plate Spline (`deform_rgba_mls`) with zero foot lift!
    """
    m = mode.strip().lower()
    if m in {"off", "none"}:
        return rgba
    dx = float(target_xy[0] - source_xy[0])
    dy = float(target_xy[1] - source_xy[1])
    dist = math.hypot(dx, dy)
    if dist < 0.5:
        return rgba

    h, w = rgba.shape[:2]
    if m == "x_only":
        return transform_rgba(rgba, (w * 0.5, h * 0.5), tx=dx, ty=0.0)
    if m == "rigid_2d":
        return transform_rgba(rgba, (w * 0.5, h * 0.5), tx=dx, ty=dy)
    if m == "tps_micro_reach":
        # Clamp reach so extreme mismatches don't over-stretch the arm
        if dist > max_reach_px:
            scale = max_reach_px / dist
            dx *= scale
            dy *= scale
        box = _alpha_bbox(rgba[:, :, 3], pad=0)
        if box is None:
            return rgba
        x0, y0, x1, y1 = box
        fy = float(foot_y) if foot_y is not None else float(y1)
        wx, wy = (float(waist_pivot[0]), float(waist_pivot[1])) if waist_pivot is not None else (0.5 * (x0 + x1), 0.55 * (y0 + y1))

        sx, sy = float(source_xy[0]), float(source_xy[1])
        # Pin ground corners, waist, and opposite shoulder side; move only the contact effector!
        opp_x = x0 if sx > wx else x1
        src_pts = [
            [x0, fy],
            [0.5 * (x0 + x1), fy],
            [x1, fy],
            [wx, wy],
            [opp_x, y0 + (wy - y0) * 0.35],
            [sx, sy],
        ]
        dst_pts = [
            [x0, fy],
            [0.5 * (x0 + x1), fy],
            [x1, fy],
            [wx, wy],
            [opp_x, y0 + (wy - y0) * 0.35],
            [sx + dx, sy + dy],
        ]
        return deform_rgba_mls(rgba, src_pts, dst_pts, grid_step=16)

    raise ValidationError(
        f"Unknown contact_socket_mode '{mode}'. Expected: off | x_only | rigid_2d | tps_micro_reach"
    )


def build_pose_qa_strip(
    aligned_sprites: list[tuple[str, np.ndarray, float, float]],
    out_path: str | Path,
    cell_w: int = 360,
    cell_h: int = 440,
) -> Path:
    """
    Build a side-by-side visual QA strip (`pose_strip_qa.png`) displaying all unique poses on a
    unified horizontal `ground_y` line and per-cell vertical `head_cx` reference line so duplicates,
    jitter, or scale drift are immediately visible.
    """
    n = max(1, len(aligned_sprites))
    strip = np.full((cell_h, cell_w * n, 3), 26, dtype=np.uint8)
    ground_line_y = int(cell_h * 0.88)

    for idx, (pid, rgba, head_cx, foot_y) in enumerate(aligned_sprites):
        x_base = idx * cell_w
        # Checkerboard subtle backdrop inside cell
        cv2.rectangle(strip, (x_base + 2, 2), (x_base + cell_w - 2, cell_h - 2), (34, 38, 44), -1)
        box = _alpha_bbox(rgba[:, :, 3], pad=2)
        if box is not None:
            bx0, by0, bx1, by1 = box
            crop = rgba[by0:by1, bx0:bx1]
            ch, cw = crop.shape[:2]
            scale = min((cell_w - 36) / max(1.0, float(cw)), (ground_line_y - 46) / max(1.0, float(ch)))
            nw, nh = max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

            rel_head_x = (head_cx - bx0) * scale
            rel_foot_y = (foot_y - by0) * scale
            dx = int(round(x_base + cell_w * 0.5 - rel_head_x))
            dy = int(round(ground_line_y - rel_foot_y))

            # Safe clipped alpha composite onto strip
            sx0 = max(0, -dx)
            sy0 = max(0, -dy)
            dx0 = max(x_base, dx)
            dy0 = max(0, dy)
            sx1 = min(nw, sx0 + (x_base + cell_w - dx0))
            sy1 = min(nh, sy0 + (cell_h - dy0))
            if sx1 > sx0 and sy1 > sy0:
                sub = resized[sy0:sy1, sx0:sx1]
                a = sub[:, :, 3:4].astype(np.float32) / 255.0
                dst = strip[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)].astype(np.float32)
                strip[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = np.clip(
                    sub[:, :, :3].astype(np.float32) * a + dst * (1.0 - a), 0, 255
                ).astype(np.uint8)

        # Vertical head_cx lock guide (cyan) & label
        cx_line = x_base + cell_w // 2
        cv2.line(strip, (cx_line, 34), (cx_line, cell_h - 6), (200, 180, 60), 1, cv2.LINE_AA)
        cv2.rectangle(strip, (x_base + 6, 6), (x_base + cell_w - 6, 30), (16, 18, 22), -1)
        cv2.putText(strip, pid, (x_base + 12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)

    # Unified horizontal ground_y reference line across entire strip (green)
    cv2.line(strip, (0, ground_line_y), (cell_w * n - 1, ground_line_y), (80, 220, 110), 2, cv2.LINE_AA)
    return save_image(out_path, strip)


def build_ground_check_overlay(
    bg_bgr: np.ndarray,
    aligned_entries: list[tuple[str, np.ndarray, float, float, bool]],
    ground_y: float,
    out_path: str | Path,
) -> Path:
    """
    Composite aligned poses directly over `bg_clean.png` with a bright magenta `ground_y` line
    and per-pose foot-contact badges so floating or sunk feet are caught visually BEFORE rendering.
    """
    canvas = bg_bgr.copy()
    h, w = canvas.shape[:2]
    n = max(1, len(aligned_entries))
    gy_int = int(round(np.clip(ground_y, 0, h - 1)))

    # Spread poses across canvas horizontally while preserving their EXACT aligned vertical Y!
    slot_w = float(w) / float(n)
    for idx, (pid, rgba, head_cx, foot_y, is_grounded) in enumerate(aligned_entries):
        target_cx = (idx + 0.5) * slot_w
        dx = int(round(target_cx - head_cx))
        shifted = transform_rgba(rgba, (w * 0.5, h * 0.5), tx=float(dx), ty=0.0) if abs(dx) > 0 else rgba
        a = shifted[:, :, 3:4].astype(np.float32) / 255.0
        canvas = np.clip(
            shifted[:, :, :3].astype(np.float32) * a + canvas.astype(np.float32) * (1.0 - a),
            0,
            255,
        ).astype(np.uint8)

        cx_i = int(round(np.clip(target_cx, 8, w - 8)))
        fy_i = int(round(np.clip(foot_y, 8, h - 8)))
        drift = abs(float(foot_y) - float(ground_y))
        if not is_grounded:
            badge_col = (240, 210, 40)  # Cyan/yellow = airborne
            status_txt = f"AIR ({foot_y - ground_y:+.0f}px)"
        elif drift <= 3.5:
            badge_col = (80, 230, 100)  # Green = grounded lock OK
            status_txt = f"OK ({foot_y - ground_y:+.1f}px)"
        else:
            badge_col = (40, 50, 245)  # Red = FLOATING / SUNK ALERT!
            status_txt = f"FLOAT ({foot_y - ground_y:+.1f}px)"

        cv2.circle(canvas, (cx_i, fy_i), 7, badge_col, -1, cv2.LINE_AA)
        cv2.line(canvas, (cx_i - 18, fy_i), (cx_i + 18, fy_i), badge_col, 2, cv2.LINE_AA)
        lbl_y = max(24, min(h - 34, gy_int + 24 if gy_int < h - 50 else gy_int - 28))
        cv2.rectangle(canvas, (max(4, cx_i - 72), lbl_y - 16), (min(w - 4, cx_i + 72), lbl_y + 18), (16, 18, 22), -1)
        cv2.putText(canvas, pid[-12:], (max(8, cx_i - 66), lbl_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, status_txt, (max(8, cx_i - 66), lbl_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, badge_col, 1, cv2.LINE_AA)

    # Full-width magenta ground_y line & legend banner
    cv2.line(canvas, (0, gy_int), (w - 1, gy_int), (230, 60, 240), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (10, 10), (490, 38), (16, 18, 22), -1)
    cv2.putText(
        canvas,
        f"GROUND CHECK | target ground_y={ground_y:.1f}px | GREEN=OK CYAN=AIR RED=FLOAT",
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )
    return save_image(out_path, canvas)


def align_sprites_to_pose_map(
    pose_map_path: str | Path,
    generated_dir: str | Path,
    out_dir: str | Path,
    uniform_scale: bool = True,
    ref_height_px: float | None = None,
    clean_alpha: bool = True,
    ground_y: float | None = None,
    bg_image: str | Path | None = None,
) -> SpriteAlignResult:
    """
    Post-generation sprite registration (`cineforge sprite-align`):
      1. Loads Nano Banana 3 Native RGBA PNGs matching each `pose_id` in `pose_map.json`.
      2. Cleans stray alpha specks & border bleed fragments (warns if opaque/green-screen).
      3. Applies a single Uniform Scale Factor (`scale = ref_h / max_raw_h`) per character so
         crouched/passing poses never inflate relative to stretched poses (or matches each pose's
         exact `pose3d` projected height when `uniform_scale=False`).
      4. Optionally re-anchors every grounded pose + frame timeline directly to pixel-measured
         `ground_y` from `bg_clean.png` (preserving airborne jump altitudes above `ground_y`!).
      5. Places every pose onto target canvas aligned by `head_cx` and `foot_y`, writes
         `pose_map_aligned.json`, `pose_strip_qa.png`, and (if `bg_image` given)
         `ground_check_overlay.png`.
    """
    pm_path = Path(pose_map_path)
    gen_root = Path(generated_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pm = copy.deepcopy(load_manifest(pm_path))
    canvas_w, canvas_h = int(pm["resolution"][0]), int(pm["resolution"][1])
    warnings: list[str] = []
    uniform_scales: dict[str, float] = {}
    max_grounded_drift: dict[str, float] = {}
    qa_entries: list[tuple[str, np.ndarray, float, float]] = []
    overlay_entries: list[tuple[str, np.ndarray, float, float, bool]] = []
    overlay_ground_y: float | None = float(ground_y) if ground_y is not None else None
    aligned_count = 0

    for cname, cdata in (pm.get("characters") or {}).items():
        unique_poses: dict[str, Any] = cdata.get("unique_poses") or {}
        if not unique_poses:
            continue

        # 0. Compute baseline grounded foot_y from pose3d and apply optional target ground_y shift
        frames_list: list[dict[str, Any]] = cdata.get("frames") or []
        grounded_pose_fys = [
            float(p.get("foot_y", canvas_h * 0.88))
            for p in unique_poses.values()
            if isinstance(p.get("feet_contact"), dict)
            and (p["feet_contact"].get("left") or p["feet_contact"].get("right"))
        ]
        all_pose_fys = [float(p.get("foot_y", canvas_h * 0.88)) for p in unique_poses.values()]
        baseline_fy = max(grounded_pose_fys) if grounded_pose_fys else max(all_pose_fys)

        if ground_y is not None:
            shift_y = float(ground_y) - baseline_fy
            cdata["target_ground_y"] = round(float(ground_y), 2)
            for pinfo in unique_poses.values():
                if "foot_y" in pinfo:
                    pinfo["foot_y"] = round(float(pinfo["foot_y"]) + shift_y, 2)
                if "head_cy" in pinfo:
                    pinfo["head_cy"] = round(float(pinfo["head_cy"]) + shift_y, 2)
                if "root_y" in pinfo:
                    pinfo["root_y"] = round(float(pinfo["root_y"]) + shift_y, 2)
                if isinstance(pinfo.get("waist_pivot"), list) and len(pinfo["waist_pivot"]) == 2:
                    pinfo["waist_pivot"][1] = round(float(pinfo["waist_pivot"][1]) + shift_y, 2)
                if isinstance(pinfo.get("joints_2d"), dict):
                    for jxy in pinfo["joints_2d"].values():
                        if isinstance(jxy, list) and len(jxy) == 2:
                            jxy[1] = round(float(jxy[1]) + shift_y, 2)
                for sock in pinfo.get("contact_sockets") or []:
                    for sk in ("source_xy", "target_xy"):
                        if isinstance(sock.get(sk), list) and len(sock[sk]) == 2:
                            sock[sk][1] = round(float(sock[sk][1]) + shift_y, 2)
            for fr in frames_list:
                if "foot_y" in fr:
                    fr["foot_y"] = round(float(fr["foot_y"]) + shift_y, 2)
                if "head_cy" in fr:
                    fr["head_cy"] = round(float(fr["head_cy"]) + shift_y, 2)
                if "root_y" in fr:
                    fr["root_y"] = round(float(fr["root_y"]) + shift_y, 2)
                if isinstance(fr.get("waist_pivot"), list) and len(fr["waist_pivot"]) == 2:
                    fr["waist_pivot"][1] = round(float(fr["waist_pivot"][1]) + shift_y, 2)
                if isinstance(fr.get("joints_2d"), dict):
                    for jxy in fr["joints_2d"].values():
                        if isinstance(jxy, list) and len(jxy) == 2:
                            jxy[1] = round(float(jxy[1]) + shift_y, 2)
                for sock in fr.get("contact_sockets") or []:
                    for sk in ("source_xy", "target_xy"):
                        if isinstance(sock.get(sk), list) and len(sock[sk]) == 2:
                            sock[sk][1] = round(float(sock[sk][1]) + shift_y, 2)
            effective_ground_y = float(ground_y)
        else:
            effective_ground_y = baseline_fy
            if overlay_ground_y is None:
                overlay_ground_y = effective_ground_y

        # 1. Load & measure all raw generated sprites for this character
        loaded: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
        for pid, pinfo in unique_poses.items():
            candidates = [
                gen_root / f"{pid}.png",
                gen_root / cname / f"{pid}.png",
                gen_root / cname / pid / f"{pid}.png",
                gen_root / str(pinfo.get("expected_rgba", f"{pid}.png")),
            ]
            found = next((c for c in candidates if c.exists()), None)
            if found is None:
                warnings.append(f"Missing generated RGBA PNG for pose '{pid}' under '{gen_root}'")
                continue
            raw_rgba = load_rgba(found)
            if int(np.min(raw_rgba[:, :, 3])) >= 250:
                warnings.append(
                    f"Pose '{pid}' ({found.name}) has opaque alpha — expected Native RGBA PNG!"
                )
            if clean_alpha:
                raw_rgba = clean_sprite_alpha(raw_rgba)
            meas = measure_sprite_anchors(raw_rgba)
            if meas["empty"]:
                warnings.append(f"Pose '{pid}' is empty after alpha cleaning")
                continue
            loaded[pid] = (raw_rgba, meas)

        if not loaded:
            continue

        # 2. Compute Uniform Scale Factor from tallest raw pose (or pose3d max bbox_h)
        max_raw_h = max(float(m["raw_h"]) for _, m in loaded.values())
        pose3d_max_h = max(float(pinfo.get("bbox_h", 260.0)) for pinfo in unique_poses.values())
        target_ref_h = float(ref_height_px) if ref_height_px is not None else pose3d_max_h
        u_scale = target_ref_h / max(1.0, max_raw_h)
        geom_scale = target_ref_h / max(1.0, pose3d_max_h)
        uniform_scales[cname] = round(u_scale, 4)

        # If ref_height_px changed character scale relative to pose3d, scale joints_2d around (head_cx, foot_y)
        if abs(geom_scale - 1.0) > 1e-3:
            for item in (*unique_poses.values(), *frames_list):
                jmap = item.get("joints_2d")
                if not isinstance(jmap, dict):
                    continue
                ax_ref = float(item.get("head_cx", canvas_w * 0.5))
                ay_ref = float(item.get("foot_y", effective_ground_y))
                for jname, jxy in jmap.items():
                    if isinstance(jxy, list) and len(jxy) == 2:
                        jmap[jname] = [
                            round(ax_ref + (float(jxy[0]) - ax_ref) * geom_scale, 2),
                            round(ay_ref + (float(jxy[1]) - ay_ref) * geom_scale, 2),
                        ]

        char_out_dir = out_root / cname
        char_out_dir.mkdir(parents=True, exist_ok=True)
        char_max_drift = 0.0

        # 3. Align & save each pose on exact (canvas_w, canvas_h) aligned to pose3d head_cx & foot_y
        for pid, (raw_rgba, meas) in loaded.items():
            pinfo = unique_poses[pid]
            if uniform_scale:
                sc = u_scale
            else:
                sc = float(pinfo.get("bbox_h", target_ref_h)) / max(1.0, float(meas["raw_h"]))

            rh, rw = raw_rgba.shape[:2]
            nw = max(2, int(round(rw * sc)))
            nh = max(2, int(round(rh * sc)))
            # Premultiplied resize prevents dark edge fringes
            f_sub = raw_rgba.astype(np.float32)
            a_f = f_sub[:, :, 3:4] / 255.0
            pre = np.concatenate([f_sub[:, :, :3] * a_f, f_sub[:, :, 3:4]], axis=2)
            res_pre = cv2.resize(pre, (nw, nh), interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA)
            wa = np.clip(res_pre[:, :, 3:4], 0.0, 255.0)
            wa_n = np.maximum(wa / 255.0, 1e-5)
            scaled = np.empty((nh, nw, 4), dtype=np.uint8)
            scaled[:, :, :3] = np.clip(res_pre[:, :, :3] / wa_n, 0, 255).astype(np.uint8)
            scaled[:, :, 3:4] = wa.astype(np.uint8)
            scaled[scaled[:, :, 3] == 0, :3] = 0

            scaled_head_cx = float(meas["head_cx"]) * sc
            scaled_foot_y = float(meas["foot_y"]) * sc

            target_head_cx = float(pinfo.get("head_cx", canvas_w * 0.5))
            target_foot_y = float(pinfo.get("foot_y", canvas_h * 0.88))

            dx = int(round(target_head_cx - scaled_head_cx))
            dy = int(round(target_foot_y - scaled_foot_y))

            canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
            sx0 = max(0, -dx)
            sy0 = max(0, -dy)
            dx0 = max(0, dx)
            dy0 = max(0, dy)
            copy_w = min(nw - sx0, canvas_w - dx0)
            copy_h = min(nh - sy0, canvas_h - dy0)
            if copy_w > 0 and copy_h > 0:
                canvas[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = scaled[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]

            out_png = save_image(char_out_dir / f"{pid}.png", canvas)
            new_meas = measure_sprite_anchors(canvas)
            pinfo["aligned_rgba"] = str(out_png)
            pinfo["applied_scale"] = round(sc, 4)
            pinfo["aligned_head_cx"] = new_meas["head_cx"]
            pinfo["aligned_foot_y"] = new_meas["foot_y"]
            if isinstance(pinfo.get("joints_2d"), dict):
                corr_dx = float(new_meas["head_cx"]) - target_head_cx
                corr_dy = float(new_meas["foot_y"]) - target_foot_y
                pinfo["aligned_joints_2d"] = {
                    jk: [round(float(jv[0]) + corr_dx, 2), round(float(jv[1]) + corr_dy, 2)]
                    for jk, jv in pinfo["joints_2d"].items()
                    if isinstance(jv, list) and len(jv) == 2
                }

            fc = pinfo.get("feet_contact") or {}
            is_grounded = bool(fc.get("left") or fc.get("right")) if isinstance(fc, dict) and fc else True
            if is_grounded:
                drift = abs(float(new_meas["foot_y"]) - target_foot_y)
                char_max_drift = max(char_max_drift, drift)
                if drift > 3.5:
                    warnings.append(
                        f"Pose '{pid}' grounded foot drifted {drift:.1f}px from target foot_y={target_foot_y:.1f} "
                        "(check clipping at bottom edge or stray alpha below shoes)."
                    )

            qa_entries.append((pid, canvas, float(new_meas["head_cx"]), float(new_meas["foot_y"])))
            overlay_entries.append((pid, canvas, float(new_meas["head_cx"]), float(new_meas["foot_y"]), is_grounded))
            aligned_count += 1

        max_grounded_drift[cname] = round(char_max_drift, 2)
        cdata["max_grounded_drift_px"] = max_grounded_drift[cname]

    strip_path = build_pose_qa_strip(qa_entries, out_root / "pose_strip_qa.png")
    overlay_path_str: str | None = None
    if bg_image is not None and overlay_entries:
        bg_bgr = load_bgr(bg_image, expected_size=(canvas_w, canvas_h))
        gy_draw = overlay_ground_y if overlay_ground_y is not None else float(canvas_h * 0.88)
        overlay_path_str = str(
            build_ground_check_overlay(bg_bgr, overlay_entries, gy_draw, out_root / "ground_check_overlay.png")
        )
    aligned_pm_path = dump_manifest(out_root / "pose_map_aligned.json", pm)

    if aligned_count == 0:
        raise AssetError(f"No matching generated pose PNGs found in '{gen_root}' for pose_map '{pm_path}'")

    return SpriteAlignResult(
        out_dir=str(out_root),
        aligned_pose_map_path=str(aligned_pm_path),
        pose_strip_qa_path=str(strip_path),
        aligned_count=aligned_count,
        uniform_scales=uniform_scales,
        warnings=warnings,
        ground_check_overlay_path=overlay_path_str,
        max_grounded_drift_px=max_grounded_drift,
    )
