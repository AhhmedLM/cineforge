"""Multi-level 2D Hierarchical Character Rig with segmented limbs, joint-cap seam healing, and secondary motion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..cinema.motion import KeyframeTrack, SecondaryMotionLag, ease_value
from ..core.image_io import make_soft_ellipse_mask, over_rgba, poly_mask, transform_rgba
from ..core.types import CharacterRigSpec
from .face import FacialRig, PhoneticCurves, analyze_phonetic_curves
from .mesh_deform import apply_sway_deform


class HierarchicalCharacterRig:
    """
    Upgraded v7.0 hierarchical 2D skeletal puppet built cleanly on an isolated RGBA character:
      - Planted Lower Body / Boots (zero floating, artist ground shadows preserved on bg)
      - Waist-pivoted Upper Torso (breathing + forward lean + optional MLS torso bend)
      - Segmented Arms: Shoulder -> Upper Arm -> Elbow -> Forearm (with joint-cap seam healing!)
        or single-piece arm fallback
      - Neck-pivoted Head (tucked behind collar flaps, visemes + blinks + nods)
      - Optional secondary cloth/cape/hair layer with damped spring lag & MLS sway
    """

    def __init__(
        self,
        spec: CharacterRigSpec,
        char_rgba: np.ndarray,
        master_bgr: np.ndarray | None,
        total_frames: int,
        fps: int,
    ) -> None:
        self.spec = spec
        self.char_rgba = char_rgba
        self.h, self.w = char_rgba.shape[:2]
        self.rig_cfg = spec.rig or {}
        self.motion = spec.motion or {}
        self.mesh_cfg = spec.mesh_deform or {}
        self.fps = fps

        self.parts = self._extract_parts(char_rgba, self.rig_cfg)
        self.facial = FacialRig(
            head_rgba=self.parts["head"],
            master_bgr=master_bgr,
            rig_cfg=self.rig_cfg,
            viseme_paths=spec.visemes,
            eyes_closed_path=spec.eyes_closed,
        )
        lead_frames = int(round(spec.lead_in * fps))
        self.phonetics: PhoneticCurves = analyze_phonetic_curves(
            spec.audio, total_frames=total_frames, lead_frames=lead_frames, fps=fps
        )

        # Build optional keyframe tracks from motion["keyframes"]
        kf_raw = self.motion.get("keyframes", {}) or {}
        self.tracks: dict[str, KeyframeTrack] = {
            name: KeyframeTrack(entries) for name, entries in kf_raw.items() if isinstance(entries, list)
        }
        self.cape_lag = SecondaryMotionLag(
            stiffness=float(self.motion.get("secondary_stiffness", 24.0)),
            damping=float(self.motion.get("secondary_damping", 5.2)),
            gain=float(self.motion.get("secondary_gain", 1.0)),
        )

    @staticmethod
    def _masked(char_rgba: np.ndarray, m: np.ndarray) -> np.ndarray:
        out = char_rgba.copy()
        out[:, :, 3] = np.clip(char_rgba[:, :, 3].astype(np.float32) * m, 0, 255).astype(np.uint8)
        return out

    def _joint_cap(self, pivot_key: str, radius: float = 20.0) -> np.ndarray:
        if pivot_key not in self.rig_cfg:
            return np.zeros((self.h, self.w), dtype=np.float32)
        px, py = self.rig_cfg[pivot_key]
        return make_soft_ellipse_mask(self.h, self.w, float(px), float(py), radius, radius, feather=6.0)

    def _extract_parts(self, char_rgba: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
        h, w = char_rgba.shape[:2]
        yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)

        # Head & collar
        if "head_poly" in cfg:
            head_m = poly_mask(h, w, cfg["head_poly"], 7, 2.0)
        else:
            head_m = np.zeros((h, w), dtype=np.float32)
        collar_m = poly_mask(h, w, cfg["collar_poly"], 5, 1.5) if "collar_poly" in cfg else np.zeros((h, w), np.float32)

        # Segmented vs single-piece arms (add soft joint-cap overlap at shoulder & elbow to heal seams)
        r_up_m = poly_mask(h, w, cfg["r_upper_arm_poly"], 7, 2.0) if "r_upper_arm_poly" in cfg else np.zeros((h, w), np.float32)
        r_fo_m = poly_mask(h, w, cfg["r_forearm_poly"], 7, 2.0) if "r_forearm_poly" in cfg else np.zeros((h, w), np.float32)
        l_up_m = poly_mask(h, w, cfg["l_upper_arm_poly"], 7, 2.0) if "l_upper_arm_poly" in cfg else np.zeros((h, w), np.float32)
        l_fo_m = poly_mask(h, w, cfg["l_forearm_poly"], 7, 2.0) if "l_forearm_poly" in cfg else np.zeros((h, w), np.float32)

        if "r_arm_poly" in cfg and "r_upper_arm_poly" not in cfg:
            r_up_m = poly_mask(h, w, cfg["r_arm_poly"], 7, 2.0)
        if "l_arm_poly" in cfg and "l_upper_arm_poly" not in cfg:
            l_up_m = poly_mask(h, w, cfg["l_arm_poly"], 9, 2.5)

        # Joint-cap overlap around elbow prevents wedge cracks when forearm bends
        r_elbow_cap = self._joint_cap("r_elbow_pivot", radius=18.0)
        l_elbow_cap = self._joint_cap("l_elbow_pivot", radius=18.0)
        if np.any(r_fo_m > 0.05):
            r_fo_m = np.clip(r_fo_m + r_elbow_cap * 0.65 * (r_up_m > 0.05), 0.0, 1.0)
            r_up_clean = np.clip(r_up_m * (1.0 - r_fo_m * 0.85) + r_elbow_cap * 0.5 * (r_up_m > 0.05), 0.0, 1.0)
        else:
            r_up_clean = r_up_m
        if np.any(l_fo_m > 0.05):
            l_fo_m = np.clip(l_fo_m + l_elbow_cap * 0.65 * (l_up_m > 0.05), 0.0, 1.0)
            l_up_clean = np.clip(l_up_m * (1.0 - l_fo_m * 0.85) + l_elbow_cap * 0.5 * (l_up_m > 0.05), 0.0, 1.0)
        else:
            l_up_clean = l_up_m

        r_arm_cut = poly_mask(h, w, cfg["r_arm_cut_poly"], 7, 2.0) if "r_arm_cut_poly" in cfg else np.clip(r_up_m + r_fo_m, 0.0, 1.0)
        l_arm_cut = poly_mask(h, w, cfg["l_arm_cut_poly"], 9, 2.5) if "l_arm_cut_poly" in cfg else np.clip(l_up_m + l_fo_m, 0.0, 1.0)

        cape_m = poly_mask(h, w, cfg["cape_poly"], 9, 2.5) if "cape_poly" in cfg else np.zeros((h, w), np.float32)

        waist_y = cfg.get("waist_y")
        if waist_y is not None:
            wy = float(waist_y)
            upper_split = np.clip((wy + 16.0 - yy) / 34.0, 0.0, 1.0)
            lower_split = np.clip((yy - (wy - 18.0)) / 34.0, 0.0, 1.0)
        else:
            upper_split = np.ones((h, w), dtype=np.float32)
            lower_split = np.zeros((h, w), dtype=np.float32)

        torso_body = (
            (1.0 - r_arm_cut)
            * (1.0 - l_arm_cut)
            * (1.0 - cape_m * 0.9)
            * np.clip(1.0 - head_m + collar_m, 0.0, 1.0)
        )
        lower_body = (1.0 - r_arm_cut * 0.5) * (1.0 - l_arm_cut) * (1.0 - cape_m * 0.9) * lower_split

        return {
            "lower": self._masked(char_rgba, lower_body),
            "upper": self._masked(char_rgba, torso_body * upper_split),
            "collar": self._masked(char_rgba, collar_m * (1.0 - head_m * 0.85)),
            "head": self._masked(char_rgba, head_m),
            "r_upper_arm": self._masked(char_rgba, r_up_clean),
            "r_forearm": self._masked(char_rgba, r_fo_m),
            "l_upper_arm": self._masked(char_rgba, l_up_clean),
            "l_forearm": self._masked(char_rgba, l_fo_m),
            "cape": self._masked(char_rgba, cape_m),
        }

    def _eval_channel(self, name: str, t: float, fallback: float) -> float:
        if name in self.tracks:
            return self.tracks[name].evaluate(t)
        return fallback

    def render_frame(self, frame_index: int, duration: float) -> np.ndarray:
        """Render the articulated uint8 BGRA character sprite for frame_index."""
        t = frame_index / float(self.fps)
        dt = 1.0 / float(self.fps)
        m = self.motion
        amp = float(self.phonetics.amp[frame_index])
        rnd = float(self.phonetics.roundness[frame_index])
        wide = float(self.phonetics.width[frame_index])

        # Beat transition curve (smooth cubic Bezier easing)
        beat2_t = float(m.get("beat2_t", duration * 0.5))
        beat2_dur = float(m.get("beat2_dur", 0.75))
        b2_u = float(np.clip((t - beat2_t) / max(0.08, beat2_dur), 0.0, 1.0))
        b2_ease = ease_value(b2_u, str(m.get("beat_ease", "ease_in_out")))

        breath = math.sin(2.0 * math.pi * float(m.get("breath_hz", 0.36)) * t)

        # Evaluate hierarchical bone angles (keyframe tracks take priority over parametric defaults)
        torso_lean = self._eval_channel(
            "torso_angle",
            t,
            float(m.get("torso_a0", -0.6)) + float(m.get("torso_delta", -1.8)) * b2_ease + 0.45 * math.sin(2.0 * math.pi * 0.22 * t),
        )
        r_sh_ang = self._eval_channel(
            "r_shoulder_angle",
            t,
            float(m.get("r_shoulder_a0", m.get("r_arm_a0", 5.0)))
            + float(m.get("r_shoulder_delta", m.get("r_arm_delta", -14.0))) * b2_ease
            - 2.4 * amp * math.sin(2.0 * math.pi * 0.65 * t),
        )
        r_el_ang = self._eval_channel(
            "r_elbow_angle",
            t,
            float(m.get("r_elbow_a0", 0.0)) + float(m.get("r_elbow_delta", -8.0)) * b2_ease,
        )
        l_sh_ang = self._eval_channel(
            "l_shoulder_angle",
            t,
            float(m.get("l_shoulder_a0", m.get("l_arm_a0", 1.0)))
            + float(m.get("l_shoulder_delta", m.get("l_arm_delta", 2.5))) * b2_ease
            - 0.9 * breath,
        )
        l_el_ang = self._eval_channel(
            "l_elbow_angle",
            t,
            float(m.get("l_elbow_a0", 0.0)) + float(m.get("l_elbow_delta", 4.0)) * b2_ease,
        )
        head_ang = self._eval_channel(
            "head_angle",
            t,
            float(m.get("head_a0", -2.2))
            + float(m.get("head_delta", 4.8)) * b2_ease
            - 2.0 * amp * math.sin(2.0 * math.pi * 0.95 * t),
        )
        head_dy = -1.3 * breath + 1.1 * amp

        # Secondary motion lag for cape/cloth
        wind_bias = float(m.get("wind_sway_px", 0.0)) * math.sin(2.0 * math.pi * 0.42 * t + 0.4)
        cape_sway = self.cape_lag.update(torso_lean, dt, wind_bias=wind_bias)

        # If no rig polygons were configured, return static (optionally MLS-swayed) RGBA character
        if "head_poly" not in self.rig_cfg and "waist_pivot" not in self.rig_cfg:
            out = self.char_rgba.copy()
            if self.mesh_cfg.get("enabled", False):
                sway = float(self.mesh_cfg.get("sway_px", 6.0)) * math.sin(2.0 * math.pi * 0.35 * t)
                out = apply_sway_deform(out, sway_x_px=sway)
            return out

        # 1. Head with lip-sync & blinks
        blinks = list(m.get("blinks", [1.45, 3.60]))
        head_u8 = self.facial.render_head(t=t, amp=amp, rnd=rnd, wide=wide, blinks=blinks)
        if "neck_pivot" in self.rig_cfg:
            head_rot = transform_rgba(head_u8, tuple(self.rig_cfg["neck_pivot"]), angle_deg=head_ang, ty=head_dy)
        else:
            head_rot = head_u8

        # 2. Optional cape/cloak behind torso
        upper_comp = self.parts["upper"].copy()
        if np.any(self.parts["cape"][:, :, 3] > 10):
            cape_img = apply_sway_deform(
                self.parts["cape"],
                sway_x_px=cape_sway * 3.5,
                anchor_y=float(self.rig_cfg.get("neck_pivot", [0, self.h * 0.3])[1]),
            )
            upper_comp = over_rgba(cape_img, upper_comp)

        upper_comp = over_rgba(upper_comp, head_rot)
        if np.any(self.parts["collar"][:, :, 3] > 5):
            upper_comp = over_rgba(upper_comp, self.parts["collar"])

        # 3. Hierarchical segmented arms (forearm rotates at elbow, then whole arm rotates at shoulder)
        r_sh_piv = self.rig_cfg.get("r_shoulder_pivot", self.rig_cfg.get("r_arm_pivot"))
        if r_sh_piv is not None and (np.any(self.parts["r_upper_arm"][:, :, 3] > 5) or np.any(self.parts["r_forearm"][:, :, 3] > 5)):
            r_arm_comp = self.parts["r_upper_arm"]
            if np.any(self.parts["r_forearm"][:, :, 3] > 5):
                r_fo = self.parts["r_forearm"]
                if "r_elbow_pivot" in self.rig_cfg and abs(r_el_ang) > 1e-3:
                    r_fo = transform_rgba(r_fo, tuple(self.rig_cfg["r_elbow_pivot"]), angle_deg=r_el_ang)
                r_arm_comp = over_rgba(r_arm_comp, r_fo)
            r_arm_rot = transform_rgba(r_arm_comp, tuple(r_sh_piv), angle_deg=r_sh_ang)
            upper_comp = over_rgba(upper_comp, r_arm_rot)

        l_sh_piv = self.rig_cfg.get("l_shoulder_pivot", self.rig_cfg.get("l_arm_pivot"))
        if l_sh_piv is not None and (np.any(self.parts["l_upper_arm"][:, :, 3] > 5) or np.any(self.parts["l_forearm"][:, :, 3] > 5)):
            l_arm_comp = self.parts["l_upper_arm"]
            if np.any(self.parts["l_forearm"][:, :, 3] > 5):
                l_fo = self.parts["l_forearm"]
                if "l_elbow_pivot" in self.rig_cfg and abs(l_el_ang) > 1e-3:
                    l_fo = transform_rgba(l_fo, tuple(self.rig_cfg["l_elbow_pivot"]), angle_deg=l_el_ang)
                l_arm_comp = over_rgba(l_arm_comp, l_fo)
            l_arm_rot = transform_rgba(l_arm_comp, tuple(l_sh_piv), angle_deg=l_sh_ang)
            upper_comp = over_rgba(upper_comp, l_arm_rot)

        # 4. Optional subtle MLS mesh deformation on upper torso
        if self.mesh_cfg.get("enabled", False):
            sway_px = float(self.mesh_cfg.get("sway_px", 5.0)) * math.sin(2.0 * math.pi * 0.35 * t)
            anchor_y = float(self.rig_cfg.get("waist_y", self.h * 0.65))
            upper_comp = apply_sway_deform(upper_comp, sway_x_px=sway_px, anchor_y=anchor_y)

        # 5. Waist pivot over firmly planted lower body
        if "waist_pivot" in self.rig_cfg:
            upper_comp = transform_rgba(
                upper_comp,
                tuple(self.rig_cfg["waist_pivot"]),
                angle_deg=torso_lean,
                sx=1.0 + 0.010 * breath,
                sy=1.0 + 0.016 * breath,
                ty=-1.3 * breath,
            )
            return over_rgba(self.parts["lower"], upper_comp)
        return upper_comp
