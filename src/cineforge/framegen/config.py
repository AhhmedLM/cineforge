"""Configuration and quality presets for CineForge algorithmic Frame Generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.types import ValidationError

FRAMEGEN_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "dis_preset": "ultrafast",
        "flow_scale": 0.5,
        "tps_grid_step": 20,
        "use_skeleton_warp": True,
        "use_optical_flow": True,
        "occlusion_aware": True,
        "lineart_sharpen": 0.15,
        "max_inbetween_gap": 2,
        "max_inbetween_dist": 1.15,
        "max_chord_error": 0.48,
        "max_view_angle_deg": 36.0,
    },
    "balanced": {
        "dis_preset": "fast",
        "flow_scale": 0.65,
        "tps_grid_step": 16,
        "use_skeleton_warp": True,
        "use_optical_flow": True,
        "occlusion_aware": True,
        "lineart_sharpen": 0.20,
        "max_inbetween_gap": 2,
        "max_inbetween_dist": 1.08,
        "max_chord_error": 0.46,
        "max_view_angle_deg": 34.0,
    },
    "quality": {
        "dis_preset": "medium",
        "flow_scale": 1.0,
        "tps_grid_step": 12,
        "use_skeleton_warp": True,
        "use_optical_flow": True,
        "occlusion_aware": True,
        "lineart_sharpen": 0.25,
        "max_inbetween_gap": 1,
        "max_inbetween_dist": 0.72,
        "max_chord_error": 0.38,
        "max_view_angle_deg": 24.0,
    },
    "aggressive": {
        "dis_preset": "fast",
        "flow_scale": 0.75,
        "tps_grid_step": 14,
        "use_skeleton_warp": True,
        "use_optical_flow": True,
        "occlusion_aware": True,
        "lineart_sharpen": 0.20,
        "max_inbetween_gap": 3,
        "max_inbetween_dist": 1.35,
        "max_chord_error": 0.58,
        "max_view_angle_deg": 44.0,
    },
}

VALID_DIS_PRESETS = {"ultrafast", "fast", "medium"}
VALID_CADENCES = {"auto", "ones", "twos"}


@dataclass
class FrameGenConfig:
    """Pure-algorithmic frame generation settings (zero AI models; NumPy + OpenCV)."""

    enabled: bool = False
    preset: str = "balanced"  # fast | balanced | quality | aggressive
    cadence: str = "auto"  # auto | ones (every render frame) | twos (12fps anime hold)
    dis_preset: str = "fast"  # ultrafast | fast | medium
    flow_scale: float = 0.75
    tps_grid_step: int = 16
    tps_regularization: float = 2e-3
    use_skeleton_warp: bool = True
    use_optical_flow: bool = True
    occlusion_aware: bool = True
    occlusion_sigma: float = 3.5
    lineart_sharpen: float = 0.20
    cache_size: int = 64
    max_inbetween_gap: int | None = None

    def validate(self) -> None:
        if self.preset not in FRAMEGEN_PRESETS:
            raise ValidationError(
                f"Unknown framegen preset '{self.preset}'. Expected one of: {sorted(FRAMEGEN_PRESETS)}"
            )
        if self.cadence not in VALID_CADENCES:
            raise ValidationError(
                f"Unknown framegen cadence '{self.cadence}'. Expected one of: {sorted(VALID_CADENCES)}"
            )
        if self.dis_preset not in VALID_DIS_PRESETS:
            raise ValidationError(
                f"Unknown framegen dis_preset '{self.dis_preset}'. Expected one of: {sorted(VALID_DIS_PRESETS)}"
            )
        if not (0.25 <= float(self.flow_scale) <= 1.0):
            raise ValidationError(f"framegen.flow_scale must be in [0.25, 1.0], got {self.flow_scale}")
        if int(self.tps_grid_step) < 4:
            raise ValidationError(f"framegen.tps_grid_step must be >= 4, got {self.tps_grid_step}")
        if float(self.occlusion_sigma) <= 0.0:
            raise ValidationError(f"framegen.occlusion_sigma must be > 0, got {self.occlusion_sigma}")
        if not (0.0 <= float(self.lineart_sharpen) <= 1.0):
            raise ValidationError(f"framegen.lineart_sharpen must be in [0.0, 1.0], got {self.lineart_sharpen}")
        if self.max_inbetween_gap is not None and int(self.max_inbetween_gap) < 1:
            raise ValidationError(f"framegen.max_inbetween_gap must be >= 1, got {self.max_inbetween_gap}")

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | bool | str | None, default_enabled: bool = False) -> FrameGenConfig:
        """Hydrate a FrameGenConfig from bool, preset string, or dict."""
        if raw is None:
            return cls(enabled=default_enabled)
        if isinstance(raw, bool):
            cfg = cls(enabled=raw)
            cfg.validate()
            return cfg
        if isinstance(raw, str):
            p = raw.strip().lower()
            if p in {"off", "false", "none"}:
                return cls(enabled=False)
            if p in {"on", "true", "auto"}:
                cfg = cls(enabled=True)
                cfg.validate()
                return cfg
            if p not in FRAMEGEN_PRESETS:
                raise ValidationError(
                    f"Unknown framegen preset '{raw}'. Expected one of: {sorted(FRAMEGEN_PRESETS)}"
                )
            base = dict(FRAMEGEN_PRESETS[p])
            cfg = cls(
                enabled=True,
                preset=p,
                dis_preset=str(base["dis_preset"]),
                flow_scale=float(base["flow_scale"]),
                tps_grid_step=int(base["tps_grid_step"]),
                use_skeleton_warp=bool(base["use_skeleton_warp"]),
                use_optical_flow=bool(base["use_optical_flow"]),
                occlusion_aware=bool(base["occlusion_aware"]),
                lineart_sharpen=float(base["lineart_sharpen"]),
            )
            cfg.validate()
            return cfg
        if not isinstance(raw, dict):
            raise ValidationError(f"framegen config must be a bool, preset string, or mapping, got {type(raw).__name__}")

        preset_name = str(raw.get("preset", "balanced")).strip().lower()
        if preset_name not in FRAMEGEN_PRESETS:
            raise ValidationError(
                f"Unknown framegen preset '{preset_name}'. Expected one of: {sorted(FRAMEGEN_PRESETS)}"
            )
        base = FRAMEGEN_PRESETS[preset_name]
        enabled = bool(raw.get("enabled", True if raw else default_enabled))
        gap_raw = raw.get("max_inbetween_gap")
        cfg = cls(
            enabled=enabled,
            preset=preset_name,
            cadence=str(raw.get("cadence", "auto")).strip().lower(),
            dis_preset=str(raw.get("dis_preset", base["dis_preset"])).strip().lower(),
            flow_scale=float(raw.get("flow_scale", base["flow_scale"])),
            tps_grid_step=int(raw.get("tps_grid_step", base["tps_grid_step"])),
            tps_regularization=float(raw.get("tps_regularization", 2e-3)),
            use_skeleton_warp=bool(raw.get("use_skeleton_warp", base["use_skeleton_warp"])),
            use_optical_flow=bool(raw.get("use_optical_flow", base["use_optical_flow"])),
            occlusion_aware=bool(raw.get("occlusion_aware", base["occlusion_aware"])),
            occlusion_sigma=float(raw.get("occlusion_sigma", 3.5)),
            lineart_sharpen=float(raw.get("lineart_sharpen", base["lineart_sharpen"])),
            cache_size=max(0, int(raw.get("cache_size", 64))),
            max_inbetween_gap=int(gap_raw) if gap_raw is not None else None,
        )
        cfg.validate()
        return cfg
