"""Cinematic animation curves: cubic Bezier easing, keyframe tracks, spring-damper physics, and secondary motion."""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass
from typing import Any, Sequence

from ..core.types import ValidationError

EASING_PRESETS: tuple[str, ...] = (
    "linear",
    "smoothstep",
    "smootherstep",
    "ease_in",
    "ease_out",
    "ease_in_out",
    "cinematic_push",
    "anticipate",
    "overshoot",
    "hold",
)

EaseSpec = str | Sequence[float]


def cubic_bezier(u: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    """Evaluate a CSS/animation cubic-bezier(p1x, p1y, p2x, p2y) curve at normalized time u in [0, 1]."""
    p1x_f, p1y_f = float(p1x), float(p1y)
    p2x_f, p2y_f = float(p2x), float(p2y)
    if not (0.0 <= p1x_f <= 1.0 and 0.0 <= p2x_f <= 1.0):
        raise ValidationError(
            f"cubic_bezier control X values must be within [0, 1] for monotonicity, got p1x={p1x_f}, p2x={p2x_f}"
        )

    u = max(0.0, min(1.0, float(u)))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0

    # Solve x(t) = u via Newton-Raphson with bisection fallback
    t = u
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mt = 1.0 - t
        x = 3.0 * mt * mt * t * p1x_f + 3.0 * mt * t * t * p2x_f + t * t * t
        err = x - u
        if abs(err) < 1e-6:
            break
        dx = (
            3.0 * mt * mt * p1x_f
            + 6.0 * mt * t * (p2x_f - p1x_f)
            + 3.0 * t * t * (1.0 - p2x_f)
        )
        if err < 0.0:
            lo = t
        else:
            hi = t
        if abs(dx) > 1e-6:
            t_next = t - err / dx
            t = t_next if lo < t_next < hi else 0.5 * (lo + hi)
        else:
            t = 0.5 * (lo + hi)

    mt = 1.0 - t
    return 3.0 * mt * mt * t * p1y_f + 3.0 * mt * t * t * p2y_f + t * t * t


def normalize_ease_spec(kind: EaseSpec | None) -> str | tuple[float, float, float, float]:
    """Validate and normalize a named easing preset or a 4-number custom cubic-bezier [p1x, p1y, p2x, p2y]."""
    if kind is None:
        return "ease_in_out"
    if isinstance(kind, str):
        k = kind.strip().lower()
        if k == "step":
            k = "hold"
        if k not in EASING_PRESETS:
            close = difflib.get_close_matches(k, EASING_PRESETS, n=2)
            hint = f" Did you mean {close}?" if close else ""
            raise ValidationError(
                f"Unknown easing preset '{kind}'.{hint} Available: {list(EASING_PRESETS)} or 4-float [p1x, p1y, p2x, p2y]."
            )
        return k
    if isinstance(kind, (list, tuple)) and len(kind) == 4:
        vals = tuple(float(v) for v in kind)
        if not (0.0 <= vals[0] <= 1.0 and 0.0 <= vals[2] <= 1.0):
            raise ValidationError(
                f"Custom cubic-bezier X coordinates must lie in [0, 1], got {list(vals)}"
            )
        return (vals[0], vals[1], vals[2], vals[3])
    raise ValidationError(
        f"Invalid ease specification {kind!r}: expected preset name or 4-float [p1x, p1y, p2x, p2y]."
    )


def ease_value(u: float, kind: EaseSpec = "ease_in_out") -> float:
    """Evaluate a named cinematic easing curve or custom 4-float cubic Bézier at u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    norm = normalize_ease_spec(kind)
    if isinstance(norm, tuple):
        return cubic_bezier(u, norm[0], norm[1], norm[2], norm[3])
    if norm == "linear":
        return u
    if norm == "hold":
        return 0.0 if u < 1.0 else 1.0
    if norm == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    if norm == "smootherstep":
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    if norm == "ease_in":
        return cubic_bezier(u, 0.42, 0.0, 1.0, 1.0)
    if norm == "ease_out":
        return cubic_bezier(u, 0.0, 0.0, 0.58, 1.0)
    if norm == "ease_in_out":
        return cubic_bezier(u, 0.42, 0.0, 0.58, 1.0)
    if norm == "cinematic_push":
        return cubic_bezier(u, 0.22, 0.61, 0.36, 1.0)
    if norm == "anticipate":
        return cubic_bezier(u, 0.36, -0.35, 0.66, 1.0)
    if norm == "overshoot":
        return cubic_bezier(u, 0.34, 1.45, 0.64, 1.0)
    raise ValidationError(f"Unhandled easing preset '{norm}'")


@dataclass
class SpringDamper:
    """Critically/under-damped second-order spring physics for organic follow-through and settle."""

    value: float = 0.0
    velocity: float = 0.0
    stiffness: float = 42.0
    damping: float = 9.5

    def step(self, target: float, dt: float) -> float:
        """Advance spring state by dt seconds (sub-stepped for unconditional stability)."""
        sub_steps = max(1, int(math.ceil(dt / 0.01)))
        h = dt / float(sub_steps)
        for _ in range(sub_steps):
            acc = self.stiffness * (target - self.value) - self.damping * self.velocity
            self.velocity += acc * h
            self.value += self.velocity * h
        return self.value


class SecondaryMotionLag:
    """Drives cloth, cloak, or hair sway reacting to parent body motion with spring lag."""

    def __init__(self, stiffness: float = 28.0, damping: float = 5.5, gain: float = 1.0) -> None:
        self.spring = SpringDamper(value=0.0, velocity=0.0, stiffness=stiffness, damping=damping)
        self.gain = float(gain)
        self._prev_driver: float | None = None

    def update(self, driver_val: float, dt: float, wind_bias: float = 0.0) -> float:
        if self._prev_driver is None:
            vel = 0.0
        else:
            vel = (driver_val - self._prev_driver) / max(1e-4, dt)
        self._prev_driver = driver_val
        target = -vel * 0.14 * self.gain + wind_bias
        return self.spring.step(target, dt)


class KeyframeTrack:
    """
    Evaluates scalar animation curves defined by timed keyframes with per-segment outgoing easing.

    Each keyframe is `{"t": float, "v": float, "ease": str | [p1x, p1y, p2x, p2y]}`.
    Note: `ease` on keyframe `i` controls the outgoing segment `[t_i -> t_{i+1}]`.
    """

    def __init__(self, keyframes: list[dict[str, Any]], default_value: float = 0.0) -> None:
        self.default_value = float(default_value)
        parsed: list[tuple[float, float, str | tuple[float, float, float, float], bool]] = []
        for idx, kf in enumerate(keyframes):
            if "t" not in kf or "v" not in kf:
                raise ValidationError(f"Keyframe #{idx} must contain 't' and 'v' keys, got {kf!r}")
            explicit_ease = "ease" in kf and kf["ease"] is not None
            ease_norm = normalize_ease_spec(kf.get("ease", "ease_in_out"))
            parsed.append((float(kf["t"]), float(kf["v"]), ease_norm, explicit_ease))

        # Preserve order for duplicate timestamps via stable sort on t
        parsed.sort(key=lambda item: item[0])
        self.frames: list[tuple[float, float, str | tuple[float, float, float, float]]] = [
            (t, v, e) for t, v, e, _ in parsed
        ]
        self.has_trailing_ease: bool = bool(len(parsed) >= 2 and parsed[-1][3])

    def evaluate(self, t: float) -> float:
        if not self.frames:
            return self.default_value
        if t <= self.frames[0][0]:
            return self.frames[0][1]
        if t >= self.frames[-1][0]:
            return self.frames[-1][1]
        for i in range(len(self.frames) - 1):
            t0, v0, ease_spec = self.frames[i]
            t1, v1, _ = self.frames[i + 1]
            if t0 <= t <= t1:
                if abs(t1 - t0) < 1e-9:
                    return v1 if t >= t1 else v0
                u = ease_value((t - t0) / (t1 - t0), ease_spec)
                return v0 + (v1 - v0) * u
        return self.frames[-1][1]

    def velocity(self, t: float, dt: float = 1.0 / 24.0) -> float:
        """Estimate instantaneous rate of change (units/sec) at time t via central difference."""
        h = max(1e-4, float(dt) * 0.5)
        return (self.evaluate(t + h) - self.evaluate(t - h)) / (2.0 * h)


def _shortest_angle_delta_deg(a0: float, a1: float) -> float:
    return ((a1 - a0 + 180.0) % 360.0) - 180.0


class VectorKeyframeTrack:
    """
    Evaluates N-D vector animation curves (e.g. 3D positions, directions, Euler angles).

    Each keyframe is `{"t": float, "v": [v0, v1, ...], "ease": str | [p1x, p1y, p2x, p2y]}`.
    """

    def __init__(
        self,
        keyframes: list[dict[str, Any]],
        default_value: Sequence[float] = (0.0, 0.0, 0.0),
        wrap_deg: bool = False,
    ) -> None:
        self.default_value = tuple(float(x) for x in default_value)
        self.wrap_deg = bool(wrap_deg)
        parsed: list[tuple[float, tuple[float, ...], str | tuple[float, float, float, float], bool]] = []
        for idx, kf in enumerate(keyframes):
            if "t" not in kf or "v" not in kf:
                raise ValidationError(f"Vector keyframe #{idx} must contain 't' and 'v' keys, got {kf!r}")
            v_raw = kf["v"]
            if not isinstance(v_raw, (list, tuple)) or len(v_raw) == 0:
                raise ValidationError(f"Vector keyframe #{idx} 'v' must be a non-empty list, got {v_raw!r}")
            explicit_ease = "ease" in kf and kf["ease"] is not None
            ease_norm = normalize_ease_spec(kf.get("ease", "ease_in_out"))
            parsed.append((float(kf["t"]), tuple(float(x) for x in v_raw), ease_norm, explicit_ease))

        parsed.sort(key=lambda item: item[0])
        self.frames = [(t, v, e) for t, v, e, _ in parsed]
        self.has_trailing_ease: bool = bool(len(parsed) >= 2 and parsed[-1][3])

    def evaluate(self, t: float) -> tuple[float, ...]:
        if not self.frames:
            return self.default_value
        if t <= self.frames[0][0]:
            return self.frames[0][1]
        if t >= self.frames[-1][0]:
            return self.frames[-1][1]
        for i in range(len(self.frames) - 1):
            t0, v0, ease_spec = self.frames[i]
            t1, v1, _ = self.frames[i + 1]
            if t0 <= t <= t1:
                if abs(t1 - t0) < 1e-9:
                    return v1 if t >= t1 else v0
                u = ease_value((t - t0) / (t1 - t0), ease_spec)
                if self.wrap_deg:
                    return tuple(a + _shortest_angle_delta_deg(a, b) * u for a, b in zip(v0, v1))
                return tuple(a + (b - a) * u for a, b in zip(v0, v1))
        return self.frames[-1][1]

    def velocity(self, t: float, dt: float = 1.0 / 24.0) -> tuple[float, ...]:
        h = max(1e-4, float(dt) * 0.5)
        v_prev = self.evaluate(t - h)
        v_next = self.evaluate(t + h)
        return tuple((b - a) / (2.0 * h) for a, b in zip(v_prev, v_next))
