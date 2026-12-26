"""Cinematic animation curves: cubic Bezier easing, keyframe tracks, spring-damper physics, and secondary motion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def cubic_bezier(u: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    """Evaluate a CSS/animation cubic-bezier(p1x, p1y, p2x, p2y) curve at normalized time u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0

    # Solve x(t) = u via Newton-Raphson with bisection fallback
    t = u
    lo, hi = 0.0, 1.0
    for _ in range(10):
        mt = 1.0 - t
        x = 3.0 * mt * mt * t * p1x + 3.0 * mt * t * t * p2x + t * t * t
        err = x - u
        if abs(err) < 1e-6:
            break
        dx = (
            3.0 * mt * mt * p1x
            + 6.0 * mt * t * (p2x - p1x)
            + 3.0 * t * t * (1.0 - p2x)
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
    return 3.0 * mt * mt * t * p1y + 3.0 * mt * t * t * p2y + t * t * t


def ease_value(u: float, kind: str = "ease_in_out") -> float:
    """Evaluate a named cinematic easing curve at u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    k = kind.lower()
    if k == "linear":
        return u
    if k == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    if k == "smootherstep":
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    if k == "ease_in":
        return cubic_bezier(u, 0.42, 0.0, 1.0, 1.0)
    if k == "ease_out":
        return cubic_bezier(u, 0.0, 0.0, 0.58, 1.0)
    if k == "ease_in_out":
        return cubic_bezier(u, 0.42, 0.0, 0.58, 1.0)
    if k == "cinematic_push":
        return cubic_bezier(u, 0.22, 0.61, 0.36, 1.0)
    if k == "anticipate":
        return cubic_bezier(u, 0.36, -0.35, 0.66, 1.0)
    if k == "overshoot":
        return cubic_bezier(u, 0.34, 1.45, 0.64, 1.0)
    return u * u * (3.0 - 2.0 * u)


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
    """Evaluates scalar animation curves defined by timed keyframes with per-segment easing."""

    def __init__(self, keyframes: list[dict[str, Any]], default_value: float = 0.0) -> None:
        self.default_value = float(default_value)
        self.frames = sorted(
            [
                (float(kf["t"]), float(kf["v"]), str(kf.get("ease", "ease_in_out")))
                for kf in keyframes
            ],
            key=lambda item: item[0],
        )

    def evaluate(self, t: float) -> float:
        if not self.frames:
            return self.default_value
        if t <= self.frames[0][0]:
            return self.frames[0][1]
        if t >= self.frames[-1][0]:
            return self.frames[-1][1]
        for i in range(len(self.frames) - 1):
            t0, v0, ease_kind = self.frames[i]
            t1, v1, _ = self.frames[i + 1]
            if t0 <= t <= t1:
                span = max(1e-6, t1 - t0)
                u = ease_value((t - t0) / span, ease_kind)
                return v0 + (v1 - v0) * u
        return self.frames[-1][1]
