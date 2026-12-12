"""Smooth motion of the light beam toward its target.

Detection and target switches make the target jump; sending those jumps to the
fixture makes the light twitch. ``BeamMotion`` moves the beam along a velocity
profile with limited speed and acceleration:

* small changes are followed within a fraction of a second (the approach is
  exponential, like a damped spring), and detection jitter is smoothed out;
* a big jump (another person, a click across the stage) speeds up gradually,
  travels no faster than ``max_speed`` and brakes in time to stop on the
  target without overshoot.

Positions are scene offsets (the same units as ``TargetState.scene_offset_norm``,
relative to the screen size), so the motion does not depend on the video size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from core.models import TargetState

Offset = tuple[float, float]

# Approach rate for small moves (1/s): the beam closes ~1/e of the gap every 1/6 s.
DEFAULT_STIFFNESS = 6.0
# Speed cap in scene-offset units per second; the stage is roughly 14 units wide,
# so crossing it takes about 5 s.
DEFAULT_MAX_SPEED = 3.0
# Acceleration cap (units/s^2): full speed is reached in ~0.5 s, and braking
# from it takes ~0.75 units.
DEFAULT_MAX_ACCEL = 6.0
# Below this distance and speed the beam is considered to be on target.
SETTLE_DISTANCE = 0.01
SETTLE_SPEED = 0.05
# Low-pass on the target itself (s): removes detection jitter; adds only a short
# lag to big jumps, which also softens the start.
DEFAULT_TARGET_SMOOTHING = 0.15
MAX_STEP = 0.1  # s; longer gaps (window dragged, app paused) are clamped
SUBSTEP = 1 / 240  # s; integration step for stability

# Operator speed control: one multiplier for speed, acceleration and approach
# rate, so the motion keeps its shape (soft start and stop) at any speed.
MIN_SPEED_FACTOR = 0.25
MAX_SPEED_FACTOR = 3.0
STAGE_WIDTH = 14.0  # scene-offset units, edge to edge of the stage


def crossing_time(factor: float, distance: float = STAGE_WIDTH) -> float:
    """Seconds the beam needs to travel ``distance`` from rest to rest at ``factor``."""
    speed = DEFAULT_MAX_SPEED * factor
    accel = DEFAULT_MAX_ACCEL * factor
    ramp_distance = speed * speed / accel  # accelerate + brake
    if distance >= ramp_distance:
        return distance / speed + speed / accel
    return 2 * (distance / accel) ** 0.5


@dataclass(slots=True)
class BeamMotion:
    stiffness: float = DEFAULT_STIFFNESS
    max_speed: float = DEFAULT_MAX_SPEED
    max_accel: float = DEFAULT_MAX_ACCEL
    target_smoothing: float = DEFAULT_TARGET_SMOOTHING
    position: Offset | None = None
    velocity: Offset = (0.0, 0.0)
    _last_time: float | None = field(default=None, repr=False)
    _filtered: Offset | None = field(default=None, repr=False)

    def set_speed_factor(self, factor: float) -> float:
        """Scale speed, acceleration and approach rate together; returns the clamped factor."""
        factor = min(max(factor, MIN_SPEED_FACTOR), MAX_SPEED_FACTOR)
        self.max_speed = DEFAULT_MAX_SPEED * factor
        self.max_accel = DEFAULT_MAX_ACCEL * factor
        self.stiffness = DEFAULT_STIFFNESS * factor
        return factor

    def update(self, target: Offset | None, now: float) -> Offset | None:
        """Advance the beam toward ``target`` and return its new position.

        Without a target the beam holds still. The first target ever seen is
        taken as the start position (there is nowhere to glide from yet).
        """
        last_time, self._last_time = self._last_time, now
        if target is None:
            self.velocity = (0.0, 0.0)
            return self.position
        if self.position is None or last_time is None:
            self.position = self._filtered = target
            self.velocity = (0.0, 0.0)
            return self.position

        dt = min(max(now - last_time, 0.0), MAX_STEP)
        steps = max(1, math.ceil(dt / SUBSTEP))
        h = dt / steps
        (px, py), (vx, vy) = self.position, self.velocity
        tx, ty = self._smooth_target(target, dt)
        max_dv = self.max_accel * h
        for _ in range(steps):
            dx, dy = tx - px, ty - py
            distance = math.hypot(dx, dy)
            # Desired speed: the cap, the speed we can still brake from within the
            # remaining distance, and a proportional term for a soft final approach.
            desired = min(self.max_speed, math.sqrt(2 * self.max_accel * distance), self.stiffness * distance)
            if distance > 0:
                want_vx, want_vy = dx / distance * desired, dy / distance * desired
            else:
                want_vx = want_vy = 0.0
            # Change velocity toward the desired one, no faster than the acceleration cap.
            dvx, dvy = want_vx - vx, want_vy - vy
            dv = math.hypot(dvx, dvy)
            if dv > max_dv:
                dvx, dvy = dvx * max_dv / dv, dvy * max_dv / dv
            vx, vy = vx + dvx, vy + dvy
            px, py = px + vx * h, py + vy * h

        if math.hypot(tx - px, ty - py) < SETTLE_DISTANCE and math.hypot(vx, vy) < SETTLE_SPEED:
            px, py, vx, vy = tx, ty, 0.0, 0.0
        self.position, self.velocity = (px, py), (vx, vy)
        return self.position

    def _smooth_target(self, target: Offset, dt: float) -> Offset:
        if self._filtered is None or self.target_smoothing <= 0:
            self._filtered = target
            return target
        alpha = 1.0 - math.exp(-dt / self.target_smoothing)
        fx, fy = self._filtered
        fx, fy = fx + (target[0] - fx) * alpha, fy + (target[1] - fy) * alpha
        # Snap once the filter is within the settle distance, so the beam can land exactly.
        if math.hypot(target[0] - fx, target[1] - fy) < SETTLE_DISTANCE / 2:
            fx, fy = target
        self._filtered = (fx, fy)
        return self._filtered

    def is_moving(self, target: Offset | None) -> bool:
        if target is None or self.position is None:
            return False
        return self.position != target


def apply_beam(target_state: TargetState, beam: Offset | None, translate) -> TargetState:
    """Drive the fixture from the beam position; keep the target's pan/tilt for display.

    ``translate`` maps a scene offset to (pan, tilt), normally
    ``core.light_translation.translate_point_to_pan_tilt``.
    """
    if beam is None:
        return target_state
    pan, tilt = translate(*beam)
    return replace(
        target_state,
        beam_offset_norm=beam,
        target_pan_raw=target_state.pan_raw,
        target_tilt_raw=target_state.tilt_raw,
        pan_raw=pan,
        tilt_raw=tilt,
    )
