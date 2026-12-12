import math

from core.beam_motion import (
    DEFAULT_MAX_SPEED,
    MAX_SPEED_FACTOR,
    MIN_SPEED_FACTOR,
    SETTLE_DISTANCE,
    BeamMotion,
    apply_beam,
    crossing_time,
)
from core.models import TargetState


def time_to_cross(factor: float) -> float:
    motion = BeamMotion()
    motion.set_speed_factor(factor)
    motion.update((-7.0, 0.0), 0.0)
    now = 0.0
    while motion.position != (7.0, 0.0) and now < 60:
        now += 1 / 60
        motion.update((7.0, 0.0), now)
    return now


def test_speed_factor_scales_travel_time_and_matches_estimate():
    slow, default, fast = time_to_cross(0.5), time_to_cross(1.0), time_to_cross(2.0)
    assert slow > default > fast
    for factor, measured in ((0.5, slow), (1.0, default), (2.0, fast)):
        assert abs(measured - crossing_time(factor)) < 0.5


def test_speed_factor_is_clamped():
    motion = BeamMotion()
    assert motion.set_speed_factor(100) == MAX_SPEED_FACTOR
    assert motion.set_speed_factor(0) == MIN_SPEED_FACTOR


def run(motion: BeamMotion, target, seconds: float, start: float = 0.0, dt: float = 1 / 60):
    """Tick the motion at 60 Hz; return (positions, end time)."""
    positions = []
    now = start
    steps = int(round(seconds / dt))
    for _ in range(steps):
        now += dt
        positions.append(motion.update(target, now))
    return positions, now


def test_first_target_is_taken_as_start_position():
    motion = BeamMotion()
    assert motion.update((1.0, 2.0), 0.0) == (1.0, 2.0)


def test_holds_position_without_target():
    motion = BeamMotion()
    motion.update((1.0, 1.0), 0.0)
    assert motion.update(None, 0.5) == (1.0, 1.0)


def test_big_jump_is_speed_limited_and_reaches_target_without_overshoot():
    motion = BeamMotion()
    motion.update((-5.0, 1.0), 0.0)
    positions, _ = run(motion, (5.0, 1.0), seconds=8.0)

    xs = [p[0] for p in positions]
    step_speeds = [(b - a) * 60 for a, b in zip(xs, xs[1:])]
    assert max(step_speeds) <= DEFAULT_MAX_SPEED + 1e-6
    assert all(x <= 5.0 + SETTLE_DISTANCE for x in xs)  # no visible overshoot
    assert xs[-1] == 5.0
    # Not a teleport: after 1 s the beam is still well short of the target.
    assert xs[59] < 0.0


def test_motion_starts_and_ends_smoothly():
    motion = BeamMotion()
    motion.update((0.0, 0.0), 0.0)
    positions, _ = run(motion, (10.0, 0.0), seconds=8.0)
    xs = [p[0] for p in positions]
    speeds = [(b - a) * 60 for a, b in zip(xs, xs[1:])]
    # Accelerates gradually instead of jumping to full speed on the first tick.
    assert speeds[0] < 0.5 * DEFAULT_MAX_SPEED
    # Decelerates before arriving.
    arrival = next(i for i, x in enumerate(xs) if x == 10.0)
    assert speeds[arrival - 2] < 0.5 * DEFAULT_MAX_SPEED


def test_small_change_settles_quickly():
    motion = BeamMotion()
    motion.update((0.0, 0.0), 0.0)
    positions, _ = run(motion, (0.2, 0.1), seconds=1.5)
    assert positions[-1] == (0.2, 0.1)


def test_jitter_is_smoothed():
    motion = BeamMotion()
    motion.update((0.0, 0.0), 0.0)
    now = 0.0
    xs = []
    for i in range(120):
        now += 1 / 60
        jitter = 0.1 if i % 2 else -0.1
        xs.append(motion.update((jitter, 0.0), now)[0])
    assert max(abs(x) for x in xs[30:]) < 0.05


def test_long_pause_is_clamped():
    motion = BeamMotion()
    motion.update((0.0, 0.0), 0.0)
    x, _ = motion.update((10.0, 0.0), 30.0)
    assert x < 1.0


def test_apply_beam_drives_fixture_from_beam_and_keeps_target_pan_tilt():
    state = TargetState(
        mode="auto",
        target_point=(10, 10),
        scene_offset_norm=(2.0, 1.0),
        pan_raw=100.0,
        tilt_raw=45.0,
        status_text="",
        interactive=False,
    )
    result = apply_beam(state, (1.0, 0.5), lambda x, y: (x * 10, y * 10))
    assert (result.pan_raw, result.tilt_raw) == (10.0, 5.0)
    assert (result.target_pan_raw, result.target_tilt_raw) == (100.0, 45.0)
    assert result.beam_offset_norm == (1.0, 0.5)
    assert math.isclose(result.scene_offset_norm[0], 2.0)
