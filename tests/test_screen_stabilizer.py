import random

from core.screen_stabilizer import DEFAULT_WINDOW, ScreenStabilizer, scene_center_of

LEFT = [40.0, 60.0, 150.0, 130.0]
RIGHT = [800.0, 58.0, 910.0, 128.0]


def jittered(box, rng, amount=2.0):
    return [value + rng.uniform(-amount, amount) for value in box]


def test_orders_screens_left_to_right():
    stabilizer = ScreenStabilizer()
    left, right = stabilizer.update(RIGHT, LEFT)
    assert left == LEFT and right == RIGHT


def test_jitter_does_not_reach_the_output():
    rng = random.Random(1)
    stabilizer = ScreenStabilizer()
    centers = []
    for i in range(200):
        pair = (jittered(LEFT, rng), jittered(RIGHT, rng))
        if i % 2:
            pair = pair[::-1]  # detector order flips between frames
        centers.append(scene_center_of(stabilizer.update(*pair)))
    settled = centers[30:]
    xs = [c[0] for c in settled]
    ys = [c[1] for c in settled]
    # Raw input wanders by +-2 px per coordinate; the stabilised centre barely moves.
    assert max(xs) - min(xs) <= 1
    assert max(ys) - min(ys) <= 1


def test_bad_frames_are_ignored():
    stabilizer = ScreenStabilizer()
    for _ in range(DEFAULT_WINDOW):
        stabilizer.update(LEFT, RIGHT)
    for _ in range(10):
        left, _ = stabilizer.update([0.0, 0.0, 300.0, 300.0], RIGHT)
    assert left == LEFT


def test_small_shift_is_treated_as_noise():
    stabilizer = ScreenStabilizer()
    for _ in range(DEFAULT_WINDOW):
        stabilizer.update(LEFT, RIGHT)
    shifted = [value + 3 for value in LEFT]
    for _ in range(DEFAULT_WINDOW):
        left, _ = stabilizer.update(shifted, RIGHT)
    assert left == LEFT


def test_real_move_comes_through():
    stabilizer = ScreenStabilizer()
    for _ in range(DEFAULT_WINDOW):
        stabilizer.update(LEFT, RIGHT)
    moved = [value + 30 for value in LEFT]
    for _ in range(DEFAULT_WINDOW // 2 + 1):
        left, _ = stabilizer.update(moved, RIGHT)
    assert left == moved
