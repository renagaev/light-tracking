"""Temporal stabilisation of the two stage screens.

The screens hang still, but their detected boxes wobble by a few pixels from
frame to frame. Everything downstream is measured against them (scene centre
and scale -> scene offset -> pan/tilt and the beam mark), so that wobble shows
up as a trembling light. ``ScreenStabilizer`` keeps the boxes still:

* the pair is ordered left/right, so the two screens never swap identities;
* each coordinate is the median of the last ``window`` detections, which
  ignores single bad frames;
* the output only changes when the median moves by more than ``deadband``
  pixels, so sub-pixel noise does not reach the UI or the fixture.

A real change (camera bumped) still comes through after about half the window;
shifts smaller than ``deadband`` are treated as noise and ignored.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median

Box = list[float]  # [x1, y1, x2, y2]

# The camera almost never moves, so favour stillness over reaction time.
DEFAULT_WINDOW = 81  # detections; ~3 s at 27 fps, a real move takes ~1.5 s to come through
DEFAULT_DEADBAND = 4.0  # px; box edges wobble by 1-2 px, so this never trips on noise


def _center_x(box: Box) -> float:
    return (box[0] + box[2]) / 2


@dataclass(slots=True)
class ScreenStabilizer:
    window: int = DEFAULT_WINDOW
    deadband: float = DEFAULT_DEADBAND
    _history: deque = field(init=False, repr=False)
    _output: list[Box] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._history = deque(maxlen=self.window)

    def update(self, first: Box, second: Box) -> list[Box]:
        """Add one detection of the two screens; return the stable [left, right] boxes."""
        pair = sorted((list(first), list(second)), key=_center_x)
        self._history.append(pair)
        smoothed = [
            [median(entry[screen][coord] for entry in self._history) for coord in range(4)]
            for screen in range(2)
        ]
        if self._output is None:
            self._output = smoothed
        else:
            self._output = [
                [new if abs(new - old) > self.deadband else old for new, old in zip(new_box, old_box)]
                for new_box, old_box in zip(smoothed, self._output)
            ]
        return [list(box) for box in self._output]


def scene_center_of(boxes: list[Box]) -> tuple[int, int]:
    """Midpoint between the two screen centres (same rule as choose_scene_center)."""
    (a, b) = boxes
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return int((ax + bx) / 2), int((ay + by) / 2)
