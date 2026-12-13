from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class FrameGeometry:
    frame_size: tuple[int, int]
    roi_origin: tuple[int, int]
    roi_size: tuple[int, int]
    working_origin: tuple[int, int]
    working_size: tuple[int, int]


@dataclass(slots=True)
class FrameState:
    geometry: FrameGeometry
    frame_bgr: Any
    display_bgr: Any
    fps: float
    tv_height: float
    tv_width: float
    tv_centers: list[tuple[int, int]] = field(default_factory=list)
    tv_boxes: list[list[float]] = field(default_factory=list)
    scene_center: tuple[int, int] | None = None
    person_boxes: list[tuple[int, int, int, int]] | None = None
    warnings: list[str] = field(default_factory=list)
    # Monotonic timestamps set by FrameWorker, starting when read() returns.
    captured_at: float = 0.0
    detection_started_at: float = 0.0
    detected_at: float = 0.0


@dataclass(slots=True)
class TargetState:
    mode: str
    target_point: tuple[int, int] | None
    # Where the light should go (scene offset, relative to the screen size).
    scene_offset_norm: tuple[float, float] | None
    # pan/tilt sent to the fixture. After core.beam_motion.apply_beam these follow
    # the beam (current light position), not the target.
    pan_raw: float | None
    tilt_raw: float | None
    status_text: str
    interactive: bool
    osc_error: str | None = None
    # Current light position while it travels toward scene_offset_norm.
    beam_offset_norm: tuple[float, float] | None = None
    # pan/tilt of the target itself, for display.
    target_pan_raw: float | None = None
    target_tilt_raw: float | None = None
