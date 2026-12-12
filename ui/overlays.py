"""Scene overlay: thin vector marks drawn as Tk canvas items over the video.

The frame itself is left untouched so the operator sees the real stage
lighting. The beam mark is the only warm (tungsten) element; people, screens
and the target are thin neutral lines that stay sharp at any window size.

Items live in three layers that are redrawn independently, so the UI thread
only does the work that changed:

* ``legend`` — the key under the video, redrawn on resize;
* ``detections`` — people, screens, scene centre, redrawn per detection;
* ``marks`` — target, path and beam, redrawn while the beam moves.
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass

from core.models import FrameState, TargetState
from ui import theme

LEGEND_TAG = "legend"
DETECTIONS_TAG = "detections"
MARKS_TAG = "marks"
LEGEND_HEIGHT = 32
HALO = theme.BG  # dark outline under point marks


def offset_to_px(frame_state: FrameState, offset: tuple[float, float] | None) -> tuple[float, float] | None:
    """Scene offset -> working-ROI pixel (inverse of CalibrationController's mapping)."""
    if frame_state.scene_center is None or offset is None:
        return None
    scene_x, scene_y = frame_state.scene_center
    return scene_x + offset[0] * frame_state.tv_width, scene_y + offset[1] * frame_state.tv_height


def light_point_px(frame_state: FrameState, target_state: TargetState) -> tuple[float, float] | None:
    """Where the fixture points now: the beam, which glides toward the target."""
    beam = target_state.beam_offset_norm or target_state.scene_offset_norm
    return offset_to_px(frame_state, beam)


def light_target_px(frame_state: FrameState, target_state: TargetState) -> tuple[float, float] | None:
    """Where the light is heading (person, manual point, last position or podium)."""
    return offset_to_px(frame_state, target_state.scene_offset_norm)


def _box_contains(box, point) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= point[0] <= x2 and y1 <= point[1] <= y2


@dataclass(frozen=True, slots=True)
class OverlayLayout:
    """Where the video sits on the canvas and how working-ROI pixels map onto it."""

    offset: tuple[int, int]
    size: tuple[int, int]
    working_size: tuple[int, int]

    def to_canvas(self, x: float, y: float) -> tuple[float, float]:
        return (
            self.offset[0] + x * self.size[0] / self.working_size[0],
            self.offset[1] + y * self.size[1] / self.working_size[1],
        )

    def pin(self, point: tuple[float, float]) -> tuple[float, float]:
        """Keep a mark visible at the frame edge when it falls outside the view."""
        left, top = self.offset
        right, bottom = left + self.size[0], top + self.size[1]
        return min(max(point[0], left), right - 1), min(max(point[1], top), bottom - 1)


class SceneOverlay:
    def __init__(self, canvas: tk.Canvas, fonts: theme.Fonts) -> None:
        self._canvas = canvas
        self._fonts = fonts
        self._marks: dict[str, int] | None = None
        self._marks_state: dict[str, str] = {}

    def draw_legend(self, layout: OverlayLayout) -> None:
        canvas = self._canvas
        canvas.delete(LEGEND_TAG)
        x = layout.offset[0]
        cy = layout.offset[1] + layout.size[1] + 12 + 8
        tag = LEGEND_TAG
        for kind, color, text in (
                ("aim", theme.AIM, "Луч — куда светит прибор"),
                ("ring", theme.TARGET, "Цель — куда движется свет"),
                ("box", theme.TV, "Экраны"),
                ("box", theme.PERSON, "Люди"),
                ("cross", theme.SCENE_CENTER, "Центр сцены"),
        ):
            if kind == "aim":
                canvas.create_oval(x, cy - 6, x + 12, cy + 6, outline=color, width=2, tags=tag)
            elif kind == "ring":
                canvas.create_oval(x + 1, cy - 5, x + 11, cy + 5, outline=color, width=1, tags=tag)
            elif kind == "box":
                canvas.create_rectangle(x, cy - 5, x + 12, cy + 5, outline=color, width=1, tags=tag)
            else:
                canvas.create_line(x + 1, cy, x + 12, cy, fill=color, width=1, tags=tag)
                canvas.create_line(x + 6, cy - 5, x + 6, cy + 6, fill=color, width=1, tags=tag)
            label = canvas.create_text(
                x + 20, cy, text=text, anchor="w", fill=theme.TEXT_3, font=self._fonts.caption, tags=tag
            )
            x = canvas.bbox(label)[2] + 24

    def draw_detections(self, layout: OverlayLayout, frame_state: FrameState, target_state: TargetState) -> None:
        canvas = self._canvas
        canvas.delete(DETECTIONS_TAG)
        tag = DETECTIONS_TAG
        target = target_state.target_point

        for box in frame_state.person_boxes or []:
            selected = target_state.mode == "auto" and target is not None and _box_contains(box, target)
            x1, y1 = layout.to_canvas(box[0], box[1])
            x2, y2 = layout.to_canvas(box[2], box[3])
            canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=theme.TARGET if selected else theme.PERSON,
                width=2 if selected else 1,
                tags=tag,
            )
            if selected:
                self._tag(x1, y1, "Цель", theme.TARGET, tag)

        for box in frame_state.tv_boxes:
            x1, y1 = layout.to_canvas(box[0], box[1])
            x2, y2 = layout.to_canvas(box[2], box[3])
            canvas.create_rectangle(x1, y1, x2, y2, outline=theme.TV, width=1, tags=tag)
        # Point marks get a dark halo underneath: the hall is white and beige, and
        # thin light lines alone vanish against it.
        if frame_state.scene_center is not None:
            cx, cy = layout.to_canvas(*frame_state.scene_center)
            self._cross(cx, cy, 5, HALO, 3, tag)
            self._cross(cx, cy, 5, theme.SCENE_CENTER, 1, tag)
        canvas.tag_raise(MARKS_TAG)

    def draw_marks(self, layout: OverlayLayout, frame_state: FrameState, target_state: TargetState) -> None:
        """Move the target/path/beam marks.

        They change every tick while the beam travels, so the items are created
        once and only moved (``coords``) or hidden afterwards; recreating them
        each tick costs far more and made the marks stutter.
        """
        items = self._marks_items()
        aim = light_point_px(frame_state, target_state)
        goal = light_target_px(frame_state, target_state)
        aim_canvas = layout.pin(layout.to_canvas(*aim)) if aim is not None else None
        goal_canvas = layout.pin(layout.to_canvas(*goal)) if goal is not None else None

        # Target: where the light is heading. Hidden when the beam already sits on
        # it, since two stacked rings read as a bullseye.
        show_goal = goal_canvas is not None and not (
            aim_canvas is not None and abs(aim_canvas[0] - goal_canvas[0]) + abs(aim_canvas[1] - goal_canvas[1]) < 8
        )
        show_path = show_goal and aim_canvas is not None
        if show_goal:
            gx, gy = goal_canvas
            self._place_oval(items["goal_halo"], gx, gy, 8)
            self._place_oval(items["goal_ring"], gx, gy, 8)
            self._place_oval(items["goal_dot"], gx, gy, 2)
        if show_path:
            self._canvas.coords(items["path_halo"], *aim_canvas, *goal_canvas)
            self._canvas.coords(items["path"], *aim_canvas, *goal_canvas)
        if aim_canvas is not None:
            ax, ay = aim_canvas
            self._place_oval(items["beam_halo"], ax, ay, 12)
            self._place_oval(items["beam_ring"], ax, ay, 12)
            self._place_oval(items["beam_dot"], ax, ay, 2)

        for name, visible in (
                ("path_halo", show_path), ("path", show_path),
                ("goal_halo", show_goal), ("goal_ring", show_goal), ("goal_dot", show_goal),
                ("beam_halo", aim_canvas is not None), ("beam_ring", aim_canvas is not None),
                ("beam_dot", aim_canvas is not None),
        ):
            state = tk.NORMAL if visible else tk.HIDDEN
            if self._marks_state.get(name) != state:
                self._marks_state[name] = state
                self._canvas.itemconfigure(items[name], state=state)

    def _marks_items(self) -> dict[str, int]:
        if self._marks is None:
            canvas, tag = self._canvas, MARKS_TAG
            # Creation order is stacking order: path under target under beam.
            self._marks = {
                "path_halo": canvas.create_line(0, 0, 0, 0, fill=HALO, width=3, tags=tag),
                "path": canvas.create_line(0, 0, 0, 0, fill=theme.TARGET, width=1, dash=(4, 4), tags=tag),
                "goal_halo": canvas.create_oval(0, 0, 0, 0, outline=HALO, width=3, tags=tag),
                "goal_ring": canvas.create_oval(0, 0, 0, 0, outline=theme.TARGET, width=1, tags=tag),
                "goal_dot": canvas.create_oval(0, 0, 0, 0, fill=theme.TARGET, outline=HALO, width=1, tags=tag),
                "beam_halo": canvas.create_oval(0, 0, 0, 0, outline=HALO, width=4, tags=tag),
                "beam_ring": canvas.create_oval(0, 0, 0, 0, outline=theme.AIM, width=2, tags=tag),
                "beam_dot": canvas.create_oval(0, 0, 0, 0, fill=theme.AIM, outline=HALO, width=1, tags=tag),
            }
            for item in self._marks.values():
                canvas.itemconfigure(item, state=tk.HIDDEN)
            self._marks_state = {name: tk.HIDDEN for name in self._marks}
        return self._marks

    def _place_oval(self, item: int, x: float, y: float, radius: float) -> None:
        self._canvas.coords(item, x - radius, y - radius, x + radius, y + radius)

    def _cross(self, x: float, y: float, half: float, color: str, width: int, tag: str) -> None:
        self._canvas.create_line(x - half, y, x + half + 1, y, fill=color, width=width, tags=tag)
        self._canvas.create_line(x, y - half, x, y + half + 1, fill=color, width=width, tags=tag)

    def _tag(self, x: float, y: float, text: str, color: str, tag: str) -> None:
        """Quiet text label above a box's top-left corner, on a dark chip for legibility."""
        label = self._canvas.create_text(
            x + 4, y - 4, text=text, anchor="sw", fill=color, font=self._fonts.overlay, tags=tag
        )
        x1, y1, x2, y2 = self._canvas.bbox(label)
        chip = self._canvas.create_rectangle(x1 - 4, y1, x2 + 4, y2, fill=theme.BG, outline="", tags=tag)
        self._canvas.tag_lower(chip, label)
