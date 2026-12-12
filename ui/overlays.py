"""Scene overlay: thin vector marks drawn as Tk canvas items over the video.

The frame itself is left untouched so the operator sees the real stage
lighting. The beam mark is the only warm (tungsten) element; people, screens
and the target are thin neutral lines that stay sharp at any window size.
"""
from __future__ import annotations

import tkinter as tk

from core.models import FrameState, TargetState
from ui import theme

OVERLAY_TAG = "overlay"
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


class SceneOverlay:
    def __init__(self, canvas: tk.Canvas, fonts: theme.Fonts) -> None:
        self._canvas = canvas
        self._fonts = fonts

    def draw(
            self,
            frame_state: FrameState,
            target_state: TargetState,
            *,
            offset: tuple[int, int],
            size: tuple[int, int],
    ) -> None:
        canvas = self._canvas
        canvas.delete(OVERLAY_TAG)
        working_w, working_h = frame_state.geometry.working_size
        scale_x, scale_y = size[0] / working_w, size[1] / working_h
        left, top = offset
        right, bottom = left + size[0], top + size[1]

        def to_canvas(x: float, y: float) -> tuple[float, float]:
            return left + x * scale_x, top + y * scale_y

        target = target_state.target_point

        for box in frame_state.person_boxes or []:
            selected = target_state.mode == "auto" and target is not None and _box_contains(box, target)
            x1, y1 = to_canvas(box[0], box[1])
            x2, y2 = to_canvas(box[2], box[3])
            canvas.create_rectangle(
                x1, y1, x2, y2,
                outline=theme.TARGET if selected else theme.PERSON,
                width=2 if selected else 1,
                tags=OVERLAY_TAG,
            )
            if selected:
                self._tag(x1, y1, "Цель", theme.TARGET)

        for box in frame_state.tv_boxes:
            x1, y1 = to_canvas(box[0], box[1])
            x2, y2 = to_canvas(box[2], box[3])
            canvas.create_rectangle(x1, y1, x2, y2, outline=theme.TV, width=1, tags=OVERLAY_TAG)
        # Point marks get a dark halo underneath: the hall is white and beige, and
        # thin light lines alone vanish against it.
        if frame_state.scene_center is not None:
            cx, cy = to_canvas(*frame_state.scene_center)
            self._cross(cx, cy, 5, HALO, 3)
            self._cross(cx, cy, 5, theme.SCENE_CENTER, 1)

        def pin(point: tuple[float, float]) -> tuple[float, float]:
            # Keep marks visible at the frame edge when the light points outside the view.
            return min(max(point[0], left), right - 1), min(max(point[1], top), bottom - 1)

        aim = light_point_px(frame_state, target_state)
        goal = light_target_px(frame_state, target_state)
        aim_canvas = pin(to_canvas(*aim)) if aim is not None else None
        goal_canvas = pin(to_canvas(*goal)) if goal is not None else None

        # Target: where the light is heading. Hidden when the beam already sits on
        # it, since two stacked rings read as a bullseye.
        if goal_canvas is not None:
            gx, gy = goal_canvas
            on_target = aim_canvas is not None and abs(aim_canvas[0] - gx) + abs(aim_canvas[1] - gy) < 8
            if not on_target:
                if aim_canvas is not None:
                    # Path of the beam while it travels.
                    canvas.create_line(*aim_canvas, gx, gy, fill=HALO, width=3, tags=OVERLAY_TAG)
                    canvas.create_line(*aim_canvas, gx, gy, fill=theme.TARGET, width=1, dash=(4, 4), tags=OVERLAY_TAG)
                self._ring(gx, gy, 8, theme.TARGET, 1)
                self._dot(gx, gy, 2, theme.TARGET)

        # Beam: where the fixture points right now.
        if aim_canvas is not None:
            ax, ay = aim_canvas
            self._ring(ax, ay, 12, theme.AIM, 2)
            self._dot(ax, ay, 2, theme.AIM)

        self._legend(left, bottom + 12)

    def _ring(self, x: float, y: float, radius: float, color: str, width: int) -> None:
        r = radius
        self._canvas.create_oval(x - r, y - r, x + r, y + r, outline=HALO, width=width + 2, tags=OVERLAY_TAG)
        self._canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, width=width, tags=OVERLAY_TAG)

    def _dot(self, x: float, y: float, radius: float, color: str) -> None:
        r = radius
        self._canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=HALO, width=1, tags=OVERLAY_TAG)

    def _legend(self, x: float, y: float) -> None:
        canvas = self._canvas
        for kind, color, text in (
                ("aim", theme.AIM, "Луч — куда светит прибор"),
                ("ring", theme.TARGET, "Цель — куда движется свет"),
                ("box", theme.TV, "Экраны"),
                ("box", theme.PERSON, "Люди"),
                ("cross", theme.SCENE_CENTER, "Центр сцены"),
        ):
            cy = y + 8
            if kind == "aim":
                canvas.create_oval(x, cy - 6, x + 12, cy + 6, outline=color, width=2, tags=OVERLAY_TAG)
            elif kind == "ring":
                canvas.create_oval(x + 1, cy - 5, x + 11, cy + 5, outline=color, width=1, tags=OVERLAY_TAG)
            elif kind == "box":
                canvas.create_rectangle(x, cy - 5, x + 12, cy + 5, outline=color, width=1, tags=OVERLAY_TAG)
            else:
                canvas.create_line(x + 1, cy, x + 12, cy, fill=color, width=1, tags=OVERLAY_TAG)
                canvas.create_line(x + 6, cy - 5, x + 6, cy + 6, fill=color, width=1, tags=OVERLAY_TAG)
            label = canvas.create_text(
                x + 20, cy, text=text, anchor="w", fill=theme.TEXT_3, font=self._fonts.caption, tags=OVERLAY_TAG
            )
            x = canvas.bbox(label)[2] + 24

    def _cross(self, x: float, y: float, half: float, color: str, width: int) -> None:
        self._canvas.create_line(x - half, y, x + half + 1, y, fill=color, width=width, tags=OVERLAY_TAG)
        self._canvas.create_line(x, y - half, x, y + half + 1, fill=color, width=width, tags=OVERLAY_TAG)

    def _tag(self, x: float, y: float, text: str, color: str) -> None:
        """Quiet text label above a box's top-left corner, on a dark chip for legibility."""
        label = self._canvas.create_text(
            x + 4, y - 4, text=text, anchor="sw", fill=color, font=self._fonts.overlay, tags=OVERLAY_TAG
        )
        x1, y1, x2, y2 = self._canvas.bbox(label)
        chip = self._canvas.create_rectangle(
            x1 - 4, y1, x2 + 4, y2, fill=theme.BG, outline="", tags=OVERLAY_TAG
        )
        self._canvas.tag_lower(chip, label)
