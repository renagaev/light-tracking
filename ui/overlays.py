"""Scene overlay drawn as vector items on the Tk canvas above the video frame.

Vector items stay sharp at any window size (no text baked into pixels), and
moving a marker does not require re-encoding the frame.
"""
from __future__ import annotations

import tkinter as tk

from core.models import FrameState, TargetState
from ui import theme

OVERLAY_TAG = "overlay"


def light_point_px(frame_state: FrameState, target_state: TargetState) -> tuple[int, int] | None:
    """Working-ROI pixel the fixture is aimed at: inverse of CalibrationController's scene offset.

    Differs from the target marker while the light waits for a lost person or
    moves to the podium.
    """
    if frame_state.scene_center is None or target_state.scene_offset_norm is None:
        return None
    offset_x, offset_y = target_state.scene_offset_norm
    scene_x, scene_y = frame_state.scene_center
    return (
        int(round(scene_x + offset_x * frame_state.tv_width)),
        int(round(scene_y + offset_y * frame_state.tv_height)),
    )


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

        def clamp(x: float, y: float) -> tuple[float, float]:
            return min(max(x, left), right - 1), min(max(y, top), bottom - 1)

        target = target_state.target_point

        # People: thin neutral frames; the tracked one is highlighted.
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
                self._tag(x1, y1, "ЦЕЛЬ", theme.TARGET, "#000000")

        # Screens and the scene centre between them.
        centers = [to_canvas(*point) for point in frame_state.tv_centers]
        for box in frame_state.tv_boxes:
            x1, y1 = to_canvas(box[0], box[1])
            x2, y2 = to_canvas(box[2], box[3])
            canvas.create_rectangle(x1, y1, x2, y2, outline=theme.TV, width=2, tags=OVERLAY_TAG)
            self._tag(x1, y1, "ЭКРАН", theme.TV, "#000000")
        if len(centers) == 2:
            canvas.create_line(*centers[0], *centers[1], fill=theme.TV, width=1, dash=(4, 4), tags=OVERLAY_TAG)
        if frame_state.scene_center is not None:
            cx, cy = to_canvas(*frame_state.scene_center)
            self._cross(cx, cy, 7, theme.SCENE_CENTER, 2)

        # Target chosen by tracking or by the operator.
        if target is not None:
            tx, ty = to_canvas(*target)
            canvas.create_oval(tx - 9, ty - 9, tx + 9, ty + 9, outline=theme.TARGET, width=2, tags=OVERLAY_TAG)
            canvas.create_oval(tx - 3, ty - 3, tx + 3, ty + 3, fill=theme.TARGET, outline="", tags=OVERLAY_TAG)

        # Where the fixture points (pinned to the frame edge when outside).
        aim = light_point_px(frame_state, target_state)
        if aim is not None:
            ax, ay = clamp(*to_canvas(*aim))
            canvas.create_oval(ax - 18, ay - 18, ax + 18, ay + 18, outline=theme.AIM, width=1, tags=OVERLAY_TAG)
            canvas.create_oval(ax - 11, ay - 11, ax + 11, ay + 11, outline=theme.AIM, width=2, tags=OVERLAY_TAG)
            self._cross(ax, ay, 5, theme.AIM, 2)
            canvas.create_text(
                ax + 22, ay - 14, text="ЛУЧ", anchor="w", fill=theme.AIM, font=self._fonts.overlay, tags=OVERLAY_TAG
            )

    def _cross(self, x: float, y: float, half: float, color: str, width: int) -> None:
        self._canvas.create_line(x - half, y, x + half + 1, y, fill=color, width=width, tags=OVERLAY_TAG)
        self._canvas.create_line(x, y - half, x, y + half + 1, fill=color, width=width, tags=OVERLAY_TAG)

    def _tag(self, x: float, y: float, text: str, bg: str, fg: str) -> None:
        """Small filled label sitting on top of a box's top-left corner."""
        label = self._canvas.create_text(
            x + 5, y - 2, text=text, anchor="sw", fill=fg, font=self._fonts.overlay, tags=OVERLAY_TAG
        )
        x1, y1, x2, y2 = self._canvas.bbox(label)
        background = self._canvas.create_rectangle(x1 - 4, y1 - 1, x2 + 4, y2 + 1, fill=bg, outline="", tags=OVERLAY_TAG)
        self._canvas.tag_lower(background, label)
