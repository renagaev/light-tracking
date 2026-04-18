from __future__ import annotations

import time
import tkinter as tk
from dataclasses import replace
from tkinter import ttk

from PIL import Image, ImageTk

from core.models import FrameState, TargetState
from ui.overlays import draw_overlays


def canvas_to_working_point(
    canvas_point: tuple[int, int],
    canvas_size: tuple[int, int],
    working_size: tuple[int, int],
) -> tuple[int, int]:
    canvas_x, canvas_y = canvas_point
    canvas_width, canvas_height = canvas_size
    working_width, working_height = working_size

    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Canvas size must be positive")

    mapped_x = int(round(canvas_x * working_width / canvas_width))
    mapped_y = int(round(canvas_y * working_height / canvas_height))
    mapped_x = max(0, min(working_width - 1, mapped_x))
    mapped_y = max(0, min(working_height - 1, mapped_y))
    return mapped_x, mapped_y


class TkTrackingApp:
    def __init__(
        self,
        *,
        video_source,
        tracking_engine,
        calibration_controller,
        light_controller,
        title: str = "Light Tracking Calibration",
    ) -> None:
        self.video_source = video_source
        self.tracking_engine = tracking_engine
        self.calibration_controller = calibration_controller
        self.light_controller = light_controller

        self.root = tk.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.mode_var = tk.StringVar(value="auto")
        self.status_var = tk.StringVar(value="Starting camera...")
        self.pan_var = tk.StringVar(value="pan: --")

        controls = ttk.Frame(self.root, padding=12)
        controls.pack(fill=tk.X)

        ttk.Radiobutton(controls, text="Auto", value="auto", variable=self.mode_var, command=self._sync_mode).pack(
            side=tk.LEFT
        )
        ttk.Radiobutton(
            controls,
            text="Calibrate",
            value="calibrate",
            variable=self.mode_var,
            command=self._sync_mode,
        ).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(controls, textvariable=self.status_var).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Label(controls, textvariable=self.pan_var).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self.root, width=640, height=240, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self._frame_index = 0
        self._last_tick = time.perf_counter()
        self._latest_frame_state: FrameState | None = None
        self._latest_target_state = TargetState(
            mode="auto",
            target_point=None,
            scene_offset_norm=None,
            pan_raw=None,
            pan_smoothed=None,
            status_text="Starting...",
            interactive=False,
        )
        self._photo_image: ImageTk.PhotoImage | None = None
        self._closed = False

    def run(self) -> None:
        self._sync_mode()
        self._schedule_next_frame()
        self.root.mainloop()

    def _sync_mode(self) -> None:
        self.calibration_controller.set_mode(self.mode_var.get())

    def _schedule_next_frame(self) -> None:
        if not self._closed:
            self.root.after(15, self._update_frame)

    def _update_frame(self) -> None:
        try:
            frame = self.video_source.read()
        except RuntimeError as error:
            self.status_var.set(str(error))
            return

        now = time.perf_counter()
        fps = 1.0 / max(now - self._last_tick, 1e-6)
        self._last_tick = now
        self._frame_index += 1

        frame_state = self.tracking_engine.process(frame, fps=fps, frame_index=self._frame_index)
        self._latest_frame_state = frame_state
        self._sync_mode()

        target_state = self.calibration_controller.build_target_state(frame_state)
        if target_state.pan_smoothed is not None:
            try:
                self.light_controller.send_pan(target_state.pan_smoothed)
            except Exception as error:  # noqa: BLE001
                target_state = replace(target_state, osc_error=str(error))

        self._latest_target_state = target_state
        self.status_var.set(target_state.osc_error or target_state.status_text)
        if target_state.pan_smoothed is None:
            self.pan_var.set("pan: --")
        else:
            self.pan_var.set(f"pan: {target_state.pan_smoothed:.1f}")

        working_image = self._working_view(frame_state)
        overlay_frame = replace(frame_state, display_bgr=working_image)
        rendered = draw_overlays(working_image, overlay_frame, target_state)
        self._render_image(rendered)
        self._schedule_next_frame()

    def _working_view(self, frame_state: FrameState):
        working_height = frame_state.geometry.working_size[1]
        return frame_state.display_bgr[-working_height:, :].copy()

    def _render_image(self, image_bgr) -> None:
        image_rgb = image_bgr[:, :, ::-1]
        image = Image.fromarray(image_rgb)
        self._photo_image = ImageTk.PhotoImage(image=image)
        self.canvas.config(width=image.width, height=image.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self._photo_image, anchor=tk.NW)

    def _on_canvas_click(self, event) -> None:
        if self._latest_frame_state is None or not self._latest_target_state.interactive:
            return

        canvas_size = (max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1))
        working_point = canvas_to_working_point(
            canvas_point=(event.x, event.y),
            canvas_size=canvas_size,
            working_size=self._latest_frame_state.geometry.working_size,
        )
        self.calibration_controller.set_manual_target(working_point)

    def _on_close(self) -> None:
        self._closed = True
        self.video_source.release()
        self.root.destroy()
