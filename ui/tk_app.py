from __future__ import annotations

import time
import tkinter as tk
from dataclasses import dataclass, replace
from tkinter import ttk

from PIL import Image, ImageTk

from core.models import FrameState, TargetState
from ui.overlays import draw_overlays


@dataclass(frozen=True, slots=True)
class PreviewLayout:
    offset: tuple[int, int]
    size: tuple[int, int]


def fit_preview_to_canvas(image_size: tuple[int, int], canvas_size: tuple[int, int]) -> PreviewLayout:
    image_width, image_height = image_size
    canvas_width, canvas_height = canvas_size

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image size must be positive")
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Canvas size must be positive")

    scale = min(canvas_width / image_width, canvas_height / image_height)
    fitted_width = max(1, int(round(image_width * scale)))
    fitted_height = max(1, int(round(image_height * scale)))
    offset_x = max(0, (canvas_width - fitted_width) // 2)
    offset_y = max(0, (canvas_height - fitted_height) // 2)
    return PreviewLayout(offset=(offset_x, offset_y), size=(fitted_width, fitted_height))


def canvas_to_working_point(
        canvas_point: tuple[int, int],
        canvas_size: tuple[int, int],
        working_size: tuple[int, int],
        *,
        preview_offset: tuple[int, int] = (0, 0),
        preview_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    canvas_x, canvas_y = canvas_point
    working_width, working_height = working_size
    preview_width, preview_height = preview_size or canvas_size
    preview_x, preview_y = preview_offset

    if preview_width <= 0 or preview_height <= 0:
        raise ValueError("Preview size must be positive")

    local_x = canvas_x - preview_x
    local_y = canvas_y - preview_y
    local_x = max(0, min(preview_width - 1, local_x))
    local_y = max(0, min(preview_height - 1, local_y))

    mapped_x = int(round(local_x * working_width / preview_width))
    mapped_y = int(round(local_y * working_height / preview_height))
    mapped_x = max(0, min(working_width - 1, mapped_x))
    mapped_y = max(0, min(working_height - 1, mapped_y))
    return mapped_x, mapped_y


def maybe_send_pan(light_controller, target_state: TargetState, *, light_output_enabled: bool) -> TargetState:
    if target_state.pan_raw is None or not light_output_enabled:
        return target_state

    try:
        light_controller.send_pan(target_state.pan_raw)
        light_controller.send_tilt(target_state.tilt_raw)
    except Exception as error:  # noqa: BLE001
        return replace(target_state, osc_error=str(error))
    return target_state


def build_status_text(target_state: TargetState, *, light_output_enabled: bool) -> str:
    if target_state.osc_error:
        return target_state.osc_error
    if light_output_enabled:
        return target_state.status_text
    return f"{target_state.status_text} | не управляем"


class TkTrackingApp:
    def __init__(
            self,
            *,
            video_source,
            tracking_engine,
            calibration_controller,
            light_controller,
            title: str = "Осветитель 3000",
    ) -> None:
        self.video_source = video_source
        self.tracking_engine = tracking_engine
        self.calibration_controller = calibration_controller
        self.light_controller = light_controller

        self.root = tk.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.mode_var = tk.StringVar(value="auto")
        self.light_output_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Starting camera...")
        self.light_var = tk.StringVar(value="pan: --, tilt: --")

        controls = ttk.Frame(self.root, padding=12)
        controls.pack(fill=tk.X)

        ttk.Radiobutton(controls, text="Авто", value="auto", variable=self.mode_var, command=self._sync_mode).pack(
            side=tk.LEFT
        )
        ttk.Radiobutton(
            controls,
            text="Вручную",
            value="manual",
            variable=self.mode_var,
            command=self._sync_mode,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Checkbutton(controls, text="Управлять", variable=self.light_output_var).pack(side=tk.LEFT, padx=(16, 0))

        ttk.Label(controls, textvariable=self.status_var).pack(side=tk.LEFT, padx=(16, 0))
        ttk.Label(controls, textvariable=self.light_var).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self.root, width=640, height=240, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Bind arrow keys
        self.root.bind("<Left>", self._on_arrow_key)
        self.root.bind("<Right>", self._on_arrow_key)
        self.root.bind("<Up>", self._on_arrow_key)
        self.root.bind("<Down>", self._on_arrow_key)
        self.root.bind("<space>", self._on_space)

        self._frame_index = 0
        self._last_tick = time.perf_counter()
        self._latest_frame_state: FrameState | None = None
        self._latest_target_state = TargetState(
            mode="auto",
            target_point=None,
            scene_offset_norm=None,
            pan_raw=None,
            tilt_raw=None,
            status_text="Starting...",
            interactive=False,
        )
        self._photo_image: ImageTk.PhotoImage | None = None
        self._preview_layout = PreviewLayout(offset=(0, 0), size=(640, 240))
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
        target_state = maybe_send_pan(
            self.light_controller,
            target_state,
            light_output_enabled=self.light_output_var.get(),
        )

        self._latest_target_state = target_state
        self.status_var.set(build_status_text(target_state, light_output_enabled=self.light_output_var.get()))
        if target_state.pan_raw is None:
            self.light_var.set("pan: --, tilt: --")
        else:
            self.light_var.set(f"pan: {target_state.pan_raw:.1f}, tilt: {target_state.tilt_raw:.1f}")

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
        canvas_size = (max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1))
        self._preview_layout = fit_preview_to_canvas(
            image_size=(image.width, image.height),
            canvas_size=canvas_size,
        )
        resampling = getattr(Image, "Resampling", Image)
        resized = image.resize(self._preview_layout.size, resampling.BILINEAR)
        self._photo_image = ImageTk.PhotoImage(image=resized)
        self.canvas.delete("all")
        self.canvas.create_image(
            self._preview_layout.offset[0],
            self._preview_layout.offset[1],
            image=self._photo_image,
            anchor=tk.NW,
        )

    def _on_canvas_click(self, event) -> None:
        if self._latest_frame_state is None or not self._latest_target_state.interactive:
            return

        canvas_size = (max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1))
        working_point = canvas_to_working_point(
            canvas_point=(event.x, event.y),
            canvas_size=canvas_size,
            working_size=self._latest_frame_state.geometry.working_size,
            preview_offset=self._preview_layout.offset,
            preview_size=self._preview_layout.size,
        )
        self.calibration_controller.set_manual_target(working_point)

    def _on_arrow_key(self, event) -> None:
        """Move manual target with arrow keys."""
        if self._latest_frame_state is None or not self._latest_target_state.interactive:
            return

        # Get current manual target or use center of working area
        current_target = self.calibration_controller.manual_target
        if current_target is None:
            working_width, working_height = self._latest_frame_state.geometry.working_size
            current_target = (working_width // 2, working_height // 2)

        # Calculate step size (1% of working area dimensions)
        working_width, working_height = self._latest_frame_state.geometry.working_size
        step_x = max(1, working_width // 100)
        step_y = max(1, working_height // 100)

        # Apply movement based on key
        x, y = current_target
        if event.keysym == "Left":
            x -= step_x
        elif event.keysym == "Right":
            x += step_x
        elif event.keysym == "Up":
            y -= step_y
        elif event.keysym == "Down":
            y += step_y

        # Clamp to working area bounds
        x = max(0, min(working_width - 1, x))
        y = max(0, min(working_height - 1, y))

        self.calibration_controller.set_manual_target((x, y))

    def _on_space(self, event):
        if self.mode_var.get() == "auto":
            self.mode_var.set("manual")
            self._sync_mode()

    def _on_close(self) -> None:
        self._closed = True
        self.video_source.release()
        self.root.destroy()