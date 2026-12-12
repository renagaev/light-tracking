from __future__ import annotations

import os
import signal
import sys
import time
import tkinter as tk
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from core.beam_motion import BeamMotion, apply_beam
from core.light_translation import translate_point_to_pan_tilt
from core.models import FrameState, TargetState
from ui import theme
from ui.overlays import LEGEND_HEIGHT, SceneOverlay
from ui.widgets import Card, InfoRow, PillButton, StatusDot, keycap, set_label

# UI poll interval. Detection runs on FrameWorker's thread; the UI only picks up
# the latest result, so this only bounds preview/OSC latency.
UI_TICK_MS = 15
SIDEBAR_WIDTH = 232
TOPBAR_HEIGHT = 56
PAGE_PAD = 16
CARD_GAP = 8
CARD_PAD = 12
FRAME_TAG = "frame"


def ensure_tcl_tk_library() -> None:
    """Point Tcl/Tk at the base interpreter's scripts when running from a venv.

    Some uv (python-build-standalone) builds, e.g. 3.12.8, look for init.tcl
    relative to the venv and fail with "Can't find a usable init.tcl". Tk reads
    TCL_LIBRARY/TK_LIBRARY when the root window is created, so set them first.
    """
    lib = Path(sys.base_prefix) / "lib"
    for env_var, pattern, marker in (("TCL_LIBRARY", "tcl8.*", "init.tcl"), ("TK_LIBRARY", "tk8.*", "tk.tcl")):
        if os.environ.get(env_var):
            continue
        for candidate in sorted(lib.glob(pattern), reverse=True):
            if (candidate / marker).is_file():
                os.environ[env_var] = str(candidate)
                break


_ppm_supported = True


def bgr_to_photo_image(image_bgr: np.ndarray) -> tk.PhotoImage:
    """Convert a BGR frame to a Tk image without Pillow.

    PIL.ImageTk breaks on Python builds with statically linked Tk (uv /
    python-build-standalone: "invalid command name PyImagingPhoto"). Raw binary
    PPM is the cheapest format Tk 8.6 reads from memory; PNG is the fallback if
    this Tk rejects in-memory PPM.
    """
    global _ppm_supported
    height, width = image_bgr.shape[:2]
    if _ppm_supported:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        try:
            return tk.PhotoImage(data=b"P6 %d %d 255\n" % (width, height) + rgb.tobytes(), format="PPM")
        except tk.TclError:
            _ppm_supported = False
    ok, png = cv2.imencode(".png", image_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Could not encode preview frame")
    return tk.PhotoImage(data=png.tobytes(), format="PNG")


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


@dataclass(frozen=True, slots=True)
class StatusView:
    title: str
    detail: str
    color: str


def describe_status(
        frame_state: FrameState | None,
        target_state: TargetState,
        error: str | None,
) -> StatusView:
    """Turn engine/calibration state into the headline shown in the sidebar.

    Colour means something only for "all good" (green) and "needs attention"
    (red); normal transitions stay neutral.
    """
    if error:
        return StatusView("Ошибка видео", error, theme.ERROR)
    if target_state.osc_error:
        return StatusView("Ошибка OSC", target_state.osc_error, theme.ERROR)
    if frame_state is None:
        return StatusView("Запуск", "Ждём первый кадр", theme.TEXT_3)
    if frame_state.scene_center is None:
        return StatusView("Сцена не найдена", "В кадре нет двух экранов", theme.ERROR)
    if target_state.mode == "manual":
        detail = "Свет на выбранной точке" if target_state.target_point else "Кликните по сцене, чтобы навести свет"
        return StatusView("Ручное управление", detail, theme.TEXT)
    if target_state.target_point is not None:
        return StatusView("Слежение", "Свет идёт за выступающим", theme.OK)
    status = target_state.status_text
    if status.startswith("Ожидание"):
        remaining = status.removeprefix("Ожидание").strip().removesuffix("s")
        return StatusView("Человек потерян", f"Через {remaining} с свет уйдёт на кафедру", theme.TEXT_2)
    if status == "На кафедру":
        return StatusView("Свет на кафедре", "Выступающий не найден", theme.TEXT_2)
    return StatusView("Выступающий не найден", "", theme.TEXT_3)


class TkTrackingApp:
    def __init__(
            self,
            *,
            frame_worker,
            video_source,
            calibration_controller,
            light_controller,
            title: str = "Осветитель 3000",
            debug: bool = False,
    ) -> None:
        # Debug: input from a file and no fixture to control.
        self.debug = debug
        self.frame_worker = frame_worker
        self.video_source = video_source
        self.calibration_controller = calibration_controller
        self.light_controller = light_controller

        ensure_tcl_tk_library()
        self.root = tk.Tk()
        icon = tk.PhotoImage(file="icon.png")
        self.root.iconphoto(True, icon)
        self.root.title(f"{title} — debug" if debug else title)
        self.root.configure(bg=theme.BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.fonts = theme.make_fonts(self.root)

        self._mode = "auto"
        self._light_output = False

        self._build_topbar(title)
        body = tk.Frame(self.root, bg=theme.BG)
        body.pack(fill=tk.BOTH, expand=True)
        self._build_sidebar(body)

        self.canvas = tk.Canvas(body, bg=theme.BG, highlightthickness=0, cursor="arrow")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(PAGE_PAD, 0), pady=PAGE_PAD)
        # Press, drag and release all set the target, so it can be dragged around.
        # (Randomly lost clicks on macOS come from Tk 8.6.12 itself: use Tk >= 8.6.13,
        # check with tools/tk_click_test.py.)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_click)
        self.canvas.bind("<B1-Motion>", self._on_canvas_click)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_click)
        self._overlay = SceneOverlay(self.canvas, self.fonts)
        self._placeholder = self.canvas.create_text(
            0, 0, text="Ждём видео", fill=theme.TEXT_3, font=self.fonts.body
        )
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self.root.bind("<Left>", self._on_arrow_key)
        self.root.bind("<Right>", self._on_arrow_key)
        self.root.bind("<Up>", self._on_arrow_key)
        self.root.bind("<Down>", self._on_arrow_key)
        self.root.bind("<space>", self._on_space)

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
        self._photo_image: tk.PhotoImage | None = None
        self._frame_item: int | None = None
        self._frame_key: tuple | None = None
        self._overlay_key: tuple | None = None
        self._preview_layout = PreviewLayout(offset=(0, 0), size=(640, 240))
        self._beam = BeamMotion()
        self._window_fitted = False
        self._closed = False
        self._set_initial_geometry()
        self._refresh_controls()

    # ---- layout -----------------------------------------------------------------

    def _build_topbar(self, title: str) -> None:
        bar = tk.Frame(self.root, bg=theme.SURFACE, height=TOPBAR_HEIGHT)
        bar.pack(fill=tk.X)
        bar.pack_propagate(False)
        tk.Frame(self.root, bg=theme.HAIRLINE, height=1).pack(fill=tk.X)

        tk.Label(bar, text=title, font=self.fonts.title, bg=theme.SURFACE, fg=theme.TEXT).pack(
            side=tk.LEFT, padx=(PAGE_PAD, 24)
        )

        segment = tk.Frame(bar, bg=theme.SURFACE_2, padx=4, pady=4)
        segment.pack(side=tk.LEFT)
        self._auto_button = PillButton(
            segment, "Авто", lambda: self._set_mode("auto"), font=self.fonts.body, bg=theme.SURFACE_2
        )
        self._auto_button.pack(side=tk.LEFT)
        self._manual_button = PillButton(
            segment, "Вручную", lambda: self._set_mode("manual"), font=self.fonts.body, bg=theme.SURFACE_2
        )
        self._manual_button.pack(side=tk.LEFT, padx=(4, 0))

        if self.debug:
            # No fixture in debug: a status line, not a disabled-looking button.
            tk.Label(
                bar, text="Отладка · видео из файла, прибор не подключён",
                font=self.fonts.small, bg=theme.SURFACE, fg=theme.TEXT_3,
            ).pack(side=tk.LEFT, padx=(16, 0))
            self._output_button = None
        else:
            # The fixture toggle is the one warm control: lit = commands go to the light.
            self._output_button = PillButton(
                bar,
                "",
                self._toggle_light_output,
                font=self.fonts.body,
                active_bg=theme.TUNGSTEN,
                active_fg=theme.ON_TUNGSTEN,
            )
            self._output_button.pack(side=tk.LEFT, padx=(16, 0))

        self._fps_label = tk.Label(bar, text="— fps", font=self.fonts.mono_small, bg=theme.SURFACE, fg=theme.TEXT_3)
        self._fps_label.pack(side=tk.RIGHT, padx=PAGE_PAD)

    def _build_sidebar(self, parent: tk.Misc) -> None:
        sidebar = tk.Frame(parent, bg=theme.BG, width=SIDEBAR_WIDTH)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y, padx=PAGE_PAD, pady=PAGE_PAD)
        sidebar.pack_propagate(False)
        self._sidebar = sidebar
        wrap = SIDEBAR_WIDTH - 2 * CARD_PAD - 2

        status_card = Card(sidebar, "Состояние", fonts=self.fonts)
        status_card.pack(fill=tk.X)
        headline = tk.Frame(status_card.body, bg=theme.SURFACE)
        headline.pack(fill=tk.X)
        self._status_dot = StatusDot(headline, bg=theme.SURFACE)
        self._status_dot.pack(side=tk.LEFT, padx=(0, 8))
        self._status_title = tk.Label(
            headline, text="Запуск", font=self.fonts.status, bg=theme.SURFACE, fg=theme.TEXT,
            anchor="w", justify=tk.LEFT, wraplength=wrap - 16,
        )
        self._status_title.pack(side=tk.LEFT, fill=tk.X)
        self._status_detail = tk.Label(
            status_card.body, text="", font=self.fonts.small, bg=theme.SURFACE, fg=theme.TEXT_2,
            anchor="w", justify=tk.LEFT, wraplength=wrap,
        )
        self._status_detail.pack(fill=tk.X, pady=(4, 0))

        fixture_card = Card(sidebar, "Прибор", fonts=self.fonts)
        fixture_card.pack(fill=tk.X, pady=(CARD_GAP, 0))
        values = tk.Frame(fixture_card.body, bg=theme.SURFACE)
        values.pack(fill=tk.X)
        self._pan_value = self._value_column(values, "Pan")
        self._tilt_value = self._value_column(values, "Tilt")
        self._output_hint = tk.Label(
            fixture_card.body, text="", font=self.fonts.small, bg=theme.SURFACE, fg=theme.TEXT_2,
            anchor="w", justify=tk.LEFT, wraplength=wrap,
        )
        self._output_hint.pack(fill=tk.X, pady=(4, 0))
        self._motion_hint = tk.Label(
            fixture_card.body, text="", font=self.fonts.small, bg=theme.SURFACE, fg=theme.TEXT_3,
            anchor="w", justify=tk.LEFT, wraplength=wrap,
        )
        self._motion_hint.pack(fill=tk.X, pady=(4, 0), before=self._output_hint)

        scene_card = Card(sidebar, "Сцена", fonts=self.fonts)
        scene_card.pack(fill=tk.X, pady=(CARD_GAP, 0))
        self._screens_row = InfoRow(scene_card.body, "Экраны", fonts=self.fonts)
        self._screens_row.pack(fill=tk.X)
        self._people_row = InfoRow(scene_card.body, "Люди в кадре", fonts=self.fonts)
        self._people_row.pack(fill=tk.X, pady=(4, 0))
        self._offset_row = InfoRow(scene_card.body, "Смещение", fonts=self.fonts)
        self._offset_row.pack(fill=tk.X, pady=(4, 0))

        # Hints sit right under the cards, so the panel is one compact block.
        hints = tk.Frame(sidebar, bg=theme.BG)
        hints.pack(fill=tk.X, pady=(CARD_GAP, 0))
        for keys, text in ((("Пробел",), "ручное управление"), (("Клик", "←→↑↓"), "навести свет")):
            row = tk.Frame(hints, bg=theme.BG)
            row.pack(fill=tk.X, pady=(4, 0))
            for key in keys:
                keycap(row, key, fonts=self.fonts).pack(side=tk.LEFT, padx=(0, 4))
            tk.Label(row, text=text, font=self.fonts.small, bg=theme.BG, fg=theme.TEXT_3).pack(
                side=tk.LEFT, padx=(4, 0)
            )

    def _value_column(self, parent: tk.Misc, caption: str) -> tk.Label:
        column = tk.Frame(parent, bg=theme.SURFACE)
        column.pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Label(column, text=caption, font=self.fonts.caption, bg=theme.SURFACE, fg=theme.TEXT_3, anchor="w").pack(
            fill=tk.X
        )
        value = tk.Label(column, text="—", font=self.fonts.value, bg=theme.SURFACE, fg=theme.TEXT_2, anchor="w")
        value.pack(fill=tk.X)
        return value

    def _set_initial_geometry(self) -> None:
        # Size the window so the 8:3 video plus its legend row fill the main column.
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(1600, int(screen_w * 0.9))
        video_w = width - SIDEBAR_WIDTH - 3 * PAGE_PAD
        video_h = int(video_w * 3 / 8) + LEGEND_HEIGHT
        height = min(int(screen_h * 0.85), max(560, video_h + TOPBAR_HEIGHT + 1 + 2 * PAGE_PAD))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(960, 520)

    # ---- controls ---------------------------------------------------------------

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self._sync_mode()
        self._refresh_controls()

    def _toggle_light_output(self) -> None:
        self._light_output = not self._light_output
        self._refresh_controls()

    def _refresh_controls(self) -> None:
        self._auto_button.set_active(self._mode == "auto")
        self._manual_button.set_active(self._mode == "manual")
        self.canvas.configure(cursor="crosshair" if self._mode == "manual" else "arrow")
        if self._output_button is None:
            set_label(self._output_hint, "Команды не отправляются", theme.TEXT_3)
        elif self._light_output:
            self._output_button.configure(text="Прибор управляется")
            self._output_button.set_active(True)
            set_label(self._output_hint, "Команды уходят на прибор", theme.TUNGSTEN)
        else:
            self._output_button.configure(text="Управлять прибором")
            self._output_button.set_active(False)
            set_label(self._output_hint, "Управление выключено", theme.TEXT_3)

    # ---- main loop --------------------------------------------------------------

    def run(self) -> None:
        self._sync_mode()
        self.frame_worker.start()
        self._schedule_next_frame()
        # Ctrl+C: close like the window button, so the worker thread is stopped
        # before the interpreter exits (otherwise OpenVINO can segfault on teardown).
        signal.signal(signal.SIGINT, lambda *_: self.root.after_idle(self._on_close))
        self._bring_to_front()
        self.root.mainloop()

    def _bring_to_front(self) -> None:
        # A Tk app started from a terminal on macOS may stay behind other windows
        # or not be activated at all; raise it once, then drop "always on top".
        self.root.deiconify()
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(500, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()

    def _sync_mode(self) -> None:
        self.calibration_controller.set_mode(self._mode)

    def _schedule_next_frame(self) -> None:
        if not self._closed:
            self.root.after(UI_TICK_MS, self._update_frame)

    def _update_frame(self) -> None:
        try:
            self._tick()
        finally:
            # Always reschedule: a transient camera/detection error must not freeze the UI loop.
            self._schedule_next_frame()

    def _tick(self) -> None:
        sequence, frame_state, error, detection_fps = self.frame_worker.latest()
        set_label(self._fps_label, f"{detection_fps:.0f} fps" if frame_state is not None else "— fps")
        if frame_state is None:
            self._update_status(describe_status(None, self._latest_target_state, error))
            return

        # Calibration runs every tick (not only on new detections) so time-based
        # behaviour such as the smooth move to the podium stays smooth.
        self._latest_frame_state = frame_state
        self._sync_mode()
        target_state = self.calibration_controller.build_target_state(frame_state)
        # The fixture follows the beam, which glides toward the target instead of jumping.
        beam = self._beam.update(target_state.scene_offset_norm, time.perf_counter())
        target_state = apply_beam(target_state, beam, translate_point_to_pan_tilt)
        target_state = maybe_send_pan(
            self.light_controller,
            target_state,
            light_output_enabled=self._light_output and not self.debug,
        )
        self._latest_target_state = target_state

        self._update_sidebar(frame_state, target_state, error)
        self._render(sequence, frame_state, target_state)

    def _update_status(self, status: StatusView) -> None:
        self._status_dot.set(status.color)
        set_label(self._status_title, status.title)
        set_label(self._status_detail, status.detail)

    def _update_sidebar(self, frame_state: FrameState, target_state: TargetState, error: str | None) -> None:
        self._update_status(describe_status(frame_state, target_state, error))

        # Figures light up only while they really drive the fixture.
        live = self._light_output and not self.debug
        value_color = theme.TEXT if live else theme.TEXT_2
        if target_state.pan_raw is None:
            set_label(self._pan_value, "—", value_color)
            set_label(self._tilt_value, "—", value_color)
        else:
            set_label(self._pan_value, f"{target_state.pan_raw:.1f}°", value_color)
            set_label(self._tilt_value, f"{target_state.tilt_raw:.1f}°", value_color)

        # Where the beam is heading, while it is still on the way.
        if self._beam.is_moving(target_state.scene_offset_norm) and target_state.target_pan_raw is not None:
            set_label(
                self._motion_hint,
                f"Движется к {target_state.target_pan_raw:.1f}°, {target_state.target_tilt_raw:.1f}°",
                theme.TEXT_2,
            )
        elif target_state.pan_raw is not None:
            set_label(self._motion_hint, "Свет на цели", theme.TEXT_3)
        else:
            set_label(self._motion_hint, "", theme.TEXT_3)

        screens = len(frame_state.tv_boxes)
        self._screens_row.set(f"{screens} из 2", theme.TEXT if screens == 2 else theme.ERROR)
        self._people_row.set(str(len(frame_state.person_boxes or [])))
        if target_state.scene_offset_norm is None:
            self._offset_row.set("—")
        else:
            offset_x, offset_y = target_state.scene_offset_norm
            self._offset_row.set(f"{offset_x:+.2f}, {offset_y:+.2f}")

    # ---- rendering --------------------------------------------------------------

    def _canvas_size(self) -> tuple[int, int]:
        return max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)

    def _render(self, sequence: int, frame_state: FrameState, target_state: TargetState) -> None:
        canvas_size = self._canvas_size()
        frame_key = (sequence, canvas_size)
        if frame_key != self._frame_key:
            # New detection frame or resized window: re-encode the video image.
            self._frame_key = frame_key
            self._overlay_key = None
            self._render_frame(frame_state, canvas_size)

        # Markers move without a new frame (manual target, podium transition).
        overlay_key = (
            frame_key,
            target_state.mode,
            target_state.target_point,
            target_state.scene_offset_norm,
            target_state.beam_offset_norm,
        )
        if overlay_key != self._overlay_key:
            self._overlay_key = overlay_key
            self._overlay.draw(
                frame_state,
                target_state,
                offset=self._preview_layout.offset,
                size=self._preview_layout.size,
            )

    def _render_frame(self, frame_state: FrameState, canvas_size: tuple[int, int]) -> None:
        working_height = frame_state.geometry.working_size[1]
        image_bgr = frame_state.display_bgr[-working_height:, :]
        image_height, image_width = image_bgr.shape[:2]
        # Leave a row under the video for the legend; anchor the video to the top
        # so spare height collects below, not as bands above and below.
        canvas_w, canvas_h = canvas_size
        layout = fit_preview_to_canvas(
            image_size=(image_width, image_height),
            canvas_size=(canvas_w, max(canvas_h - LEGEND_HEIGHT, 1)),
        )
        self._preview_layout = PreviewLayout(offset=(layout.offset[0], 0), size=layout.size)
        resized = cv2.resize(image_bgr, self._preview_layout.size, interpolation=cv2.INTER_LINEAR)
        self._photo_image = bgr_to_photo_image(resized)
        x, y = self._preview_layout.offset
        if self._frame_item is None:
            self.canvas.delete(self._placeholder)
            self._frame_item = self.canvas.create_image(x, y, image=self._photo_image, anchor=tk.NW, tags=FRAME_TAG)
        else:
            self.canvas.itemconfigure(self._frame_item, image=self._photo_image)
            self.canvas.coords(self._frame_item, x, y)
        self.canvas.tag_lower(FRAME_TAG)
        self._fit_window_height_once(canvas_h)

    def _fit_window_height_once(self, canvas_h: int) -> None:
        """After the first frame, trim spare height under the video so no empty band is left.

        Done once at startup; later the user's own window size is kept.
        """
        # Before the window is mapped the canvas still has Tk's default size, so
        # measuring then gives a wrong (usually zero) spare height.
        if self._window_fitted or not self.root.winfo_ismapped() or self.root.winfo_height() < 400:
            return
        self._window_fitted = True
        # Never cut the sidebar: the main column needs at least its height.
        sidebar_h = sum(child.winfo_reqheight() for child in self._sidebar.winfo_children()) + 2 * CARD_GAP + 8
        needed = max(self._preview_layout.size[1] + LEGEND_HEIGHT, sidebar_h)
        spare = canvas_h - needed
        if spare <= 4:
            return
        width, height = self.root.winfo_width(), self.root.winfo_height()
        self.root.geometry(f"{width}x{max(520, height - spare)}")

    def _on_canvas_resize(self, event) -> None:
        if self._frame_item is None:
            self.canvas.coords(self._placeholder, event.width / 2, event.height / 2)

    # ---- input ------------------------------------------------------------------

    def _on_canvas_click(self, event) -> None:
        # Check the current mode, not the last rendered target state: right after
        # switching to manual that state is still the auto one for up to a tick.
        if self._latest_frame_state is None or self._mode != "manual":
            return

        working_point = canvas_to_working_point(
            canvas_point=(event.x, event.y),
            canvas_size=self._canvas_size(),
            working_size=self._latest_frame_state.geometry.working_size,
            preview_offset=self._preview_layout.offset,
            preview_size=self._preview_layout.size,
        )
        self.calibration_controller.set_manual_target(working_point)

    def _on_arrow_key(self, event) -> None:
        """Move manual target with arrow keys (1% of the working area per press)."""
        if self._latest_frame_state is None or self._mode != "manual":
            return

        working_width, working_height = self._latest_frame_state.geometry.working_size
        current_target = self.calibration_controller.manual_target
        if current_target is None:
            current_target = (working_width // 2, working_height // 2)

        step_x = max(1, working_width // 100)
        step_y = max(1, working_height // 100)
        x, y = current_target
        if event.keysym == "Left":
            x -= step_x
        elif event.keysym == "Right":
            x += step_x
        elif event.keysym == "Up":
            y -= step_y
        elif event.keysym == "Down":
            y += step_y

        x = max(0, min(working_width - 1, x))
        y = max(0, min(working_height - 1, y))
        self.calibration_controller.set_manual_target((x, y))

    def _on_space(self, _event) -> None:
        if self._mode == "auto":
            self._set_mode("manual")

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Stop the worker before releasing the camera it is reading from.
        self.frame_worker.stop()
        self.video_source.release()
        self.root.destroy()
