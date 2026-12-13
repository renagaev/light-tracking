from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from core.models import FrameState


@dataclass(frozen=True, slots=True)
class DisplaySpec:
    """Which part of the frame the UI shows and at what size (x, y, w, h -> width, height)."""

    crop: tuple[int, int, int, int]
    size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class DisplayFrame:
    """A frame already cropped, resized and encoded for Tk (binary PPM), plus its BGR pixels."""

    sequence: int
    spec: DisplaySpec
    ppm: bytes
    bgr: np.ndarray


def prepare_display(frame: np.ndarray, spec: DisplaySpec, sequence: int) -> DisplayFrame:
    x, y, w, h = spec.crop
    crop = frame[y: y + h, x: x + w]
    resized = crop if (w, h) == spec.size else cv2.resize(crop, spec.size, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    header = b"P6 %d %d 255\n" % spec.size
    return DisplayFrame(sequence=sequence, spec=spec, ppm=b"".join((header, memoryview(rgb))), bgr=resized)


def _smooth_fps(previous: float, interval: float) -> float:
    """Smooth frame durations before inverting, so bursts do not inflate FPS."""
    period = interval if previous == 0.0 else 0.9 / previous + 0.1 * interval
    return 1.0 / max(period, 1e-6)


class FrameWorker:
    """Camera capture and detection on two background threads.

    * The capture thread reads the camera as fast as it delivers and keeps only
      the newest frame. The UI shows that frame right away, so the video runs at
      camera speed with no inference delay.
    * The detection thread always takes the newest captured frame (skipping any
      it had no time for) and publishes a ``FrameState`` with the boxes.

    The UI thread only polls ``latest_frame()`` and ``latest()``, so neither
    capture nor slow inference blocks Tk.
    """

    def __init__(self, video_source, tracking_engine, *, retry_delay: float = 0.5) -> None:
        self._video_source = video_source
        self._tracking_engine = tracking_engine
        self._retry_delay = retry_delay
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

        # A single replaceable slot for detection. The UI gets the same frame
        # later, together with its preview, so Tk never duplicates in-flight work.
        self._pending: tuple[int, np.ndarray, float] | None = None
        self._frame: np.ndarray | None = None
        self._frame_sequence = 0
        self._camera_fps = 0.0
        self._capture_error: str | None = None
        # Display preparation runs on the capture thread so the Tk thread only
        # hands ready bytes to a PhotoImage.
        self._display_spec: DisplaySpec | None = None
        self._display: DisplayFrame | None = None

        self._latest: FrameState | None = None
        self._sequence = 0
        self._detection_fps = 0.0
        self._detection_error: str | None = None

    def start(self) -> None:
        if self._threads:
            return
        self._threads = [
            threading.Thread(target=self._capture_loop, name="capture", daemon=True),
            threading.Thread(target=self._detect_loop, name="detection", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        with self._new_frame:
            self._new_frame.notify_all()
        for thread in self._threads:
            thread.join(timeout)
        self._threads = []

    def latest_frame(self) -> tuple[int, np.ndarray | None, float]:
        """Return (frame_sequence, newest camera frame, camera_fps)."""
        with self._lock:
            return self._frame_sequence, self._frame, self._camera_fps

    def set_display_spec(self, spec: DisplaySpec | None) -> None:
        with self._lock:
            self._display_spec = spec

    def latest_display(self) -> DisplayFrame | None:
        """Newest frame prepared for the current display spec (may lag a resize by one frame)."""
        with self._lock:
            return self._display

    def latest(self) -> tuple[int, FrameState | None, str | None, float]:
        """Return (detection_sequence, frame_state, error, detection_fps)."""
        with self._lock:
            return self._sequence, self._latest, self._capture_error or self._detection_error, self._detection_fps

    def _capture_loop(self) -> None:
        last_tick = None
        while not self._stop.is_set():
            try:
                frame = self._video_source.read()
            except RuntimeError as error:
                with self._lock:
                    self._capture_error = str(error)
                self._stop.wait(self._retry_delay)
                continue
            now = time.perf_counter()
            interval = now - last_tick if last_tick is not None else None
            last_tick = now
            with self._new_frame:
                spec, sequence = self._display_spec, self._frame_sequence + 1
                self._pending = (sequence, frame, now)
                self._new_frame.notify()
            # Outside the lock: OpenCV releases the GIL here, so this runs in
            # parallel with the Tk thread.
            display = prepare_display(frame, spec, sequence) if spec is not None else None
            with self._lock:
                # OpenCV returns a new array per read, so the UI and detection
                # threads can keep using the previous one safely.
                self._frame = frame
                self._frame_sequence = sequence
                if display is not None:
                    self._display = display
                if interval is not None:
                    self._camera_fps = _smooth_fps(self._camera_fps, interval)
                self._capture_error = None

    def _detect_loop(self) -> None:
        last_tick = None
        while not self._stop.is_set():
            with self._new_frame:
                while self._pending is None and not self._stop.is_set():
                    self._new_frame.wait(0.5)
                if self._stop.is_set():
                    return
                processed, frame, captured_at = self._pending
                self._pending = None

            now = time.perf_counter()
            interval = now - last_tick if last_tick is not None else None
            last_tick = now
            try:
                fps = 1.0 / max(interval, 1e-6) if interval is not None else 0.0
                frame_state = self._tracking_engine.process(frame, fps=fps, frame_index=processed)
            except Exception as error:  # noqa: BLE001 - keep the worker alive, surface error in UI
                with self._lock:
                    self._detection_error = f"Detection error: {error}"
                self._stop.wait(self._retry_delay)
                continue

            frame_state.captured_at = captured_at
            frame_state.detection_started_at = now
            frame_state.detected_at = time.perf_counter()
            with self._lock:
                self._latest = frame_state
                self._sequence += 1
                if interval is not None:
                    self._detection_fps = _smooth_fps(self._detection_fps, interval)
                self._detection_error = None
