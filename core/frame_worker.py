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
    resized = cv2.resize(frame[y: y + h, x: x + w], spec.size, interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    header = b"P6 %d %d 255\n" % spec.size
    return DisplayFrame(sequence=sequence, spec=spec, ppm=header + rgb.tobytes(), bgr=resized)


def _ema(previous: float, value: float) -> float:
    """Exponential moving average keeps the displayed FPS readable."""
    return value if previous == 0.0 else previous * 0.9 + value * 0.1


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
        last_tick = time.perf_counter()
        while not self._stop.is_set():
            try:
                frame = self._video_source.read()
            except RuntimeError as error:
                with self._lock:
                    self._capture_error = str(error)
                self._stop.wait(self._retry_delay)
                continue
            now = time.perf_counter()
            fps = 1.0 / max(now - last_tick, 1e-6)
            last_tick = now
            with self._lock:
                spec, sequence = self._display_spec, self._frame_sequence + 1
            # Outside the lock: OpenCV releases the GIL here, so this runs in
            # parallel with the Tk thread.
            display = prepare_display(frame, spec, sequence) if spec is not None else None
            with self._new_frame:
                # OpenCV returns a new array per read, so the UI and detection
                # threads can keep using the previous one safely.
                self._frame = frame
                self._frame_sequence = sequence
                if display is not None:
                    self._display = display
                self._camera_fps = _ema(self._camera_fps, fps)
                self._capture_error = None
                self._new_frame.notify_all()

    def _detect_loop(self) -> None:
        processed = 0
        last_tick = time.perf_counter()
        while not self._stop.is_set():
            with self._new_frame:
                while self._frame_sequence == processed and not self._stop.is_set():
                    self._new_frame.wait(0.5)
                if self._stop.is_set():
                    return
                frame, processed = self._frame, self._frame_sequence

            now = time.perf_counter()
            fps = 1.0 / max(now - last_tick, 1e-6)
            last_tick = now
            try:
                frame_state = self._tracking_engine.process(frame, fps=fps, frame_index=processed)
            except Exception as error:  # noqa: BLE001 - keep the worker alive, surface error in UI
                with self._lock:
                    self._detection_error = f"Detection error: {error}"
                self._stop.wait(self._retry_delay)
                continue

            with self._lock:
                self._latest = frame_state
                self._sequence += 1
                self._detection_fps = _ema(self._detection_fps, fps)
                self._detection_error = None
