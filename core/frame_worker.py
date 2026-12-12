from __future__ import annotations

import threading
import time

from core.models import FrameState


class FrameWorker:
    """Reads camera frames and runs detection on a background thread.

    The UI thread only polls ``latest()``, so slow inference never blocks Tk.
    Each loop iteration reads the newest camera frame, so detection rate adapts
    to what the CPU can sustain instead of queuing stale frames.
    """

    def __init__(self, video_source, tracking_engine, *, retry_delay: float = 0.5) -> None:
        self._video_source = video_source
        self._tracking_engine = tracking_engine
        self._retry_delay = retry_delay
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FrameState | None = None
        self._sequence = 0
        self._error: str | None = None
        self._fps = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="frame-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None

    def latest(self) -> tuple[int, FrameState | None, str | None, float]:
        """Return (sequence, frame_state, error, detection_fps)."""
        with self._lock:
            return self._sequence, self._latest, self._error, self._fps

    def _run(self) -> None:
        frame_index = 0
        last_tick = time.perf_counter()
        while not self._stop.is_set():
            try:
                frame = self._video_source.read()
            except RuntimeError as error:
                with self._lock:
                    self._error = str(error)
                self._stop.wait(self._retry_delay)
                continue

            now = time.perf_counter()
            fps = 1.0 / max(now - last_tick, 1e-6)
            last_tick = now
            frame_index += 1

            try:
                frame_state = self._tracking_engine.process(frame, fps=fps, frame_index=frame_index)
            except Exception as error:  # noqa: BLE001 - keep the worker alive, surface error in UI
                with self._lock:
                    self._error = f"Detection error: {error}"
                self._stop.wait(self._retry_delay)
                continue

            with self._lock:
                self._latest = frame_state
                self._sequence += 1
                self._error = None
                # Exponential moving average keeps the displayed FPS readable.
                self._fps = fps if self._fps == 0.0 else self._fps * 0.9 + fps * 0.1
