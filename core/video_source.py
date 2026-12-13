from __future__ import annotations
import platform
import time
from pathlib import Path

import cv2

def get_backend():
    system = platform.system()

    if system == "Windows":
        return cv2.CAP_DSHOW
    elif system == "Darwin":  # macOS
        return cv2.CAP_AVFOUNDATION
    elif system == "Linux":
        return cv2.CAP_V4L2
    else:
        return cv2.CAP_ANY

class VideoSource:
    def __init__(self, source=0, *, fps: int | None = None):
        # Imported here so debug mode (FileVideoSource) works without camera libraries.
        from cv2_enumerate_cameras import enumerate_cameras

        backend = get_backend()
        cameras = enumerate_cameras(backend)
        camera = [i for i in cameras if "USB" in i.name][0]

        self._capture = cv2.VideoCapture(camera.index, backend)

        # 3. Устанавливаем целевое разрешение
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self._capture.isOpened():
            raise RuntimeError("Could not open video source")
        if fps is not None and not self._capture.set(cv2.CAP_PROP_FPS, fps):
            print(f"camera: request for {fps} fps rejected, using device setting")
        width = self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        reported = self._capture.get(cv2.CAP_PROP_FPS)
        print(f"camera: {width:.0f}x{height:.0f}, reported {reported:g} fps")

    def read(self):
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read video frame")
        return frame

    def release(self):
        self._capture.release()


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class FileVideoSource:
    """Debug input: a still image or a looping video file instead of the camera.

    The file must look like the camera frame (scene in the lower-right quarter).
    Frames are paced to ``fps`` so a still image does not spin the CPU.
    """

    def __init__(self, path: str, *, fps: float = 30.0):
        self._path = Path(path)
        self._interval = 1.0 / fps
        self._next_at = 0.0
        self._image = None
        self._capture = None
        if self._path.suffix.lower() in IMAGE_SUFFIXES:
            self._image = cv2.imread(str(self._path), cv2.IMREAD_COLOR)
            if self._image is None:
                raise RuntimeError(f"Could not read image {self._path}")
        else:
            self._capture = cv2.VideoCapture(str(self._path))
            if not self._capture.isOpened():
                raise RuntimeError(f"Could not open video {self._path}")

    def read(self):
        delay = self._next_at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self._next_at = time.perf_counter() + self._interval

        if self._image is not None:
            return self._image.copy()
        ok, frame = self._capture.read()
        if not ok or frame is None:
            # Loop the video.
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"Could not read video frame from {self._path}")
        return frame

    def release(self):
        if self._capture is not None:
            self._capture.release()
