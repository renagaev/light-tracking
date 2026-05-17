from __future__ import annotations
import platform

import cv2
from cv2_enumerate_cameras import enumerate_cameras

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
    def __init__(self, source=0):
        backend = get_backend()
        cameras = enumerate_cameras(backend)
        camera = [i for i in cameras if "USB" in i.name][0]

        self._capture = cv2.VideoCapture(camera.index, backend)

        # 3. Устанавливаем целевое разрешение
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self._capture.isOpened():
            raise RuntimeError("Could not open video source")

    def read(self):
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read video frame")
        return frame

    def release(self):
        self._capture.release()
