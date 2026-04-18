from __future__ import annotations

import cv2


class VideoSource:
    def __init__(self, source=1, *, capture=None):
        self._capture = capture or cv2.VideoCapture(source)
        if not self._capture.isOpened():
            raise RuntimeError("Could not open video source")

    def read(self):
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read video frame")
        return frame

    def release(self):
        self._capture.release()
