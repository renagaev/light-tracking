import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import frame_worker
from core.detector import Letterbox, letterbox, postprocess
from core.frame_worker import DisplaySpec, FrameWorker, prepare_display
from core.model_paths import resolve_model_path
from core.tracking_engine import DETECT_CLASSES, DETECT_IMGSZ


def test_mac_prefers_roi_export_but_explicit_model_wins(tmp_path, monkeypatch):
    square = tmp_path / "yolo26s.mlpackage"
    rect = tmp_path / "yolo26s-640x256.mlpackage"
    square.mkdir()
    rect.mkdir()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert resolve_model_path("yolo26s", root=tmp_path) == str(rect)
    assert resolve_model_path(square.name, root=tmp_path) == str(square)
    rect.rmdir()
    assert resolve_model_path("yolo26s", root=tmp_path) == str(square)


def test_rectangular_export_keeps_image_scale():
    image = np.zeros((360, 960, 3), dtype=np.uint8)
    padded, box = letterbox(image, DETECT_IMGSZ)
    assert padded.shape == (256, 640, 3)
    assert box == Letterbox(2 / 3, 0, 8)
    output = np.array([[[0, 8, 640, 248, 0.9, 0]]], dtype=np.float32)
    result = postprocess(output, box, image.shape[:2], classes=DETECT_CLASSES, conf_threshold=0.25)
    np.testing.assert_allclose(result.xyxy, [[0, 0, 960, 360]])


@pytest.mark.parametrize("classes", [DETECT_CLASSES, (), (0,), (62,), (-1, 80)])
def test_raw_filter_matches_full_decode(classes):
    raw = np.zeros((1, 84, 5), np.float32)
    raw[0, :4] = [[40, 40, 60, 80, 90], [10] * 5, [10] * 5, [10] * 5]
    raw[0, 4] = [0.8, 0.9, 0.75, 0.15, 0.1]
    raw[0, 4 + 2, 2] = 0.95  # unrelated class wins over person
    raw[0, 4 + 62, 3] = 0.7

    def decode(selected):
        return postprocess(raw, Letterbox(1, 0, 0), (100, 100), classes=selected, conf_threshold=0.25)

    full = decode(None)
    keep = np.isin(full.class_id, classes)
    filtered = decode(classes)
    for attr in ("xyxy", "class_id", "confidence"):
        np.testing.assert_array_equal(getattr(filtered, attr), getattr(full, attr)[keep])


@pytest.mark.parametrize("size", [(3, 2), (6, 4)])
def test_display_bytes_match_original_ppm(size):
    frame = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    display = prepare_display(frame, DisplaySpec((1, 1, 3, 2), size), 1)
    expected = cv2.resize(frame[1:3, 1:4], size)
    np.testing.assert_array_equal(display.bgr, expected)
    assert display.ppm == b"P6 %d %d 255\n" % size + expected[:, :, ::-1].tobytes()


def test_detector_starts_before_preview_and_skips_superseded_frames(monkeypatch):
    preview_started = threading.Event()
    detecting = threading.Event()
    release_preview = threading.Event()
    release_detector = threading.Event()
    all_captured = threading.Event()
    processed = []
    done = threading.Event()
    frames = iter(np.full((2, 2, 3), i, np.uint8) for i in range(1, 4))

    def read():
        frame = next(frames, None)
        if frame is None:
            all_captured.set()
            raise RuntimeError("end")
        return frame

    def preview(frame, spec, sequence):
        if sequence == 1:
            preview_started.set()
            release_preview.wait(5)
        return prepare_display(frame, spec, sequence)

    def process(frame, *, fps, frame_index):
        processed.append((frame_index, int(frame[0, 0, 0])))
        if frame_index == 1:
            detecting.set()
            release_detector.wait(5)
        else:
            done.set()
        return SimpleNamespace()

    monkeypatch.setattr(frame_worker, "prepare_display", preview)
    worker = FrameWorker(SimpleNamespace(read=read), SimpleNamespace(process=process))
    worker.set_display_spec(DisplaySpec((0, 0, 2, 2), (2, 2)))
    worker.start()
    try:
        assert preview_started.wait(2)
        assert detecting.wait(2)
        assert worker.latest_frame()[0] == 0
        release_preview.set()
        assert all_captured.wait(2)
        assert worker.latest_frame()[0] == worker.latest_display().sequence == 3
        release_detector.set()
        assert done.wait(2)
    finally:
        release_preview.set()
        release_detector.set()
        worker.stop()
    assert processed == [(1, 1), (3, 3)]
    _, state, _, _ = worker.latest()
    assert 0 < state.captured_at <= state.detection_started_at <= state.detected_at


def test_camera_fps_request_is_opt_in(monkeypatch):
    from core.video_source import VideoSource

    requested = {}
    camera = SimpleNamespace(name="USB", index=2)
    cameras = SimpleNamespace(enumerate_cameras=lambda backend: [camera])
    capture = SimpleNamespace(
        set=lambda prop, value: requested.setdefault(prop, value),
        get=lambda prop: requested.get(prop, 0),
        isOpened=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "cv2_enumerate_cameras", cameras)
    monkeypatch.setattr(cv2, "VideoCapture", lambda index, backend: capture)
    VideoSource()
    assert cv2.CAP_PROP_FPS not in requested
    VideoSource(fps=50)
    assert requested[cv2.CAP_PROP_FPS] == 50


def test_fps_averages_durations_before_inversion():
    assert frame_worker._smooth_fps(25.0, 0.02) == pytest.approx(1 / 0.038)
