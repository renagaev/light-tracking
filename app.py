from __future__ import annotations

import argparse
from time import perf_counter

from core.calibration import CalibrationController
from core.frame_worker import FrameWorker
from core.light_controller import LightController
from core.model_paths import resolve_model_path
from core.tracking_engine import TrackingEngine
from core.video_source import VideoSource
from ui.tk_app import TkTrackingApp


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Light tracking")
    parser.add_argument(
        "--model",
        default="yolo26s",
        help="model name (yolo26s, yolo26n) or path; for a name the OpenVINO/ONNX export is preferred",
    )
    return parser.parse_args(argv)


def build_app(argv=None):
    args = parse_args(argv)
    start = perf_counter()
    video_source = VideoSource()
    video_loaded = perf_counter()
    model_path = resolve_model_path(args.model)
    tracking_engine = TrackingEngine(model_path=model_path)
    engine_loaded = perf_counter()

    print(f"model: {model_path}")
    print(f"video init: {video_loaded - start:.2f}s, model init: {engine_loaded - video_loaded:.2f}s")
    return TkTrackingApp(
        frame_worker=FrameWorker(video_source, tracking_engine),
        video_source=video_source,
        calibration_controller=CalibrationController(),
        light_controller=LightController(),
    )


def main(argv=None):
    app = build_app(argv)
    app.run()


if __name__ == "__main__":
    main()
