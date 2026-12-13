from __future__ import annotations

import argparse
from time import perf_counter

from core.calibration import CalibrationController
from core.frame_worker import FrameWorker
from core.light_controller import LightController
from core.model_paths import PROJECT_ROOT, resolve_model_path
from core.tracking_engine import TrackingEngine
from core.video_source import FileVideoSource, VideoSource
from ui.tk_app import TkTrackingApp


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Light tracking")
    parser.add_argument(
        "--model",
        default="yolo26s",
        help="model name (e.g. yolo26s) or path; macOS prefers the ROI-sized Core ML export",
    )
    parser.add_argument(
        "--camera-fps",
        type=int,
        help="request a camera frame rate, e.g. 50 for a supported 1080p50 input",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="read frames from --source instead of the camera, send no OSC, draw the aim point",
    )
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "sample.png"),
        help="image or video file for --debug, framed like the camera (default: sample.png)",
    )
    args = parser.parse_args(argv)
    if args.camera_fps is not None and args.camera_fps <= 0:
        parser.error("--camera-fps must be positive")
    return args


def build_app(argv=None):
    args = parse_args(argv)
    start = perf_counter()
    video_source = FileVideoSource(args.source) if args.debug else VideoSource(fps=args.camera_fps)
    video_loaded = perf_counter()
    model_path = resolve_model_path(args.model)
    tracking_engine = TrackingEngine(model_path=model_path)
    engine_loaded = perf_counter()

    h, w = tracking_engine.input_hw
    print(f"model: {model_path}, input: {w}x{h}")
    print(f"video init: {video_loaded - start:.2f}s, model init: {engine_loaded - video_loaded:.2f}s")
    return TkTrackingApp(
        frame_worker=FrameWorker(video_source, tracking_engine),
        video_source=video_source,
        calibration_controller=CalibrationController(),
        # Debug has no fixture: the "Управлять" toggle is disabled, so nothing is ever sent.
        light_controller=None if args.debug else LightController(),
        debug=args.debug,
    )


def main(argv=None):
    app = build_app(argv)
    app.run()


if __name__ == "__main__":
    main()
