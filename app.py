from __future__ import annotations

from pathlib import Path

from core.calibration import CalibrationController
from core.light_controller import LightController
from core.tracking_engine import TrackingEngine
from core.video_source import VideoSource
from ui.tk_app import TkTrackingApp


def _find_project_file(filename: str) -> str:
    current = Path(__file__).resolve().parent
    for directory in (current, *current.parents):
        candidate = directory / filename
        if candidate.exists():
            return str(candidate)
    return filename


def build_app():
    video_source = VideoSource(source=1)
    tracking_engine = TrackingEngine(model_path=_find_project_file("yolo26s.pt"))
    calibration = CalibrationController()
    light_controller = LightController()
    return TkTrackingApp(
        video_source=video_source,
        tracking_engine=tracking_engine,
        calibration_controller=calibration,
        light_controller=light_controller,
    )


def main():
    app = build_app()
    app.run()


if __name__ == "__main__":
    main()
