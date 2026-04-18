import math

import numpy as np

from core.calibration import (
    CalibrationController,
    clamp_scene_offset,
    map_offset_to_pan,
)
from core.light_controller import LightController
from core.models import FrameGeometry, FrameState, TargetState
from ui.tk_app import canvas_to_working_point
from ui.overlays import draw_overlays


def build_frame_state(scene_center=(200, 100), working_size=(400, 200)):
    geometry = FrameGeometry(
        frame_size=(1280, 720),
        roi_origin=(640, 360),
        roi_size=(640, 360),
        working_origin=(640, 480),
        working_size=working_size,
    )
    return FrameState(
        geometry=geometry,
        frame_bgr=None,
        display_bgr=None,
        fps=30.0,
        scene_center=scene_center,
    )


def test_clamp_scene_offset_limits_to_minus_one_and_one():
    assert clamp_scene_offset(-2.3) == -1.0
    assert clamp_scene_offset(1.7) == 1.0


def test_map_offset_to_pan_uses_scene_center_and_scale():
    assert math.isclose(map_offset_to_pan(0.0, center_pan=88.5, pan_scale=37.0), 88.5)
    assert math.isclose(map_offset_to_pan(1.0, center_pan=88.5, pan_scale=37.0), 125.5)


def test_calibration_controller_uses_click_x_relative_to_scene_center():
    controller = CalibrationController()
    frame_state = build_frame_state()

    controller.set_mode("calibrate")
    controller.set_manual_target((300, 120))

    target = controller.build_target_state(frame_state)

    assert target.interactive is True
    assert target.target_point == (300, 120)
    assert math.isclose(target.scene_offset_norm, 0.5)
    assert math.isclose(target.pan_raw, 107.0)


def test_calibration_controller_uses_auto_target_in_auto_mode():
    controller = CalibrationController()
    frame_state = build_frame_state()
    frame_state.auto_target = (250, 110)

    target = controller.build_target_state(frame_state)

    assert target.mode == "auto"
    assert target.interactive is False
    assert target.target_point == (250, 110)
    assert math.isclose(target.scene_offset_norm, 0.25)
    assert math.isclose(target.pan_raw, 97.75)


class RecordingClient:
    def __init__(self):
        self.messages = []

    def send_message(self, path, value):
        self.messages.append((path, value))


def test_light_controller_sends_pan_to_expected_osc_path():
    client = RecordingClient()
    controller = LightController(client=client)

    controller.send_pan(91.25)

    assert client.messages == [("/fixture/MH8/overrides/panAngle", 91.25)]


def test_draw_overlays_marks_scene_center_and_target():
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    frame_state = build_frame_state()
    target_state = TargetState(
        mode="calibrate",
        target_point=(300, 120),
        scene_offset_norm=0.5,
        pan_raw=107.0,
        pan_smoothed=107.0,
        status_text="scene x: 0.50",
        interactive=True,
    )

    result = draw_overlays(image, frame_state, target_state)

    assert result.sum() > 0


def test_canvas_to_working_point_maps_canvas_coordinates_back_to_scene():
    point = canvas_to_working_point(
        canvas_point=(320, 120),
        canvas_size=(640, 240),
        working_size=(640, 240),
    )
    assert point == (320, 120)


def test_canvas_to_working_point_scales_non_native_canvas_size():
    point = canvas_to_working_point(
        canvas_point=(160, 60),
        canvas_size=(320, 120),
        working_size=(640, 240),
    )
    assert point == (320, 120)
