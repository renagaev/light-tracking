from core.tracking_engine import (
    bbox_center,
    choose_scene_center,
    choose_top_person,
    compute_geometry,
)


def test_compute_geometry_matches_existing_lower_right_roi():
    geometry = compute_geometry(frame_width=1280, frame_height=720)
    assert geometry.roi_origin == (640, 360)
    assert geometry.roi_size == (640, 360)
    assert geometry.working_origin == (640, 480)
    assert geometry.working_size == (640, 240)


def test_choose_scene_center_uses_two_largest_tv_boxes():
    detections = [
        (0, [10, 10, 30, 30]),
        (62, [100, 10, 180, 90]),
        (62, [220, 20, 300, 100]),
        (62, [350, 15, 365, 35]),
    ]
    assert choose_scene_center(detections) == ((140, 50), (260, 60), (200, 55))


def test_choose_top_person_prefers_smallest_y1():
    detections = [
        (0, [30, 100, 80, 180]),
        (0, [60, 50, 100, 120]),
    ]
    assert choose_top_person(detections) == (80, 85)
