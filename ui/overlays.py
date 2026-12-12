from __future__ import annotations

import cv2
import numpy as np

from core.models import FrameState, TargetState


def draw_overlays(image_bgr: np.ndarray, frame_state: FrameState, target_state: TargetState) -> np.ndarray:
    result = image_bgr.copy()

    if frame_state.tv_centers:
        for point in frame_state.tv_centers:
            cv2.circle(result, point, 6, (255, 255, 0), -1)
        # if len(frame_state.tv_centers) == 2:
        #     cv2.line(result, frame_state.tv_centers[0], frame_state.tv_centers[1], (255, 255, 0), 2)

    if frame_state.scene_center is not None:
        cv2.circle(result, frame_state.scene_center, 8, (0, 0, 255), -1)

    if target_state.mode == "auto" and frame_state.scene_center is not None and target_state.target_point is not None:
        # cv2.line(result, frame_state.scene_center, target_state.target_point, (0, 255, 255), 2)
        cv2.circle(result, target_state.target_point, 7, (0, 255, 255), -1)
    #
    if target_state.mode == "manual" and target_state.target_point is not None:
        target_x, target_y = target_state.target_point
        cv2.circle(result, (target_x, target_y), 8, (0, 255, 255), -1)
        # cv2.line(result, (target_x, 0), (target_x, result.shape[0] - 1), (0, 255, 255), 1)
        # if frame_state.scene_center is not None:
            # cv2.line(result, frame_state.scene_center, target_state.target_point, (0, 255, 255), 2)

    return result


LIGHT_POINT_COLOR = (255, 0, 255)  # magenta, distinct from target (yellow) and scene centre (red)


def light_point_px(frame_state: FrameState, target_state: TargetState) -> tuple[int, int] | None:
    """Pixel where the fixture is aimed: inverse of CalibrationController's scene offset.

    Differs from the target marker while the light waits for a lost person or
    moves to the podium.
    """
    if frame_state.scene_center is None or target_state.scene_offset_norm is None:
        return None
    offset_x, offset_y = target_state.scene_offset_norm
    scene_x, scene_y = frame_state.scene_center
    return (
        int(round(scene_x + offset_x * frame_state.tv_width)),
        int(round(scene_y + offset_y * frame_state.tv_height)),
    )


def draw_light_point(image_bgr: np.ndarray, frame_state: FrameState, target_state: TargetState) -> np.ndarray:
    point = light_point_px(frame_state, target_state)
    if point is None:
        return image_bgr
    height, width = image_bgr.shape[:2]
    # Keep the marker visible at the edge when the light aims outside the preview.
    x = max(0, min(width - 1, point[0]))
    y = max(0, min(height - 1, point[1]))
    cv2.circle(image_bgr, (x, y), 14, LIGHT_POINT_COLOR, 2)
    cv2.drawMarker(image_bgr, (x, y), LIGHT_POINT_COLOR, cv2.MARKER_CROSS, 20, 2)
    return image_bgr
