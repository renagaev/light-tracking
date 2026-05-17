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
