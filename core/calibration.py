from __future__ import annotations

import time
from dataclasses import dataclass

from core.light_translation import translate_point_to_pan_tilt
from core.models import FrameState, TargetState


def clamp_scene_offset(value: float) -> float:
    return max(-1.0, min(1.0, value))


WAIT_BEFORE_CENTER = 3
PODIUM_POSITION = (0.12, 0.7)
MAX_TRANSITION_DURATION = 6.0  # Maximum time for transition in seconds


@dataclass(slots=True)
class CalibrationController:
    mode: str = "auto"
    manual_target: tuple[int, int] | None = None
    last_pan_smoothed: float | None = None
    last_input_at: float | None = None
    last_position: tuple[float, float] | None = None

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_manual_target(self, point: tuple[int, int] | None) -> None:
        self.manual_target = point

    def build_target_state(self, frame_state: FrameState) -> TargetState:
        if frame_state.scene_center is None:
            return self._empty_target_state(
                mode=self.mode,
                status="Человек не найден" if self.mode == "auto" else "Scene center not available",
                interactive=self.mode == "manual"
            )

        if self.mode == "manual":
            point = self.manual_target
            interactive = True
            empty_status = "Click inside the scene"
        else:
            point = None
            interactive = False
            empty_status = "Человек не найден"

        return self._target_state_from_point(
            mode=self.mode,
            point=point,
            frame_state=frame_state,
            interactive=interactive,
            empty_status=empty_status,
        )

    def _empty_target_state(self, mode: str, status: str, interactive: bool) -> TargetState:
        return TargetState(
            mode=mode,
            target_point=None,
            scene_offset_norm=None,
            pan_raw=None,
            tilt_raw=None,
            status_text=status,
            interactive=interactive,
        )

    def _target_state_from_point(
            self,
            *,
            mode: str,
            point: tuple[int, int] | None,
            frame_state: FrameState,
            interactive: bool,
            empty_status: str,
    ) -> TargetState:
        scene_x, scene_y = frame_state.scene_center

        def translate_point(x: float, y: float) -> tuple[float, float]:
            offset_x = (x - scene_x) / frame_state.tv_width
            offset_y = (y - scene_y) / frame_state.tv_height
            return offset_x, offset_y

        # Manual mode: use provided point
        if mode == "manual":
            if point is None:
                return self._empty_target_state(mode, empty_status, interactive)
            offset_x, offset_y = translate_point(point[0], point[1])
            # Update last position in manual mode too
            self.last_position = (offset_x, offset_y)
            # self.last_input_at = time.time()

        # Auto mode: find best person
        else:
            person = self._find_best_person(frame_state, translate_point)
            current_time = time.time()

            if person is None:
                # No person found
                if self.last_input_at is None:
                    # First time no person - start timer
                    self.last_input_at = current_time

                time_since_last_detection = current_time - self.last_input_at

                if time_since_last_detection < WAIT_BEFORE_CENTER:
                    # Still waiting - stay at last known position or podium
                    if self.last_position is not None:
                        offset_x, offset_y = self.last_position
                    else:
                        offset_x, offset_y = PODIUM_POSITION
                    status = f"Ожидание {WAIT_BEFORE_CENTER - time_since_last_detection:.1f}s"
                else:
                    # Smooth transition to podium
                    offset_x, offset_y = self._smooth_to_podium(time_since_last_detection - WAIT_BEFORE_CENTER)
                    status = "На кафедру"

                pan_raw, tilt_raw = translate_point_to_pan_tilt(offset_x, offset_y)
                return TargetState(
                    mode=mode,
                    target_point=None,
                    scene_offset_norm=(offset_x, offset_y),
                    pan_raw=pan_raw,
                    tilt_raw=tilt_raw,
                    status_text=status,
                    interactive=interactive,
                )
            else:
                # Person found - reset timer and update position
                self.last_input_at = None
                point, offset_x, offset_y = person
                self.last_position = (offset_x, offset_y)

        pan_raw, tilt_raw = translate_point_to_pan_tilt(offset_x, offset_y)

        return TargetState(
            mode=mode,
            target_point=point,
            scene_offset_norm=(offset_x, offset_y),
            pan_raw=pan_raw,
            tilt_raw=tilt_raw,
            status_text=f"scene x: {offset_x:.2f}, scene y: {offset_y:.2f}",
            interactive=interactive,
        )

    def _calculate_distance(self, pos1: tuple[float, float], pos2: tuple[float, float]) -> float:
        """Calculate Euclidean distance between two positions."""
        return ((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2) ** 0.5

    def _smooth_to_podium(self, elapsed_time: float) -> tuple[float, float]:
        """Smoothly interpolate from last known position to podium.
        Transition duration depends on distance to podium."""
        if self.last_position is None:
            return PODIUM_POSITION

        # Calculate distance and adjust transition duration accordingly
        distance = self._calculate_distance(self.last_position, PODIUM_POSITION)
        # Scale duration based on distance (max distance in normalized coords is ~2.0)
        transition_duration = min(distance * 1.5, MAX_TRANSITION_DURATION)

        # Avoid division by zero
        if transition_duration < 0.1:
            return PODIUM_POSITION

        # Calculate interpolation factor (0 to 1)
        t = min(elapsed_time / transition_duration, 1.0)

        # Ease-out interpolation for smoother movement
        t = 1 - (1 - t) ** 2

        last_x, last_y = self.last_position
        podium_x, podium_y = PODIUM_POSITION

        offset_x = last_x + (podium_x - last_x) * t
        offset_y = last_y + (podium_y - last_y) * t

        return offset_x, offset_y

    def _find_best_person(
            self,
            frame_state: FrameState,
            translate_point: callable
    ) -> tuple[tuple[int, int], float, float] | None:
        """Find the best person to track. Returns (point, offset_x, offset_y) or None."""
        filtered_centers = []

        for box in frame_state.person_boxes:
            x1, y1, x2, y2 = box

            # Normalize bbox edges
            x_left, y_top = translate_point(x1, y1)
            x_right, y_bottom = translate_point(x2, y2)

            # Filter: skip people with feet above TVs
            if y_bottom < 0.3:
                continue

            # Filter: skip people on chairs
            if y_top > 1.65 or y_bottom > 2.1:
                continue

            # Calculate center
            center_x = (x1 + x2) / 2
            center_y = y2 - (y2-y1)*0.15 # на 15% выше низа ног
            offset_x, offset_y = translate_point(center_x, center_y)

            filtered_centers.append({
                "center_px": (int(center_x), int(center_y)),
                "offset": (offset_x, offset_y),
            })

        if not filtered_centers:
            return None

        # Select person with lowest y-offset (highest in scene)
        selected = min(filtered_centers, key=lambda c: c["offset"][1])
        offset_x, offset_y = selected["offset"]
        point = selected["center_px"]

        return point, offset_x, offset_y