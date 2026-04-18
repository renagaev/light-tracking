from __future__ import annotations

from dataclasses import dataclass

from core.models import FrameState, TargetState


def clamp_scene_offset(value: float) -> float:
    return max(-1.0, min(1.0, value))


def map_offset_to_pan(offset: float, *, center_pan: float, pan_scale: float) -> float:
    return center_pan + offset * pan_scale


@dataclass(slots=True)
class CalibrationController:
    center_pan: float = 88.5
    pan_scale: float = 37.0
    alpha: float = 0.2
    mode: str = "auto"
    manual_target: tuple[int, int] | None = None
    last_pan_smoothed: float | None = None

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_manual_target(self, point: tuple[int, int] | None) -> None:
        self.manual_target = point

    def build_target_state(self, frame_state: FrameState) -> TargetState:
        if self.mode != "calibrate":
            if frame_state.scene_center is None or frame_state.auto_target is None:
                return TargetState(
                    mode="auto",
                    target_point=frame_state.auto_target,
                    scene_offset_norm=None,
                    pan_raw=None,
                    pan_smoothed=self.last_pan_smoothed,
                    status_text="Auto target not available",
                    interactive=False,
                )
            return self._target_state_from_point(
                mode="auto",
                point=frame_state.auto_target,
                frame_state=frame_state,
                interactive=False,
                empty_status="Auto target not available",
            )

        if frame_state.scene_center is None:
            return TargetState(
                mode="calibrate",
                target_point=None,
                scene_offset_norm=None,
                pan_raw=None,
                pan_smoothed=self.last_pan_smoothed,
                status_text="Scene center not available",
                interactive=False,
            )

        if self.manual_target is None:
            return TargetState(
                mode="calibrate",
                target_point=None,
                scene_offset_norm=None,
                pan_raw=None,
                pan_smoothed=self.last_pan_smoothed,
                status_text="Click inside the scene to calibrate",
                interactive=True,
            )

        return self._target_state_from_point(
            mode="calibrate",
            point=self.manual_target,
            frame_state=frame_state,
            interactive=True,
            empty_status="Click inside the scene to calibrate",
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
        if point is None or frame_state.scene_center is None:
            return TargetState(
                mode=mode,
                target_point=point,
                scene_offset_norm=None,
                pan_raw=None,
                pan_smoothed=self.last_pan_smoothed,
                status_text=empty_status,
                interactive=interactive,
            )

        scene_x, _ = frame_state.scene_center
        target_x, _ = point
        working_width, _ = frame_state.geometry.working_size
        offset = (target_x - scene_x) / (working_width / 2.0)
        scene_offset_norm = clamp_scene_offset(offset)
        pan_raw = map_offset_to_pan(
            scene_offset_norm,
            center_pan=self.center_pan,
            pan_scale=self.pan_scale,
        )
        if self.last_pan_smoothed is None:
            pan_smoothed = pan_raw
        else:
            pan_smoothed = ((1.0 - self.alpha) * self.last_pan_smoothed) + (self.alpha * pan_raw)
        self.last_pan_smoothed = pan_smoothed

        return TargetState(
            mode=mode,
            target_point=point,
            scene_offset_norm=scene_offset_norm,
            pan_raw=pan_raw,
            pan_smoothed=pan_smoothed,
            status_text=f"scene x: {scene_offset_norm:.2f}",
            interactive=interactive,
        )
