from __future__ import annotations

from dataclasses import dataclass, field

from core.light_translation import translate_point_to_pan_tilt
from core.models import FrameState, TargetState


def choose_top_person(person_boxes) -> tuple[int, int] | None:
    if not person_boxes:
        return None
    m = min(person_boxes, key=lambda box: box[1])
    return int((m[0] + m[2]) / 2), int(m[3])
    return bbox_center(min(person_boxes, key=lambda box: box[1]))


def clamp_scene_offset(value: float) -> float:
    return max(-1.0, min(1.0, value))


@dataclass(slots=True)
class CalibrationController:
    mode: str = "auto"
    manual_target: tuple[int, int] | None = None
    last_pan_smoothed: float | None = None

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_manual_target(self, point: tuple[int, int] | None) -> None:
        self.manual_target = point

    def build_target_state(self, frame_state: FrameState) -> TargetState:
        if self.mode != "manual":
            if frame_state.scene_center is None:
                return TargetState(
                    mode="auto",
                    target_point=None,
                    scene_offset_norm=None,
                    pan_raw=None,
                    tilt_raw=None,
                    status_text="Человек не найден",
                    interactive=False,
                )

            return self._target_state_from_point(
                mode="auto",
                point=None,
                frame_state=frame_state,
                interactive=False,
                empty_status="Человек не найден",
            )

        if frame_state.scene_center is None:
            return TargetState(
                mode="manual",
                target_point=None,
                scene_offset_norm=None,
                pan_raw=None,
                tilt_raw=None,
                status_text="Scene center not available",
                interactive=False,
            )

        if self.manual_target is None:
            return TargetState(
                mode="manual",
                target_point=None,
                scene_offset_norm=None,
                pan_raw=None,
                tilt_raw=None,
                status_text="Click inside the scene",
                interactive=True,
            )

        return self._target_state_from_point(
            mode="manual",
            point=self.manual_target,
            frame_state=frame_state,
            interactive=True,
            empty_status="Click inside the scene",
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

        if frame_state.scene_center is None:
            return TargetState(
                mode=mode,
                target_point=point,
                scene_offset_norm=None,
                pan_raw=None,
                tilt_raw=None,
                status_text=empty_status,
                interactive=interactive,
            )

        scene_x, scene_y = frame_state.scene_center

        def translate_point(x: float, y: float) -> tuple[float, float]:
            offset_x = (x - scene_x) / frame_state.tv_width
            offset_y = (y - scene_y) / frame_state.tv_height
            return offset_x, offset_y
        txt = ""

        if mode == "manual":
            if point is None:
                return TargetState(
                    mode=mode,
                    target_point=None,
                    scene_offset_norm=None,
                    pan_raw=None,
                    tilt_raw=None,
                    status_text=empty_status,
                    interactive=interactive,
                )

            offset_x, offset_y = translate_point(point[0], point[1])

        else:
            filtered_centers = []
            txt = ""
            for box in frame_state.person_boxes:
                x1, y1, x2, y2 = box

                # нормализуем края bbox
                x_left, y_top = translate_point(x1, y1)
                x_right, y_bottom = translate_point(x2, y2)

                txt = f"{x_left:.2f} y_top: {y_top:.2f} {x_right:.2f} y_bottom: {y_bottom:.2f}"

                # убираем человека с ногами выше телевизоров
                if y_bottom < 0.3:
                    txt += "  filtered"
                    continue
                #

                # убираем людей на стульях
                if y_top > 1.65:
                    continue

                # центр в ИСХОДНЫХ координатах
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                # нормализованный центр
                offset_x, offset_y = translate_point(center_x, center_y)

                filtered_centers.append({
                    "center_px": (int(center_x), int(center_y)),
                    "offset": (offset_x, offset_y),
                })

            if not filtered_centers:

                pan_raw, tilt_raw = translate_point_to_pan_tilt(0.12, 0.7)
                return TargetState(
                    mode=mode,
                    target_point=None,
                    scene_offset_norm=(0.12, 0.7), #кафедра, если людей нет
                    pan_raw=pan_raw,
                    tilt_raw=tilt_raw,
                    status_text="no valid person",
                    interactive=interactive,
                )

            # выбираем самого верхнего человека
            selected = min(filtered_centers, key=lambda c: c["offset"][1])

            offset_x, offset_y = selected["offset"]
            point = selected["center_px"]


        pan_raw, tilt_raw = translate_point_to_pan_tilt(offset_x, offset_y)

        return TargetState(
            mode=mode,
            target_point=point,
            scene_offset_norm=(offset_x, offset_y),
            pan_raw=pan_raw,
            tilt_raw=tilt_raw,
            status_text=f"scene x: {offset_x:.2f}, scene y: {offset_y:.2f}",
            # status_text=txt,
            interactive=interactive,
        )
