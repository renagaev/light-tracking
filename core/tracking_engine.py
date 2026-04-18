from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.models import FrameGeometry, FrameState


def bbox_center(xyxy) -> tuple[int, int]:
    x1, y1, x2, y2 = xyxy
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def compute_geometry(*, frame_width: int, frame_height: int) -> FrameGeometry:
    roi_origin = (frame_width // 2, frame_height // 2)
    roi_size = (frame_width - roi_origin[0], frame_height - roi_origin[1])
    crop_y = roi_size[1] // 3
    working_origin = (roi_origin[0], roi_origin[1] + crop_y)
    working_size = (roi_size[0], roi_size[1] - crop_y)
    return FrameGeometry(
        frame_size=(frame_width, frame_height),
        roi_origin=roi_origin,
        roi_size=roi_size,
        working_origin=working_origin,
        working_size=working_size,
    )


def choose_scene_center(detections) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    tv_boxes = [box for class_id, box in detections if int(class_id) == 62]
    if len(tv_boxes) < 2:
        return None

    ranked = sorted(
        ((max(0, (box[2] - box[0]) * (box[3] - box[1])), box) for box in tv_boxes),
        key=lambda item: item[0],
        reverse=True,
    )
    first_center = bbox_center(ranked[0][1])
    second_center = bbox_center(ranked[1][1])
    scene_center = (
        int((first_center[0] + second_center[0]) / 2),
        int((first_center[1] + second_center[1]) / 2),
    )
    return first_center, second_center, scene_center


def choose_top_person(detections) -> tuple[int, int] | None:
    person_boxes = [box for class_id, box in detections if int(class_id) == 0]
    if not person_boxes:
        return None
    return bbox_center(min(person_boxes, key=lambda box: box[1]))


@dataclass(slots=True)
class TrackingEngine:
    model_path: str = "yolo26s.pt"
    process_every_nth_frame: int = 2
    _model: object = field(init=False, repr=False)
    _tracker: object = field(init=False, repr=False)
    _sv: object = field(init=False, repr=False)
    _box_annotator: object = field(init=False, repr=False)
    _label_annotator: object = field(init=False, repr=False)
    _trace_annotator: object = field(init=False, repr=False)
    _last_annotated_roi: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_tv_centers: list[tuple[int, int]] = field(default_factory=list, init=False, repr=False)
    _last_scene_center: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _last_auto_target: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        import supervision as sv
        from ultralytics import YOLO

        self._sv = sv
        self._model = YOLO(self.model_path)
        self._tracker = sv.ByteTrack()
        self._box_annotator = sv.BoxAnnotator()
        self._label_annotator = sv.LabelAnnotator()
        self._trace_annotator = sv.TraceAnnotator()

    def process(self, frame_bgr: np.ndarray, fps: float, frame_index: int) -> FrameState:
        frame_height, frame_width = frame_bgr.shape[:2]
        geometry = compute_geometry(frame_width=frame_width, frame_height=frame_height)

        roi_x, roi_y = geometry.roi_origin
        roi_w, roi_h = geometry.roi_size
        working_y = geometry.working_origin[1] - roi_y
        working_h = geometry.working_size[1]

        roi = frame_bgr[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]
        working_roi = roi[working_y : working_y + working_h, :]
        warnings: list[str] = []

        should_process = self.process_every_nth_frame <= 1 or frame_index % self.process_every_nth_frame == 1
        if should_process:
            self._process_working_roi(working_roi)
            annotated_roi = roi.copy()
            if self._last_annotated_roi is not None:
                annotated_roi = self._last_annotated_roi.copy()
        else:
            annotated_roi = self._last_annotated_roi.copy() if self._last_annotated_roi is not None else roi.copy()

        if self._last_scene_center is None:
            warnings.append("Scene center not available")

        cv2.putText(
            annotated_roi,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        return FrameState(
            geometry=geometry,
            frame_bgr=frame_bgr,
            display_bgr=annotated_roi,
            fps=fps,
            tv_centers=self._last_tv_centers.copy(),
            scene_center=self._last_scene_center,
            auto_target=self._last_auto_target,
            warnings=warnings,
        )

    def _process_working_roi(self, working_roi: np.ndarray) -> None:
        result = self._model(
            working_roi,
            verbose=False,
            imgsz=640,
            classes=[0, 62],
        )[0]
        detections = self._sv.Detections.from_ultralytics(result)
        detections = self._tracker.update_with_detections(detections)
        labels = self._build_labels(detections, result.names)

        annotated_working = self._box_annotator.annotate(scene=working_roi.copy(), detections=detections)
        if len(labels) == len(detections):
            annotated_working = self._label_annotator.annotate(
                scene=annotated_working,
                detections=detections,
                labels=labels,
            )
        annotated_working = self._trace_annotator.annotate(scene=annotated_working, detections=detections)

        detection_pairs = self._detection_pairs(detections)
        scene = choose_scene_center(detection_pairs)
        if scene is not None:
            self._last_tv_centers = [scene[0], scene[1]]
            self._last_scene_center = scene[2]
        auto_target = choose_top_person(detection_pairs)
        if auto_target is not None:
            self._last_auto_target = auto_target

        if len(self._last_tv_centers) == 2:
            cv2.line(annotated_working, self._last_tv_centers[0], self._last_tv_centers[1], (255, 255, 0), 2)
            cv2.circle(annotated_working, self._last_tv_centers[0], 6, (255, 255, 0), -1)
            cv2.circle(annotated_working, self._last_tv_centers[1], 6, (255, 255, 0), -1)
        if self._last_scene_center is not None:
            cv2.circle(annotated_working, self._last_scene_center, 8, (0, 0, 255), -1)
        if self._last_scene_center is not None and self._last_auto_target is not None:
            cv2.line(annotated_working, self._last_scene_center, self._last_auto_target, (0, 255, 255), 2)
            cv2.circle(annotated_working, self._last_auto_target, 7, (0, 255, 255), -1)

        annotated_roi = np.zeros((working_roi.shape[0] + working_roi.shape[0] // 2, working_roi.shape[1], 3), dtype=working_roi.dtype)
        annotated_roi[: annotated_roi.shape[0], : annotated_roi.shape[1]] = 0
        annotated_roi[annotated_roi.shape[0] - working_roi.shape[0] :, :] = annotated_working
        self._last_annotated_roi = annotated_roi

    def _build_labels(self, detections, names: dict[int, str]) -> list[str]:
        labels: list[str] = []
        if len(detections) == 0 or detections.class_id is None:
            return labels
        for index, class_id in enumerate(detections.class_id):
            class_name = names[int(class_id)]
            tracker_id = None
            if detections.tracker_id is not None and index < len(detections.tracker_id):
                tracker_id = detections.tracker_id[index]
            labels.append(f"#{tracker_id} {class_name}" if tracker_id is not None else class_name)
        return labels

    def _detection_pairs(self, detections) -> list[tuple[int, list[float]]]:
        if len(detections) == 0 or detections.class_id is None:
            return []
        pairs: list[tuple[int, list[float]]] = []
        for index, class_id in enumerate(detections.class_id):
            pairs.append((int(class_id), detections.xyxy[index].tolist()))
        return pairs
