from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.models import FrameGeometry, FrameState

# Detector input as (height, width). The working ROI is ~8:3 (e.g. 960x360 at
# 1080p), so 640 wide letterboxes to 640x240 and pads to 256. Exported
# OpenVINO/ONNX models have a fixed input shape, so export must use the same value.
DETECT_IMGSZ: tuple[int, int] = (256, 640)
# COCO ids: 0 = person, 62 = tv.
DETECT_CLASSES: tuple[int, ...] = (0, 62)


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


def choose_scene_center(detections) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[
    int, int]] | None:
    tv_boxes = [box for class_id, box in detections if int(class_id) == 62]
    tv_boxes = [box for box in tv_boxes if box[2] - box[0] > 50] # фильтруем узкие тв
    if len(tv_boxes) < 2:
        return None

    ranked = sorted(
        ((box[1], box) for box in tv_boxes), # берем самые высокие тв
        key=lambda item: item[0],
    )
    first_box = ranked[0][1]
    second_box = ranked[1][1]
    first_center = bbox_center(first_box)
    second_center = bbox_center(second_box)
    scene_center = (
        int((first_center[0] + second_center[0]) / 2),
        int((first_center[1] + second_center[1]) / 2),
    )
    return first_box, second_box, scene_center





@dataclass(slots=True)
class TrackingEngine:
    model_path: str = "yolo26s.pt"
    # FrameWorker runs detection on the newest frame whenever it is free, so
    # skipping frames here only adds latency.
    process_every_nth_frame: int = 1
    imgsz: tuple[int, int] = DETECT_IMGSZ
    _model: object = field(init=False, repr=False)
    _native: bool = field(default=False, init=False, repr=False)
    _tracker: object = field(init=False, repr=False)
    _sv: object = field(init=False, repr=False)
    _box_annotator: object = field(init=False, repr=False)
    _label_annotator: object = field(init=False, repr=False)
    _trace_annotator: object = field(init=False, repr=False)
    _last_annotated_roi: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_tv_boxes: list[tuple[int, int, int, int]] = field(default_factory=list, init=False, repr=False)
    _last_scene_center: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _last_person_boxes: tuple[int, int] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        import supervision as sv

        self._sv = sv
        if self.model_path.endswith(".pt"):
            # PyTorch weights need ultralytics + torch. Exported models below do not.
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError(
                    f"{self.model_path} needs ultralytics/torch. Export the model "
                    "(python tools/export_model.py) to run without torch."
                ) from error

            self._model = YOLO(self.model_path, task="detect")
            self._native = False
        else:
            from core.detector import NativeDetector

            self._model = NativeDetector(self.model_path)
            self._native = True
        # Tracking only adds "#id" to box labels. supervision >= 0.33 moved ByteTrack
        # to the separate `trackers` package, so run without it when absent.
        tracker_cls = getattr(sv, "ByteTrack", None)
        self._tracker = tracker_cls() if tracker_cls is not None else None
        self._box_annotator = sv.BoxAnnotator(thickness=1)
        self._label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=3)
        self._trace_annotator = sv.TraceAnnotator()

    def process(self, frame_bgr: np.ndarray, fps: float, frame_index: int) -> FrameState:
        frame_height, frame_width = frame_bgr.shape[:2]
        geometry = compute_geometry(frame_width=frame_width, frame_height=frame_height)

        roi_x, roi_y = geometry.roi_origin
        roi_w, roi_h = geometry.roi_size
        working_y = geometry.working_origin[1] - roi_y
        working_h = geometry.working_size[1]

        roi = frame_bgr[roi_y: roi_y + roi_h, roi_x: roi_x + roi_w]
        working_roi = roi[working_y: working_y + working_h, :]
        warnings: list[str] = []

        should_process = self.process_every_nth_frame <= 1 or frame_index % self.process_every_nth_frame == 1
        if should_process:
            self._process_working_roi(working_roi)
        # A fresh array is built per detection, so the FrameState handed to the
        # UI thread can share it without copying.
        annotated_roi = self._last_annotated_roi if self._last_annotated_roi is not None else roi.copy()

        if self._last_scene_center is None:
            warnings.append("Scene center not available")

        avg_height = 0
        avg_width = 0
        if self._last_tv_boxes:
            boxes = self._last_tv_boxes
            avg_height = ((boxes[0][2] - boxes[0][0]) + (boxes[1][2] - boxes[1][0])) / 2
            avg_width = ((boxes[0][3] - boxes[0][1]) + (boxes[1][3] - boxes[1][1])) / 2

        return FrameState(
            geometry=geometry,
            frame_bgr=frame_bgr,
            display_bgr=annotated_roi,
            fps=fps,
            tv_centers=[bbox_center(i) for i in self._last_tv_boxes],
            tv_height=avg_height,
            tv_width=avg_width,
            scene_center=self._last_scene_center,
            person_boxes=self._last_person_boxes,
            warnings=warnings,
        )

    def _process_working_roi(self, working_roi: np.ndarray) -> None:
        detections, names = self._detect(working_roi)
        if self._tracker is not None:
            detections = self._tracker.update_with_detections(detections)
        labels = self._build_labels(detections, names)

        annotated_working = self._box_annotator.annotate(scene=working_roi.copy(), detections=detections)
        if len(labels) == len(detections):
            annotated_working = self._label_annotator.annotate(
                scene=annotated_working,
                detections=detections,
                labels=labels,
            )

        detection_pairs = self._detection_pairs(detections)
        scene = choose_scene_center(detection_pairs)
        if scene is not None:
            self._last_tv_boxes = [scene[0], scene[1]]
            self._last_scene_center = scene[2]

        person_boxes = [box for class_id, box in detection_pairs if int(class_id) == 0]
        if person_boxes is not None:
            self._last_person_boxes = person_boxes

        if len(self._last_tv_boxes) == 2:
            cv2.circle(annotated_working, bbox_center(self._last_tv_boxes[0]), 6, (255, 255, 0), -1)
            cv2.circle(annotated_working, bbox_center(self._last_tv_boxes[1]), 6, (255, 255, 0), -1)
        if self._last_scene_center is not None:
            cv2.circle(annotated_working, self._last_scene_center, 8, (0, 0, 255), -1)

        annotated_roi = np.zeros((working_roi.shape[0] + working_roi.shape[0] // 2, working_roi.shape[1], 3),
                                 dtype=working_roi.dtype)
        annotated_roi[: annotated_roi.shape[0], : annotated_roi.shape[1]] = 0
        annotated_roi[annotated_roi.shape[0] - working_roi.shape[0]:, :] = annotated_working
        self._last_annotated_roi = annotated_roi

    def _detect(self, working_roi: np.ndarray):
        if self._native:
            raw = self._model(working_roi, classes=DETECT_CLASSES)
            detections = self._sv.Detections(xyxy=raw.xyxy, confidence=raw.confidence, class_id=raw.class_id)
            return detections, self._model.names
        result = self._model(
            working_roi,
            verbose=False,
            imgsz=self.imgsz,
            classes=list(DETECT_CLASSES),
        )[0]
        return self._sv.Detections.from_ultralytics(result), result.names

    def _build_labels(self, detections, names: dict[int, str]) -> list[str]:
        labels: list[str] = []
        if len(detections) == 0 or detections.class_id is None:
            return labels
        for index, class_id in enumerate(detections.class_id):
            class_name = names.get(int(class_id), f"class {int(class_id)}")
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
