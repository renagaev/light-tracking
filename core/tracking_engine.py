from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.models import FrameGeometry, FrameState
from core.screen_stabilizer import ScreenStabilizer, scene_center_of

# Detector input as (height, width). The working ROI is ~8:3 (e.g. 960x360 at
# 1080p), so 640 wide letterboxes to 640x240 and pads to 256. Exported
# OpenVINO/ONNX models have a fixed input shape, so export must use the same value.
DETECT_IMGSZ: tuple[int, int] = (256, 640)
# COCO ids: 0 = person, 62 = tv.
PERSON_CLASS = 0
TV_CLASS = 62
DETECT_CLASSES: tuple[int, ...] = (PERSON_CLASS, TV_CLASS)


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
    tv_boxes = [box for class_id, box in detections if int(class_id) == TV_CLASS]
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
    """Runs the detector on the working ROI and keeps the latest scene state.

    Drawing is left to the UI: ``FrameState.display_bgr`` is the clean working
    ROI and boxes are passed as data, so overlays stay sharp at any window size.
    """

    model_path: str = "yolo26s.pt"
    # FrameWorker runs detection on the newest frame whenever it is free, so
    # skipping frames here only adds latency.
    process_every_nth_frame: int = 1
    imgsz: tuple[int, int] = DETECT_IMGSZ
    _model: object = field(init=False, repr=False)
    _native: bool = field(default=False, init=False, repr=False)
    _last_display: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_tv_boxes: list[list[float]] = field(default_factory=list, init=False, repr=False)
    _last_scene_center: tuple[int, int] | None = field(default=None, init=False, repr=False)
    _last_person_boxes: list[list[float]] | None = field(default=None, init=False, repr=False)
    _screens: ScreenStabilizer = field(default_factory=ScreenStabilizer, init=False, repr=False)

    def __post_init__(self) -> None:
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

    @property
    def input_hw(self) -> tuple[int, int]:
        return self._model.input_hw if self._native else self.imgsz

    def process(self, frame_bgr: np.ndarray, fps: float, frame_index: int) -> FrameState:
        frame_height, frame_width = frame_bgr.shape[:2]
        geometry = compute_geometry(frame_width=frame_width, frame_height=frame_height)

        x, y = geometry.working_origin
        w, h = geometry.working_size
        working_roi = frame_bgr[y: y + h, x: x + w]
        warnings: list[str] = []

        should_process = self.process_every_nth_frame <= 1 or frame_index % self.process_every_nth_frame == 1
        if should_process or self._last_display is None:
            self._process_working_roi(working_roi)
            # A view is enough: camera frames are never written to after capture.
            self._last_display = working_roi

        if self._last_scene_center is None:
            warnings.append("Scene center not available")

        avg_height = 0
        avg_width = 0
        if self._last_tv_boxes:
            boxes = self._last_tv_boxes
            # NB: names are swapped (height uses x, width uses y), but the calibration
            # points were recorded with this convention, so keep it.
            avg_height = ((boxes[0][2] - boxes[0][0]) + (boxes[1][2] - boxes[1][0])) / 2
            avg_width = ((boxes[0][3] - boxes[0][1]) + (boxes[1][3] - boxes[1][1])) / 2

        return FrameState(
            geometry=geometry,
            frame_bgr=frame_bgr,
            display_bgr=self._last_display,
            fps=fps,
            tv_centers=[bbox_center(box) for box in self._last_tv_boxes],
            tv_boxes=list(self._last_tv_boxes),
            tv_height=avg_height,
            tv_width=avg_width,
            scene_center=self._last_scene_center,
            person_boxes=self._last_person_boxes,
            warnings=warnings,
        )

    def _process_working_roi(self, working_roi: np.ndarray) -> None:
        detection_pairs = self._detect(working_roi)
        scene = choose_scene_center(detection_pairs)
        if scene is not None:
            # Screens are static: stabilise them so their detection noise does not
            # shake the scene centre/scale (and with it the beam and pan/tilt).
            self._last_tv_boxes = self._screens.update(scene[0], scene[1])
            self._last_scene_center = scene_center_of(self._last_tv_boxes)
        self._last_person_boxes = [box for class_id, box in detection_pairs if class_id == PERSON_CLASS]

    def _detect(self, working_roi: np.ndarray) -> list[tuple[int, list[float]]]:
        """Return (class_id, [x1, y1, x2, y2]) pairs in working-ROI pixels."""
        if self._native:
            raw = self._model(working_roi, classes=DETECT_CLASSES)
            xyxy, class_ids = raw.xyxy, raw.class_id
        else:
            result = self._model(
                working_roi,
                verbose=False,
                imgsz=self.imgsz,
                classes=list(DETECT_CLASSES),
            )[0]
            xyxy = result.boxes.xyxy.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy()
        return [(int(class_id), box.tolist()) for class_id, box in zip(class_ids, xyxy)]
