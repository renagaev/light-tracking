"""Torch-free YOLO inference on Core ML, OpenVINO, or ONNX Runtime.

Only exported models are supported here (``*.mlpackage``, ``*.mlmodel``,
``*_openvino_model/`` directory, ``.xml`` or ``.onnx``). Export them once with
``tools/export_model.py``; that step is the only one that needs torch/ultralytics.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Only the classes this app detects; other ids fall back to "class <id>".
COCO_NAMES: dict[int, str] = {0: "person", 62: "tv"}

LETTERBOX_COLOR = (114, 114, 114)


@dataclass(frozen=True, slots=True)
class RawDetections:
    xyxy: np.ndarray  # (N, 4) float32 in source image pixels
    confidence: np.ndarray  # (N,) float32
    class_id: np.ndarray  # (N,) int


@dataclass(frozen=True, slots=True)
class Letterbox:
    scale: float
    pad_left: int
    pad_top: int


def letterbox(image_bgr: np.ndarray, input_hw: tuple[int, int]) -> tuple[np.ndarray, Letterbox]:
    """Resize keeping aspect ratio and pad to ``input_hw`` (same as ultralytics LetterBox)."""
    target_h, target_w = input_hw
    src_h, src_w = image_bgr.shape[:2]
    scale = min(target_h / src_h, target_w / src_w)
    new_w, new_h = int(round(src_w * scale)), int(round(src_h * scale))
    pad_w, pad_h = (target_w - new_w) / 2, (target_h - new_h) / 2

    resized = image_bgr
    if (src_w, src_h) != (new_w, new_h):
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=LETTERBOX_COLOR)
    return padded, Letterbox(scale=scale, pad_left=left, pad_top=top)


def to_input_tensor(padded_bgr: np.ndarray) -> np.ndarray:
    """HWC BGR uint8 -> NCHW RGB float32 in [0, 1]."""
    return cv2.dnn.blobFromImage(padded_bgr, scalefactor=1 / 255.0, swapRB=True)


def _unletterbox_and_clip(xyxy: np.ndarray, box: Letterbox, source_hw: tuple[int, int]) -> np.ndarray:
    if len(xyxy) == 0:
        return xyxy.reshape(0, 4).astype(np.float32)
    xyxy[:, [0, 2]] -= box.pad_left
    xyxy[:, [1, 3]] -= box.pad_top
    xyxy /= box.scale
    src_h, src_w = source_hw
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, src_w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, src_h)
    return xyxy


def postprocess(
        output: np.ndarray | dict[str, np.ndarray],
        box: Letterbox,
        source_hw: tuple[int, int],
        *,
        input_hw: tuple[int, int] = (640, 640),
        conf_threshold: float,
        classes: tuple[int, ...] | None,
        iou_threshold: float = 0.7,
) -> RawDetections:
    """Decode model output back to source-image boxes.

    Handles Core ML built-in NMS dict (``coordinates`` + ``confidence``),
    YOLO26 end-to-end output ``(1, K, 6)``, and classic ``(1, 4 + nc, N)``.
    """
    # 1. Core ML built-in NMS (nms=True)
    if isinstance(output, dict):
        coords = np.asarray(output["coordinates"], dtype=np.float32)  # normalized [cx, cy, w, h]
        scores = np.asarray(output["confidence"], dtype=np.float32)   # (N, nc)
        if len(coords) == 0:
            return RawDetections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                confidence=np.empty((0,), dtype=np.float32),
                class_id=np.empty((0,), dtype=int),
            )
        class_id = scores.argmax(axis=1)
        confidence = scores[np.arange(len(scores)), class_id]
        keep = confidence >= conf_threshold
        if classes is not None:
            keep &= np.isin(class_id, classes)

        coords, confidence, class_id = coords[keep], confidence[keep], class_id[keep]
        in_h, in_w = input_hw
        cx, cy = coords[:, 0] * in_w, coords[:, 1] * in_h
        w, h = coords[:, 2] * in_w, coords[:, 3] * in_h
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
        xyxy = _unletterbox_and_clip(xyxy, box, source_hw)
        return RawDetections(xyxy=xyxy, confidence=confidence, class_id=class_id)

    # 2. Raw tensor output (nms=False)
    preds = np.asarray(output)[0]
    end_to_end = preds.ndim == 2 and preds.shape[-1] == 6
    if end_to_end:
        xyxy = preds[:, :4].astype(np.float32)
        confidence = preds[:, 4].astype(np.float32)
        class_id = preds[:, 5].astype(int)
        keep = confidence >= conf_threshold
    else:
        # Raw YOLO output is channel-first. Only gather anchors where a requested
        # class can pass. Still take the argmax over ALL classes on those anchors:
        # a higher-scoring unrelated class must not turn into a person or TV.
        if classes is not None:
            candidates = np.zeros(preds.shape[1], dtype=bool)
            for cls in classes:
                if 0 <= cls < preds.shape[0] - 4:
                    candidates |= preds[4 + cls] >= conf_threshold
            preds = preds[:, candidates]
        preds = preds.T  # (N, 4 + nc)
        scores = preds[:, 4:]
        class_id = scores.argmax(axis=1)
        confidence = scores[np.arange(len(scores)), class_id].astype(np.float32)
        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
        keep = confidence >= conf_threshold

    if classes is not None:
        keep &= np.isin(class_id, classes)
    xyxy, confidence, class_id = xyxy[keep], confidence[keep], class_id[keep]

    if not end_to_end and len(xyxy):
        boxes_xywh = np.column_stack([xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]]).tolist()
        indices = cv2.dnn.NMSBoxesBatched(
            boxes_xywh, confidence.tolist(), class_id.tolist(), conf_threshold, iou_threshold
        )
        indices = np.asarray(indices, dtype=int).reshape(-1)
        xyxy, confidence, class_id = xyxy[indices], confidence[indices], class_id[indices]

    xyxy = _unletterbox_and_clip(xyxy, box, source_hw)
    return RawDetections(xyxy=xyxy, confidence=confidence, class_id=class_id)


def _model_file(model_path: str) -> Path:
    path = Path(model_path)
    if path.suffix in {".mlpackage", ".mlmodel"}:
        return path
    if path.is_dir():
        xml_files = sorted(path.glob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No OpenVINO .xml model in {path}")
        return xml_files[0]
    return path


class _CoreMLBackend:
    def __init__(self, model_file: Path, *, conf_threshold: float, iou_threshold: float) -> None:
        import coremltools as ct

        self._model = ct.models.MLModel(str(model_file))
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold

        spec = self._model.get_spec()
        self._input_names = {inp.name for inp in spec.description.input}
        output_names = [out.name for out in spec.description.output]
        self._has_builtin_nms = {"coordinates", "confidence"}.issubset(output_names)
        self._primary_output = output_names[0]

        main_input = next(
            inp for inp in spec.description.input
            if inp.name not in {"iouThreshold", "confidenceThreshold"}
        )
        self._input_name = main_input.name

        input_type = main_input.type.WhichOneof("Type")
        if input_type == "imageType":
            self._expects_image = True
            self.input_hw = (int(main_input.type.imageType.height), int(main_input.type.imageType.width))
        elif input_type == "multiArrayType":
            self._expects_image = False
            shape = main_input.type.multiArrayType.shape
            self.input_hw = (int(shape[2]), int(shape[3]))
        else:
            raise ValueError(f"Unsupported Core ML input type: {input_type}")

    def __call__(self, padded_bgr: np.ndarray) -> np.ndarray | dict[str, np.ndarray]:
        if self._expects_image:
            from PIL import Image

            rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
            model_input = Image.fromarray(rgb)
        else:
            model_input = to_input_tensor(padded_bgr)

        feed: dict[str, object] = {self._input_name: model_input}
        if self._has_builtin_nms:
            if "confidenceThreshold" in self._input_names:
                feed["confidenceThreshold"] = self._conf_threshold
            if "iouThreshold" in self._input_names:
                feed["iouThreshold"] = self._iou_threshold

        result = self._model.predict(feed)
        if self._has_builtin_nms:
            return {
                "coordinates": result["coordinates"],
                "confidence": result["confidence"],
            }
        return np.asarray(result[self._primary_output])


class _OpenVinoBackend:
    def __init__(self, model_file: Path) -> None:
        import openvino as ov

        core = ov.Core()
        self._compiled = core.compile_model(core.read_model(model_file), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self._request = self._compiled.create_infer_request()
        self._output = self._compiled.output(0)
        shape = self._compiled.input(0).get_partial_shape()
        self.input_hw = (shape[2].get_length(), shape[3].get_length())

    def __call__(self, padded_bgr: np.ndarray) -> np.ndarray:
        return self._request.infer({0: to_input_tensor(padded_bgr)})[self._output]


class _OnnxRuntimeBackend:
    def __init__(self, model_file: Path) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
        model_input = self._session.get_inputs()[0]
        self._input_name = model_input.name
        self.input_hw = (int(model_input.shape[2]), int(model_input.shape[3]))

    def __call__(self, padded_bgr: np.ndarray) -> np.ndarray:
        return self._session.run(None, {self._input_name: to_input_tensor(padded_bgr)})[0]

class NativeDetector:
    """YOLO detector without torch. Backend: Core ML, OpenVINO, or ONNX Runtime."""

    names = COCO_NAMES

    def __init__(self, model_path: str, *, conf_threshold: float = 0.25, iou_threshold: float = 0.7) -> None:
        model_file = _model_file(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        if model_file.suffix in {".mlpackage", ".mlmodel"}:
            self._backend = _CoreMLBackend(
                model_file,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )
        else:
            try:
                self._backend = _OpenVinoBackend(model_file)
            except ImportError:
                if model_file.suffix != ".onnx":
                    raise
                self._backend = _OnnxRuntimeBackend(model_file)

        self.input_hw = self._backend.input_hw

    def __call__(self, image_bgr: np.ndarray, *, classes: tuple[int, ...] | None = None) -> RawDetections:
        padded, box = letterbox(image_bgr, self.input_hw)
        output = self._backend(padded)
        return postprocess(
            output,
            box,
            image_bgr.shape[:2],
            input_hw=self.input_hw,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            classes=classes,
        )

