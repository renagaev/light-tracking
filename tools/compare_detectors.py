"""Check that the torch-free detector matches ultralytics and measure speed.

Needs ultralytics (torch) once, on any machine where it is installed:

    python tools/compare_detectors.py sample.png
    python tools/compare_detectors.py sample.png --model yolo26m
    python tools/compare_detectors.py sample.png --full   # whole image, not the app ROI

Crops the same working ROI as the app, runs ultralytics on ``<model>.pt`` and
NativeDetector on the exported ``<model>_openvino_model`` (or ``.onnx``),
prints both detection sets and average inference time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.detector import NativeDetector  # noqa: E402
from core.model_paths import resolve_model_path  # noqa: E402
from core.tracking_engine import DETECT_CLASSES, DETECT_IMGSZ, compute_geometry  # noqa: E402


def working_roi(frame: np.ndarray) -> np.ndarray:
    geometry = compute_geometry(frame_width=frame.shape[1], frame_height=frame.shape[0])
    x, y = geometry.working_origin
    w, h = geometry.working_size
    return frame[y: y + h, x: x + w]


def timed(fn, runs: int) -> tuple[object, float]:
    result = fn()  # warm-up
    start = time.perf_counter()
    for _ in range(runs):
        result = fn()
    return result, (time.perf_counter() - start) / runs * 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="full camera frame, e.g. sample.png")
    parser.add_argument("--model", default="yolo26s")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument(
        "--full",
        action="store_true",
        help="detect on the whole image instead of the app's working ROI (lower-right quarter)",
    )
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        parser.error(f"cannot read {args.image}")
    roi = frame if args.full else working_roi(frame)

    exported = resolve_model_path(args.model)
    if exported.endswith(".pt"):
        parser.error(f"no exported model for {args.model}; run tools/export_model.py first")
    native = NativeDetector(exported)
    raw, native_ms = timed(lambda: native(roi, classes=DETECT_CLASSES), args.runs)
    print(f"native  ({Path(exported).name}): {native_ms:.1f} ms")
    for box, conf, cls in sorted(zip(raw.xyxy.round().tolist(), raw.confidence, raw.class_id)):
        print(f"  {cls:>2} {conf:.2f} {box}")

    from ultralytics import YOLO

    model = YOLO(str(ROOT / f"{args.model}.pt"))
    result, torch_ms = timed(
        lambda: model(roi, verbose=False, imgsz=DETECT_IMGSZ, classes=list(DETECT_CLASSES))[0],
        args.runs,
    )
    print(f"torch   ({args.model}.pt): {torch_ms:.1f} ms")
    boxes = result.boxes
    for box, conf, cls in sorted(
            zip(boxes.xyxy.cpu().numpy().round().tolist(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int))
    ):
        print(f"  {cls:>2} {conf:.2f} {box}")


if __name__ == "__main__":
    main()
