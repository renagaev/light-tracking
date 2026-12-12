"""Export YOLO weights to OpenVINO (default) or ONNX for faster CPU inference.

Run once on the target machine (Intel Mac):

    python tools/export_model.py                # yolo26s.pt -> yolo26s_openvino_model/
    python tools/export_model.py --model yolo26m
    python tools/export_model.py --format onnx
    python tools/export_model.py --int8         # smaller/faster, slight accuracy loss

OpenVINO IR is platform independent: one export runs on Windows x86,
Intel Mac and Apple Silicon. Weights are stored as FP16 by default (half the
size); the CPU plugin still computes in FP32, so accuracy is unchanged.

The app picks up the exported model automatically (see core/model_paths.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.tracking_engine import DETECT_IMGSZ  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="yolo26s", help="weights name or .pt path (default: yolo26s)")
    parser.add_argument("--format", choices=("openvino", "onnx"), default="openvino")
    parser.add_argument(
        "--int8",
        action="store_true",
        help="INT8 quantization (OpenVINO only; downloads coco8 for calibration)",
    )
    parser.add_argument("--fp32", action="store_true", help="store FP32 weights instead of FP16 (OpenVINO)")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = Path(args.model)
    if weights.suffix != ".pt":
        weights = ROOT / f"{args.model}.pt"

    model = YOLO(str(weights))
    options = {"format": args.format, "imgsz": list(DETECT_IMGSZ)}
    if args.format == "openvino" and not args.fp32 and not args.int8:
        options["half"] = True
    if args.int8:
        if args.format != "openvino":
            parser.error("--int8 is supported only with --format openvino")
        options.update(int8=True, data="coco8.yaml")
    exported = model.export(**options)
    print(f"Exported: {exported}")


if __name__ == "__main__":
    main()
