"""Measure the app's tracking loop without pacing, camera, Tk or OSC.

    python tools/benchmark_detector.py yolo26s.mlpackage yolo26s-640x256.mlpackage
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.calibration import CalibrationController  # noqa: E402
from core.model_paths import resolve_model_path  # noqa: E402
from core.tracking_engine import TrackingEngine  # noqa: E402


def benchmark(model: str, frame: np.ndarray, runs: int) -> None:
    engine = TrackingEngine(model_path=resolve_model_path(model))
    h, w = engine.input_hw
    print(f"{Path(engine.model_path).name}  {w}x{h}", flush=True)
    for i in range(10):
        engine.process(frame, fps=0.0, frame_index=i)
    samples = []
    for i in range(runs):
        start = perf_counter()
        state = engine.process(frame, fps=0.0, frame_index=i + 10)
        samples.append((perf_counter() - start) * 1000)
    p50, p95 = np.percentile(samples, [50, 95])
    target = CalibrationController().build_target_state(state)
    print(f"  {1000 / np.mean(samples):.1f} fps, p50 {p50:.2f} ms, p95 {p95:.2f} ms")
    print(f"  people {len(state.person_boxes or [])}, screens {len(state.tv_boxes)}, "
          f"center {state.scene_center}, target {target.target_point}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", default=["yolo26s"])
    parser.add_argument("--image", default=str(ROOT / "sample.png"))
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    frame = cv2.imread(args.image)
    if frame is None:
        parser.error(f"cannot read {args.image}")
    for model in args.models:
        benchmark(model, frame, args.runs)


if __name__ == "__main__":
    main()
