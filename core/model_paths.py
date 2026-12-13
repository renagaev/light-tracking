from __future__ import annotations

import sys
from pathlib import Path

from core.tracking_engine import DETECT_IMGSZ

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_model_path(model: str, *, root: Path = PROJECT_ROOT) -> str:
    """Resolve an explicit path or a local export of ``model``.

    ``model`` is either an explicit path (``.pt``, ``.onnx``, ``*_openvino_model``)
    or a bare name such as ``yolo26s``. On macOS prefer the ROI-sized Core ML
    export, then use the existing fallback order.
    """
    candidate = Path(model)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.suffix or candidate.name.endswith("_openvino_model"):
        return str(candidate) if candidate.exists() else model

    if sys.platform == "darwin":
        h, w = DETECT_IMGSZ
        rectangular = root / f"{model}-{w}x{h}.mlpackage"
        if rectangular.is_dir():
            return str(rectangular)

    for path in (
        root / f"{model}.mlpackage",
        root / f"{model}_openvino_model",
        root / f"{model}.onnx",
        root / f"{model}.pt",
    ):
        if path.exists():
            return str(path)
    # Let ultralytics download the weights by name.
    return f"{model}.pt"
