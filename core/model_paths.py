from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_model_path(model: str, *, root: Path = PROJECT_ROOT) -> str:
    """Pick the fastest available format of ``model``.

    ``model`` is either an explicit path (``.pt``, ``.onnx``, ``*_openvino_model``)
    or a bare name such as ``yolo26s``. For a bare name the order is:
    OpenVINO export (fastest on Intel CPUs) > ONNX > PyTorch ``.pt``.
    """
    candidate = Path(model)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.suffix or candidate.name.endswith("_openvino_model"):
        return str(candidate) if candidate.exists() else model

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
