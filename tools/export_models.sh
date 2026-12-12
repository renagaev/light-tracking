#!/usr/bin/env bash
# Export all YOLO models to OpenVINO (FP16) for Windows, Intel Mac and Apple Silicon.
#
#   tools/export_models.sh
#
# Creates .venv-export (torch + ultralytics, export only), exports every model in
# MODELS to <model>_openvino_model/, then checks each export against the .pt
# weights on sample.png. The app itself needs only requirements.txt (no torch).
set -euo pipefail

cd "$(dirname "$0")/.."

VENV=.venv-export
PYTHON_VERSION=3.12
# yolo26n is not listed: it misses the stage TVs, so the scene centre is never found.
MODELS=(yolo26s)

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi

# Corporate TLS inspection: trust the same CA bundle as Node/npm.
if [[ -n "${NODE_EXTRA_CA_CERTS:-}" && -z "${SSL_CERT_FILE:-}" ]]; then
    export SSL_CERT_FILE="$NODE_EXTRA_CA_CERTS"
fi

[[ -d "$VENV" ]] || uv venv -p "$PYTHON_VERSION" "$VENV"
# onnx/onnxslim: ultralytics tries to pip-install them during export, but uv venvs have no pip.
uv pip install -p "$VENV" -r requirements-export.txt onnx onnxslim

for model in "${MODELS[@]}"; do
    echo "== export $model"
    "$VENV/bin/python" tools/export_model.py --model "$model"
done

if [[ -f sample.png ]]; then
    for model in "${MODELS[@]}"; do
        echo "== compare $model"
        "$VENV/bin/python" tools/compare_detectors.py sample.png --model "$model"
    done
else
    echo "sample.png not found, skipping comparison"
fi
