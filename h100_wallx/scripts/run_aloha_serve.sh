#!/usr/bin/env bash
# Launch Wall-OSS-0.5 WebSocket inference server on H100.
# Usage:
#   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh [CKPT_DIR] [TRAIN_CONFIG] [PORT]
set -euo pipefail
export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"

ROOT="/home/jodell/wallx-parcel-sorting"
CKPT="${1:-$ROOT/models/wall-oss-0.5}"
CFG="${2:-$CKPT/config.yml}"
PORT="${3:-32195}"

export PYTHON_BIN="$ROOT/.venv/bin/python"
export CUDA_ID="${CUDA_ID:-0}"

cd "$ROOT/wall-x"
bash scripts/run_serving.sh \
    --checkpoint-path "$CKPT" \
    --train-config-path "$CFG" \
    --port "$PORT" \
    --no-serialize-actions
