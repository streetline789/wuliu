#!/usr/bin/env bash
# Launch single-H100 Wall-OSS-0.5 fine-tuning on ALOHA parcel-sorting LeRobot v3 data.
# Usage:
#   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_train.sh [CONFIG_PATH]
set -euo pipefail
export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"

ROOT="/home/jodell/wallx-parcel-sorting"
CONFIG="${1:-$ROOT/configs/aloha_parcel_walloss05.yml}"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT/wall-x:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT/wall-x"
echo "Starting Wall-OSS-0.5 fine-tuning with config: $CONFIG"
"$ROOT/.venv/bin/torchrun" \
    --nproc_per_node=1 \
    --master_port="${MASTER_PORT:-29511}" \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config "$CONFIG" \
    --log_to_file
