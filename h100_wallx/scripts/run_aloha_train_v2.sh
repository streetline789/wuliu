#!/usr/bin/env bash
# Launch single-H100 Wall-OSS-0.5 v2 differentiated-LR fine-tuning (76 train / 8 stratified val, 15 epochs = 14265 steps)
set -euo pipefail

export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"
ROOT="/home/jodell/wallx-parcel-sorting"
CONFIG="${1:-$ROOT/configs/aloha_parcel_walloss05_v2.yml}"
CKPT_BASE="$ROOT/checkpoints/aloha_parcel_walloss05_v2"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$CKPT_BASE"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT/wall-x:$ROOT/scripts:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export WALLX_SAVE_BF16_WEIGHTS=1
export WALLX_SKIP_OPTIMIZER_SAVE=1

cd "$ROOT/wall-x"
echo "[$(date -Is)] Starting Wall-OSS-0.5 v2 stratified fine-tuning with config: $CONFIG"
exec "$ROOT/.venv/bin/torchrun" \
    --nproc_per_node=1 \
    --master_port="${MASTER_PORT:-29512}" \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config "$CONFIG" \
    --log_to_file
