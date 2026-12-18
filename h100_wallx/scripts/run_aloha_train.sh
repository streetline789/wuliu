#!/usr/bin/env bash
# Launch single-H100 Wall-OSS-0.5 FULL-PARAMETER fine-tuning ("全局调", 4.17B params)
# on ALOHA 3-camera parcel-sorting LeRobot v3 data (save_interval=1000, BF16 safetensors).
set -euo pipefail

export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"
ROOT="/home/jodell/wallx-parcel-sorting"
CONFIG="${1:-$ROOT/configs/aloha_parcel_walloss05.yml}"
CKPT_BASE="$ROOT/checkpoints/aloha_parcel_walloss05_fullft_v1"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$CKPT_BASE"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$ROOT/wall-x:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
# Keep FSDP2 checkpoint gather well below the 80 GiB LXD container CPU-RAM limit (~7.7s save)
export WALLX_SAVE_BF16_WEIGHTS=1
export WALLX_SKIP_OPTIMIZER_SAVE=1

cd "$ROOT/wall-x"
echo "[$(date -Is)] Starting Wall-OSS-0.5 FULL-PARAMETER fine-tuning with config: $CONFIG"
exec "$ROOT/.venv/bin/torchrun" \
    --nproc_per_node=1 \
    --master_port="${MASTER_PORT:-29511}" \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config "$CONFIG" \
    --log_to_file
