#!/usr/bin/env bash
# Launch single-H100 Wall-OSS-0.5 FULL-PARAMETER fine-tuning ("全局调", 4.17B params)
# on ALOHA 3-camera parcel-sorting LeRobot v3 data, with automatic pruning of old
# optimizer.pt files (preserving model.safetensors across all saved checkpoints).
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

# Background helper: once >=2 complete checkpoints exist, remove optimizer.pt from older ones
# so disk stays well under 100 GB while keeping ALL model.safetensors checkpoints!
(
  while true; do
    sleep 60
    mapfile -t COMPLETE_DIRS < <(
      for d in "$CKPT_BASE"/*/; do
        [[ -f "${d}model.safetensors" ]] && echo "${d%/}"
      done | sort -V
    )
    n="${#COMPLETE_DIRS[@]}"
    if (( n >= 2 )); then
      for (( i=0; i<n-1; i++ )); do
        old_opt="${COMPLETE_DIRS[$i]}/optimizer.pt"
        if [[ -f "$old_opt" ]]; then
          rm -f "$old_opt"
          echo "[pruner] Removed old optimizer state: $old_opt (kept model.safetensors)"
        fi
      done
    fi
  done
) &
PRUNER_PID=$!
trap 'kill "$PRUNER_PID" 2>/dev/null || true' EXIT

cd "$ROOT/wall-x"
echo "[$(date -Is)] Starting Wall-OSS-0.5 FULL-PARAMETER fine-tuning with config: $CONFIG"
"$ROOT/.venv/bin/torchrun" \
    --nproc_per_node=1 \
    --master_port="${MASTER_PORT:-29511}" \
    wall_x/trainer/fsdp_trainer/train_fsdp.py \
    --config "$CONFIG" \
    --log_to_file
