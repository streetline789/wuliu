#!/usr/bin/env bash
# Launch Wall-OSS-0.5 WebSocket inference server on H100 for ALOHA 3-camera parcel sorting.
#
# Usage:
#   # Auto-pick latest saved checkpoint (stops background training first if --stop-training is passed):
#   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh [--stop-training] [CKPT_DIR] [PORT]
set -euo pipefail

export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"
ROOT="/home/jodell/wallx-parcel-sorting"
CKPT_BASE="$ROOT/checkpoints/aloha_parcel_walloss05_fullft_v1"

STOP_TRAINING=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --stop-training) STOP_TRAINING=1 ;;
        *) POSITIONAL+=("$arg") ;;
    esac
done

find_latest_ckpt() {
    for d in "$CKPT_BASE"/*/; do
        if [[ -f "${d}model.safetensors" ]]; then echo "${d%/}"; fi
    done | awk -F/ '{
        split($NF, a, "_");
        step = (length(a) >= 2 ? a[2] : -1);
        printf "%010d %s\n", step, $0
    }' | sort -n | tail -n 1 | cut -d' ' -f2-
}

if [[ ${#POSITIONAL[@]} -ge 1 && -n "${POSITIONAL[0]}" ]]; then
    CKPT="${POSITIONAL[0]}"
else
    CKPT="$(find_latest_ckpt)"
    if [[ -z "$CKPT" ]]; then
        echo "ERROR: $CKPT_BASE 下还没有已保存完成的检查点 (model.safetensors)！" >&2
        echo "请先确认训练已到达首个保存点 (Step 1000 -> 0_999，或 Step 2000 -> 1_1999)。" >&2
        exit 1
    fi
fi

if [[ ! -f "$CKPT/model.safetensors" ]]; then
    echo "ERROR: 指定检查点缺少 model.safetensors: $CKPT" >&2
    exit 1
fi

PORT="${POSITIONAL[1]:-32195}"
CFG="${POSITIONAL[2]:-$CKPT/config.yml}"
NORM_KEY="${NORM_KEY:-$ROOT/data/aloha_parcel_lerobot_v3}"
DEFAULT_PROMPT="inspect the parcel, flip it if the barcode is facing down, hold it up briefly, and place it into the target zone"

# Check if training is currently occupying GPU VRAM (~79.6 GiB / 81.5 GiB)
if pgrep -f "wall_x/trainer/fsdp_trainer/train_fsdp.py" >/dev/null; then
    if [[ "$STOP_TRAINING" == "1" ]]; then
        echo "[信息] 已确认存在完整检查点 ($CKPT)，正在安全停止后台训练以释放显存..."
        pkill -TERM -f "torchrun.*train_fsdp.py" || true
        pkill -TERM -f "wall_x/trainer/fsdp_trainer/train_fsdp.py" || true
        sleep 5
    else
        FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
        if [[ -n "$FREE_MIB" ]] && (( FREE_MIB < 11000 )); then
            echo "==================================================================" >&2
            echo " [提示] 后台训练仍在运行，当前剩余显存仅 ${FREE_MIB} MiB（推理需 ~8.5 GiB）。" >&2
            echo " 当前最新可用检查点: $CKPT" >&2
            echo " 若要立即用该检查点启动部署服务，请加上 --stop-training 参数：" >&2
            echo "   bash $ROOT/scripts/run_aloha_serve.sh --stop-training" >&2
            echo "==================================================================" >&2
            exit 2
        fi
    fi
fi

echo "=================================================================="
echo " [Wall-OSS-0.5 H100 Serving]"
echo "  Checkpoint : $CKPT"
echo "  Config     : $CFG"
echo "  Norm key   : $NORM_KEY"
echo "  Listen     : 0.0.0.0:$PORT (WebSocket, base64 JPEG + msgpack)"
echo "=================================================================="

export PYTHON_BIN="$ROOT/.venv/bin/python"
export CUDA_ID="${CUDA_ID:-0}"

cd "$ROOT/wall-x"
exec bash scripts/run_serving.sh \
    --checkpoint-path "$CKPT" \
    --train-config-path "$CFG" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --image-passing-mode base64 \
    --default-prompt "$DEFAULT_PROMPT" \
    --no-serialize-actions \
    --model-config.norm-key "$NORM_KEY"
