#!/usr/bin/env bash
# Launch Wall-OSS-0.5 WebSocket inference server on H100 for ALOHA 3-camera parcel sorting (v2).
#
# Usage:
#   # 1. Foreground serve specific v2 checkpoint ( accepts short name e.g. 11_11412 or full path ):
#   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh 11_11412
#
#   # 2. Detached background daemon (immune to SSH disconnect, auto-replaces any existing server on port 32195):
#   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh --daemon 11_11412
set -euo pipefail

export CC="/home/jodell/wallx-parcel-sorting/.venv/bin/cc"
ROOT="/home/jodell/wallx-parcel-sorting"
CKPT_BASE="${CKPT_BASE:-$ROOT/checkpoints/aloha_parcel_walloss05_v2}"

STOP_TRAINING=0
DAEMON_MODE=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --stop-training) STOP_TRAINING=1 ;;
        --daemon|-d) DAEMON_MODE=1 ;;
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
    RAW_ARG="${POSITIONAL[0]}"
    if [[ -d "$RAW_ARG" ]]; then
        CKPT="${RAW_ARG%/}"
    elif [[ -d "$CKPT_BASE/$RAW_ARG" ]]; then
        CKPT="$CKPT_BASE/${RAW_ARG%/}"
    else
        echo "ERROR: 找不到指定检查点目录: $RAW_ARG (也未在 $CKPT_BASE 下找到)" >&2
        exit 1
    fi
else
    CKPT="$(find_latest_ckpt)"
    if [[ -z "$CKPT" ]]; then
        echo "ERROR: $CKPT_BASE 下没有找到包含 model.safetensors 的检查点！" >&2
        exit 1
    fi
fi

if [[ ! -f "$CKPT/model.safetensors" ]]; then
    echo "ERROR: 指定检查点缺少 model.safetensors: $CKPT" >&2
    exit 1
fi

PORT="${POSITIONAL[1]:-32195}"
CFG="${POSITIONAL[2]:-$CKPT/config.yml}"

# Auto-detect registered norm_key directly from normalizer_action.pth so v1/v2 never mismatch
DETECTED_NORM_KEY="$("$ROOT/.venv/bin/python" -c '
import sys, torch
p = sys.argv[1]
sd = torch.load(p, map_location="cpu", weights_only=False)
for k in sd.keys():
    if k.startswith("min."):
        print(k[4:])
        break
' "$CKPT/normalizer_action.pth" 2>/dev/null || true)"

NORM_KEY="${NORM_KEY:-${DETECTED_NORM_KEY:-$ROOT/data/aloha_parcel_lerobot_v3_v2}}"
DEFAULT_PROMPT="inspect the parcel, flip it if the barcode is facing down, hold it up briefly, and place it into the target zone"

# Stop any previous Wall-X serving process occupying this port so checkpoint hot-swap is seamless
if pgrep -f "wall_x._vendor.harrix.serving.launch_serving.*--port ${PORT}" >/dev/null || pgrep -f "wall_x._vendor.harrix.serving.launch_serving" >/dev/null; then
    echo "[切换] 检测到已有 Wall-X 推理服务在运行，正在停止旧实例以切换至 $(basename "$CKPT")..."
    pkill -TERM -f "wall_x._vendor.harrix.serving.launch_serving" || true
    for _ in {1..15}; do
        if ! pgrep -f "wall_x._vendor.harrix.serving.launch_serving" >/dev/null; then break; fi
        sleep 0.5
    done
    pkill -9 -f "wall_x._vendor.harrix.serving.launch_serving" 2>/dev/null || true
fi

if pgrep -f "wall_x/trainer/fsdp_trainer/train_fsdp.py" >/dev/null; then
    if [[ "$STOP_TRAINING" == "1" ]]; then
        echo "[信息] 正在安全停止后台训练以释放显存..."
        pkill -TERM -f "torchrun.*train_fsdp.py" || true
        pkill -TERM -f "wall_x/trainer/fsdp_trainer/train_fsdp.py" || true
        sleep 5
    else
        FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
        if [[ -n "$FREE_MIB" ]] && (( FREE_MIB < 11000 )); then
            echo "ERROR: 后台训练仍在运行且剩余显存不足 (${FREE_MIB} MiB)。" >&2
            exit 2
        fi
    fi
fi

echo "=================================================================="
echo " [Wall-OSS-0.5 v2 H100 Serving]"
echo "  Checkpoint : $CKPT"
echo "  Config     : $CFG"
echo "  Norm key   : $NORM_KEY"
echo "  Listen     : 0.0.0.0:$PORT (WebSocket, base64 JPEG + msgpack)"
echo "=================================================================="

export PYTHON_BIN="$ROOT/.venv/bin/python"
export CUDA_ID="${CUDA_ID:-0}"

cd "$ROOT/wall-x"
if [[ "$DAEMON_MODE" == "1" ]]; then
    mkdir -p "$ROOT/logs"
    LOG_FILE="$ROOT/logs/serve_v2_$(basename "$CKPT").log"
    nohup setsid bash scripts/run_serving.sh \
        --checkpoint-path "$CKPT" \
        --train-config-path "$CFG" \
        --host 0.0.0.0 \
        --port "$PORT" \
        --image-passing-mode base64 \
        --default-prompt "$DEFAULT_PROMPT" \
        --no-serialize-actions \
        --model-config.norm-key "$NORM_KEY" \
        </dev/null >"$LOG_FILE" 2>&1 &
    SPID=$!
    echo "[后台启动] PID=$SPID | 日志: $LOG_FILE"
    echo -n "[等待就绪] 正在加载模型权重至 H100..."
    for _ in {1..60}; do
        if ss -tln | awk '{print $4}' | grep -q ":${PORT}$"; then
            echo " 就绪！(0.0.0.0:${PORT})"
            exit 0
        fi
        if ! kill -0 "$SPID" 2>/dev/null; then
            echo " 启动异常退出！最后 20 行日志：" >&2
            tail -n 20 "$LOG_FILE" >&2
            exit 1
        fi
        echo -n "."
        sleep 1
    done
    echo " 超时，请检查日志: $LOG_FILE" >&2
    exit 1
fi

exec bash scripts/run_serving.sh \
    --checkpoint-path "$CKPT" \
    --train-config-path "$CFG" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --image-passing-mode base64 \
    --default-prompt "$DEFAULT_PROMPT" \
    --no-serialize-actions \
    --model-config.norm-key "$NORM_KEY"
