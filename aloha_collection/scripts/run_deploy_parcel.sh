#!/usr/bin/env bash
# ALOHA 3-camera dual-arm Wall-OSS-0.5 v2 deployment launcher.
# Automatically cleans stale FastDDS SHM zombie locks, ensures SSH tunnel to H100
# (192.168.1.48:10022 -> 172.17.0.1:32195), and runs deploy_parcel_walloss05.py over UDPv4.
#
# Examples:
#   # 1. Tier-1 HG-DAgger + Flow-DPO online leader-arm takeover collection:
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dagger
#
#   # 2. Recommended 4x10 category blind test + closed-loop HDF5 rollout recording:
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc --save-rollout
#
#   # 2. Recommended adaptive asynchronous RTC deployment (no recording):
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --rtc
#
#   # 3. Pre-flight dry run (NO motor commands):
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dry-run --rtc
set -euo pipefail

H100_HOST="${H100_HOST:-192.168.1.48}"
H100_SSH_PORT="${H100_SSH_PORT:-10022}"
H100_USER="${H100_USER:-jodell}"
WS_PORT="${WS_PORT:-32195}"
BRIDGE_IP="${BRIDGE_IP:-172.17.0.1}"

if pgrep -f '^python3 (robot_server|teleop_single_gel|record_episodes_single_gel|record_episodes_parcel_rgb|record_episodes)[.]py' >/dev/null; then
    echo "ERROR: 检测到已有采集或遥操作进程正在运行，请先停止后再启动部署。" >&2
    exit 2
fi

if ! docker ps --format '{{.Names}}' | grep -qx 'aloha_env_stable'; then
    echo "ERROR: 容器 aloha_env_stable 未运行。" >&2
    exit 2
fi

# Clean any hung deploy client & zombie FastDDS SHM locks from prior Ctrl+C exits
docker exec aloha_env_stable bash -lc 'pkill -9 -f "[d]eploy_parcel_walloss05[.]py" 2>/dev/null || true; source /opt/ros/humble/setup.bash && fastdds shm clean >/dev/null 2>&1 || true'

# Ensure SSH local port forward (172.17.0.1:32195 -> H100 127.0.0.1:32195) is active
if ! ss -tln | awk '{print $4}' | grep -qx "${BRIDGE_IP}:${WS_PORT}"; then
    echo "[隧道] 正在建立 ALOHA -> H100 (${H100_HOST}:${H100_SSH_PORT}) 免密推理隧道 (${BRIDGE_IP}:${WS_PORT})..."
    ssh -fN \
        -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=15 \
        -o ServerAliveCountMax=3 \
        -L "${BRIDGE_IP}:${WS_PORT}:127.0.0.1:${WS_PORT}" \
        -p "${H100_SSH_PORT}" \
        "${H100_USER}@${H100_HOST}"
fi

# Verify H100 WebSocket server is actually listening on the other end of the tunnel
if ! docker exec aloha_env_stable python3 -c "
import socket, sys
s = socket.create_connection(('${BRIDGE_IP}', ${WS_PORT}), timeout=3.0)
s.sendall(b'GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n')
data = s.recv(128)
s.close()
if not data:
    sys.exit(1)
" 2>/dev/null; then
    echo "==================================================================" >&2
    echo " ERROR: 已连通 H100 SSH 隧道，但 H100 上的 32195 推理服务尚未启动！" >&2
    echo " 请在 ALOHA 终端运行：" >&2
    echo "   ssh -p 10022 jodell@192.168.1.48 \"bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh --daemon 12_12363\"" >&2
    echo "==================================================================" >&2
    exit 3
fi

EXTRA_DEPLOY_ARGS=()
if [[ " $* " == *" --save-rollout "* || " $* " == *" --dagger "* ]] && [[ " $* " != *" --ckpt-tag "* ]]; then
    LIVE_CKPT="$(ssh -n -o BatchMode=yes -o ConnectTimeout=3 -p "${H100_SSH_PORT}" "${H100_USER}@${H100_HOST}" \
        "ps -ef | sed -n 's/.*--model-config[.]checkpoint-path \\([^ ]*\\).*/\\1/p' | head -n 1 | xargs -r basename" 2>/dev/null || true)"
    if [[ -n "$LIVE_CKPT" ]]; then
        echo "[录制标签] 已自动识别 H100 当前在线权重: ${LIVE_CKPT}"
        EXTRA_DEPLOY_ARGS+=(--ckpt-tag "$LIVE_CKPT")
    fi
fi

TTY_FLAG="-i"
if [[ -t 0 && -t 1 ]]; then
    TTY_FLAG="-it"
fi

exec docker exec $TTY_FLAG -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 aloha_env_stable bash -lc \
    'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && cd /root/interbotix_ws/src/aloha/scripts && PYTHONPATH="/app/aloha_data/tacaloha:/root/interbotix_ws/src/aloha:$PWD${PYTHONPATH:+:$PYTHONPATH}" exec /usr/bin/python3 /app/aloha_data/parcel_sorting/deploy_parcel_walloss05.py --ws-url "$1" "${@:2}"' \
    bash "ws://${BRIDGE_IP}:${WS_PORT}" "${EXTRA_DEPLOY_ARGS[@]}" "$@"
