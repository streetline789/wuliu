#!/usr/bin/env bash
# ALOHA 3-camera dual-arm Wall-OSS-0.5 deployment launcher.
# Automatically opens the SSH tunnel to H100 (192.168.1.48:10022 -> 172.17.0.1:32195)
# and launches deploy_parcel_walloss05.py inside aloha_env_stable.
#
# Examples:
#   # 1. Pre-flight dry run (NO motor commands! Tests cameras + joint feedback + H100 inference):
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --dry-run
#
#   # 2. Live multi-parcel autonomous deployment (1.0x speed):
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh
#
#   # 3. Faster autonomous deployment (e.g. 1.25x speed, auto-slows to 1.0x during gripper close/open):
#   bash /home/jodell/aloha_data/parcel_sorting/run_deploy_parcel.sh --speed-scale 1.25
set -euo pipefail

H100_HOST="${H100_HOST:-192.168.1.48}"
H100_SSH_PORT="${H100_SSH_PORT:-10022}"
H100_USER="${H100_USER:-jodell}"
WS_PORT="${WS_PORT:-32195}"
BRIDGE_IP="${BRIDGE_IP:-172.17.0.1}"

if pgrep -f '^python3 (robot_server|teleop_single_gel|record_episodes_single_gel|record_episodes_parcel_rgb|record_episodes|deploy_parcel_walloss05)[.]py' >/dev/null; then
    echo "ERROR: 检测到已有采集、遥操作或部署进程正在运行，请先停止后再启动部署。" >&2
    exit 2
fi

if ! docker ps --format '{{.Names}}' | grep -qx 'aloha_env_stable'; then
    echo "ERROR: 容器 aloha_env_stable 未运行。" >&2
    exit 2
fi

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
    echo " 请先在 H100 终端启动推理服务端：" >&2
    echo "   bash /home/jodell/wallx-parcel-sorting/scripts/run_aloha_serve.sh" >&2
    echo " （若后台训练仍在运行且想立即部署最新已保存检查点，加 --stop-training）" >&2
    echo "==================================================================" >&2
    exit 3
fi

TTY_FLAG="-i"
if [[ -t 0 && -t 1 ]]; then
    TTY_FLAG="-it"
fi

exec docker exec $TTY_FLAG aloha_env_stable bash -lc \
    'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && cd /root/interbotix_ws/src/aloha/scripts && PYTHONPATH="/app/aloha_data/tacaloha:/root/interbotix_ws/src/aloha:$PWD${PYTHONPATH:+:$PYTHONPATH}" exec /usr/bin/python3 /app/aloha_data/parcel_sorting/deploy_parcel_walloss05.py --ws-url "$1" "${@:2}"' \
    bash "ws://${BRIDGE_IP}:${WS_PORT}" "$@"
