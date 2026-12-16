#!/usr/bin/env bash
set -euo pipefail
# Default matches the previous wrapper: sleep leaders and followers.
selection="${1:-all}"
case "$selection" in
  all) extra=-a ;;
  followers) extra= ;;
  *) echo '用法: bash sleep_single_gel.sh [all|followers]' >&2; exit 2 ;;
esac
if docker exec aloha_env_stable pgrep -f '^python3 .*([r]ecord_episodes_single_gel|[t]eleop_single_gel|[r]obot_server)[.]py' >/dev/null; then
  echo '请先停止采集、遥操作或推理服务，再执行休眠。' >&2
  exit 2
fi
docker exec -it aloha_env_stable bash -lc \
  'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && PYTHONPATH="/root/interbotix_ws/src/aloha${PYTHONPATH:+:$PYTHONPATH}" python3 /app/aloha_data/tacaloha/sleep_single_gel.py -r aloha_stationary ${1:+$1}' bash "$extra"
