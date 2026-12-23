#!/usr/bin/env bash
# Safely return ALOHA arms to sleep pose over UDPv4 (avoids FastDDS SHM lock).
# Usage:
#   bash /home/jodell/aloha_data/parcel_sorting/sleep_parcel_arms.sh        # sleeps follower arms (default)
#   bash /home/jodell/aloha_data/parcel_sorting/sleep_parcel_arms.sh --all  # sleeps both follower & leader arms
set -euo pipefail

if ! docker ps --format '{{.Names}}' | grep -qx 'aloha_env_stable'; then
    echo "ERROR: 容器 aloha_env_stable 未运行。" >&2
    exit 2
fi

docker exec -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 aloha_env_stable bash -lc \
    'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && fastdds shm clean >/dev/null 2>&1 || true; exec /usr/bin/python3 /root/interbotix_ws/src/aloha/scripts/sleep.py -r aloha_stationary_threecam "$@"' \
    bash "$@"
