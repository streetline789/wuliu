#!/usr/bin/env bash
# Launch ALOHA bringup with ONLY 3 cameras (camera_high + left/right wrist D405).
# Waist camera (camera_low D435F) is NOT started.
set -euo pipefail
docker exec aloha_env_stable bash -c 'pkill -f "__node:=[p]review_cam" 2>/dev/null || true' >/dev/null 2>&1 || true
docker exec -it aloha_env_stable bash -lc 'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && ros2 launch aloha aloha_bringup.launch.py robot:=aloha_stationary_threecam'
