#!/usr/bin/env bash
# Interactive ALOHA 30-second dual-arm parcel barcode-finding recorder.
# Uses ONLY 3 cameras: camera_high (overhead) + camera_wrist_left + camera_wrist_right.
# Waist camera (camera_low) and GelSight tactile are DISABLED.
#
# Usage:
#   bash /home/jodell/aloha_data/parcel_sorting/record_parcel_threecam_30s.sh <条数> [右夹爪下限]
#
# Right gripper safe_min guide:
#   - 拆下 GelSight 换回普通橡胶指垫后（推荐）: -0.5169
#   - 右爪仍装着 GelSight Mini 时的保护限位: 默认 -0.3129
set -euo pipefail

count="${1:-}"
safe_min="${2:--0.3129}"
dataset=/home/jodell/aloha_data/parcel_barcode_threecam_v1

if ! [[ "$count" =~ ^[1-9][0-9]*$ ]] || ! [[ "$safe_min" =~ ^-?[0-9]+([.][0-9]+)?$ ]]; then
    echo "用法: bash $0 <条数> [右夹爪下限: 拆GelSight后全闭 -0.5169 / 装GelSight默认 -0.3129]" >&2
    exit 2
fi
if [[ ! -f "$dataset/capture_session.json" ]]; then
    echo "任务目录未初始化: $dataset" >&2
    exit 2
fi
if pgrep -f '^python3 (robot_server|teleop_single_gel|record_episodes_single_gel|record_episodes_parcel_rgb|record_episodes)[.]py' >/dev/null; then
    echo "检测到已有部署服务、遥操作或采集进程在控制机械臂，请先在原终端停止（bringup 可保留）。" >&2
    exit 2
fi

free_bytes="$(df -B1 --output=avail "$dataset" | tail -1 | tr -d ' ')"
required_bytes=$((2 * 1024 * 1024 * 1024 + count * 110 * 1024 * 1024))
if (( free_bytes < required_bytes )); then
    echo "磁盘空间不足以录制 $count 条。当前可用 $(numfmt --to=iec "$free_bytes")。" >&2
    exit 2
fi

uid="$(id -u)"
gid="$(id -g)"
restore_permissions() {
    docker exec aloha_env_stable chown -R "$uid:$gid" /app/aloha_data/parcel_barcode_threecam_v1 || true
}
trap restore_permissions EXIT

for ((i=1; i<=count; i++)); do
    before="$(find "$dataset" -maxdepth 1 -name 'episode_*.hdf5' -printf '%f\n' | sort -V | tail -1)"
    echo "================================================================="
    echo "[快递找条码 三相机(顶视+双腕, 关腰部)] 第 $i/$count 条 | 单条 30 秒 (900 步 @ 30 Hz) | 右爪下限=$safe_min"
    echo "================================================================="
    docker exec -it aloha_env_stable bash -lc \
        'source /opt/ros/humble/setup.bash && source /root/interbotix_ws/install/setup.bash && cd /root/interbotix_ws/src/aloha/scripts && PYTHONPATH="/app/aloha_data/tacaloha:/root/interbotix_ws/src/aloha:$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 /app/aloha_data/parcel_sorting/record_episodes_parcel_rgb.py -t parcel_barcode_threecam_v1 -r aloha_stationary_threecam --no_sync_preview --skip_leader_torque_prompt --right_gripper_safe_min_joint "$1"' \
        bash "$safe_min"
    restore_permissions
    after="$(find "$dataset" -maxdepth 1 -name 'episode_*.hdf5' -printf '%f\n' | sort -V | tail -1)"
    if [[ -z "$after" || "$after" == "$before" ]]; then
        echo "采集程序结束但没有生成新 HDF5；停止批量采集。" >&2
        exit 1
    fi
    while true; do
        read -r -p "给 $after 标注结果 (成功=s 纠偏成功=r 失败并当场删除=d 失败保留=f 不确定=u): " outcome
        case "$outcome" in s|r|d|f|u) break;; *) echo "请输入 s、r、d、f 或 u。";; esac
    done
    if [[ "$outcome" == "d" ]]; then
        rm -f "$dataset/$after"
        echo "已当场删除失败轨迹 $after（未写入 outcomes.csv）。"
        continue
    fi
    if [[ ! -f "$dataset/outcomes.csv" ]]; then
        printf 'episode,result,recorded_at_local\n' > "$dataset/outcomes.csv"
    fi
    printf '%s,%s,%s\n' "$after" "$outcome" "$(date '+%Y-%m-%dT%H:%M:%S%z')" >> "$dataset/outcomes.csv"
    echo "已保存 $after（结果=$outcome），继续下一条。"
done
