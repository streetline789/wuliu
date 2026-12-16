#!/usr/bin/env python3

import argparse
import math
from aloha.real_env import get_action, make_real_env
from aloha.robot_utils import (
    disable_gravity_compensation,
    enable_gravity_compensation,
    FOLLOWER_GRIPPER_JOINT_CLOSE,
    FOLLOWER_GRIPPER_JOINT_OPEN,
    FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN,
    get_arm_gripper_positions,
    ImageRecorder,
    LEADER_GRIPPER_CLOSE_THRESH,
    LEADER_GRIPPER_JOINT_OPEN,
    LEADER_GRIPPER_JOINT_MID,
    load_yaml_file,
    move_arms,
    move_grippers,
    START_ARM_POSE,
    torque_off,
    torque_on,
)
from single_gel_gripper_safety import MAX_GRIPPER_SPEED_RAD_S, slew_toward
from leader_exit_torque import offer_leader_torque_release
from leader_start_sanity import verify_start_feedback
import cv2
import h5py
import json
from interbotix_common_modules.common_robot.robot import (
    create_interbotix_global_node,
    robot_shutdown,
    robot_startup,
)
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
import numpy as np
import os
from pathlib import Path
import rclpy
import time
from typing import Dict, List
from tqdm import tqdm

from tactile_reader import TactileReader
from tactile_sync import OUT_DIR as SYNC_OUT_DIR, render_sync_view, save_jpeg


def shutdown_ros_once():
    if rclpy.ok():
        robot_shutdown()


def opening_ceremony(robots: Dict[str, InterbotixManipulatorXS], gravity_compensation: bool, dt: float) -> None:
    """
    Move all leader-follower pairs of robots to a starting pose for demonstration.

    :param robots: Dictionary of robots with robot names as keys.
    :param gravity_compensation: Boolean flag to enable gravity compensation for the leader robots.
    :param dt: Duration for each step in seconds.
    """
    # Separate leader and follower robots based on naming conventions
    leader_bots = {name: bot for name,
                   bot in robots.items() if "leader" in name}
    follower_bots = {name: bot for name,
                     bot in robots.items() if "follower" in name}

    # Initialize an empty list to store matched pairs of leader and follower robots
    pairs = []

    # Create dictionaries mapping suffixes to leader and follower robots
    leader_suffixes = {name.split('_', 1)[1]: bot for name, bot in leader_bots.items()}
    follower_suffixes = {name.split('_', 1)[1]: bot for name, bot in follower_bots.items()}

    # Pair leader and follower robots based on matching suffixes
    for suffix, leader_bot in leader_suffixes.items():
        if suffix in follower_suffixes:
            # If matching follower exists, pair it with the leader
            follower_bot = follower_suffixes.pop(suffix)
            pairs.append((leader_bot, follower_bot))
        else:
            # Raise an error if there’s an unmatched leader suffix
            raise ValueError(f"Unmatched leader suffix '{suffix}' found. Every leader should have a corresponding follower with the same suffix.")

    # Check if any unmatched followers remain after pairing
    if follower_suffixes:
        unmatched_suffixes = ', '.join(follower_suffixes.keys())
        raise ValueError(f"Unmatched follower suffix(es) found: {unmatched_suffixes}. Every follower should have a corresponding leader with the same suffix.")

    # Ensure at least one leader-follower pair was created
    if not pairs:
        raise ValueError("No valid leader-follower pairs found in the robot dictionary.")


    # Check joint feedback before enabling torque or commanding the reset.
    # A multi-turn encoder error must not become a four-second arm trajectory.
    verify_start_feedback(robots, START_ARM_POSE[:6])

    # Initialize each pair by setting their operating modes and moving to start positions
    for leader_bot, follower_bot in pairs:
        # Reboot and configure follower's gripper motor
        follower_bot.core.robot_reboot_motors("single", "gripper", True)
        follower_bot.core.robot_set_operating_modes("group", "arm", "position")
        follower_bot.core.robot_set_operating_modes(
            "single", "gripper", "current_based_position")
        follower_bot.core.robot_set_motor_registers(
            "single", "gripper", "current_limit", 300)

        # Set leader robot's operating modes for arm and gripper
        leader_bot.core.robot_set_operating_modes("group", "arm", "position")
        leader_bot.core.robot_set_operating_modes(
            "single", "gripper", "position")

        # Enable torque for both leader and follower robots
        torque_on(follower_bot)
        torque_on(leader_bot)

        # Move both leader and follower robots to the starting arm position
        start_arm_qpos = START_ARM_POSE[:6]
        move_arms(
            bot_list=[leader_bot, follower_bot],
            target_pose_list=[start_arm_qpos] * 2,
            moving_time=4.0,
            dt=dt,
        )

        # Move both leader and follower grippers to the starting position
        move_grippers(
            [leader_bot, follower_bot],
            # Single-GelSight hardware: never close an empty follower gripper
            # during reset. The old close pose was calibrated for two pads.
            [LEADER_GRIPPER_JOINT_MID, FOLLOWER_GRIPPER_JOINT_OPEN],
            moving_time=0.5,
            dt=dt,
        )

    # Prepare to start data collection by disabling leader gripper torque and waiting for input
    for leader_bot in leader_bots.values():
        leader_bot.core.robot_torque_enable("single", "gripper", False)

    print("Close the grippers to start")

    # Wait for all leader grippers to close as an indication to start
    pressed = False
    while rclpy.ok() and not pressed:
        # Check if all leader grippers are closed
        pressed = all(
            get_arm_gripper_positions(leader_bot) < LEADER_GRIPPER_CLOSE_THRESH
            for leader_bot in leader_bots.values()
        )
        time.sleep(dt / 10)

    # The start gesture requires closed leader grippers while followers are
    # open. Executing that pose immediately caused an abrupt follower close.
    # Wait until both leaders are released near their open position.
    reopen_threshold = LEADER_GRIPPER_JOINT_OPEN - 0.15
    print("Release both leader grippers near open to begin; followers remain open")
    while rclpy.ok() and not all(
        get_arm_gripper_positions(leader_bot) >= reopen_threshold
        for leader_bot in leader_bots.values()
    ):
        time.sleep(dt / 10)

    # Enable gravity compensation or turn off torque based on the parameter
    for leader_bot in leader_bots.values():
        if gravity_compensation:
            enable_gravity_compensation(leader_bot)
        else:
            torque_off(leader_bot)

    print("Started!")


def get_camera_names(config: Dict) -> List[str]:
    """Returns camera names in the configured recording order."""
    return [
        camera["name"]
        for camera in config.get("cameras", {}).get("camera_instances", [])
    ]


def print_image_diagnosis(data_dict: Dict[str, List], camera_names: List[str]) -> bool:
    """Report saved fresh frames separately from recording rows."""
    if not camera_names:
        return True
    sync_ok = np.asarray(data_dict["/observations/image_sync_ok"], dtype=bool)
    bad = int(np.count_nonzero(~sync_ok))
    healthy = bad == 0
    print("Camera snapshot flags bad: %d/%d (fresh-frame reuse checked below)" % (bad,len(sync_ok)))
    for cam_name in camera_names:
        counts = np.asarray(data_dict[f"/observations/image_frame_counts/{cam_name}"],dtype=np.int64)
        stamps = np.asarray(data_dict[f"/observations/image_timestamps/{cam_name}"],dtype=np.float64)
        reused = np.asarray(data_dict[f"/observations/image_reused/{cam_name}"],dtype=bool)
        valid = stamps[np.isfinite(stamps)]
        fresh_count = len(np.unique(valid))
        span = float(valid[-1]-valid[0]) if len(valid)>1 else 0.0
        fresh_fps = (fresh_count-1)/span if span>0 else 0.0
        row_fps = (len(valid)-1)/span if span>0 else 0.0
        max_gap = float(np.max(np.diff(valid))) if len(valid)>1 else 0.0
        reused_count = int(np.count_nonzero(reused))
        jumps = int(np.count_nonzero(np.diff(counts)>1)) if len(counts)>1 else 0
        if reused_count or not np.all(np.isfinite(stamps)) or np.any(np.diff(valid)<0):
            healthy = False
        print(f"{cam_name}: reused={reused_count}, count_jump_events={jumps}, "
              f"fresh_frames={fresh_count}/{len(stamps)}, fresh_frame_fps={fresh_fps:.2f}, "
              f"record_rows_fps={row_fps:.2f}, max_source_gap={max_gap:.3f}s")
    return healthy


def summarize_control_phases(phase_history):
    """Summarize monotonic software timing; these are not sensor timestamps."""
    phases = np.asarray(phase_history, dtype=np.float64)
    if phases.ndim != 2 or phases.shape[1] != 8 or len(phases) < 2:
        raise ValueError("Expected at least two rows of eight monotonic timestamps")

    def stats_ms(values):
        values = np.asarray(values, dtype=np.float64) * 1000.0
        return {"median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": float(np.max(values))}

    intervals = np.diff(phases[:, 0])
    names = ["tactile_read", "diagnostic_output", "action_read", "env_step",
             "bookkeeping", "sync_preview", "sleep"]
    return {
        "observed_control_fps": float(1.0 / np.mean(intervals)),
        "control_interval_ms": stats_ms(intervals),
        "intervals_over_100ms": int(np.count_nonzero(intervals > 0.1)),
        "phases_ms": {name: stats_ms(phases[:, i+1] - phases[:, i])
                      for i, name in enumerate(names)},
        "between_rows_ms": stats_ms(phases[1:, 0] - phases[:-1, 7]),
    }


def capture_one_episode(
    max_timesteps: int,
    dataset_dir: str,
    dataset_name: str,
    overwrite: bool,
    torque_base: bool = False,
    gravity_compensation: bool = False,
    config: Dict = None,
    tactile_config: Dict = None,
    right_gripper_safe_min_joint: float = None,
    skip_leader_torque_prompt: bool = False,
) -> bool:
    """
    Capture one episode of robot teleoperation data and save it to a dataset file.

    :param max_timesteps: Maximum number of timesteps to capture in the episode.
    :param dataset_dir: Directory where the dataset will be saved.
    :param dataset_name: Name of the dataset file to create.
    :param overwrite: If True, overwrite existing dataset file if it exists.
    :param torque_base: Flag to enable base torque during recording.
    :param gravity_compensation: Enable gravity compensation on leader robots.
    :param config: Configuration dictionary containing robot and camera settings.
    :return: True if data collection is successful; False if data quality is low.
    """
    # Determine if the robot has a mobile base and set the control frequency
    IS_MOBILE = config.get("base", False)
    target_fps = config.get("fps", 30)
    DT = 1 / target_fps
    camera_names = get_camera_names(config)
    camera_sync_timeout = float(
        config.get("camera_sync_timeout", max(0.2, DT * 5)))
    strict_camera_sync = bool(config.get("strict_camera_sync", False))

    # Initialize the ROS node and robot environment
    node = create_interbotix_global_node("aloha")
    env = make_real_env(
        node=node,
        setup_robots=False,
        setup_base=IS_MOBILE,
        torque_base=torque_base,
        config=config,
    )
    robot_startup(node)

    # ---- 触觉传感器初始化 ----
    tactile_cfg = tactile_config or {}
    tactile_ports = {}
    if tactile_cfg.get("left_port"):
        tactile_ports["left"] = tactile_cfg["left_port"]
    if tactile_cfg.get("right_port"):
        tactile_ports["right"] = tactile_cfg["right_port"]
    tactile_enabled = (bool(tactile_ports) or bool(tactile_cfg.get("mock", False))
                       or bool(tactile_cfg.get("gelsight", False)))
    tactile_rows = int(tactile_cfg.get("rows", 16))
    tactile_cols = int(tactile_cfg.get("cols", 32))
    # GelSight 是 UVC 相机, 出的是**图像**而不是 16x32 点阵。
    # 所以它走 observations/images/, 和四路 RealSense 共用同一套
    # JPEG 压缩 + 补零 + compress_len 记账流程(读取端本来就是泛化的)。
    # 不传 --tactile_gelsight 时这条路径完全不生效, 老行为一字不变。
    tactile_is_image = bool(tactile_cfg.get("gelsight", False))
    tactile_reader = None
    if tactile_enabled:
        if tactile_is_image:
            # 延迟导入: 万一 gelsight_reader.py 不在, 只影响这条新路径
            from gelsight_reader import GelSightReader, SERIALS
            tactile_reader = GelSightReader(
                ports={"left": SERIALS["left"]},  # one undamaged left-finger Mini
                mock=bool(tactile_cfg.get("mock", False)),
                width=int(tactile_cfg.get("width", 640)),
                height=int(tactile_cfg.get("height", 480)),
                fps=float(tactile_cfg.get("fps", 15.0)),
            )
        else:
            tactile_reader = TactileReader(
                ports=tactile_ports,
                rows=tactile_rows,
                cols=tactile_cols,
                mock=bool(tactile_cfg.get("mock", False)) or not tactile_ports,
            )
        tactile_reader.start()
        if tactile_is_image:
            print(
                f"[触觉] GelSight 模式: mock={tactile_reader.mock} "
                f"{tactile_reader.width}x{tactile_reader.height} "
                f"串号={tactile_reader.ports}"
            )
        else:
            print(
                f"[触觉] 已启动: mock={tactile_reader.mock} "
                f"rows={tactile_rows} cols={tactile_cols} ports={list(tactile_ports)}"
            )
    else:
        print("[触觉] 未启用 (无 --tactile_* 参数)")

    # 实际会产生的传感器名(mock 固定左右两个; 真串口按已接的端口)
    if tactile_reader is not None:
        tactile_names = (
            ["left", "right"] if tactile_reader.mock else list(tactile_reader.ports.keys())
        )
    else:
        tactile_names = []

    # GelSight 走图像通道时的数据集名(非图像模式为空)
    tactile_image_names = (
        [f"tactile_{n}" for n in tactile_names] if (tactile_reader is not None
                                                    and tactile_is_image) else []
    )
    # 所有需要压缩/补零的图像数据集 = 相机 + 图像形态触觉
    all_image_names = list(camera_names) + tactile_image_names

    # Set up the dataset file path and handle overwrites
    if not os.path.isdir(dataset_dir):
        os.makedirs(dataset_dir)
    dataset_path = os.path.join(dataset_dir, dataset_name)
    if os.path.isfile(dataset_path) and not overwrite:
        print(
            f"Dataset already exists at {dataset_path}\nHint: Set overwrite to True.")
        exit()

    # Move robots to starting position and wait for user to start
    opening_ceremony(
        env.robots, gravity_compensation=gravity_compensation, dt=DT)

    # Begin data collection
    if camera_names:
        print(
            f"Camera metadata recording enabled: {camera_names}, "
            f"strict_sync={strict_camera_sync}, timeout={camera_sync_timeout:.3f}s"
        )
    initial_image_frame_counts = (
        env.get_image_frame_counts() if camera_names else {}
    )
    ts = env.reset(
        fake=True,
        wait_for_new_images=bool(camera_names),
        last_image_frame_counts=initial_image_frame_counts,
        image_timeout=camera_sync_timeout,
    )
    if camera_names and not ts.observation.get("image_sync_ok", False):
        print(
            "Timed out waiting for initial camera frames: "
            f"missing={ts.observation.get('image_sync_missing', [])}, "
            f"stale={ts.observation.get('image_sync_stale', [])}"
        )
        if tactile_reader is not None:
            tactile_reader.stop()
        # A previous torque-off request may not have taken effect on a faulty
        # motor bus. Ask separately for supported release before ROS shutdown.
        offer_leader_torque_release(
            {name: bot for name, bot in env.robots.items() if "leader" in name},
            torque_off,
        )
        shutdown_ros_once()
        return False

    last_image_frame_counts = ts.observation.get("image_frame_counts", {})
    timesteps = [ts]
    actions = []
    actual_dt_history = []
    phase_history = []
    preview_history = []
    start_time = time.time()

    # 触觉记录 + 时间戳 + 同步可视化
    tactile_left_list = []
    tactile_right_list = []
    tactile_left_ts_list = []
    tactile_right_ts_list = []
    tactile_frame_meta = {side: {key: [] for key in ("frame_counts", "source_frame_counts", "age_ms")}
                          for side in tactile_names}
    tactile_missing_frames = 0
    wrist_cam_left = next(
        (n for n in camera_names if "wrist_left" in n), "camera_wrist_left")
    wrist_cam_right = next(
        (n for n in camera_names if "wrist_right" in n), "camera_wrist_right")
    sync_fps = 15.0
    sync_preview_enabled = bool(config.get("sync_preview_enabled", True))
    phase_columns = ["loop_start", "tactile_end", "diagnostics_end", "action_read_end",
                     "env_step_end", "bookkeeping_end", "preview_end", "loop_end"]
    print("[recording] sync preview enabled: %s" % sync_preview_enabled, flush=True)
    last_sync = 0.0

    # 本集采集的绝对起始时间(Unix epoch 秒), 供跨集/跨场次时间同步
    episode_started_at_unix = time.time()

    # Capture timesteps and actions in a loop
    follower_order = [name for name in env.robots if "follower" in name]
    if follower_order != ["follower_left", "follower_right"]:
        raise RuntimeError(f"Unexpected follower order: {follower_order}")
    right_gripper_idx = 13
    safe_min_normalized = FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN(
        right_gripper_safe_min_joint)
    max_gripper_step_normalized = (
        MAX_GRIPPER_SPEED_RAD_S * DT /
        (FOLLOWER_GRIPPER_JOINT_OPEN - FOLLOWER_GRIPPER_JOINT_CLOSE)
    )
    right_gripper_last_command = float(ts.observation["qpos"][right_gripper_idx])
    for t in tqdm(range(max_timesteps)):
        m0 = time.monotonic()
        t0 = time.time()
        # 抓当前状态的触觉帧(与 (state_i, action_i) 对齐)
        if tactile_reader is not None:
            if hasattr(tactile_reader, "get_latest_with_metadata"):
                latest, frame_meta = tactile_reader.get_latest_with_metadata()
            else:
                latest, frame_meta = tactile_reader.get_latest(), {}
            for side in tactile_names:
                meta = frame_meta.get(side, {})
                tactile_frame_meta[side]["frame_counts"].append(meta.get("frame_count", -1))
                tactile_frame_meta[side]["source_frame_counts"].append(meta.get("source_frame_count", -1))
                tactile_frame_meta[side]["age_ms"].append(meta.get("age_ms", float("nan")))
            # 注意: 不能用 latest["left"] —— 设备掉线时该键不存在,
            # 老写法会 KeyError 把整场采集直接搞崩。GelSight 是 UVC 相机,
            # 挂在 3 层 USB 2.0 hub 链上, 2026-09-28 已经整体掉线过一次。
            for _n, _lst, _tsl in (
                    ("left", tactile_left_list, tactile_left_ts_list),
                    ("right", tactile_right_list, tactile_right_ts_list)):
                if _n not in tactile_names:
                    continue
                _entry = latest.get(_n)
                if _entry is None:
                    tactile_missing_frames += 1
                    if _lst:
                        # 用上一帧顶上, 保证和 max_timesteps 长度对齐
                        _lst.append(_lst[-1])
                        _tsl.append(_tsl[-1])
                    elif tactile_is_image:
                        # 一帧都没出过: 补零图占位(事后按缺失比例丢弃本场)
                        _lst.append(np.zeros(
                            (int(tactile_cfg.get("height", 480)),
                             int(tactile_cfg.get("width", 640)), 3), np.uint8))
                        _tsl.append(float("nan"))
                else:
                    _lst.append(_entry[1].copy())
                    _tsl.append(_entry[0])
        m_tactile = time.monotonic()
        if tactile_reader is not None and t % 50 == 0:
            _recent_stamps = np.asarray(tactile_left_ts_list[-50:], dtype=np.float64)
            _new_frames = len(np.unique(_recent_stamps[np.isfinite(_recent_stamps)]))
            _ages = tactile_frame_meta["left"]["age_ms"]
            _latest_age = float(_ages[-1]) if _ages else float("nan")
            try:
                _sh = float(env.get_qpos()[8])
            except Exception:
                _sh = float('nan')
            print(f'[触觉] 第{t:>3}步  最近50步新帧 {_new_frames:>2}  '
                  f'最新帧延迟 {_latest_age:.1f}ms  右肩 {_sh:+.3f}', flush=True)
        m_diagnostics = time.monotonic()
        action = np.asarray(get_action(env.robots), dtype=np.float64).copy()
        # The left arm is idle in this task. Prevent accidental closing.
        # Keep the right finger from reaching the remaining GelSight pad.
        # Clip the *saved action* so HDF5 matches what env.step executes.
        desired_right_gripper = float(np.clip(
            action[right_gripper_idx], safe_min_normalized, 1.0))
        action[right_gripper_idx] = np.clip(
            slew_toward(desired_right_gripper, right_gripper_last_command,
                        max_gripper_step_normalized),
            safe_min_normalized, 1.0)
        right_gripper_last_command = float(action[right_gripper_idx])
        m_action = time.monotonic()
        t1 = time.time()
        ts = env.step(
            action,
            wait_for_new_images=bool(camera_names) and strict_camera_sync,
            last_image_frame_counts=last_image_frame_counts,
            image_timeout=camera_sync_timeout,
        )
        t2 = time.time()
        m_step = time.monotonic()
        if camera_names:
            last_image_frame_counts = ts.observation.get(
                "image_frame_counts", last_image_frame_counts)
        timesteps.append(ts)
        actions.append(action)
        actual_dt_history.append([t0, t1, t2])
        m_bookkeeping = time.monotonic()
        preview_rendered = False
        # 同步可视化(节流): 腕部相机 + 触觉热力图, 统一时间戳
        if (sync_preview_enabled and tactile_reader is not None
                and time.time() - last_sync >= 1.0 / sync_fps):
            preview_rendered = True
            last_sync = time.time()
            obs_images = ts.observation["images"]
            latest = tactile_reader.get_latest()
            img = render_sync_view(
                obs_images.get(wrist_cam_left),
                obs_images.get(wrist_cam_right),
                latest.get("left", (time.time(), None))[1],
                latest.get("right", (time.time(), None))[1],
                time.time(),
            )
            save_jpeg(img, os.path.join(SYNC_OUT_DIR, "tactile_sync.jpg"))
        m_preview = time.monotonic()
        time.sleep(max(0, DT - (time.monotonic() - m0)))
        m_end = time.monotonic()
        phase_history.append([m0, m_tactile, m_diagnostics, m_action, m_step,
                              m_bookkeeping, m_preview, m_end])
        preview_history.append(preview_rendered)
    recording_loop_ended_at_unix = time.time()
    print(f"Avg fps: {max_timesteps / (recording_loop_ended_at_unix - start_time)}")

    # End teleoperation and handle torque/gravity settings
    for name, robot in {name: bot for name, bot in env.robots.items() if "leader" in name}.items():
        if gravity_compensation:
            disable_gravity_compensation(robot)
        else:
            torque_on(robot)

    # Open grippers on follower robots
    follower_bots = {name: bot for name,
                     bot in env.robots.items() if "follower" in name}
    for name, bot in follower_bots.items():
        bot.core.robot_set_operating_modes("single", "gripper", "position")

    move_grippers(
        list(follower_bots.values()),
        [FOLLOWER_GRIPPER_JOINT_OPEN] * len(follower_bots),
        moving_time=0.5,
        dt=DT,
    )

    # The recorder deliberately re-enabled both leaders above. Closing ROS
    # does not undo that setting. Release each arm only after support.
    if skip_leader_torque_prompt:
        print("[遥臂力矩] 已跳过 10s 释放等待；遥臂保持当前力矩，直接保存。", flush=True)
    else:
        offer_leader_torque_release(
            {name: bot for name, bot in env.robots.items() if "leader" in name},
            torque_off,
        )

    # Preserve diagnostics even when the existing quality gate rejects the episode.
    timing_report = summarize_control_phases(phase_history)
    timing_report.update({"episode_name": dataset_name,
                          "sync_preview_enabled": sync_preview_enabled,
                          "phase_columns": phase_columns,
                          "timestamp_semantics": "monotonic software timing, not exposure or hardware sampling",
                          "phase_timestamps": phase_history,
                          "preview_rendered": preview_history})
    print("[timing] control_fps=%.2f interval_p95_ms=%.1f interval_max_ms=%.1f gaps_over_100ms=%d"
          % (timing_report["observed_control_fps"], timing_report["control_interval_ms"]["p95"],
             timing_report["control_interval_ms"]["max"], timing_report["intervals_over_100ms"]), flush=True)
    for phase_name, phase_stats in timing_report["phases_ms"].items():
        print("[timing] %s median_ms=%.2f p95_ms=%.2f max_ms=%.2f"
              % (phase_name, phase_stats["median"], phase_stats["p95"], phase_stats["max"]), flush=True)
    try:
        timing_dir = os.path.join(dataset_dir, "_recording_diagnostics")
        os.makedirs(timing_dir, exist_ok=True)
        timing_path = os.path.join(timing_dir, "%s_timing_%d.json" % (dataset_name, time.time_ns()))
        with open(timing_path + ".tmp", "w", encoding="utf-8") as timing_file:
            json.dump(timing_report, timing_file, ensure_ascii=False)
        os.replace(timing_path + ".tmp", timing_path)
        print("[timing] saved " + timing_path, flush=True)
    except OSError as timing_error:
        print("[timing] could not save JSON report: %s" % timing_error, flush=True)

    # 触觉缺帧检查: 设备掉线时上面的循环用重复帧顶上并记账。
    # 缺失太多 -> 这一场的触觉数据不可信 -> 和 freq_mean 过低同样处理, 丢弃本场。
    if tactile_reader is not None and tactile_missing_frames > 0:
        _need = max(max_timesteps * max(len(tactile_names), 1), 1)
        _ratio = tactile_missing_frames / float(_need)
        print(f"\n[触觉] ⚠️ 缺帧 {tactile_missing_frames}/{_need} "
              f"({_ratio * 100:.1f}%) —— 设备可能掉线")
        if _ratio > 0.02:
            print("[触觉] 缺失超过 2%, 本场触觉数据不可信, 丢弃本 episode。"
                  "请检查 USB 连接 —— 这两个 GelSight 目前挂在 3 层 USB 2.0 "
                  "hub 链上(1-1.1.1.2 / 1-1.1.1.4), 2026-09-28 出现过一次 "
                  "-EPROTO 整体掉线。\n\n\n")
            if tactile_reader is not None:
                tactile_reader.stop()
            shutdown_ros_once()
            return False

    # ============================================================
    # 触觉【卡住】检查 (2026-09-30 新增)
    # ------------------------------------------------------------
    # 上面那个 tactile_missing_frames 只在设备掉线(latest 里没有这个键)
    # 时才计数。传感器卡住但仍在出帧的情况它看不见 —— 2026-09-30 的
    # episode_0 就是这样: 右路 750 帧全是同一张图、时间戳全同一个值,
    # 缺帧计数却是 0, 于是坏数据被静默保存了。
    #
    # 这里补一个独立检查: 唯一时间戳比例 + 时间跨度。
    # 正常情况唯一时间戳约 34%% (GelSight 约 9.4fps 录到 30fps 时间轴上),
    # 卡住时唯一值 = 1。
    # ============================================================
    if tactile_reader is not None:
        for _n, _tsl in (("left", tactile_left_ts_list),
                         ("right", tactile_right_ts_list)):
            if _n not in tactile_names or len(_tsl) < 2:
                continue
            _arr = np.asarray(_tsl, dtype=np.float64)
            _fin = _arr[np.isfinite(_arr)]
            _exp = max_timesteps * DT
            if len(_fin) < 2:
                print("\n[触觉] X %s 路时间戳全为 NaN, 丢弃本 episode\n\n" % _n)
                tactile_reader.stop()
                shutdown_ros_once()
                return False
            _uniq = len(np.unique(np.round(_fin, 3)))
            _uratio = _uniq / float(len(_arr))
            _span = float(_fin[-1] - _fin[0])
            print("[触觉] %s 路: 唯一时间戳 %d/%d (%.0f%%), 跨度 %.1fs (预期 %.1fs)"
                  % (_n, _uniq, len(_arr), _uratio * 100, _span, _exp))
            if _uratio < 0.10 or _span < _exp * 0.5:
                print("[触觉] X %s 路传感器卡住(帧与时间戳没有推进), 本场触觉不可信, "
                      "丢弃本 episode。请检查 USB 连接与供电。\n\n\n" % _n)
                tactile_reader.stop()
                shutdown_ros_once()
                return False

    # Check the frequency of data collection for quality assurance
    print_dt_diagnosis(actual_dt_history)
    freq_mean = timing_report["observed_control_fps"]
    min_record_fps = config.get("min_record_fps", target_fps * 0.9)
    if freq_mean < min_record_fps:
        print(
            f"\n\nfreq_mean is {freq_mean}, lower than {min_record_fps}, "
            "discarding this episode. Please rerun the recorder.\n\n\n\n")
        if tactile_reader is not None:
            tactile_reader.stop()
        shutdown_ros_once()
        return False

    # Initialize dataset dictionary for storing observations and actions
    data_dict = {
        "/observations/qpos": [],
        "/observations/qvel": [],
        "/observations/effort": [],
        "/action": [],
    }
    if IS_MOBILE:
        data_dict["/base_action"] = []

    if camera_names:
        data_dict["/observations/image_sync_ok"] = []
        for cam_name in camera_names:
            data_dict[f"/observations/images/{cam_name}"] = []
            data_dict[f"/observations/image_timestamps/{cam_name}"] = []
            data_dict[f"/observations/image_frame_counts/{cam_name}"] = []
            data_dict[f"/observations/image_receive_times/{cam_name}"] = []
            data_dict[f"/observations/image_reused/{cam_name}"] = []

    # GelSight 图像形态触觉: 只需要图像键, 与相机共用压缩/补零流程。
    # 时间戳键不在这里预置 —— 由下面按实际收到的帧决定是否有。
    for _nm in tactile_image_names:
        data_dict[f"/observations/images/{_nm}"] = []

    # Populate data_dict with recorded observations and actions
    previous_image_frame_counts = {}
    while actions:
        action = actions.pop(0)
        ts = timesteps.pop(0)
        observation = ts.observation
        data_dict["/observations/qpos"].append(ts.observation["qpos"])
        data_dict["/observations/qvel"].append(ts.observation["qvel"])
        data_dict["/observations/effort"].append(ts.observation["effort"])
        data_dict["/action"].append(action)

        if IS_MOBILE:
            data_dict["/base_action"].append(ts.observation["base_vel"])

        if camera_names:
            data_dict["/observations/image_sync_ok"].append(
                bool(observation.get("image_sync_ok", False)))

        for cam_name in camera_names:
            data_dict[f"/observations/images/{cam_name}"].append(
                observation["images"][cam_name])

            timestamp = observation.get("image_timestamps", {}).get(cam_name, np.nan)
            frame_count = int(
                observation.get("image_frame_counts", {}).get(cam_name, 0))
            receive_time = observation.get(
                "image_receive_times", {}).get(cam_name, np.nan)
            if receive_time is None:
                receive_time = np.nan

            previous_count = previous_image_frame_counts.get(cam_name)
            is_reused = (
                previous_count is not None and frame_count <= previous_count)
            previous_image_frame_counts[cam_name] = frame_count

            data_dict[f"/observations/image_timestamps/{cam_name}"].append(
                float(timestamp))
            data_dict[f"/observations/image_frame_counts/{cam_name}"].append(
                frame_count)
            data_dict[f"/observations/image_receive_times/{cam_name}"].append(
                float(receive_time))
            data_dict[f"/observations/image_reused/{cam_name}"].append(is_reused)

    # 触觉数据写入 data_dict(已与 (state_i, action_i) 对齐) + 时间戳
    if tactile_reader is not None:
        if tactile_is_image:
            # GelSight 图像形态 -> 进 observations/images/, 与相机共用压缩/补零流程
            for _name, _lst, _tslist in (
                    ("tactile_left", tactile_left_list, tactile_left_ts_list),
                    ("tactile_right", tactile_right_list, tactile_right_ts_list)):
                if _lst:
                    data_dict[f"/observations/images/{_name}"] = _lst
                    data_dict[f"/observations/{_name}_ts"] = np.asarray(
                        _tslist, dtype=np.float64)
        else:
            if "left" in tactile_names:
                data_dict["/observations/tactile_left"] = np.stack(
                    tactile_left_list).astype(np.uint8)
                data_dict["/observations/tactile_left_ts"] = np.asarray(
                    tactile_left_ts_list, dtype=np.float64)
            if "right" in tactile_names:
                data_dict["/observations/tactile_right"] = np.stack(
                    tactile_right_list).astype(np.uint8)
                data_dict["/observations/tactile_right_ts"] = np.asarray(
                    tactile_right_ts_list, dtype=np.float64)

    image_health_ok = print_image_diagnosis(data_dict, camera_names)
    if camera_names and strict_camera_sync and not image_health_ok:
        print(
            "\n\nCamera frames are not synchronized, discarding this episode. "
            "Please rerun the recorder.\n\n\n\n")
        if tactile_reader is not None:
            tactile_reader.stop()
        shutdown_ros_once()
        return False

    # Optionally compress images and add padding for equal length
    COMPRESS = True
    if COMPRESS and all_image_names:
        t0 = time.time()
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]
        compressed_len = []
        for cam_name in all_image_names:
            image_list = data_dict[f"/observations/images/{cam_name}"]
            compressed_list = []
            compressed_len.append([])
            for image in image_list:
                # RealSense ROS images are rgb8; OpenCV JPEG encoding expects
                # BGR. GelSight frames already arrive as BGR from OpenCV.
                encode_image = (cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                                if cam_name in camera_names else image)
                result, encoded_image = cv2.imencode(
                    ".jpg", encode_image, encode_param)
                if not result:
                    raise RuntimeError(f"Failed to encode image for {cam_name}")
                compressed_list.append(encoded_image)
                compressed_len[-1].append(len(encoded_image))
            data_dict[f"/observations/images/{cam_name}"] = compressed_list
        print(f"compression: {time.time() - t0:.2f}s")

        # Pad compressed images to ensure consistency in dataset size
        t0 = time.time()
        compressed_len = np.array(compressed_len)
        padded_size = compressed_len.max()
        for cam_name in all_image_names:
            padded_images = []
            for compressed_image in data_dict[f"/observations/images/{cam_name}"]:
                padded_img = np.zeros(padded_size, dtype="uint8")
                padded_img[:len(compressed_image)] = compressed_image
                padded_images.append(padded_img)
            data_dict[f"/observations/images/{cam_name}"] = padded_images
        print(f"padding: {time.time() - t0:.2f}s")

    # Set the size for the datasets based on the number of follower robots
    total_size = 7 * len(follower_bots)

    # Write the data to an HDF5 file
    t0 = time.time()
    with h5py.File(dataset_path + ".hdf5", "w", rdcc_nbytes=1024**2 * 2) as root:
        root.attrs["sim"] = False
        root.attrs["compress"] = COMPRESS
        root.attrs["camera_sync_timeout"] = camera_sync_timeout
        root.attrs["strict_camera_sync"] = strict_camera_sync
        # ---- 时间戳溯源属性 ----
        # 配合 observations/image_timestamps/* 使用:
        #   那边 = 逐帧绝对时间; 这边 = 整集起止绝对时间.
        # 两者叠加即可跨集/跨设备对齐, 不必去翻第一帧(相机掉线时可能是 NaN).
        root.attrs["started_at_unix"] = float(episode_started_at_unix)
        root.attrs["saved_at_unix"] = float(time.time())
        root.attrs["elapsed_sec"] = float(time.time() - episode_started_at_unix)
        root.attrs["episode_name"] = str(dataset_name)
        root.attrs["dataset_dir"] = str(dataset_dir)
        root.attrs["num_timesteps"] = int(max_timesteps)
        root.attrs["target_fps"] = float(target_fps)
        root.attrs["camera_names"] = json.dumps(list(camera_names))
        root.attrs["camera_common_parameters"] = json.dumps(
            config.get("cameras", {}).get("common_parameters", {}), ensure_ascii=False)
        root.attrs["tactile_names"] = json.dumps(list(tactile_names or []))
        root.attrs["hardware_setup"] = ("right_follower_left_finger_gelsight_only" if tactile_enabled else "aloha_dual_arm_3cam_rgb_no_tactile")
        root.attrs["right_gripper_safe_min_joint"] = float(right_gripper_safe_min_joint)
        root.attrs["right_gripper_command_speed_limit_rad_s"] = MAX_GRIPPER_SPEED_RAD_S
        root.attrs["right_gripper_slew_reference"] = "previous_command"
        root.attrs["leader_start_gesture_requires_reopen"] = True
        root.attrs["camera_ros_encoding"] = "rgb8"
        root.attrs["decoded_camera_array_channel_order"] = "BGR"
        root.attrs["decoded_tactile_array_channel_order"] = "BGR"
        root.attrs["tactile_is_image"] = bool(tactile_is_image)
        root.attrs["ts_schema"] = "2"
        root.attrs["tactile_reader_version"] = "latest-frame-v2"
        root.attrs["tactile_timestamp_semantics"] = "software receive/read time; NOT exposure time"
        root.attrs["recording_elapsed_sec"] = recording_loop_ended_at_unix - episode_started_at_unix
        root.attrs["control_loop_timestamp_columns"] = json.dumps([
            "action_read_start_unix", "action_read_end_unix", "env_step_end_unix"])
        root.create_dataset("control_loop_timestamps", data=np.asarray(actual_dt_history, dtype=np.float64))
        root.attrs["sync_preview_enabled"] = sync_preview_enabled
        root.attrs["control_loop_phase_columns"] = json.dumps(phase_columns)
        root.attrs["control_loop_phase_timestamp_semantics"] = "monotonic software timing; not exposure or hardware sampling"
        root.attrs["observed_control_fps"] = timing_report["observed_control_fps"]
        root.create_dataset("control_loop_phase_timestamps", data=np.asarray(phase_history, dtype=np.float64))
        root.create_dataset("control_loop_preview_rendered", data=np.asarray(preview_history, dtype=np.bool_))
        obs = root.create_group("observations")
        if tactile_is_image:
            for side, fields in tactile_frame_meta.items():
                for key, values in fields.items():
                    obs.create_dataset(f"tactile_{side}_{key}", data=np.asarray(
                        values, dtype=np.float64 if key == "age_ms" else np.int64))
        if all_image_names:
            image_group = obs.create_group("images")
            if camera_names:
                image_timestamp_group = obs.create_group("image_timestamps")
                image_frame_count_group = obs.create_group("image_frame_counts")
                image_receive_time_group = obs.create_group("image_receive_times")
                image_reused_group = obs.create_group("image_reused")
            for cam_name in all_image_names:
                shape = (max_timesteps, padded_size) if COMPRESS else (
                    max_timesteps, 480, 640, 3)
                _ = image_group.create_dataset(
                    cam_name, shape, dtype="uint8", chunks=(1, shape[1]))
                if cam_name in camera_names:
                    _ = image_timestamp_group.create_dataset(
                        cam_name, (max_timesteps,), dtype="float64")
                    _ = image_frame_count_group.create_dataset(
                        cam_name, (max_timesteps,), dtype="int64")
                    _ = image_receive_time_group.create_dataset(
                        cam_name, (max_timesteps,), dtype="float64")
                    _ = image_reused_group.create_dataset(
                        cam_name, (max_timesteps,), dtype="bool")
                else:
                    # 图像形态触觉(相机之外): 只记时间戳, 没有帧计数/接收时刻
                    _ = obs.create_dataset(
                        f"{cam_name}_ts", (max_timesteps,), dtype="float64")
            if camera_names:
                _ = obs.create_dataset(
                    "image_sync_ok", (max_timesteps,), dtype="bool")

        # Create datasets for joint positions, velocities, and efforts
        _ = obs.create_dataset("qpos", (max_timesteps, total_size))
        _ = obs.create_dataset("qvel", (max_timesteps, total_size))
        _ = obs.create_dataset("effort", (max_timesteps, total_size))
        _ = root.create_dataset("action", (max_timesteps, total_size))

        # 触觉数据集(原始 uint8 ADC) + 时间戳
        # GelSight(图像形态) 不走这里 —— 它的图像在 observations/images/ 下
        if not tactile_is_image:
            if "left" in tactile_names:
                _ = obs.create_dataset(
                    "tactile_left", (max_timesteps, tactile_rows, tactile_cols),
                    dtype="uint8", chunks=(1, tactile_rows, tactile_cols))
                _ = obs.create_dataset("tactile_left_ts", (max_timesteps,), dtype="float64")
            if "right" in tactile_names:
                _ = obs.create_dataset(
                    "tactile_right", (max_timesteps, tactile_rows, tactile_cols),
                    dtype="uint8", chunks=(1, tactile_rows, tactile_cols))
                _ = obs.create_dataset("tactile_right_ts", (max_timesteps,), dtype="float64")

        if IS_MOBILE:
            _ = root.create_dataset("base_action", (max_timesteps, 2))

        for name, array in data_dict.items():
            root[name][...] = array

        if COMPRESS and all_image_names:
            # 注意: 这个数据集目前**没有任何读取方**(visualize_episodes.py 里那句
            # 读取是注释掉的, 解码靠 cv2.imdecode 直接吃补零缓冲区 —— JPEG 有 EOI
            # 标记, 尾部零会被忽略)。加两路触觉图像后会从 (4,T) 变成 (6,T), 无副作用。
            _ = root.create_dataset(
                "compress_len", (len(all_image_names), max_timesteps))
            root["/compress_len"][...] = compressed_len

    print(f"Saving: {time.time() - t0:.1f} secs")

    if tactile_reader is not None:
        if tactile_is_image:
            # 图像形态: 不要 np.stack(480x640x3 会吃掉大量内存), 只报帧数 + 单帧尺寸
            _shp = None
            for _l in (tactile_left_list, tactile_right_list):
                if _l:
                    _shp = _l[0].shape
                    break
            print(
                f"[触觉] GelSight 已写入 HDF5: "
                f"observations/images/{tactile_image_names} "
                f"帧数 left={len(tactile_left_list)} "
                f"right={len(tactile_right_list)} 单帧尺寸={_shp}")
        else:
            left_max = int(np.stack(tactile_left_list).max()) if tactile_left_list else -1
            right_max = int(np.stack(tactile_right_list).max()) if tactile_right_list else -1
            print(
                f"[触觉] 已写入 HDF5: 传感器={tactile_names} "
                f"帧数 left={len(tactile_left_list)} right={len(tactile_right_list)} "
                f"left_max={left_max} right_max={right_max}")
        tactile_reader.stop()

    shutdown_ros_once()
    return True


def check_episode_index(dataset_dir: str, episode_idx: int, data_suffix: str = "hdf5") -> bool:
    """
    Checks if a file with the specified episode index exists, and prompts the user for overwrite 
    permission if the file is present.

    :param dataset_dir: Directory where episodes are stored.
    :param episode_idx: The episode index provided by the user.
    :param data_suffix: File extension for dataset files, defaults to 'hdf5'.
    :return: True if the file can be written (either does not exist or user agrees to overwrite); 
             False if the user decides not to overwrite an existing file.
    """
    # Construct the full file path for the episode
    episode_file = os.path.join(
        dataset_dir, f"episode_{episode_idx}.{data_suffix}")

    # Check if the file exists
    if os.path.isfile(episode_file):
        # Prompt user for overwrite permission if file exists
        user_input = input(
            f"Episode file '{episode_file}' already exists. Do you want to overwrite it? (y/n): "
        ).strip().lower()

        if user_input == "y":
            print(f"Overwriting episode {episode_idx}.")
            return True
        else:
            print("Not overwriting the file. Operation aborted.")
            return False
    return True


def get_auto_index(dataset_dir: str, dataset_name_prefix: str = "", data_suffix: str = "hdf5") -> int:
    """
    Determines the next episode index after the highest existing one. Creates the
    directory if it does not exist. Never fills a gap left by a removed episode.

    :param dataset_dir: Directory where dataset episodes are stored.
    :param dataset_name_prefix: Optional prefix for episode file names.
    :param data_suffix: File extension for dataset files, defaults to 'hdf5'.
    :return: The next available index for a new episode file.
    :raises Exception: If the index limit is reached or another error occurs.
    """
    max_idx = 1000

    # Ensure the dataset directory exists
    if not os.path.isdir(dataset_dir):
        os.makedirs(dataset_dir)

    prefix = f"{dataset_name_prefix}episode_"
    suffix = f".{data_suffix}"
    highest = -1
    for name in os.listdir(dataset_dir):
        if not (name.startswith(prefix) and name.endswith(suffix)):
            continue
        index_text = name[len(prefix):-len(suffix)]
        if index_text.isdecimal():
            highest = max(highest, int(index_text))

    next_index = highest + 1
    if next_index > max_idx:
        raise Exception(f"Error getting auto index, or more than {max_idx} episodes.")
    return next_index


def print_dt_diagnosis(actual_dt_history: List[List[float]]) -> float:
    """
    Diagnoses and prints timing statistics for each step in the episode, such as the frequency of 
    action execution and environment steps.

    :param actual_dt_history: A list of timestamp records for each timestep. Each inner list 
                              contains three floats representing:
                                - Start time of getting action
                                - End time of getting action/start of step environment
                                - End time of step environment
    :return: The mean frequency of the total time taken for each step.
    """
    actual_dt_history = np.array(actual_dt_history)
    get_action_time = actual_dt_history[:, 1] - actual_dt_history[:, 0]
    step_env_time = actual_dt_history[:, 2] - actual_dt_history[:, 1]
    # Include preview, waiting and scheduling between consecutive loop starts.
    total_time = np.diff(actual_dt_history[:, 0])

    dt_mean = np.mean(total_time)
    freq_mean = 1 / dt_mean

    print(
        f"Control frequency: {freq_mean:.2f} Tactile/diagnostics/action: {np.mean(get_action_time):.3f} "
        f"Step env: {np.mean(step_env_time):.3f}"
    )

    return freq_mean


def debug(robot_base: str = "aloha_stationary") -> None:
    """
    Runs the program in debug mode, creating an `ImageRecorder` instance to record diagnostics.
    Periodically prints diagnostic information such as image frequency and quality for debugging purposes.
    """
    print("====== Debug mode ======")

    base_path = Path(__file__).resolve().parent.parent / "config"
    config = load_yaml_file("robot", robot_base, base_path).get('robot', {})
    node = create_interbotix_global_node("aloha_image_debug")
    robot_startup(node)
    image_recorder = ImageRecorder(config=config, is_debug=True, node=node)

    try:
        while True:
            time.sleep(1)
            image_recorder.print_diagnostics()
    finally:
        shutdown_ros_once()


def main(args: Dict[str, any]) -> None:
    """
    Main function for executing a robot teleoperation task based on configuration parameters.
    Handles dataset setup, task configuration, and runs the teleoperation loop to capture episodes.

    :param args: Dictionary of arguments, expected keys:
        - "enable_base_torque" (bool): Whether to enable torque on the base (for mobile robots).
        - "gravity_compensation" (bool): Whether to enable gravity compensation for leader robots.
        - "robot" (str): Robot setup configuration (e.g., 'aloha_solo', 'aloha_stationary', 'aloha_mobile').
        - "task_name" (str): Task name used to fetch specific task configuration.
        - "episode_idx" (Optional[int]): Episode index for dataset naming; if None, auto-indexing is used.
    """
    safe_min = args.get("right_gripper_safe_min_joint")
    if (safe_min is None or not math.isfinite(safe_min)
            or not FOLLOWER_GRIPPER_JOINT_CLOSE <= safe_min < FOLLOWER_GRIPPER_JOINT_OPEN):
        raise SystemExit(
            "A measured --right_gripper_safe_min_joint is required. "
            f"Limit must be greater than the configured close target ({FOLLOWER_GRIPPER_JOINT_CLOSE}) and less than open "
            f"({FOLLOWER_GRIPPER_JOINT_OPEN}). No robot command sent.")
    # Parcel pure-RGB recorder: tactile_gelsight is optional (off by default).

    # Retrieve arguments and configuration settings
    torque_base = args.get("enable_base_torque", False)
    gravity_compensation = args.get("gravity_compensation", False)
    robot_base = args.get("robot", "")

    # 触觉传感器配置
    tactile_config = {
        "left_port": args.get("tactile_left_port"),
        "right_port": args.get("tactile_right_port"),
        "rows": args.get("tactile_rows", 16),
        "cols": args.get("tactile_cols", 32),
        "mock": args.get("tactile_mock", False),
        # GelSight(图像形态触觉) —— 不传 --tactile_gelsight 时为 False, 老路径不变
        "gelsight": args.get("tactile_gelsight", False),
        "width": args.get("tactile_width", 640),
        "height": args.get("tactile_height", 480),
        "fps": args.get("tactile_fps", 15.0),
    }

    base_path = Path("/root/interbotix_ws/src/aloha/config")


    # Load robot and task configurations from YAML files
    config = load_yaml_file("robot", robot_base, base_path).get('robot', {})
    task_config = load_yaml_file("task", base_path=base_path)
    task = task_config["tasks"].get(args.get("task_name"))
    if args.get("camera_sync_timeout") is not None:
        config["camera_sync_timeout"] = args["camera_sync_timeout"]
    if args.get("min_record_fps") is not None:
        config["min_record_fps"] = args["min_record_fps"]
    config["strict_camera_sync"] = args.get("strict_camera_sync", False)
    config["sync_preview_enabled"] = not args.get("no_sync_preview", False)

    # Determine dataset directory and maximum timesteps
    dataset_dir = os.path.expanduser(task.get("dataset_dir"))
    max_timesteps = task.get("episode_len")

    # Determine episode index (auto-index if not provided)
    if args["episode_idx"] is not None:
        episode_idx = args["episode_idx"]
    else:
        episode_idx = get_auto_index(dataset_dir)

    # Check for overwrite permission if dataset already exists
    overwrite = check_episode_index(
        dataset_dir=dataset_dir, episode_idx=episode_idx)
    if not overwrite:
        exit()

    # Generate dataset name based on episode index
    dataset_name = f"episode_{episode_idx}"
    print(f"{dataset_name}\n")

    is_healthy = capture_one_episode(
        max_timesteps=max_timesteps,
        dataset_dir=dataset_dir,
        dataset_name=dataset_name,
        overwrite=overwrite,
        torque_base=torque_base,
        gravity_compensation=gravity_compensation,
        config=config,
        tactile_config=tactile_config,
        right_gripper_safe_min_joint=safe_min,
        skip_leader_torque_prompt=bool(args.get("skip_leader_torque_prompt", False)),
    )
    if not is_healthy:
        raise SystemExit(1)


if __name__ == "__main__":
    # Argument parser to manage command-line inputs
    parser = argparse.ArgumentParser(
        description="Launches robot teleoperation with specified parameters.")

    # Task-specific argument: required
    parser.add_argument(
        "-t",
        "--task_name",
        action="store",
        type=str,
        help="Task name to specify the teleoperation task.",
        required=True,
    )

    # Episode index argument: optional, defaults to auto-indexing if not provided
    parser.add_argument(
        "--episode_idx",
        action="store",
        type=int,
        help="Episode index to name the dataset file. Auto-generated if not provided.",
        default=None,
        required=False,
    )

    # Base torque enabling flag: optional
    parser.add_argument(
        "-b",
        "--enable_base_torque",
        action="store_true",
        help=(
            "Enable base torque for mobile robots during recording. Allows joystick control or"
            " other manual methods."
        ),
    )

    # Gravity compensation enabling flag: optional
    parser.add_argument(
        "-g",
        "--gravity_compensation",
        action="store_true",
        help="Enable gravity compensation for leader robots at the start of teleoperation.",
    )

    # Robot setup configuration: required
    parser.add_argument(
        "-r",
        "--robot",
        action="store",
        type=str,
        help="Robot setup configuration (e.g., aloha_solo, aloha_stationary, aloha_mobile).",
        required=True,
    )

    # 触觉传感器参数(可选, 不传则无触觉)
    parser.add_argument(
        "--tactile_left_port",
        action="store",
        type=str,
        default=None,
        help="左 FlexiTac 传感器串口, 如 /dev/ttyUSB4",
    )
    parser.add_argument(
        "--tactile_right_port",
        action="store",
        type=str,
        default=None,
        help="右 FlexiTac 传感器串口, 如 /dev/ttyUSB5",
    )
    parser.add_argument(
        "--tactile_rows",
        action="store",
        type=int,
        default=16,
        help="触觉传感器行数(默认 16, 实测 16x32)",
    )
    parser.add_argument(
        "--tactile_cols",
        action="store",
        type=int,
        default=32,
        help="触觉传感器列数(默认 32)",
    )
    parser.add_argument(
        "--tactile_mock",
        action="store_true",
        help="无硬件时用模拟触觉源(测试)",
    )

    parser.add_argument(
        "--right_gripper_safe_min_joint", type=float, required=True,
        help="Measured right follower gripper lower joint limit for one healthy GelSight. No default.",
    )

    # Single healthy GelSight Mini on the left finger of the right follower.
    # 不传 --tactile_gelsight 时, 下面这条路径完全不生效, 老行为一字不变。
    parser.add_argument(
        "--tactile_gelsight",
        action="store_true",
        help=(
            "只用右从臂左夹指上的 GelSight Mini。"
            "图像写进 /observations/images/tactile_left，"
            "和四路 RealSense 共用 JPEG 压缩流程。"
            "设备按 USB 串号解析: 左指 2DW4M1WZ。"
        ),
    )
    parser.add_argument(
        "--tactile_width",
        action="store",
        type=int,
        default=640,
        help="GelSight 记录宽度(默认 640, 与相机一致)",
    )
    parser.add_argument(
        "--tactile_height",
        action="store",
        type=int,
        default=480,
        help="GelSight 记录高度(默认 480)",
    )
    parser.add_argument(
        "--tactile_fps",
        action="store",
        type=float,
        default=15.0,
        help=(
            "GelSight 采集频率上限(默认 15)。注意实际只有约 9 fps —— "
            "瓶颈是 8MP MJPG 的 CPU 解码。"
        ),
    )

    parser.add_argument(
        "--camera_sync_timeout",
        action="store",
        type=float,
        help="Seconds to wait for all cameras to publish a fresh frame at each timestep.",
        default=None,
        required=False,
    )

    parser.add_argument(
        "--min_record_fps",
        action="store",
        type=float,
        help="Minimum healthy loop frequency before discarding an episode.",
        default=None,
        required=False,
    )

    parser.add_argument(
        "--strict_camera_sync",
        action="store_true",
        help=(
            "Wait for every camera to publish a fresh frame at each timestep. "
            "This can reduce robot control FPS if cameras are slower than the target rate."
        ),
    )

    parser.add_argument(
        "--no_sync_preview",
        action="store_true",
        help="Disable sync preview composition/encoding/writes; keep all recorded camera and tactile images.",
    )

    parser.add_argument(
        "--skip_leader_torque_prompt",
        action="store_true",
        help="Skip the 10s post-episode leader torque release prompt; keep leader torque unchanged.",
    )

    # Execute the main function with parsed arguments
    main(vars(parser.parse_args()))

