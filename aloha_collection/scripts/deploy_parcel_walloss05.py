#!/usr/bin/env python3
"""Autonomous ALOHA dual-arm 3-camera parcel-sorting & barcode-finding deployment client.

Supports TWO execution modes with one flag:
  1. Default (Synchronous chunking):
       Matches official Wall-X deployment; ideal for initial sanity check on real hardware.
  2. --rtc (Asynchronous Dual-Thread Real-Time Chunking, Black et al. 2025):
       Background worker prefetches the next chunk while the 20 Hz control loop streams
       continuously without pause; H100 runs soft-masked conditional OT + VJP flow guidance
       to pin the in-flight prefix (leaving dual grippers unmasked for instant response),
       and client splices at the exact time-aligned waypoint (handoff_idx = elapsed_ticks).

Strictly controls ONLY follower_left & follower_right (never touches leader arms).
Supports --dry-run (and --dry-run --rtc) with ZERO motor/torque commands.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import math
import queue
import sys
import threading
import time
from typing import Any, Dict, Optional

import cv2
import msgpack
import numpy as np
import rclpy
import websockets.sync.client as ws_client

from aloha.real_env import RealEnv
from aloha.robot_utils import (
    FOLLOWER_GRIPPER_JOINT_CLOSE,
    FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN,
    FOLLOWER_GRIPPER_JOINT_OPEN,
    START_ARM_POSE,
    load_yaml_file,
    move_arms,
    move_grippers,
    torque_on,
)
from interbotix_common_modules.common_robot.robot import (
    create_interbotix_global_node,
    get_interbotix_global_node,
    robot_shutdown,
    robot_startup,
)
from leader_start_sanity import verify_start_feedback
from single_gel_gripper_safety import MAX_GRIPPER_SPEED_RAD_S

DEFAULT_INSTRUCTION = (
    "inspect the parcel, flip it if the barcode is facing down, "
    "hold it up briefly, and place it into the target zone"
)

# Empirical 77-episode envelope + safety margin (intersected with URDF limits at runtime)
SAFE_ARM_LOWER = np.array([-0.95, -1.60, -0.35, -1.20, -1.80, -2.30], dtype=np.float64)
SAFE_ARM_UPPER = np.array([0.95, 0.65, 1.62, 1.20, 0.95, 2.10], dtype=np.float64)

# Per-step max joint change at 20 Hz (preserves full wrist-flip speed while blocking spikes)
MAX_ARM_STEP_RAD = np.array([0.12, 0.14, 0.14, 0.16, 0.25, 0.32], dtype=np.float64)

CAM_TO_VIEW = {
    "camera_high": "face_view",
    "camera_wrist_left": "left_wrist_view",
    "camera_wrist_right": "right_wrist_view",
}


def decode_msgpack_numpy_hook(obj: Any) -> Any:
    """Decode msgpack_numpy ndarrays without requiring msgpack-numpy inside container."""
    if isinstance(obj, dict) and ((b"nd" in obj and obj[b"nd"]) or ("nd" in obj and obj["nd"])):
        dtype = obj.get(b"type", obj.get("type"))
        if isinstance(dtype, bytes):
            dtype = dtype.decode("ascii")
        shape = tuple(obj.get(b"shape", obj.get("shape")))
        data = obj.get(b"data", obj.get("data"))
        return np.frombuffer(data, dtype=np.dtype(dtype)).reshape(shape).copy()
    return obj


def encode_rgb_to_b64_jpeg(rgb_img: np.ndarray, quality: int = 90) -> str:
    """RealSense ImageRecorder delivers rgb8; OpenCV imencode expects BGR."""
    if rgb_img is None or rgb_img.ndim != 3:
        raise ValueError(f"Invalid RGB image: {None if rgb_img is None else rgb_img.shape}")
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def save_dryrun_preview(images: Dict[str, np.ndarray], out_path: str) -> None:
    panels = []
    for cam_key in ("camera_wrist_left", "camera_high", "camera_wrist_right"):
        rgb = images[cam_key]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(
            bgr,
            f"{cam_key} -> {CAM_TO_VIEW[cam_key]}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        panels.append(bgr)
    canvas = np.hstack(panels)
    cv2.imwrite(out_path, canvas)


def compute_arm_bounds(bot) -> tuple[np.ndarray, np.ndarray]:
    lower = SAFE_ARM_LOWER.copy()
    upper = SAFE_ARM_UPPER.copy()
    try:
        urdf_low = np.asarray(bot.arm.group_info.joint_lower_limits, dtype=np.float64)
        urdf_high = np.asarray(bot.arm.group_info.joint_upper_limits, dtype=np.float64)
        if urdf_low.shape == (6,) and urdf_high.shape == (6,):
            lower = np.maximum(lower, urdf_low + 0.02)
            upper = np.minimum(upper, urdf_high - 0.02)
    except Exception:
        pass
    return lower, upper


def setup_followers_for_deploy(follower_bots: Dict[str, Any], dt: float) -> None:
    """Configure follower motors identically to parcel recording opening_ceremony."""
    start_arm_qpos = START_ARM_POSE[:6]
    verify_start_feedback(follower_bots, start_arm_qpos)

    bots = [follower_bots["follower_left"], follower_bots["follower_right"]]
    for bot in bots:
        bot.core.robot_reboot_motors("single", "gripper", True)
        bot.core.robot_set_operating_modes("group", "arm", "position")
        bot.core.robot_set_operating_modes("single", "gripper", "current_based_position")
        bot.core.robot_set_motor_registers("single", "gripper", "current_limit", 300)
        torque_on(bot)

    print("[初始化] 正在平滑移动双从臂至起始位姿 (4.0s)...", flush=True)
    move_arms(bot_list=bots, target_pose_list=[start_arm_qpos, start_arm_qpos], moving_time=4.0, dt=dt)
    move_grippers(
        bots,
        [FOLLOWER_GRIPPER_JOINT_OPEN, FOLLOWER_GRIPPER_JOINT_OPEN],
        moving_time=0.6,
        dt=dt,
    )


def return_followers_to_start(follower_bots: Dict[str, Any], dt: float, moving_time: float = 2.5) -> None:
    start_arm_qpos = START_ARM_POSE[:6]
    bots = [follower_bots["follower_left"], follower_bots["follower_right"]]
    move_grippers(
        bots,
        [FOLLOWER_GRIPPER_JOINT_OPEN, FOLLOWER_GRIPPER_JOINT_OPEN],
        moving_time=0.5,
        dt=dt,
    )
    move_arms(
        bot_list=bots,
        target_pose_list=[start_arm_qpos, start_arm_qpos],
        moving_time=moving_time,
        dt=dt,
    )


def query_walloss_chunk(
    ws,
    qpos: np.ndarray,
    images: Dict[str, np.ndarray],
    instruction: str,
    jpeg_quality: int,
    rtc_cfg: Optional[Dict[str, Any]] = None,
) -> tuple[np.ndarray, float]:
    views = {
        view_name: encode_rgb_to_b64_jpeg(images[cam_name], quality=jpeg_quality)
        for cam_name, view_name in CAM_TO_VIEW.items()
    }
    payload: Dict[str, Any] = {
        "state": {
            "follow1_pos": np.asarray(qpos[:7], dtype=np.float32).tolist(),
            "follow2_pos": np.asarray(qpos[7:14], dtype=np.float32).tolist(),
        },
        "views": views,
        "instruction": instruction,
    }
    if rtc_cfg is not None:
        payload["rtc"] = rtc_cfg

    t0 = time.monotonic()
    ws.send(msgpack.packb(payload, use_bin_type=True))
    raw_resp = ws.recv()
    rtt_ms = (time.monotonic() - t0) * 1000.0

    resp = msgpack.unpackb(raw_resp, object_hook=decode_msgpack_numpy_hook, raw=False)
    if "predict_action" not in resp:
        raise RuntimeError(f"Server response missing 'predict_action': keys={list(resp.keys())}")
    pred = np.asarray(resp["predict_action"], dtype=np.float64)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2 or pred.shape[1] < 14:
        raise RuntimeError(f"Unexpected predict_action shape: {pred.shape}")
    if not np.all(np.isfinite(pred[:, :14])):
        raise RuntimeError("Non-finite values in predicted 14-DoF action chunk")
    return pred[:, :14], rtt_ms


def reconstruct_absolute_chunk(qpos_at_query: np.ndarray, raw_chunk_14: np.ndarray) -> np.ndarray:
    """Reconstruct absolute 14-DoF targets from relative 6-DoF arm deltas + absolute [0,1] grippers."""
    abs_chunk = np.empty_like(raw_chunk_14, dtype=np.float64)
    abs_chunk[:, 0:6] = qpos_at_query[None, 0:6] + raw_chunk_14[:, 0:6]
    abs_chunk[:, 6] = raw_chunk_14[:, 6]
    abs_chunk[:, 7:13] = qpos_at_query[None, 7:13] + raw_chunk_14[:, 7:13]
    abs_chunk[:, 13] = raw_chunk_14[:, 13]
    return abs_chunk


def shift_abs_chunk_to_rtc_rel(
    prev_abs_chunk: np.ndarray,
    shift_wp: int,
    new_qpos: np.ndarray,
    horizon: int = 32,
) -> np.ndarray:
    """Shift committed absolute 14-DoF chunk to align with new_qpos capture instant and re-relativize."""
    shift_wp = max(0, min(int(shift_wp), len(prev_abs_chunk) - 1))
    rem = prev_abs_chunk[shift_wp:, :14]
    if len(rem) < horizon:
        pad = np.repeat(rem[-1:], horizon - len(rem), axis=0)
        shifted_abs = np.concatenate([rem, pad], axis=0)
    else:
        shifted_abs = rem[:horizon].copy()

    rel = shifted_abs.astype(np.float32).copy()
    rel[:, 0:6] -= np.asarray(new_qpos[0:6], dtype=np.float32)[None, :]
    rel[:, 7:13] -= np.asarray(new_qpos[7:13], dtype=np.float32)[None, :]
    return rel


def compute_rtc_trigger_wp(start_idx: int, exec_horizon: int, delay_steps: int, horizon: int = 32) -> int:
    """Waypoint inside active chunk at which background RTC prefetch must fire."""
    desired = int(start_idx) + max(1, int(exec_horizon) - int(delay_steps))
    upper = max(int(start_idx) + 1, int(horizon) - max(int(delay_steps), 1) - 3)
    return min(desired, upper)


@dataclass
class ActiveRTCChunk:
    chunk_id: int
    abs_chunk: np.ndarray  # (32, 14)
    start_idx: int
    trigger_wp: int
    rtt_ms: float


@dataclass
class AsyncRTCRequest:
    epoch_id: int
    capture_tick: int
    qpos_capture: np.ndarray
    images_capture: Dict[str, np.ndarray]
    rtc_cfg: Dict[str, Any]


@dataclass
class AsyncRTCResult:
    epoch_id: int
    capture_tick: int
    abs_chunk: np.ndarray
    rtt_ms: float
    error: Optional[str] = None


class AsyncRTCWorker:
    """Dedicated background WebSocket inference worker (never touches ROS2/RealEnv)."""

    def __init__(self, ws, instruction: str, jpeg_quality: int) -> None:
        self._ws = ws
        self._instruction = instruction
        self._jpeg_quality = jpeg_quality
        self._req_q: queue.Queue[Optional[AsyncRTCRequest]] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._active_epoch = 0
        self._ready: Optional[AsyncRTCResult] = None
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._thread = threading.Thread(target=self._loop, name="walloss_rtc_worker", daemon=True)
        self._thread.start()

    def set_epoch(self, epoch_id: int) -> None:
        with self._lock:
            self._active_epoch = epoch_id
            self._ready = None

    def is_busy(self) -> bool:
        with self._lock:
            return self._busy

    def submit(self, req: AsyncRTCRequest) -> bool:
        with self._lock:
            if self._busy or self._ready is not None:
                return False
            self._busy = True
            self._idle_event.clear()
        self._req_q.put(req)
        return True

    def pop_ready(self, epoch_id: int) -> Optional[AsyncRTCResult]:
        with self._lock:
            if self._ready is not None and self._ready.epoch_id == epoch_id:
                res = self._ready
                self._ready = None
                return res
            return None

    def wait_idle(self, timeout: float = 3.0) -> None:
        self._idle_event.wait(timeout=timeout)
        with self._lock:
            self._ready = None

    def shutdown(self) -> None:
        self._req_q.put(None)
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while True:
            req = self._req_q.get()
            if req is None:
                return
            try:
                raw_chunk, rtt_ms = query_walloss_chunk(
                    self._ws,
                    req.qpos_capture,
                    req.images_capture,
                    self._instruction,
                    self._jpeg_quality,
                    rtc_cfg=req.rtc_cfg,
                )
                abs_chunk = reconstruct_absolute_chunk(req.qpos_capture, raw_chunk)
                res = AsyncRTCResult(
                    epoch_id=req.epoch_id,
                    capture_tick=req.capture_tick,
                    abs_chunk=abs_chunk,
                    rtt_ms=rtt_ms,
                )
            except Exception as exc:
                res = AsyncRTCResult(
                    epoch_id=req.epoch_id,
                    capture_tick=req.capture_tick,
                    abs_chunk=np.zeros((32, 14), dtype=np.float64),
                    rtt_ms=0.0,
                    error=str(exc),
                )
            with self._lock:
                if req.epoch_id == self._active_epoch:
                    self._ready = res
                self._busy = False
                self._idle_event.set()


def apply_command_safety(
    desired: np.ndarray,
    prev_cmd: np.ndarray,
    left_low: np.ndarray,
    left_high: np.ndarray,
    right_low: np.ndarray,
    right_high: np.ndarray,
    right_min_norm: float,
    gripper_span_rad: float,
    step_dt: float,
) -> np.ndarray:
    cmd = desired.copy()
    cmd[0:6] = prev_cmd[0:6] + np.clip(cmd[0:6] - prev_cmd[0:6], -MAX_ARM_STEP_RAD, MAX_ARM_STEP_RAD)
    cmd[7:13] = prev_cmd[7:13] + np.clip(cmd[7:13] - prev_cmd[7:13], -MAX_ARM_STEP_RAD, MAX_ARM_STEP_RAD)
    cmd[0:6] = np.clip(cmd[0:6], left_low, left_high)
    cmd[7:13] = np.clip(cmd[7:13], right_low, right_high)

    max_grip_norm_step = (MAX_GRIPPER_SPEED_RAD_S * step_dt) / gripper_span_rad
    cmd[6] = float(
        np.clip(
            prev_cmd[6] + np.clip(cmd[6] - prev_cmd[6], -max_grip_norm_step, max_grip_norm_step),
            0.0,
            1.0,
        )
    )
    cmd[13] = float(
        np.clip(
            prev_cmd[13] + np.clip(cmd[13] - prev_cmd[13], -max_grip_norm_step, max_grip_norm_step),
            right_min_norm,
            1.0,
        )
    )
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ws-url", default="ws://172.17.0.1:32195", help="Wall-OSS-0.5 WebSocket URL")
    parser.add_argument("--robot-config", default="aloha_stationary_threecam")
    parser.add_argument("--base-config-dir", default="/root/interbotix_ws/src/aloha/config")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--policy-hz", type=float, default=20.0, help="Base training frequency (20 Hz)")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="Execution speed multiplier (e.g. 1.0 - 1.35)")
    parser.add_argument("--exec-horizon", type=int, default=None, help="Steps per chunk (default: 16 sync / 18 rtc)")
    parser.add_argument("--blend-steps", type=int, default=3, help="Cross-chunk linear blend steps")
    parser.add_argument("--max-episode-sec", type=float, default=32.0, help="Max seconds per parcel before reset")
    parser.add_argument(
        "--right-gripper-safe-min-joint",
        type=float,
        default=-0.5169,
        help="Right gripper lower joint limit in rad (-0.5169 for rubber pads, -0.3129 for GelSight)",
    )
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--no-auto-stop", action="store_true", help="Run full max-episode-sec unless Ctrl+C")
    parser.add_argument("--dry-run", action="store_true", help="Verify cameras + state + H100 WS with ZERO motor commands")

    # Asynchronous Real-Time Chunking (RTC) flags
    parser.add_argument("--rtc", action="store_true", help="Enable asynchronous dual-thread RTC guided execution")
    parser.add_argument("--rtc-delay", type=int, default=None, help="Fixed RTC delay d in steps (default: auto from RTT)")
    parser.add_argument("--rtc-beta", type=float, default=3.0, help="RTC PiGDM guidance cap beta (default: 3.0)")
    parser.add_argument("--rtc-vjp", action="store_true", help="Enable full autograd VJP suffix coupling (~480ms vs ~240ms Fast-OT)")
    parser.add_argument("--rtc-fast", action="store_true", default=True, help="Default: fast conditional OT RTC (~240ms)")
    args = parser.parse_args()
    use_rtc_fast = not args.rtc_vjp

    exec_horizon = args.exec_horizon if args.exec_horizon is not None else (18 if args.rtc else 16)
    if not (0.3 <= args.speed_scale <= 1.8):
        raise ValueError("--speed-scale 建议在 [0.3, 1.8] 范围内")
    if not (4 <= exec_horizon <= 30):
        raise ValueError("--exec-horizon 需在 [4, 30] 范围内")

    right_min_norm = float(np.clip(FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN(args.right_gripper_safe_min_joint), 0.0, 0.8))
    gripper_span_rad = float(FOLLOWER_GRIPPER_JOINT_OPEN - FOLLOWER_GRIPPER_JOINT_CLOSE)

    raw_cfg = load_yaml_file("robot", args.robot_config, args.base_config_dir)
    robot_cfg = dict(raw_cfg.get("robot", raw_cfg))
    robot_cfg["leader_arms"] = []  # Never touch leader arms during autonomous deployment

    node = get_interbotix_global_node()
    if node is None:
        node = create_interbotix_global_node("aloha")

    env = None
    ws = None
    rtc_worker: Optional[AsyncRTCWorker] = None
    try:
        env = RealEnv(node=node, setup_robots=False, setup_base=False, config=robot_cfg)
        robot_startup(node)

        follower_bots = {
            "follower_left": env.robots["follower_left"],
            "follower_right": env.robots["follower_right"],
        }
        left_low, left_high = compute_arm_bounds(follower_bots["follower_left"])
        right_low, right_high = compute_arm_bounds(follower_bots["follower_right"])

        print("[相机预检] 正在等待三路相机 (camera_high / wrist_left / wrist_right) 新鲜帧...", flush=True)
        obs = env.get_observation(wait_for_new_images=True, last_image_frame_counts={}, image_timeout=2.0)
        missing_cams = [c for c in CAM_TO_VIEW if obs["images"].get(c) is None]
        if missing_cams:
            raise RuntimeError(f"相机未就绪，缺少画面: {missing_cams}。请确认三相机 Bringup 已启动。")

        qpos_now = np.asarray(obs["qpos"], dtype=np.float64)
        if qpos_now.shape != (14,) or not np.all(np.isfinite(qpos_now)):
            raise RuntimeError(f"从臂关节反馈异常: shape={qpos_now.shape}, qpos={qpos_now}")

        mode_label = (
            f"异步 RTC ({'Fast-OT' if use_rtc_fast else 'OT+VJP'}, s={exec_horizon})"
            if args.rtc
            else f"同步分块 (s={exec_horizon})"
        )
        print(f"[网络] 正在连接 H100 Wall-OSS-0.5 推理服务: {args.ws_url} | 模式: {mode_label} ...", flush=True)
        ws = ws_client.connect(args.ws_url, max_size=None, open_timeout=15, ping_interval=None)
        server_meta = msgpack.unpackb(ws.recv(), object_hook=decode_msgpack_numpy_hook, raw=False)
        print(f"[网络] 已连接 H100 推理服务，metadata={server_meta}", flush=True)

        if args.dry_run:
            raw_chunk, rtt_ms = query_walloss_chunk(
                ws, qpos_now, obs["images"], args.instruction, args.jpeg_quality, rtc_cfg=None
            )
            abs_chunk = reconstruct_absolute_chunk(qpos_now, raw_chunk)
            rtc_report = "未开启 (加 --rtc 可同步测试异步 RTC 引导)"
            if args.rtc:
                d_test = args.rtc_delay or 5
                prev_rel = shift_abs_chunk_to_rtc_rel(abs_chunk, shift_wp=12, new_qpos=qpos_now, horizon=32)
                rtc_test_cfg = {
                    "prev_rel_action": prev_rel.tolist(),
                    "delay": d_test,
                    "exec_horizon": exec_horizon,
                    "beta": args.rtc_beta,
                    "mode": "fast" if use_rtc_fast else "vjp",
                }
                raw_rtc, rtc_ms = query_walloss_chunk(
                    ws, qpos_now, obs["images"], args.instruction, args.jpeg_quality, rtc_cfg=rtc_test_cfg
                )
                abs_rtc = reconstruct_absolute_chunk(qpos_now, raw_rtc)
                arm_cols = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
                pin_err = float(np.max(np.abs(abs_rtc[:d_test, arm_cols] - abs_chunk[12 : 12 + d_test, arm_cols])))
                rtc_report = f"推理耗时 {rtc_ms:.1f} ms | 前缀 {d_test} 步钉死最大误差 = {pin_err:.5f} rad"

            preview_path = "/app/aloha_data/parcel_sorting/_last_deploy_dryrun.jpg"
            save_dryrun_preview(obs["images"], preview_path)
            print("==================================================================")
            print(" [DRY-RUN 预检通过 — 未发送任何电机/力矩指令]")
            print(f"  三路相机分辨率 : {[obs['images'][c].shape for c in CAM_TO_VIEW]}")
            print(f"  当前双从臂 qpos: {np.round(qpos_now, 3).tolist()}")
            print(f"  同步首块耗时   : {rtt_ms:.1f} ms")
            print(f"  异步 RTC 验证  : {rtc_report}")
            print(f"  32步左臂最大增量: {np.round(np.abs(raw_chunk[:, 0:6]).max(0), 4).tolist()} rad")
            print(f"  32步右臂最大增量: {np.round(np.abs(raw_chunk[:, 7:13]).max(0), 4).tolist()} rad")
            print(f"  预测夹爪范围   : L=[{raw_chunk[:,6].min():.3f}, {raw_chunk[:,6].max():.3f}], "
                  f"R=[{raw_chunk[:,13].min():.3f}, {raw_chunk[:,13].max():.3f}]")
            print(f"  预览截图已保存 : /home/jodell/aloha_data/parcel_sorting/_last_deploy_dryrun.jpg")
            print("==================================================================")
            return 0

        setup_followers_for_deploy(follower_bots, dt=env.dt)
        if args.rtc:
            rtc_worker = AsyncRTCWorker(ws, args.instruction, args.jpeg_quality)

        parcel_idx = 1
        base_dt = 1.0 / args.policy_hz
        start_arm_vec = np.asarray(START_ARM_POSE[:6], dtype=np.float64)
        ema_rtt_ms = 220.0

        while rclpy.ok():
            try:
                ans = input(
                    f"\n[第 {parcel_idx} 件就绪 | {mode_label}] 请放好快递后按 [回车] 开始，输入 q 退出: "
                ).strip().lower()
            except EOFError:
                break
            if ans in ("q", "quit", "exit"):
                print("[退出] 结束部署循环（从臂保持当前起始位姿力矩；如需休眠请运行 sleep_single_gel.sh followers）。")
                break

            obs = env.get_observation(wait_for_new_images=True, last_image_frame_counts={}, image_timeout=0.5)
            last_counts = dict(obs["image_frame_counts"])
            prev_cmd = np.asarray(obs["qpos"], dtype=np.float64).copy()

            ep_t0 = time.monotonic()
            moved_from_start = False
            right_grasped = False
            right_released_after_grasp = False
            settled_steps = 0

            print(
                f"[第 {parcel_idx} 件启动] 模式={mode_label}, speed_scale={args.speed_scale:.2f}x, 按 Ctrl+C 可随时安全暂停...",
                flush=True,
            )

            try:
                if not args.rtc:
                    # ==================== MODE A: SYNCHRONOUS CHUNKING ====================
                    chunk_idx = 0
                    while rclpy.ok():
                        elapsed = time.monotonic() - ep_t0
                        if elapsed >= args.max_episode_sec:
                            print(f"\n[第 {parcel_idx} 件] 达到单件时长上限 ({args.max_episode_sec:.1f}s)，平滑复位。")
                            break

                        obs = env.get_observation(
                            wait_for_new_images=True, last_image_frame_counts=last_counts, image_timeout=0.25
                        )
                        last_counts = dict(obs["image_frame_counts"])
                        qpos_query = np.asarray(obs["qpos"], dtype=np.float64)

                        raw_chunk, rtt_ms = query_walloss_chunk(
                            ws, qpos_query, obs["images"], args.instruction, args.jpeg_quality
                        )
                        abs_chunk = reconstruct_absolute_chunk(qpos_query, raw_chunk)
                        n_exec = min(exec_horizon, len(abs_chunk))
                        chunk_idx += 1

                        print(
                            f"  [SYNC chunk {chunk_idx:02d} | t={elapsed:4.1f}s | infer={rtt_ms:5.1f}ms] "
                            f"L_grip={qpos_query[6]:.2f}->{abs_chunk[n_exec-1,6]:.2f}, "
                            f"R_grip={qpos_query[13]:.2f}->{abs_chunk[n_exec-1,13]:.2f}",
                            flush=True,
                        )

                        done_parcel = False
                        for h in range(n_exec):
                            step_t0 = time.monotonic()
                            desired = abs_chunk[h].copy()
                            if chunk_idx > 1 and h < args.blend_steps:
                                alpha = float(h + 1) / float(args.blend_steps + 1)
                                desired = (1.0 - alpha) * prev_cmd + alpha * desired

                            grip_delta = max(abs(desired[6] - prev_cmd[6]), abs(desired[13] - prev_cmd[13]))
                            eff_speed = 1.0 if grip_delta > 0.04 else args.speed_scale
                            step_dt = base_dt / eff_speed

                            cmd = apply_command_safety(
                                desired, prev_cmd, left_low, left_high, right_low, right_high,
                                right_min_norm, gripper_span_rad, step_dt,
                            )
                            arm_motion = max(
                                float(np.max(np.abs(cmd[0:6] - prev_cmd[0:6]))),
                                float(np.max(np.abs(cmd[7:13] - prev_cmd[7:13]))),
                            )
                            env.step(cmd, get_obs=False)
                            prev_cmd = cmd

                            if not args.no_auto_stop:
                                disp = max(
                                    float(np.linalg.norm(cmd[0:6] - start_arm_vec)),
                                    float(np.linalg.norm(cmd[7:13] - start_arm_vec)),
                                )
                                if disp > 0.30:
                                    moved_from_start = True
                                if moved_from_start and cmd[13] < 0.62:
                                    right_grasped = True
                                if right_grasped and cmd[13] > 0.74:
                                    right_released_after_grasp = True
                                settled_steps = (settled_steps + 1) if (right_released_after_grasp and arm_motion < 0.012) else 0
                                if settled_steps >= 12:
                                    print(f"\n[第 {parcel_idx} 件完成] 右爪已完成放件并收臂 (用时 {time.monotonic()-ep_t0:.1f}s)！")
                                    done_parcel = True
                                    break

                            sleep_rem = step_dt - (time.monotonic() - step_t0)
                            if sleep_rem > 0:
                                time.sleep(sleep_rem)

                        if done_parcel:
                            break
                else:
                    # ==================== MODE B: ASYNCHRONOUS DUAL-THREAD RTC ====================
                    assert rtc_worker is not None
                    rtc_worker.wait_idle(timeout=2.0)
                    rtc_worker.set_epoch(parcel_idx)

                    # Chunk #1: robot is stationary at start pose -> synchronous unguided bootstrap
                    qpos_init = np.asarray(obs["qpos"], dtype=np.float64)
                    init_req = AsyncRTCRequest(
                        epoch_id=parcel_idx,
                        capture_tick=0,
                        qpos_capture=qpos_init.copy(),
                        images_capture={c: obs["images"][c].copy() for c in CAM_TO_VIEW},
                        rtc_cfg={},  # empty prev_rel_action -> unguided bootstrap on server
                    )
                    rtc_worker.submit(init_req)
                    boot_res = None
                    while rclpy.ok():
                        boot_res = rtc_worker.pop_ready(parcel_idx)
                        if boot_res is not None:
                            break
                        time.sleep(0.005)
                    if boot_res is None or boot_res.error:
                        raise RuntimeError(f"RTC 首块推理失败: {None if boot_res is None else boot_res.error}")

                    ema_rtt_ms = boot_res.rtt_ms
                    eff_hz = args.policy_hz * args.speed_scale
                    delay_steps = args.rtc_delay or int(np.clip(math.ceil((ema_rtt_ms / 1000.0) * eff_hz) + 1, 3, 10))
                    active = ActiveRTCChunk(
                        chunk_id=1,
                        abs_chunk=boot_res.abs_chunk,
                        start_idx=0,
                        trigger_wp=compute_rtc_trigger_wp(0, exec_horizon, delay_steps, 32),
                        rtt_ms=boot_res.rtt_ms,
                    )
                    wp = 0
                    tick_count = 0
                    blend_rem = 0
                    prefetch_fired_for_chunk = False
                    print(
                        f"  [RTC chunk 01 | boot={boot_res.rtt_ms:5.1f}ms | d={delay_steps}, trigger_wp={active.trigger_wp}] 连续流启动",
                        flush=True,
                    )

                    while rclpy.ok():
                        step_t0 = time.monotonic()
                        elapsed = step_t0 - ep_t0
                        if elapsed >= args.max_episode_sec:
                            print(f"\n[第 {parcel_idx} 件] 达到单件时长上限 ({args.max_episode_sec:.1f}s)，平滑复位。")
                            break

                        # 1. Check if background RTC chunk arrived -> zero-stall time-aligned splice!
                        ready_res = rtc_worker.pop_ready(parcel_idx)
                        if ready_res is not None:
                            if ready_res.error:
                                raise RuntimeError(f"RTC 后台推理异常: {ready_res.error}")
                            ema_rtt_ms = 0.7 * ema_rtt_ms + 0.3 * ready_res.rtt_ms
                            delay_steps = args.rtc_delay or int(
                                np.clip(math.ceil((ema_rtt_ms / 1000.0) * eff_hz) + 1, 3, 10)
                            )
                            elapsed_ticks = max(1, tick_count - ready_res.capture_tick)
                            handoff_idx = min(elapsed_ticks, 29)
                            active = ActiveRTCChunk(
                                chunk_id=active.chunk_id + 1,
                                abs_chunk=ready_res.abs_chunk,
                                start_idx=handoff_idx,
                                trigger_wp=compute_rtc_trigger_wp(handoff_idx, exec_horizon, delay_steps, 32),
                                rtt_ms=ready_res.rtt_ms,
                            )
                            wp = handoff_idx
                            blend_rem = 2  # light 2-step micro-polish on top of RTC prefix pinning
                            prefetch_fired_for_chunk = False
                            print(
                                f"  [RTC chunk {active.chunk_id:02d} | t={elapsed:4.1f}s | rtt={ready_res.rtt_ms:5.1f}ms | "
                                f"splice_wp={handoff_idx} (d={delay_steps})] R_grip->{active.abs_chunk[min(31, handoff_idx+12),13]:.2f}",
                                flush=True,
                            )

                        # 2. Trigger next background RTC inference without blocking control loop (<0.5ms)
                        if (not prefetch_fired_for_chunk) and wp >= active.trigger_wp and (not rtc_worker.is_busy()):
                            live_obs = env.get_observation(wait_for_new_images=False)
                            if all(live_obs["images"].get(c) is not None for c in CAM_TO_VIEW):
                                qpos_cap = np.asarray(live_obs["qpos"], dtype=np.float64).copy()
                                imgs_cap = {c: live_obs["images"][c].copy() for c in CAM_TO_VIEW}
                                prev_rel = shift_abs_chunk_to_rtc_rel(
                                    active.abs_chunk, shift_wp=wp, new_qpos=qpos_cap, horizon=32
                                )
                                rtc_cfg = {
                                    "prev_rel_action": prev_rel.tolist(),
                                    "delay": delay_steps,
                                    "exec_horizon": exec_horizon,
                                    "beta": args.rtc_beta,
                                    "mode": "fast" if use_rtc_fast else "vjp",
                                }
                                if rtc_worker.submit(
                                    AsyncRTCRequest(
                                        epoch_id=parcel_idx,
                                        capture_tick=tick_count,
                                        qpos_capture=qpos_cap,
                                        images_capture=imgs_cap,
                                        rtc_cfg=rtc_cfg,
                                    )
                                ):
                                    prefetch_fired_for_chunk = True

                        # 3. Stream current waypoint continuously at 20 Hz * speed_scale
                        wp_clamped = min(wp, len(active.abs_chunk) - 1)
                        desired = active.abs_chunk[wp_clamped].copy()
                        if blend_rem > 0:
                            alpha = 0.5 if blend_rem == 2 else 0.8
                            desired = (1.0 - alpha) * prev_cmd + alpha * desired
                            blend_rem -= 1

                        grip_delta = max(abs(desired[6] - prev_cmd[6]), abs(desired[13] - prev_cmd[13]))
                        eff_speed = 1.0 if grip_delta > 0.04 else args.speed_scale
                        step_dt = base_dt / eff_speed

                        cmd = apply_command_safety(
                            desired, prev_cmd, left_low, left_high, right_low, right_high,
                            right_min_norm, gripper_span_rad, step_dt,
                        )
                        arm_motion = max(
                            float(np.max(np.abs(cmd[0:6] - prev_cmd[0:6]))),
                            float(np.max(np.abs(cmd[7:13] - prev_cmd[7:13]))),
                        )
                        env.step(cmd, get_obs=False)
                        prev_cmd = cmd
                        tick_count += 1
                        if wp < len(active.abs_chunk) - 1:
                            wp += 1

                        if not args.no_auto_stop:
                            disp = max(
                                float(np.linalg.norm(cmd[0:6] - start_arm_vec)),
                                float(np.linalg.norm(cmd[7:13] - start_arm_vec)),
                            )
                            if disp > 0.30:
                                moved_from_start = True
                            if moved_from_start and cmd[13] < 0.62:
                                right_grasped = True
                            if right_grasped and cmd[13] > 0.74:
                                right_released_after_grasp = True
                            settled_steps = (settled_steps + 1) if (right_released_after_grasp and arm_motion < 0.012) else 0
                            if settled_steps >= 12:
                                print(f"\n[第 {parcel_idx} 件完成 | RTC] 右爪已完成放件并收臂 (用时 {time.monotonic()-ep_t0:.1f}s)！")
                                break

                        sleep_rem = step_dt - (time.monotonic() - step_t0)
                        if sleep_rem > 0:
                            time.sleep(sleep_rem)

                    rtc_worker.wait_idle(timeout=2.0)

                print("[复位] 正在平滑返回起始待命位姿...", flush=True)
                return_followers_to_start(follower_bots, dt=env.dt, moving_time=2.5)
                parcel_idx += 1

            except KeyboardInterrupt:
                if rtc_worker is not None:
                    rtc_worker.wait_idle(timeout=2.0)
                print("\n[安全暂停] 已收到 Ctrl+C，双从臂保持当前位置与力矩（未掉电）。", flush=True)
                try:
                    choice = input("按 [回车] 平滑返回起始位姿继续下一件，或输入 q 保持原位退出: ").strip().lower()
                except EOFError:
                    break
                if choice in ("q", "quit", "exit"):
                    print("[退出] 保持当前位姿退出。")
                    break
                return_followers_to_start(follower_bots, dt=env.dt, moving_time=3.5)
                parcel_idx += 1

        return 0
    finally:
        if rtc_worker is not None:
            try:
                rtc_worker.shutdown()
            except Exception:
                pass
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        if rclpy.ok():
            robot_shutdown()


if __name__ == "__main__":
    sys.exit(main())
