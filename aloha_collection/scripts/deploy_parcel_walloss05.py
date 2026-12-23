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
import csv
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import select
import sys
import termios
import threading
import time
import tty
from typing import Any, Dict, List, Optional, Tuple

import cv2
import h5py
import msgpack
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
import websockets.sync.client as ws_client

from aloha.real_env import RealEnv, get_action
from aloha.robot_utils import (
    FOLLOWER_GRIPPER_JOINT_CLOSE,
    FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN,
    FOLLOWER_GRIPPER_JOINT_OPEN,
    LEADER_GRIPPER_CLOSE_THRESH,
    LEADER_GRIPPER_JOINT_MID,
    LEADER_GRIPPER_JOINT_OPEN,
    START_ARM_POSE,
    get_arm_gripper_positions,
    load_yaml_file,
    move_arms,
    move_grippers,
    torque_off,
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

# Per-step max joint change at 20 Hz (calibrated from 84-episode v2 11s peak velocities +10% headroom; blocks flow spikes without throttling fast flips/grasps)
MAX_ARM_STEP_RAD = np.array([0.135, 0.145, 0.120, 0.140, 0.225, 0.315], dtype=np.float64)
ARM_COLS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)

# Leader gripper soft-spring trigger parameters (XL430 default Position_P_Gain=460; 80 acts as a feather-light return spring holding OPEN=-0.70 rad against gravity)
LEADER_GRIPPER_DEFAULT_P_GAIN = 460
LEADER_GRIPPER_SPRING_P_GAIN = 80
LEADER_TRIGGER_PINCH_RAD = -1.26
LEADER_TRIGGER_RELEASE_RAD = -1.06

CAM_TO_VIEW = {
    "camera_high": "face_view",
    "camera_wrist_left": "left_wrist_view",
    "camera_wrist_right": "right_wrist_view",
}

ROLLOUT_CATEGORIES: Dict[int, str] = {
    1: "Cat1_空框正面",
    2: "Cat2_空框反面",
    3: "Cat3_有件反面",
    4: "Cat4_有件正面",
}

OUTCOME_LABELS: Dict[str, Tuple[int, str]] = {
    "s": (1, "success"),
    "r": (1, "recovered_success"),
    "f1": (0, "grasp_fail"),
    "f2": (0, "flip_fail"),
    "f3": (0, "hover_or_place_fail"),
    "f": (0, "other_fail"),
}


@dataclass
class RolloutEpisodeBuffer:
    """Zero-I/O in-memory buffer during 20 Hz closed-loop motion; flushes JPEG-HDF5 after episode."""

    category_id: int
    category_name: str
    ckpt_tag: str
    mode_label: str
    instruction: str
    timestamps: List[float] = field(default_factory=list)
    qpos_list: List[np.ndarray] = field(default_factory=list)
    qvel_list: List[np.ndarray] = field(default_factory=list)
    cmd_list: List[np.ndarray] = field(default_factory=list)
    raw_desired_list: List[np.ndarray] = field(default_factory=list)
    intervention_flags: List[int] = field(default_factory=list)  # 0=policy, 1=human_leader_takeover
    stage_codes: List[int] = field(default_factory=list)
    images: Dict[str, List[np.ndarray]] = field(
        default_factory=lambda: {c: [] for c in ("camera_high", "camera_wrist_left", "camera_wrist_right")}
    )
    takeover_steps: List[int] = field(default_factory=list)
    takeover_qpos: List[np.ndarray] = field(default_factory=list)
    takeover_rejected_abs32: List[np.ndarray] = field(default_factory=list)  # (32,14) model rejected trajectory a_l at takeover!
    chunk_capture_ticks: List[int] = field(default_factory=list)
    chunk_qpos: List[np.ndarray] = field(default_factory=list)
    chunk_raw_rel: List[np.ndarray] = field(default_factory=list)
    chunk_abs: List[np.ndarray] = field(default_factory=list)
    chunk_rtt_ms: List[float] = field(default_factory=list)
    chunk_kind: List[int] = field(default_factory=list)  # 0=sync, 1=rtc_boot, 2=focus_5cm, 3=rtc_async

    def record_chunk(
        self,
        capture_tick: int,
        qpos_cap: np.ndarray,
        raw_rel: Optional[np.ndarray],
        abs_ch: np.ndarray,
        rtt_ms: float,
        kind: int,
    ) -> None:
        self.chunk_capture_ticks.append(int(capture_tick))
        self.chunk_qpos.append(np.asarray(qpos_cap, dtype=np.float32).copy())
        if raw_rel is not None and raw_rel.shape == (32, 14):
            self.chunk_raw_rel.append(np.asarray(raw_rel, dtype=np.float32).copy())
        else:
            rel = np.asarray(abs_ch, dtype=np.float32).copy()
            rel[:, 0:6] -= np.asarray(qpos_cap[0:6], dtype=np.float32)[None, :]
            rel[:, 7:13] -= np.asarray(qpos_cap[7:13], dtype=np.float32)[None, :]
            self.chunk_raw_rel.append(rel)
        self.chunk_abs.append(np.asarray(abs_ch, dtype=np.float32).copy())
        self.chunk_rtt_ms.append(float(rtt_ms))
        self.chunk_kind.append(int(kind))

    def record_takeover_bifurcation(self, step_idx: int, qpos_now: np.ndarray, rejected_abs_tail: np.ndarray) -> None:
        """Snapshot exact state-matched rejected model chunk a_l (padded to 32x14) at human takeover 0 -> 1."""
        self.takeover_steps.append(int(step_idx))
        self.takeover_qpos.append(np.asarray(qpos_now, dtype=np.float32).copy())
        tail = np.asarray(rejected_abs_tail, dtype=np.float32)
        if len(tail) >= 32:
            padded = tail[:32].copy()
        elif len(tail) > 0:
            pad_n = 32 - len(tail)
            padded = np.vstack([tail, np.repeat(tail[-1:], pad_n, axis=0)])
        else:
            padded = np.repeat(np.asarray(qpos_now, dtype=np.float32)[None, :], 32, axis=0)
        self.takeover_rejected_abs32.append(padded)

    def record_step(
        self,
        t_rel: float,
        obs: Dict[str, Any],
        raw_desired: np.ndarray,
        cmd_exec: np.ndarray,
        stage_code: int,
        intervention: int = 0,
    ) -> None:
        imgs = obs.get("images") or {}
        if not all(imgs.get(c) is not None for c in self.images):
            return
        self.timestamps.append(float(t_rel))
        self.qpos_list.append(np.asarray(obs["qpos"], dtype=np.float32).copy())
        qvel = obs.get("qvel")
        if qvel is not None and len(qvel) == 14:
            self.qvel_list.append(np.asarray(qvel, dtype=np.float32).copy())
        else:
            self.qvel_list.append(np.zeros(14, dtype=np.float32))
        self.raw_desired_list.append(np.asarray(raw_desired, dtype=np.float32).copy())
        self.cmd_list.append(np.asarray(cmd_exec, dtype=np.float32).copy())
        self.intervention_flags.append(int(intervention))
        self.stage_codes.append(int(stage_code))
        for cam_name in self.images:
            self.images[cam_name].append(imgs[cam_name].copy())


def _chown_like_reference(target_path: Path, ref_path: Path = Path("/app/aloha_data/parcel_sorting")) -> None:
    try:
        st = os.stat(ref_path)
        os.chown(target_path, st.st_uid, st.st_gid)
    except Exception:
        pass


def load_rollout_history(csv_path: Path) -> List[Dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append(r)
            except Exception:
                pass
    return rows


def print_rollout_scoreboard(rows: List[Dict[str, Any]], ckpt_tag: str, host_dir_str: str, target_per_cat: int) -> None:
    print("\n==================================================================")
    print(f" [真机 4×{target_per_cat} 盲测 + Rollout 录制计分板 | 当前权重: {ckpt_tag}]")
    print(f"  存盘目录: {host_dir_str}")
    print("------------------------------------------------------------------")
    total_n = 0
    total_succ = 0
    for cid, cname in ROLLOUT_CATEGORIES.items():
        c_rows = [r for r in rows if int(r.get("category_id", 0)) == cid]
        n = len(c_rows)
        succ = sum(int(r.get("success", 0)) for r in c_rows)
        rec_s = sum(1 for r in c_rows if r.get("outcome_code") == "r")
        dag_s = sum(1 for r in c_rows if int(r.get("num_takeovers", 0) or 0) > 0 and int(r.get("success", 0)) == 1)
        f1 = sum(1 for r in c_rows if r.get("outcome_code") == "f1")
        f2 = sum(1 for r in c_rows if r.get("outcome_code") == "f2")
        f3 = sum(1 for r in c_rows if r.get("outcome_code") == "f3")
        fo = sum(1 for r in c_rows if r.get("outcome_code") == "f")
        total_n += n
        total_succ += succ
        rate_str = f"{(100.0 * succ / n):5.1f}%" if n > 0 else "  -  "
        done_mark = "✓已满" if n >= target_per_cat else f"待测{max(0, target_per_cat - n)}"
        fail_detail = ""
        if n - succ > 0:
            parts = []
            if f1:
                parts.append(f"首抓{f1}")
            if f2:
                parts.append(f"翻面{f2}")
            if f3:
                parts.append(f"亮码/放件{f3}")
            if fo:
                parts.append(f"其它{fo}")
            fail_detail = " | 失误: " + ",".join(parts)
        rec_detail = f" [自救{rec_s}]" if rec_s > 0 else ""
        dag_detail = f" [人工纠偏{dag_s}]" if dag_s > 0 else ""
        print(f"  [{cid}] {cname:<12s} : {n:2d}/{target_per_cat:<2d} ({done_mark}) | 成功 {succ:2d}/{n:<2d} ({rate_str}){dag_detail}{rec_detail}{fail_detail}")
    tot_rate = f"{(100.0 * total_succ / total_n):.1f}%" if total_n > 0 else "-"
    print("------------------------------------------------------------------")
    print(f"  累计已测: {total_n}/{4 * target_per_cat} | 总成功: {total_succ}/{total_n} ({tot_rate})")
    print("==================================================================", flush=True)


def pick_default_next_category(
    rows: List[Dict[str, Any]],
    current_cat: int,
    target_per_cat: int,
    dagger: bool = False,
) -> int:
    counts = {cid: sum(1 for r in rows if int(r.get("category_id", 0)) == cid) for cid in ROLLOUT_CATEGORIES}
    if counts.get(current_cat, 0) < target_per_cat:
        return current_cat
    cat_order = (3, 2, 4, 1) if dagger else (1, 2, 3, 4)
    for cid in cat_order:
        if counts.get(cid, 0) < target_per_cat:
            return cid
    return current_cat


def save_rollout_episode_hdf5(
    buf: RolloutEpisodeBuffer,
    save_dir: Path,
    csv_path: Path,
    outcome_code: str,
    aborted: bool,
    duration_sec: float,
    jpeg_quality: int = 92,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    _chown_like_reference(save_dir.parent)
    _chown_like_reference(save_dir)

    existing = sorted(list(save_dir.glob("rollout_*.hdf5")) + list(save_dir.glob("dagger_*.hdf5")))
    next_idx = 0
    if existing:
        for p in existing:
            parts = p.stem.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                next_idx = max(next_idx, int(parts[1]) + 1)

    succ_int, stage_label = OUTCOME_LABELS[outcome_code]
    n_int_frames = int(sum(1 for x in buf.intervention_flags if x > 0))
    n_takeovers = len(buf.takeover_steps)
    prefix = f"dagger_{next_idx:04d}_cat{buf.category_id}_int{n_takeovers}" if n_takeovers > 0 else f"rollout_{next_idx:04d}_cat{buf.category_id}"
    fname = f"{prefix}_{outcome_code}.hdf5"
    out_path = save_dir / fname
    t_save0 = time.monotonic()

    n_steps = len(buf.qpos_list)
    vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))
    rec_time = datetime.now().astimezone().isoformat(timespec="seconds")

    with h5py.File(out_path, "w") as root:
        root.attrs["sim"] = False
        root.attrs["compress"] = True
        root.attrs["image_Payload"] = "jpeg_vlen_uint8"
        root.attrs["ckpt_tag"] = buf.ckpt_tag
        root.attrs["category_id"] = int(buf.category_id)
        root.attrs["category_name"] = buf.category_name
        root.attrs["outcome_code"] = outcome_code
        root.attrs["failure_stage"] = stage_label
        root.attrs["success"] = int(succ_int)
        root.attrs["aborted_by_user"] = bool(aborted)
        root.attrs["num_takeovers"] = int(n_takeovers)
        root.attrs["num_intervention_frames"] = int(n_int_frames)
        root.attrs["duration_sec"] = round(float(duration_sec), 3)
        root.attrs["num_steps_20hz"] = int(n_steps)
        root.attrs["mode_label"] = buf.mode_label
        root.attrs["instruction"] = buf.instruction
        root.attrs["recorded_at"] = rec_time

        obs_grp = root.create_group("observations")
        obs_grp.create_dataset("qpos", data=np.stack(buf.qpos_list, axis=0), compression="gzip")
        obs_grp.create_dataset("qvel", data=np.stack(buf.qvel_list, axis=0), compression="gzip")
        obs_grp.create_dataset("timestamps", data=np.asarray(buf.timestamps, dtype=np.float32))

        img_grp = obs_grp.create_group("images")
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        for cam_name, frames in buf.images.items():
            ds = img_grp.create_dataset(cam_name, (n_steps,), dtype=vlen_u8)
            for idx, rgb in enumerate(frames):
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ok, enc = cv2.imencode(".jpg", bgr, encode_param)
                if not ok:
                    raise RuntimeError(f"JPEG encode failed on {cam_name} frame {idx}")
                ds[idx] = enc.reshape(-1)

        root.create_dataset("action", data=np.stack(buf.cmd_list, axis=0), compression="gzip")

        pol_grp = root.create_group("policy")
        pol_grp.create_dataset("step_raw_desired", data=np.stack(buf.raw_desired_list, axis=0), compression="gzip")
        pol_grp.create_dataset("intervention", data=np.asarray(buf.intervention_flags, dtype=np.uint8))
        pol_grp.create_dataset("step_stage_code", data=np.asarray(buf.stage_codes, dtype=np.int32))
        if buf.takeover_steps:
            pol_grp.create_dataset("takeover_steps", data=np.asarray(buf.takeover_steps, dtype=np.int32))
            pol_grp.create_dataset("takeover_qpos", data=np.stack(buf.takeover_qpos, axis=0), compression="gzip")
            pol_grp.create_dataset("takeover_rejected_abs32", data=np.stack(buf.takeover_rejected_abs32, axis=0), compression="gzip")
        if buf.chunk_abs:
            pol_grp.create_dataset("chunk_capture_ticks", data=np.asarray(buf.chunk_capture_ticks, dtype=np.int32))
            pol_grp.create_dataset("chunk_qpos_capture", data=np.stack(buf.chunk_qpos, axis=0), compression="gzip")
            pol_grp.create_dataset("chunk_raw_rel", data=np.stack(buf.chunk_raw_rel, axis=0), compression="gzip")
            pol_grp.create_dataset("chunk_abs", data=np.stack(buf.chunk_abs, axis=0), compression="gzip")
            pol_grp.create_dataset("chunk_rtt_ms", data=np.asarray(buf.chunk_rtt_ms, dtype=np.float32))
            pol_grp.create_dataset("chunk_kind", data=np.asarray(buf.chunk_kind, dtype=np.int32))

    _chown_like_reference(out_path)

    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "episode_file",
                "ckpt_tag",
                "category_id",
                "category_name",
                "outcome_code",
                "failure_stage",
                "success",
                "aborted_by_user",
                "num_takeovers",
                "num_intervention_frames",
                "num_steps_20hz",
                "duration_sec",
                "recorded_at",
            ],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "episode_file": fname,
                "ckpt_tag": buf.ckpt_tag,
                "category_id": buf.category_id,
                "category_name": buf.category_name,
                "outcome_code": outcome_code,
                "failure_stage": stage_label,
                "success": succ_int,
                "aborted_by_user": int(aborted),
                "num_takeovers": n_takeovers,
                "num_intervention_frames": n_int_frames,
                "num_steps_20hz": n_steps,
                "duration_sec": f"{duration_sec:.2f}",
                "recorded_at": rec_time,
            }
        )
    _chown_like_reference(csv_path)
    save_ms = (time.monotonic() - t_save0) * 1000.0
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    int_info = f" | 人工接管 {n_takeovers} 次 ({n_int_frames} 帧)" if n_takeovers > 0 else ""
    print(
        f"  [已存盘] {fname} ({n_steps} 步, {size_mb:.1f} MB, 写盘 {save_ms:.0f} ms){int_info} -> 结果={outcome_code} ({stage_label})",
        flush=True,
    )
    return out_path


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

    print("[初始化] 正在先张开双从臂夹爪并平滑移动至起始位姿 (4.0s)...", flush=True)
    move_grippers(
        bots,
        [FOLLOWER_GRIPPER_JOINT_OPEN, FOLLOWER_GRIPPER_JOINT_OPEN],
        moving_time=0.6,
        dt=dt,
    )
    move_arms(bot_list=bots, target_pose_list=[start_arm_qpos, start_arm_qpos], moving_time=4.0, dt=dt)


def compute_leader_urdf_bounds(bot) -> tuple[np.ndarray, np.ndarray]:
    """Return safe URDF joint limits for wx250s leader arm so set_joint_positions never drops commands."""
    lower = np.full(6, -3.10, dtype=np.float64)
    upper = np.full(6, 3.10, dtype=np.float64)
    try:
        urdf_low = np.asarray(bot.arm.group_info.joint_lower_limits, dtype=np.float64)
        urdf_high = np.asarray(bot.arm.group_info.joint_upper_limits, dtype=np.float64)
        if urdf_low.shape == (6,) and urdf_high.shape == (6,):
            lower = urdf_low + 0.025
            upper = urdf_high - 0.025
    except Exception:
        pass
    return lower, upper


def sync_arm_joint_commands_cache(bot) -> None:
    """Refresh InterbotixArmXSInterface.joint_commands cache from live joint_states after torque_off."""
    try:
        live_q = list(bot.arm.get_joint_positions())
        if len(live_q) == 6:
            bot.arm.joint_commands = live_q
    except Exception:
        pass


def arm_leader_trigger_soft_spring(
    leader_bots: Dict[str, Any],
    dt: float,
    spring_p_gain: int = LEADER_GRIPPER_SPRING_P_GAIN,
    move_open: bool = True,
) -> None:
    """Open leader triggers to -0.70 rad, then lower XL430 Position_P_Gain to 80 so they float like light spring buttons."""
    lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
    for lbot in lbots:
        lbot.core.robot_set_operating_modes("single", "gripper", "position")
        lbot.core.robot_torque_enable("single", "gripper", True)
        lbot.core.robot_set_motor_registers("single", "gripper", "Position_P_Gain", LEADER_GRIPPER_DEFAULT_P_GAIN)
    if move_open:
        move_grippers(lbots, [LEADER_GRIPPER_JOINT_OPEN, LEADER_GRIPPER_JOINT_OPEN], moving_time=0.40, dt=dt)
    for lbot in lbots:
        lbot.core.robot_set_motor_registers("single", "gripper", "Position_P_Gain", int(spring_p_gain))


def restore_leader_gripper_defaults(leader_bots: Dict[str, Any]) -> None:
    """Restore factory Position_P_Gain=460 and disable leader torque on clean exit."""
    for lbot in leader_bots.values():
        try:
            lbot.core.robot_set_motor_registers("single", "gripper", "Position_P_Gain", LEADER_GRIPPER_DEFAULT_P_GAIN)
        except Exception:
            pass
        try:
            torque_off(lbot)
        except Exception:
            pass


def setup_leaders_for_dagger(leader_bots: Dict[str, Any], dt: float) -> None:
    """Align leader arms to START_ARM_POSE (shadow-ready) with trigger torque OFF."""
    start_arm_qpos = START_ARM_POSE[:6]
    verify_start_feedback(leader_bots, start_arm_qpos)
    lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
    for lbot in lbots:
        lbot.core.robot_set_operating_modes("group", "arm", "position")
        lbot.core.robot_set_operating_modes("single", "gripper", "position")
        lbot.core.robot_set_motor_registers("single", "gripper", "Position_P_Gain", LEADER_GRIPPER_DEFAULT_P_GAIN)
        torque_on(lbot)
        sync_arm_joint_commands_cache(lbot)
    move_arms(bot_list=lbots, target_pose_list=[start_arm_qpos, start_arm_qpos], moving_time=3.0, dt=dt)
    move_grippers(lbots, [LEADER_GRIPPER_JOINT_MID, LEADER_GRIPPER_JOINT_MID], moving_time=0.40, dt=dt)
    for lbot in lbots:
        lbot.core.robot_torque_enable("single", "gripper", False)


def realign_leaders_for_shadow(
    leader_bots: Dict[str, Any],
    target_cmd_14: np.ndarray,
    leader_bounds: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    moving_time: float = 0.45,
) -> None:
    """Smoothly align leader arms to clip(target_cmd_14, wx250s_limits) with trigger torque OFF."""
    l_low, l_high, r_low, r_high = leader_bounds
    target_l = np.clip(np.asarray(target_cmd_14[0:6], dtype=np.float64), l_low, l_high)
    target_r = np.clip(np.asarray(target_cmd_14[7:13], dtype=np.float64), r_low, r_high)
    lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
    for lbot in lbots:
        lbot.core.robot_set_operating_modes("group", "arm", "position")
        lbot.core.robot_torque_enable("group", "arm", True)
        lbot.core.robot_torque_enable("single", "gripper", False)
        sync_arm_joint_commands_cache(lbot)
    move_arms(
        bot_list=lbots,
        target_pose_list=[target_l.tolist(), target_r.tolist()],
        moving_time=moving_time,
        dt=dt,
    )


def release_leaders_for_takeover(leader_bots: Dict[str, Any]) -> None:
    """Instantly drop torque on both leader arms (<5ms) so human drives weightless 1:1 from current pose."""
    for lbot in leader_bots.values():
        torque_off(lbot)


class RawTerminalKeyPoller:
    """Context manager enabling single-key non-blocking reads ([Space]=takeover toggle, [Enter]=end episode)."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs: Any = None

    def __enter__(self) -> "RawTerminalKeyPoller":
        try:
            if sys.stdin.isatty():
                self._fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
        except Exception:
            self._fd = None
            self._old_attrs = None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
            self._fd = None

    def poll_key(self) -> Optional[str]:
        if self._fd is None:
            return None
        try:
            if select.select([self._fd], [], [], 0.0)[0]:
                ch = os.read(self._fd, 1).decode("utf-8", errors="ignore")
                return ch
        except Exception:
            return None
        return None

    def flush(self) -> None:
        while self.poll_key() is not None:
            pass

    def poll_all(self) -> List[str]:
        chars: List[str] = []
        while True:
            ch = self.poll_key()
            if ch is None:
                break
            chars.append(ch)
        return chars

    def wait_space_quiet(self, quiet_sec: float = 0.65, max_wait_sec: float = 4.0) -> None:
        """Drain key-repeat stream until Spacebar has been released for >= quiet_sec (> Ubuntu 500ms repeat delay)."""
        t_start = time.monotonic()
        t_last_space = -1e9
        for ch in self.poll_all():
            if ch == " ":
                t_last_space = time.monotonic()
        if t_last_space < 0:
            return
        while (time.monotonic() - t_start) < max_wait_sec:
            now = time.monotonic()
            for ch in self.poll_all():
                if ch == " ":
                    t_last_space = now
            if (now - t_last_space) >= quiet_sec:
                return
            time.sleep(0.02)


class FootSpacebarDebouncer:
    """Edge-triggered Spacebar foot-pedal debouncer.

    Fires immediately (0 ms lag) on touchdown, then suppresses all OS auto-repeats (including
    Ubuntu's 500 ms initial repeat delay + 30 Hz repeat stream) no matter how long the foot
    stays resting on the Spacebar, re-arming only after >= 0.65 s of complete release.
    """

    def __init__(self, quiet_sec: float = 0.65, min_toggle_sec: float = 0.85, start_held_now: Optional[float] = None) -> None:
        self.quiet_sec = float(quiet_sec)
        self.min_toggle_sec = float(min_toggle_sec)
        self._last_seen = float(start_held_now) if start_held_now is not None else -1e9
        self._last_fire = float(start_held_now) if start_held_now is not None else -1e9

    def mark_released_after_pause(self, now_mono: float, still_holding_space: bool) -> None:
        if still_holding_space:
            self._last_seen = now_mono
            self._last_fire = now_mono

    def process_chars(self, chars: List[str], now_mono: float) -> Tuple[bool, bool]:
        """Return (space_edge_fired, abort_requested)."""
        abort_req = any(c in ("\n", "\r", "\x03") for c in chars)
        if " " not in chars:
            return False, abort_req
        quiet_gap = now_mono - self._last_seen
        since_fire = now_mono - self._last_fire
        self._last_seen = now_mono
        if quiet_gap >= self.quiet_sec and since_fire >= self.min_toggle_sec:
            self._last_fire = now_mono
            return True, abort_req
        return False, abort_req


def prepare_and_engage_leader_takeover(
    env,
    leader_bots: Dict[str, Any],
    follower_hold_14: np.ndarray,
    leader_bounds: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dt: float,
    key_poller: RawTerminalKeyPoller,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Zero-retreat Spacebar takeover handshake:

    1. Follower arms remain 100% FROZEN at follower_hold_14 (over the parcel; NEVER retreats!).
    2. Leader arms smoothly glide to match clip(follower_hold_14, wx250s_limits) and HOLD against gravity.
    3. Waits until operator holds the leader handles and pinches either leader trigger (or presses Space again).
    4. Releases leader arm torque into operator's hands and captures (follower_anchor, leader_anchor)
       so anchored delta teleop starts with an exact 0.000000 rad jump.
    """
    l_low, l_high, r_low, r_high = leader_bounds
    target_l = np.clip(np.asarray(follower_hold_14[0:6], dtype=np.float64), l_low, l_high)
    target_r = np.clip(np.asarray(follower_hold_14[7:13], dtype=np.float64), r_low, r_high)

    lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
    curr_l = np.asarray(lbots[0].arm.get_joint_positions(), dtype=np.float64)
    curr_r = np.asarray(lbots[1].arm.get_joint_positions(), dtype=np.float64)
    max_gap = max(float(np.max(np.abs(curr_l - target_l))), float(np.max(np.abs(curr_r - target_r))))
    align_sec = float(np.clip(0.40 + 0.75 * max_gap, 0.45, 1.30))

    print(
        f"\a  ⏸️  [从臂已原地锁住！绝不回退] 正在将双主臂移过来对齐从臂当前位置 ({align_sec:.1f}s)，请先松手待主臂到位...",
        flush=True,
    )
    for lbot in lbots:
        lbot.core.robot_set_operating_modes("group", "arm", "position")
        lbot.core.robot_set_operating_modes("single", "gripper", "position")
        torque_on(lbot)
        sync_arm_joint_commands_cache(lbot)

    move_arms(
        bot_list=lbots,
        target_pose_list=[target_l.tolist(), target_r.tolist()],
        moving_time=align_sec,
        dt=dt,
    )
    l_grip_goal = LEADER_GRIPPER_JOINT_OPEN if follower_hold_14[6] > 0.55 else LEADER_GRIPPER_JOINT_MID
    r_grip_goal = LEADER_GRIPPER_JOINT_OPEN if follower_hold_14[13] > 0.55 else LEADER_GRIPPER_JOINT_MID
    move_grippers(lbots, [l_grip_goal, r_grip_goal], moving_time=0.30, dt=dt)
    for lbot in lbots:
        lbot.core.robot_torque_enable("single", "gripper", False)

    key_poller.flush()
    print(
        "\a  👉 [双主臂已到位悬停！录制暂停中] 请双手握稳主臂手柄，然后【捏一下任一主臂扳机】(或再按一次空格) 即卸力开始操控！(按回车可放弃复位)",
        flush=True,
    )

    engage_tag = "扳机确认"
    t_wait0 = time.monotonic()
    while rclpy.ok():
        ch = key_poller.poll_key()
        if ch in ("\n", "\r", "\x03"):
            raise KeyboardInterrupt()
        if ch == " " and (time.monotonic() - t_wait0) >= 0.25:
            engage_tag = "二次空格确认"
            break
        lg_raw = float(get_arm_gripper_positions(lbots[0]))
        rg_raw = float(get_arm_gripper_positions(lbots[1]))
        if lg_raw < LEADER_GRIPPER_CLOSE_THRESH or rg_raw < LEADER_GRIPPER_CLOSE_THRESH:
            engage_tag = "右主臂扳机" if rg_raw < LEADER_GRIPPER_CLOSE_THRESH else "左主臂扳机"
            break
        time.sleep(0.02)

    release_leaders_for_takeover(leader_bots)
    time.sleep(0.03)
    key_poller.flush()
    follower_anchor = np.asarray(follower_hold_14, dtype=np.float64).copy()
    leader_anchor = np.asarray(get_action(env.robots), dtype=np.float64).copy()
    return follower_anchor, leader_anchor, engage_tag


def compute_anchored_teleop_target(
    follower_anchor: np.ndarray,
    leader_anchor: np.ndarray,
    leader_act: np.ndarray,
    grip_locked_left: bool,
    grip_locked_right: bool,
) -> Tuple[np.ndarray, bool, bool]:
    """Compute zero-jump 14-DoF follower target from anchored leader delta + smart gripper clutch."""
    desired = follower_anchor.copy()
    desired[0:6] = follower_anchor[0:6] + (leader_act[0:6] - leader_anchor[0:6])
    desired[7:13] = follower_anchor[7:13] + (leader_act[7:13] - leader_anchor[7:13])

    if grip_locked_left:
        if follower_anchor[6] > 0.55:
            if leader_anchor[6] < 0.42:
                if leader_act[6] >= 0.65:
                    grip_locked_left = False
            elif abs(leader_act[6] - leader_anchor[6]) > 0.06:
                grip_locked_left = False
        else:
            if leader_anchor[6] <= 0.42:
                if abs(leader_act[6] - leader_anchor[6]) > 0.06:
                    grip_locked_left = False
            elif leader_act[6] <= 0.42:
                grip_locked_left = False
    desired[6] = follower_anchor[6] if grip_locked_left else leader_act[6]

    if grip_locked_right:
        if follower_anchor[13] > 0.55:
            if leader_anchor[13] < 0.42:
                if leader_act[13] >= 0.65:
                    grip_locked_right = False
            elif abs(leader_act[13] - leader_anchor[13]) > 0.06:
                grip_locked_right = False
        else:
            if leader_anchor[13] <= 0.42:
                if abs(leader_act[13] - leader_anchor[13]) > 0.06:
                    grip_locked_right = False
            elif leader_act[13] <= 0.42:
                grip_locked_right = False
    desired[13] = follower_anchor[13] if grip_locked_right else leader_act[13]

    return desired, grip_locked_left, grip_locked_right


class LeftTriggerDoubleClickDetector:
    """Detects a rapid double-pinch (<0.45s tap, <0.70s gap) on leader_left trigger to hand control back (1 -> 0).

    Immune to untouched gravity droop (requires seeing open > -1.12 rad first) and immune to real
    mid-air flip grasps (which hold closed < -1.32 rad for 1.2-3.0s >> 0.45s).
    """

    CLICK_UP_RAD = -1.12
    CLICK_DOWN_RAD = -1.32
    MAX_TAP_HOLD_SEC = 0.45
    MAX_GAP_SEC = 0.70

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._state = 0  # 0=wait_down1, 1=in_down1, 2=wait_down2
        self._armed = False
        self._t_down1 = 0.0
        self._t_up1 = 0.0
        self.snap_buf_idx = 0
        self.snap_left_grip = 0.95

    def update(
        self,
        lg_raw: float,
        now_mono: float,
        buf_len: int,
        cur_left_grip: float,
    ) -> bool:
        if self._state == 0:
            if lg_raw > self.CLICK_UP_RAD:
                self._armed = True
            elif self._armed and lg_raw < self.CLICK_DOWN_RAD:
                self._state = 1
                self._t_down1 = now_mono
                self.snap_buf_idx = int(buf_len)
                self.snap_left_grip = float(cur_left_grip)
        elif self._state == 1:
            if (now_mono - self._t_down1) > self.MAX_TAP_HOLD_SEC:
                # Real sustained grasp during flip handover -> disarm until finger opens again
                self._state = 0
                self._armed = False
            elif lg_raw > self.CLICK_UP_RAD:
                self._state = 2
                self._t_up1 = now_mono
        elif self._state == 2:
            if (now_mono - self._t_up1) > self.MAX_GAP_SEC:
                self._state = 0
                self._armed = lg_raw > self.CLICK_UP_RAD
            elif lg_raw < self.CLICK_DOWN_RAD:
                self._state = 0
                self._armed = False
                return True
        return False


def wait_for_leader_triggers_released(leader_bots: Dict[str, Any], timeout_sec: float = 2.0) -> None:
    """Wait until operator releases pinched spring trigger back above LEADER_TRIGGER_RELEASE_RAD."""
    lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
    t0 = time.monotonic()
    while rclpy.ok() and (time.monotonic() - t0) < timeout_sec:
        lg = float(get_arm_gripper_positions(lbots[0]))
        rg = float(get_arm_gripper_positions(lbots[1]))
        if lg > LEADER_TRIGGER_RELEASE_RAD and rg > LEADER_TRIGGER_RELEASE_RAD:
            break
        time.sleep(0.02)
    time.sleep(0.08)


def wait_for_dagger_trial_start(
    parcel_idx: int,
    current_cat_id: int,
) -> Tuple[bool, int]:
    """Foot-pedal Spacebar (or Enter) trial launcher; 1/2/3/4 switches category; q quits."""
    cat_name = ROLLOUT_CATEGORIES[current_cat_id]
    print(
        f"\n[第 {parcel_idx} 件就绪 | 当前类别 {current_cat_id}:{cat_name}]\n"
        f"  👉 放好快递后：脚踩一下【空格】(或按回车) 开跑！(按 1/2/3/4 切类别，q 退出): ",
        end="",
        flush=True,
    )
    with RawTerminalKeyPoller() as kp:
        kp.wait_space_quiet(quiet_sec=0.65)
        kp.flush()
        while rclpy.ok():
            ch = kp.poll_key()
            if ch in ("q", "Q", "\x03"):
                print("q", flush=True)
                return False, current_cat_id
            if ch in ("1", "2", "3", "4"):
                current_cat_id = int(ch)
                cat_name = ROLLOUT_CATEGORIES[current_cat_id]
                print(f"\n  [已切类别 -> {current_cat_id}:{cat_name}] 放好快递后踩【空格】(或按回车) 开跑: ", end="", flush=True)
                continue
            if ch in (" ", "\n", "\r"):
                tag = "脚踩空格启动" if ch == " " else "回车启动"
                print(f"[{tag}]", flush=True)
                return True, current_cat_id
            time.sleep(0.02)
    return False, current_cat_id


def wait_for_dagger_autosave_choice(
    parcel_idx: int,
    cat_name_cur: str,
    n_steps: int,
    ep_duration: float,
    n_to: int,
    n_ifr: int,
) -> str:
    """Foot-pedal Spacebar = confirm save 's'; d / Backspace = discard 'd' (no blind timer)."""
    int_str = f" | 接管{n_to}次/{n_ifr}帧" if n_to > 0 else " | 模型自主"
    print(
        f"\a  📌 [标注第 {parcel_idx} 件 | {cat_name_cur} | {n_steps}步/{ep_duration:.1f}s{int_str}]\n"
        f"     👉 脚踩【空格】(或按 s/回车) = 记成功 (s) 存盘  |  按【d 或 退格键Backspace】= 失败作废不存: ",
        end="",
        flush=True,
    )
    shortcut_map = {"s": "s", "r": "r", "d": "d", "1": "f1", "2": "f2", "3": "f3", "f": "f"}
    with RawTerminalKeyPoller() as kp:
        kp.wait_space_quiet(quiet_sec=0.65)
        kp.flush()
        while rclpy.ok():
            ch = kp.poll_key()
            if ch is not None:
                if ch in (" ", "\n", "\r"):
                    print("s [成功存盘]", flush=True)
                    return "s"
                if ch in ("\x7f", "\x08"):
                    print("d [失败作废不存]", flush=True)
                    return "d"
                c_low = ch.lower()
                if c_low in shortcut_map:
                    chosen = shortcut_map[c_low]
                    print(f"{chosen}", flush=True)
                    return chosen
            time.sleep(0.02)
    return "d"


def return_followers_to_start(
    follower_bots: Dict[str, Any],
    dt: float,
    moving_time: float = 2.4,
    leader_bots: Optional[Dict[str, Any]] = None,
) -> None:
    start_arm_qpos = START_ARM_POSE[:6]
    bots = [follower_bots["follower_left"], follower_bots["follower_right"]]
    move_grippers(
        bots,
        [FOLLOWER_GRIPPER_JOINT_OPEN, FOLLOWER_GRIPPER_JOINT_OPEN],
        moving_time=0.45,
        dt=dt,
    )
    if leader_bots:
        lbots = [leader_bots["leader_left"], leader_bots["leader_right"]]
        for lbot in lbots:
            lbot.core.robot_set_operating_modes("group", "arm", "position")
            lbot.core.robot_set_operating_modes("single", "gripper", "position")
            torque_on(lbot)
            sync_arm_joint_commands_cache(lbot)
        move_arms(
            bot_list=bots + lbots,
            target_pose_list=[start_arm_qpos] * 4,
            moving_time=moving_time,
            dt=dt,
        )
        move_grippers(lbots, [LEADER_GRIPPER_JOINT_MID, LEADER_GRIPPER_JOINT_MID], moving_time=0.35, dt=dt)
        for lbot in lbots:
            lbot.core.robot_torque_enable("single", "gripper", False)
    else:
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


def smooth_arm_chunk(abs_chunk: np.ndarray, lam: float = 5.0, iters: int = 60) -> np.ndarray:
    """Zero-phase free-endpoint Laplacian smoothing on the 12 arm joints (grippers untouched).

    Eliminates >90% of high-frequency 10-step flow ODE sawtooth noise while actually reducing
    trajectory MAE and keeping gripper open/close transitions crisp.
    """
    if lam <= 0.0 or len(abs_chunk) < 3:
        return abs_chunk
    out = abs_chunk.copy()
    arm_idx = list(ARM_COLS)
    orig = out[:, arm_idx].copy()
    cur = orig.copy()
    denom_mid = 1.0 + 2.0 * lam
    denom_end = 1.0 + lam
    for _ in range(iters):
        nxt = cur.copy()
        nxt[0] = (orig[0] + lam * cur[1]) / denom_end
        nxt[-1] = (orig[-1] + lam * cur[-2]) / denom_end
        nxt[1:-1] = (orig[1:-1] + lam * (cur[:-2] + cur[2:])) / denom_mid
        cur = nxt
    out[:, arm_idx] = cur
    return out


def stream_substepped_cmd(
    env,
    prev_cmd: np.ndarray,
    cmd: np.ndarray,
    step_dt: float,
    substeps: int = 3,
    step_t0: Optional[float] = None,
    shadow_leader_bots: Optional[Dict[str, Any]] = None,
    leader_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> None:
    """Interpolate each 20 Hz waypoint into sub-steps (default 3x -> 60 Hz) for smooth P=800/D=0 servos."""
    t0 = time.monotonic() if step_t0 is None else step_t0
    n_sub = max(1, int(substeps))
    if n_sub == 1:
        env.step(cmd, get_obs=False)
        if shadow_leader_bots:
            l_q = np.clip(cmd[0:6], leader_bounds[0], leader_bounds[1]) if leader_bounds else cmd[0:6]
            r_q = np.clip(cmd[7:13], leader_bounds[2], leader_bounds[3]) if leader_bounds else cmd[7:13]
            shadow_leader_bots["leader_left"].arm.set_joint_positions(l_q, blocking=False)
            shadow_leader_bots["leader_right"].arm.set_joint_positions(r_q, blocking=False)
        rem = step_dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
        return

    sub_dt = step_dt / float(n_sub)
    delta = cmd - prev_cmd
    for k in range(1, n_sub + 1):
        sub_cmd = prev_cmd + (float(k) / float(n_sub)) * delta
        env.step(sub_cmd, get_obs=False)
        if shadow_leader_bots:
            l_q = np.clip(sub_cmd[0:6], leader_bounds[0], leader_bounds[1]) if leader_bounds else sub_cmd[0:6]
            r_q = np.clip(sub_cmd[7:13], leader_bounds[2], leader_bounds[3]) if leader_bounds else sub_cmd[7:13]
            shadow_leader_bots["leader_left"].arm.set_joint_positions(l_q, blocking=False)
            shadow_leader_bots["leader_right"].arm.set_joint_positions(r_q, blocking=False)
        rem = (t0 + k * sub_dt) - time.monotonic()
        if rem > 0:
            time.sleep(rem)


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


def compute_rtc_trigger_wp(
    start_idx: int,
    exec_horizon: int,
    delay_steps: int,
    horizon: int = 32,
    abs_chunk: Optional[np.ndarray] = None,
    allow_right_lock: bool = False,
) -> tuple[int, str]:
    """Compute adaptive RTC prefetch trigger waypoint with Phase-Gated Flip/Grasp Lock.

    - High-altitude initial descent (allow_right_lock=False): NEVER locks on far-future
      right-gripper predictions so the arm descends smoothly into the 5cm pre-grasp focus zone.
    - Post-focus / flip handover phase: protects active right-gripper grasp or left-gripper
      flip handover from mid-closure chunk cuts by extending trigger_wp to wp=25..26.
    """
    base_desired = int(start_idx) + max(1, int(exec_horizon) - int(delay_steps))
    upper_normal = max(int(start_idx) + 1, int(horizon) - max(int(delay_steps), 1) - 3)
    normal_wp = min(base_desired, upper_normal)

    if abs_chunk is not None and len(abs_chunk) >= int(start_idx) + 6:
        win_end = min(len(abs_chunk), int(start_idx) + 22)
        r_cur = float(abs_chunk[int(start_idx), 13])
        r_min = float(np.min(abs_chunk[int(start_idx):win_end, 13]))
        l_cur = float(abs_chunk[int(start_idx), 6])
        l_min = float(np.min(abs_chunk[int(start_idx):win_end, 6]))

        r_closing = allow_right_lock and (r_cur > 0.58 and r_min < 0.55 and (r_cur - r_min) > 0.16)
        l_closing = (l_cur > 0.78 and l_min < 0.68 and (l_cur - l_min) > 0.18)
        if r_closing or l_closing:
            locked_wp = max(normal_wp, min(int(horizon) - max(int(delay_steps), 1) - 1, 26))
            tag = "右爪抓取锁" if r_closing else "左爪翻面锁"
            return locked_wp, tag

    return normal_wp, ""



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
    qpos_capture: Optional[np.ndarray] = None
    raw_chunk: Optional[np.ndarray] = None
    error: Optional[str] = None


class AsyncRTCWorker:
    """Dedicated background WebSocket inference worker (never touches ROS2/RealEnv)."""

    def __init__(self, ws, instruction: str, jpeg_quality: int, smooth_lam: float = 5.0) -> None:
        self._ws = ws
        self._instruction = instruction
        self._jpeg_quality = jpeg_quality
        self._smooth_lam = float(smooth_lam)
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
                abs_chunk = smooth_arm_chunk(
                    reconstruct_absolute_chunk(req.qpos_capture, raw_chunk),
                    lam=self._smooth_lam,
                )
                res = AsyncRTCResult(
                    epoch_id=req.epoch_id,
                    capture_tick=req.capture_tick,
                    abs_chunk=abs_chunk,
                    rtt_ms=rtt_ms,
                    qpos_capture=req.qpos_capture.copy(),
                    raw_chunk=raw_chunk,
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
    step_scale: float = 1.0,
) -> np.ndarray:
    cmd = desired.copy()
    max_arm_step = MAX_ARM_STEP_RAD * float(step_scale)
    cmd[0:6] = prev_cmd[0:6] + np.clip(cmd[0:6] - prev_cmd[0:6], -max_arm_step, max_arm_step)
    cmd[7:13] = prev_cmd[7:13] + np.clip(cmd[7:13] - prev_cmd[7:13], -max_arm_step, max_arm_step)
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


def check_nonblocking_enter_stop() -> bool:
    """Allow operator to press [Enter] (in addition to Ctrl+C) during motion to safely abort & label."""
    try:
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.0)[0]:
            _ = sys.stdin.readline()
            return True
    except Exception:
        pass
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ws-url", default="ws://172.17.0.1:32195", help="Wall-OSS-0.5 WebSocket URL")
    parser.add_argument("--robot-config", default="aloha_stationary_threecam")
    parser.add_argument("--base-config-dir", default="/root/interbotix_ws/src/aloha/config")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--policy-hz", type=float, default=20.0, help="Base training frequency (20 Hz)")
    parser.add_argument("--speed-scale", type=float, default=1.0, help="Execution speed multiplier (e.g. 1.0 - 1.35)")
    parser.add_argument("--exec-horizon", type=int, default=None, help="Base steps per chunk before adaptive grasp lock (default: 12 sync / 13 rtc)")
    parser.add_argument("--blend-steps", type=int, default=1, help="Cross-chunk linear blend steps (default: 1)")
    parser.add_argument("--smooth-lam", type=float, default=0.8, help="Zero-phase Laplacian chunk smoothing lambda on arms (default: 0.8 for v2; 0=off)")
    parser.add_argument("--arm-ema", type=float, default=1.0, help="Causal real-time arm EMA alpha in (0,1] (default: 1.0 zero-lag for v2)")
    parser.add_argument("--substeps", type=int, default=3, help="Servo interpolation substeps per 20Hz waypoint (default: 3 -> 60Hz)")
    parser.add_argument("--max-episode-sec", type=float, default=18.0, help="Max seconds per parcel before reset (v2 ~10-11s)")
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
    parser.add_argument("--rtc-delay", type=int, default=4, help="RTC prefix delay d in steps (default: 4 for H100 ~240ms RTT; 0=auto)")
    parser.add_argument("--rtc-beta", type=float, default=3.0, help="RTC PiGDM guidance cap beta (default: 3.0)")
    parser.add_argument("--rtc-vjp", action="store_true", help="Enable full autograd VJP suffix coupling (~480ms vs ~240ms Fast-OT)")
    parser.add_argument("--rtc-fast", action="store_true", default=True, help="Default: fast conditional OT RTC (~240ms)")

    # 4-Category Evaluation & Closed-Loop Rollout Recording flags (for Tier-1 HG-DAgger/Flow-DPO & Tier-2 Value Critic)
    parser.add_argument("--save-rollout", action="store_true", help="Enable 4xN category scoreboard + zero-latency HDF5 closed-loop rollout recording")
    parser.add_argument("--dagger", action="store_true", help="Enable Tier-1 HG-DAgger + Flow-DPO online leader-arm zero-jump takeover collection")
    parser.add_argument("--takeover-force-rad", type=float, default=0.22, help="Auto-takeover threshold (rad) when operator grabs/holds shadowing leader arm")
    parser.add_argument("--ckpt-tag", default="12_12363", help="Checkpoint tag for rollout directory & summary CSV (default: 12_12363)")
    parser.add_argument("--rollout-root", default=None, help="Container path for saved closed-loop rollouts / dagger episodes")
    parser.add_argument("--trials-per-cat", type=int, default=10, help="Target trials per category on the scoreboard (default: 10)")
    args = parser.parse_args()
    if args.dagger:
        args.rtc = True
        args.save_rollout = True
        if args.max_episode_sec == 18.0:
            args.max_episode_sec = 25.0
    if args.rollout_root is None:
        args.rollout_root = "/app/aloha_data/parcel_dagger_v2" if args.dagger else "/app/aloha_data/parcel_rollouts_v2"
    use_rtc_fast = not args.rtc_vjp

    exec_horizon = args.exec_horizon if args.exec_horizon is not None else (13 if args.rtc else 12)
    if not (0.3 <= args.speed_scale <= 1.8):
        raise ValueError("--speed-scale 建议在 [0.3, 1.8] 范围内")
    if not (4 <= exec_horizon <= 30):
        raise ValueError("--exec-horizon 需在 [4, 30] 范围内")
    if not (0.15 <= args.arm_ema <= 1.0):
        raise ValueError("--arm-ema 需在 [0.15, 1.0] 范围内")
    if not (1 <= args.substeps <= 6):
        raise ValueError("--substeps 需在 [1, 6] 范围内")

    right_min_norm = float(np.clip(FOLLOWER_GRIPPER_JOINT_NORMALIZE_FN(args.right_gripper_safe_min_joint), 0.0, 0.8))
    gripper_span_rad = float(FOLLOWER_GRIPPER_JOINT_OPEN - FOLLOWER_GRIPPER_JOINT_CLOSE)

    raw_cfg = load_yaml_file("robot", args.robot_config, args.base_config_dir)
    robot_cfg = dict(raw_cfg.get("robot", raw_cfg))
    if not args.dagger:
        robot_cfg["leader_arms"] = []  # Never touch leader arms during pure autonomous deployment

    # Disable ROS2 C++ SIGINT auto-shutdown so pressing Ctrl+C mid-episode catches KeyboardInterrupt
    # cleanly WITHOUT invalidating the rclpy context (allowing return-to-start, HDF5 save, and next trial!).
    if not rclpy.ok():
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = create_interbotix_global_node("aloha")

    env = None
    ws = None
    rtc_worker: Optional[AsyncRTCWorker] = None
    leader_bots: Optional[Dict[str, Any]] = None
    try:
        env = RealEnv(node=node, setup_robots=False, setup_base=False, config=robot_cfg)
        robot_startup(node)

        follower_bots = {
            "follower_left": env.robots["follower_left"],
            "follower_right": env.robots["follower_right"],
        }
        leader_bounds: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        if args.dagger:
            leader_bots = {
                "leader_left": env.robots["leader_left"],
                "leader_right": env.robots["leader_right"],
            }
            ll_low, ll_high = compute_leader_urdf_bounds(leader_bots["leader_left"])
            lr_low, lr_high = compute_leader_urdf_bounds(leader_bots["leader_right"])
            leader_bounds = (ll_low, ll_high, lr_low, lr_high)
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
        ws = ws_client.connect(args.ws_url, max_size=None, open_timeout=15, ping_interval=None, proxy=None)
        server_meta = msgpack.unpackb(ws.recv(), object_hook=decode_msgpack_numpy_hook, raw=False)
        print(f"[网络] 已连接 H100 推理服务，metadata={server_meta}", flush=True)

        if args.dry_run:
            raw_chunk, rtt_ms = query_walloss_chunk(
                ws, qpos_now, obs["images"], args.instruction, args.jpeg_quality, rtc_cfg=None
            )
            abs_raw = reconstruct_absolute_chunk(qpos_now, raw_chunk)
            abs_chunk = smooth_arm_chunk(abs_raw, lam=args.smooth_lam)
            arm_idx = list(ARM_COLS)
            raw_d2 = float(np.abs(np.diff(abs_raw[:, arm_idx], n=2, axis=0)).max())
            smt_d2 = float(np.abs(np.diff(abs_chunk[:, arm_idx], n=2, axis=0)).max())
            rtc_report = "未开启 (加 --rtc 可同步测试异步 RTC 引导)"
            if args.rtc:
                d_test = args.rtc_delay or 6
                prev_rel = shift_abs_chunk_to_rtc_rel(abs_chunk, shift_wp=12, new_qpos=qpos_now, horizon=32)
                rtc_test_cfg = {
                    "prev_rel_action": prev_rel.tolist(),
                    "delay": d_test,
                    "exec_horizon": exec_horizon,
                    "trans_steps": 3,
                    "valid_len": max(1, 32 - 12),
                    "beta": args.rtc_beta,
                    "mode": "fast" if use_rtc_fast else "vjp",
                }
                raw_rtc, rtc_ms = query_walloss_chunk(
                    ws, qpos_now, obs["images"], args.instruction, args.jpeg_quality, rtc_cfg=rtc_test_cfg
                )
                abs_rtc = reconstruct_absolute_chunk(qpos_now, raw_rtc)
                pin_err = float(np.max(np.abs(abs_rtc[:d_test, arm_idx] - abs_chunk[12 : 12 + d_test, arm_idx])))
                rtc_report = f"推理耗时 {rtc_ms:.1f} ms | 前缀 {d_test} 步钉死最大误差 = {pin_err:.5f} rad"

            preview_path = "/app/aloha_data/parcel_sorting/_last_deploy_dryrun.jpg"
            save_dryrun_preview(obs["images"], preview_path)
            print("==================================================================")
            print(" [DRY-RUN 预检通过 — 未发送任何电机/力矩指令]")
            print(f"  三路相机分辨率 : {[obs['images'][c].shape for c in CAM_TO_VIEW]}")
            print(f"  当前双从臂 qpos: {np.round(qpos_now, 3).tolist()}")
            print(f"  同步首块耗时   : {rtt_ms:.1f} ms")
            print(f"  异步 RTC 验证  : {rtc_report}")
            print(f"  平滑抑抖效果   : max|d2| {raw_d2:.4f} -> {smt_d2:.4f} rad (lam={args.smooth_lam}, ema={args.arm_ema}, {int(args.policy_hz*args.substeps)}Hz 插值)")
            print(f"  32步左臂最大增量: {np.round(np.abs(raw_chunk[:, 0:6]).max(0), 4).tolist()} rad")
            print(f"  32步右臂最大增量: {np.round(np.abs(raw_chunk[:, 7:13]).max(0), 4).tolist()} rad")
            print(f"  预测夹爪范围   : L=[{raw_chunk[:,6].min():.3f}, {raw_chunk[:,6].max():.3f}], "
                  f"R=[{raw_chunk[:,13].min():.3f}, {raw_chunk[:,13].max():.3f}]")
            print(f"  预览截图已保存 : /home/jodell/aloha_data/parcel_sorting/_last_deploy_dryrun.jpg")
            print("==================================================================")
            return 0

        setup_followers_for_deploy(follower_bots, dt=env.dt)
        if args.dagger and leader_bots is not None:
            print("[DAgger 初始化] 正在同步双主臂至起始位姿（主臂夹爪扳机卸力待命）...", flush=True)
            setup_leaders_for_dagger(leader_bots, dt=env.dt)
        if args.rtc:
            rtc_worker = AsyncRTCWorker(ws, args.instruction, args.jpeg_quality, smooth_lam=args.smooth_lam)

        parcel_idx = 1
        base_dt = 1.0 / args.policy_hz
        start_arm_vec = np.asarray(START_ARM_POSE[:6], dtype=np.float64)
        ema_rtt_ms = 220.0

        rollout_dir = Path(args.rollout_root) / str(args.ckpt_tag)
        rollout_csv = rollout_dir / "rollout_summary.csv"
        host_rollout_str = str(rollout_dir).replace("/app/aloha_data", "/home/jodell/aloha_data")
        rollout_rows: List[Dict[str, Any]] = load_rollout_history(rollout_csv) if args.save_rollout else []
        default_init_cat = 3 if args.dagger else 1  # Default to Cat3_有件反面 first in DAgger mode!
        current_cat_id = (
            pick_default_next_category(rollout_rows, default_init_cat, args.trials_per_cat, dagger=args.dagger)
            if args.save_rollout
            else 1
        )

        while rclpy.ok():
            if args.save_rollout:
                rollout_rows = load_rollout_history(rollout_csv)
                current_cat_id = pick_default_next_category(
                    rollout_rows, current_cat_id, args.trials_per_cat, dagger=args.dagger
                )
                print_rollout_scoreboard(rollout_rows, args.ckpt_tag, host_rollout_str, args.trials_per_cat)
                if args.dagger and leader_bots is not None:
                    go_ok, current_cat_id = wait_for_dagger_trial_start(parcel_idx, current_cat_id)
                    if not go_ok:
                        print_rollout_scoreboard(rollout_rows, args.ckpt_tag, host_rollout_str, args.trials_per_cat)
                        print("[退出] 结束 DAgger 在线接管采集循环。")
                        break
                    cat_name_cur = ROLLOUT_CATEGORIES[current_cat_id]
                else:
                    cat_name_cur = ROLLOUT_CATEGORIES[current_cat_id]
                    try:
                        ans = input(
                            f"\n[第 {parcel_idx} 件 | 默认类别 {current_cat_id}:{cat_name_cur}] "
                            f"放好快递后：直接[回车]测当前类，输 1/2/3/4 切类别并开跑，输 q 退出: "
                        ).strip().lower()
                    except EOFError:
                        break
                    if ans in ("q", "quit", "exit"):
                        print_rollout_scoreboard(rollout_rows, args.ckpt_tag, host_rollout_str, args.trials_per_cat)
                        print("[退出] 结束盲测录制循环（从臂保持当前起始位姿力矩）。")
                        break
                    if ans in ("1", "2", "3", "4"):
                        current_cat_id = int(ans)
                    elif ans != "":
                        print("  [提示] 请输入 1/2/3/4、直接回车、或 q 退出。")
                        continue
                    cat_name_cur = ROLLOUT_CATEGORIES[current_cat_id]
            else:
                try:
                    ans = input(
                        f"\n[第 {parcel_idx} 件就绪 | {mode_label}] 请放好快递后按 [回车] 开始，输入 q 退出: "
                    ).strip().lower()
                except EOFError:
                    break
                if ans in ("q", "quit", "exit"):
                    print("[退出] 结束部署循环（从臂保持当前起始位姿力矩；如需休眠请运行 sleep.py）。")
                    break
                cat_name_cur = ""

            obs = env.get_observation(wait_for_new_images=True, last_image_frame_counts={}, image_timeout=0.5)
            last_counts = dict(obs["image_frame_counts"])
            prev_cmd = np.asarray(obs["qpos"], dtype=np.float64).copy()

            rollout_buf: Optional[RolloutEpisodeBuffer] = (
                RolloutEpisodeBuffer(
                    category_id=current_cat_id,
                    category_name=cat_name_cur,
                    ckpt_tag=str(args.ckpt_tag),
                    mode_label=mode_label,
                    instruction=args.instruction,
                )
                if args.save_rollout
                else None
            )

            ep_t0 = time.monotonic()
            moved_from_start = False
            right_grasped = False
            reached_target_box = False
            right_released_after_grasp = False
            settled_steps = 0
            ep_aborted = False
            quit_after_abort = False

            cat_banner = f" | 录制类别=[{current_cat_id}] {cat_name_cur}" if args.save_rollout else ""
            if args.dagger:
                print(
                    f"[第 {parcel_idx} 件启动{cat_banner} | 脚踏空格 HG-DAgger 模式]\n"
                    f"  🟢 模型自主：双主臂实时镜像跟随（双手虚扶在主臂手柄旁，扳机完全卸力无弹簧）\n"
                    f"  🔴 脚踩一下【空格】= 瞬间卸力 0 跳变人工接管！（从臂绝不回退）\n"
                    f"  🟢 脚再踩一下【空格】= 无缝交还给模型继续完成后面动作！（若后面又偏可再踩空格接管）\n"
                    f"  ✅ 放进目标框松爪自动复位 -> 脚踩【空格】= 记成功存盘(s)，按 d/退格键 = 失败作废不存",
                    flush=True,
                )
            else:
                print(
                    f"[第 {parcel_idx} 件启动{cat_banner}] 模式={mode_label}, speed_scale={args.speed_scale:.2f}x, "
                    f"运行中随时按 [回车] 或 Ctrl+C 可安全中止并标注本条...",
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
                        abs_chunk = smooth_arm_chunk(
                            reconstruct_absolute_chunk(qpos_query, raw_chunk),
                            lam=args.smooth_lam,
                        )
                        if rollout_buf is not None:
                            rollout_buf.record_chunk(
                                capture_tick=len(rollout_buf.qpos_list),
                                qpos_cap=qpos_query,
                                raw_rel=raw_chunk,
                                abs_ch=abs_chunk,
                                rtt_ms=rtt_ms,
                                kind=0,
                            )
                        n_exec = min(exec_horizon, len(abs_chunk))
                        chunk_idx += 1

                        print(
                            f"  [SYNC chunk {chunk_idx:02d} | t={elapsed:4.1f}s | infer={rtt_ms:5.1f}ms] "
                            f"R_arm={np.round(qpos_query[7:13],2).tolist()}->{np.round(abs_chunk[n_exec-1,7:13],2).tolist()} | "
                            f"L_grip={qpos_query[6]:.2f}->{abs_chunk[:n_exec,6].min():.2f}, "
                            f"R_grip={qpos_query[13]:.2f}->{abs_chunk[:n_exec,13].min():.2f}",
                            flush=True,
                        )

                        done_parcel = False
                        for h in range(n_exec):
                            step_t0 = time.monotonic()
                            raw_step_target = abs_chunk[h].copy()
                            desired = raw_step_target.copy()
                            if chunk_idx > 1 and h < args.blend_steps:
                                alpha = float(h + 1) / float(args.blend_steps + 1)
                                desired = (1.0 - alpha) * prev_cmd + alpha * desired
                            if args.arm_ema < 1.0:
                                desired[0:6] = args.arm_ema * desired[0:6] + (1.0 - args.arm_ema) * prev_cmd[0:6]
                                desired[7:13] = args.arm_ema * desired[7:13] + (1.0 - args.arm_ema) * prev_cmd[7:13]

                            grip_delta = max(abs(desired[6] - prev_cmd[6]), abs(desired[13] - prev_cmd[13]))
                            eff_speed = 1.0 if grip_delta > 0.04 else args.speed_scale
                            step_dt = base_dt / eff_speed

                            cmd = apply_command_safety(
                                desired, prev_cmd, left_low, left_high, right_low, right_high,
                                right_min_norm, gripper_span_rad, step_dt,
                            )
                            if rollout_buf is not None:
                                step_obs = env.get_observation(wait_for_new_images=False)
                                rollout_buf.record_step(step_t0 - ep_t0, step_obs, raw_step_target, cmd, stage_code=0)
                            arm_motion = max(
                                float(np.max(np.abs(cmd[0:6] - prev_cmd[0:6]))),
                                float(np.max(np.abs(cmd[7:13] - prev_cmd[7:13]))),
                            )
                            stream_substepped_cmd(env, prev_cmd, cmd, step_dt, args.substeps, step_t0=step_t0)
                            prev_cmd = cmd

                            if check_nonblocking_enter_stop():
                                raise KeyboardInterrupt()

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
                            if not args.no_auto_stop:
                                settled_steps = (settled_steps + 1) if (right_released_after_grasp and arm_motion < 0.012) else 0
                                if settled_steps >= 12:
                                    print(f"\n[第 {parcel_idx} 件完成] 右爪已完成放件并收臂 (用时 {time.monotonic()-ep_t0:.1f}s)！")
                                    done_parcel = True
                                    break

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
                    if rollout_buf is not None:
                        rollout_buf.record_chunk(0, qpos_init, boot_res.raw_chunk, boot_res.abs_chunk, boot_res.rtt_ms, kind=1)

                    ema_rtt_ms = min(boot_res.rtt_ms, 275.0)
                    eff_hz = args.policy_hz * args.speed_scale
                    delay_steps = args.rtc_delay if (args.rtc_delay and args.rtc_delay > 0) else int(np.clip(math.ceil((ema_rtt_ms / 1000.0) * eff_hz) + 1, 4, 7))
                    pregrasp_focused = False
                    trig0, _ = compute_rtc_trigger_wp(
                        0, exec_horizon, delay_steps, 32, abs_chunk=boot_res.abs_chunk, allow_right_lock=False
                    )
                    active = ActiveRTCChunk(
                        chunk_id=1,
                        abs_chunk=boot_res.abs_chunk,
                        start_idx=0,
                        trigger_wp=trig0,
                        rtt_ms=boot_res.rtt_ms,
                    )
                    wp = 0
                    tick_count = 0
                    blend_rem = 0
                    prefetch_fired_for_chunk = False
                    intervention = 0  # 0 = policy autonomous, 1 = human leader takeover
                    follower_anchor = prev_cmd.copy()
                    leader_anchor = prev_cmd.copy()
                    grip_locked_left = True
                    grip_locked_right = True
                    foot_space = FootSpacebarDebouncer(
                        quiet_sec=0.65,
                        min_toggle_sec=0.85,
                        start_held_now=time.monotonic(),
                    )
                    print(
                        f"  [RTC chunk 01 | boot={boot_res.rtt_ms:5.1f}ms | d={delay_steps}, trigger_wp={active.trigger_wp}] "
                        f"混合流启动: 高空下探 -> 贴近5cm定焦合爪 -> 全程异步RTC",
                        flush=True,
                    )

                    with RawTerminalKeyPoller() as key_poller:
                        key_poller.flush()
                        foot_space = FootSpacebarDebouncer(
                            quiet_sec=0.65,
                            min_toggle_sec=0.85,
                            start_held_now=time.monotonic(),
                        )
                        while rclpy.ok():
                            step_t0 = time.monotonic()
                            elapsed = step_t0 - ep_t0
                            if elapsed >= args.max_episode_sec:
                                print(f"\n[第 {parcel_idx} 件] 达到单件时长上限 ({args.max_episode_sec:.1f}s)，平滑复位。")
                                if args.dagger and not right_released_after_grasp:
                                    ep_aborted = True
                                break

                            space_pressed, abort_pressed = foot_space.process_chars(key_poller.poll_all(), step_t0)
                            if abort_pressed:
                                raise KeyboardInterrupt()

                            # ==================== DAGGER FOOT-PEDAL SPACEBAR TRANSITIONS ====================
                            if args.dagger and leader_bots is not None and leader_bounds is not None:
                                if intervention == 0 and space_pressed:
                                    # Instant 0.00s zero-jump takeover (leaders are already shadowing followers!)
                                    release_leaders_for_takeover(leader_bots)
                                    rtc_worker.set_epoch(-parcel_idx)
                                    if rollout_buf is not None:
                                        rollout_buf.record_takeover_bifurcation(
                                            step_idx=len(rollout_buf.qpos_list),
                                            qpos_now=prev_cmd,
                                            rejected_abs_tail=active.abs_chunk[min(wp, len(active.abs_chunk) - 1) :],
                                        )
                                    time.sleep(0.015)
                                    follower_anchor = prev_cmd.copy()
                                    leader_anchor = np.asarray(get_action(env.robots), dtype=np.float64).copy()
                                    grip_locked_left = True
                                    grip_locked_right = True
                                    intervention = 1
                                    step_t0 = time.monotonic()
                                    print(
                                        f"\a  >>> [脚踏空格 -> 人工接管 🔴 | t={elapsed:4.1f}s, step={tick_count}] "
                                        f"双主臂已卸力 0 跳变接手！救回后再踩一下【空格】即可交还模型 <<<",
                                        flush=True,
                                    )

                                elif intervention == 1 and space_pressed:
                                    # Hand control BACK to Wall-OSS-0.5 seamlessly from the human-rescued state!
                                    t_hb0 = time.monotonic()
                                    if prev_cmd[13] < 0.58:
                                        moved_from_start = True
                                        right_grasped = True
                                    print(
                                        f"\a  <<< [脚踏空格 -> 交还模型自主 🟢 | t={elapsed:4.1f}s] 从臂保持夹持，正在对齐主臂并重规划 RTC...",
                                        flush=True,
                                    )
                                    curr_ll = np.asarray(leader_bots["leader_left"].arm.get_joint_positions(), dtype=np.float64)
                                    curr_lr = np.asarray(leader_bots["leader_right"].arm.get_joint_positions(), dtype=np.float64)
                                    hb_gap = max(
                                        float(np.max(np.abs(curr_ll - np.clip(prev_cmd[0:6], leader_bounds[0], leader_bounds[1])))),
                                        float(np.max(np.abs(curr_lr - np.clip(prev_cmd[7:13], leader_bounds[2], leader_bounds[3])))),
                                    )
                                    hb_align_sec = float(np.clip(0.20 + 0.65 * hb_gap, 0.22, 0.65))
                                    realign_leaders_for_shadow(
                                        leader_bots, prev_cmd, leader_bounds, dt=env.dt, moving_time=hb_align_sec
                                    )
                                    rtc_worker.wait_idle(timeout=1.5)
                                    rtc_worker.set_epoch(parcel_idx)
                                    pre_counts = dict(env.get_image_frame_counts())
                                    resume_obs = env.get_observation(
                                        wait_for_new_images=True,
                                        last_image_frame_counts=pre_counts,
                                        image_timeout=0.30,
                                    )
                                    qpos_res = np.asarray(resume_obs["qpos"], dtype=np.float64).copy()
                                    res_req = AsyncRTCRequest(
                                        epoch_id=parcel_idx,
                                        capture_tick=tick_count,
                                        qpos_capture=qpos_res,
                                        images_capture={c: resume_obs["images"][c].copy() for c in CAM_TO_VIEW},
                                        rtc_cfg={},
                                    )
                                    rtc_worker.submit(res_req)
                                    res_out = None
                                    while rclpy.ok():
                                        res_out = rtc_worker.pop_ready(parcel_idx)
                                        if res_out is not None:
                                            break
                                        time.sleep(0.004)
                                    if res_out is None or res_out.error:
                                        raise RuntimeError(f"交还模型重规划失败: {None if res_out is None else res_out.error}")
                                    if rollout_buf is not None:
                                        rollout_buf.record_chunk(
                                            tick_count, qpos_res, res_out.raw_chunk, res_out.abs_chunk, res_out.rtt_ms, kind=1
                                        )
                                    pregrasp_focused = True
                                    trig_res, _ = compute_rtc_trigger_wp(
                                        0, exec_horizon, delay_steps, 32, abs_chunk=res_out.abs_chunk, allow_right_lock=True
                                    )
                                    active = ActiveRTCChunk(
                                        chunk_id=active.chunk_id + 1,
                                        abs_chunk=res_out.abs_chunk,
                                        start_idx=0,
                                        trigger_wp=trig_res,
                                        rtt_ms=res_out.rtt_ms,
                                    )
                                    wp = 0
                                    blend_rem = 2
                                    prefetch_fired_for_chunk = False
                                    intervention = 0
                                    t_hb_end = time.monotonic()
                                    key_poller.flush()
                                    foot_space.mark_released_after_pause(t_hb_end, still_holding_space=True)
                                    ep_t0 += (t_hb_end - t_hb0)
                                    step_t0 = t_hb_end
                                    elapsed = step_t0 - ep_t0
                                    print(
                                        f"  <<< [模型已接手 🟢 | infer={res_out.rtt_ms:5.1f}ms] 继续自主运行（若后续又偏，可随时再踩空格接管！）",
                                        flush=True,
                                    )

                            # ==================== HUMAN TELEOP EXECUTION BRANCH (intervention == 1) ====================
                            if intervention == 1 and leader_bots is not None:
                                leader_act = np.asarray(get_action(env.robots), dtype=np.float64)
                                desired, grip_locked_left, grip_locked_right = compute_anchored_teleop_target(
                                    follower_anchor=follower_anchor,
                                    leader_anchor=leader_anchor,
                                    leader_act=leader_act,
                                    grip_locked_left=grip_locked_left,
                                    grip_locked_right=grip_locked_right,
                                )

                                cmd = apply_command_safety(
                                    desired,
                                    prev_cmd,
                                    left_low,
                                    left_high,
                                    right_low,
                                    right_high,
                                    right_min_norm,
                                    gripper_span_rad,
                                    base_dt,
                                    step_scale=1.60,
                                )
                                model_ref_wp = active.abs_chunk[min(wp, len(active.abs_chunk) - 1)].copy()
                                if rollout_buf is not None:
                                    step_obs = env.get_observation(wait_for_new_images=False)
                                    rollout_buf.record_step(
                                        step_t0 - ep_t0, step_obs, model_ref_wp, cmd, stage_code=4, intervention=1
                                    )
                                arm_motion = max(
                                    float(np.max(np.abs(cmd[0:6] - prev_cmd[0:6]))),
                                    float(np.max(np.abs(cmd[7:13] - prev_cmd[7:13]))),
                                )
                                stream_substepped_cmd(env, prev_cmd, cmd, base_dt, args.substeps, step_t0=step_t0)
                                prev_cmd = cmd
                                tick_count += 1
                                if wp < len(active.abs_chunk) - 1:
                                    wp += 1

                                disp = max(
                                    float(np.linalg.norm(cmd[0:6] - start_arm_vec)),
                                    float(np.linalg.norm(cmd[7:13] - start_arm_vec)),
                                )
                                if disp > 0.30:
                                    moved_from_start = True
                                if moved_from_start and cmd[13] < 0.58:
                                    right_grasped = True
                                if right_grasped and cmd[7] < -0.23 and cmd[13] < 0.52:
                                    reached_target_box = True
                                if cmd[13] < 0.55 or cmd[6] < 0.38:
                                    right_released_after_grasp = False
                                elif reached_target_box and cmd[13] > 0.68:
                                    right_released_after_grasp = True
                                if not args.no_auto_stop:
                                    returned_home = (
                                        right_released_after_grasp
                                        and abs(float(cmd[7])) < 0.18
                                        and float(cmd[8]) < -0.78
                                        and float(cmd[9]) > 0.95
                                    )
                                    settled_steps = (settled_steps + 1) if (right_released_after_grasp and arm_motion < 0.025) else 0
                                    if returned_home or settled_steps >= 13:
                                        print(f"\n\a[第 {parcel_idx} 件完成 | 放件松爪已识别] 自动收臂复位中 (用时 {time.monotonic()-ep_t0:.1f}s)！")
                                        break
                                continue

                            # ==================== POLICY AUTONOMOUS BRANCH (intervention == 0) ====================
                            # Stage 2 Gate: True ~5cm Pre-Grasp Visual Focus Re-plan when right arm is actually over parcel (R_waist>=0.22, R_sh>=-0.34)
                            if (not pregrasp_focused) and (not right_grasped) and (
                                prev_cmd[8] >= -0.34 and prev_cmd[7] >= 0.22
                            ):
                                rtc_worker.wait_idle(timeout=1.5)
                                time.sleep(0.035)
                                pre_counts = dict(env.get_image_frame_counts())
                                focus_obs = env.get_observation(
                                    wait_for_new_images=True,
                                    last_image_frame_counts=pre_counts,
                                    image_timeout=0.30,
                                )
                                qpos_focus = np.asarray(focus_obs["qpos"], dtype=np.float64).copy()
                                focus_req = AsyncRTCRequest(
                                    epoch_id=parcel_idx,
                                    capture_tick=tick_count,
                                    qpos_capture=qpos_focus,
                                    images_capture={c: focus_obs["images"][c].copy() for c in CAM_TO_VIEW},
                                    rtc_cfg={},
                                )
                                rtc_worker.submit(focus_req)
                                focus_res = None
                                while rclpy.ok():
                                    focus_res = rtc_worker.pop_ready(parcel_idx)
                                    if focus_res is not None:
                                        break
                                    time.sleep(0.004)
                                if focus_res is None or focus_res.error:
                                    raise RuntimeError(f"近距定焦推理异常: {None if focus_res is None else focus_res.error}")
                                if rollout_buf is not None:
                                    rollout_buf.record_chunk(
                                        tick_count, qpos_focus, focus_res.raw_chunk, focus_res.abs_chunk, focus_res.rtt_ms, kind=2
                                    )

                                pregrasp_focused = True
                                focus_lock_wp = 14  # Short 0.70s lock strictly across final 4cm pinch so wrist visual servoing stays active
                                active = ActiveRTCChunk(
                                    chunk_id=active.chunk_id + 1,
                                    abs_chunk=focus_res.abs_chunk,
                                    start_idx=0,
                                    trigger_wp=focus_lock_wp,
                                    rtt_ms=focus_res.rtt_ms,
                                )
                                wp = 0
                                blend_rem = 1
                                prefetch_fired_for_chunk = False
                                print(
                                    f"  [5cm近距定焦 chunk {active.chunk_id:02d} | t={time.monotonic()-ep_t0:4.1f}s | "
                                    f"infer={focus_res.rtt_ms:5.1f}ms | R_w={qpos_focus[7]:+.2f}, R_sh={qpos_focus[8]:+.2f}] "
                                    f"贴近特写对准 -> 锁定 14 步下压合爪 (R_grip_min={active.abs_chunk[:18,13].min():.2f})",
                                    flush=True,
                                )
                                step_t0 = time.monotonic()

                            # 1. Check if background RTC chunk arrived -> zero-stall time-aligned splice!
                            ready_res = rtc_worker.pop_ready(parcel_idx)
                            if ready_res is not None:
                                if ready_res.error:
                                    raise RuntimeError(f"RTC 后台推理异常: {ready_res.error}")
                                if rollout_buf is not None:
                                    rollout_buf.record_chunk(
                                        ready_res.capture_tick,
                                        ready_res.qpos_capture if ready_res.qpos_capture is not None else prev_cmd,
                                        ready_res.raw_chunk,
                                        ready_res.abs_chunk,
                                        ready_res.rtt_ms,
                                        kind=3,
                                    )
                                ema_rtt_ms = 0.7 * ema_rtt_ms + 0.3 * ready_res.rtt_ms
                                delay_steps = args.rtc_delay if (args.rtc_delay and args.rtc_delay > 0) else int(
                                    np.clip(math.ceil((ema_rtt_ms / 1000.0) * eff_hz) + 1, 4, 7)
                                )
                                elapsed_ticks = max(1, tick_count - ready_res.capture_tick)
                                handoff_idx = min(elapsed_ticks, 28)
                                trig_next, lock_tag = compute_rtc_trigger_wp(
                                    handoff_idx,
                                    exec_horizon,
                                    delay_steps,
                                    32,
                                    abs_chunk=ready_res.abs_chunk,
                                    allow_right_lock=pregrasp_focused,
                                )
                                active = ActiveRTCChunk(
                                    chunk_id=active.chunk_id + 1,
                                    abs_chunk=ready_res.abs_chunk,
                                    start_idx=handoff_idx,
                                    trigger_wp=trig_next,
                                    rtt_ms=ready_res.rtt_ms,
                                )
                                wp = handoff_idx
                                blend_rem = max(1, args.blend_steps)
                                prefetch_fired_for_chunk = False
                                lock_str = f" [{lock_tag}->wp{trig_next}]" if lock_tag else f" [trig=wp{trig_next}]"
                                print(
                                    f"  [RTC chunk {active.chunk_id:02d} | t={elapsed:4.1f}s | rtt={ready_res.rtt_ms:5.1f}ms | "
                                    f"splice_wp={handoff_idx} (d={delay_steps}){lock_str}] "
                                    f"R_arm->{np.round(active.abs_chunk[min(31, handoff_idx+8),7:13],2).tolist()} "
                                    f"R_grip_min={active.abs_chunk[handoff_idx:min(32, handoff_idx+18),13].min():.2f}",
                                    flush=True,
                                )

                            # Dynamic mid-pinch guard
                            r_future_min = float(np.min(active.abs_chunk[wp:min(32, wp + 7), 13]))
                            l_future_min = float(np.min(active.abs_chunk[wp:min(32, wp + 7), 6]))
                            actively_pinching = (
                                pregrasp_focused
                                and wp < 26
                                and (
                                    (prev_cmd[13] > 0.08 and r_future_min < prev_cmd[13] - 0.08)
                                    or (prev_cmd[6] > 0.48 and l_future_min < prev_cmd[6] - 0.15)
                                )
                            )

                            # 2. Trigger next background RTC inference without blocking control loop (<0.5ms)
                            if (not prefetch_fired_for_chunk) and (not actively_pinching) and wp >= active.trigger_wp and (not rtc_worker.is_busy()):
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
                                        "trans_steps": 3,
                                        "valid_len": max(1, len(active.abs_chunk) - int(wp)),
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

                            # 3. Stream current waypoint continuously via 60 Hz sub-stepped interpolation (+ leader shadow if --dagger)
                            wp_clamped = min(wp, len(active.abs_chunk) - 1)
                            raw_step_target = active.abs_chunk[wp_clamped].copy()
                            desired = raw_step_target.copy()
                            if blend_rem > 0:
                                b_tot = max(1, args.blend_steps)
                                step_k = b_tot - blend_rem + 1
                                alpha = float(step_k) / float(b_tot + 1)
                                desired = (1.0 - alpha) * prev_cmd + alpha * desired
                                blend_rem -= 1
                            if args.arm_ema < 1.0:
                                desired[0:6] = args.arm_ema * desired[0:6] + (1.0 - args.arm_ema) * prev_cmd[0:6]
                                desired[7:13] = args.arm_ema * desired[7:13] + (1.0 - args.arm_ema) * prev_cmd[7:13]

                            # Stage 1 High-Altitude Anti-Early-Pinch Guard (only while right arm is still high < -0.38 before grasp)
                            if (not right_grasped) and prev_cmd[8] < -0.38:
                                desired[13] = max(float(desired[13]), 0.85)

                            grip_delta = max(abs(desired[6] - prev_cmd[6]), abs(desired[13] - prev_cmd[13]))
                            eff_speed = 1.0 if grip_delta > 0.04 else args.speed_scale
                            step_dt = base_dt / eff_speed

                            cmd = apply_command_safety(
                                desired, prev_cmd, left_low, left_high, right_low, right_high,
                                right_min_norm, gripper_span_rad, step_dt,
                            )
                            if rollout_buf is not None:
                                step_obs = env.get_observation(wait_for_new_images=False)
                                stg = 1 if not pregrasp_focused else (2 if active.trigger_wp == 14 and wp <= 14 else 3)
                                rollout_buf.record_step(step_t0 - ep_t0, step_obs, raw_step_target, cmd, stage_code=stg, intervention=0)
                            arm_motion = max(
                                float(np.max(np.abs(cmd[0:6] - prev_cmd[0:6]))),
                                float(np.max(np.abs(cmd[7:13] - prev_cmd[7:13]))),
                            )
                            stream_substepped_cmd(
                                env,
                                prev_cmd,
                                cmd,
                                step_dt,
                                args.substeps,
                                step_t0=step_t0,
                                shadow_leader_bots=leader_bots if args.dagger else None,
                                leader_bounds=leader_bounds if args.dagger else None,
                            )
                            prev_cmd = cmd
                            tick_count += 1
                            if wp < len(active.abs_chunk) - 1:
                                wp += 1

                            disp = max(
                                float(np.linalg.norm(cmd[0:6] - start_arm_vec)),
                                float(np.linalg.norm(cmd[7:13] - start_arm_vec)),
                            )
                            if disp > 0.30:
                                moved_from_start = True
                            if moved_from_start and cmd[13] < 0.58:
                                right_grasped = True
                            if right_grasped and cmd[7] < -0.23 and cmd[13] < 0.52:
                                reached_target_box = True
                            if cmd[13] < 0.55 or cmd[6] < 0.38:
                                right_released_after_grasp = False
                            elif reached_target_box and cmd[13] > 0.68:
                                right_released_after_grasp = True
                            if not args.no_auto_stop:
                                returned_home = (
                                    right_released_after_grasp
                                    and abs(float(cmd[7])) < 0.18
                                    and float(cmd[8]) < -0.78
                                    and float(cmd[9]) > 0.95
                                )
                                settled_steps = (settled_steps + 1) if (right_released_after_grasp and arm_motion < 0.025) else 0
                                if returned_home or settled_steps >= 12:
                                    print(f"\n\a[第 {parcel_idx} 件完成 | RTC] 右爪已完成目标框放件并回位 (用时 {time.monotonic()-ep_t0:.1f}s)！")
                                    break

                    rtc_worker.wait_idle(timeout=2.0)

                ep_duration = time.monotonic() - ep_t0
                print("[复位] 正在平滑返回起始待命位姿...", flush=True)
                return_followers_to_start(follower_bots, dt=env.dt, moving_time=2.5, leader_bots=leader_bots)

            except KeyboardInterrupt:
                ep_duration = time.monotonic() - ep_t0
                ep_aborted = True
                if rtc_worker is not None:
                    rtc_worker.wait_idle(timeout=2.0)
                print("\n[安全暂停] 已收到结束/暂停指令，双从臂保持当前位置与力矩（未掉电）。", flush=True)
                prompt_msg = (
                    "按 [回车] 平滑复位并标注保存本条轨迹，或输入 q 保持原位退出: "
                    if args.save_rollout
                    else "按 [回车] 平滑返回起始位姿继续下一件，或输入 q 保持原位退出: "
                )
                try:
                    choice = input(prompt_msg).strip().lower()
                except EOFError:
                    break
                if choice in ("q", "quit", "exit"):
                    quit_after_abort = True
                else:
                    return_followers_to_start(follower_bots, dt=env.dt, moving_time=3.5, leader_bots=leader_bots)

            if rollout_buf is not None and len(rollout_buf.qpos_list) > 0:
                n_to = len(rollout_buf.takeover_steps)
                n_ifr = sum(1 for x in rollout_buf.intervention_flags if x > 0)
                if args.dagger and leader_bots is not None and (not quit_after_abort):
                    tag = wait_for_dagger_autosave_choice(
                        parcel_idx=parcel_idx,
                        cat_name_cur=cat_name_cur,
                        n_steps=len(rollout_buf.qpos_list),
                        ep_duration=ep_duration,
                        n_to=n_to,
                        n_ifr=n_ifr,
                    )
                    if tag == "d":
                        print("  [已丢弃] 本条失败作废，不写入纠偏训练集与统计。", flush=True)
                    else:
                        save_rollout_episode_hdf5(
                            buf=rollout_buf,
                            save_dir=rollout_dir,
                            csv_path=rollout_csv,
                            outcome_code=tag,
                            aborted=ep_aborted,
                            duration_sec=ep_duration,
                        )
                        parcel_idx += 1
                else:
                    dagger_hint = f" | 接管{n_to}次/{n_ifr}帧 (直接按回车默认记 s 保存)" if (args.dagger and n_to > 0) else ""
                    while True:
                        try:
                            tag = input(
                                f"  [标注第 {parcel_idx} 件 | {cat_name_cur} | {len(rollout_buf.qpos_list)}步/{ep_duration:.1f}s"
                                f"{dagger_hint}]\n"
                                f"   请输入结果 (s=成功[接管救回也选s] | r=模型自救成功 | f1=首抓败 | f2=翻面败 | f3=放件败 | d=作废不存): "
                            ).strip().lower()
                        except EOFError:
                            tag = "d"
                        if tag == "" and args.dagger and n_to > 0:
                            tag = "s"
                        if tag == "d":
                            print("  [已丢弃] 本条作废，不写入数据集与统计。", flush=True)
                            break
                        if tag in OUTCOME_LABELS:
                            save_rollout_episode_hdf5(
                                buf=rollout_buf,
                                save_dir=rollout_dir,
                                csv_path=rollout_csv,
                                outcome_code=tag,
                                aborted=ep_aborted,
                                duration_sec=ep_duration,
                            )
                            parcel_idx += 1
                            break
                        print("  [提示] 请输入 s、r、f1、f2、f3、f 或 d。")
            elif not ep_aborted:
                parcel_idx += 1
            elif not quit_after_abort:
                parcel_idx += 1

            if quit_after_abort:
                if args.save_rollout:
                    print_rollout_scoreboard(load_rollout_history(rollout_csv), args.ckpt_tag, host_rollout_str, args.trials_per_cat)
                print("[退出] 保持当前位姿退出。")
                break

        return 0
    finally:
        if leader_bots is not None:
            restore_leader_gripper_defaults(leader_bots)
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
