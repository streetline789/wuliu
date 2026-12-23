#!/usr/bin/env python3
"""Convert ALOHA 14-DoF dual-arm HDF5 episodes into a Wall-X compatible LeRobot v3 dataset.

Tail-only trimming rules (calibrated to v2 84-episode speed distribution):
- NEVER trims start frames (always starts at frame 0).
- NEVER drops middle frames (e.g. mid-task ~1s barcode hover is 100% preserved).
- Floors `last_active` at `t_release` (parcel placement gripper opening) so trimming
  can never cut before task completion.
- Computes 3-frame (0.10s @ 30Hz) net signed velocity `(q[t+3] - q[t]) / 3.0` to reject
  isolated 1-4 tick Dynamixel encoder/USB twitches while stationary, detects arm return-stop
  via `arm_l2_thresh=0.0090 rad/step` OR `arm_linf_thresh=0.0050 rad/step` OR
  `grip_thresh=0.012`, and keeps `tail_pad_sec=0.9s` (within 0.8-1.0s) after stop.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path

import cv2
import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


CAM_CANDIDATES = {
    "faceImg": ["camera_high", "cam_high", "camera_low", "top", "faceImg"],
    "leftImg": ["camera_wrist_left", "cam_left_wrist", "left_wrist", "leftImg"],
    "rightImg": ["camera_wrist_right", "cam_right_wrist", "right_wrist", "rightImg"],
}

ARM_COLS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP_COLS = [6, 13]


def natural_key(path: str):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(path))]


def resolve_cam_keys(h5: h5py.File) -> dict[str, str]:
    avail = set(h5["observations/images"].keys())
    mapping = {}
    for target, candidates in CAM_CANDIDATES.items():
        for c in candidates:
            if c in avail:
                mapping[target] = c
                break
        if target not in mapping:
            raise KeyError(f"Could not find {target} in HDF5 images={sorted(avail)}")
    return mapping


def decode_frame(ds, compress_len_row, idx: int) -> np.ndarray:
    raw = ds[idx]
    if raw.ndim == 3:
        return raw.astype(np.uint8)
    buf = raw[: int(compress_len_row[idx])] if compress_len_row is not None else raw
    img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode compressed image at frame {idx}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def compute_trimmed_end_v2(
    qpos: np.ndarray,
    action: np.ndarray,
    src_fps: float,
    pad_sec: float = 0.9,
    min_sec: float = 4.0,
    arm_l2_thresh: float = 0.0090,
    arm_linf_thresh: float = 0.0050,
    grip_thresh: float = 0.012,
) -> tuple[int, dict]:
    """Find post-release arm-return stop frame using 3-frame net signed velocity and keep `pad_sec` (0.9s) tail."""
    n = len(qpos)
    q64 = qpos.astype(np.float64)
    a64 = action.astype(np.float64)

    # 3-frame (0.10s @ 30Hz) net signed velocity cancels isolated 1-4 tick servo bounce-back spikes
    dq3 = (q64[3:, ARM_COLS] - q64[:-3, ARM_COLS]) / 3.0
    l2_3 = np.linalg.norm(dq3, axis=1)
    linf_3 = np.max(np.abs(dq3), axis=1)

    gq3 = np.max(np.abs(q64[3:, GRIP_COLS] - q64[:-3, GRIP_COLS]) / 3.0, axis=1)
    ga3 = np.max(np.abs(a64[3:, GRIP_COLS] - a64[:-3, GRIP_COLS]) / 3.0, axis=1)
    grip_3 = np.maximum(gq3, ga3)

    # Identify parcel placement release frame (after right gripper closed <0.35, re-opens >0.65)
    rg = a64[:, 13]
    closed = np.where(rg < 0.35)[0]
    t_closed_last = int(closed[-1]) if len(closed) > 0 else 0
    reopen = np.where((np.arange(n) > t_closed_last) & (rg > 0.65))[0]
    t_release = int(reopen[0]) if len(reopen) > 0 else t_closed_last

    active = np.where(
        (l2_3 > arm_l2_thresh) | (linf_3 > arm_linf_thresh) | (grip_3 > grip_thresh)
    )[0]
    last_active = int(active[-1]) + 3 if len(active) > 0 else t_release
    # Safety guarantee: never trim at or before parcel release (preserves start + mid-task 1s hover + placement)!
    last_active = min(n - 1, max(t_release, last_active))

    pad_frames = int(round(pad_sec * src_fps))
    min_frames = int(round(min_sec * src_fps))
    keep = min(n, max(min_frames, last_active + pad_frames))

    rem_drift = float(np.max(np.abs(q64[keep - 1 :, ARM_COLS] - q64[-1, ARM_COLS]))) if keep <= n else 0.0
    info = {
        "t_release": t_release,
        "t_stop": last_active,
        "kept_tail_sec": (keep - 1 - last_active) / src_fps,
        "trimmed_off_frames": n - keep,
        "rem_drift_rad": rem_drift,
    }
    return keep, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing episode_*.hdf5")
    parser.add_argument("--output-dir", required=True, help="Output LeRobot v3 dataset directory")
    parser.add_argument("--repo-id", default="jodell/aloha_parcel_sorting_threecam_v2")
    parser.add_argument(
        "--task",
        default="inspect the parcel, flip it if the barcode is facing down, hold it up briefly, and place it into the target zone",
    )
    parser.add_argument("--fps", type=int, default=20, help="Target LeRobot dataset FPS (Wall-OSS default: 20)")
    parser.add_argument("--src-fps", type=float, default=30.0, help="Source ALOHA recording FPS")
    parser.add_argument("--trim-tail", action="store_true", default=True, help="Trim trailing idle frames at neutral")
    parser.add_argument("--no-trim-tail", dest="trim_tail", action="store_false")
    parser.add_argument("--tail-pad-sec", type=float, default=0.9, help="Settling seconds kept after arm stops (0.8-1.0s)")
    parser.add_argument("--arm-l2-thresh", type=float, default=0.0090, help="3-frame net 12-joint L2 speed threshold (rad/step @ 30Hz)")
    parser.add_argument("--arm-linf-thresh", type=float, default=0.0050, help="3-frame net single-joint max delta threshold (rad/step @ 30Hz)")
    parser.add_argument("--dry-run", action="store_true", help="Only print per-episode trim audit table without encoding videos")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "episode_*.hdf5")), key=natural_key)
    if args.max_episodes is not None:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"No episode_*.hdf5 found in {args.input_dir}")

    if args.dry_run:
        print(f"=== DRY-RUN TRIM AUDIT ({len(files)} episodes, pad={args.tail_pad_sec}s, net3f_l2>{args.arm_l2_thresh}, net3f_linf>{args.arm_linf_thresh}) ===")
        s_src, s_keep, s_dst = 0, 0, 0
        val_set = {13, 26, 37, 48, 58, 67, 75, 83}
        train_dst, val_dst = 0, 0
        cat_stats = {1: [], 2: [], 3: [], 4: []}
        for ep_idx, path in enumerate(files):
            ep_num = int(re.search(r"episode_(\d+)\.hdf5$", os.path.basename(path)).group(1))
            cat_id = 1 if ep_num <= 26 else (2 if ep_num <= 48 else (3 if ep_num <= 67 else 4))
            with h5py.File(path, "r") as f:
                qpos = f["observations/qpos"][:].astype(np.float32)
                action = f["action"][:].astype(np.float32)
            n_full = min(len(qpos), len(action))
            n_keep, info = compute_trimmed_end_v2(
                qpos[:n_full], action[:n_full], args.src_fps, args.tail_pad_sec,
                arm_l2_thresh=args.arm_l2_thresh, arm_linf_thresh=args.arm_linf_thresh,
            ) if args.trim_tail else (n_full, {"t_release": 0, "t_stop": n_full, "kept_tail_sec": 0.0, "trimmed_off_frames": 0, "rem_drift_rad": 0.0})
            duration = (n_keep - 1) / args.src_fps
            n_dst = max(2, int(round(duration * args.fps)) + 1) if args.src_fps > args.fps else n_keep
            s_src += n_full
            s_keep += n_keep
            s_dst += n_dst
            cat_stats[cat_id].append((ep_num, n_full, n_keep, n_dst, duration))
            split_tag = "VAL  " if ep_num in val_set else "TRAIN"
            if ep_num in val_set:
                val_dst += n_dst
            else:
                train_dst += n_dst
            print(
                f"Ep{ep_num:02d} [C{cat_id}|{split_tag}]: src={n_full:3d} ({n_full/args.src_fps:5.2f}s) -> "
                f"rel={info['t_release']:3d} ({info['t_release']/args.src_fps:4.2f}s), "
                f"stop={info['t_stop']:3d} ({info['t_stop']/args.src_fps:5.2f}s) -> "
                f"keep_30Hz=0..{n_keep-1:3d} ({n_keep:3d}f, {n_keep/args.src_fps:5.2f}s, cut={info['trimmed_off_frames']:3d}f, "
                f"post_stop={info['kept_tail_sec']:.2f}s, drift={info['rem_drift_rad']:.4f}rad) -> 20Hz={n_dst:3d}f"
            )
        print(f"=== SUMMARY: episodes={len(files)} | src_30Hz={s_src} -> kept_30Hz={s_keep} (cut {s_src-s_keep} idle tail frames, 0 start/mid frames cut) -> 20Hz_total={s_dst} (76_train={train_dst}, 8_val={val_dst}) ===")
        for cid, items in cat_stats.items():
            durs = [x[4] for x in items]
            dsts = [x[3] for x in items]
            print(f"  Cat{cid} (N={len(items)}): trimmed_duration p50={np.median(durs):.2f}s (min={min(durs):.2f}s, max={max(durs):.2f}s) | 20Hz frames sum={sum(dsts)} (p50={np.median(dsts):.1f})")
        # Exact wall-x FSDP 1-GPU batch math:
        # DataLoader(batch_size=4, drop_last=True) -> total_batches = train_dst // 4
        # FSDPTrainer.train_loop: stop_step = total_batches - (total_batches % grad_accum=4) -> optimizer_steps = total_batches // 4 = train_dst // 16
        batches = train_dst // 4
        steps_per_epoch = batches // 4
        print(f"=== EPOCH STEP MATH (76 train episodes): train_20Hz_frames={train_dst} -> micro_batches(bs=4,drop_last)={batches} -> optimizer_steps_per_epoch(grad_accum=4)={steps_per_epoch} (== {train_dst}//16 = {train_dst//16}) ===")
        for ep_cnt in [12, 15, 16, 20]:
            print(f"  {ep_cnt:2d} epochs -> num_training_steps = {ep_cnt * steps_per_epoch}")
        return

    with h5py.File(files[0], "r") as f0:
        cam_map = resolve_cam_keys(f0)
        cam_order = json.loads(f0.attrs["camera_names"]) if "camera_names" in f0.attrs else list(f0["observations/images"].keys())
        clen0 = f0["compress_len"][:] if "compress_len" in f0 else None
        shapes = {}
        for dst, src in cam_map.items():
            c_idx = cam_order.index(src) if (clen0 is not None and src in cam_order) else None
            sample = decode_frame(f0[f"observations/images/{src}"], clen0[c_idx] if c_idx is not None else None, 0)
            shapes[dst] = sample.shape

    print(
        f"Found {len(files)} episodes. Camera map: {cam_map}, shapes: {shapes}, "
        f"trim_tail={args.trim_tail} (pad={args.tail_pad_sec}s, net3f_l2>{args.arm_l2_thresh}, net3f_linf>{args.arm_linf_thresh})"
    )

    joint_names = [
        "left_j0", "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_gripper",
        "right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_gripper",
    ]
    features = {
        "observation.state": {"dtype": "float32", "shape": (14,), "names": joint_names},
        "action": {"dtype": "float32", "shape": (14,), "names": joint_names},
    }
    for dst, shape in shapes.items():
        features[f"observation.images.{dst}"] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }

    out_dir = Path(args.output_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        root=out_dir,
        robot_type="aloha_dual_arm",
        features=features,
        use_videos=True,
    )

    total_src_frames = 0
    total_trimmed_src = 0
    total_dst_frames = 0

    for ep_idx, path in enumerate(files):
        with h5py.File(path, "r") as f:
            qpos = f["observations/qpos"][:].astype(np.float32)
            action = f["action"][:].astype(np.float32)
            n_full = min(len(qpos), len(action))
            if args.trim_tail:
                n_keep, info = compute_trimmed_end_v2(
                    qpos[:n_full],
                    action[:n_full],
                    args.src_fps,
                    args.tail_pad_sec,
                    arm_l2_thresh=args.arm_l2_thresh,
                    arm_linf_thresh=args.arm_linf_thresh,
                )
            else:
                n_keep = n_full
                info = {"t_release": 0, "t_stop": n_full, "kept_tail_sec": 0.0, "trimmed_off_frames": 0, "rem_drift_rad": 0.0}

            total_src_frames += n_full
            total_trimmed_src += n_keep

            if args.src_fps > args.fps:
                duration = (n_keep - 1) / args.src_fps
                n_dst = max(2, int(round(duration * args.fps)) + 1)
                indices = np.round(np.linspace(0, n_keep - 1, n_dst)).astype(int)
            else:
                indices = np.arange(n_keep, dtype=int)

            total_dst_frames += len(indices)
            cam_order = json.loads(f.attrs["camera_names"]) if "camera_names" in f.attrs else list(f["observations/images"].keys())
            clen = f["compress_len"][:] if "compress_len" in f else None
            cam_ds = {}
            cam_clen = {}
            for dst, src in cam_map.items():
                cam_ds[dst] = f[f"observations/images/{src}"]
                cam_clen[dst] = clen[cam_order.index(src)] if (clen is not None and src in cam_order) else None

            for i in indices:
                frame = {
                    "observation.state": qpos[i, :14],
                    "action": action[i, :14],
                    "task": args.task,
                }
                for dst, ds in cam_ds.items():
                    frame[f"observation.images.{dst}"] = decode_frame(ds, cam_clen[dst], int(i))
                dataset.add_frame(frame)
            dataset.save_episode()
        print(
            f"[{ep_idx + 1:02d}/{len(files):02d}] {os.path.basename(path)}: "
            f"src {n_full} -> release {info['t_release']} -> stop {info['t_stop']} -> "
            f"trimmed 0..{n_keep-1} ({n_keep}f, {n_keep/args.src_fps:.2f}s, cut={info['trimmed_off_frames']}f, "
            f"post_stop={info['kept_tail_sec']:.2f}s, drift={info['rem_drift_rad']:.4f}rad) -> 20Hz {len(indices)} frames",
            flush=True,
        )

    dataset.finalize()
    print(f"CONVERSION_DONE: episodes={len(files)}, src_frames={total_src_frames} -> trimmed_src={total_trimmed_src} -> dst_20hz_frames={total_dst_frames}")
    print(f"LeRobot v3 dataset finalized at: {out_dir}")


if __name__ == "__main__":
    main()
