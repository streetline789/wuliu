#!/usr/bin/env python3
"""Convert ALOHA 14-DoF dual-arm HDF5 episodes into a Wall-X compatible LeRobot v3 dataset.

Supports automatic trailing-idle trimming (`--trim-tail`) so long post-task waiting at
neutral pose does not teach the VLA policy to stall at the start pose.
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


def compute_trimmed_end(qpos: np.ndarray, src_fps: float, pad_sec: float = 0.8, min_sec: float = 4.0) -> int:
    """Find last active motion step and keep `pad_sec` of clean rest settling."""
    n = len(qpos)
    spd = np.linalg.norm(np.diff(qpos[:, ARM_COLS], axis=0), axis=1)
    grip_spd = np.abs(np.diff(qpos[:, [6, 13]], axis=0)).max(axis=1)
    active = np.where((spd > 0.006) | (grip_spd > 0.015))[0]
    if len(active) == 0:
        return n
    last_active = int(active[-1]) + 1
    keep = min(n, max(int(round(min_sec * src_fps)), last_active + int(round(pad_sec * src_fps))))
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing episode_*.hdf5")
    parser.add_argument("--output-dir", required=True, help="Output LeRobot v3 dataset directory")
    parser.add_argument("--repo-id", default="jodell/aloha_parcel_sorting_threecam_v1")
    parser.add_argument(
        "--task",
        default="inspect the parcel, flip it if the barcode is facing down, hold it up briefly, and place it into the target zone",
    )
    parser.add_argument("--fps", type=int, default=20, help="Target LeRobot dataset FPS (Wall-OSS default: 20)")
    parser.add_argument("--src-fps", type=float, default=30.0, help="Source ALOHA recording FPS")
    parser.add_argument("--trim-tail", action="store_true", default=True, help="Trim trailing idle frames at neutral")
    parser.add_argument("--no-trim-tail", dest="trim_tail", action="store_false")
    parser.add_argument("--tail-pad-sec", type=float, default=0.8, help="Settling seconds kept after last active motion")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "episode_*.hdf5")), key=natural_key)
    if args.max_episodes is not None:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"No episode_*.hdf5 found in {args.input_dir}")

    with h5py.File(files[0], "r") as f0:
        cam_map = resolve_cam_keys(f0)
        cam_order = json.loads(f0.attrs["camera_names"]) if "camera_names" in f0.attrs else list(f0["observations/images"].keys())
        clen0 = f0["compress_len"][:] if "compress_len" in f0 else None
        shapes = {}
        for dst, src in cam_map.items():
            c_idx = cam_order.index(src) if (clen0 is not None and src in cam_order) else None
            sample = decode_frame(f0[f"observations/images/{src}"], clen0[c_idx] if c_idx is not None else None, 0)
            shapes[dst] = sample.shape

    print(f"Found {len(files)} episodes. Camera map: {cam_map}, shapes: {shapes}, trim_tail={args.trim_tail}")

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
            n_keep = compute_trimmed_end(qpos[:n_full], args.src_fps, args.tail_pad_sec) if args.trim_tail else n_full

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
        if (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == len(files):
            print(f"[{ep_idx + 1}/{len(files)}] {os.path.basename(path)}: src {n_full} -> trimmed {n_keep} ({n_keep/args.src_fps:.1f}s) -> 20Hz {len(indices)} frames", flush=True)

    dataset.finalize()
    print(f"CONVERSION_DONE: episodes={len(files)}, src_frames={total_src_frames} -> trimmed_src={total_trimmed_src} -> dst_20hz_frames={total_dst_frames}")
    print(f"LeRobot v3 dataset finalized at: {out_dir}")


if __name__ == "__main__":
    main()
