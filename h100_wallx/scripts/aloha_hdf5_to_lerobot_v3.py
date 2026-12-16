#!/usr/bin/env python3
"""Convert ALOHA 14-DoF dual-arm HDF5 episodes into a Wall-X compatible LeRobot v3 dataset.

Supports both our current ALOHA camera keys (`camera_low`, `camera_wrist_left`, `camera_wrist_right`)
and standard ALOHA keys (`cam_high`, `cam_left_wrist`, `cam_right_wrist`).

Example:
  /home/jodell/wallx-parcel-sorting/.venv/bin/python \
    /home/jodell/wallx-parcel-sorting/scripts/aloha_hdf5_to_lerobot_v3.py \
    --input-dir /home/jodell/wallx-parcel-sorting/data/raw_aloha_parcel_v1 \
    --output-dir /home/jodell/wallx-parcel-sorting/data/aloha_parcel_lerobot_v3 \
    --fps 20 \
    --src-fps 30 \
    --task "pick up the parcel and orient the barcode face up"
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from pathlib import Path

import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


CAM_CANDIDATES = {
    "faceImg": ["camera_high", "cam_high", "camera_low", "top", "faceImg"],
    "leftImg": ["camera_wrist_left", "cam_left_wrist", "left_wrist", "leftImg"],
    "rightImg": ["camera_wrist_right", "cam_right_wrist", "right_wrist", "rightImg"],
}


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


def decode_frame(ds, idx: int) -> np.ndarray:
    raw = ds[idx]
    if raw.ndim == 3:
        return raw.astype(np.uint8)
    # Handle JPEG-encoded byte arrays if compressed
    import cv2

    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode compressed image at frame {idx}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing episode_*.hdf5")
    parser.add_argument("--output-dir", required=True, help="Output LeRobot v3 dataset directory")
    parser.add_argument("--repo-id", default="jodell/aloha_parcel_sorting", help="LeRobot repo_id label")
    parser.add_argument("--task", default="pick up the irregular parcel and flip it until the barcode faces up")
    parser.add_argument("--fps", type=int, default=20, help="Target LeRobot dataset FPS (Wall-OSS default: 20)")
    parser.add_argument("--src-fps", type=float, default=30.0, help="Source ALOHA recording FPS")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional cap for smoke testing")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "episode_*.hdf5")), key=natural_key)
    if args.max_episodes is not None:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"No episode_*.hdf5 found in {args.input_dir}")

    # Inspect first episode for camera shapes and keys
    with h5py.File(files[0], "r") as f0:
        cam_map = resolve_cam_keys(f0)
        shapes = {}
        for dst, src in cam_map.items():
            sample = decode_frame(f0[f"observations/images/{src}"], 0)
            shapes[dst] = sample.shape  # (H, W, 3)

    print(f"Found {len(files)} episodes. Camera map: {cam_map}, shapes: {shapes}")

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": [
                "left_j0", "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_gripper",
                "right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_gripper",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": [
                "left_j0", "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_gripper",
                "right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_gripper",
            ],
        },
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

    for ep_idx, path in enumerate(files):
        with h5py.File(path, "r") as f:
            qpos = f["observations/qpos"][:].astype(np.float32)
            action = f["action"][:].astype(np.float32)
            n_src = min(len(qpos), len(action))
            # Uniformly resample from src_fps to target fps
            if args.src_fps > args.fps:
                duration = (n_src - 1) / args.src_fps
                n_dst = max(1, int(round(duration * args.fps)) + 1)
                indices = np.round(np.linspace(0, n_src - 1, n_dst)).astype(int)
            else:
                indices = np.arange(n_src, dtype=int)

            cam_ds = {dst: f[f"observations/images/{src}"] for dst, src in cam_map.items()}
            for i in indices:
                frame = {
                    "observation.state": qpos[i, :14],
                    "action": action[i, :14],
                    "task": args.task,
                }
                for dst, ds in cam_ds.items():
                    frame[f"observation.images.{dst}"] = decode_frame(ds, int(i))
                dataset.add_frame(frame)
            dataset.save_episode()
        print(f"[{ep_idx + 1}/{len(files)}] Converted {os.path.basename(path)} ({n_src} -> {len(indices)} frames)")

    dataset.finalize()
    print(f"LeRobot v3 dataset finalized at: {out_dir}")


if __name__ == "__main__":
    main()
