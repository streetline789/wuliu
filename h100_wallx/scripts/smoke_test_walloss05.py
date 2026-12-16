#!/usr/bin/env python3
"""H100 GPU smoke test & VRAM/latency benchmark for X-Square-Robot/wall-oss-0.5."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-path",
        default="/home/jodell/wallx-parcel-sorting/models/wall-oss-0.5",
    )
    parser.add_argument("--image-sizes", nargs="+", type=int, default=[256, 448])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument(
        "--instruction",
        default="pick up the irregular parcel and flip it until the barcode faces up",
    )
    args = parser.parse_args()

    sys.path.insert(0, "/home/jodell/wallx-parcel-sorting/wall-x")
    import wall_x._vendor.harrix.adapters  # noqa: F401
    from wall_x._vendor.harrix.adapters.registry import build_adapter
    from wall_x._vendor.harrix.envs.libero_common import encode_proprio
    from wall_x._vendor.harrix.eval_config import (
        EvalConfig,
        LiberoEnvParams,
        autofill_from_checkpoint,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    cfg = EvalConfig()
    cfg.model.checkpoint_path = args.checkpoint_path
    cfg.model.norm_key = "x2_normal"
    cfg.model.cam_names = ["face_view", "right_wrist_view"]
    cfg.model.architecture = "qwen2_5"
    cfg.model.action_mode = "flow"
    cfg.env.libero = LiberoEnvParams(num_trials_per_task=1, task_indices=[0])
    cfg = autofill_from_checkpoint(cfg)

    adapter = build_adapter(cfg)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    load_alloc_gb = torch.cuda.memory_allocated() / 1024**3
    load_resv_gb = torch.cuda.memory_reserved() / 1024**3
    n_params_b = sum(p.numel() for p in adapter._model.parameters()) / 1e9

    print("=== WALL-OSS-0.5 H100 LOAD SUMMARY ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Parameters: {n_params_b:.3f} B")
    print(f"Load time: {load_s:.2f} s")
    print(f"Model VRAM allocated: {load_alloc_gb:.2f} GiB (reserved: {load_resv_gb:.2f} GiB)")
    print(f"Action horizon: {adapter._action_horizon}, action dim: {adapter._action_dim}, flow steps: {adapter._num_inference_timesteps}")

    rng = np.random.default_rng(42)

    for img_sz in args.image_sizes:
        obs_raw = {
            "eef_pos": rng.normal(size=(3,)).astype(np.float32),
            "eef_axisangle": rng.normal(size=(3,)).astype(np.float32),
            "gripper": rng.normal(size=(1,)).astype(np.float32),
            "face_view": rng.integers(0, 256, (img_sz, img_sz, 3), dtype=np.uint8),
            "wrist_view": rng.integers(0, 256, (img_sz, img_sz, 3), dtype=np.uint8),
        }

        def run_once():
            observation = encode_proprio(obs_raw, adapter._train_config, adapter._action_horizon)
            prefix, postfix = adapter._get_flow_prompt(args.instruction)
            batch_inputs = adapter._construct_model_input([observation], [prefix], [postfix])
            dataset_names = batch_inputs["dataset_names"]
            padding = torch.zeros((len(dataset_names), 1, adapter._action_dim), dtype=torch.float32)
            padding_action = adapter._normalizer_action.normalize_data(padding, dataset_names).to(
                batch_inputs["input_ids"].device
            )
            with torch.inference_mode():
                out = adapter._model.generate_flow_action(
                    action_horizon=adapter._action_horizon,
                    action_dim=adapter._action_dim,
                    num_inference_timesteps=adapter._num_inference_timesteps,
                    padding_action=padding_action,
                    noise=None,
                    **batch_inputs,
                )
            act = out["predict_action"]
            if isinstance(act, torch.Tensor):
                act = act.detach().cpu().numpy()
            return np.asarray(act[0])

        torch.cuda.reset_peak_memory_stats()
        for _ in range(args.warmup):
            _ = run_once()
        torch.cuda.synchronize()

        lat_ms = []
        last_act = None
        for _ in range(args.iters):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            last_act = run_once()
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - ts) * 1000.0)

        peak_alloc_gb = torch.cuda.max_memory_allocated() / 1024**3
        peak_resv_gb = torch.cuda.max_memory_reserved() / 1024**3
        has_nan = bool(np.isnan(last_act).any() or np.isinf(last_act).any())

        print(f"\n--- Benchmark image_size={img_sz}x{img_sz} (2-cam) ---")
        print(f"  Output action chunk: shape={last_act.shape}, dtype={last_act.dtype}, finite={not has_nan}")
        print(f"  Action min/max/std: {last_act.min():.4f} / {last_act.max():.4f} / {last_act.std():.4f}")
        print(f"  Latency (ms): mean={np.mean(lat_ms):.1f}, median={np.median(lat_ms):.1f}, min={np.min(lat_ms):.1f}, max={np.max(lat_ms):.1f}")
        print(f"  Chunk throughput: {1000.0 / np.mean(lat_ms):.1f} chunks/s")
        print(f"  Peak VRAM allocated: {peak_alloc_gb:.2f} GiB (reserved: {peak_resv_gb:.2f} GiB)")
        assert not has_nan, "Found NaN/Inf in predicted actions!"

    print("\nWALLOSS05_H100_SMOKE_TEST_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
