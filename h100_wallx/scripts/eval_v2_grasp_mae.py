#!/usr/bin/env python3
"""Per-category Validation Grasp-Point Right-Arm MAE evaluator for Wall-OSS-0.5 (v2).

Supports two execution modes:
1. In-process epoch hook (`evaluate_grasp_mae_on_trainer(trainer)`) called automatically
   at the end of `FSDPTrainer.val_loop()` on every epoch.
2. Standalone CLI (`python eval_v2_grasp_mae.py --checkpoint <ckpt_dir_or_safetensors> --config <yml>`)
   to evaluate any saved epoch checkpoint or base model offline.

Metrics computed separately for each of the 4 categories on the 8 held-out val episodes:
- Cat1_空框正面 [0..26]  -> val episodes [13, 26]
- Cat2_空框反面 [27..48] -> val episodes [37, 48]
- Cat3_有件反面 [49..67] -> val episodes [58, 67]
- Cat4_有件正面 [68..83] -> val episodes [75, 83]

At each val episode's initial right-arm parcel grasp frame `t_grasp` (first 20Hz frame
where `follow_right_gripper < 0.50`), evaluates 4 deterministic pre-grasp/contact chunks
`t_obs in {t_grasp-15, t_grasp-10, t_grasp-5, t_grasp}` and reports:
- `grasp_pose_right_arm_mae_rad`: 6-DoF Right-Arm MAE (rad) at exact contact step `k = t_grasp - t_obs`
- `grasp_chunk_right_arm_mae_rad`: 6-DoF Right-Arm MAE (rad) across full 32-step grasp chunk
- `grasp_right_gripper_mae`: Right-Gripper MAE across the grasp chunk
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

WALLX_ROOT = "/home/jodell/wallx-parcel-sorting/wall-x"
if WALLX_ROOT not in sys.path:
    sys.path.insert(0, WALLX_ROOT)

DEFAULT_CATEGORIES = OrderedDict(
    [
        ("Cat1_空框正面", (0, 26)),
        ("Cat2_空框反面", (27, 48)),
        ("Cat3_有件反面", (49, 67)),
        ("Cat4_有件正面", (68, 83)),
    ]
)
RIGHT_ARM_SLICE = slice(7, 13)
RIGHT_GRIP_IDX = 13
PREGRASP_OFFSETS = (-15, -10, -5, 0)


from collections.abc import Mapping

def _move_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, (dict, Mapping)):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, device) for v in obj]
    if torch.is_tensor(obj):
        return obj.to(device)
    return obj


@contextlib.contextmanager
def _fsdp2_unshard_if_needed(model: torch.nn.Module):
    """Unshard root FSDP2 module if `generate_flow_action` bypasses `model.__call__`."""
    handles = []
    try:
        # Unshard root and top-level containers whose parameters (e.g. embed_tokens)
        # are accessed as submodules inside generate_flow_action rather than root forward()
        for mod in (model, getattr(model, "model", None)):
            if mod is not None and hasattr(mod, "unshard"):
                h = mod.unshard(async_op=False)
                if h is not None:
                    handles.append((mod, h))
                else:
                    handles.append((mod, None))
        yield
    finally:
        for mod, _ in reversed(handles):
            if hasattr(mod, "reshard"):
                try:
                    mod.reshard()
                except Exception:
                    pass


def _locate_grasp_queries(val_lerobot_ds) -> Dict[int, Dict[str, Any]]:
    """Find `t_grasp` and dataset indices for `t_grasp + offset` on each val episode."""
    hf = val_lerobot_ds.hf_dataset
    ep_col = [int(x) for x in hf["episode_index"]]
    fr_col = [int(x) for x in hf["frame_index"]]
    act_col = hf["action"]

    by_ep: Dict[int, List[Tuple[int, int, float]]] = {}
    for ds_idx, (ep, fr) in enumerate(zip(ep_col, fr_col)):
        rg = float(act_col[ds_idx][RIGHT_GRIP_IDX])
        by_ep.setdefault(ep, []).append((fr, ds_idx, rg))

    queries: Dict[int, Dict[str, Any]] = {}
    for ep in sorted(by_ep.keys()):
        rows = sorted(by_ep[ep], key=lambda x: x[0])
        fr_to_idx = {r[0]: r[1] for r in rows}
        t_grasp = None
        for fr, _, rg in rows:
            if rg < 0.50:
                t_grasp = fr
                break
        if t_grasp is None:
            # Fallback to min right-gripper frame
            t_grasp = min(rows, key=lambda r: r[2])[0]

        pts = []
        for off in PREGRASP_OFFSETS:
            t_obs = max(0, min(rows[-1][0], t_grasp + off))
            if t_obs in fr_to_idx:
                k_contact = max(0, min(31, t_grasp - t_obs))
                pts.append((t_obs, fr_to_idx[t_obs], k_contact))
        queries[ep] = {"t_grasp": t_grasp, "points": pts}
    return queries


def _run_queries(
    *,
    model: torch.nn.Module,
    preproc_ds,
    val_lerobot_ds,
    action_horizon: int,
    action_dim: int,
    device: torch.device,
    cat_ranges: Dict[str, Tuple[int, int]],
) -> Dict[str, Any]:
    from wall_x.data.backends.lerobot.loader import DataCollator
    from wall_x.trainer.utils import move_batch_to_device

    collator = DataCollator(
        preproc_ds.config,
        preproc_ds.dataload_config,
        preproc_ds.norm_stats,
        preproc_ds.lerobot_config,
    )
    queries = _locate_grasp_queries(val_lerobot_ds)

    old_ptr = getattr(preproc_ds, "_dataset", None)
    preproc_ds._dataset = val_lerobot_ds
    model.eval()

    ep_metrics: Dict[int, Dict[str, float]] = {}
    t0 = time.perf_counter()
    try:
        with torch.no_grad(), _fsdp2_unshard_if_needed(model):
            for ep, qinfo in queries.items():
                pose_errs = []
                chunk_errs = []
                grip_errs = []
                for t_obs, ds_idx, k_contact in qinfo["points"]:
                    item = preproc_ds[ds_idx]
                    batch = {k: (v.to(device) if torch.is_tensor(v) else _move_to_device(v, device)) for k, v in dict(collator([item])).items()}
                    # Deterministic flow noise per (ep, t_obs) for fair cross-epoch comparison
                    gen_cpu = torch.random.get_rng_state()
                    gen_cuda = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
                    try:
                        torch.manual_seed(42000 + ep * 100 + t_obs)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(42000 + ep * 100 + t_obs)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = model.generate_flow_action(
                                action_horizon=action_horizon,
                                action_dim=action_dim,
                                num_inference_timesteps=10,
                                **batch,
                            )
                    finally:
                        torch.random.set_rng_state(gen_cpu)
                        if gen_cuda is not None:
                            torch.cuda.set_rng_state(gen_cuda, device)

                    pred = out["predict_action"][0].detach().float().cpu().numpy()
                    gt = out["gt_action"][0].detach().float().cpu().numpy()

                    pose_mae = float(np.mean(np.abs(pred[k_contact, RIGHT_ARM_SLICE] - gt[k_contact, RIGHT_ARM_SLICE])))
                    chunk_mae = float(np.mean(np.abs(pred[:, RIGHT_ARM_SLICE] - gt[:, RIGHT_ARM_SLICE])))
                    grip_mae = float(np.mean(np.abs(pred[:, RIGHT_GRIP_IDX] - gt[:, RIGHT_GRIP_IDX])))
                    pose_errs.append(pose_mae)
                    chunk_errs.append(chunk_mae)
                    grip_errs.append(grip_mae)

                ep_metrics[ep] = {
                    "t_grasp_20hz": int(qinfo["t_grasp"]),
                    "grasp_pose_right_arm_mae_rad": float(np.mean(pose_errs)),
                    "grasp_chunk_right_arm_mae_rad": float(np.mean(chunk_errs)),
                    "grasp_right_gripper_mae": float(np.mean(grip_errs)),
                }
    finally:
        preproc_ds._dataset = old_ptr

    elapsed_s = time.perf_counter() - t0
    cat_summary: Dict[str, Any] = {}
    all_pose, all_chunk, all_grip = [], [], []
    for cname, (lo, hi) in cat_ranges.items():
        ceps = [ep for ep in sorted(ep_metrics.keys()) if int(lo) <= ep <= int(hi)]
        p_vals = [ep_metrics[e]["grasp_pose_right_arm_mae_rad"] for e in ceps]
        c_vals = [ep_metrics[e]["grasp_chunk_right_arm_mae_rad"] for e in ceps]
        g_vals = [ep_metrics[e]["grasp_right_gripper_mae"] for e in ceps]
        cat_summary[cname] = {
            "range": [int(lo), int(hi)],
            "val_episodes": ceps,
            "grasp_pose_right_arm_mae_rad": float(np.mean(p_vals)) if p_vals else float("nan"),
            "grasp_pose_right_arm_mae_deg": float(np.degrees(np.mean(p_vals))) if p_vals else float("nan"),
            "grasp_chunk_right_arm_mae_rad": float(np.mean(c_vals)) if c_vals else float("nan"),
            "grasp_right_gripper_mae": float(np.mean(g_vals)) if g_vals else float("nan"),
        }
        all_pose.extend(p_vals)
        all_chunk.extend(c_vals)
        all_grip.extend(g_vals)

    return {
        "categories": cat_summary,
        "overall_mean": {
            "grasp_pose_right_arm_mae_rad": float(np.mean(all_pose)),
            "grasp_pose_right_arm_mae_deg": float(np.degrees(np.mean(all_pose))),
            "grasp_chunk_right_arm_mae_rad": float(np.mean(all_chunk)),
            "grasp_right_gripper_mae": float(np.mean(all_grip)),
        },
        "per_episode": ep_metrics,
        "elapsed_sec": round(elapsed_s, 2),
    }


def format_grasp_mae_table(res: Dict[str, Any], step_label: str) -> str:
    lines = [
        f"=== [4-Category Val Grasp-Point Right-Arm MAE @ {step_label}] ({res['elapsed_sec']:.1f}s) ===",
        "  Category               | Val Eps  | GraspPose R-Arm MAE (rad / deg) | GraspChunk R-Arm MAE (rad) | R-Gripper MAE",
        "  -----------------------+----------+---------------------------------+----------------------------+--------------",
    ]
    for cname, c in res["categories"].items():
        lines.append(
            f"  {cname:<20s} | {str(c['val_episodes']):<8s} | "
            f"{c['grasp_pose_right_arm_mae_rad']:.5f} rad ({c['grasp_pose_right_arm_mae_deg']:5.2f} deg)     | "
            f"{c['grasp_chunk_right_arm_mae_rad']:.5f} rad                | "
            f"{c['grasp_right_gripper_mae']:.5f}"
        )
    om = res["overall_mean"]
    lines.append("  -----------------------+----------+---------------------------------+----------------------------+--------------")
    lines.append(
        f"  {'ALL-4-CATS MEAN':<20s} | {'8 eps':<8s} | "
        f"{om['grasp_pose_right_arm_mae_rad']:.5f} rad ({om['grasp_pose_right_arm_mae_deg']:5.2f} deg)     | "
        f"{om['grasp_chunk_right_arm_mae_rad']:.5f} rad                | "
        f"{om['grasp_right_gripper_mae']:.5f}"
    )
    return "\n".join(lines)


def evaluate_grasp_mae_on_trainer(trainer) -> Dict[str, Any]:
    """In-process hook invoked at the end of `FSDPTrainer.val_loop()`."""
    inner = trainer.dataset._inner
    val_ds = inner.val_dataset
    lerobot_cfg = getattr(trainer.cfg.data, "lerobot_config", None) or {}
    cat_ranges = lerobot_cfg.get("category_ranges") or DEFAULT_CATEGORIES
    res = _run_queries(
        model=trainer.model,
        preproc_ds=inner,
        val_lerobot_ds=val_ds,
        action_horizon=int(trainer.cfg.task.action_horizon_flow),
        action_dim=int(trainer.model.action_preprocessor.action_dim),
        device=trainer.device,
        cat_ranges=cat_ranges,
    )
    if trainer.rank == 0:
        table = format_grasp_mae_table(res, f"global_step={trainer.global_step}")
        trainer.log("\n" + table)
        save_dir = trainer.cfg.checkpoint.save_path
        os.makedirs(save_dir, exist_ok=True)
        record = {"global_step": int(trainer.global_step), **res}
        with open(os.path.join(save_dir, "val_grasp_mae_by_category.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="/home/jodell/wallx-parcel-sorting/configs/aloha_parcel_walloss05_v2.yml",
        help="Path to v2 training YAML config",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory (containing model.safetensors) or direct .safetensors path",
    )
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from wall_x.config.loader import load_config as load_train_config
    from wall_x.data.backends.lerobot.build import _build_flat_config, load_lerobot_normalizers
    from wall_x.data.backends.lerobot.loader import PreprocessedDataset, get_data_configs
    from wall_x.data.backends.lerobot.utils import load_norm_stats
    from wall_x.trainer.adapters import resolve_adapter
    from wall_x.trainer.fsdp_trainer import checkpoint_io as ckpt_io

    cfg = load_train_config(args.config)
    ckpt_file = (
        os.path.join(args.checkpoint, "model.safetensors")
        if os.path.isdir(args.checkpoint)
        else args.checkpoint
    )
    if not os.path.exists(ckpt_file):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")

    import logging
    logger = logging.getLogger("eval_v2_grasp_mae")
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")

    adapter_cls = resolve_adapter(cfg.model_type)
    adapter = adapter_cls(cfg=cfg, logger=logger, model_type=cfg.model_type)

    loaded_norm = load_lerobot_normalizers(cfg)
    normalizer_action, normalizer_propri = loaded_norm[0], loaded_norm[1]
    adapter.normalizer_action = normalizer_action
    adapter.normalizer_propri = normalizer_propri
    proc_dict = adapter.load_processor(None)
    model_cfg = adapter.build_model_config()
    model = adapter.create_model(proc_dict["processor"], proc_dict.get("tokenizer_mixin"), model_cfg)
    adapter.load_weights(model, normalizer_action, normalizer_propri, processor=proc_dict["processor"])
    ckpt_io.load_weights(
        model=model,
        resume_config={"ckpt": ckpt_file},
        model_class=adapter_cls.model_class(),
        log_fn=lambda msg, **kw: logger.info(msg),
    )
    device = torch.device("cuda:0")
    model = model.to(device=device, dtype=torch.bfloat16).eval()

    flat_cfg, lerobot_cfg = _build_flat_config(cfg)
    val_episodes = sorted(int(e) for e in (lerobot_cfg.get("val_episodes") or [13, 26, 37, 48, 58, 67, 75, 83]))
    cat_ranges = lerobot_cfg.get("category_ranges") or DEFAULT_CATEGORIES

    repo_id = lerobot_cfg["repo_id"]
    root = lerobot_cfg.get("root")
    # Build delta_timestamps for action horizon 32 @ 20Hz
    fps = 20.0
    horizon = int(cfg.task.action_horizon)
    delta_timestamps = {"action": [i / fps for i in range(horizon)]}
    val_ds = LeRobotDataset(
        repo_id=repo_id,
        root=root,
        episodes=val_episodes,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    dataload_cfg = get_data_configs(flat_cfg["data"])
    norm_stats = load_norm_stats(
        flat_cfg["norm_stats_path"],
        dataload_cfg["key_mappings"],
        dof_config=dict(cfg.task.dof_config or {}),
        agent_pos_config=dict(cfg.task.agent_pos_config or {}),
    )

    preproc_ds = PreprocessedDataset(
        val_ds,
        flat_cfg,
        norm_stats,
        dataload_cfg,
        lerobot_cfg,
        seed=cfg.hyperparams.seed,
        rank=0,
        world_size=1,
        test_only=True,
    )

    res = _run_queries(
        model=model,
        preproc_ds=preproc_ds,
        val_lerobot_ds=val_ds,
        action_horizon=int(cfg.task.action_horizon_flow),
        action_dim=int(model.action_preprocessor.action_dim),
        device=device,
        cat_ranges=cat_ranges,
    )
    print(format_grasp_mae_table(res, os.path.basename(args.checkpoint.rstrip("/"))))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
