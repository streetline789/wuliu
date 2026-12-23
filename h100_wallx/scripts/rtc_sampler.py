"""Training-free Real-Time Action Chunking (RTC) guided flow sampler for WALL-OSS-0.5.

Combines:
  1. Exact in-distribution Conditional Optimal-Transport (OT) flow pinning on the
     soft-masked prefix (u_t(x_t | y) = (y - x_t) / (1 - t)), keeping x_t = (1 - t)*x_0 + t*y
     at the exact noise level expected by WALL-OSS-0.5's bidirectional 32-token self-attention;
  2. Optional PiGDM Vector-Jacobian Product (VJP, Black et al. 2025) suffix coupling
     through the KV-cached Action Expert so future tokens actively steer to meet the prefix.

Leaves synchronous unguided inference bit-identical when rtc_cfg is None.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Sequence

import numpy as np
import torch

from wall_x.model.core.action.normalizer import normalize_data_with_virtual_tail

logger = logging.getLogger(__name__)

ALOHA_ARM_COLS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)


def build_aloha_rtc_soft_mask(
    horizon: int,
    action_dim: int,
    delay: int,
    exec_horizon: int,
    *,
    trans_steps: int = 3,
    valid_len: int | None = None,
    arm_cols: Sequence[int] = ALOHA_ARM_COLS,
    decay: str = "cosine",
) -> np.ndarray:
    """Build (horizon, action_dim) soft-mask W in [0, 1].

    - k in [0, delay): W = 1.0 (frozen in-flight prefix committed before new chunk arrives)
    - k in [delay, delay + trans_steps): smooth cosine taper 1 -> 0 (default 3 steps = 150ms,
      avoiding over-pinning 14..22 future steps to stale open-loop tails)
    - k >= valid_len: W = 0.0 (never pin constant-padded tail beyond previous chunk end)
    - Gripper cols (6, 13) and padding cols (14..25): W = 0.0 so grasp/release reacts immediately.
    """
    max_overlap = max(0, min(int(horizon) - 4, int(horizon) - min(int(exec_horizon), int(horizon) // 2)))
    delay = max(0, min(int(delay), int(horizon) - 4))
    overlap = min(int(horizon) - 2, max(delay, min(delay + max(0, int(trans_steps)), max(delay + int(trans_steps), max_overlap))))
    overlap = min(overlap, delay + max(0, int(trans_steps)))
    if valid_len is not None:
        overlap = min(overlap, max(0, int(valid_len)))
        delay = min(delay, overlap)

    w_time = np.zeros((horizon,), dtype=np.float32)
    if delay > 0:
        w_time[:delay] = 1.0
    trans_len = overlap - delay
    if trans_len > 0:
        for k in range(delay, overlap):
            c = (overlap - k) / float(trans_len + 1)
            if decay == "exp":
                w_time[k] = c * (math.exp(c) - 1.0) / (math.e - 1.0)
            elif decay == "linear":
                w_time[k] = c
            else:
                w_time[k] = 0.5 * (1.0 - math.cos(math.pi * c))
    if valid_len is not None and 0 <= int(valid_len) < horizon:
        w_time[int(valid_len) :] = 0.0

    mask = np.zeros((horizon, action_dim), dtype=np.float32)
    for col in arm_cols:
        if 0 <= col < action_dim:
            mask[:, col] = w_time
    return mask


def _pigdm_weight(t_val: float, max_beta: float) -> float:
    if max_beta <= 0.0:
        return 0.0
    if t_val <= 1e-3 or t_val >= 0.999:
        return float(max_beta)
    raw_c = (t_val * t_val + (1.0 - t_val) * (1.0 - t_val)) / (t_val * (1.0 - t_val))
    return float(min(float(max_beta), raw_c))


def compute_rtc_guided_velocity(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    target_prev: torch.Tensor,
    w_mask: torch.Tensor,
    dof_mask: torch.Tensor,
    t_val: float,
    dt_val: float,
    vjp_grad: torch.Tensor | None = None,
    c_t: float = 0.0,
) -> torch.Tensor:
    """Compute RTC guided flow velocity for t in [0, 1), dt > 0.

    On masked entries (W > 0), blends v_t toward the exact conditional OT velocity
    u_t(x_t | y) = (y - x_t) / (1 - t), guaranteeing x_{t=1} == y where W == 1
    even when the policy posterior is sharp (dx1_hat/dx_t -> 0).
    On unmasked / partially masked entries (1 - W), adds VJP cross-token guidance.
    """
    rem_t = max(1.0 - float(t_val), float(dt_val), 1e-4)
    x1_hat = x_t + (1.0 - float(t_val)) * v_t
    # Exact Conditional OT velocity on W=1 (keeps x_t = (1-t)*x_0 + t*y in-distribution);
    # quadratic W^2 on the short 3-step transition prevents over-pinning across 10 Euler steps.
    w_eff = w_mask * w_mask
    ot_correction = ((target_prev - x1_hat) / rem_t) * w_eff
    v_out = v_t + ot_correction * dof_mask
    if vjp_grad is not None and c_t > 0.0:
        v_out = v_out + (c_t * vjp_grad * (1.0 - w_mask)) * dof_mask
    return v_out


def execute_flow_action_rtc(qwen_model, ctx: Dict[str, Any], rtc_cfg: Dict[str, Any]):
    """Run KV-cached 10-step Euler flow integration with RTC soft-masked prefix guidance."""
    prev_rel = rtc_cfg.get("prev_rel_action")
    if prev_rel is None:
        return qwen_model._generate_flow_action_vanilla(ctx)

    batch_size = int(ctx["batch_size"])
    horizon = int(ctx["action_horizon"])
    action_dim = int(ctx["action_dim"])
    delay = int(rtc_cfg.get("delay", 5))
    exec_horizon = int(rtc_cfg.get("exec_horizon", 16))
    trans_steps = int(rtc_cfg.get("trans_steps", 3))
    valid_len = rtc_cfg.get("valid_len", None)
    beta = float(rtc_cfg.get("beta", 3.0))
    use_vjp = str(rtc_cfg.get("mode", "vjp")).lower() != "fast"

    w_np = build_aloha_rtc_soft_mask(
        horizon=horizon,
        action_dim=action_dim,
        delay=delay,
        exec_horizon=exec_horizon,
        trans_steps=trans_steps,
        valid_len=int(valid_len) if valid_len is not None else None,
    )
    if float(w_np.max()) <= 0.0:
        return qwen_model._generate_flow_action_vanilla(ctx)

    device = ctx["inputs_embeds"].device
    dof_mask = ctx["dof_mask"]

    prev_arr = np.asarray(prev_rel, dtype=np.float32)
    if prev_arr.ndim == 3:
        prev_arr = prev_arr[0]
    if prev_arr.shape[0] != horizon:
        raise ValueError(f"RTC prev_rel_action horizon {prev_arr.shape[0]} != {horizon}")

    prev_padded = np.zeros((batch_size, horizon, action_dim), dtype=np.float32)
    raw_cols = min(prev_arr.shape[1], action_dim)
    prev_padded[:, :, :raw_cols] = prev_arr[None, :, :raw_cols]
    prev_tensor = torch.from_numpy(prev_padded).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        target_prev = normalize_data_with_virtual_tail(
            qwen_model.action_preprocessor.normalizer_action,
            prev_tensor,
            ctx["dataset_names"],
            dof_mask,
        ).to(device=device, dtype=torch.float32)
        w_mask = (
            torch.from_numpy(w_np)
            .to(device=device, dtype=torch.float32)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
        )

        # 1. Heavy VLM + 3-camera prefill ONCE under no_grad to build prefix_kv_cache
        output_attentions = True if ctx["output_attentions"] else False
        prefetch_output = qwen_model.model(
            input_ids=None,
            attention_mask=ctx["attention_mask"],
            position_ids=ctx["position_ids"],
            past_key_values=None,
            inputs_embeds=ctx["inputs_embeds"],
            moe_token_types=ctx["moe_token_types"],
            start_indices=ctx["start_indices"],
            end_indices=ctx["end_indices"],
            positional_masks=ctx["positional_masks"],
            use_cache=True,
            output_attentions=output_attentions,
            output_hidden_states=False,
            return_dict=True,
            adarms_conds=[None, ctx["adarms_cond"]],
        )
        hidden_states = prefetch_output.last_hidden_state
        prefix_kv_cache = prefetch_output.past_key_values
        action_hidden_states = hidden_states[ctx["flow_action_mask"]].to(torch.float32)
        action_pred = qwen_model.action_preprocessor.action_proj_back(
            action_hidden_states[:, : qwen_model.action_preprocessor.action_hidden_size]
        )
        if getattr(qwen_model.config, "use_x_pred", False):
            v_0 = action_pred - ctx["noise"].reshape(-1, ctx["noise"].shape[-1])
        else:
            v_0 = action_pred
        v_0 = v_0.reshape(batch_size, horizon, action_dim)

        if (not dof_mask.all()) and (ctx["padding_action"] is not None):
            v_pad_0 = ctx["padding_action"] - ctx["noisy_action"]
            v_0 = v_pad_0 * (1.0 - dof_mask) + v_0 * dof_mask

        times = ctx["times"]
        t0_val = float(times[0].item())
        dt0 = times[1] - times[0]
        x_t = ctx["noisy_action"]
        v_0_guided = compute_rtc_guided_velocity(
            x_t=x_t,
            v_t=v_0,
            target_prev=target_prev,
            w_mask=w_mask,
            dof_mask=dof_mask,
            t_val=t0_val,
            dt_val=float(dt0.item()),
        )
        x_t = (x_t + dt0 * v_0_guided).detach()

        (
            postfix_position_ids,
            postfix_inputs_embeds,
            _postfix_attention_mask,
            postfix_moe_token_types,
            postfix_input_ids,
            postfix_start_indices,
            postfix_end_indices,
            _padding_mask,
        ) = qwen_model._prepare_flow_postfix(ctx, prefix_kv_cache)
        action_mask = postfix_input_ids == qwen_model.action_token_id_set["action_token_id"]
        assert action_mask.any(), "No action token found in postfix_input_ids"

    def forward_suffix_velocity(t_scalar: torch.Tensor, x_cur: torch.Tensor) -> torch.Tensor:
        t_vec = t_scalar.unsqueeze(0).repeat(x_cur.shape[0])
        action_embed, adarms_cond = qwen_model.action_preprocessor.step(
            timestep=t_vec, noisy_action=x_cur, dof_mask=dof_mask
        )
        action_embed = action_embed.reshape(-1, postfix_inputs_embeds.shape[-1])
        temp_inputs_embeds = postfix_inputs_embeds.clone()
        temp_inputs_embeds[action_mask] = action_embed.to(temp_inputs_embeds.dtype)
        transformer_outputs = qwen_model.model(
            input_ids=None,
            attention_mask=_postfix_attention_mask,
            position_ids=postfix_position_ids,
            past_key_values=prefix_kv_cache,
            inputs_embeds=temp_inputs_embeds,
            moe_token_types=postfix_moe_token_types,
            start_indices=postfix_start_indices,
            end_indices=postfix_end_indices,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            adarms_conds=[None, adarms_cond],
        )
        h_act = transformer_outputs.last_hidden_state[action_mask].to(torch.float32)
        act_pred = qwen_model.action_preprocessor.action_proj_back(
            h_act[:, : qwen_model.action_preprocessor.action_hidden_size]
        )
        if getattr(qwen_model.config, "use_x_pred", False):
            x_flat = x_cur.reshape(-1, action_dim)
            t_exp = t_vec.view(-1, 1).repeat_interleave(horizon, dim=0)
            v_t = (act_pred - x_flat) / torch.clamp(1.0 - t_exp, min=0.05)
        else:
            v_t = act_pred
        v_t = v_t.reshape(batch_size, horizon, action_dim)
        if (not dof_mask.all()) and (ctx["padding_action"] is not None):
            v_pad = ctx["padding_action"] - x_cur.detach()
            v_t = v_pad * (1.0 - dof_mask) + v_t * dof_mask
        return v_t

    trajectory = [x_t]
    rem_times = times[1:]
    for step_i in range(len(rem_times) - 1):
        t_cur = rem_times[step_i]
        t_next = rem_times[step_i + 1]
        dt_step = t_next - t_cur
        t_val = float(t_cur.item())
        dt_val = float(dt_step.item())
        c_t = _pigdm_weight(t_val, beta)
        vjp_grad = None

        if use_vjp and beta > 0.0:
            try:
                with torch.enable_grad():
                    x_in = x_t.detach().requires_grad_(True)
                    v_t = forward_suffix_velocity(t_cur, x_in)
                    x1_hat = x_in + (1.0 - t_val) * v_t
                    err = (target_prev - x1_hat) * w_mask
                    vjp_grad = torch.autograd.grad(
                        outputs=x1_hat,
                        inputs=x_in,
                        grad_outputs=err.detach(),
                        only_inputs=True,
                    )[0].detach()
            except RuntimeError as exc:
                logger.warning("[RTC] VJP fallback to fast conditional OT guidance: %s", exc)
                use_vjp = False
                with torch.no_grad():
                    v_t = forward_suffix_velocity(t_cur, x_t)
        else:
            with torch.no_grad():
                v_t = forward_suffix_velocity(t_cur, x_t)

        v_guided = compute_rtc_guided_velocity(
            x_t=x_t.detach(),
            v_t=v_t.detach(),
            target_prev=target_prev,
            w_mask=w_mask,
            dof_mask=dof_mask,
            t_val=t_val,
            dt_val=dt_val,
            vjp_grad=vjp_grad,
            c_t=c_t,
        )
        x_t = (x_t + dt_step * v_guided).detach()
        trajectory.append(x_t)

    return trajectory, None
