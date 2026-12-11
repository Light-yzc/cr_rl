"""Downsized Architecture-v3 Actor Builders, Teacher Weight Transplantation, and Exact Joint-KL Distillation.

Tiers:
  - Large  (~187.22M): 4L x 256d Entity Encoder + 8L x 1280w (20h/5kv x 64d) Temporal Core (Teacher & Benchmark)
  - Mid125 (~126.60M): 4L x 256d Entity Encoder (100% preserved) + 8L x 1024w (16h/4kv x 64d) Temporal Core (Intermediate Main Candidate)
  - Medium (~44.30M) : 4L x 256d Entity Encoder (100% preserved) + 6L x 640w (10h/2kv x 64d) Temporal Core (League Exploiter / Fast Main)
  - Small  (~18.29M) : 2L x 128d Entity Encoder + 4L x 512w (8h/2kv x 64d) Temporal Core (Specialist Main Exploiter)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
from typing import Any

import torch
import torch.nn as nn

from .learned_placement import PlacementAdapter, definition_for
from .policy import ModelConfig, spatial_features
from .state_policy import StateActorCritic
from .state_temporal import StateTemporalConfig

MID_125M_TEMPORAL = StateTemporalConfig(
    width=1024,
    heads=16,
    kv_heads=4,
    head_dim=64,
    pattern=("kda", "kda", "kda", "gqa") * 2,
)

MEDIUM_41M_TEMPORAL = StateTemporalConfig(
    width=640,
    heads=10,
    kv_heads=2,
    head_dim=64,
    pattern=("kda", "kda", "gqa") * 2,
)

SMALL_17M_TEMPORAL = StateTemporalConfig(
    width=512,
    heads=8,
    kv_heads=2,
    head_dim=64,
    pattern=("kda", "gqa") * 2,
)


def build_downsized_actor(
    teacher_checkpoint: dict[str, Any],
    *,
    tier: str = "medium_41m",
    transplant_matching_weights: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[StateActorCritic, dict[str, Any]]:
    """Construct a Medium (~41.81M) or Small (~17.55M) StateActorCritic compatible with Teacher's observation/action schema."""
    if teacher_checkpoint.get("model_architecture_version") != 3:
        raise ValueError("Expected architecture-v3 teacher checkpoint")

    base_cfg = ModelConfig(**teacher_checkpoint["config"])
    decision_ticks = int(teacher_checkpoint.get("decision_ticks", 8))

    if tier == "mid_125m":
        t_cfg = MID_125M_TEMPORAL
        s_cfg = replace(
            base_cfg,
            entity_layers=4,
            entity_dim=256,
            entity_heads=8,
            temporal_layers=len(t_cfg.pattern),
            temporal_dim=t_cfg.width,
            temporal_heads=t_cfg.heads,
        )
    elif tier == "medium_41m":
        t_cfg = MEDIUM_41M_TEMPORAL
        s_cfg = replace(
            base_cfg,
            entity_layers=4,
            entity_dim=256,
            entity_heads=8,
            temporal_layers=len(t_cfg.pattern),
            temporal_dim=t_cfg.width,
            temporal_heads=t_cfg.heads,
        )
    elif tier == "small_17m":
        t_cfg = SMALL_17M_TEMPORAL
        s_cfg = replace(
            base_cfg,
            entity_layers=2,
            entity_dim=128,
            entity_heads=4,
            temporal_layers=len(t_cfg.pattern),
            temporal_dim=t_cfg.width,
            temporal_heads=t_cfg.heads,
        )
    else:
        raise ValueError(f"Unsupported downsizing tier: {tier!r} (expected 'mid_125m', 'medium_41m', or 'small_17m')")

    dev = torch.device(device)
    model = StateActorCritic(s_cfg, t_cfg, decision_ticks=decision_ticks).to(dev)
    grid = torch.arange(576, device=dev)
    xy = torch.stack(((grid % 18 + 0.5) / 18.0, (grid // 18 + 0.5) / 32.0), -1)
    model.tile_grid_features = spatial_features(xy, s_cfg.entity_dim)
    if hasattr(model.frame, "flag_bits"):
        model.frame.flag_bits = torch.arange(16, device=dev)
    if hasattr(model, "closed_loop_head"):
        model.closed_loop_head.init_nonpersistent_buffers(dev)

    t_pdef = teacher_checkpoint.get("learned_placement_definition")
    if t_pdef is not None:
        s_pdef = definition_for(
            model,
            t_pdef.get("variant"),
            width=int(t_pdef.get("width", 1024)),
            cnn_channels=int(t_pdef.get("cnn_channels", 64)),
            alpha=t_pdef.get("alpha"),
            temperature=float(t_pdef.get("temperature", 1.0)),
        )
        model.add_module("learned_placement", PlacementAdapter(model, s_pdef).to(dev))
        model.learned_placement_definition = dict(s_pdef)

    teacher_sd = (
        teacher_checkpoint.get("actor")
        if ("model" not in teacher_checkpoint and "actor" in teacher_checkpoint)
        else teacher_checkpoint.get("model", {})
    )
    transplanted_tensors = 0
    transplanted_params = 0
    if transplant_matching_weights and teacher_sd:
        student_sd = model.state_dict()
        updated: dict[str, torch.Tensor] = {}
        for k, s_val in student_sd.items():
            t_val = teacher_sd.get(k)
            if isinstance(t_val, torch.Tensor) and tuple(t_val.shape) == tuple(s_val.shape):
                # Do not transplant temporal blocks across different layer counts/widths; keep entity/card/spatial intact!
                if not k.startswith("temporal."):
                    updated[k] = t_val.detach().to(device=dev, dtype=s_val.dtype).clone()
                    transplanted_tensors += 1
                    transplanted_params += int(s_val.numel())
            if k not in updated:
                updated[k] = s_val
        model.load_state_dict(updated, strict=True)

    total_params = sum(p.numel() for p in model.parameters())
    entity_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("frame."))
    temporal_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("temporal.", "to_temporal.")))
    readout_params = total_params - entity_params - temporal_params
    stats = {
        "tier": tier,
        "total_params": int(total_params),
        "entity_params": int(entity_params),
        "temporal_params": int(temporal_params),
        "readout_params": int(readout_params),
        "transplanted_tensors": int(transplanted_tensors),
        "transplanted_params": int(transplanted_params),
    }
    return model, stats


def exact_joint_action_kl(
    teacher_logp: torch.Tensor,
    student_logp: torch.Tensor,
    legal_action_mask: torch.Tensor,
    time_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact forward KL D_KL(pi_Teacher || pi_Student) over legal joint actions (WAIT + 4x576 card-tiles + abilities).

    By the chain rule of KL divergence, joint KL over factorized `_joint_log_probs` equals:
      D_KL(p_card^T || p_card^S) + sum_{slot} p_card^T(slot) * D_KL(p_tile^T(.|slot) || p_tile^S(.|slot)).
    """
    leg = legal_action_mask.bool()
    t_lp = teacher_logp.float().masked_fill(~leg, -1e9)
    s_lp = student_logp.float().masked_fill(~leg, -1e9)
    # Re-normalize strictly over legal actions for numerical exactness in FP32
    t_log_prob = torch.log_softmax(t_lp, dim=-1)
    s_log_prob = torch.log_softmax(s_lp, dim=-1)
    t_prob = t_log_prob.exp().masked_fill(~leg, 0.0)
    per_step_kl = (t_prob * (t_log_prob - s_log_prob).masked_fill(~leg, 0.0)).sum(dim=-1)

    if time_mask is not None:
        valid = time_mask.bool()
        denom = valid.float().sum().clamp_min(1.0)
        loss = (per_step_kl * valid.float()).sum() / denom
        with torch.no_grad():
            top1_agree = ((t_log_prob.argmax(dim=-1) == s_log_prob.argmax(dim=-1)) & valid).float().sum() / denom
    else:
        loss = per_step_kl.mean()
        with torch.no_grad():
            top1_agree = (t_log_prob.argmax(dim=-1) == s_log_prob.argmax(dim=-1)).float().mean()

    return loss, {
        "joint_kl": float(loss.detach().item()),
        "top1_action_agree": float(top1_agree.detach().item()),
    }


def export_actor_checkpoint(model: StateActorCritic, *, updates: int = 0) -> dict[str, Any]:
    """Build a standalone architecture-v3 actor checkpoint dictionary."""
    sd = {
        k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in model.state_dict().items()
    }
    return {
        "model_architecture_version": 3,
        "decision_ticks": int(model.decision_ticks),
        "config": asdict(model.cfg),
        "temporal_config": asdict(model.temporal_cfg),
        "learned_placement_definition": getattr(model, "learned_placement_definition", None),
        "model": sd,
        "actor": sd,
        "updates": int(updates),
    }


def graft_downsized_actor_into_ppo_checkpoint(
    ppo_template: dict[str, Any],
    student_model: StateActorCritic,
    *,
    bc_anchor_path: str | None = None,
    kl_anchor_path: str | None = None,
    reset_updates: int | None = None,
    normalize_joint_bc_lr_scales: bool = False,
) -> dict[str, Any]:
    """Pair a downsized Student Actor with an intact Large E4 Multi-Head Critic for single-variable PPO comparison."""
    out = dict(ppo_template)
    # Preserve explicit critic_config & critic_temporal_config so E4 Critic keeps its exact 184M architecture!
    if "critic_config" not in out:
        out["critic_config"] = copy.deepcopy(ppo_template["config"])
    if "critic_temporal_config" not in out:
        out["critic_temporal_config"] = copy.deepcopy(ppo_template["temporal_config"])

    sd = {
        k: (v.detach().cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in student_model.state_dict().items()
    }
    out["config"] = asdict(student_model.cfg)
    out["temporal_config"] = asdict(student_model.temporal_cfg)
    out["learned_placement_definition"] = getattr(student_model, "learned_placement_definition", None)
    out["actor"] = sd
    out["model"] = sd
    out["behavior_actor"] = {
        k: (v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in sd.items()
    }
    out["actor_optimizer"] = None
    out["optimizer"] = None
    out["actor_ema"] = None
    out["ema_model"] = None
    out["scaler"] = None
    out["actor_amp_scaler"] = None
    if reset_updates is not None:
        out["updates"] = int(reset_updates)
    if normalize_joint_bc_lr_scales or bc_anchor_path is not None or kl_anchor_path is not None:
        ta = copy.deepcopy(out.get("training_args") or {})
        if normalize_joint_bc_lr_scales:
            ta["actor_head_lr_scale"] = 1.5
            ta["actor_bridge_lr_scale"] = 1.5
            ta["actor_tactical_direct_lr_scale"] = 2.0
        if bc_anchor_path is not None:
            ta["bc_anchor"] = str(bc_anchor_path)
        if kl_anchor_path is not None:
            ta["kl_anchor"] = str(kl_anchor_path)
        out["training_args"] = ta
    if bc_anchor_path is not None:
        out["bc_anchor"] = str(bc_anchor_path)
    if kl_anchor_path is not None:
        out["kl_anchor"] = str(kl_anchor_path)
    return out
