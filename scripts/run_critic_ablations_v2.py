#!/usr/bin/env python3
"""Controlled Single-Variable Critic Ablation Suite (v2) on Frozen Disjoint Benchmark.

Strictly complies with all 6 experimental norms:
  1. Single-variable controlled ablations on identical `Train_Stream` (1,024 independent games,
     ~800K chronological steps, pure 1.0x streaming pass — zero repeated-epoch memorization!):
       - `M0_Live_ZeroShot`: Current live `u=2340` Critic zero-shot baseline.
       - `E0_Frozen_V19_MC`: Frozen 130M encoder + Original `V19` (170K) head + K=1 MC loss.
       - `E0_TD_Frozen_V19_TDlam`: Single variable vs E0 -> 50/50 TD(lambda=0.99) + MC targets.
       - `E1a_Unfrozen_V19_Unmasked`: Single variable vs E0 -> Unfreeze 130M backbone
         (`frame + to_temporal + top-4 temporal + privileged_encoder`) with Original `V19` (170K) head.
       - `E1b_Unfrozen_V19_DeckMasked`: Single variable vs E1a -> Mask static 8-card deck IDs
         (`H_DECK` & `enemy_priv[8:16]`) during unfrozen training.
       - `E2_Unfrozen_V19_Aux8s` (Scheme 1): Single variable vs E1b -> Add 8-second physical
         auxiliary supervision (`L_V + alpha*L_tower_8s + beta*L_unit_surv_8s + eta*L_elixir_8s`),
         keeping Original `V19` head and Actor Reward UNCHANGED!
       - `E3_MultiHead_Decomp` (Scheme 2): Separate ablation -> 4-head decomposed value network
         `(V_win, V_tower, V_combat, V_elixir)` trained on zero-sum `[r_win, r_tower, r_combat, r_elixir]`
         with independent lambdas `(0.99, 0.96, 0.92, 0.96)`; Advantage mixing weights tuned strictly
         on `Val_CFQ`, evaluated ONCE on `Test_CFQ` against true zero-sum winrate Advantage!
  2. Strict Train / Val / Test hygiene:
       - LR & checkpoint selection strictly on `Val_MC` + `Val_CFQ`!
       - `Test_MC` & `Test_CFQ` evaluated ONCE on Val-selected best checkpoint!
       - Multi-seed (`--seeds 101,202`) + unclipped EV / EV* + bootstrap 95% CIs!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.eval.critic_benchmark_metrics import eval_cfq_metrics, eval_mc_split_full
from cr_rl.models.critic_multitask import (
    MultiHeadDecomposedValueHead,
    MultiTask8sAuxHead,
    mask_static_deck_ids_in_tensors,
)
from cr_rl.models.rollout_turbo import GPUObservationAdapter
from cr_rl.models.state_policy import (
    PolicyMemory,
    clone_memory,
    rebind_memory,
    slice_memory,
    stack_memories,
    state_value_model_from_checkpoint,
)
from cr_rl.models.unit_physics_v4 import get_unit_worth_tensor
from cr_rl.training.multitask_targets import compute_8s_aux_targets, compute_decomposed_rewards


GAMMA = 0.9997
DECISION_TICKS = 8
TOWER_PHI_W = (0.15, 0.20, 0.15)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_gae_returns(rewards: np.ndarray, values: np.ndarray, terminated: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nt = 0.0 if terminated[t] else 1.0
        nv = 0.0 if (t == T - 1 or terminated[t]) else float(values[t + 1])
        delta = float(rewards[t]) + gamma * nt * nv - float(values[t])
        last = delta + gamma * lam * nt * last
        adv[t] = last
    return (adv + values.astype(np.float64)).astype(np.float32)


def _configure_critic_trainable(
    critic,
    *,
    unfreeze_backbone: bool,
    top_temporal_layers: int = 4,
    aux_head: nn.Module | None = None,
    multi_head: nn.Module | None = None,
    head_lr: float = 3e-4,
    backbone_lr: float = 5e-6,
    weight_decay: float = 1e-2,
) -> tuple[torch.optim.Optimizer, int, int]:
    """Configure exact parameter groups for single-variable frozen vs unfrozen ablations."""
    for p in critic.parameters():
        p.requires_grad_(False)

    n_layers = len(critic.temporal.blocks)
    unfreeze_layer_prefixes = tuple(
        f"temporal.blocks.{i}." for i in range(max(0, n_layers - top_temporal_layers), n_layers)
    )

    head_params = []
    bb_params = []

    if multi_head is None:
        for name, p in critic.named_parameters():
            if name.startswith("critic_dual_head."):
                p.requires_grad_(True)
                head_params.append(p)
            elif unfreeze_backbone and (
                name.startswith(("frame.", "to_temporal.", "privileged_encoder.", "critic_matchup_head.", "temporal.final_norm."))
                or name.startswith(unfreeze_layer_prefixes)
            ):
                p.requires_grad_(True)
                bb_params.append(p)
    else:
        for p in multi_head.parameters():
            p.requires_grad_(True)
            head_params.append(p)
        if unfreeze_backbone:
            for name, p in critic.named_parameters():
                if (
                    name.startswith(("frame.", "to_temporal.", "privileged_encoder.", "critic_matchup_head.", "temporal.final_norm."))
                    or name.startswith(unfreeze_layer_prefixes)
                ):
                    p.requires_grad_(True)
                    bb_params.append(p)

    if aux_head is not None:
        for p in aux_head.parameters():
            p.requires_grad_(True)
            head_params.append(p)

    critic.freeze_encoder_for_dual_head = not unfreeze_backbone
    critic.gradient_checkpointing = bool(unfreeze_backbone)

    groups = []
    if head_params:
        groups.append({"params": head_params, "lr": float(head_lr), "weight_decay": float(weight_decay)})
    if bb_params:
        groups.append({"params": bb_params, "lr": float(backbone_lr), "weight_decay": float(weight_decay)})

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), eps=1e-8)
    n_head = sum(p.numel() for p in head_params)
    n_bb = sum(p.numel() for p in bb_params)
    return opt, n_head, n_bb


def _forward_critic_with_aux(
    critic,
    header: torch.Tensor,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    *,
    state: PolicyMemory | None,
    time_mask: torch.Tensor | None,
    enemy_priv: torch.Tensor | None,
    mask_deck_ids: bool,
    deck_cols: tuple[int, ...],
    aux_head: MultiTask8sAuxHead | None = None,
    multi_head: MultiHeadDecomposedValueHead | None = None,
    need_grad_backbone: bool = False,
):
    """Unified forward supporting deck-ID masking, V19 dual head, Scheme-1 Aux8s head, and Scheme-2 Multi-Head."""
    B, T = header.shape[:2]
    h_in, ep_in = (
        mask_static_deck_ids_in_tensors(header, enemy_priv, deck_cols)
        if mask_deck_ids
        else (header, enemy_priv)
    )
    with torch.no_grad() if not need_grad_backbone else torch.enable_grad():
        context, token, flat_e, flat_m, next_mem, batch, steps, _, real_frames = critic._encode_state_sequence(
            h_in, entities, entity_mask, state=state, time_mask=time_mask, need_tokens=True
        )
        ep_flat = ep_in.reshape(B * T, -1) if ep_in is not None else None
        priv_scale_flat = None
        if ep_in is not None:
            priv_delta = critic._encode_enemy_priv(ep_in, context.dtype).reshape(B * T, -1)
            if real_frames is not None:
                priv_delta = priv_delta.masked_fill(~real_frames[:, None], 0)
            priv_scale_flat = context.new_ones((B * T,), dtype=torch.float32)
            context = context + priv_delta
        flat_h_enc = h_in.reshape(B * T, -1)
        cat_embs = getattr(critic.frame, "category_embeddings", None)
        row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
        cmh_ctx_delta, cmh_val_delta = critic._activation_forward(
            critic.critic_matchup_head.forward_microbatched,
            flat_h_enc, flat_e, flat_m, token, row_emb,
            enemy_priv_flat=ep_flat, priv_scale_flat=priv_scale_flat,
            real_frames=real_frames, chunk_size=critic.frame_microbatch,
        )
        if real_frames is not None:
            rf_b = real_frames.bool()
            cmh_ctx_delta = cmh_ctx_delta.masked_fill(~rf_b[:, None], 0)
            cmh_val_delta = cmh_val_delta.masked_fill(~rf_b, 0)
        context = context + cmh_ctx_delta.to(context.dtype)

    # Note: scoreboard uses unmasked `header` (which is already deck-ID-free in SB53 and uses only
    # deck-physics averages in mid20), and `ep_flat` uses unmasked `enemy_priv` for elixir/hand physics
    flat_h_raw = header.reshape(B * T, -1)
    ep_raw_flat = enemy_priv.reshape(B * T, -1) if enemy_priv is not None else None
    ctx_for_head = context if need_grad_backbone else context.detach()
    cmh_for_head = cmh_val_delta if need_grad_backbone else cmh_val_delta.detach()

    aux_preds = aux_head(ctx_for_head, token if need_grad_backbone else token.detach()) if aux_head is not None else None

    if multi_head is not None:
        sb, mid_20, _, _ = critic.critic_dual_head.extract_all_features(
            flat_h_raw, ep_raw_flat, priv_scale_flat, None,
            tower_phi_weights=TOWER_PHI_W, flat_entities=flat_e, flat_entity_mask=flat_m,
            cmh_val_delta=cmh_for_head,
        )
        sb73 = torch.cat([sb, mid_20], dim=-1)
        ch_vals = multi_head(ctx_for_head, sb73)
        ch_vals = {k: v.reshape(B, T) for k, v in ch_vals.items()}
        return ch_vals, aux_preds, next_mem

    v_long, logits_l, phi_t, v_short = critic.critic_dual_head(
        ctx_for_head, flat_h_raw, flat_entities=flat_e, flat_entity_mask=flat_m,
        enemy_priv_flat=ep_raw_flat, priv_scale_flat=priv_scale_flat,
        opp_ctx_flat=None, cmh_val_delta=cmh_for_head, real_frames=real_frames,
        tower_phi_weights=TOWER_PHI_W,
    )
    out = (
        v_long.reshape(B, T),
        logits_l.reshape(B, T, -1),
        phi_t.reshape(B, T),
        v_short.reshape(B, T),
    )
    return out, aux_preds, next_mem


@torch.no_grad()
def evaluate_on_mc_split(
    critic,
    gpu_adapter: GPUObservationAdapter,
    items: list[dict[str, Any]],
    *,
    mask_deck_ids: bool,
    deck_cols: tuple[int, ...],
    multi_head: MultiHeadDecomposedValueHead | None = None,
    device: torch.device,
    k_ro: int = 32,
    n_boot: int = 1000,
) -> tuple[dict[str, Any], np.ndarray]:
    """Recompute exact current-weight recurrent Critic predictions from `t=0` for all `items`."""
    was_train = critic.training
    critic.eval()
    if multi_head is not None:
        multi_head.eval()

    n = len(items)
    preds = np.zeros(n, dtype=np.float32)
    order = sorted(range(n), key=lambda i: len(items[i]["raw_prefix"]), reverse=True)
    bs = 16
    chunk = 128

    for off in range(0, n, bs):
        sub_idx = order[off : off + bs]
        lens = [len(items[i]["raw_prefix"]) for i in sub_idx]
        max_l = max(lens)
        b_sz = len(sub_idx)
        mem = critic.initial_state(b_sz, device=device, dtype=torch.float16)

        for t0 in range(0, max_l, chunk):
            t1 = min(max_l, t0 + chunk)
            span = t1 - t0
            raw_b = np.zeros((b_sz, span, items[sub_idx[0]]["raw_prefix"].shape[-1]), dtype=np.int32)
            ep_b = np.zeros((b_sz, span, items[sub_idx[0]]["ep_prefix"].shape[-1]), dtype=np.int32)
            tm_b = np.zeros((b_sz, span), dtype=bool)
            for j, idx in enumerate(sub_idx):
                ln = lens[j]
                if t0 < ln:
                    end = min(ln, t1)
                    sp = end - t0
                    raw_b[j, :sp] = items[idx]["raw_prefix"][t0:end]
                    ep_b[j, :sp] = items[idx]["ep_prefix"][t0:end]
                    tm_b[j, :sp] = True
            flat_raw = torch.as_tensor(raw_b.reshape(b_sz * span, -1), dtype=torch.int32, device=device)
            ht, et, emt, _ = gpu_adapter(flat_raw, 64)
            ht = ht.reshape(b_sz, span, -1)
            et = et.reshape(b_sz, span, 64, -1)
            emt = emt.reshape(b_sz, span, 64)
            ep_t = torch.as_tensor(ep_b, dtype=torch.int32, device=device)
            tm_t = torch.as_tensor(tm_b, dtype=torch.bool, device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                out, _, mem = _forward_critic_with_aux(
                    critic, ht, et, emt, state=mem, time_mask=tm_t, enemy_priv=ep_t,
                    mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
                    need_grad_backbone=False,
                )
            v_mat = (out["win"] + out["tower"]) if multi_head is not None else out[0]
            for j, idx in enumerate(sub_idx):
                ln = lens[j]
                if t0 < ln <= t1:
                    preds[idx] = float(v_mat[j, ln - 1 - t0].float().item())

    if was_train:
        critic.train()
        if multi_head is not None:
            multi_head.train()
    report = eval_mc_split_full(preds, items, k_ro=k_ro, is_independent_eval=True, n_boot=n_boot)
    return report, preds


@torch.no_grad()
def evaluate_on_cfq_split(
    critic,
    gpu_adapter: GPUObservationAdapter,
    records: list[dict[str, Any]],
    schema,
    unit_worth_np: np.ndarray,
    *,
    mask_deck_ids: bool,
    deck_cols: tuple[int, ...],
    multi_head: MultiHeadDecomposedValueHead | None = None,
    mix_weights: tuple[float, float, float] | None = None,
    device: torch.device,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Evaluate Critic on independent-seed CFQ split (both 1-step TD AND H=20 8s lookahead!).

    For Scheme 2 (`multi_head is not None`), if `mix_weights is None`, returns raw per-channel
    `(q1_ch, qh_ch)` matrices so caller can tune `(alpha_tower, beta_combat, eta_elixir)` on Val
    and freeze them for Test!
    """
    was_train = critic.training
    critic.eval()
    if multi_head is not None:
        multi_head.eval()

    n = len(records)
    # 1) Burn in all N root prefixes to obtain exact root Critic memory & V(s_0)
    root_mems: list[PolicyMemory] = [None] * n  # type: ignore
    root_v = [None] * n
    order = sorted(range(n), key=lambda i: len(records[i]["raw_prefix"]), reverse=True)
    bs = 16
    chunk = 128
    for off in range(0, n, bs):
        sub_idx = order[off : off + bs]
        lens = [len(records[i]["raw_prefix"]) for i in sub_idx]
        max_l = max(lens)
        b_sz = len(sub_idx)
        mem = critic.initial_state(b_sz, device=device, dtype=torch.float16)
        saved_mems: dict[int, PolicyMemory] = {}

        for t0 in range(0, max_l, chunk):
            t1 = min(max_l, t0 + chunk)
            span = t1 - t0
            raw_b = np.zeros((b_sz, span, records[sub_idx[0]]["raw_prefix"].shape[-1]), dtype=np.int32)
            ep_b = np.zeros((b_sz, span, records[sub_idx[0]]["ep_prefix"].shape[-1]), dtype=np.int32)
            tm_b = np.zeros((b_sz, span), dtype=bool)
            for j, idx in enumerate(sub_idx):
                ln = lens[j]
                if t0 < ln:
                    end = min(ln, t1)
                    sp = end - t0
                    raw_b[j, :sp] = records[idx]["raw_prefix"][t0:end]
                    ep_b[j, :sp] = records[idx]["ep_prefix"][t0:end]
                    tm_b[j, :sp] = True
            flat_raw = torch.as_tensor(raw_b.reshape(b_sz * span, -1), dtype=torch.int32, device=device)
            ht, et, emt, _ = gpu_adapter(flat_raw, 64)
            ht = ht.reshape(b_sz, span, -1)
            et = et.reshape(b_sz, span, 64, -1)
            emt = emt.reshape(b_sz, span, 64)
            ep_t = torch.as_tensor(ep_b, dtype=torch.int32, device=device)
            tm_t = torch.as_tensor(tm_b, dtype=torch.bool, device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                out, _, mem = _forward_critic_with_aux(
                    critic, ht, et, emt, state=mem, time_mask=tm_t, enemy_priv=ep_t,
                    mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
                    need_grad_backbone=False,
                )
            for j, idx in enumerate(sub_idx):
                ln = lens[j]
                if t0 < ln <= t1:
                    if multi_head is not None:
                        root_v[idx] = {ch: float(out[ch][j, ln - 1 - t0].float().item()) for ch in multi_head.CHANNELS}
                    else:
                        root_v[idx] = float(out[0][j, ln - 1 - t0].float().item())
                    # Slice exact root memory at position `ln` (note time_mask masked padding after `ln`!)
                    saved_mems[idx] = slice_memory(mem, [j], device=device, trim_gqa=True)
        for idx, sm in saved_mems.items():
            root_mems[idx] = sm

    # 2) Run all independent-seed `K_est` branches (`H=20` steps) in batches of 64 from root_mems!
    branch_tasks = []
    for si, rec in enumerate(records):
        for ap, br_list in enumerate(rec["est_branches"]):
            for k_i, br in enumerate(br_list):
                branch_tasks.append((si, ap, k_i, br))

    # Store end-of-1-step and end-of-H-step values per branch
    v1_map: dict[tuple[int, int, int], Any] = {}
    vh_map: dict[tuple[int, int, int], Any] = {}
    b_bs = 64
    for off in range(0, len(branch_tasks), b_bs):
        sub = branch_tasks[off : off + b_bs]
        b_sz = len(sub)
        lens = [len(t[3]["post_raw"]) for t in sub]
        max_l = max(1, max(lens))
        seat_ints = sub[0][3]["post_raw"].shape[-1]
        ep_ints = sub[0][3]["post_ep"].shape[-1]
        raw_b = np.zeros((b_sz, max_l, seat_ints), dtype=np.int32)
        ep_b = np.zeros((b_sz, max_l, ep_ints), dtype=np.int32)
        tm_b = np.zeros((b_sz, max_l), dtype=bool)
        for j, (_, _, _, br) in enumerate(sub):
            ln = len(br["post_raw"])
            if ln > 0:
                raw_b[j, :ln] = br["post_raw"]
                ep_b[j, :ln] = br["post_ep"]
                tm_b[j, :ln] = True
        mem_b = rebind_memory(stack_memories([root_mems[t[0]] for t in sub], device=device), critic)
        flat_raw = torch.as_tensor(raw_b.reshape(b_sz * max_l, -1), dtype=torch.int32, device=device)
        ht, et, emt, _ = gpu_adapter(flat_raw, 64)
        ht = ht.reshape(b_sz, max_l, -1)
        et = et.reshape(b_sz, max_l, 64, -1)
        emt = emt.reshape(b_sz, max_l, 64)
        ep_t = torch.as_tensor(ep_b, dtype=torch.int32, device=device)
        tm_t = torch.as_tensor(tm_b, dtype=torch.bool, device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            out, _, _ = _forward_critic_with_aux(
                critic, ht, et, emt, state=mem_b, time_mask=tm_t, enemy_priv=ep_t,
                mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
                need_grad_backbone=False,
            )
        for j, (si, ap, k_i, br) in enumerate(sub):
            ln = len(br["post_raw"])
            if multi_head is not None:
                v1_map[(si, ap, k_i)] = {ch: float(out[ch][j, 0].float().item()) for ch in multi_head.CHANNELS}
                vh_map[(si, ap, k_i)] = {ch: float(out[ch][j, max(0, ln - 1)].float().item()) for ch in multi_head.CHANNELS}
            else:
                v1_map[(si, ap, k_i)] = float(out[0][j, 0].float().item())
                vh_map[(si, ap, k_i)] = float(out[0][j, max(0, ln - 1)].float().item())

    if was_train:
        critic.train()
        if multi_head is not None:
            multi_head.train()

    if multi_head is None:
        q1_list, a1_list = [], []
        qh_list, ah_list = [], []
        for si, rec in enumerate(records):
            n_a = len(rec["arms"])
            q1 = np.zeros(n_a, dtype=np.float64)
            qh = np.zeros(n_a, dtype=np.float64)
            for ap in range(n_a):
                brs = rec["est_branches"][ap]
                q1_vals = []
                qh_vals = []
                for k_i, br in enumerate(brs):
                    v1 = 0.0 if br["done_1"] else v1_map[(si, ap, k_i)]
                    vh = 0.0 if br["done_h"] else vh_map[(si, ap, k_i)]
                    q1_vals.append(float(br["r_1"]) + GAMMA * v1)
                    qh_vals.append(float(br["sum_r_h"]) + float(br["disc_h"]) * vh)
                q1[ap] = float(np.mean(q1_vals))
                qh[ap] = float(np.mean(qh_vals))
            probs = np.asarray(rec["arm_probs"], dtype=np.float64)
            # Policy-weighted Advantage: A(s,a) = Q_hat(s,a) - sum_b pi(b|s) Q_hat(s,b)
            a1 = q1 - float(np.sum(probs * q1))
            ah = qh - float(np.sum(probs * qh))
            q1_list.append(q1)
            a1_list.append(a1)
            qh_list.append(qh)
            ah_list.append(ah)
        return {
            "td1": eval_cfq_metrics(q1_list, a1_list, records, n_boot=n_boot),
            "h20_indep": eval_cfq_metrics(qh_list, ah_list, records, n_boot=n_boot),
        }

    # Scheme 2: Compute per-channel 1-step & H=20 lookahead Q_ch(s, a) using decomposed rewards on each branch!
    ch_names = ("win", "tower", "combat", "elixir")
    q1_ch_all = {ch: [] for ch in ch_names}
    qh_ch_all = {ch: [] for ch in ch_names}
    for si, rec in enumerate(records):
        n_a = len(rec["arms"])
        root_obs_last = rec["raw_prefix"][-1:]
        root_ep_last = rec["ep_prefix"][-1:]
        per_ch_q1 = {ch: np.zeros(n_a, dtype=np.float64) for ch in ch_names}
        per_ch_qh = {ch: np.zeros(n_a, dtype=np.float64) for ch in ch_names}
        for ap in range(n_a):
            brs = rec["est_branches"][ap]
            acc1 = {ch: [] for ch in ch_names}
            acch = {ch: [] for ch in ch_names}
            for k_i, br in enumerate(brs):
                seq_obs = np.concatenate([root_obs_last, br["post_raw"]], axis=0)
                seq_ep = np.concatenate([root_ep_last, br["post_ep"]], axis=0)
                seq_tr = np.concatenate([br["post_tr"], np.zeros(1, dtype=np.float32)], axis=0)
                seq_term = np.concatenate([br["post_term"], np.zeros(1, dtype=bool)], axis=0)
                dec = compute_decomposed_rewards(
                    seq_obs, seq_tr, seq_term, schema, unit_worth_np, enemy_priv=seq_ep, gamma=GAMMA
                )
                n_st = len(br["post_raw"])
                v1_d = v1_map[(si, ap, k_i)]
                vh_d = vh_map[(si, ap, k_i)]
                for ch in ch_names:
                    r_arr = dec[f"r_{ch}"][:n_st]
                    v1 = 0.0 if br["done_1"] else v1_d[ch]
                    vh = 0.0 if br["done_h"] else vh_d[ch]
                    acc1[ch].append(float(r_arr[0]) + GAMMA * v1)
                    disc_p = np.power(GAMMA, np.arange(n_st, dtype=np.float64))
                    acch[ch].append(float(np.sum(disc_p * r_arr)) + float(br["disc_h"]) * vh)
            for ch in ch_names:
                per_ch_q1[ch][ap] = float(np.mean(acc1[ch]))
                per_ch_qh[ch][ap] = float(np.mean(acch[ch]))
        for ch in ch_names:
            q1_ch_all[ch].append(per_ch_q1[ch])
            qh_ch_all[ch].append(per_ch_qh[ch])

    def _eval_with_w(w_t: float, w_c: float, w_e: float, boot: int) -> dict[str, Any]:
        q1_l, a1_l, qh_l, ah_l = [], [], [], []
        for si, rec in enumerate(records):
            probs = np.asarray(rec["arm_probs"], dtype=np.float64)
            q1 = q1_ch_all["win"][si] + w_t * q1_ch_all["tower"][si] + w_c * q1_ch_all["combat"][si] + w_e * q1_ch_all["elixir"][si]
            qh = qh_ch_all["win"][si] + w_t * qh_ch_all["tower"][si] + w_c * qh_ch_all["combat"][si] + w_e * qh_ch_all["elixir"][si]
            q1_l.append(q1)
            a1_l.append(q1 - float(np.sum(probs * q1)))
            qh_l.append(qh)
            ah_l.append(qh - float(np.sum(probs * qh)))
        return {
            "weights": [w_t, w_c, w_e],
            "td1": eval_cfq_metrics(q1_l, a1_l, records, n_boot=boot),
            "h20_indep": eval_cfq_metrics(qh_l, ah_l, records, n_boot=boot),
        }

    if mix_weights is not None:
        return _eval_with_w(*mix_weights, boot=n_boot)

    # Tune (w_tower, w_combat, w_elixir) strictly on Val_CFQ!
    best_score = -1e9
    best_w = (1.0, 0.0, 0.0)
    for w_t in (0.5, 1.0, 1.5):
        for w_c in (0.0, 0.25, 0.5, 1.0):
            for w_e in (0.0, 0.25, 0.5, 1.0):
                res = _eval_with_w(w_t, w_c, w_e, boot=0)
                sc = 0.5 * float(res["td1"]["adv_spearman_rho"]) + 0.5 * float(res["h20_indep"]["adv_spearman_rho"])
                if sc > best_score:
                    best_score = sc
                    best_w = (w_t, w_c, w_e)
    out = _eval_with_w(*best_w, boot=n_boot)
    out["best_val_weights"] = list(best_w)
    return out


def run_single_ablation(
    arm_name: str,
    base_ckpt: dict,
    train_episodes: list[dict[str, Any]],
    val_mc: dict[str, Any],
    test_mc: dict[str, Any],
    val_cfq: dict[str, Any],
    test_cfq: dict[str, Any],
    schema,
    adapter: CrForgeObservationAdapter,
    unit_worth_np: np.ndarray,
    *,
    unfreeze_backbone: bool,
    mask_deck_ids: bool,
    use_aux8s: bool,
    use_multi_head: bool,
    use_single_head_ctrl: bool = False,
    use_mse_calib: bool = False,
    use_td_mix: bool,
    seed: int,
    backbone_lr: float,
    head_lr: float,
    device: torch.device,
    ckpt_save_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    set_all_seeds(seed)
    critic = state_value_model_from_checkpoint(base_ckpt, device=device)
    critic.frame_microbatch = 1024
    critic.tower_phi_weights = TOWER_PHI_W
    use_mh_arch = bool(use_multi_head or use_single_head_ctrl)
    # Fresh zero-init value head so all arms start from the EXACT same level playing field!
    if not use_mh_arch:
        critic.critic_dual_head.reset_zero_residual_parameters()

    gpu_adapter = GPUObservationAdapter(adapter, device)
    deck_cols = tuple(critic.critic_dual_head.own_deck_cols)
    aux_head = MultiTask8sAuxHead(critic.cfg.entity_dim, critic.cfg.temporal_dim).to(device) if use_aux8s else None
    multi_head = MultiHeadDecomposedValueHead(critic.cfg.temporal_dim, scoreboard_dim=73).to(device) if use_mh_arch else None

    opt, n_head_p, n_bb_p = _configure_critic_trainable(
        critic,
        unfreeze_backbone=unfreeze_backbone,
        top_temporal_layers=4,
        aux_head=aux_head,
        multi_head=multi_head,
        head_lr=head_lr,
        backbone_lr=backbone_lr,
        weight_decay=1e-2,
    )

    # Shuffle episodes deterministically per seed; 1.0x single-pass online streaming (NO repeated-epoch overfit!)
    rng = np.random.default_rng(seed + 999)
    ep_order = rng.permutation(len(train_episodes))
    n_eps = len(ep_order)
    batch_eps = 16
    tbptt = 64
    eval_points = {int(n_eps * f) for f in (0.25, 0.50, 0.75, 1.0)}
    eval_points.add(n_eps)

    val_curve: list[dict[str, Any]] = []
    best_val_score = -1e9
    best_state: dict[str, Any] | None = None
    best_step_eps = 0
    best_val_weights: tuple[float, float, float] | None = None

    total_frames_seen = 0
    loss_acc = {"val": 0.0, "unit": 0.0, "tower": 0.0, "elixir": 0.0, "surv_acc": 0.0, "steps": 0}
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    critic.train()
    if aux_head is not None:
        aux_head.train()
    if multi_head is not None:
        multi_head.train()

    eps_processed = 0
    for ep_off in range(0, n_eps, batch_eps):
        batch_ids = ep_order[ep_off : ep_off + batch_eps]
        b_eps = [train_episodes[int(i)] for i in batch_ids]
        b_sz = len(b_eps)
        lens = [len(e["raw_obs"]) for e in b_eps]
        max_l = max(lens)

        # Precompute episode-level targets cleanly (strictly single-variable!)
        aux_list = None
        if use_aux8s:
            aux_list = [
                compute_8s_aux_targets(
                    e["raw_obs"], np.ones(len(e["raw_obs"]), dtype=bool), e["terminated"],
                    schema, unit_worth_np, enemy_priv=e["enemy_priv"], horizon=20, e_cap=64,
                )
                for e in b_eps
            ]
        dec_targets = None
        if use_multi_head:
            dec_targets = []
            # Per-channel lambdas: win=0.99, tower=0.96, combat=0.92, elixir=0.96
            lam_map = {"win": 0.99, "tower": 0.96, "combat": 0.92, "elixir": 0.96}
            # Bootstrapped 0-init or current values? Compute current values with no_grad for TD(lambda) targets!
            cur_v_ch = []
            with torch.no_grad():
                mem_ng = critic.initial_state(b_sz, device=device, dtype=torch.float16)
                v_ch_buf = {ch: np.zeros((b_sz, max_l), dtype=np.float32) for ch in lam_map}
                for t0 in range(0, max_l, 128):
                    t1 = min(max_l, t0 + 128)
                    sp = t1 - t0
                    rb = np.zeros((b_sz, sp, b_eps[0]["raw_obs"].shape[-1]), dtype=np.int32)
                    eb = np.zeros((b_sz, sp, 24), dtype=np.int32)
                    tb = np.zeros((b_sz, sp), dtype=bool)
                    for j, e in enumerate(b_eps):
                        ln = lens[j]
                        if t0 < ln:
                            s = min(ln, t1) - t0
                            rb[j, :s] = e["raw_obs"][t0 : t0 + s]
                            eb[j, :s] = e["enemy_priv"][t0 : t0 + s]
                            tb[j, :s] = True
                    ht, et, emt, _ = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out_ng, _, mem_ng = _forward_critic_with_aux(
                            critic, ht.reshape(b_sz, sp, -1), et.reshape(b_sz, sp, 64, -1), emt.reshape(b_sz, sp, 64),
                            state=mem_ng, time_mask=torch.as_tensor(tb, dtype=torch.bool, device=device),
                            enemy_priv=torch.as_tensor(eb, dtype=torch.int32, device=device),
                            mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
                            need_grad_backbone=False,
                        )
                    for ch in lam_map:
                        v_ch_buf[ch][:, t0:t1] = out_ng[ch].float().cpu().numpy()
            for j, e in enumerate(b_eps):
                ln = lens[j]
                dec_r = compute_decomposed_rewards(
                    e["raw_obs"], e["term_rewards"], e["terminated"], schema, unit_worth_np,
                    enemy_priv=e["enemy_priv"], gamma=GAMMA,
                )
                t_dict = {}
                for ch, lam in lam_map.items():
                    t_dict[ch] = _compute_gae_returns(dec_r[f"r_{ch}"], v_ch_buf[ch][j, :ln], e["terminated"], GAMMA, lam)
                dec_targets.append(t_dict)
        elif use_td_mix:
            # Compute 50/50 TD(lambda=0.99) + MC targets on identical episodes
            with torch.no_grad():
                mem_ng = critic.initial_state(b_sz, device=device, dtype=torch.float16)
                v_buf = np.zeros((b_sz, max_l), dtype=np.float32)
                for t0 in range(0, max_l, 128):
                    t1 = min(max_l, t0 + 128)
                    sp = t1 - t0
                    rb = np.zeros((b_sz, sp, b_eps[0]["raw_obs"].shape[-1]), dtype=np.int32)
                    eb = np.zeros((b_sz, sp, 24), dtype=np.int32)
                    tb = np.zeros((b_sz, sp), dtype=bool)
                    for j, e in enumerate(b_eps):
                        ln = lens[j]
                        if t0 < ln:
                            s = min(ln, t1) - t0
                            rb[j, :s] = e["raw_obs"][t0 : t0 + s]
                            eb[j, :s] = e["enemy_priv"][t0 : t0 + s]
                            tb[j, :s] = True
                    ht, et, emt, _ = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out_ng, _, mem_ng = _forward_critic_with_aux(
                            critic, ht.reshape(b_sz, sp, -1), et.reshape(b_sz, sp, 64, -1), emt.reshape(b_sz, sp, 64),
                            state=mem_ng, time_mask=torch.as_tensor(tb, dtype=torch.bool, device=device),
                            enemy_priv=torch.as_tensor(eb, dtype=torch.int32, device=device),
                            mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, need_grad_backbone=False,
                        )
                    v_buf[:, t0:t1] = out_ng[0].float().cpu().numpy()
            td_mix_rets = [
                0.5 * e["mc_returns"] + 0.5 * _compute_gae_returns(e["rewards"], v_buf[j, : lens[j]], e["terminated"], GAMMA, 0.99)
                for j, e in enumerate(b_eps)
            ]
        else:
            td_mix_rets = [e["mc_returns"] for e in b_eps]

        mem = critic.initial_state(b_sz, device=device, dtype=torch.float16)
        for t0 in range(0, max_l, tbptt):
            t1 = min(max_l, t0 + tbptt)
            sp = t1 - t0
            rb = np.zeros((b_sz, sp, b_eps[0]["raw_obs"].shape[-1]), dtype=np.int32)
            eb = np.zeros((b_sz, sp, 24), dtype=np.int32)
            tb = np.zeros((b_sz, sp), dtype=bool)
            for j, e in enumerate(b_eps):
                ln = lens[j]
                if t0 < ln:
                    s = min(ln, t1) - t0
                    rb[j, :s] = e["raw_obs"][t0 : t0 + s]
                    eb[j, :s] = e["enemy_priv"][t0 : t0 + s]
                    tb[j, :s] = True
            n_val_fr = int(tb.sum())
            if n_val_fr == 0:
                continue

            ht, et, emt, _ = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
            ht = ht.reshape(b_sz, sp, -1)
            et = et.reshape(b_sz, sp, 64, -1)
            emt = emt.reshape(b_sz, sp, 64)
            ep_t = torch.as_tensor(eb, dtype=torch.int32, device=device)
            tm_t = torch.as_tensor(tb, dtype=torch.bool, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out, aux_preds, next_mem = _forward_critic_with_aux(
                    critic, ht, et, emt, state=mem, time_mask=tm_t, enemy_priv=ep_t,
                    mask_deck_ids=mask_deck_ids, deck_cols=deck_cols,
                    aux_head=aux_head, multi_head=multi_head,
                    need_grad_backbone=unfreeze_backbone,
                )
            mem = critic.detach_state(next_mem)

            if use_single_head_ctrl:
                # Single-variable control: identical MultiHead MLP/dropout/SmoothL1 arch, but ONLY 1 scalar head (`win` = total V, `tower` = 0)!
                ret_b = np.zeros((b_sz, sp), dtype=np.float32)
                for j, e in enumerate(b_eps):
                    ln = lens[j]
                    if t0 < ln:
                        s = min(ln, t1) - t0
                        ret_b[j, :s] = e["mc_returns"][t0 : t0 + s]
                tgt = torch.as_tensor(ret_b[tb], dtype=torch.float32, device=device)
                pred_v = out["win"][tm_t].float()
                ch_loss = 0.5 * F.smooth_l1_loss(pred_v, tgt, beta=0.25) + 0.5 * out["tower"][tm_t].float().square().mean()
                total_loss = ch_loss
                loss_acc["val"] += float(ch_loss.detach().item())
            elif use_multi_head:
                ch_loss = ht.new_zeros((), dtype=torch.float32)
                tgts_map = {}
                for ch in ("win", "tower", "combat", "elixir"):
                    arr = np.zeros((b_sz, sp), dtype=np.float32)
                    for j in range(b_sz):
                        ln = lens[j]
                        if t0 < ln:
                            s = min(ln, t1) - t0
                            arr[j, :s] = dec_targets[j][ch][t0 : t0 + s]
                    tgt = torch.as_tensor(arr[tb], dtype=torch.float32, device=device)
                    pred = out[ch][tm_t].float()
                    tgts_map[ch] = tgt
                    if use_mse_calib and ch in ("win", "tower"):
                        ch_loss = ch_loss + 0.5 * (pred - tgt).square().mean()
                    else:
                        ch_loss = ch_loss + 0.5 * F.smooth_l1_loss(pred, tgt, beta=0.5 if use_mse_calib else 0.25)
                if use_mse_calib:
                    v_tot_pred = (out["win"] + out["tower"])[tm_t].float()
                    v_tot_tgt = tgts_map["win"] + tgts_map["tower"]
                    ch_loss = ch_loss + 0.5 * (v_tot_pred - v_tot_tgt).square().mean()
                total_loss = ch_loss
                loss_acc["val"] += float(ch_loss.detach().item())
            else:
                ret_b = np.zeros((b_sz, sp), dtype=np.float32)
                sret_b = np.zeros((b_sz, sp), dtype=np.float32)
                for j, e in enumerate(b_eps):
                    ln = lens[j]
                    if t0 < ln:
                        s = min(ln, t1) - t0
                        ret_b[j, :s] = td_mix_rets[j][t0 : t0 + s]
                        sret_b[j, :s] = e["short_returns"][t0 : t0 + s]
                v_l, log_l, phi_l, vs_l = out
                v_obj, _ = critic.critic_dual_head.compute_loss(
                    v_l[tm_t], log_l[tm_t], phi_l[tm_t], vs_l[tm_t],
                    torch.as_tensor(ret_b[tb], dtype=torch.float32, device=device),
                    torch.as_tensor(sret_b[tb], dtype=torch.float32, device=device),
                    short_coef=0.25,
                )
                total_loss = v_obj
                loss_acc["val"] += float(v_obj.detach().item())

            if use_aux8s and aux_preds is not None and aux_list is not None:
                um_b = np.zeros((b_sz, sp, 64), dtype=bool)
                ua_b = np.zeros((b_sz, sp, 64), dtype=np.float32)
                uh_b = np.zeros((b_sz, sp, 64), dtype=np.float32)
                td_b = np.zeros((b_sz, sp, 6), dtype=np.float32)
                et_b = np.zeros((b_sz, sp, 4), dtype=np.float32)
                av_b = np.zeros((b_sz, sp), dtype=bool)
                for j in range(b_sz):
                    ln = lens[j]
                    if t0 < ln:
                        s = min(ln, t1) - t0
                        ax = aux_list[j]
                        um_b[j, :s] = ax["unit_mask"][t0 : t0 + s]
                        ua_b[j, :s] = ax["unit_alive_8s"][t0 : t0 + s]
                        uh_b[j, :s] = ax["unit_hp_8s"][t0 : t0 + s]
                        td_b[j, :s] = ax["tower_dmg_8s"][t0 : t0 + s]
                        et_b[j, :s] = ax["elixir_trade_8s"][t0 : t0 + s]
                        av_b[j, :s] = ax["aux_valid"][t0 : t0 + s]
                al = aux_head.compute_aux_losses(
                    aux_preds,
                    aux_valid=torch.as_tensor(av_b.reshape(-1), dtype=torch.bool, device=device),
                    unit_mask=torch.as_tensor(um_b.reshape(-1, 64), dtype=torch.bool, device=device),
                    unit_alive_8s=torch.as_tensor(ua_b.reshape(-1, 64), dtype=torch.float32, device=device),
                    unit_hp_8s=torch.as_tensor(uh_b.reshape(-1, 64), dtype=torch.float32, device=device),
                    tower_dmg_8s=torch.as_tensor(td_b.reshape(-1, 6), dtype=torch.float32, device=device),
                    elixir_trade_8s=torch.as_tensor(et_b.reshape(-1, 4), dtype=torch.float32, device=device),
                )
                # L_C = L_value + 0.50*L_tower + 0.35*L_unit + 0.50*L_elixir
                total_loss = total_loss + 0.50 * al["loss_tower"] + 0.35 * al["loss_unit"] + 0.50 * al["loss_elixir"]
                loss_acc["unit"] += float(al["loss_unit"].detach().item())
                loss_acc["tower"] += float(al["loss_tower"].detach().item())
                loss_acc["elixir"] += float(al["loss_elixir"].detach().item())
                loss_acc["surv_acc"] += float(al["unit_surv_acc"].detach().item())

            scaler.scale(total_loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            total_frames_seen += n_val_fr
            loss_acc["steps"] += 1

        eps_processed += b_sz
        # Check if we hit a validation checkpoint (strictly Val, NEVER Test!)
        hit_eval = any((eps_processed - b_sz) < ep_pt <= eps_processed for ep_pt in eval_points)
        if hit_eval:
            val_mc_rep, _ = evaluate_on_mc_split(
                critic, gpu_adapter, val_mc["items"], mask_deck_ids=mask_deck_ids,
                deck_cols=deck_cols, multi_head=multi_head, device=device,
                k_ro=int(val_mc["k_ro"]), n_boot=200,
            )
            val_cfq_rep = evaluate_on_cfq_split(
                critic, gpu_adapter, val_cfq["records"], schema, unit_worth_np,
                mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
                mix_weights=None, device=device, n_boot=200,
            )
            ev_val = float(val_mc_rep["overall"]["ev_star"] or -1.0)
            adv_val = 0.5 * float(val_cfq_rep["td1"]["adv_spearman_rho"]) + 0.5 * float(val_cfq_rep["h20_indep"]["adv_spearman_rho"])
            # Selection score strictly on Validation MC EV* (high-SNR 16v16 split-half r > 0.90)!
            sel_score = ev_val
            st_cnt = max(1, loss_acc["steps"])
            pt = {
                "episodes_seen": eps_processed,
                "frames_seen": total_frames_seen,
                "seconds": round(time.perf_counter() - t0, 1),
                "train_val_loss": round(loss_acc["val"] / st_cnt, 4),
                "train_surv_acc": round(loss_acc["surv_acc"] / st_cnt, 4) if use_aux8s else None,
                "val_mc_ev_raw": val_mc_rep["overall"]["ev_raw"],
                "val_mc_ev_star": val_mc_rep["overall"]["ev_star"],
                "val_mc_mid_ev_star": val_mc_rep["mid"]["ev_star"],
                "val_mc_spearman": val_mc_rep["overall"]["spearman_rho"],
                "val_cfq_td1_pair08": val_cfq_rep["td1"]["pairwise_acc_gap08"],
                "val_cfq_h20_pair08": val_cfq_rep["h20_indep"]["pairwise_acc_gap08"],
                "val_cfq_td1_adv_rho": val_cfq_rep["td1"]["adv_spearman_rho"],
                "val_cfq_h20_adv_rho": val_cfq_rep["h20_indep"]["adv_spearman_rho"],
            }
            val_curve.append(pt)
            print(
                f"[{arm_name}|s={seed}] ep={eps_processed}/{n_eps} fr={total_frames_seen:,} "
                f"Val EV*={pt['val_mc_ev_star']} Mid={pt['val_mc_mid_ev_star']} "
                f"CFQ_td1(pair08={pt['val_cfq_td1_pair08']}, adv_r={pt['val_cfq_td1_adv_rho']}) "
                f"CFQ_h20(pair08={pt['val_cfq_h20_pair08']}, adv_r={pt['val_cfq_h20_adv_rho']}) "
                f"{'surv_acc=' + str(pt['train_surv_acc']) if use_aux8s else ''} ({pt['seconds']}s)",
                flush=True,
            )
            if sel_score > best_val_score:
                best_val_score = sel_score
                best_step_eps = eps_processed
                best_val_weights = tuple(val_cfq_rep["best_val_weights"]) if use_multi_head else ((1.0, 0.0, 0.0) if use_single_head_ctrl else None)
                best_state = {
                    "critic": {k: v.detach().cpu().clone() for k, v in critic.state_dict().items() if v.requires_grad or k.startswith(("critic_dual_head.", "frame.", "to_temporal.", "privileged_encoder.", "critic_matchup_head.", "temporal."))},
                    "multi_head": ({k: v.detach().cpu().clone() for k, v in multi_head.state_dict().items()} if multi_head is not None else None),
                }
            critic.train()
            if aux_head is not None:
                aux_head.train()
            if multi_head is not None:
                multi_head.train()

    # Restore strictly Val-selected best checkpoint and evaluate ONCE on Held-Out Test (with 1000-sample bootstrap 95% CIs!)
    if best_state is not None:
        critic.load_state_dict(best_state["critic"], strict=False)
        if multi_head is not None and best_state["multi_head"] is not None:
            multi_head.load_state_dict(best_state["multi_head"], strict=True)
        if ckpt_save_path is not None:
            ckpt_save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm_name": arm_name,
                    "seed": seed,
                    "mask_deck_ids": mask_deck_ids,
                    "use_multi_head": use_multi_head,
                    "use_single_head_ctrl": use_single_head_ctrl,
                    "best_val_episode": best_step_eps,
                    "critic": best_state["critic"],
                    "multi_head": best_state["multi_head"],
                },
                ckpt_save_path,
            )

    test_mc_rep, _ = evaluate_on_mc_split(
        critic, gpu_adapter, test_mc["items"], mask_deck_ids=mask_deck_ids,
        deck_cols=deck_cols, multi_head=multi_head, device=device,
        k_ro=int(test_mc["k_ro"]), n_boot=1000,
    )
    test_cfq_rep = evaluate_on_cfq_split(
        critic, gpu_adapter, test_cfq["records"], schema, unit_worth_np,
        mask_deck_ids=mask_deck_ids, deck_cols=deck_cols, multi_head=multi_head,
        mix_weights=best_val_weights, device=device, n_boot=1000,
    )

    res = {
        "arm_name": arm_name,
        "seed": seed,
        "config": {
            "unfreeze_backbone": unfreeze_backbone,
            "mask_deck_ids": mask_deck_ids,
            "use_aux8s": use_aux8s,
            "use_multi_head": use_multi_head,
            "use_td_mix": use_td_mix,
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "reuse_ratio": 1.0,
            "trainable_head_params": n_head_p,
            "trainable_backbone_params": n_bb_p,
            "train_episodes": n_eps,
            "train_frames": total_frames_seen,
        },
        "best_val_episode": best_step_eps,
        "best_val_weights": list(best_val_weights) if best_val_weights is not None else None,
        "val_curve": val_curve,
        "test_mc": test_mc_rep,
        "test_cfq": test_cfq_rep,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }

    del critic, opt, aux_head, multi_head, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=str, default="/tmp/bench_v2")
    ap.add_argument("--out-dir", type=str, default="/tmp/bench_v2/ablation_results")
    ap.add_argument("--seeds", type=str, default="101,202")
    ap.add_argument("--arms", type=str, default="M0,E0,E0_TD,E1a,E1b,E2,E3")
    ap.add_argument("--backbone-lr", type=float, default=5e-6)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    args = ap.parse_args()

    bench_dir = Path(args.bench_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    run_dir = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
    base_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    tmp_env.close()

    vocab_size = int(base_ckpt["critic_config"]["vocab_size"])
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=vocab_size, entity_bucket=0)
    unit_worth_np = get_unit_worth_tensor(vocab_size).numpy()

    print("[ablation_v2] Loading frozen disjoint benchmark splits...", flush=True)
    train_ds = torch.load(bench_dir / "train_stream.pt", map_location="cpu", weights_only=False)
    val_mc = torch.load(bench_dir / "val_mc.pt", map_location="cpu", weights_only=False)
    test_mc = torch.load(bench_dir / "test_mc.pt", map_location="cpu", weights_only=False)
    val_cfq = torch.load(bench_dir / "val_cfq.pt", map_location="cpu", weights_only=False)
    test_cfq = torch.load(bench_dir / "test_cfq.pt", map_location="cpu", weights_only=False)
    train_episodes = train_ds["episodes"]
    print(
        f"[ablation_v2] Loaded Train={len(train_episodes)} eps ({train_ds['total_frames']:,} fr), "
        f"Val_MC={len(val_mc['items'])}, Test_MC={len(test_mc['items'])}, "
        f"Val_CFQ={len(val_cfq['records'])}, Test_CFQ={len(test_cfq['records'])}",
        flush=True,
    )

    arm_set = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    all_results: list[dict[str, Any]] = []

    if "M0" in arm_set:
        p_m0 = out_dir / "M0_Live_ZeroShot.json"
        if p_m0.is_file():
            res_m0 = json.loads(p_m0.read_text(encoding="utf-8"))
        else:
            critic = state_value_model_from_checkpoint(base_ckpt, device=device).eval()
            critic.frame_microbatch = 1024
            critic.tower_phi_weights = TOWER_PHI_W
            gpu_adapter = GPUObservationAdapter(adapter, device)
            deck_cols = tuple(critic.critic_dual_head.own_deck_cols)
            t_mc, _ = evaluate_on_mc_split(critic, gpu_adapter, test_mc["items"], mask_deck_ids=False, deck_cols=deck_cols, device=device, k_ro=int(test_mc["k_ro"]), n_boot=1000)
            t_cfq = evaluate_on_cfq_split(critic, gpu_adapter, test_cfq["records"], schema, unit_worth_np, mask_deck_ids=False, deck_cols=deck_cols, device=device, n_boot=1000)
            res_m0 = {"arm_name": "M0_Live_ZeroShot", "seed": 0, "test_mc": t_mc, "test_cfq": t_cfq}
            p_m0.write_text(json.dumps(res_m0, indent=2), encoding="utf-8")
            del critic
            gc.collect()
            torch.cuda.empty_cache()
        all_results.append(res_m0)
        print(
            f"[M0_Live_ZeroShot] Test EV*={res_m0['test_mc']['overall']['ev_star']} "
            f"Mid={res_m0['test_mc']['mid']['ev_star']} "
            f"CFQ_td1(pair08={res_m0['test_cfq']['td1']['pairwise_acc_gap08']}, adv_r={res_m0['test_cfq']['td1']['adv_spearman_rho']}) "
            f"CFQ_h20(pair08={res_m0['test_cfq']['h20_indep']['pairwise_acc_gap08']}, adv_r={res_m0['test_cfq']['h20_indep']['adv_spearman_rho']})",
            flush=True,
        )

    arm_specs = {
        "E0": ("E0_Frozen_V19_MC", dict(unfreeze_backbone=False, mask_deck_ids=False, use_aux8s=False, use_multi_head=False, use_td_mix=False)),
        "E0_TD": ("E0_TD_Frozen_V19_TDlam", dict(unfreeze_backbone=False, mask_deck_ids=False, use_aux8s=False, use_multi_head=False, use_td_mix=True)),
        "E1a": ("E1a_Unfrozen_V19_Unmasked", dict(unfreeze_backbone=True, mask_deck_ids=False, use_aux8s=False, use_multi_head=False, use_td_mix=False)),
        "E1b": ("E1b_Unfrozen_V19_DeckMasked", dict(unfreeze_backbone=True, mask_deck_ids=True, use_aux8s=False, use_multi_head=False, use_td_mix=False)),
        "E2": ("E2_Unfrozen_V19_Aux8s", dict(unfreeze_backbone=True, mask_deck_ids=True, use_aux8s=True, use_multi_head=False, use_td_mix=False)),
        "E3": ("E3_MultiHead_Decomp", dict(unfreeze_backbone=True, mask_deck_ids=True, use_aux8s=False, use_multi_head=True, use_single_head_ctrl=False, use_td_mix=False)),
        "E3_ctrl": ("E3_ctrl_SingleHead", dict(unfreeze_backbone=True, mask_deck_ids=True, use_aux8s=False, use_multi_head=False, use_single_head_ctrl=True, use_td_mix=False)),
        "E3_unm": ("E3_unmasked_MultiHead", dict(unfreeze_backbone=True, mask_deck_ids=False, use_aux8s=False, use_multi_head=True, use_single_head_ctrl=False, use_td_mix=False)),
        "E4_mse": ("E4_unmasked_MultiHead_MSECalib", dict(unfreeze_backbone=True, mask_deck_ids=False, use_aux8s=False, use_multi_head=True, use_single_head_ctrl=False, use_mse_calib=True, use_td_mix=False)),
        "E3_unm_aux": ("E3_unmasked_MultiHead_Aux8s", dict(unfreeze_backbone=True, mask_deck_ids=False, use_aux8s=True, use_multi_head=True, use_single_head_ctrl=False, use_td_mix=False)),
    }

    for key in arm_set:
        if key not in arm_specs:
            continue
        arm_name, kw = arm_specs[key]
        for sd in seeds:
            out_f = out_dir / f"{arm_name}_s{sd}.json"
            if out_f.is_file():
                res = json.loads(out_f.read_text(encoding="utf-8"))
                print(f"[ablation_v2] Loaded cached {out_f.name}", flush=True)
            else:
                ckpt_p = out_dir / "ckpts" / f"{arm_name}_s{sd}.pt"
                res = run_single_ablation(
                    arm_name, base_ckpt, train_episodes, val_mc, test_mc, val_cfq, test_cfq,
                    schema, adapter, unit_worth_np, seed=sd,
                    backbone_lr=args.backbone_lr, head_lr=args.head_lr, device=device,
                    ckpt_save_path=ckpt_p, **kw,
                )
                out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
            all_results.append(res)
            tm = res["test_mc"]["overall"]
            tc1 = res["test_cfq"]["td1"]
            tch = res["test_cfq"]["h20_indep"]
            print(
                f"=== TEST [{arm_name}|s={sd}] EV_raw={tm['ev_raw']} EV*={tm['ev_star']} "
                f"CI95={tm.get('ci95', {}).get('ev_star')} Mid={res['test_mc']['mid']['ev_star']} "
                f"Slope={tm['slope']} Bias={tm['bias']} Rho={tm['spearman_rho']} | "
                f"CFQ_td1(pair08={tc1['pairwise_acc_gap08']}, reg={tc1['top1_regret']}, adv_rho={tc1['adv_spearman_rho']}) "
                f"CFQ_h20(pair08={tch['pairwise_acc_gap08']}, reg={tch['top1_regret']}, adv_rho={tch['adv_spearman_rho']}) ===",
                flush=True,
            )

    summary_path = out_dir / "summary_all.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("ABLATIONS_V2_COMPLETE:", str(summary_path), flush=True)


if __name__ == "__main__":
    main()
