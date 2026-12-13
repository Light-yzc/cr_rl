#!/usr/bin/env python3
"""High-Throughput Streaming `Medium-44.30M` Architecture-v3 BC Trainer on Model-Direct Shards.

Trains a fresh `44,300,113`-parameter `StateActorCritic` (`4L x 256d` Entity Encoder +
`6L x 640w` `10h/2kv x 64d` KDA/GQA Temporal Core + `PlacementAdapter` `card_prior_cnn_001`)
from scratch directly on `crrl-model-direct-bc-v2` sparse ragged macro-shards (`~180x` compressed,
unpacked & normalized 100% on GPU via `DirectSparseGPUAdapter`).

Supports live producer-consumer streaming (training immediately once initial validation + train
shards are ready and seamlessly absorbing newly produced shards as CPU CrForge workers complete
the full ~410k-match corpus), length-bucketed `B=32, T=64` causal TBPTT (`<2.5%` padding waste),
`BF16` autocast trunk + `FP32` placement/readout, resumable checkpoints, standalone `.safetensors`
actor export, and automatic E4 Multi-Head Critic PPO checkpoint grafting.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("CRRL_ALLOW_TF32", "1")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_COMPACT_TRAINING_FRAMES", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.data.direct_bc_format import DirectSparseGPUAdapter, LoadedDirectShard
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.models.actor_downsizing import (
    MEDIUM_41M_TEMPORAL,
    build_downsized_actor,
    export_actor_checkpoint,
    graft_downsized_actor_into_ppo_checkpoint,
)
from cr_rl.models.learned_placement import PlacementAdapter, definition_for
from cr_rl.models.policy import ModelConfig, spatial_features
from cr_rl.models.state_policy import StateActorCritic
from cr_rl.training.bc import BCBatchNormalization, hierarchical_bc_loss
from cr_rl.training.persistence import atomic_json
from cr_rl.training.state_bc import make_state_schema


TIER_WEIGHTS = {1: 1.00, 2: 0.90, 3: 0.85}


def build_fresh_medium_44m_actor(
    schema_meta: dict[str, Any],
    *,
    tier: str = "medium_41m",
    reference_config_ckpt: Path | None = None,
    frame_microbatch: int = 512,
    decision_ticks: int = 8,
    device: str | torch.device = "cuda",
) -> tuple[StateActorCritic, dict[str, Any]]:
    """Construct a 100% fresh from-scratch `Medium-44.30M` or `Small-18.29M` Architecture-v3 `StateActorCritic`."""
    dev = torch.device(device)
    if reference_config_ckpt is not None and reference_config_ckpt.is_file():
        ref = load_checkpoint(reference_config_ckpt, map_location="cpu", mmap=True)
        model, stats = build_downsized_actor(
            ref,
            tier=tier,
            transplant_matching_weights=False,
            device=dev,
        )
        del ref
        gc.collect()
    else:
        schema = make_state_schema(schema_meta)
        vocab_size = len(schema_meta["vocabulary"]["names"])
        t_cfg = MEDIUM_41M_TEMPORAL
        cfg = ModelConfig(
            entity_layers=4,
            entity_dim=256,
            entity_heads=8,
            temporal_layers=len(t_cfg.pattern),
            temporal_dim=t_cfg.width,
            temporal_heads=t_cfg.heads,
            max_entities=int(schema.max_entities),
            header_dim=int(schema.header_ints),
            entity_feature_dim=int(schema.entity_ints),
            action_count=2307,
            vocab_size=vocab_size,
            tile_query_residual=True,
            tile_head_fp32=True,
            spatial_fourier=True,
            representation_version=2,
            entity_pooling="dynamic4",
            entity_fields=tuple(schema.entity_fields),
            header_fields=tuple(schema.header_fields),
            readout_version=2,
            frame_encoder_fp32=True,
            reserve_to_wait=True,
        )
        model = StateActorCritic(cfg, t_cfg, decision_ticks=decision_ticks, frame_microbatch=frame_microbatch).to(dev)
        grid = torch.arange(576, device=dev)
        xy = torch.stack(((grid % 18 + 0.5) / 18.0, (grid // 18 + 0.5) / 32.0), -1)
        model.tile_grid_features = spatial_features(xy, cfg.entity_dim)
        if hasattr(model.frame, "flag_bits"):
            model.frame.flag_bits = torch.arange(16, device=dev)
        if hasattr(model, "closed_loop_head"):
            model.closed_loop_head.init_nonpersistent_buffers(dev)
        pdef = definition_for(model, "card_prior_cnn_001", width=1024, cnn_channels=64, alpha=0.01, temperature=1.0)
        model.add_module("learned_placement", PlacementAdapter(model, pdef).to(dev))
        model.learned_placement_definition = dict(pdef)
        total_params = sum(p.numel() for p in model.parameters())
        entity_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("frame."))
        temporal_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("temporal.", "to_temporal.")))
        stats = {
            "tier": "medium_41m",
            "total_params": int(total_params),
            "entity_params": int(entity_params),
            "temporal_params": int(temporal_params),
            "readout_params": int(total_params - entity_params - temporal_params),
            "transplanted_tensors": 0,
            "transplanted_params": 0,
        }

    model.frame_microbatch = int(frame_microbatch)
    # Enable ALL trainable parameters end-to-end (excluding 0-dim dummy `_ZeroBase.anchor`)
    model.requires_grad_(True)
    for name, p in model.named_parameters():
        if name.endswith(".anchor"):
            p.requires_grad_(False)
    stats["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, stats


def fit_empirical_card_location_prior_from_shards(
    model: StateActorCritic,
    train_shard_paths: list[Path],
    schema,
    *,
    sigma: float = 1.0,
) -> dict[str, Any]:
    """Initialize `card_location_bias` strictly from train shards (zero val/eval leakage)."""
    if not hasattr(model, "learned_placement") or not train_shard_paths:
        return {"initialized": False, "play_rows": 0}
    hand_cols = np.asarray(schema.header["hand_card"], dtype=np.int64)
    vocab_size = int(model.cfg.vocab_size)
    masses = np.zeros((vocab_size + 1, 576), dtype=np.float64)
    grid = np.arange(576, dtype=np.float64)
    gx, gy = grid % 18, grid // 18
    total_plays = 0

    for sp in train_shard_paths:
        sh = LoadedDirectShard(sp)
        sup = sh.sup_mask_u8 != 0
        acts = sh.actions_i16.astype(np.int64)
        play_idx = np.flatnonzero(sup & (acts > 0) & (acts < 2305))
        if len(play_idx) == 0:
            continue
        play_acts = acts[play_idx]
        slots = (play_acts - 1) // 576
        tiles = (play_acts - 1) % 576
        cards = sh.hdr_i32[play_idx, hand_cols[slots]]
        valid_c = (cards >= 0) & (cards < vocab_size)
        if not valid_c.any():
            continue
        play_idx = play_idx[valid_c]
        slots = slots[valid_c]
        tiles = tiles[valid_c]
        cards = cards[valid_c]

        legal_full = np.unpackbits(sh.legal_packed_u8[play_idx], axis=-1)[:, 1:2305].reshape(-1, 4, 576)
        slot_legal = legal_full[np.arange(len(slots)), slots].astype(np.float64)
        if sigma > 0:
            tx = (tiles % 18)[:, None].astype(np.float64)
            ty = (tiles // 18)[:, None].astype(np.float64)
            dist2 = (gx[None, :] - tx) ** 2 + (gy[None, :] - ty) ** 2
            tgt = np.exp(-dist2 / (2.0 * sigma * sigma)) * slot_legal
        else:
            tgt = (grid[None, :] == tiles[:, None]).astype(np.float64) * slot_legal
        denom = np.maximum(tgt.sum(axis=-1, keepdims=True), 1e-12)
        tgt /= denom
        np.add.at(masses, cards + 1, tgt)
        total_plays += int(len(cards))
        del sh
    gc.collect()

    table = model.learned_placement.decoder.original.card_location_bias.weight
    with torch.no_grad():
        prior_t = torch.as_tensor(masses + 0.01, device=table.device, dtype=torch.float32).log_()
        # Keep unknown card index 0 uniform
        prior_t[0].fill_(math.log(0.01))
        table.copy_(prior_t)
    return {
        "initialized": True,
        "shards_used": len(train_shard_paths),
        "play_rows": total_plays,
        "cards_observed": int((masses[1:].sum(axis=-1) > 0).sum()),
    }


def make_length_bucketed_groups(
    shard: LoadedDirectShard,
    batch_size: int,
    rng: np.random.Generator,
    *,
    shuffle: bool = True,
) -> list[list[int]]:
    """Group episodes of similar length to keep TBPTT padding <2.5%, then shuffle groups."""
    valid_eps = [i for i in range(shard.num_episodes) if shard.ep_sup_rows[i] > 0 and shard.ep_lengths[i] >= 8]
    if not valid_eps:
        return []
    if shuffle:
        jitter = rng.integers(-8, 9, size=len(valid_eps))
        order = np.argsort(shard.ep_lengths[valid_eps] + jitter, kind="stable")
        sorted_eps = [valid_eps[int(i)] for i in order]
    else:
        order = np.argsort(shard.ep_lengths[valid_eps], kind="stable")
        sorted_eps = [valid_eps[int(i)] for i in order]

    groups = [sorted_eps[s : s + batch_size] for s in range(0, len(sorted_eps), batch_size)]
    if shuffle and len(groups) > 1:
        perm = rng.permutation(len(groups)).tolist()
        groups = [groups[i] for i in perm]
    return groups


_GAUSS_TILE_CACHE: dict[tuple[str, int, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tile_lut(device: torch.device, sigma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, int(device.index or 0), round(float(sigma), 6))
    cached = _GAUSS_TILE_CACHE.get(key)
    if cached is not None:
        return cached
    grid = torch.arange(576, device=device, dtype=torch.float32)
    gx = grid % 18.0
    gy = torch.div(grid, 18.0, rounding_mode="floor")
    dist2 = (gx[:, None] - gx[None, :]).square() + (gy[:, None] - gy[None, :]).square()
    if sigma > 0.0:
        lut = torch.exp(-dist2 / (2.0 * float(sigma) * float(sigma)))
    else:
        lut = torch.eye(576, device=device, dtype=torch.float32)
    out = (lut, gx, gy)
    _GAUSS_TILE_CACHE[key] = out
    return out


def run_direct_episode_group(
    model: StateActorCritic,
    gpu_adapter: DirectSparseGPUAdapter,
    shard: LoadedDirectShard,
    ep_indices: list[int],
    *,
    chunk_size: int = 64,
    device: torch.device,
    precision: str = "bf16",
    optimizer: torch.optim.Optimizer | None = None,
    position_coef: float = 0.5,
    tile_label_sigma: float = 1.0,
    timing_target_action_prior: float = 0.20,
    sampled_action_prior: float = 0.06,
    max_grad_norm: float = 1.0,
    use_quality_weights: bool = True,
) -> dict[str, Any]:
    """Run vectorized compact TBPTT over one length-bucketed group of `B` episodes on GPU (`0` Python episode loops)."""
    training = optimizer is not None
    model.train(training)
    if training:
        optimizer.zero_grad(set_to_none=True)

    B = len(ep_indices)
    norms: list[BCBatchNormalization] = []
    ep_weights: list[float] = []
    max_len = 0
    for idx in ep_indices:
        rows = int(shard.ep_sup_rows[idx])
        act = int(shard.ep_act_rows[idx])
        play = int(shard.ep_play_rows[idx])
        norms.append(BCBatchNormalization(rows=rows, wait=rows - act, act=act, play=play))
        max_len = max(max_len, int(shard.ep_lengths[idx]))
        if training and use_quality_weights:
            tw = TIER_WEIGHTS.get(int(shard.ep_tier_u8[idx]), 0.85)
            out_v = float(shard.ep_outcome_f32[idx])
            ow = 1.08 if out_v > 0.5 else (0.92 if out_v < -0.5 else 1.00)
            ep_weights.append(tw * ow)
        else:
            ep_weights.append(1.0)

    weight_sum = max(sum(ep_weights), 1e-8)
    rows_b = torch.tensor([float(max(n.rows, 1)) for n in norms], device=device, dtype=torch.float32)
    act_den_b = torch.tensor([float(max(n.act, 1)) for n in norms], device=device, dtype=torch.float32)
    play_den_b = torch.tensor([float(max(n.play, 1)) for n in norms], device=device, dtype=torch.float32)
    ep_scale_b = torch.tensor([float(w / weight_sum) for w in ep_weights], device=device, dtype=torch.float32)
    rows_b_f64 = rows_b.double()
    play_den_b_f64 = play_den_b.double()

    w_act = float(timing_target_action_prior) / float(sampled_action_prior)
    w_wait = (1.0 - float(timing_target_action_prior)) / (1.0 - float(sampled_action_prior))
    tile_lut, tile_gx, tile_gy = _get_tile_lut(device, tile_label_sigma)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    mem_dtype = dtype_map[precision] if device.type == "cuda" else torch.float32
    amp_ctx = (
        torch.autocast("cuda", dtype=mem_dtype)
        if (device.type == "cuda" and precision in ("fp16", "bf16"))
        else nullcontext()
    )

    memory = model.initial_state(B, device=device, dtype=mem_dtype)
    did_backward = False

    # Device accumulators (single host sync at end of episode group!)
    acc_vec = torch.zeros(13, device=device, dtype=torch.float64)

    grad_ctx = nullcontext() if training else torch.no_grad()
    with grad_ctx:
        for start in range(0, max_len, chunk_size):
            batch_np = shard.gather_chunk(ep_indices, start, chunk_size, entity_bucket=16)
            if not batch_np["supervised_bool"].any():
                # Still advance recurrent state if valid frames exist before supervised region
                hdr_t = torch.as_tensor(batch_np["hdr_i32"], device=device)
                ents_t = torch.as_tensor(batch_np["ents_i32"], device=device)
                cnts_t = torch.as_tensor(batch_np["cnts_i32"], device=device)
                lpack_t = torch.as_tensor(batch_np["legal_packed_u8"], device=device)
                tmask_t = torch.as_tensor(batch_np["time_mask_bool"], device=device)
                inputs = gpu_adapter(hdr_t, ents_t, cnts_t, lpack_t, time_mask_bool=tmask_t)
                z_mask = torch.zeros_like(tmask_t, dtype=torch.bool)
                z_slots = torch.zeros_like(tmask_t, dtype=torch.long)
                with torch.no_grad(), amp_ctx:
                    _, _, _, _, _, memory = model.forward_state_compact(
                        inputs["header"],
                        inputs["entities"],
                        inputs["entity_mask"],
                        inputs["legal_action_mask"],
                        state=memory,
                        hand_card_ids=inputs.get("hand_card_ids"),
                        time_mask=inputs.get("time_mask"),
                        compute_value=False,
                        play_mask=z_mask,
                        play_slots=z_slots,
                    )
                memory = model.detach_state(memory)
                continue

            hdr_t = torch.as_tensor(batch_np["hdr_i32"], device=device)
            ents_t = torch.as_tensor(batch_np["ents_i32"], device=device)
            cnts_t = torch.as_tensor(batch_np["cnts_i32"], device=device)
            lpack_t = torch.as_tensor(batch_np["legal_packed_u8"], device=device)
            tmask_t = torch.as_tensor(batch_np["time_mask_bool"], device=device)
            acts_t = torch.as_tensor(batch_np["actions_i64"], device=device)
            sup_t = torch.as_tensor(batch_np["supervised_bool"], device=device) & tmask_t
            T_cur = int(acts_t.shape[1])

            inputs = gpu_adapter(hdr_t, ents_t, cnts_t, lpack_t, time_mask_bool=tmask_t)
            is_play = (acts_t > 0) & (acts_t < 2305)
            is_play_sup = sup_t & is_play
            play_slots = torch.div(acts_t - 1, 576, rounding_mode="floor").clamp(0, 3)

            with amp_ctx:
                card_logp, card_legal, play_tile_logp, play_tile_legal, _, memory = model.forward_state_compact(
                    inputs["header"],
                    inputs["entities"],
                    inputs["entity_mask"],
                    inputs["legal_action_mask"],
                    state=memory,
                    hand_card_ids=inputs.get("hand_card_ids"),
                    time_mask=inputs.get("time_mask"),
                    compute_value=False,
                    play_mask=is_play_sup,
                    play_slots=play_slots,
                )

                card_lp_f = card_logp.float().masked_fill(~card_legal, -1e9)
                is_wait = acts_t == 0
                is_ability = acts_t >= 2305
                is_act = ~is_wait
                card_target = torch.where(
                    is_play,
                    1 + play_slots,
                    torch.where(is_ability, 5 + (acts_t - 2305), 0),
                ).clamp(0, 6)

                unweighted_card_loss = -card_lp_f.gather(-1, card_target.unsqueeze(-1)).squeeze(-1)
                act_logp = torch.logsumexp(card_lp_f[..., 1:], dim=-1)
                timing_loss = -torch.where(is_act, act_logp, card_lp_f[..., 0])
                imp_w = torch.where(is_act, w_act, w_wait)

                sup_f = sup_t.float()
                timing_b = ((timing_loss * imp_w) * sup_f).sum(dim=1) / rows_b
                cond_loss = torch.where(is_act & sup_t, unweighted_card_loss + act_logp, 0.0)
                slot_b = cond_loss.sum(dim=1) / act_den_b
                card_obj_b = timing_b + slot_b

                play_flat_idx = is_play_sup.reshape(-1).nonzero().flatten()
                n_play_chunk = int(play_flat_idx.numel())
                if n_play_chunk > 0:
                    play_b_idx = torch.div(play_flat_idx, T_cur, rounding_mode="floor")
                    play_tgt_tile = ((acts_t.reshape(-1)[play_flat_idx] - 1) % 576).clamp(0, 575)
                    raw_tgts = tile_lut.index_select(0, play_tgt_tile) * play_tile_legal.float()
                    norm_tgts = raw_tgts / raw_tgts.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    per_play_loss = -(norm_tgts * play_tile_logp.float()).sum(dim=-1)
                    tile_sum_b = torch.zeros(B, device=device, dtype=torch.float32).scatter_add_(
                        0, play_b_idx, per_play_loss
                    )
                    pos_b = tile_sum_b / play_den_b
                else:
                    play_b_idx = None
                    play_tgt_tile = None
                    pos_b = torch.zeros(B, device=device, dtype=torch.float32)

                has_sup_b = sup_t.any(dim=1)
                loss_b = (card_obj_b + float(position_coef) * pos_b) * has_sup_b.float()
                total_chunk_loss = (loss_b * ep_scale_b).sum()

                with torch.no_grad():
                    pred_act = act_logp > card_lp_f[..., 0]
                    pred_nonwait_choice = card_lp_f[..., 1:].argmax(dim=-1) + 1  # 1..6
                    acc_vec[0] += (loss_b.detach().double() * rows_b_f64).sum()
                    acc_vec[1] += ((card_obj_b.detach() * has_sup_b.float()).double() * rows_b_f64).sum()
                    acc_vec[2] += ((timing_b.detach() * has_sup_b.float()).double() * rows_b_f64).sum()
                    acc_vec[3] += ((slot_b.detach() * has_sup_b.float()).double() * rows_b_f64).sum()
                    acc_vec[4] += ((pos_b.detach() * has_sup_b.float()).double() * play_den_b_f64).sum()

                    wait_hit = (~pred_act) & is_wait & sup_t
                    abil_hit = pred_act & is_ability & (pred_nonwait_choice == card_target) & sup_t
                    exact_nonplay = wait_hit.sum().double() + abil_hit.sum().double()
                    acc_vec[6] += wait_hit.sum().double()
                    acc_vec[7] += (pred_act & is_act & sup_t).sum().double()
                    acc_vec[8] += (pred_act & sup_t).sum().double()

                    if n_play_chunk > 0 and play_tgt_tile is not None:
                        play_slots_flat = play_slots.reshape(-1)[play_flat_idx]
                        pred_slot_flat = card_lp_f[..., 1:5].reshape(-1, 4)[play_flat_idx].argmax(dim=-1)
                        acc_vec[9] += (pred_slot_flat == play_slots_flat).sum().double()
                        pred_tile_flat = play_tile_logp.float().argmax(dim=-1)
                        dx = tile_gx.index_select(0, pred_tile_flat) - tile_gx.index_select(0, play_tgt_tile)
                        dy = tile_gy.index_select(0, pred_tile_flat) - tile_gy.index_select(0, play_tgt_tile)
                        acc_vec[10] += (dx.square() + dy.square()).sqrt().sum().double()
                        play_exact_hit = (
                            pred_act.reshape(-1)[play_flat_idx]
                            & (pred_nonwait_choice.reshape(-1)[play_flat_idx] == (1 + play_slots_flat))
                            & (pred_tile_flat == play_tgt_tile)
                        ).sum().double()
                        acc_vec[5] += exact_nonplay + play_exact_hit
                    else:
                        acc_vec[5] += exact_nonplay

            if not torch.isfinite(total_chunk_loss):
                raise FloatingPointError("Nonfinite grouped direct BC loss")
            if training and total_chunk_loss.requires_grad:
                total_chunk_loss.backward()
                did_backward = True

            memory = model.detach_state(memory)

    del memory
    grad_norm = 0.0
    stepped = False
    if training and did_backward:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=False))
        if math.isfinite(grad_norm):
            optimizer.step()
            model.mark_weights_updated()
            stepped = True
        optimizer.zero_grad(set_to_none=True)

    host = acc_vec.cpu().tolist()
    tot_rows = sum(n.rows for n in norms)
    tot_wait = sum(n.wait for n in norms)
    tot_act = sum(n.act for n in norms)
    tot_play = sum(n.play for n in norms)
    tot_frames = sum(int(shard.ep_lengths[i]) for i in ep_indices)

    return {
        "stepped": stepped,
        "grad_norm": grad_norm,
        "episodes": B,
        "history_frames": tot_frames,
        "sup_rows": tot_rows,
        "wait_rows": tot_wait,
        "act_rows": tot_act,
        "play_rows": tot_play,
        "loss_sum": host[0],
        "card_loss_sum": host[1],
        "timing_loss_sum": host[2],
        "slot_loss_sum": host[3],
        "pos_loss_play_sum": host[4],
        "exact_correct": host[5],
        "wait_correct": host[6],
        "act_correct": host[7],
        "pred_act_count": host[8],
        "slot_correct": host[9],
        "tile_dist_sum": host[10],
    }


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    rows = max(1, sum(int(r["sup_rows"]) for r in records))
    waits = max(1, sum(int(r["wait_rows"]) for r in records))
    acts = max(1, sum(int(r["act_rows"]) for r in records))
    plays = max(1, sum(int(r["play_rows"]) for r in records))
    frames = sum(int(r["history_frames"]) for r in records)
    eps = sum(int(r["episodes"]) for r in records)
    return {
        "episodes": eps,
        "history_frames": frames,
        "sup_rows": rows,
        "play_rows": sum(int(r["play_rows"]) for r in records),
        "loss": round(sum(r["loss_sum"] for r in records) / rows, 5),
        "card_loss": round(sum(r["card_loss_sum"] for r in records) / rows, 5),
        "timing_loss": round(sum(r["timing_loss_sum"] for r in records) / rows, 5),
        "slot_loss": round(sum(r["slot_loss_sum"] for r in records) / rows, 5),
        "position_loss": round(sum(r["pos_loss_play_sum"] for r in records) / plays, 5),
        "exact_acc": round(sum(r["exact_correct"] for r in records) / rows, 5),
        "wait_acc": round(sum(r["wait_correct"] for r in records) / waits, 5),
        "act_recall": round(sum(r["act_correct"] for r in records) / acts, 5),
        "slot_acc": round(sum(r["slot_correct"] for r in records) / plays, 5),
        "tile_mean_dist": round(sum(r["tile_dist_sum"] for r in records) / plays, 4),
        "pred_act_rate": round(sum(r["pred_act_count"] for r in records) / rows, 5),
        "true_act_rate": round(sum(int(r["act_rows"]) for r in records) / rows, 5),
    }


def evaluate_validation(
    model: StateActorCritic,
    gpu_adapter: DirectSparseGPUAdapter,
    val_shard_paths: list[Path],
    *,
    batch_size: int,
    chunk_size: int,
    device: torch.device,
    precision: str,
    sampled_action_prior: float,
    max_val_shards: int = 3,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261211)
    records: list[dict[str, Any]] = []
    for sp in val_shard_paths[:max_val_shards]:
        sh = LoadedDirectShard(sp)
        groups = make_length_bucketed_groups(sh, batch_size, rng, shuffle=False)
        for grp in groups:
            records.append(
                run_direct_episode_group(
                    model,
                    gpu_adapter,
                    sh,
                    grp,
                    chunk_size=chunk_size,
                    device=device,
                    precision=precision,
                    optimizer=None,
                    sampled_action_prior=sampled_action_prior,
                )
            )
        del sh
    agg = aggregate_metrics(records)
    agg["val_seconds"] = round(time.perf_counter() - t0, 2)
    agg["val_shards_evaluated"] = min(len(val_shard_paths), max_val_shards)
    return agg


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return peak_lr * max(1, step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def compute_scheduled_bc_lr(
    step: int,
    *,
    total_steps: int,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    restart_origin_step: int = -1,
    restart_start_lr: float = 2.0e-5,
    restart_warmup_steps: int = 250,
    lr_scale: float = 1.0,
) -> float:
    """Compute BC learning rate supporting deterministic multi-epoch warm-restart + ReduceLROnPlateau scaling."""
    if restart_origin_step >= 0 and step >= restart_origin_step:
        rel_step = step - restart_origin_step
        span_steps = max(1, total_steps - restart_origin_step)
        rw = max(1, restart_warmup_steps)
        if rel_step < rw:
            frac = (rel_step + 1) / rw
            base_lr = restart_start_lr + frac * (peak_lr - restart_start_lr)
        elif rel_step >= span_steps:
            base_lr = min_lr
        else:
            progress = (rel_step - rw) / max(1, span_steps - rw)
            base_lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    else:
        base_lr = cosine_lr(step, total_steps, peak_lr, min_lr, warmup_steps)
    return max(min_lr * 0.5, base_lr * float(lr_scale))


def update_bc_plateau_tracker(
    val_loss: float,
    *,
    patience_ref_loss: float,
    best_val_loss: float,
    no_improve_vals: int,
    lr_scale: float,
    min_val_delta: float = 0.0015,
    patience_vals: int = 5,
    reduce_lr_every_vals: int = 2,
    lr_reduce_factor: float = 0.5,
    overfit_val_tolerance: float = 0.0080,
    allow_overfit_stop: bool = True,
) -> dict[str, Any]:
    """Evaluate whether BC is still meaningfully improving or has reached true capacity/data saturation."""
    if val_loss <= patience_ref_loss - float(min_val_delta):
        return {
            "meaningful_gain": True,
            "patience_ref_loss": float(val_loss),
            "no_improve_vals": 0,
            "lr_scale": float(lr_scale),
            "lr_reduced": False,
            "saturated": False,
            "reason": "",
        }

    new_no_imp = int(no_improve_vals) + 1
    new_scale = float(lr_scale)
    lr_reduced = False
    if patience_vals > 0 and reduce_lr_every_vals > 0 and (new_no_imp % int(reduce_lr_every_vals) == 0):
        reduced = max(0.125, new_scale * float(lr_reduce_factor))
        if reduced < new_scale - 1e-9:
            new_scale = reduced
            lr_reduced = True

    if allow_overfit_stop and patience_vals > 0 and val_loss > float(best_val_loss) + float(overfit_val_tolerance):
        return {
            "meaningful_gain": False,
            "patience_ref_loss": float(patience_ref_loss),
            "no_improve_vals": new_no_imp,
            "lr_scale": new_scale,
            "lr_reduced": lr_reduced,
            "saturated": True,
            "reason": f"val_overfit_onset(val={val_loss:.4f} > best={best_val_loss:.4f}+{overfit_val_tolerance:.4f})",
        }

    if patience_vals > 0 and new_no_imp >= int(patience_vals):
        return {
            "meaningful_gain": False,
            "patience_ref_loss": float(patience_ref_loss),
            "no_improve_vals": new_no_imp,
            "lr_scale": new_scale,
            "lr_reduced": lr_reduced,
            "saturated": True,
            "reason": f"val_plateau_saturated(no_gain>={min_val_delta:.4f}_for_{new_no_imp}_vals)",
        }

    return {
        "meaningful_gain": False,
        "patience_ref_loss": float(patience_ref_loss),
        "no_improve_vals": new_no_imp,
        "lr_scale": new_scale,
        "lr_reduced": lr_reduced,
        "saturated": False,
        "reason": "",
    }


def _rclone_sync_file(local_path: Path, remote_dir: str) -> bool:
    if not remote_dir:
        return False
    remote_file = f"{remote_dir.rstrip('/')}/{local_path.name}"
    res = subprocess.run(
        ["rclone", "copyto", str(local_path), remote_file, "--drive-chunk-size", "128M", "--retries", "3"],
        capture_output=True,
    )
    if res.returncode != 0:
        return False
    chk = subprocess.run(["rclone", "lsjson", remote_file], capture_output=True, text=True)
    if chk.returncode != 0:
        return False
    try:
        items = json.loads(chk.stdout)
        return len(items) == 1 and int(items[0]["Size"]) == int(local_path.stat().st_size)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets/massive_human_bc_8tick_v2")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/massive_44m_bc_20261211")
    ap.add_argument("--tier", choices=("medium_41m", "small_17m"), default="medium_41m")
    ap.add_argument("--reference-config-ckpt", type=Path, default=ROOT / "checkpoints/seed_u2396_readonly/latest.pt")
    ap.add_argument("--ppo-critic-template", type=Path, default=ROOT / "checkpoints/seed_u2396_readonly/latest.pt")
    ap.add_argument("--episode-batch-size", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--frame-microbatch", type=int, default=512)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--peak-lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--total-steps", type=int, default=12000)
    ap.add_argument("--restart-origin-step", type=int, default=-1)
    ap.add_argument("--restart-start-lr", type=float, default=2.0e-5)
    ap.add_argument("--restart-warmup-steps", type=int, default=250)
    ap.add_argument("--patience-vals", type=int, default=0, help="Auto-stop BC when val_loss plateaus across N consecutive validations")
    ap.add_argument("--min-val-delta", type=float, default=0.0015)
    ap.add_argument("--reduce-lr-every-vals", type=int, default=2)
    ap.add_argument("--lr-reduce-factor", type=float, default=0.5)
    ap.add_argument("--overfit-val-tolerance", type=float, default=0.0150)
    ap.add_argument("--restore-best-on-resume", action="store_true", help="Restore exact best_*_bc_actor weights and reset plateau counters on warm-restart")
    ap.add_argument("--val-every-steps", type=int, default=500)
    ap.add_argument("--save-every-steps", type=int, default=500)
    ap.add_argument("--min-initial-train-shards", type=int, default=8)
    ap.add_argument("--min-initial-val-shards", type=int, default=1)
    ap.add_argument("--drive-remote", type=str, default="gdrive:cr_rl_ppo/experiments/phase7_massive_44m_bc_20261211")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    # Wait for dataset builder to publish backend_schema_metadata.json & initial shards
    schema_meta_path = args.dataset_dir / "backend_schema_metadata.json"
    manifest_path = args.dataset_dir / "dataset_live_manifest.json"
    verified_size_cache: dict[str, int] = {}

    def _is_complete_shard(sh_p: Path) -> bool:
        if ".tmp" in sh_p.name or ".partial" in sh_p.name or not sh_p.is_file():
            return False
        exp = verified_size_cache.get(sh_p.name)
        if exp is None:
            rc_p = args.dataset_dir / "receipts" / f"{sh_p.stem}.json"
            if not rc_p.is_file():
                return False
            try:
                rec = json.loads(rc_p.read_text(encoding="utf-8"))
                exp = int(rec.get("compressed_bytes", -1))
                if exp > 0:
                    verified_size_cache[sh_p.name] = exp
            except Exception:
                return False
        try:
            return exp is not None and exp > 0 and int(sh_p.stat().st_size) == exp
        except Exception:
            return False

    def _discover_dataset_files() -> tuple[list[Path], list[Path], bool, float]:
        sh_dir = args.dataset_dir / "shards"
        tr_disk = sorted(p for p in sh_dir.glob("train_block_*.npz") if _is_complete_shard(p))
        va_disk = sorted(p for p in sh_dir.glob("val_block_*.npz") if _is_complete_shard(p))
        completed = False
        prior = 0.06
        if manifest_path.is_file():
            try:
                doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                completed = bool(doc.get("completed", False))
                tots = doc.get("totals", {})
                act_rows = int(tots.get("play_rows", 0)) + int(tots.get("ability_rows", 0))
                sup_rows = max(1, int(tots.get("supervised_frames", 1)))
                if sup_rows > 100:
                    prior = min(0.25, max(0.02, act_rows / sup_rows))
            except Exception:
                pass
        return tr_disk, va_disk, completed, prior

    print(f"[Init] Waiting for {args.min_initial_train_shards} train shards & {args.min_initial_val_shards} val shards in {args.dataset_dir}...", flush=True)
    while True:
        if schema_meta_path.is_file():
            tr0, va0, done0, _ = _discover_dataset_files()
            if (len(tr0) >= args.min_initial_train_shards and len(va0) >= args.min_initial_val_shards) or done0:
                break
        time.sleep(5.0)

    schema_meta = json.loads(schema_meta_path.read_text(encoding="utf-8"))
    schema = make_state_schema(schema_meta)
    vocab_size = len(schema_meta["vocabulary"]["names"])
    cpu_adapter = CrForgeObservationAdapter(schema, vocab_size, entity_bucket=16)
    gpu_adapter = DirectSparseGPUAdapter(cpu_adapter, dev).to(dev)

    model, model_stats = build_fresh_medium_44m_actor(
        schema_meta,
        tier=args.tier,
        reference_config_ckpt=args.reference_config_ckpt if args.reference_config_ckpt.is_file() else None,
        frame_microbatch=args.frame_microbatch,
        decision_ticks=8,
        device=dev,
    )
    print(f"[Model] Built fresh {args.tier} StateActorCritic:", json.dumps(model_stats), flush=True)

    # Separate weight decay: no decay on norms, biases, embeddings, or card_location_bias
    decay_params, nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "embedding" in name or "norm" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    fused_ok = dev.type == "cuda"
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        fused=fused_ok,
    )

    resume_path = args.out_dir / "latest_trainer_state.pt"
    opt_step = 0
    best_val_loss = float("inf")
    patience_ref_loss = float("inf")
    no_improve_vals = 0
    lr_scale = 1.0
    saturated_now = False
    saturation_reason = ""
    seen_shards_count: dict[str, int] = {}
    history_log: list[dict[str, Any]] = []
    cum_episodes_trained = 0
    cum_frames_trained = 0

    def _discover_shards() -> tuple[list[Path], list[Path], bool, float]:
        return _discover_dataset_files()

    train_paths, val_paths, _, sampled_prior = _discover_shards()

    if resume_path.is_file():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        model.mark_weights_updated()
        optimizer.load_state_dict(st["optimizer"])
        opt_step = int(st["opt_step"])
        best_val_loss = float(st["best_val_loss"])
        patience_ref_loss = float(st.get("patience_ref_loss", best_val_loss))
        no_improve_vals = int(st.get("no_improve_vals", 0))
        lr_scale = float(st.get("lr_scale", 1.0))
        seen_shards_count = dict(st.get("seen_shards_count", {}))
        history_log = list(st.get("history_log", []))
        cum_episodes_trained = int(st.get("cum_episodes_trained", 0))
        cum_frames_trained = int(st.get("cum_frames_trained", 0))
        print(
            f"[Resume] Restored {args.tier} BC trainer at opt_step={opt_step}, "
            f"best_val_loss={best_val_loss:.5f}, no_improve_vals={no_improve_vals}, lr_scale={lr_scale:.3f}",
            flush=True,
        )
        tier_tag_res = "18m" if args.tier == "small_17m" else "44m"
        best_act_res = args.out_dir / f"best_{tier_tag_res}_bc_actor.safetensors"
        if args.restore_best_on_resume and best_act_res.is_file():
            b_ck = load_checkpoint(best_act_res, map_location="cpu", mmap=True)
            b_sd = b_ck.get("actor") or b_ck.get("model")
            if b_sd:
                model.load_state_dict(b_sd, strict=True)
                model.mark_weights_updated()
                opt_step = int(b_ck.get("updates", opt_step))
                patience_ref_loss = best_val_loss
                no_improve_vals = 0
                lr_scale = 1.0
                print(
                    f"[RestoreBest] Reverted weights cleanly to best_{tier_tag_res}_bc_actor (step={opt_step}, best_val_loss={best_val_loss:.5f}) for shock-free continuation!",
                    flush=True,
                )
    else:
        prior_info = fit_empirical_card_location_prior_from_shards(
            model, train_paths[: min(16, len(train_paths))], schema, sigma=1.0
        )
        model.mark_weights_updated()
        print("[PlacementPrior] Initialized card_location_bias from train shards:", json.dumps(prior_info), flush=True)

    tier_tag = "18m" if args.tier == "small_17m" else "44m"
    bg_uploader = ThreadPoolExecutor(max_workers=2)
    bg_upload_futs: list[Future[bool]] = []

    def _queue_sync(local_path: Path) -> None:
        if not args.drive_remote:
            return
        bg_upload_futs[:] = [f for f in bg_upload_futs if not f.done()]
        bg_upload_futs.append(bg_uploader.submit(_rclone_sync_file, local_path, args.drive_remote))

    def _export_grafted_e4_ppo(best_actor_path: Path) -> Path | None:
        if args.ppo_critic_template is None or not args.ppo_critic_template.is_file() or not best_actor_path.is_file():
            return None
        from cr_rl.models.state_policy import state_model_from_checkpoint

        best_ck = load_checkpoint(best_actor_path, map_location="cpu", mmap=True)
        best_mod = state_model_from_checkpoint(best_ck, "cpu")
        ppo_tmpl = load_checkpoint(args.ppo_critic_template, map_location="cpu", mmap=True)
        ppo_grafted = graft_downsized_actor_into_ppo_checkpoint(
            ppo_tmpl,
            best_mod,
            bc_anchor_path=str(best_actor_path),
            kl_anchor_path=str(best_actor_path),
            reset_updates=0,
            normalize_joint_bc_lr_scales=True,
        )
        ppo_p = args.out_dir / f"best_{tier_tag}_bc_with_e4_critic_ppo.safetensors"
        ppo_tmp = ppo_p.with_suffix(".safetensors.tmp")
        save_safetensors_checkpoint(ppo_grafted, ppo_tmp, fsync=True)
        ppo_tmp.replace(ppo_p)
        del best_ck, best_mod, ppo_tmpl, ppo_grafted
        gc.collect()
        _queue_sync(ppo_p)
        return ppo_p

    def _save_checkpoints(tag: str, val_metrics: dict[str, Any] | None = None, is_best: bool = False) -> None:
        actor_payload = export_actor_checkpoint(model, updates=opt_step)
        latest_st_p = args.out_dir / f"latest_{tier_tag}_bc_actor.safetensors"
        tmp_st = latest_st_p.with_suffix(".safetensors.tmp")
        save_safetensors_checkpoint(actor_payload, tmp_st, fsync=True)
        tmp_st.replace(latest_st_p)

        trainer_tmp = resume_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "opt_step": opt_step,
                "best_val_loss": best_val_loss,
                "patience_ref_loss": patience_ref_loss,
                "no_improve_vals": no_improve_vals,
                "lr_scale": lr_scale,
                "seen_shards_count": seen_shards_count,
                "history_log": history_log,
                "cum_episodes_trained": cum_episodes_trained,
                "cum_frames_trained": cum_frames_trained,
                "model_stats": model_stats,
            },
            trainer_tmp,
        )
        trainer_tmp.replace(resume_path)
        atomic_json(args.out_dir / "training_metrics_log.json", {
            "model_stats": model_stats,
            "opt_step": opt_step,
            "total_steps": args.total_steps,
            "best_val_loss": best_val_loss,
            "cum_episodes_trained": cum_episodes_trained,
            "cum_frames_trained": cum_frames_trained,
            "unique_shards_seen": len(seen_shards_count),
            "history": history_log,
        })

        if is_best:
            best_st_p = args.out_dir / f"best_{tier_tag}_bc_actor.safetensors"
            tmp_b = best_st_p.with_suffix(".safetensors.tmp")
            save_safetensors_checkpoint(actor_payload, tmp_b, fsync=True)
            tmp_b.replace(best_st_p)
            _queue_sync(best_st_p)

        if tag.startswith("milestone_"):
            ms_p = args.out_dir / f"{tag}_{tier_tag}_bc_actor.safetensors"
            save_safetensors_checkpoint(actor_payload, ms_p, fsync=True)
            _queue_sync(ms_p)
            best_now = args.out_dir / f"best_{tier_tag}_bc_actor.safetensors"
            if best_now.is_file():
                _export_grafted_e4_ppo(best_now)

        _queue_sync(latest_st_p)
        _queue_sync(args.out_dir / "training_metrics_log.json")

    t_train_start = time.perf_counter()
    if opt_step == 0 and val_paths:
        val0 = evaluate_validation(
            model,
            gpu_adapter,
            val_paths,
            batch_size=args.episode_batch_size,
            chunk_size=args.chunk_size,
            device=dev,
            precision=args.precision,
            sampled_action_prior=sampled_prior,
        )
        history_log.append({"kind": "val", "step": 0, **val0})
        print(f"[Val step=0] loss={val0['loss']:.4f} card={val0['card_loss']:.4f} pos={val0['position_loss']:.4f} slot_acc={val0['slot_acc']:.4f} tile_dist={val0['tile_mean_dist']:.2f} ({val0['val_seconds']}s)", flush=True)

    rng = np.random.default_rng(args.seed + opt_step)
    window_records: list[dict[str, Any]] = []
    t_win = time.perf_counter()

    with ThreadPoolExecutor(max_workers=2) as prefetcher:
        while opt_step < args.total_steps and not saturated_now:
            train_paths, val_paths, builder_done, sampled_prior = _discover_shards()
            # Prioritize least-visited shards first so newly generated shards from CPU workers are trained immediately!
            by_visits: dict[int, list[Path]] = {}
            for p in train_paths:
                v = seen_shards_count.get(p.name, 0)
                by_visits.setdefault(v, []).append(p)
            ordered_shards: list[Path] = []
            for v in sorted(by_visits.keys()):
                bucket = by_visits[v]
                perm = rng.permutation(len(bucket)).tolist()
                ordered_shards.extend(bucket[i] for i in perm)

            if not ordered_shards:
                time.sleep(3.0)
                continue

            # Prefetch shard 0, then pipeline shard i+1 while GPU trains shard i
            next_fut: Future[LoadedDirectShard] | None = prefetcher.submit(LoadedDirectShard, ordered_shards[0])

            for s_idx, sp in enumerate(ordered_shards):
                if opt_step >= args.total_steps or saturated_now:
                    break
                assert next_fut is not None
                cur_shard = next_fut.result()
                if s_idx + 1 < len(ordered_shards):
                    next_fut = prefetcher.submit(LoadedDirectShard, ordered_shards[s_idx + 1])
                else:
                    next_fut = None

                groups = make_length_bucketed_groups(cur_shard, args.episode_batch_size, rng, shuffle=True)
                for grp in groups:
                    if opt_step >= args.total_steps or saturated_now:
                        break
                    lr_now = compute_scheduled_bc_lr(
                        opt_step,
                        total_steps=args.total_steps,
                        peak_lr=args.peak_lr,
                        min_lr=args.min_lr,
                        warmup_steps=args.warmup_steps,
                        restart_origin_step=args.restart_origin_step,
                        restart_start_lr=args.restart_start_lr,
                        restart_warmup_steps=args.restart_warmup_steps,
                        lr_scale=lr_scale,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                    rec = run_direct_episode_group(
                        model,
                        gpu_adapter,
                        cur_shard,
                        grp,
                        chunk_size=args.chunk_size,
                        device=dev,
                        precision=args.precision,
                        optimizer=optimizer,
                        sampled_action_prior=sampled_prior,
                    )
                    if rec["stepped"]:
                        opt_step += 1
                        cum_episodes_trained += int(rec["episodes"])
                        cum_frames_trained += int(rec["history_frames"])
                        window_records.append(rec)

                        if opt_step % 50 == 0:
                            dt = max(1e-3, time.perf_counter() - t_win)
                            agg = aggregate_metrics(window_records)
                            fps = agg["history_frames"] / dt
                            vram_gib = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
                            log_row = {
                                "kind": "train",
                                "step": opt_step,
                                "lr": round(lr_now, 7),
                                "fps": round(fps, 1),
                                "vram_gib": round(vram_gib, 2),
                                "avail_train_shards": len(train_paths),
                                "unique_shards_seen": len(seen_shards_count),
                                "cum_episodes": cum_episodes_trained,
                                "cum_frames": cum_frames_trained,
                                **agg,
                            }
                            history_log.append(log_row)
                            print(
                                f"[Train step={opt_step}/{args.total_steps}] lr={lr_now:.2e} loss={agg['loss']:.4f} "
                                f"card={agg['card_loss']:.4f} pos={agg['position_loss']:.4f} "
                                f"slot_acc={agg['slot_acc']:.4f} tile_d={agg['tile_mean_dist']:.2f} "
                                f"act_rate={agg['pred_act_rate']:.3f}/{agg['true_act_rate']:.3f} "
                                f"fps={fps:,.0f} shards_seen={len(seen_shards_count)}/{len(train_paths)} "
                                f"cum_ep={cum_episodes_trained:,} vram={vram_gib:.2f}GiB",
                                flush=True,
                            )
                            window_records.clear()
                            t_win = time.perf_counter()

                        if opt_step % args.val_every_steps == 0 or opt_step == args.total_steps:
                            _, val_paths_now, _, sampled_prior_now = _discover_shards()
                            val_m = evaluate_validation(
                                model,
                                gpu_adapter,
                                val_paths_now,
                                batch_size=args.episode_batch_size,
                                chunk_size=args.chunk_size,
                                device=dev,
                                precision=args.precision,
                                sampled_action_prior=sampled_prior_now,
                            )
                            is_best = val_m["loss"] < best_val_loss
                            if is_best:
                                best_val_loss = val_m["loss"]
                            past_restart_grace = (
                                args.restart_origin_step < 0
                                or (opt_step - args.restart_origin_step) >= max(2 * args.val_every_steps, args.restart_warmup_steps + args.val_every_steps)
                            )
                            plat = update_bc_plateau_tracker(
                                float(val_m["loss"]),
                                patience_ref_loss=patience_ref_loss,
                                best_val_loss=best_val_loss,
                                no_improve_vals=no_improve_vals,
                                lr_scale=lr_scale,
                                min_val_delta=args.min_val_delta,
                                patience_vals=args.patience_vals,
                                reduce_lr_every_vals=args.reduce_lr_every_vals,
                                lr_reduce_factor=args.lr_reduce_factor,
                                overfit_val_tolerance=args.overfit_val_tolerance,
                                allow_overfit_stop=past_restart_grace,
                            )
                            patience_ref_loss = plat["patience_ref_loss"]
                            no_improve_vals = plat["no_improve_vals"]
                            lr_scale = plat["lr_scale"]
                            saturated_now = plat["saturated"]
                            saturation_reason = plat["reason"]
                            history_log.append({
                                "kind": "val",
                                "step": opt_step,
                                "is_best": is_best,
                                "no_improve_vals": no_improve_vals,
                                "lr_scale": lr_scale,
                                "saturated": saturated_now,
                                **val_m,
                            })
                            print(
                                f"[VAL step={opt_step}] loss={val_m['loss']:.4f} (best={best_val_loss:.4f} {'*BEST*' if is_best else ''}) "
                                f"card={val_m['card_loss']:.4f} pos={val_m['position_loss']:.4f} "
                                f"slot_acc={val_m['slot_acc']:.4f} act_rec={val_m['act_recall']:.4f} "
                                f"wait_acc={val_m['wait_acc']:.4f} tile_d={val_m['tile_mean_dist']:.2f} "
                                f"plateau={no_improve_vals}/{args.patience_vals} lr_scale={lr_scale:.3f} ({val_m['val_seconds']}s)",
                                flush=True,
                            )
                            if plat["lr_reduced"]:
                                print(
                                    f"[PlateauLR step={opt_step}] Validation gain < {args.min_val_delta:.4f} for {no_improve_vals} vals -> "
                                    f"reducing LR scale to {lr_scale:.3f} to squeeze fine-grained convergence!",
                                    flush=True,
                                )
                            tag = f"milestone_step_{opt_step:05d}" if (opt_step % 2000 == 0 or opt_step == args.total_steps or saturated_now) else "latest"
                            _save_checkpoints(tag, val_metrics=val_m, is_best=is_best)
                            if saturated_now:
                                print(
                                    f"[BC SATURATION REACHED] step={opt_step} best_val_loss={best_val_loss:.5f} reason={saturation_reason}",
                                    flush=True,
                                )
                            t_win = time.perf_counter()
                        elif opt_step % args.save_every_steps == 0:
                            _save_checkpoints("latest", is_best=False)

                seen_shards_count[sp.name] = seen_shards_count.get(sp.name, 0) + 1
                del cur_shard

                if saturated_now:
                    break

                # Re-check if brand-new unseen shards arrived from CPU workers so we immediately jump to unseen data!
                tr_latest, _, _, _ = _discover_shards()
                unseen_now = [p for p in tr_latest if seen_shards_count.get(p.name, 0) == 0]
                if unseen_now and seen_shards_count.get(sp.name, 0) >= 1 and len(tr_latest) > len(train_paths) + 3:
                    break

    best_final_p = args.out_dir / f"best_{tier_tag}_bc_actor.safetensors"
    if best_final_p.is_file():
        _export_grafted_e4_ppo(best_final_p)
    sat_doc = {
        "tier": args.tier,
        "final_step": opt_step,
        "best_val_loss": round(best_val_loss, 6),
        "saturated": bool(saturated_now or opt_step >= args.total_steps),
        "saturation_reason": saturation_reason or "reached_total_steps",
        "no_improve_vals": no_improve_vals,
        "final_lr_scale": lr_scale,
        "cum_episodes_trained": cum_episodes_trained,
        "cum_frames_trained": cum_frames_trained,
        "approx_dataset_epochs": round(cum_episodes_trained / 729762.0, 3),
        "unique_shards_seen": len(seen_shards_count),
    }
    sat_p = args.out_dir / "bc_saturation_summary.json"
    atomic_json(sat_p, sat_doc)
    _queue_sync(sat_p)
    for fut in list(bg_upload_futs):
        try:
            fut.result(timeout=600)
        except Exception:
            pass
    bg_uploader.shutdown(wait=True)

    total_sec = time.perf_counter() - t_train_start
    print(
        f"[TRAINING COMPLETE] steps={opt_step} best_val_loss={best_val_loss:.5f} "
        f"cum_episodes={cum_episodes_trained:,} cum_frames={cum_frames_trained:,} wall_hours={total_sec/3600:.2f}h",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
