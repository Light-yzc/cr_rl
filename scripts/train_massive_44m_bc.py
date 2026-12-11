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
    reference_config_ckpt: Path | None = None,
    frame_microbatch: int = 512,
    decision_ticks: int = 8,
    device: str | torch.device = "cuda",
) -> tuple[StateActorCritic, dict[str, Any]]:
    """Construct a 100% fresh from-scratch `Medium-44.30M` Architecture-v3 `StateActorCritic`."""
    dev = torch.device(device)
    if reference_config_ckpt is not None and reference_config_ckpt.is_file():
        ref = load_checkpoint(reference_config_ckpt, map_location="cpu", mmap=True)
        model, stats = build_downsized_actor(
            ref,
            tier="medium_41m",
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
    """Run TBPTT over one length-bucketed group of `B` concurrent episodes directly on GPU."""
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
            hdr_t = torch.as_tensor(batch_np["hdr_i32"], device=device)
            ents_t = torch.as_tensor(batch_np["ents_i32"], device=device)
            cnts_t = torch.as_tensor(batch_np["cnts_i32"], device=device)
            lpack_t = torch.as_tensor(batch_np["legal_packed_u8"], device=device)
            tmask_t = torch.as_tensor(batch_np["time_mask_bool"], device=device)
            acts_t = torch.as_tensor(batch_np["actions_i64"], device=device)
            sup_t = torch.as_tensor(batch_np["supervised_bool"], device=device)

            inputs = gpu_adapter(hdr_t, ents_t, cnts_t, lpack_t, time_mask_bool=tmask_t)
            is_play_sup = sup_t & (acts_t > 0) & (acts_t < 2305)
            inputs["placement_mask"] = is_play_sup
            if hasattr(model, "learned_placement"):
                inputs["placement_slots"] = ((acts_t - 1) // 576).clamp(0, 3)
            if not training:
                inputs["allow_selective_placement"] = True

            with amp_ctx:
                output, _, memory = model.forward_state(**inputs, state=memory, compute_value=False)
                sup_cpu = batch_np["supervised_bool"]
                acts_cpu = batch_np["actions_i64"]
                chunk_losses: list[torch.Tensor] = []

                for b_i in range(B):
                    sel_np = sup_cpu[b_i]
                    if not sel_np.any():
                        continue
                    sel_g = sup_t[b_i]
                    lp = output[b_i][sel_g]
                    tgt = acts_t[b_i][sel_g]
                    leg = inputs["legal_action_mask"][b_i][sel_g]
                    loss_b, comps = hierarchical_bc_loss(
                        lp,
                        tgt,
                        leg,
                        position_coef=position_coef,
                        tile_label_sigma=tile_label_sigma,
                        conditional_card_loss=True,
                        normalization=norms[b_i],
                        timing_prior=timing_target_action_prior,
                        sampled_action_prior=sampled_action_prior,
                    )
                    chunk_losses.append(loss_b * (ep_weights[b_i] / weight_sum))

                    with torch.no_grad():
                        lp_f = lp.float()
                        chosen = lp_f.argmax(-1)
                        wait = tgt == 0
                        play = (tgt > 0) & (tgt < 2305)
                        cards = torch.cat(
                            (lp_f[:, :1], torch.logsumexp(lp_f[:, 1:2305].reshape(-1, 4, 576), -1), lp_f[:, 2305:]),
                            dim=-1,
                        )
                        pred_act = torch.logsumexp(cards[:, 1:], -1) > cards[:, 0]
                        ep_rows = float(norms[b_i].rows)
                        acc_vec[0] += loss_b.detach().double() * ep_rows
                        acc_vec[1] += comps["card_loss"].detach().double() * ep_rows
                        acc_vec[2] += comps["timing_loss"].detach().double() * ep_rows
                        acc_vec[3] += comps["conditional_slot_loss"].detach().double() * ep_rows
                        acc_vec[4] += comps["position_loss"].detach().double() * float(max(norms[b_i].play, 1))
                        acc_vec[5] += (chosen == tgt).sum().double()
                        acc_vec[6] += (~pred_act & wait).sum().double()
                        acc_vec[7] += (pred_act & ~wait).sum().double()
                        acc_vec[8] += pred_act.sum().double()

                        tgt_cpu_sel = acts_cpu[b_i][sel_np]
                        p_cnt = int(((tgt_cpu_sel > 0) & (tgt_cpu_sel < 2305)).sum())
                        if p_cnt > 0:
                            t_slot = (tgt[play] - 1) // 576
                            t_tile = (tgt[play] - 1) % 576
                            acc_vec[9] += (cards[play, 1:5].argmax(-1) == t_slot).sum().double()
                            pred_tile = (
                                lp_f[play, 1:2305]
                                .reshape(-1, 4, 576)[torch.arange(p_cnt, device=device), t_slot]
                                .argmax(-1)
                            )
                            dist = (
                                (pred_tile % 18 - t_tile % 18).float().square()
                                + (pred_tile // 18 - t_tile // 18).float().square()
                            ).sqrt()
                            acc_vec[10] += dist.sum().double()

                total_chunk_loss = torch.stack(chunk_losses).sum() if chunk_losses else None

            if total_chunk_loss is not None:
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


def _rclone_sync_file(local_path: Path, remote_dir: str) -> bool:
    if not remote_dir:
        return False
    remote_file = f"{remote_dir.rstrip('/')}/{local_path.name}"
    res = subprocess.run(["rclone", "copyto", str(local_path), remote_file, "--retries", "3"], capture_output=True)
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
    print(f"[Init] Waiting for {args.min_initial_train_shards} train shards & {args.min_initial_val_shards} val shards in {args.dataset_dir}...", flush=True)
    while True:
        if schema_meta_path.is_file() and manifest_path.is_file():
            try:
                m_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
                n_tr = len(m_doc.get("train_shards", []))
                n_va = len(m_doc.get("val_shards", []))
                if (n_tr >= args.min_initial_train_shards and n_va >= args.min_initial_val_shards) or m_doc.get("completed", False):
                    break
            except Exception:
                pass
        time.sleep(5.0)

    schema_meta = json.loads(schema_meta_path.read_text(encoding="utf-8"))
    schema = make_state_schema(schema_meta)
    vocab_size = len(schema_meta["vocabulary"]["names"])
    cpu_adapter = CrForgeObservationAdapter(schema, vocab_size, entity_bucket=16)
    gpu_adapter = DirectSparseGPUAdapter(cpu_adapter, dev).to(dev)

    model, model_stats = build_fresh_medium_44m_actor(
        schema_meta,
        reference_config_ckpt=args.reference_config_ckpt if args.reference_config_ckpt.is_file() else None,
        frame_microbatch=args.frame_microbatch,
        decision_ticks=8,
        device=dev,
    )
    print("[Model] Built fresh Medium-44.30M StateActorCritic:", json.dumps(model_stats), flush=True)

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
    seen_shards_count: dict[str, int] = {}
    history_log: list[dict[str, Any]] = []
    cum_episodes_trained = 0
    cum_frames_trained = 0

    def _discover_shards() -> tuple[list[Path], list[Path], bool, float]:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        tr = [args.dataset_dir / "shards" / r["shard_name"] for r in doc.get("train_shards", [])]
        va = [args.dataset_dir / "shards" / r["shard_name"] for r in doc.get("val_shards", [])]
        tr = [p for p in tr if p.is_file()]
        va = [p for p in va if p.is_file()]
        tots = doc.get("totals", {})
        act_rows = int(tots.get("play_rows", 0)) + int(tots.get("ability_rows", 0))
        sup_rows = max(1, int(tots.get("supervised_frames", 1)))
        prior = min(0.25, max(0.02, act_rows / sup_rows))
        return tr, va, bool(doc.get("completed", False)), prior

    train_paths, val_paths, _, sampled_prior = _discover_shards()

    if resume_path.is_file():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=True)
        model.mark_weights_updated()
        optimizer.load_state_dict(st["optimizer"])
        opt_step = int(st["opt_step"])
        best_val_loss = float(st["best_val_loss"])
        seen_shards_count = dict(st.get("seen_shards_count", {}))
        history_log = list(st.get("history_log", []))
        cum_episodes_trained = int(st.get("cum_episodes_trained", 0))
        cum_frames_trained = int(st.get("cum_frames_trained", 0))
        print(f"[Resume] Restored Medium-44.30M BC trainer at opt_step={opt_step}, best_val_loss={best_val_loss:.5f}", flush=True)
    else:
        prior_info = fit_empirical_card_location_prior_from_shards(
            model, train_paths[: min(16, len(train_paths))], schema, sigma=1.0
        )
        model.mark_weights_updated()
        print("[PlacementPrior] Initialized card_location_bias from train shards:", json.dumps(prior_info), flush=True)

    def _save_checkpoints(tag: str, val_metrics: dict[str, Any] | None = None, is_best: bool = False) -> None:
        actor_payload = export_actor_checkpoint(model, updates=opt_step)
        latest_st_p = args.out_dir / "latest_44m_bc_actor.safetensors"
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

        if tag.startswith("milestone_"):
            ms_p = args.out_dir / f"{tag}_44m_bc_actor.safetensors"
            save_safetensors_checkpoint(actor_payload, ms_p, fsync=True)
            _rclone_sync_file(ms_p, args.drive_remote)

        if is_best:
            best_st_p = args.out_dir / "best_44m_bc_actor.safetensors"
            tmp_b = best_st_p.with_suffix(".safetensors.tmp")
            save_safetensors_checkpoint(actor_payload, tmp_b, fsync=True)
            tmp_b.replace(best_st_p)
            _rclone_sync_file(best_st_p, args.drive_remote)

            if args.ppo_critic_template is not None and args.ppo_critic_template.is_file():
                ppo_tmpl = load_checkpoint(args.ppo_critic_template, map_location="cpu", mmap=True)
                ppo_grafted = graft_downsized_actor_into_ppo_checkpoint(
                    ppo_tmpl,
                    model,
                    bc_anchor_path=str(best_st_p),
                    kl_anchor_path=str(best_st_p),
                )
                ppo_p = args.out_dir / "best_44m_bc_with_e4_critic_ppo.pt"
                ppo_tmp = ppo_p.with_suffix(".pt.tmp")
                torch.save(ppo_grafted, ppo_tmp)
                ppo_tmp.replace(ppo_p)
                del ppo_tmpl, ppo_grafted
                gc.collect()
                _rclone_sync_file(ppo_p, args.drive_remote)

        _rclone_sync_file(latest_st_p, args.drive_remote)
        _rclone_sync_file(args.out_dir / "training_metrics_log.json", args.drive_remote)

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
        while opt_step < args.total_steps:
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
                if opt_step >= args.total_steps:
                    break
                assert next_fut is not None
                cur_shard = next_fut.result()
                if s_idx + 1 < len(ordered_shards):
                    next_fut = prefetcher.submit(LoadedDirectShard, ordered_shards[s_idx + 1])
                else:
                    next_fut = None

                groups = make_length_bucketed_groups(cur_shard, args.episode_batch_size, rng, shuffle=True)
                for grp in groups:
                    if opt_step >= args.total_steps:
                        break
                    lr_now = cosine_lr(opt_step, args.total_steps, args.peak_lr, args.min_lr, args.warmup_steps)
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
                            history_log.append({"kind": "val", "step": opt_step, "is_best": is_best, **val_m})
                            print(
                                f"[VAL step={opt_step}] loss={val_m['loss']:.4f} (best={best_val_loss:.4f} {'*BEST*' if is_best else ''}) "
                                f"card={val_m['card_loss']:.4f} pos={val_m['position_loss']:.4f} "
                                f"slot_acc={val_m['slot_acc']:.4f} act_rec={val_m['act_recall']:.4f} "
                                f"wait_acc={val_m['wait_acc']:.4f} tile_d={val_m['tile_mean_dist']:.2f} ({val_m['val_seconds']}s)",
                                flush=True,
                            )
                            tag = f"milestone_step_{opt_step:05d}" if (opt_step % 2000 == 0 or opt_step == args.total_steps) else "latest"
                            _save_checkpoints(tag, val_metrics=val_m, is_best=is_best)
                            t_win = time.perf_counter()
                        elif opt_step % args.save_every_steps == 0:
                            _save_checkpoints("latest", is_best=False)

                seen_shards_count[sp.name] = seen_shards_count.get(sp.name, 0) + 1
                del cur_shard

                # Re-check if brand-new unseen shards arrived from CPU workers so we immediately jump to unseen data!
                tr_latest, _, _, _ = _discover_shards()
                unseen_now = [p for p in tr_latest if seen_shards_count.get(p.name, 0) == 0]
                if unseen_now and seen_shards_count.get(sp.name, 0) >= 1 and len(tr_latest) > len(train_paths) + 3:
                    break

    total_sec = time.perf_counter() - t_train_start
    print(
        f"[TRAINING COMPLETE] steps={opt_step} best_val_loss={best_val_loss:.5f} "
        f"cum_episodes={cum_episodes_trained:,} cum_frames={cum_frames_trained:,} wall_hours={total_sec/3600:.2f}h",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
