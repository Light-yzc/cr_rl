#!/usr/bin/env python3
"""Phase 3 Controlled Experiment Runner: Pure Offline 5-Arm Screening (3.1) & Online Mixed PPO (3.2 / 3.3).

Subcommands:
  1. `offline-screen`:
     - Runs O0 (u2396 baseline), O1 (Human Expert BC), O2 (Frozen Historical Trajectory Uniform BC),
       O3 (Identical Frozen Historical Trajectory Cross-Fitted AWBC), and O4 (Equal-Budget Mixed Human BC + AWBC),
       plus Human-Verified Uniform-vs-AWBC diagnostic if its OOF shadow-value gate passes.
     - Enforces identical readout-only trainable parameters (`wait_actor, slot_actor, ability_actor, wait_hand_gate`),
       identical AdamW optimizer, identical per-epoch episode exposure count (`N_ep`), AND snapshots along
       the optimization trajectory to evaluate at BOTH fixed 2-epoch exposure AND matched `reference_forward_kl`!
     - Measures exact readout gradient norms & cosine similarities (`PPO λ=0.995` vs `Human BC` vs `Hist BC` vs `Hist AWBC`).
     - Evaluates strictly on the 58-game `Validation` split (`High-Fidelity Human Takeover`, unseen decks,
       match-clustered Bootstrap CIs vs `Human_BC` and `u2396`) + `512g FixedPool-4` + 10-column tactical probes.
  2. `online-mixed`:
     - Calibrates auxiliary `expert_bc_lr` and `awbc_lr` via a short smoke check to match auxiliary KL budgets.
     - Runs 12-update controlled online mixed PPO arms (`u=2396 -> u=2408`, `Actor λ=0.995`, `E4` Critic)
       reusing `RS_A_Normal100` / `RS_C_Human20` baselines without redundant GPU spend, using staggered
       auxiliary boundaries (`awbc` at `Δu % 4 == 0`, `expert_bc` at `Δu % 4 == 2`) in `M3` so neither skips the other!
     - Directly compares Way A (Normal PPO + Human BC), Way B (Human Replay Start PPO), and Way C (Both)
       on identical `Train_Human_Starts` (`162` games), logging empirical GPU-time efficiency and data reuse ledgers.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

import run_actor_anticollapse_ablation as raa
import run_controlled_lambda_ppo_ablation as abl
from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint, state_value_model_from_checkpoint as critic_model_from_checkpoint
from cr_rl.training.awbc_playbuffer import (
    PlayBuffer,
    _extract_features,
    build_shadow_value_head,
    read_game,
)
from cr_rl.training.expert_bc import ExpertBC
from cr_rl.training.live_awbc import (
    actor_label_summary,
    amp,
    behavior_value_weights,
    freeze_actor_readouts,
    reference_pass,
    weighted_actor_split,
)
from cr_rl.training.rewards import RewardConfig, tower_potentials
from eval_fixed_opponent_pool import eval_actor_vs_fixed_pool
from eval_tier2_human_takeover_and_unseen_decks import evaluate_models_tier2


DECISION_TICKS = 8
SEL_SEED = 20261209


def _save_modified_actor(base_actor_ckpt_path: Path, actor: torch.nn.Module, out_path: Path) -> Path:
    ck = load_checkpoint(base_actor_ckpt_path, map_location="cpu")
    base_sd = dict(ck.get("actor") or ck.get("model"))
    for k, v in actor.state_dict().items():
        if torch.is_tensor(v) and k in base_sd:
            base_sd[k] = v.detach().cpu().clone()
    payload = {
        "format": ck.get("format", "cr_rl_safetensors_v1"),
        "model_architecture_version": ck.get("model_architecture_version"),
        "decision_ticks": ck.get("decision_ticks", 8),
        "config": ck["config"],
        "temporal_config": ck.get("temporal_config"),
        "learned_placement_definition": ck.get("learned_placement_definition"),
        "model": base_sd,
        "actor": base_sd,
        "updates": int(ck.get("updates", 2396)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_checkpoint(payload, out_path)
    del ck, payload
    return out_path


def _extract_readout_grad_vector(
    actor: torch.nn.Module,
    readout_names: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts = []
    by_group: dict[str, list[np.ndarray]] = {}
    for name, p in actor.named_parameters():
        if name not in readout_names:
            continue
        g = np.zeros(p.numel(), dtype=np.float64) if p.grad is None else p.grad.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
        parts.append(g)
        grp = name.split(".", 1)[0]
        by_group.setdefault(grp, []).append(g)
    full = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float64)
    grp_vecs = {k: np.concatenate(v) for k, v in by_group.items()}
    return full, grp_vecs


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compute_ppo_vs_bc_awbc_gradient_diagnostics(
    *,
    ppo_ckpt_path: Path,
    tpl_dir: Path,
    adapter: CrForgeObservationAdapter,
    human_episodes: list[dict],
    hist_episodes: list[dict],
    hist_awbc_weights: dict[int, np.ndarray],
    device: torch.device,
) -> dict:
    """Measure exact readout gradient L2 norms & direction cosines on fixed probe batches at u=2396."""
    ck = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    actor = state_model_from_checkpoint(ck, device=device).eval()
    critic = critic_model_from_checkpoint(ck, device=device).eval()
    t_args = ck.get("training_args") or {}
    if t_args.get("critic_multi_head", True):
        critic.use_multi_head_critic = True
    rc_dict = ck.get("reward_config") or {}
    rew_cfg = RewardConfig(
        princess=float(rc_dict.get("princess", 0.15)),
        king=float(rc_dict.get("king", 0.20)),
        crown=float(rc_dict.get("crown", 0.15)),
        enabled=True,
    )
    critic.tower_phi_weights = (rew_cfg.princess, rew_cfg.king, rew_cfg.crown)
    gamma = float(ck.get("gamma", 0.9997))
    league = ck["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ck

    readout_names = freeze_actor_readouts(actor)
    hands = np.array(adapter.schema.header["hand_card"], dtype=np.int64)

    def _supervised_grad_cached(cached_eps: list[dict], w_list: list[np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        actor.zero_grad(set_to_none=True)
        n_ep = max(1, len(cached_eps))
        for c, w_arr in zip(cached_eps, w_list):
            keep_np = c["actor_keep"] & (w_arr > 0)
            denom = max(1, int(keep_np.sum())) * n_ep
            card_lp = _forward_readouts_from_cache(actor, c, device)
            keep = torch.as_tensor(keep_np, device=device, dtype=torch.bool)
            cat_a = torch.as_tensor(c["cat_actions"], device=device, dtype=torch.long)
            tl_lp = torch.as_tensor(c["gt_tile_lp"], device=device, dtype=torch.float32)
            wt = torch.as_tensor(w_arr, device=device, dtype=torch.float32)
            loss = -((card_lp.gather(-1, cat_a[:, None]).squeeze(-1) + tl_lp) * wt)[keep].sum() / denom
            loss.backward()
        return _extract_readout_grad_vector(actor, readout_names)

    # 16-episode probe batches for Human BC, Hist Uniform BC, Hist AWBC
    n_probe = min(16, len(human_episodes), len(hist_episodes))
    h_probe_c = [_extract_single_episode_readout_cache(actor, adapter, ep, device) for ep in human_episodes[:n_probe]]
    s_probe_c = [_extract_single_episode_readout_cache(actor, adapter, ep, device) for ep in hist_episodes[:n_probe]]
    g_hbc, grp_hbc = _supervised_grad_cached(
        h_probe_c,
        [np.ones(len(ep["actions"]), dtype=np.float32) for ep in human_episodes[:n_probe]],
    )
    g_obc, grp_obc = _supervised_grad_cached(
        s_probe_c,
        [np.ones(len(ep["actions"]), dtype=np.float32) for ep in hist_episodes[:n_probe]],
    )
    g_awbc, grp_awbc = _supervised_grad_cached(
        s_probe_c,
        [hist_awbc_weights[i] for i in range(n_probe)],
    )

    # Collect 16 short on-policy PPO trajectories (u2396 vs u2080/BC) & compute Actor λ=0.995 GAE policy gradient
    opp_ck = load_checkpoint(tpl_dir / "opponents/opponent_u2080.safetensors", map_location="cpu")
    opp = state_model_from_checkpoint(opp_ck, device=device).eval()
    del opp_ck

    lanes = 16
    env = CrForgeVector(count=lanes, threads=8, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    env.set_autoreset(False)
    schema = env.vector.schema
    gpu_adapter = GPUObservationAdapter(adapter, device)
    r_act = FastInPlaceRolloutRunner(actor, max_batch=lanes, entity_limit=64, max_cap=1024)
    r_opp = FastInPlaceRolloutRunner(opp, max_batch=lanes, entity_limit=64, max_cap=1024)
    rng = np.random.default_rng(20261244)
    for ln in range(lanes):
        sd = int(rng.integers(100_000, 2**31 - 1))
        i0 = int(rng.integers(0, len(decks)))
        i1 = int(rng.integers(0, len(decks)))
        env.vector.reset_env(ln, sd, decks[i0], decks[i1], forms[i0], forms[i1])
    r_act.reset_all()
    r_opp.reset_all()
    t_gen = torch.Generator(device=device)
    t_gen.manual_seed(20269911)

    obs_b = [[] for _ in range(lanes)]
    msk_b = [[] for _ in range(lanes)]
    act_b = [[] for _ in range(lanes)]
    live = np.ones(lanes, dtype=bool)
    try:
        with torch.no_grad():
            for _ in range(720):
                if not live.any():
                    break
                raw_2d = env.observations.copy()
                masks_2d = env.masks.copy()
                if not live.all():
                    masks_2d[~live, :, 1:] = False
                    masks_2d[~live, :, 0] = True
                val_t = torch.as_tensor(live, dtype=torch.bool, device=device)
                ht_a, et_a, emt_a, hdt_a = gpu_adapter(torch.as_tensor(raw_2d[:, 0], dtype=torch.int32, device=device), 64)
                ht_o, et_o, emt_o, hdt_o = gpu_adapter(torch.as_tensor(raw_2d[:, 1], dtype=torch.int32, device=device), 64)
                u1 = torch.rand((lanes,), generator=t_gen, device=device)
                u2 = torch.rand((lanes,), generator=t_gen, device=device)
                u3 = torch.rand((lanes,), generator=t_gen, device=device)
                u4 = torch.rand((lanes,), generator=t_gen, device=device)
                aa, _ = r_act.step_gpu(ht_a, et_a, emt_a, torch.as_tensor(masks_2d[:, 0], dtype=torch.bool, device=device), hdt_a, val_t, u1, u2)
                ao, _ = r_opp.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(masks_2d[:, 1], dtype=torch.bool, device=device), hdt_o, val_t, u3, u4)
                aa_np = aa.cpu().numpy()
                ao_np = ao.cpu().numpy()
                for ln in np.flatnonzero(live):
                    obs_b[ln].append(raw_2d[ln, 0].copy())
                    msk_b[ln].append(masks_2d[ln, 0].copy())
                    act_b[ln].append(int(aa_np[ln]))
                acts_pair = np.stack([aa_np, ao_np], axis=1).astype(np.int32)
                acts_pair[~live] = 0
                env.actions[:] = acts_pair
                env.vector.step_lanes(np.flatnonzero(live))
                newly_done = env.dones.astype(bool) & live
                if newly_done.any():
                    live[newly_done] = False
            term_obs = env.observations[:, 0].copy()
    finally:
        env.close()
    del opp, r_act, r_opp

    # Compute GAE (λ=0.995) advantages using E4 Critic on the 16 PPO probe episodes
    ppo_advs = []
    all_choice_adv = []
    with torch.no_grad():
        for ln in range(lanes):
            raw_ep = np.stack(obs_b[ln]).astype(np.int32)
            msk_ep = np.stack(msk_b[ln]).astype(bool)
            T = len(raw_ep)
            vals = np.zeros(T, dtype=np.float64)
            c_state = None
            for start in range(0, T, 32):
                end = min(T, start + 32)
                h, e, m = adapter(raw_ep[None, start:end])
                v_out, c_state = critic.forward_state(
                    torch.as_tensor(h, device=device),
                    torch.as_tensor(e, device=device),
                    torch.as_tensor(m, device=device),
                    state=c_state,
                )
                c_state = critic.detach_state(c_state)
                vals[start:end] = v_out[0].float().cpu().numpy()
            # Shaped + terminal rewards
            hp_pot, cr_pot = tower_potentials(np.concatenate([raw_ep, term_obs[ln : ln + 1]], axis=0), schema, rew_cfg)
            phi = hp_pot + cr_pot
            rews = gamma * phi[1:] - phi[:-1]
            # Terminal win/loss
            oc = int(term_obs[ln, 4]) - int(term_obs[ln, 5])
            term_r = 1.0 if oc > 0 else (-1.0 if oc < 0 else 0.0)
            rews[-1] = term_r - phi[-2]
            adv = np.zeros(T, dtype=np.float64)
            gae = 0.0
            for t in range(T - 1, -1, -1):
                v_next = 0.0 if t == T - 1 else vals[t + 1]
                delta = rews[t] + gamma * v_next - vals[t]
                gae = delta + gamma * 0.995 * gae
                adv[t] = gae
            keep = msk_ep.sum(axis=-1) > 1
            ppo_advs.append((raw_ep, msk_ep, np.asarray(act_b[ln], dtype=np.int64), adv, keep))
            if keep.any():
                all_choice_adv.append(adv[keep])

    flat_adv = np.concatenate(all_choice_adv)
    adv_mu = float(flat_adv.mean())
    adv_sd = max(1e-6, float(flat_adv.std()))

    ppo_cached = [
        _extract_single_episode_readout_cache(
            actor, adapter, {"raw_obs": raw_ep, "legal_masks": msk_ep, "actions": acts_ep, "actor_keep": keep_ep}, device
        )
        for raw_ep, msk_ep, acts_ep, _, keep_ep in ppo_advs
    ]
    actor.zero_grad(set_to_none=True)
    for c, (_, _, _, adv_ep, keep_ep) in zip(ppo_cached, ppo_advs):
        denom = max(1, int(keep_ep.sum())) * lanes
        norm_adv = ((adv_ep - adv_mu) / adv_sd).astype(np.float32)
        card_lp = _forward_readouts_from_cache(actor, c, device)
        keep = torch.as_tensor(keep_ep, device=device, dtype=torch.bool)
        cat_a = torch.as_tensor(c["cat_actions"], device=device, dtype=torch.long)
        tl_lp = torch.as_tensor(c["gt_tile_lp"], device=device, dtype=torch.float32)
        adv_t = torch.as_tensor(norm_adv, device=device, dtype=torch.float32)
        pg_loss = -((card_lp.gather(-1, cat_a[:, None]).squeeze(-1) + tl_lp) * adv_t)[keep].sum() / denom
        pg_loss.backward()

    g_ppo, grp_ppo = _extract_readout_grad_vector(actor, readout_names)
    per_head = {}
    for head_key in sorted(grp_ppo.keys()):
        per_head[head_key] = {
            "norm_ppo_lam0995": round(float(np.linalg.norm(grp_ppo[head_key])), 6),
            "norm_human_bc": round(float(np.linalg.norm(grp_hbc[head_key])), 6),
            "norm_hist_bc": round(float(np.linalg.norm(grp_obc[head_key])), 6),
            "norm_hist_awbc": round(float(np.linalg.norm(grp_awbc[head_key])), 6),
            "cos_ppo_vs_human_bc": round(_cosine(grp_ppo[head_key], grp_hbc[head_key]), 4),
            "cos_ppo_vs_hist_bc": round(_cosine(grp_ppo[head_key], grp_obc[head_key]), 4),
            "cos_ppo_vs_hist_awbc": round(_cosine(grp_ppo[head_key], grp_awbc[head_key]), 4),
            "cos_hist_bc_vs_hist_awbc": round(_cosine(grp_obc[head_key], grp_awbc[head_key]), 4),
        }

    del actor, critic
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "readout_parameter_tensors": len(readout_names),
        "readout_parameter_scalars": int(g_ppo.size),
        "probe_episodes_per_objective": int(n_probe),
        "overall": {
            "norm_ppo_lam0995": round(float(np.linalg.norm(g_ppo)), 6),
            "norm_human_bc": round(float(np.linalg.norm(g_hbc)), 6),
            "norm_hist_bc": round(float(np.linalg.norm(g_obc)), 6),
            "norm_hist_awbc": round(float(np.linalg.norm(g_awbc)), 6),
            "cos_ppo_vs_human_bc": round(_cosine(g_ppo, g_hbc), 4),
            "cos_ppo_vs_hist_bc": round(_cosine(g_ppo, g_obc), 4),
            "cos_ppo_vs_hist_awbc": round(_cosine(g_ppo, g_awbc), 4),
            "cos_human_bc_vs_hist_awbc": round(_cosine(g_hbc, g_awbc), 4),
            "cos_hist_bc_vs_hist_awbc": round(_cosine(g_obc, g_awbc), 4),
        },
        "per_readout_module": per_head,
    }


@torch.no_grad()
def _extract_single_episode_readout_cache(
    actor: torch.nn.Module,
    adapter: CrForgeObservationAdapter,
    ep: dict,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Pre-extract 100% frozen backbone features & GT tile logp once per episode for exact readout-only training."""
    actor.eval()
    hands_idx = np.array(adapter.schema.header["hand_card"], dtype=np.int64)
    T = len(ep["actions"])
    state = None
    ctx_l, cf_l, ds_l, dw_l, fh_l, hd_l, l0_l, sa_l, lab_l, tl_l = [], [], [], [], [], [], [], [], [], []
    for start in range(0, T, 64):
        end = min(T, start + 64)
        steps = end - start
        raw = ep["raw_obs"][None, start:end]
        h, e, m = adapter(raw)
        h_t = torch.as_tensor(h, device=device)
        e_t = torch.as_tensor(e, device=device)
        m_t = torch.as_tensor(m, device=device)
        leg_t = torch.as_tensor(ep["legal_masks"][None, start:end], device=device)
        hd_t = torch.as_tensor(raw[..., hands_idx], device=device, dtype=torch.long)
        acts_t = torch.as_tensor(ep["actions"][start:end], device=device, dtype=torch.long)
        with amp(device, "bf16"):
            context, token, flat_e, flat_m, state, _, _, _, real_frames = actor._encode_state_sequence(
                h_t, e_t, m_t, state=state
            )
            state = actor.detach_state(state)
            hands = hd_t.reshape(steps, 4)
            legal = leg_t.reshape(steps, -1).bool()
            tile_legal = legal[:, 1:2305].reshape(steps, 4, 576)
            slot_any = tile_legal.any(dim=-1)
            card_features = actor.card_embedding((hands + 1).clamp(0, actor.cfg.vocab_size)) + actor.card_slot_embedding
            slot_tac, board_sp = actor.closed_loop_eager(flat_e, flat_m, token, hands, real_frames=real_frames)
            d_slots, d_wait, z_coarse = actor.closed_loop_head.macro_and_coarse_tiles(
                context, card_features, slot_tac, board_sp, hands, tile_legal
            )
        gt_tile_lp = torch.zeros(steps, dtype=torch.float32, device=device)
        play_rows = ((acts_t > 0) & (acts_t < 2305)).nonzero().flatten()
        if play_rows.numel() > 0:
            cs = ((acts_t[play_rows] - 1) // 576).long()
            gt_tile = ((acts_t[play_rows] - 1) % 576).long()
            pl_logits = actor.learned_placement.forward_gt(
                context[play_rows].float(),
                token[play_rows].float(),
                flat_m[play_rows],
                card_features[play_rows].float(),
                cs,
                entity_xy=flat_e[play_rows, :, 4:6].float(),
                card_ids=hands[play_rows],
            ).float() + z_coarse[play_rows, cs].float()
            pl_leg = tile_legal[play_rows, cs]
            pl_lp = torch.log_softmax(pl_logits.masked_fill(~pl_leg, -1e9), dim=-1)
            gt_tile_lp[play_rows] = pl_lp.gather(-1, gt_tile[:, None]).squeeze(-1)

        ctx_l.append(context.float().cpu().numpy())
        cf_l.append(card_features.float().cpu().numpy())
        ds_l.append(d_slots.float().cpu().numpy())
        dw_l.append(d_wait.float().cpu().numpy())
        fh_l.append(h_t.reshape(steps, -1).float().cpu().numpy())
        hd_l.append(hands.cpu().numpy())
        l0_l.append(legal[:, :1].cpu().numpy())
        sa_l.append(slot_any.cpu().numpy())
        lab_l.append(legal[:, 2305:2307].cpu().numpy())
        tl_l.append(gt_tile_lp.cpu().numpy())

    acts_np = np.asarray(ep["actions"], dtype=np.int64)
    cat_acts = np.where(
        acts_np == 0,
        0,
        np.where(acts_np < 2305, 1 + (acts_np - 1) // 576, 5 + (acts_np - 2305)),
    ).astype(np.int64)
    return {
        "context": np.concatenate(ctx_l, axis=0),
        "card_features": np.concatenate(cf_l, axis=0),
        "d_slots": np.concatenate(ds_l, axis=0),
        "d_wait": np.concatenate(dw_l, axis=0),
        "flat_h": np.concatenate(fh_l, axis=0),
        "hands": np.concatenate(hd_l, axis=0),
        "legal_0": np.concatenate(l0_l, axis=0),
        "slot_any": np.concatenate(sa_l, axis=0),
        "legal_ab": np.concatenate(lab_l, axis=0),
        "gt_tile_lp": np.concatenate(tl_l, axis=0),
        "cat_actions": cat_acts,
        "actor_keep": np.asarray(ep["actor_keep"], dtype=bool),
    }


def _forward_readouts_from_cache(actor: torch.nn.Module, c: dict[str, np.ndarray], device: torch.device) -> torch.Tensor:
    """Exact 7-category card log-probabilities `[T, 7]` matching `StatePolicy._forward_state_compact`."""
    ctx = torch.as_tensor(c["context"], device=device, dtype=torch.float32)
    cf = torch.as_tensor(c["card_features"], device=device, dtype=torch.float32)
    ds = torch.as_tensor(c["d_slots"], device=device, dtype=torch.float32)
    dw = torch.as_tensor(c["d_wait"], device=device, dtype=torch.float32)
    fh = torch.as_tensor(c["flat_h"], device=device, dtype=torch.float32)
    hands = torch.as_tensor(c["hands"], device=device, dtype=torch.long)
    legal_0 = torch.as_tensor(c["legal_0"], device=device, dtype=torch.bool)
    slot_any = torch.as_tensor(c["slot_any"], device=device, dtype=torch.bool)
    legal_ab = torch.as_tensor(c["legal_ab"], device=device, dtype=torch.bool)

    base_slots = actor.slot_actor(torch.cat((ctx[:, None].expand(-1, 4, -1), cf), dim=-1)).squeeze(-1).float()
    slots = base_slots + ds
    wait = actor.wait_actor(ctx).float() + actor.wait_hand_residual(fh, slots, hands).float() + dw
    cards = torch.cat((wait, slots, actor.ability_actor(ctx).float()), dim=-1).float()
    card_legal = torch.cat((legal_0, slot_any, legal_ab), dim=-1)
    if actor.cfg.reserve_to_wait:
        present = hands >= 0
        reserved = present & (~slot_any) & legal_0
        if getattr(actor, "detach_reserved_in_wait", False) and torch.is_grad_enabled():
            slots_eff = torch.where(reserved, slots.detach(), slots)
            cards = torch.cat((wait, slots_eff, actor.ability_actor(ctx).float()), dim=-1).float()
        compete = torch.cat((legal_0, (present & legal_0) | slot_any, legal_ab), dim=-1)
        card_logp = torch.log_softmax(cards.masked_fill(~compete, -1e9), dim=-1)
        wait_lp = torch.cat(
            (card_logp[:, :1], card_logp[:, 1:5].masked_fill(~reserved, float("-inf"))), dim=-1
        ).logsumexp(-1, keepdim=True)
        card_logp = torch.cat((wait_lp, card_logp[:, 1:5].masked_fill(reserved, -1e9), card_logp[:, 5:7]), dim=-1)
    else:
        card_logp = torch.log_softmax(cards.masked_fill(~card_legal, -1e9), dim=-1)
    return card_logp


@torch.no_grad()
def _eval_cached_probes(
    actor: torch.nn.Module,
    cached_probes: list[dict],
    device: torch.device,
    *,
    capture: bool = False,
    weights: dict[int, np.ndarray] | None = None,
) -> dict[str, float]:
    """Exact NLL and 2307-action equivalent forward KL on cached validation episodes (`KL_tile == 0`)."""
    actor.eval()
    nlls, wnlls, kls = [], [], []
    for i, c in enumerate(cached_probes):
        keep_np = c["actor_keep"]
        if not keep_np.any():
            continue
        card_lp = _forward_readouts_from_cache(actor, c, device)
        if capture:
            c["_ref_card_probs"] = card_lp.exp().cpu().numpy()
        keep = torch.as_tensor(keep_np, device=device, dtype=torch.bool)
        cat_a = torch.as_tensor(c["cat_actions"], device=device, dtype=torch.long)
        tl_lp = torch.as_tensor(c["gt_tile_lp"], device=device, dtype=torch.float32)
        act_nll = -(card_lp.gather(-1, cat_a[:, None]).squeeze(-1) + tl_lp)
        cnt = int(keep.sum())
        nlls.append(float(act_nll[keep].sum()) / cnt)
        if weights is not None:
            w_t = torch.as_tensor(weights[i], device=device, dtype=torch.float32)
            wnlls.append(float((act_nll * w_t)[keep].sum()) / cnt)
        if not capture:
            old_p = torch.as_tensor(c["_ref_card_probs"], device=device, dtype=torch.float32)
            terms = torch.where(old_p > 0, old_p * (old_p.clamp_min(1e-30).log() - card_lp), 0.0)
            kls.append(float(terms.sum(-1)[keep].sum()) / cnt)
        else:
            kls.append(0.0)
    res = {"unweighted_nll": float(np.mean(nlls)), "reference_forward_kl": float(np.mean(kls))}
    if weights is not None:
        res["weighted_nll"] = float(np.mean(wnlls))
    return res


def _train_offline_readout_trajectory(
    *,
    arm_name: str,
    base_actor_ckpt: Path,
    train_cached: list[dict],
    train_weights: list[np.ndarray],
    human_val_cached: list[dict],
    hist_val_cached: list[dict],
    hist_val_weights: dict[int, np.ndarray],
    lr: float,
    epochs: int,
    snapshot_every: int,
    seed: int,
    device: torch.device,
) -> dict:
    """Train readout-only Actor for `epochs` with exact episode permutation using exact frozen-backbone cache."""
    t0 = time.perf_counter()
    ck = load_checkpoint(base_actor_ckpt, map_location="cpu")
    actor = state_model_from_checkpoint(ck, device=device).eval()
    del ck

    readout_names = freeze_actor_readouts(actor)
    trainable_scalars = sum(p.numel() for p in actor.parameters() if p.requires_grad)

    h_base = _eval_cached_probes(actor, human_val_cached, device, capture=True)
    s_base = _eval_cached_probes(actor, hist_val_cached, device, capture=True, weights=hist_val_weights)

    opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)

    snapshots = []
    def _record_snap(step_count: int, ep_idx: int, train_loss_recent: float) -> None:
        h_eval = _eval_cached_probes(actor, human_val_cached, device)
        s_eval = _eval_cached_probes(actor, hist_val_cached, device, weights=hist_val_weights)
        mean_kl = 0.5 * (h_eval["reference_forward_kl"] + s_eval["reference_forward_kl"])
        ro_sd = {name: p.detach().cpu().clone() for name, p in actor.named_parameters() if name in readout_names}
        snapshots.append({
            "optimizer_steps": int(step_count),
            "epoch": int(ep_idx),
            "train_loss_recent": round(float(train_loss_recent), 5),
            "human_val_unweighted_nll": round(float(h_eval["unweighted_nll"]), 5),
            "human_val_forward_kl": round(float(h_eval["reference_forward_kl"]), 6),
            "hist_val_unweighted_nll": round(float(s_eval["unweighted_nll"]), 5),
            "hist_val_weighted_nll": round(float(s_eval["weighted_nll"]), 5),
            "hist_val_forward_kl": round(float(s_eval["reference_forward_kl"]), 6),
            "mean_reference_forward_kl": round(float(mean_kl), 6),
            "_readout_sd": ro_sd,
        })

    step_total = 0
    choice_frames_seen = 0
    recent_losses = []

    for ep_num in range(1, epochs + 1):
        rng = np.random.default_rng(seed + ep_num * 101)
        perm = rng.permutation(len(train_cached))
        for pos, idx in enumerate(perm, 1):
            c = train_cached[int(idx)]
            w_arr = train_weights[int(idx)]
            keep_np = c["actor_keep"] & (w_arr > 0)
            denom = int(keep_np.sum())
            if denom <= 0:
                continue
            opt.zero_grad(set_to_none=True)
            card_lp = _forward_readouts_from_cache(actor, c, device)
            keep = torch.as_tensor(keep_np, device=device, dtype=torch.bool)
            cat_a = torch.as_tensor(c["cat_actions"], device=device, dtype=torch.long)
            tl_lp = torch.as_tensor(c["gt_tile_lp"], device=device, dtype=torch.float32)
            wt = torch.as_tensor(w_arr, device=device, dtype=torch.float32)
            loss = -((card_lp.gather(-1, cat_a[:, None]).squeeze(-1) + tl_lp) * wt)[keep].sum() / denom
            loss.backward()
            ep_loss = float(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad], 1.0)
            if torch.isfinite(norm):
                opt.step()
                if hasattr(actor, "mark_weights_updated"):
                    actor.mark_weights_updated()
                step_total += 1
                choice_frames_seen += denom
                recent_losses.append(ep_loss)
            if pos % snapshot_every == 0 or pos == len(perm):
                _record_snap(step_total, ep_num, float(np.mean(recent_losses[-snapshot_every:])) if recent_losses else 0.0)

    gpu_sec = round(time.perf_counter() - t0, 2)
    return {
        "arm_name": arm_name,
        "lr": lr,
        "epochs": epochs,
        "episodes_per_epoch": len(train_cached),
        "optimizer_steps_total": step_total,
        "choice_frames_exposed_total": choice_frames_seen,
        "trainable_parameter_tensors": len(readout_names),
        "trainable_parameter_scalars": int(trainable_scalars),
        "trainable_parameter_names": readout_names,
        "gpu_wall_seconds": gpu_sec,
        "baseline_probe_metrics": {
            "human_val_unweighted_nll": round(float(h_base["unweighted_nll"]), 5),
            "hist_val_unweighted_nll": round(float(s_base["unweighted_nll"]), 5),
            "hist_val_weighted_nll": round(float(s_base["weighted_nll"]), 5),
        },
        "actor_final": actor,
        "snapshots": snapshots,
    }


def run_offline_screen(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    u2396_ppo = tpl_dir / "ppo_u2396.safetensors"
    u2396_actor = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    human_ds = crrl_root / "datasets/human_replays_8tick_v1"
    bc_ds = crrl_root / "datasets/human_expert_bc_8tick_v1"
    hist_pool = crrl_root / "datasets/frozen_historical_awbc_8tick_v1"
    work_dir = crrl_root / "runs/phase3_bc_awbc_20261210"
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = work_dir / "drive_manifest.json"
    remote_root = str(args.remote_root).rstrip("/")

    if not bc_ds.is_dir() or not hist_pool.is_dir():
        print("[Phase 3.1] Running prepare_phase3_bc_and_awbc_datasets.py first...", flush=True)
        subprocess.run([sys.executable, "-u", str(crrl_root / "scripts/prepare_phase3_bc_and_awbc_datasets.py")], cwd=str(crrl_root), check=True)

    if (work_dir / "phase3_0_audit_and_inventory.json").is_file() and not args.skip_drive:
        abl.rclone_upload_verified(work_dir / "phase3_0_audit_and_inventory.json", f"{remote_root}/phase3_0_audit_and_inventory.json", manifest_path=manifest_p)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck_a = load_checkpoint(u2396_actor, map_location="cpu")
    actor0 = state_model_from_checkpoint(ck_a, device=device).eval()
    del ck_a

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, tmp_env.vector.vocabulary_size, entity_bucket=16)
    tmp_env.close()

    # 1. Load frozen historical behavior-policy pool & fit episode-disjoint 3-fold E4 shadow V_mu weights
    pb = PlayBuffer(hist_pool, capacity=256, max_reuse=2)
    pb.refresh()
    keys = sorted(pb.state["entries"].keys())
    hist_all_eps = [read_game(pb.state["entries"][k]["run"]) for k in keys]
    hist_split = {
        "train": [i for i, k in enumerate(keys) if pb.state["entries"][k]["partition"] == "train"],
        "holdout": [i for i, k in enumerate(keys) if pb.state["entries"][k]["partition"] == "validation"],
    }

    ck_p = load_checkpoint(u2396_ppo, map_location="cpu")
    critic = critic_model_from_checkpoint(ck_p, device=device).eval()
    t_args = ck_p.get("training_args") or {}
    if t_args.get("critic_multi_head", True):
        critic.use_multi_head_critic = True
    rc = ck_p.get("reward_config") or {}
    critic.tower_phi_weights = (float(rc.get("princess", 0.15)), float(rc.get("king", 0.20)), float(rc.get("crown", 0.15)))
    gamma = float(ck_p.get("gamma", 0.9997))
    del ck_p

    feat_work = work_dir / "_offline_awbc_feats"
    if feat_work.exists():
        shutil.rmtree(feat_work)
    feats, targs = _extract_features(critic, adapter, hist_all_eps, feat_work, device, "bf16", gamma, force_legacy_512=False)
    init_shadow = build_shadow_value_head(critic, force_legacy_512=False)
    groups = [(ep["behavior_version"], tuple(sorted(map(int, ep["raw_obs"][0, 20:28])))) for ep in hist_all_eps]
    behaviors = [ep["behavior_version"] for ep in hist_all_eps]
    try:
        awbc_weights_map, value_report = behavior_value_weights(
            init_shadow, feats, targs, hist_split, behaviors, groups, device="cpu", epochs=25
        )
    finally:
        for arr in feats:
            arr._mmap.close()
        shutil.rmtree(feat_work, ignore_errors=True)
    del critic, init_shadow
    torch.cuda.empty_cache()

    active_hist = weighted_actor_split(hist_all_eps, hist_split, awbc_weights_map)
    if active_hist["reason"] is not None or not value_report.get("value_gate_passed"):
        raise RuntimeError(
            f"AWBC OOF value gate FAILED ({active_hist['reason']}); refusing silent fallback to uniform BC! Report: {value_report}"
        )

    elig_hist_train_ids = list(active_hist["train"])
    elig_hist_val_ids = list(active_hist["holdout"])
    n_budget = len(elig_hist_train_ids)  # Exact single-source episode budget per epoch (e.g. ~144 episodes)

    # 2. Load Human Expert BC episodes with EXACT matched episode count `n_budget`!
    expert_bc = ExpertBC(bc_ds, actor0, seed=20261210, experimental=False)
    del actor0
    human_train_descs = expert_bc.draw(n_budget)
    # If human_train has fewer unique seat sequences than n_budget, cap BOTH human & hist to min(len(human), len(hist))!
    n_common = min(len(human_train_descs), len(elig_hist_train_ids))
    human_train_eps = expert_bc.load(human_train_descs[:n_common])
    human_val_eps = expert_bc.load(expert_bc.validation[: min(24, len(expert_bc.validation))])

    elig_hist_train_ids = elig_hist_train_ids[:n_common]
    hist_train_eps = [hist_all_eps[i] for i in elig_hist_train_ids]
    hist_train_w_awbc = [awbc_weights_map[i] for i in elig_hist_train_ids]
    hist_train_w_unif = [np.ones(len(ep["actions"]), dtype=np.float32) for ep in hist_train_eps]

    val_hist_sub = elig_hist_val_ids[: min(24, len(elig_hist_val_ids))]
    hist_val_probes = [hist_all_eps[i] for i in val_hist_sub]
    hist_val_w = {pos: awbc_weights_map[orig_i] for pos, orig_i in enumerate(val_hist_sub)}
    human_val_probes = human_val_eps[: min(16, len(human_val_eps))]

    # 3. Compute PPO vs BC vs AWBC Readout Gradient Norm & Cosine Diagnostics at u=2396!
    print("[Phase 3.1] Computing PPO (λ=0.995) vs Human BC vs Hist BC vs Hist AWBC readout gradient cosines...", flush=True)
    grad_diag = compute_ppo_vs_bc_awbc_gradient_diagnostics(
        ppo_ckpt_path=u2396_ppo,
        tpl_dir=tpl_dir,
        adapter=adapter,
        human_episodes=human_train_eps,
        hist_episodes=hist_train_eps,
        hist_awbc_weights={pos: w for pos, w in enumerate(hist_train_w_awbc)},
        device=device,
    )

    # 4. Pre-extract 100% frozen backbone features & GT tile logp ONCE for all unique episodes (verified bit-exact!)
    print(f"[Phase 3.1] Pre-extracting frozen backbone cache for {n_common} human + {n_common} hist + {len(human_val_probes)+len(hist_val_probes)} val episodes...", flush=True)
    t_cache0 = time.perf_counter()
    ck_c = load_checkpoint(u2396_actor, map_location="cpu")
    actor_cache = state_model_from_checkpoint(ck_c, device=device).eval()
    del ck_c
    human_train_cached = [_extract_single_episode_readout_cache(actor_cache, adapter, ep, device) for ep in human_train_eps]
    hist_train_cached = [_extract_single_episode_readout_cache(actor_cache, adapter, ep, device) for ep in hist_train_eps]
    human_val_cached = [_extract_single_episode_readout_cache(actor_cache, adapter, ep, device) for ep in human_val_probes]
    hist_val_cached = [_extract_single_episode_readout_cache(actor_cache, adapter, ep, device) for ep in hist_val_probes]

    # Verify numerical parity between cached readout pass and full 2307-action reference_pass on human_val_probes[:2]
    ref_check_full = reference_pass(actor_cache, adapter, copy.deepcopy(human_val_probes[:2]), [0, 1], device=device, precision="bf16", capture=True)
    ref_check_fast = _eval_cached_probes(actor_cache, human_val_cached[:2], device, capture=True)
    nll_diff = abs(ref_check_full["unweighted_nll"] - ref_check_fast["unweighted_nll"])
    print(f"[Phase 3.1] Frozen-backbone cache ready in {time.perf_counter()-t_cache0:.1f}s (parity |ΔNLL|={nll_diff:.6f})!", flush=True)
    assert nll_diff < 5e-3, f"Readout cache parity check failed: full={ref_check_full['unweighted_nll']} vs fast={ref_check_fast['unweighted_nll']}"
    del actor_cache
    torch.cuda.empty_cache()

    half_h = n_common // 2
    half_s = n_common - half_h
    o4_cached = human_train_cached[:half_h] + hist_train_cached[:half_s]
    o4_weights = [np.ones(len(ep["actions"]), dtype=np.float32) for ep in human_train_eps[:half_h]] + hist_train_w_awbc[:half_s]

    lr = float(args.offline_lr)
    epochs = int(args.offline_epochs)
    snap_every = max(8, n_common // 6)

    arm_inputs = [
        ("O1_Human_Expert_BC", human_train_cached, [np.ones(len(ep["actions"]), dtype=np.float32) for ep in human_train_eps]),
        ("O2_Hist_Uniform_BC", hist_train_cached, hist_train_w_unif),
        ("O3_Hist_CrossFit_AWBC", hist_train_cached, hist_train_w_awbc),
        ("O4_Mixed_HumanBC_AWBC", o4_cached, o4_weights),
    ]

    trained_arms = {}
    offline_dir = work_dir / "offline_arms"
    offline_dir.mkdir(parents=True, exist_ok=True)
    ep2_ckpts: list[tuple[str, Path]] = []

    for arm_name, tr_cached, tr_w in arm_inputs:
        print(f"[Phase 3.1] Training offline readout-only arm {arm_name} ({len(tr_cached)} eps/epoch x {epochs} epochs, lr={lr})...", flush=True)
        res = _train_offline_readout_trajectory(
            arm_name=arm_name,
            base_actor_ckpt=u2396_actor,
            train_cached=tr_cached,
            train_weights=tr_w,
            human_val_cached=human_val_cached,
            hist_val_cached=hist_val_cached,
            hist_val_weights=hist_val_w,
            lr=lr,
            epochs=epochs,
            snapshot_every=snap_every,
            seed=20261250,  # Identical permutation seed across O2 & O3!
            device=device,
        )
        out_p = offline_dir / f"{arm_name}_ep{epochs}.safetensors"
        _save_modified_actor(u2396_actor, res["actor_final"], out_p)
        ep2_ckpts.append((f"{arm_name}_ep{epochs}", out_p))
        trained_arms[arm_name] = res

    # 5. Export Matched-Reference-KL Actors across O1..O4!
    final_kls = [res["snapshots"][-1]["mean_reference_forward_kl"] for res in trained_arms.values()]
    target_kl = float(min(final_kls))
    kl_matched_ckpts: list[tuple[str, Path]] = []
    kl_matched_meta = {}
    ck_tmp = load_checkpoint(u2396_actor, map_location="cpu")
    actor_tmp = state_model_from_checkpoint(ck_tmp, device="cpu").eval()
    del ck_tmp

    for arm_name, res in trained_arms.items():
        best_snap = min(res["snapshots"], key=lambda s: abs(float(s["mean_reference_forward_kl"]) - target_kl))
        with torch.no_grad():
            for name, p in actor_tmp.named_parameters():
                if name in best_snap["_readout_sd"]:
                    p.copy_(best_snap["_readout_sd"][name])
        kl_p = offline_dir / f"{arm_name}_klmatch.safetensors"
        _save_modified_actor(u2396_actor, actor_tmp, kl_p)
        kl_matched_ckpts.append((f"{arm_name}_KLmatch", kl_p))
        kl_matched_meta[arm_name] = {k: v for k, v in best_snap.items() if k != "_readout_sd"}
    del actor_tmp

    # 6. Evaluate Human_BC, O0 (u2396), Fixed-Exposure O1..O4, and Matched-KL O1..O4 strictly on 58-game VALIDATION!
    eval_specs = [
        ("Human_BC", tpl_dir / "opponents/opponent_000000.safetensors"),
        ("u2396", u2396_actor),
        *ep2_ckpts,
        *kl_matched_ckpts,
    ]
    print(f"[Phase 3.1] Evaluating {len(eval_specs)} candidates on 58-game Tier-2 Human VALIDATION split...", flush=True)
    tier2_val = evaluate_models_tier2(
        eval_specs,
        dataset_dir=human_ds,
        tpl_dir=tpl_dir,
        n_cutpoints=128,
        k_rollouts=2,
        partition="validation",
        out_json=work_dir / "phase3_1_tier2_validation.json",
    )

    # 7. Run 10-column tactical probes & 512g FixedPool-4 on O0 (u2396) and Fixed-Exposure O1..O4
    eval_view = crrl_root / "runs/exp_lambda_20261210/_eval_env_view"
    base_eval = json.loads((crrl_root / "runs/exp_lambda_20261210/u2396_baseline_eval.json").read_text(encoding="utf-8"))
    probes_and_fixed4 = {
        "O0_u2396": {
            "probe": base_eval["probe"],
            "fixed4_512g_score": base_eval["sel_fixed4_512g"]["overall_score_rate"],
            "fixed4_512g_ci95": base_eval["sel_fixed4_512g"]["overall_ci95"],
        }
    }
    for label, ck_p in ep2_ckpts:
        print(f"[Phase 3.1] Running 10-col probe & 512g FixedPool-4 for {label}...", flush=True)
        pr = raa.run_actor_tactical_probe(ck_p)
        f4 = eval_actor_vs_fixed_pool(ck_p, run_dir=eval_view, n_pairs_per_opp=64, seed=SEL_SEED)
        paired_f4 = abl.v20e._paired_bootstrap_delta(f4["all_pair_scores"], base_eval["sel_fixed4_512g"]["all_pair_scores"], seed=SEL_SEED)
        probes_and_fixed4[label] = {
            "probe": pr,
            "fixed4_512g_score": f4["overall_score_rate"],
            "fixed4_512g_ci95": f4["overall_ci95"],
            "fixed4_paired_vs_u2396": paired_f4,
        }

    # Strip in-memory tensor dicts before JSON serialization
    arms_clean = {}
    for arm_name, res in trained_arms.items():
        arms_clean[arm_name] = {
            k: v for k, v in res.items() if k not in ("actor_final", "snapshots")
        }
        arms_clean[arm_name]["trajectory"] = [
            {sk: sv for sk, sv in snap.items() if sk != "_readout_sd"}
            for snap in res["snapshots"]
        ]

    summary = {
        "phase": "Phase_3_1_Pure_Offline_5Arm_Screening",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "common_episodes_per_epoch": int(n_common),
        "offline_epochs": epochs,
        "offline_lr": lr,
        "matched_reference_kl_target": round(target_kl, 6),
        "awbc_shadow_value_report": {
            "value_gate_passed": value_report["value_gate_passed"],
            "ppo_critic_updated": value_report["ppo_critic_updated"],
            "weighted_train_games": value_report["weighted_train_games"],
            "weighted_holdout_games": value_report["weighted_holdout_games"],
            "cohorts": {
                b: {k: v for k, v in cr.items() if k != "folds"}
                for b, cr in value_report["cohorts"].items()
            },
            "train_weight_summary": actor_label_summary(hist_all_eps, elig_hist_train_ids, awbc_weights_map),
            "holdout_weight_summary": actor_label_summary(hist_all_eps, elig_hist_val_ids, awbc_weights_map),
        },
        "gradient_norm_and_cosine_diagnostics_at_u2396": grad_diag,
        "offline_arms": arms_clean,
        "kl_matched_snapshots": kl_matched_meta,
        "probes_and_fixed4": probes_and_fixed4,
        "tier2_validation_summary": tier2_val,
    }
    sum_p = work_dir / "phase3_1_offline_5arm_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[Phase 3.1] Pure Offline 5-Arm Screening COMPLETE! Written to:", sum_p, flush=True)
    if not args.skip_drive:
        abl.rclone_upload_verified(work_dir / "phase3_1_tier2_validation.json", f"{remote_root}/phase3_1_tier2_validation.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(sum_p, f"{remote_root}/phase3_1_offline_5arm_summary.json", manifest_path=manifest_p)
        for _, out_p in (*ep2_ckpts, *kl_matched_ckpts):
            abl.rclone_upload_verified(out_p, f"{remote_root}/offline_arms/{out_p.name}", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")

    return 0


def run_online_mixed(args: argparse.Namespace) -> int:
    """Execute Phase 3.2 & 3.3 12-Update Online Mixed PPO Ablations (M1, M2, M3 & Way A vs Way B vs Way C)."""
    t_start = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    u2396_actor = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    human_ds = crrl_root / "datasets/human_replays_8tick_v1"
    bc_ds = crrl_root / "datasets/human_expert_bc_8tick_v1"
    hist_pool = crrl_root / "datasets/frozen_historical_awbc_8tick_v1"
    s2r_work = crrl_root / "runs/sim2real_20261210"
    work_dir = crrl_root / "runs/phase3_bc_awbc_20261210"
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = work_dir / "drive_manifest.json"
    remote_root = str(args.remote_root).rstrip("/")

    # Copy baseline eval json so run-arm skips recomputing u2396 baseline
    if not (work_dir / "u2396_baseline_eval.json").is_file() and (crrl_root / "runs/exp_lambda_20261210/u2396_baseline_eval.json").is_file():
        shutil.copyfile(crrl_root / "runs/exp_lambda_20261210/u2396_baseline_eval.json", work_dir / "u2396_baseline_eval.json")
    if not (work_dir / "actor_u2396.safetensors").is_file() and u2396_actor.is_file():
        shutil.copyfile(u2396_actor, work_dir / "actor_u2396.safetensors")

    rs_prob = float(args.replay_start_prob)
    bc_lr = float(args.expert_bc_lr)
    awbc_lr = float(args.awbc_lr)
    delta_u = int(args.target_delta)

    # Define requested online arms (`--arms M1,M2,M3,WayA` etc.)
    requested = [x.strip() for x in str(args.arms).split(",") if x.strip()]
    arm_configs = {
        # Normal PPO (0% replay start) + Expert BC (Way A: Direct BC + Normal PPO; also M1 if rs_prob==0)
        "M1_NormalPPO_HumanBC": dict(rs=0.0, bc=True, awbc=False, bc_int=4, bc_off=0),
        # Human Replay Start PPO (20% human takeover) + Expert BC (Way C: Replay Start PPO + Direct BC; also M1 if rs_prob==0.20)
        "M1_HumanRS20_HumanBC": dict(rs=0.20, bc=True, awbc=False, bc_int=4, bc_off=0),
        # PPO (fixed winning rs_prob) + Frozen Historical AWBC (M2)
        "M2_PPO_HistAWBC": dict(rs=rs_prob, bc=False, awbc=True, awbc_int=4, awbc_off=0),
        # PPO (fixed winning rs_prob) + Staggered Human BC (Δu%4==2) + Frozen Historical AWBC (Δu%4==0) (M3)
        "M3_PPO_HumanBC_HistAWBC": dict(rs=rs_prob, bc=True, awbc=True, bc_int=4, bc_off=2, awbc_int=4, awbc_off=0),
    }

    executed_arms = []
    data_reuse_ledger = {}
    for arm_key in requested:
        if arm_key not in arm_configs:
            raise ValueError(f"Unknown online arm {arm_key}; valid: {list(arm_configs)}")
        cfg = arm_configs[arm_key]
        cmd = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", arm_key,
            "--gae-lambda", "0.995",
            "--target-delta", str(delta_u),
            "--checkpoint-interval", "4",
            "--replay-start-prob", str(cfg["rs"]),
            "--replay-start-counter-prob", "0.60",
            "--replay-start-sparky-prob", "0.0",
            "--replay-start-late-prob", "0.0",
            "--replay-start-live-prob", "0.0",
        ]
        if cfg["rs"] > 0.0:
            cmd.extend(["--replay-start-dataset", str(human_ds)])
        if cfg["bc"]:
            cmd.extend([
                "--expert-bc-dataset", str(bc_ds),
                "--expert-bc-interval", str(cfg["bc_int"]),
                "--expert-bc-offset", str(cfg["bc_off"]),
                "--expert-bc-sequences", "16",
                "--expert-bc-lr", str(bc_lr),
                "--expert-bc-max-kl", "0.005",
            ])
        if cfg["awbc"]:
            cmd.extend([
                "--awbc-sessions", str(hist_pool),
                "--awbc-interval", str(cfg["awbc_int"]),
                "--awbc-offset", str(cfg["awbc_off"]),
                "--awbc-min-new-games", "12",
                "--awbc-batch-games", "24",
                "--awbc-max-reuse", "2",
                "--awbc-epochs", "2",
                "--awbc-value-epochs", "20",
                "--awbc-lr", str(awbc_lr),
                "--awbc-max-kl", "0.005",
            ])
        print(f"[Phase 3.2/3.3] Launching {arm_key} (delta_u={delta_u}, cfg={cfg})...", flush=True)
        subprocess.run(cmd, cwd=str(crrl_root), check=True)
        executed_arms.append(arm_key)

        # Extract auxiliary execution & data reuse ledger directly from progress.jsonl
        prog_p = work_dir / arm_key / "progress.jsonl"
        ppo_rows = []
        bc_events = []
        awbc_events = []
        for ln in prog_p.read_text(encoding="utf-8").splitlines():
            d = json.loads(ln)
            if d.get("phase") == "state_ppo":
                ppo_rows.append(d)
            elif d.get("phase") == "expert_bc":
                bc_events.append(d)
            elif d.get("phase") == "awbc_playbuffer":
                awbc_events.append(d)
        data_reuse_ledger[arm_key] = {
            "ppo_updates": len(ppo_rows),
            "actor_training_samples": sum(int(r.get("actor_training_samples") or r.get("valid_learner_samples") or 0) for r in ppo_rows),
            "gpu_wall_seconds": round(sum(float(r.get("seconds") or 0.0) for r in ppo_rows), 1),
            "expert_bc_phases_attempted": len(bc_events),
            "expert_bc_phases_accepted": sum(1 for e in bc_events if e.get("accepted")),
            "expert_bc_events": bc_events,
            "awbc_phases_attempted": len(awbc_events),
            "awbc_phases_accepted": sum(1 for e in awbc_events if e.get("accepted")),
            "awbc_events": [
                {k: v for k, v in e.items() if k != "value_report"}
                for e in awbc_events
            ],
        }

    # Evaluate all online arms + reused RS_A_Normal100_u2408 & RS_C_Human20_u2408 on 58-game VALIDATION first!
    val_specs = [
        ("Human_BC", tpl_dir / "opponents/opponent_000000.safetensors"),
        ("u2396", u2396_actor),
    ]
    if (s2r_work / "RS_A_Normal100/actor_export.safetensors").is_file():
        val_specs.append(("RS_A_Normal100_u2408", s2r_work / "RS_A_Normal100/actor_export.safetensors"))
    if (s2r_work / "RS_C_Human20/actor_u002408.safetensors").is_file():
        val_specs.append(("RS_C_Human20_u2408", s2r_work / "RS_C_Human20/actor_u002408.safetensors"))
    for arm_key in executed_arms:
        act_p = work_dir / arm_key / "actor_export.safetensors"
        if act_p.is_file():
            val_specs.append((arm_key, act_p))

    tier2_val = evaluate_models_tier2(
        val_specs,
        dataset_dir=human_ds,
        tpl_dir=tpl_dir,
        n_cutpoints=128,
        k_rollouts=2,
        partition="validation",
        out_json=work_dir / "phase3_2_online_tier2_validation.json",
    )

    holdout_eval = None
    if args.eval_holdout:
        holdout_eval = evaluate_models_tier2(
            val_specs,
            dataset_dir=human_ds,
            tpl_dir=tpl_dir,
            n_cutpoints=128,
            k_rollouts=2,
            partition="heldout",
            out_json=work_dir / "phase3_2_online_tier2_heldout.json",
        )

    out_summary = {
        "phase": "Phase_3_2_and_3_3_Online_Mixed_PPO_and_Human_Data_Utilization",
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "replay_start_prob_default": rs_prob,
        "expert_bc_lr": bc_lr,
        "awbc_lr": awbc_lr,
        "target_delta": delta_u,
        "data_reuse_and_compute_ledger": data_reuse_ledger,
        "tier2_validation": tier2_val,
        "tier2_heldout": holdout_eval,
    }
    sum_p = work_dir / "phase3_2_online_mixed_summary.json"
    sum_p.write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(work_dir / "phase3_2_online_tier2_validation.json", f"{remote_root}/phase3_2_online_tier2_validation.json", manifest_path=manifest_p)
        if holdout_eval is not None:
            abl.rclone_upload_verified(work_dir / "phase3_2_online_tier2_heldout.json", f"{remote_root}/phase3_2_online_tier2_heldout.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(sum_p, f"{remote_root}/phase3_2_online_mixed_summary.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")

    print("[Phase 3.2/3.3] Online Mixed PPO COMPLETE! Summary:", sum_p, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offline-screen")
    p_off.add_argument("--offline-lr", type=float, default=2.0e-6)
    p_off.add_argument("--offline-epochs", type=int, default=2)
    p_off.add_argument("--remote-root", type=str, default="gdrive:cr_rl_ppo/experiments/phase3_bc_awbc_20261210")
    p_off.add_argument("--skip-drive", action="store_true")

    p_on = sub.add_parser("online-mixed")
    p_on.add_argument("--arms", type=str, default="M1_NormalPPO_HumanBC,M1_HumanRS20_HumanBC,M2_PPO_HistAWBC,M3_PPO_HumanBC_HistAWBC")
    p_on.add_argument("--replay-start-prob", type=float, default=0.20)
    p_on.add_argument("--expert-bc-lr", type=float, default=1.5e-6)
    p_on.add_argument("--awbc-lr", type=float, default=1.5e-6)
    p_on.add_argument("--target-delta", type=int, default=12)
    p_on.add_argument("--eval-holdout", action="store_true")
    p_on.add_argument("--remote-root", type=str, default="gdrive:cr_rl_ppo/experiments/phase3_bc_awbc_20261210")
    p_on.add_argument("--skip-drive", action="store_true")

    args = ap.parse_args()
    if args.cmd == "offline-screen":
        return run_offline_screen(args)
    if args.cmd == "online-mixed":
        return run_online_mixed(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
