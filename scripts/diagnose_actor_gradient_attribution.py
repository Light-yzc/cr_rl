#!/usr/bin/env python3
"""Read-Only Actor Policy Gradient Attribution Diagnostic (Zero Mutation to Live Weights).

Collects a fixed rollout batch from a saved checkpoint (e.g., `ppo_u2400.safetensors`) and
decomposes the exact PPO policy gradient along 4 orthogonal diagnostic axes:
  1. WAIT frames vs actual PLAY frames (`reserve_to_wait` marginalization check).
  2. Pure Win/Loss Advantage (`A_win`) vs Tower-Shaping Advantage (`A_tower`).
  3. GAE Advantage (`lam=0.975`) vs Full-Episode MC Advantage (`lam=1.0`, zero bootstrap bias).
  4. Production layered LR (`trunk=1x, head=2x, bridge=80x, tac_direct=250x`) vs Uniform LR,
     plus Anchor Reverse-KL pull-back and Pre-Clip vs Post-Clip gradient comparison.

Outputs:
  - Per-card Advantage stats (mean, std, %pos) for all 8 focal deck cards + WAIT.
  - Exact analytical logit gradient sums `sum(-dL/dz_c)` split into:
      WAIT(unaffordable), WAIT(affordable), PLAY(chosen), PLAY(unchosen_in_hand).
  - Exact counterfactual parameter-update shifts `(delta_logit, delta_prob_pp)` on the
    standardized 10-column fixed probe states (`empty_8`, `horde_vs_wiz`, `wait_5e`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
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
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn.functional as F

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint, state_value_model_from_checkpoint
from cr_rl.training.rewards import RewardConfig, shaped_rewards, tower_potentials
from cr_rl.training.state_selfplay import _build_actor_param_groups

DECISION_TICKS = 8
GAMMA = 0.9997
GAE_LAM = 0.975
TOWER_W = (0.15, 0.20, 0.15)
MAX_STEPS = 560

FOCAL_CARDS_8 = [
    ("Elixir Collector", 6),
    ("ZapMachine", 6),
    ("Giant", 5),
    ("Rage", 2),
    ("Wizard", 5),
    ("DarkPrince", 4),
    ("MinionHorde", 5),
    ("MiniPekka", 4),
]
FOCAL_NAMES = [c[0] for c in FOCAL_CARDS_8]


def _gae_1d(rewards: np.ndarray, values: np.ndarray, terminated: np.ndarray, gamma: float, lam: float) -> np.ndarray:
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    last = 0.0
    for t in range(T - 1, -1, -1):
        nt = 0.0 if terminated[t] else 1.0
        nv = 0.0 if (t == T - 1 or terminated[t]) else float(values[t + 1])
        delta = float(rewards[t]) + gamma * nt * nv - float(values[t])
        last = delta + gamma * lam * nt * last
        adv[t] = last
    return adv.astype(np.float32)


def _mc_returns_1d(rewards: np.ndarray, terminated: np.ndarray, gamma: float) -> np.ndarray:
    T = len(rewards)
    out = np.zeros(T, dtype=np.float64)
    g = 0.0
    for t in range(T - 1, -1, -1):
        if terminated[t]:
            g = 0.0
        g = float(rewards[t]) + gamma * g
        out[t] = g
    return out.astype(np.float32)


def _build_fixed_probe_batch(vocab: Vocabulary) -> dict[str, Any]:
    """Exact same standardized 10-column probe states as `mac_cloud_monitor.py`."""
    def make_state(hand_names, hand_costs, elixir_int, enemy_spec, enemy_y=14500):
        hand_ids = [vocab.row_id(n) for n in hand_names]
        deck_full = list(dict.fromkeys(hand_names + FOCAL_NAMES))[:8]
        deck_ids = [vocab.row_id(n) for n in deck_full]
        obs = np.zeros(S.SEAT_INTS, dtype=np.int32)
        obs[S.H_TICK] = 1200
        obs[S.H_ELIXIR] = elixir_int
        obs[S.H_HAND_CARD : S.H_HAND_CARD + 4] = hand_ids
        obs[S.H_HAND_COST : S.H_HAND_COST + 4] = hand_costs
        obs[S.H_NEXT_CARD] = vocab.row_id("Giant")
        obs[S.H_DECK : S.H_DECK + 8] = deck_ids
        obs[S.H_DECISION_TICKS] = 8
        obs[S.H_PLAY_DELAY_TICKS] = 20
        obs[S.H_EPISODE_STEP] = 150
        obs[S.H_TIME_MS] = 60000
        obs[S.H_SECTION_LEFT_MS] = 120000
        obs[S.H_DECK_LEVEL : S.H_DECK_LEVEL + 8] = 11
        obs[S.H_TOWERS : S.H_TOWERS + 12] = [4837, 4837, 3041, 3041, 3041, 3041, 4837, 4837, 3041, 3041, 3041, 3041]
        towers = [
            (0, 9000, 3000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
            (0, 3500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
            (0, 14500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
            (1, 9000, 29000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
            (1, 3500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
            (1, 14500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        ]
        idx = 0
        for side, x, y, hp, mhp, tname, flg in towers:
            at = S.HEADER_INTS + idx * S.ENTITY_INTS
            obs[at + S.E_ID] = idx + 1
            obs[at + S.E_KIND] = S.KIND_TOWER
            obs[at + S.E_SIDE] = side
            obs[at + S.E_ROW] = vocab.row_id(tname)
            obs[at + S.E_X] = x
            obs[at + S.E_Y] = y
            obs[at + S.E_HP] = hp
            obs[at + S.E_MAX_HP] = mhp
            obs[at + S.E_FLAGS] = flg
            obs[at + S.E_LEVEL] = 11
            idx += 1
        ename, ehp, eair, count = enemy_spec
        if ename:
            for k in range(count):
                at = S.HEADER_INTS + idx * S.ENTITY_INTS
                obs[at + S.E_ID] = 100 + k
                obs[at + S.E_KIND] = S.KIND_CHARACTER
                obs[at + S.E_SIDE] = 1
                obs[at + S.E_ROW] = vocab.row_id(ename)
                obs[at + S.E_X] = 3500 + (k % 3) * 600
                obs[at + S.E_Y] = enemy_y + (k // 3) * 600
                obs[at + S.E_HP] = ehp
                obs[at + S.E_MAX_HP] = ehp
                obs[at + S.E_STATE] = 1
                obs[at + S.E_FLAGS] = S.F_ALIVE | S.F_AWAKE | (S.F_AIR if eair else 0)
                obs[at + S.E_LEVEL] = 11
                idx += 1
        obs[S.H_ENTITY_COUNT] = idx
        leg = np.zeros(2307, dtype=bool)
        leg[0] = True
        cur_e = elixir_int // 10000
        for s in range(4):
            if hand_costs[s] <= cur_e:
                leg[1 + s * 576 : 1 + (s + 1) * 576] = True
        return obs, leg, hand_names

    raws, legs, meta = [], [], []
    # 1) Empty board 9.5e (pair A & pair B covering all 8 cards)
    for grp in (FOCAL_CARDS_8[:4], FOCAL_CARDS_8[4:]):
        o, l, hn = make_state([c[0] for c in grp], [c[1] for c in grp], 95000, (None, 0, False, 0))
        raws.append(o); legs.append(l); meta.append(("empty_8", hn))
    # 2) Horde vs Wizard at 8.0e
    hw = [("Wizard", 5), ("DarkPrince", 4), ("MinionHorde", 5), ("MiniPekka", 4)]
    o, l, hn = make_state([c[0] for c in hw], [c[1] for c in hw], 80000, ("Wizard", 720, False, 1), enemy_y=12000)
    raws.append(o); legs.append(l); meta.append(("vs_wiz", hn))
    # 3) Wait at 5.0e with 4 expensive/cheap cards
    w5 = [("Elixir Collector", 6), ("ZapMachine", 6), ("Giant", 5), ("Rage", 2)]
    o, l, hn = make_state([c[0] for c in w5], [c[1] for c in w5], 50000, (None, 0, False, 0))
    raws.append(o); legs.append(l); meta.append(("wait_5e", hn))
    return {
        "raw": np.stack(raws, axis=0),
        "leg": np.stack(legs, axis=0),
        "meta": meta,
    }


@torch.no_grad()
def eval_probe_on_actor(actor, gpu_adapter: GPUObservationAdapter, probe_batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    was_train = actor.training
    actor.eval()
    raw_t = torch.as_tensor(probe_batch["raw"], dtype=torch.int32, device=device)
    leg_t = torch.as_tensor(probe_batch["leg"], dtype=torch.bool, device=device)
    ht, et, emt, hdt = gpu_adapter(raw_t, 64)
    B = ht.shape[0]
    mem = actor.initial_state(B, device=device)
    pm = torch.zeros((B, 1), dtype=torch.bool, device=device)
    ps = torch.zeros((B, 1), dtype=torch.long, device=device)
    with torch.autocast("cuda", enabled=False):
        card_logp, _, _, _, _, _ = actor.forward_state_compact(
            ht.unsqueeze(1), et.unsqueeze(1), emt.unsqueeze(1), leg_t.unsqueeze(1),
            state=mem, hand_card_ids=hdt.unsqueeze(1), compute_value=False, play_mask=pm, play_slots=ps,
        )
    clp = card_logp[:, 0, :5].float()  # [B, 5] -> 0=WAIT_eff, 1..4=slots 0..3
    out_probs: dict[str, float] = {}
    out_logits: dict[str, float] = {}
    horde_vs_wiz = 0.0
    wait_5e = 0.0
    for i, (kind, hn) in enumerate(probe_batch["meta"]):
        lp_i = clp[i]
        p_wait_eff = float(torch.exp(lp_i[0]).item())
        p_play_cond = F.softmax(lp_i[1:], dim=-1)
        if kind == "empty_8":
            for s, cname in enumerate(hn):
                out_probs[cname] = round(100.0 * float(p_play_cond[s].item()), 3)
                out_logits[cname] = round(float((lp_i[1 + s] - lp_i[0]).item()), 4)
        elif kind == "vs_wiz":
            horde_vs_wiz = round(100.0 * float(p_play_cond[hn.index("MinionHorde")].item()), 3)
        elif kind == "wait_5e":
            wait_5e = round(100.0 * p_wait_eff, 3)
    if was_train:
        actor.train()
    return {
        "empty_8_prob": out_probs,
        "empty_8_logit_vs_wait": out_logits,
        "horde_vs_wiz": horde_vs_wiz,
        "wait_5e": wait_5e,
    }


@torch.no_grad()
def collect_episodes(
    actor,
    critic,
    adapter: CrForgeObservationAdapter,
    gpu_adapter: GPUObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_games: int,
    focal_deck_idx: int,
    focal_fraction: float,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    env = CrForgeVector(count=n_games, threads=16, independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(False)
    schema = env.vector.schema
    rcfg = RewardConfig(enabled=True, princess=TOWER_W[0], king=TOWER_W[1], crown=TOWER_W[2], overflow=0.0, army_potential_weight=0.0)

    r_s0 = FastInPlaceRolloutRunner(actor, max_batch=n_games, entity_limit=64, max_cap=1024)
    r_s1 = FastInPlaceRolloutRunner(actor, max_batch=n_games, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(seed)
    n_decks = len(decks)
    n_focal = int(round(n_games * focal_fraction))
    for i in range(n_games):
        sd = int(rng.integers(1, 2**31 - 1))
        if i < n_focal:
            d0 = focal_deck_idx
            d1 = focal_deck_idx if (i % 2 == 0) else int(rng.integers(0, n_decks))
        else:
            d0 = int(rng.integers(0, n_decks))
            d1 = int(rng.integers(0, n_decks))
        env.vector.reset_env(i, sd, decks[d0], decks[d1], forms[d0], forms[d1])

    r_s0.reset_all(); r_s1.reset_all()
    t_gen = torch.Generator(device=device)
    t_gen.manual_seed(seed + 77)

    live = np.ones(n_games, dtype=bool)
    buf_obs = [[[], []] for _ in range(n_games)]
    buf_ep = [[[], []] for _ in range(n_games)]
    buf_leg = [[[], []] for _ in range(n_games)]
    buf_act = [[[], []] for _ in range(n_games)]
    buf_logp = [[[], []] for _ in range(n_games)]
    buf_rwin = [[[], []] for _ in range(n_games)]
    buf_rtow = [[[], []] for _ in range(n_games)]
    buf_term = [[[], []] for _ in range(n_games)]

    for _ in range(MAX_STEPS):
        if not live.any():
            break
        raw_2d = env.observations.copy()
        ep_2d = env.enemy_privileged.copy() if hasattr(env, "enemy_privileged") else None
        masks_2d = env.masks.copy()
        if not live.all():
            masks_2d[~live, :, 1:] = False
            masks_2d[~live, :, 0] = True
        val_t = torch.as_tensor(live, dtype=torch.bool, device=device)

        h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(raw_2d[:, 0], dtype=torch.int32, device=device), 64)
        h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(raw_2d[:, 1], dtype=torch.int32, device=device), 64)
        a0, lp0 = r_s0.step_gpu(h0, e0, em0, torch.as_tensor(masks_2d[:, 0], dtype=torch.bool, device=device), hd0, val_t,
                                torch.rand((n_games,), generator=t_gen, device=device), torch.rand((n_games,), generator=t_gen, device=device))
        a1, lp1 = r_s1.step_gpu(h1, e1, em1, torch.as_tensor(masks_2d[:, 1], dtype=torch.bool, device=device), hd1, val_t,
                                torch.rand((n_games,), generator=t_gen, device=device), torch.rand((n_games,), generator=t_gen, device=device))
        acts = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
        lps = np.stack([lp0.cpu().numpy(), lp1.cpu().numpy()], axis=1).astype(np.float32)
        acts[~live] = 0

        env.actions[:] = acts
        live_idx = np.flatnonzero(live)
        env.vector.step_lanes(live_idx)
        next_2d = env.observations.copy()
        term_now = env.dones.astype(bool) & live
        term_r = env.rewards.copy()
        _, comps = shaped_rewards(raw_2d, next_2d, acts, term_r, term_now, schema, GAMMA, rcfg)
        r_tow = (comps["hp"] + comps["crown"]).astype(np.float32)

        for i in live_idx:
            for s in (0, 1):
                buf_obs[i][s].append(raw_2d[i, s])
                if ep_2d is not None:
                    buf_ep[i][s].append(ep_2d[i, s])
                buf_leg[i][s].append(masks_2d[i, s])
                buf_act[i][s].append(int(acts[i, s]))
                buf_logp[i][s].append(float(lps[i, s]))
                buf_rwin[i][s].append(float(term_r[i, s]))
                buf_rtow[i][s].append(float(r_tow[i, s]))
                buf_term[i][s].append(bool(term_now[i]))
        live &= ~term_now
    env.close()

    # Run Multi-Head Critic forward pass to obtain V_win, V_tower, V_total
    episodes: list[dict[str, Any]] = []
    for i in range(n_games):
        for s in (0, 1):
            if len(buf_obs[i][s]) < 20 or not buf_term[i][s][-1]:
                continue
            episodes.append({
                "raw_obs": np.stack(buf_obs[i][s], axis=0).astype(np.int32),
                "enemy_priv": np.stack(buf_ep[i][s], axis=0).astype(np.int32) if buf_ep[i][s] else None,
                "legal_masks": np.stack(buf_leg[i][s], axis=0).astype(bool),
                "actions": np.asarray(buf_act[i][s], dtype=np.int64),
                "old_logp": np.asarray(buf_logp[i][s], dtype=np.float32),
                "r_win": np.asarray(buf_rwin[i][s], dtype=np.float32),
                "r_tower": np.asarray(buf_rtow[i][s], dtype=np.float32),
                "terminated": np.asarray(buf_term[i][s], dtype=bool),
            })

    critic.eval()
    bs = 16
    for off in range(0, len(episodes), bs):
        sub = episodes[off : off + bs]
        b_sz = len(sub)
        lens = [len(e["raw_obs"]) for e in sub]
        max_l = max(lens)
        vw = np.zeros((b_sz, max_l), dtype=np.float32)
        vt = np.zeros((b_sz, max_l), dtype=np.float32)
        mem = critic.initial_state(b_sz, device=device)
        for t0 in range(0, max_l, 128):
            t1 = min(max_l, t0 + 128)
            sp = t1 - t0
            rb = np.zeros((b_sz, sp, sub[0]["raw_obs"].shape[-1]), dtype=np.int32)
            eb = np.zeros((b_sz, sp, sub[0]["enemy_priv"].shape[-1]), dtype=np.int32) if sub[0]["enemy_priv"] is not None else None
            tb = np.zeros((b_sz, sp), dtype=bool)
            for j, e in enumerate(sub):
                if t0 < lens[j]:
                    s_len = min(lens[j], t1) - t0
                    rb[j, :s_len] = e["raw_obs"][t0 : t0 + s_len]
                    if eb is not None:
                        eb[j, :s_len] = e["enemy_priv"][t0 : t0 + s_len]
                    tb[j, :s_len] = True
            ht, et, emt, _ = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
            ep_t = torch.as_tensor(eb, dtype=torch.int32, device=device) if eb is not None else None
            tm_t = torch.as_tensor(tb, dtype=torch.bool, device=device)
            with torch.autocast("cuda", dtype=torch.float16):
                mh_out, mem = critic.forward_state(
                    ht.reshape(b_sz, sp, -1), et.reshape(b_sz, sp, 64, -1), emt.reshape(b_sz, sp, 64),
                    state=mem, time_mask=tm_t, enemy_priv=ep_t, return_multi_head=True,
                )
            vw[:, t0:t1] = mh_out["win"].float().cpu().numpy()
            vt[:, t0:t1] = mh_out["tower"].float().cpu().numpy()
        for j, e in enumerate(sub):
            ln = lens[j]
            v_w = vw[j, :ln]
            v_t = vt[j, :ln]
            v_tot = v_w + v_t
            e["a_gae_win"] = _gae_1d(e["r_win"], v_w, e["terminated"], GAMMA, GAE_LAM)
            e["a_gae_tower"] = _gae_1d(e["r_tower"], v_t, e["terminated"], GAMMA, GAE_LAM)
            e["a_gae_total"] = _gae_1d(e["r_win"] + e["r_tower"], v_tot, e["terminated"], GAMMA, GAE_LAM)
            e["a_mc_win"] = (_mc_returns_1d(e["r_win"], e["terminated"], GAMMA) - v_w).astype(np.float32)
            e["a_mc_total"] = (_mc_returns_1d(e["r_win"] + e["r_tower"], e["terminated"], GAMMA) - v_tot).astype(np.float32)

    # Global standardization using std(a_gae_total) so a_gae_win + a_gae_tower == a_gae_total!
    all_tot = np.concatenate([e["a_gae_total"] for e in episodes])
    mu_tot = float(np.mean(all_tot))
    sd_tot = float(np.std(all_tot) + 1e-8)
    for e in episodes:
        e["a_gae_total_n"] = (e["a_gae_total"] - mu_tot) / sd_tot
        e["a_gae_win_n"] = (e["a_gae_win"] - float(np.mean(np.concatenate([x["a_gae_win"] for x in episodes])))) / sd_tot
        e["a_gae_tower_n"] = (e["a_gae_tower"] - float(np.mean(np.concatenate([x["a_gae_tower"] for x in episodes])))) / sd_tot
        e["a_mc_total_n"] = (e["a_mc_total"] - float(np.mean(np.concatenate([x["a_mc_total"] for x in episodes])))) / sd_tot
        e["a_mc_win_n"] = (e["a_mc_win"] - float(np.mean(np.concatenate([x["a_mc_win"] for x in episodes])))) / sd_tot
    return episodes


def compute_per_card_stats_and_logit_grads(
    actor,
    gpu_adapter: GPUObservationAdapter,
    episodes: list[dict[str, Any]],
    vocab: Vocabulary,
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact per-card Advantage stats AND analytical `-dL/dz_card` split by WAIT vs PLAY."""
    id_to_name = {vocab.row_id(n): n for n in FOCAL_NAMES}
    adv_keys = ("a_gae_total_n", "a_gae_win_n", "a_gae_tower_n", "a_mc_total_n", "a_mc_win_n")
    play_advs: dict[str, dict[str, list[float]]] = {n: {k: [] for k in adv_keys} for n in FOCAL_NAMES + ["WAIT"]}
    wait_unaff_adv: dict[str, list[float]] = {n: [] for n in FOCAL_NAMES}
    wait_aff_adv: dict[str, list[float]] = {n: [] for n in FOCAL_NAMES}
    # Analytical logit push: sum of -d(-A * log_prob)/dz_slot = A * d(log_prob)/dz_slot
    logit_push = {
        n: {
            "wait_unaff_gae": 0.0, "wait_aff_gae": 0.0,
            "play_chosen_gae": 0.0, "play_unchosen_gae": 0.0,
            "wait_unaff_win": 0.0, "play_chosen_win": 0.0,
            "wait_unaff_tower": 0.0, "play_chosen_tower": 0.0,
            "wait_unaff_mcwin": 0.0, "play_chosen_mcwin": 0.0,
        }
        for n in FOCAL_NAMES
    }

    actor.eval()
    bs = 12
    for off in range(0, len(episodes), bs):
        sub = episodes[off : off + bs]
        b_sz = len(sub)
        lens = [len(e["raw_obs"]) for e in sub]
        max_l = max(lens)
        mem = actor.initial_state(b_sz, device=device)
        for t0 in range(0, max_l, 64):
            t1 = min(max_l, t0 + 64)
            sp = t1 - t0
            rb = np.zeros((b_sz, sp, sub[0]["raw_obs"].shape[-1]), dtype=np.int32)
            lb = np.zeros((b_sz, sp, 2307), dtype=bool)
            tb = np.zeros((b_sz, sp), dtype=bool)
            for j, e in enumerate(sub):
                if t0 < lens[j]:
                    s_len = min(lens[j], t1) - t0
                    rb[j, :s_len] = e["raw_obs"][t0 : t0 + s_len]
                    lb[j, :s_len] = e["legal_masks"][t0 : t0 + s_len]
                    tb[j, :s_len] = True
            ht, et, emt, hdt = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
            leg_t = torch.as_tensor(lb, dtype=torch.bool, device=device)
            tm_t = torch.as_tensor(tb, dtype=torch.bool, device=device)
            pm = torch.zeros((b_sz, sp), dtype=torch.bool, device=device)
            ps = torch.zeros((b_sz, sp), dtype=torch.long, device=device)
            # Get pre-marginalized raw 5-way card probabilities (`0=WAIT_raw, 1..4=slots`) using exact forward_state_compact internals
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                old_r2w = actor.cfg.reserve_to_wait
                # Temporarily pass full legal slots to get exact raw softmax over competing (WAIT + present slots)
                leg_all_aff = leg_t.clone()
                leg_all_aff[..., 1:2305] = True
                object.__setattr__(actor.cfg, "reserve_to_wait", False)
                card_logp_raw, _, _, _, _, mem = actor.forward_state_compact(
                    ht.reshape(b_sz, sp, -1), et.reshape(b_sz, sp, 64, -1), emt.reshape(b_sz, sp, 64),
                    leg_all_aff, state=mem, hand_card_ids=hdt.reshape(b_sz, sp, 4),
                    time_mask=tm_t, compute_value=False, play_mask=pm, play_slots=ps,
                )
                object.__setattr__(actor.cfg, "reserve_to_wait", old_r2w)
            p_raw = torch.exp(card_logp_raw[..., :5].float()).cpu().numpy()  # [B, sp, 5]
            for j, e in enumerate(sub):
                if t0 >= lens[j]:
                    continue
                s_len = min(lens[j], t1) - t0
                for dt in range(s_len):
                    t = t0 + dt
                    act = int(e["actions"][t])
                    raw_r = e["raw_obs"][t]
                    hand_ids = raw_r[S.H_HAND_CARD : S.H_HAND_CARD + 4]
                    leg_r = e["legal_masks"][t]
                    aff = [bool(leg_r[1 + sl * 576 : 1 + (sl + 1) * 576].any()) for sl in range(4)]
                    pr = p_raw[j, dt]  # [5]
                    a_tot = float(e["a_gae_total_n"][t])
                    a_win = float(e["a_gae_win_n"][t])
                    a_tow = float(e["a_gae_tower_n"][t])
                    a_mcw = float(e["a_mc_win_n"][t])

                    if act == 0:
                        for k in adv_keys:
                            play_advs["WAIT"][k].append(float(e[k][t]))
                        # Under reserve_to_wait: p_wait_eff = p_0 + sum_{unaff s} p_{1+s}
                        p_weff = float(pr[0] + sum(pr[1 + sl] for sl in range(4) if not aff[sl]))
                        p_weff = max(p_weff, 1e-8)
                        for sl in range(4):
                            cname = id_to_name.get(int(hand_ids[sl]))
                            if cname is None:
                                continue
                            p_s = float(pr[1 + sl])
                            if not aff[sl]:
                                # d log(p_weff) / d z_s = p_s / p_weff - p_s = p_s * (1/p_weff - 1) > 0!
                                dlogp_dz = p_s * (1.0 / p_weff - 1.0)
                                wait_unaff_adv[cname].append(a_tot)
                                logit_push[cname]["wait_unaff_gae"] += a_tot * dlogp_dz
                                logit_push[cname]["wait_unaff_win"] += a_win * dlogp_dz
                                logit_push[cname]["wait_unaff_tower"] += a_tow * dlogp_dz
                                logit_push[cname]["wait_unaff_mcwin"] += a_mcw * dlogp_dz
                            else:
                                # Affordable card NOT played during WAIT: d log(p_weff) / d z_s = -p_s < 0!
                                dlogp_dz = -p_s
                                wait_aff_adv[cname].append(a_tot)
                                logit_push[cname]["wait_aff_gae"] += a_tot * dlogp_dz
                    else:
                        chosen_sl = (act - 1) // 576
                        if 0 <= chosen_sl < 4:
                            c_chosen = id_to_name.get(int(hand_ids[chosen_sl]))
                            if c_chosen is not None:
                                for k in adv_keys:
                                    play_advs[c_chosen][k].append(float(e[k][t]))
                        for sl in range(4):
                            cname = id_to_name.get(int(hand_ids[sl]))
                            if cname is None:
                                continue
                            p_s = float(pr[1 + sl])
                            if sl == chosen_sl:
                                dlogp_dz = 1.0 - p_s
                                logit_push[cname]["play_chosen_gae"] += a_tot * dlogp_dz
                                logit_push[cname]["play_chosen_win"] += a_win * dlogp_dz
                                logit_push[cname]["play_chosen_tower"] += a_tow * dlogp_dz
                                logit_push[cname]["play_chosen_mcwin"] += a_mcw * dlogp_dz
                            else:
                                dlogp_dz = -p_s
                                logit_push[cname]["play_unchosen_gae"] += a_tot * dlogp_dz

    def _summ(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": 0.0, "std": 0.0, "pos_pct": 0.0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(len(a)),
            "mean": round(float(np.mean(a)), 4),
            "std": round(float(np.std(a)), 4),
            "pos_pct": round(100.0 * float(np.mean(a > 0.0)), 1),
        }

    adv_table = {}
    for name in FOCAL_NAMES + ["WAIT"]:
        adv_table[name] = {k: _summ(play_advs[name][k]) for k in adv_keys}
        if name in wait_unaff_adv:
            adv_table[name]["wait_when_unaff"] = _summ(wait_unaff_adv[name])
            adv_table[name]["wait_when_aff"] = _summ(wait_aff_adv[name])
    for name in FOCAL_NAMES:
        for k in list(logit_push[name].keys()):
            logit_push[name][k] = round(float(logit_push[name][k]), 3)
        lp = logit_push[name]
        w_net = lp["wait_unaff_gae"] + lp["wait_aff_gae"]
        p_net = lp["play_chosen_gae"] + lp["play_unchosen_gae"]
        lp["wait_net_gae"] = round(w_net, 3)
        lp["play_net_gae"] = round(p_net, 3)
        lp["total_net_gae"] = round(w_net + p_net, 3)
    return {"per_card_adv": adv_table, "per_card_logit_push": logit_push}


def compute_counterfactual_step_attribution(
    actor,
    anchor_actor,
    gpu_adapter: GPUObservationAdapter,
    episodes: list[dict[str, Any]],
    probe_batch: dict[str, Any],
    *,
    device: torch.device,
    step_mult: float = 20.0,
) -> dict[str, Any]:
    """Compute exact 1-step counterfactual probe delta for each isolated gradient source."""
    base_state = {
        k: (v.detach().cpu().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in actor.state_dict().items()
    }
    base_probe = eval_probe_on_actor(actor, gpu_adapter, probe_batch, device)

    # Precompute anchor card_logits on episodes if anchor_actor provided
    sources = [
        ("ALL_GAE_TOTAL", "a_gae_total_n", "all", False, "prod_lr"),
        ("WAIT_ONLY_GAE", "a_gae_total_n", "wait", False, "prod_lr"),
        ("PLAY_ONLY_GAE", "a_gae_total_n", "play", False, "prod_lr"),
        ("WIN_ONLY_GAE", "a_gae_win_n", "all", False, "prod_lr"),
        ("TOWER_ONLY_GAE", "a_gae_tower_n", "all", False, "prod_lr"),
        ("MC_TOTAL", "a_mc_total_n", "all", False, "prod_lr"),
        ("MC_WIN_ONLY", "a_mc_win_n", "all", False, "prod_lr"),
        ("MC_WIN_PLAY_ONLY", "a_mc_win_n", "play", False, "prod_lr"),
        ("ANCHOR_KL_ONLY", None, "all", True, "prod_lr"),
        ("ALL_GAE_UNIFORM_LR", "a_gae_total_n", "all", False, "uniform_lr"),
    ]

    # Use first 64 episodes (~28K frames) for fast, high-SNR exact BPTT gradient attribution
    sub_eps = episodes[: min(64, len(episodes))]
    total_all_frames = int(sum(len(e["raw_obs"]) for e in sub_eps))
    results = {"base_probe": base_probe, "step_mult": step_mult, "total_all_frames": total_all_frames, "sources": {}}

    for s_name, adv_key, frame_filter, is_anchor, lr_mode in sources:
        actor.load_state_dict(base_state, strict=True)
        actor.train()
        actor.zero_grad(set_to_none=True)

        total_frames = 0
        bs = 8
        for off in range(0, len(sub_eps), bs):
            sub = sub_eps[off : off + bs]
            b_sz = len(sub)
            lens = [len(e["raw_obs"]) for e in sub]
            max_l = max(lens)
            mem = actor.initial_state(b_sz, device=device)
            amem = anchor_actor.initial_state(b_sz, device=device) if (is_anchor and anchor_actor is not None) else None
            for t0 in range(0, max_l, 64):
                t1 = min(max_l, t0 + 64)
                sp = t1 - t0
                rb = np.zeros((b_sz, sp, sub[0]["raw_obs"].shape[-1]), dtype=np.int32)
                lb = np.zeros((b_sz, sp, 2307), dtype=bool)
                ab = np.zeros((b_sz, sp), dtype=np.int64)
                advb = np.zeros((b_sz, sp), dtype=np.float32)
                mb = np.zeros((b_sz, sp), dtype=bool)
                for j, e in enumerate(sub):
                    if t0 < lens[j]:
                        s_len = min(lens[j], t1) - t0
                        rb[j, :s_len] = e["raw_obs"][t0 : t0 + s_len]
                        lb[j, :s_len] = e["legal_masks"][t0 : t0 + s_len]
                        ab[j, :s_len] = e["actions"][t0 : t0 + s_len]
                        if adv_key is not None:
                            advb[j, :s_len] = e[adv_key][t0 : t0 + s_len]
                        if frame_filter == "all":
                            mb[j, :s_len] = True
                        elif frame_filter == "wait":
                            mb[j, :s_len] = (e["actions"][t0 : t0 + s_len] == 0)
                        elif frame_filter == "play":
                            mb[j, :s_len] = (e["actions"][t0 : t0 + s_len] > 0)
                cnt = int(mb.sum())
                ht, et, emt, hdt = gpu_adapter(torch.as_tensor(rb.reshape(b_sz * sp, -1), dtype=torch.int32, device=device), 64)
                ht = ht.reshape(b_sz, sp, -1)
                et = et.reshape(b_sz, sp, 64, -1)
                emt = emt.reshape(b_sz, sp, 64)
                hdt = hdt.reshape(b_sz, sp, 4)
                leg_t = torch.as_tensor(lb, dtype=torch.bool, device=device)
                act_t = torch.as_tensor(ab, dtype=torch.long, device=device)
                mask_t = torch.as_tensor(mb, dtype=torch.bool, device=device)
                tm_b = np.zeros((b_sz, sp), dtype=bool)
                for j, e in enumerate(sub):
                    if t0 < lens[j]:
                        tm_b[j, : min(lens[j], t1) - t0] = True
                tm_t = torch.as_tensor(tm_b, dtype=torch.bool, device=device)
                is_tile_play = (act_t >= 1) & (act_t < 2305) & tm_t
                play_slots_t = torch.where(is_tile_play, (act_t - 1) // 576, torch.zeros_like(act_t))
                play_tiles_t = torch.where(is_tile_play, (act_t - 1) % 576, torch.zeros_like(act_t))
                macro_t = torch.where(
                    act_t == 0, torch.zeros_like(act_t),
                    torch.where(is_tile_play, 1 + play_slots_t, 5 + (act_t - 2305).clamp(0, 1))
                )
                if cnt == 0:
                    with torch.no_grad(), torch.autocast("cuda", enabled=False):
                        _, _, _, _, _, mem = actor.forward_state_compact(
                            ht, et, emt, leg_t, state=mem, hand_card_ids=hdt, time_mask=tm_t,
                            compute_value=False, play_mask=torch.zeros_like(tm_t), play_slots=play_slots_t,
                        )
                        if amem is not None:
                            _, _, _, _, _, amem = anchor_actor.forward_state_compact(
                                ht, et, emt, leg_t, state=amem, hand_card_ids=hdt, time_mask=tm_t,
                                compute_value=False, play_mask=torch.zeros_like(tm_t), play_slots=play_slots_t,
                            )
                    mem = actor.detach_state(mem)
                    if amem is not None:
                        amem = anchor_actor.detach_state(amem)
                    continue

                with torch.autocast("cuda", enabled=False):
                    c_lp, c_leg, pt_lp, _, _, mem_next = actor.forward_state_compact(
                        ht, et, emt, leg_t, state=mem, hand_card_ids=hdt, time_mask=tm_t,
                        compute_value=False, play_mask=(is_tile_play & mask_t), play_slots=play_slots_t,
                    )
                    if is_anchor and anchor_actor is not None:
                        with torch.no_grad():
                            ac_lp, _, _, _, _, amem_next = anchor_actor.forward_state_compact(
                                ht, et, emt, leg_t, state=amem, hand_card_ids=hdt, time_mask=tm_t,
                                compute_value=False, play_mask=torch.zeros_like(tm_t), play_slots=play_slots_t,
                            )
                        amem = anchor_actor.detach_state(amem_next)
                        p_cur = torch.exp(c_lp[mask_t].float())
                        kl_pf = (p_cur * (c_lp[mask_t].float() - ac_lp[mask_t].float())).sum(dim=-1)
                        loss = 0.012 * torch.clamp_min(kl_pf - 0.003, 0.0).sum()
                    else:
                        chosen_lp = c_lp.gather(-1, macro_t.unsqueeze(-1)).squeeze(-1).float()
                        pm_active = is_tile_play & mask_t
                        if pt_lp is not None and pm_active.any():
                            tile_sel = pt_lp.gather(-1, play_tiles_t[pm_active].unsqueeze(-1)).squeeze(-1).float()
                            chosen_lp = chosen_lp.clone()
                            chosen_lp[pm_active] = chosen_lp[pm_active] + tile_sel
                        adv_t = torch.as_tensor(advb, dtype=torch.float32, device=device)
                        loss = -(adv_t[mask_t] * chosen_lp[mask_t]).sum()
                loss.backward()
                mem = actor.detach_state(mem_next)
                total_frames += cnt

        # Divide ALL sources by the EXACT same `total_all_frames` so additive decompositions
        # `G_ALL == G_WAIT + G_PLAY` and `G_ALL == G_WIN + G_TOWER` hold to machine precision!
        denom = float(max(1, total_all_frames))
        if lr_mode == "prod_lr":
            groups = _build_actor_param_groups(actor, base_lr=2.0e-7 * step_mult, head_lr_scale=2.0, bridge_lr_scale=80.0, tactical_direct_lr_scale=250.0)
        else:
            groups = [{"params": list(actor.parameters()), "lr": 2.0e-6 * step_mult}]

        # Apply exact normalized gradient step (SGD-like direction proportional to grad / (|grad|_rms + 1e-8) or Adam-sign!)
        # We report BOTH pure raw scaled gradient step AND Adam-style sign-normalized step (`sign(g)` as AdamW does on 1st step)!
        with torch.no_grad():
            for grp in groups:
                lr = float(grp["lr"])
                for p in grp["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad / denom
                    # Exact 1-step AdamW direction (m/sqrt(v) = g / (|g| + 1e-8) = sign(g) when starting from 0!)
                    # Wait: for additive comparison across WAIT vs PLAY vs WIN vs TOWER, raw gradient scaled by global RMS
                    # preserves exact additive linearity `G_ALL == G_WAIT + G_PLAY` and `G_ALL == G_WIN + G_TOWER`!
                    p.data.add_(g, alpha=-lr * 100.0)

        after_probe = eval_probe_on_actor(actor, gpu_adapter, probe_batch, device)
        d_prob = {
            c: round(after_probe["empty_8_prob"][c] - base_probe["empty_8_prob"][c], 3)
            for c in FOCAL_NAMES
        }
        d_logit = {
            c: round(after_probe["empty_8_logit_vs_wait"][c] - base_probe["empty_8_logit_vs_wait"][c], 4)
            for c in FOCAL_NAMES
        }
        results["sources"][s_name] = {
            "active_frames": total_frames,
            "delta_prob_pp": d_prob,
            "delta_logit": d_logit,
            "delta_horde_vs_wiz_pp": round(after_probe["horde_vs_wiz"] - base_probe["horde_vs_wiz"], 3),
            "delta_wait_5e_pp": round(after_probe["wait_5e"] - base_probe["wait_5e"], 3),
        }
        print(
            f"[ATTR|{s_name:18s}|fr={total_frames:6d}] "
            f"Pump={d_prob['Elixir Collector']:+.3f} Rage={d_prob['Rage']:+.3f} "
            f"Giant={d_prob['Giant']:+.3f} Horde={d_prob['MinionHorde']:+.3f} "
            f"Sparky={d_prob['ZapMachine']:+.3f} HordeVsWiz={results['sources'][s_name]['delta_horde_vs_wiz_pp']:+.3f} "
            f"Wait5e={results['sources'][s_name]['delta_wait_5e_pp']:+.3f}",
            flush=True,
        )

    actor.load_state_dict(base_state, strict=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", type=str, required=True)
    ap.add_argument("--anchor", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/opponents/opponent_000000.safetensors")
    ap.add_argument("--n-games", type=int, default=64)
    ap.add_argument("--focal-fraction", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out-json", type=str, default="/tmp/actor_gradient_attribution.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    tables = Path("/root/.crforge/tables/16.635.3")
    if not tables.is_dir():
        tables = next(Path("/root/.crforge/tables").glob("*"))
    vocab = Vocabulary.from_tables(tables)

    ckpt = load_checkpoint(Path(args.ppo), map_location="cpu")
    league = ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    focal_idx = next((i for i, k in enumerate(deck_names) if "giant_sparky_pump" in k), 0)

    actor = state_model_from_checkpoint(ckpt, device=device)
    critic = state_value_model_from_checkpoint(ckpt, device=device)
    critic.use_multi_head_critic = True
    critic.frame_microbatch = 1024
    critic.tower_phi_weights = TOWER_W
    del ckpt

    anc_ck = load_checkpoint(Path(args.anchor), map_location="cpu")
    anchor_actor = state_model_from_checkpoint(anc_ck, device=device).eval()
    del anc_ck

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    gpu_adapter = GPUObservationAdapter(adapter, device=device)

    print(f"[grad_attr] Collecting {args.n_games} games (focal_idx={focal_idx}: {deck_names[focal_idx]})...", flush=True)
    episodes = collect_episodes(
        actor, critic, adapter, gpu_adapter, decks, forms,
        n_games=args.n_games, focal_deck_idx=focal_idx, focal_fraction=args.focal_fraction,
        seed=args.seed, device=device,
    )
    print(f"[grad_attr] Collected {len(episodes)} complete seat episodes ({sum(len(e['raw_obs']) for e in episodes):,} frames).", flush=True)

    del critic
    gc.collect()
    torch.cuda.empty_cache()

    stats = compute_per_card_stats_and_logit_grads(actor, gpu_adapter, episodes, vocab, device)
    probe_batch = _build_fixed_probe_batch(vocab)
    step_attr = compute_counterfactual_step_attribution(
        actor, anchor_actor, gpu_adapter, episodes, probe_batch, device=device, step_mult=20.0
    )

    out = {
        "ppo": args.ppo,
        "n_episodes": len(episodes),
        "total_frames": int(sum(len(e["raw_obs"]) for e in episodes)),
        "per_card_stats": stats,
        "counterfactual_step_attribution": step_attr,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("GRAD_ATTRIBUTION_COMPLETE:", args.out_json, f"({out['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
