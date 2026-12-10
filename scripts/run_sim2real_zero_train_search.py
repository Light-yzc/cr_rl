#!/usr/bin/env python3
"""Zero-Training Counterfactual Search Benchmark (Bug-Fixed E4 Leaf Critic + Independent K_eval=16 Verification).

Fixes all 4 audited historical search bugs:
  1. Activates E4 multi-head critic (`critic.use_multi_head_critic = True`, `tower_phi_weights = (0.15, 0.20, 0.15)`)
     instead of evaluating dead V19 `critic_dual_head`.
  2. Passes real `enemy_priv` (`raw_opp[:, enemy_priv_idx]`) into `critic.forward_state` during prefix burn-in
     and leaf sequence evaluation (and explicitly logs `S2_blind_priv` with `enemy_priv=None` to measure Bug #2!).
  3. Aligns discount & potential shaping (`GAMMA = 0.9997`, `RewardConfig(princess=0.15, king=0.20, crown=0.15)`).
  4. Evaluates every chosen action/option strictly via INDEPENDENT RNG SEED (`seed_eval != seed_search`)
     `K_eval = 16` full-to-terminal CRN rollouts — never using search's internal leaf Q to judge itself!

Compares on `64` held-out human mid-game contested/macro root states (`elixir >= 5.0`, >=2 legal cards):
  - `S0_RawActor`: Raw Actor top-1 action (`0` search rollouts)
  - `S1_H20_8s`:   `3` candidate actions × `K=2` rollouts × `H=20` steps (`8.0s`) + E4 Critic leaf
  - `S2_H60_24s`:  `3` identical candidate actions × `K=2` rollouts × `H=60` steps (`24.0s`) + E4 Critic leaf
  - `S2_BlindPriv`: Same `H=60` trajectories as `S2`, but leaf Critic evaluated with `enemy_priv=None` (Bug #2 ablation)
  - `S3_Macro2Card_H60`: `4` options (Raw policy + top-3 two-card macro sequences `slot1 -> slot2` from `macro_card_search.py`)
                         × `K=2` rollouts × `H=60` steps (`24.0s`) + E4 Critic leaf
"""
from __future__ import annotations

import argparse
import copy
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

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import (
    clone_memory,
    enemy_priv_indices,
    slice_memory,
    stack_memories,
    state_model_from_checkpoint,
    state_value_model_from_checkpoint,
)
from cr_rl.training.macro_card_search import GLOBAL_SPELL_TILE_THRESHOLD, _apply_pair_mask
from cr_rl.training.rewards import RewardConfig
from cr_rl.training.test_time_search import _critic_aligned_potential

from eval_tier2_human_takeover_and_unseen_decks import _cluster_bootstrap_ci, _paired_bootstrap_ci, build_heldout_cutpoints


DECISION_TICKS = 8
GAMMA = 0.9997
REWARD_CFG = RewardConfig(princess=0.15, king=0.20, crown=0.15, overflow=0.0, enabled=True, army_potential_weight=0.0)
MAX_EVAL_STEPS = 620


def _select_3_single_candidates(logp_1d: np.ndarray, legal_1d: np.ndarray) -> list[int]:
    masked = np.where(legal_1d, logp_1d, -1e30)
    a_top1 = int(np.argmax(masked))
    cands = [a_top1]
    top1_slot = (a_top1 - 1) // 576 if 1 <= a_top1 < 2305 else -1

    # Rank all legal card slots by their best legal tile log-prob
    slot_bests = []
    for sl in range(4):
        lo, hi = 1 + sl * 576, 1 + (sl + 1) * 576
        if legal_1d[lo:hi].any():
            best_rel = int(np.argmax(masked[lo:hi]))
            slot_bests.append((float(masked[lo + best_rel]), lo + best_rel, sl))
    slot_bests.sort(key=lambda x: x[0], reverse=True)

    for _, act_id, sl in slot_bests:
        if sl != top1_slot and act_id not in cands:
            cands.append(act_id)
            if len(cands) == 2:
                break

    # Include WAIT (0) if legal and not yet included, else next best card slot / tile
    if len(cands) < 3 and legal_1d[0] and 0 not in cands:
        cands.append(0)
    for _, act_id, _ in slot_bests:
        if len(cands) >= 3:
            break
        if act_id not in cands:
            cands.append(act_id)
    while len(cands) < 3:
        cands.append(cands[0])
    return cands[:3]


def _select_4_macro_options(logp_1d: np.ndarray, legal_1d: np.ndarray, raw_obs: np.ndarray, schema) -> list[tuple[int, int] | None]:
    """Option 0 is None (default raw policy); Options 1..3 are top-3 two-card macro pairs (slot1, slot2)."""
    # Compute marginal probability mass or max logit per hand slot (including currently unaffordable cards via hand_cost)
    masked = np.where(legal_1d, logp_1d, -1e30)
    slot_scores = []
    for sl in range(4):
        lo, hi = 1 + sl * 576, 1 + (sl + 1) * 576
        leg_cnt = int(legal_1d[lo:hi].sum())
        is_global_spell = leg_cnt >= GLOBAL_SPELL_TILE_THRESHOLD
        sc = float(np.max(masked[lo:hi])) if leg_cnt > 0 else -15.0
        cost = int(schema.field(raw_obs, "hand_cost")[sl])
        if cost <= 0:
            continue
        slot_scores.append((sc, sl, is_global_spell, cost))
    slot_scores.sort(key=lambda x: x[0], reverse=True)

    pairs: list[tuple[float, int, int]] = []
    for sc1, sl1, sp1, c1 in slot_scores:
        if sp1:
            continue  # Never force naked global spell as first macro card
        for sc2, sl2, _, c2 in slot_scores:
            if sl1 == sl2:
                continue
            # Slight bonus for tank/pump (>=5e) followed by support/spell
            bonus = 0.5 if c1 >= 5 else 0.0
            pairs.append((sc1 + 0.7 * sc2 + bonus, sl1, sl2))
    pairs.sort(key=lambda x: x[0], reverse=True)

    opts: list[tuple[int, int] | None] = [None]
    for _, sl1, sl2 in pairs:
        if (sl1, sl2) not in opts:
            opts.append((sl1, sl2))
        if len(opts) >= 4:
            break
    while len(opts) < 4:
        opts.append(None)
    return opts[:4]


def _broadcast_turbo_lane0(src: FastInPlaceRolloutRunner, dst: FastInPlaceRolloutRunner, n_lanes: int) -> None:
    dst.reset_all()
    pos = int(src.positions[0].item())
    dst.positions[:n_lanes] = pos
    for s_src, s_dst in zip(src.kda_states, dst.kda_states):
        if s_src is not None and s_dst is not None:
            s_dst[:n_lanes].copy_(s_src[0:1].expand(n_lanes, -1, -1, -1))
    if pos > 0:
        for k_src, k_dst, v_src, v_dst in zip(src.gqa_k_caches, dst.gqa_k_caches, src.gqa_v_caches, dst.gqa_v_caches):
            if k_src is not None and k_dst is not None and v_src is not None and v_dst is not None:
                k_dst[:n_lanes, :, :pos, :].copy_(k_src[0:1, :, :pos, :].expand(n_lanes, -1, -1, -1))
                v_dst[:n_lanes, :, :pos, :].copy_(v_src[0:1, :, :pos, :].expand(n_lanes, -1, -1, -1))


@torch.no_grad()
def _eval_e4_leaf_sequence(
    critic,
    crit_mem_init,
    h_seq_list: list[torch.Tensor],
    e_seq_list: list[torch.Tensor],
    m_seq_list: list[torch.Tensor],
    ep_seq_list: list[torch.Tensor] | None,
    live_rows: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    idx_t = torch.as_tensor(live_rows, dtype=torch.long, device=device)
    seq_h = torch.stack([t.index_select(0, idx_t) for t in h_seq_list], dim=1)
    seq_e = torch.stack([t.index_select(0, idx_t) for t in e_seq_list], dim=1)
    seq_m = torch.stack([t.index_select(0, idx_t) for t in m_seq_list], dim=1)
    seq_ep = (
        torch.stack([t.index_select(0, idx_t) for t in ep_seq_list], dim=1)
        if ep_seq_list is not None
        else None
    )
    mem_sub = slice_memory(crit_mem_init, live_rows, device=device, detach=True, trim_gqa=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        vals, _ = critic.forward_state(seq_h, seq_e, seq_m, state=mem_sub, enemy_priv=seq_ep)
    return vals[:, -1].float().cpu().numpy()


@torch.no_grad()
def run_zero_training_search_benchmark(
    ppo_ckpt: Path,
    opp_ckpt: Path,
    dataset_dir: Path,
    *,
    n_roots: int = 64,
    k_search: int = 2,
    k_eval: int = 16,
    out_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = load_checkpoint(ppo_ckpt, map_location="cpu")
    actor = state_model_from_checkpoint(ck, device=device).eval()
    critic = state_value_model_from_checkpoint(ck, device=device).eval()
    # BUG #1 FIX: Explicitly enable E4 multi-head critic (`V_win + V_tower`) & exact phi weights!
    critic.use_multi_head_critic = True
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    assert hasattr(critic, "critic_multi_head"), "Checkpoint lacks E4 critic_multi_head!"
    del ck

    ck_o = load_checkpoint(opp_ckpt, map_location="cpu")
    opp = state_model_from_checkpoint(ck_o, device=device).eval()
    del ck_o

    # Draw candidate held-out human cutpoints and select `n_roots` high-fidelity contested/macro roots with >=4.5 elixir & >=2 legal cards
    raw_plans = build_heldout_cutpoints(dataset_dir, n_cutpoints=n_roots * 5, seed=20261220)
    tier_rank = {"high_fidelity": 0, "medium_fidelity": 1, "low_fidelity_diverged": 2}
    raw_plans.sort(key=lambda pl: (tier_rank.get(pl.get("fidelity_tier", "high_fidelity"), 1), pl["plan_id"]))

    n_search_opts = 7  # 3 single-step candidates (0..2) + 4 macro options (3..6)
    n_search_lanes = n_search_opts * k_search  # 14
    max_eval_lanes = 5 * k_eval  # up to 5 distinct strategies x 16 = 80 lanes

    root_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    search_env = CrForgeVector(count=n_search_lanes, threads=min(14, n_search_lanes), independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    eval_env = CrForgeVector(count=max_eval_lanes, threads=16, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    root_env.set_autoreset(False)
    search_env.set_autoreset(False)
    eval_env.set_autoreset(False)

    schema = root_env.vector.schema
    ep_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    adapter = CrForgeObservationAdapter(schema, root_env.vector.vocabulary_size, entity_bucket=16)
    gpu_adapter = GPUObservationAdapter(adapter, device)

    r_root_act = FastInPlaceRolloutRunner(actor, max_batch=1, entity_limit=64, max_cap=1024)
    r_root_opp = FastInPlaceRolloutRunner(opp, max_batch=1, entity_limit=64, max_cap=1024)
    r_search_act = FastInPlaceRolloutRunner(actor, max_batch=n_search_lanes, entity_limit=64, max_cap=1024)
    r_search_opp = FastInPlaceRolloutRunner(opp, max_batch=n_search_lanes, entity_limit=64, max_cap=1024)
    r_eval_act = FastInPlaceRolloutRunner(actor, max_batch=max_eval_lanes, entity_limit=64, max_cap=1024)
    r_eval_opp = FastInPlaceRolloutRunner(opp, max_batch=max_eval_lanes, entity_limit=64, max_cap=1024)

    methods = ("S0_RawActor", "S1_H20_8s", "S2_H60_24s", "S2_BlindPriv", "S3_Macro2Card_H60")
    scores_by_method: dict[str, list[float]] = {m: [] for m in methods}
    qwin_by_method: dict[str, list[float]] = {m: [] for m in methods}
    disagree_with_s0: dict[str, int] = {m: 0 for m in methods}
    latency_ms: dict[str, list[float]] = {"S1_H20_8s": [], "S2_H60_24s": [], "S3_Macro2Card_H60": []}
    root_clusters: list[str] = []
    root_fidelity_counts = {"high_fidelity": 0, "medium_fidelity": 0, "low_fidelity_diverged": 0}
    accepted_roots = 0

    try:
        for pl in raw_plans:
            if accepted_roots >= n_roots:
                break
            seat = int(pl["learner_seat"])
            opp_seat = 1 - seat
            root_env.vector.reset_env(
                0, int(pl["seed"]), pl["deck0"], pl["deck1"], pl["slots0"], pl["slots1"],
                towers=("King_PrincessTowers", "King_PrincessTowers"),
            )

            # Replay exact human prefix `0 .. cut_step - 1`, collecting prefix sequence for exact recurrent burn-in!
            pref_act_raw = []
            pref_opp_raw = []
            pref_act_m = []
            pref_opp_m = []
            aborted = False
            for st in range(int(pl["cut_step"])):
                if bool(root_env.dones[0]):
                    aborted = True
                    break
                r2d = root_env.observations[0].copy()
                m2d = root_env.masks[0].copy()
                pref_act_raw.append(r2d[seat])
                pref_opp_raw.append(r2d[opp_seat])
                pref_act_m.append(m2d[seat])
                pref_opp_m.append(m2d[opp_seat])
                a0 = int(pl["actions0"][st])
                a1 = int(pl["actions1"][st])
                if a0 > 0 and not m2d[0, a0]:
                    a0 = 0
                if a1 > 0 and not m2d[1, a1]:
                    a1 = 0
                root_env.vector.actions[0, 0] = a0
                root_env.vector.actions[0, 1] = a1
                root_env.vector.step_lanes([0])

            if aborted or bool(root_env.dones[0]) or len(pref_act_raw) < 20:
                continue

            root_raw2d = root_env.observations[0].copy()
            root_m2d = root_env.masks[0].copy()
            obs_root = root_raw2d[seat]
            leg_root = root_m2d[seat]
            elix_now = float(obs_root[S.H_ELIXIR]) / 10000.0
            legal_slots = sum(1 for sl in range(4) if leg_root[1 + sl * 576 : 1 + (sl + 1) * 576].any())
            if elix_now < 4.5 or legal_slots < 2:
                continue

            # Burn in Actor & Opponent static Turbo buffers step-by-step on prefix `0 .. cut_step - 1`, and E4 Critic in sequence!
            r_root_act.reset_all()
            r_root_opp.reset_all()
            one_valid = torch.ones((1,), dtype=torch.bool, device=device)
            half_u = torch.full((1,), 0.5, dtype=torch.float32, device=device)
            p_act_t = torch.as_tensor(np.stack(pref_act_raw), dtype=torch.int32, device=device)
            p_opp_t = torch.as_tensor(np.stack(pref_opp_raw), dtype=torch.int32, device=device)
            p_act_m_t = torch.as_tensor(np.stack(pref_act_m), dtype=torch.bool, device=device)
            p_opp_m_t = torch.as_tensor(np.stack(pref_opp_m), dtype=torch.bool, device=device)
            ha, ea, ema, hda = gpu_adapter(p_act_t, 64)
            ho, eo, emo, hdo = gpu_adapter(p_opp_t, 64)
            for p_i in range(len(pref_act_raw)):
                r_root_act.step_gpu(ha[p_i : p_i + 1], ea[p_i : p_i + 1], ema[p_i : p_i + 1], p_act_m_t[p_i : p_i + 1], hda[p_i : p_i + 1], one_valid, half_u, half_u)
                r_root_opp.step_gpu(ho[p_i : p_i + 1], eo[p_i : p_i + 1], emo[p_i : p_i + 1], p_opp_m_t[p_i : p_i + 1], hdo[p_i : p_i + 1], one_valid, half_u, half_u)

            ep_pref = p_opp_t[:, ep_idx].unsqueeze(0)  # [1, T_pref, P]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, _, act_mem = actor.forward_state(
                    ha.unsqueeze(0), ea.unsqueeze(0), ema.unsqueeze(0),
                    p_act_m_t.unsqueeze(0), hand_card_ids=hda.unsqueeze(0), compute_value=False,
                )
                _, crit_mem = critic.forward_state(
                    ha.unsqueeze(0), ea.unsqueeze(0), ema.unsqueeze(0),
                    enemy_priv=ep_pref,
                )

            # Evaluate Actor root policy logits at `cut_step`
            hr, er, emr, hdr = gpu_adapter(torch.as_tensor(obs_root[None], dtype=torch.int32, device=device), 64)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                root_dist, _, _ = actor.forward_state(
                    hr, er, emr,
                    torch.as_tensor(leg_root[None], dtype=torch.bool, device=device),
                    state=clone_memory(act_mem, device=device, detach=True, trim_gqa=True),
                    hand_card_ids=hdr, compute_value=False,
                )
            logp_root = root_dist.reshape(-1).float().cpu().numpy()

            cands_3 = _select_3_single_candidates(logp_root, leg_root)
            macro_4 = _select_4_macro_options(logp_root, leg_root, obs_root, schema)

            # --- SEARCH PHASE (14 forked lanes, seed_search) ---
            t_s0 = time.perf_counter()
            search_env.vector.fork_from_lane(root_env.vector, 0, list(range(n_search_lanes)))
            _broadcast_turbo_lane0(r_root_act, r_search_act, n_search_lanes)
            _broadcast_turbo_lane0(r_root_opp, r_search_opp, n_search_lanes)
            crit_mem_14 = stack_memories([clone_memory(crit_mem, device=device, detach=True, trim_gqa=True) for _ in range(n_search_lanes)])

            # Initialize macro state machines for options 3..6 (lanes 6..13)
            macro_states: list[dict[str, Any] | None] = [None] * n_search_lanes
            for m_i, pair in enumerate(macro_4):
                if pair is not None:
                    for rk in range(k_search):
                        ln = (3 + m_i) * k_search + rk
                        macro_states[ln] = {"phase": "play_first", "slot1": pair[0], "slot2": pair[1], "t1": 0}

            s_live = np.ones(n_search_lanes, dtype=bool)
            s_ret = np.zeros(n_search_lanes, dtype=np.float64)
            s_disc = np.ones(n_search_lanes, dtype=np.float64)
            phi_prev = np.full(n_search_lanes, _critic_aligned_potential(obs_root, schema, REWARD_CFG), dtype=np.float64)

            h_hist: list[torch.Tensor] = []
            e_hist: list[torch.Tensor] = []
            m_hist: list[torch.Tensor] = []
            ep_hist: list[torch.Tensor] = []

            # CRN per rollout replica `rk in 0..k_search-1` across all 7 options!
            s_gens = [torch.Generator(device=device) for _ in range(k_search)]
            for rk, g_k in enumerate(s_gens):
                g_k.manual_seed(500_000 + accepted_roots * 1009 + rk * 37)

            q_h20 = None
            t_h20_ms = 0.0

            for h_step in range(60):
                raw2d = search_env.observations.copy()
                m2d = search_env.masks.copy()
                if not s_live.all():
                    m2d[~s_live, :, 1:] = False
                    m2d[~s_live, :, 0] = True

                act_raw = raw2d[:, seat]
                opp_raw = raw2d[:, opp_seat]
                act_m = m2d[:, seat].copy()
                opp_m = m2d[:, opp_seat]

                # Apply macro pair mask on lanes 6..13 where macro state is active
                for ln in range(6, n_search_lanes):
                    st_m = macro_states[ln]
                    if s_live[ln] and st_m is not None and st_m["phase"] != "done":
                        st_m["armed_play"] = 0
                        st_m["armed_wait"] = False
                        _apply_pair_mask(schema, act_raw[ln], m2d[ln, seat], act_m[ln], st_m, h_step, 0, 576, 10000)

                act_t = torch.as_tensor(act_raw, dtype=torch.int32, device=device)
                opp_t = torch.as_tensor(opp_raw, dtype=torch.int32, device=device)
                hs, es, ems, hds = gpu_adapter(act_t, 64)
                hos, eos, emos, hdos = gpu_adapter(opp_t, 64)
                h_hist.append(hs)
                e_hist.append(es)
                m_hist.append(ems)
                ep_hist.append(opp_t[:, ep_idx])

                # Broadcast identical CRN uniforms across the 7 options for each replica `rk`!
                um1 = torch.empty((n_search_lanes,), device=device, dtype=torch.float32)
                ut1 = torch.empty((n_search_lanes,), device=device, dtype=torch.float32)
                um2 = torch.empty((n_search_lanes,), device=device, dtype=torch.float32)
                ut2 = torch.empty((n_search_lanes,), device=device, dtype=torch.float32)
                for rk, g_k in enumerate(s_gens):
                    r_u = torch.rand((4,), generator=g_k, device=device, dtype=torch.float32)
                    um1[rk::k_search] = r_u[0]
                    ut1[rk::k_search] = r_u[1]
                    um2[rk::k_search] = r_u[2]
                    ut2[rk::k_search] = r_u[3]

                val_t = torch.as_tensor(s_live, dtype=torch.bool, device=device)
                aa, _ = r_search_act.step_gpu(hs, es, ems, torch.as_tensor(act_m, dtype=torch.bool, device=device), hds, val_t, um1, ut1)
                ao, _ = r_search_opp.step_gpu(hos, eos, emos, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdos, val_t, um2, ut2)
                aa_np = aa.cpu().numpy()
                ao_np = ao.cpu().numpy()

                # Step 0 override for single-action candidates 0..2 (lanes 0..5)
                if h_step == 0:
                    for c_i, c_act in enumerate(cands_3):
                        for rk in range(k_search):
                            aa_np[c_i * k_search + rk] = int(c_act)

                # Advance macro state machine transitions when card 1 or card 2 is played
                for ln in range(6, n_search_lanes):
                    st_m = macro_states[ln]
                    if s_live[ln] and st_m is not None and st_m["phase"] != "done":
                        if st_m.get("armed_play") == 1 and 1 <= aa_np[ln] < 2305:
                            st_m["phase"] = "play_second"
                            st_m["t1"] = h_step
                        elif st_m.get("armed_play") == 2 and 1 <= aa_np[ln] < 2305:
                            st_m["phase"] = "done"

                acts_2d = np.zeros((n_search_lanes, 2), dtype=np.int32)
                acts_2d[:, seat] = aa_np
                acts_2d[:, opp_seat] = ao_np
                acts_2d[~s_live] = 0
                if s_live.any():
                    search_env.actions[:] = acts_2d
                    search_env.vector.step_lanes(np.flatnonzero(s_live))

                next_raw = search_env.observations
                dones_now = search_env.dones.astype(bool) & s_live
                win_col = schema.info["winner"]
                for ln in np.flatnonzero(s_live):
                    if dones_now[ln]:
                        w = int(search_env.infos[ln, win_col])
                        r_term = 1.0 if w == seat else (-1.0 if w == opp_seat else 0.0)
                        step_r = r_term - phi_prev[ln]
                        s_ret[ln] += s_disc[ln] * step_r
                        s_live[ln] = False
                    else:
                        phi_new = _critic_aligned_potential(next_raw[ln, seat], schema, REWARD_CFG)
                        step_r = GAMMA * phi_new - phi_prev[ln]
                        s_ret[ln] += s_disc[ln] * step_r
                        phi_prev[ln] = phi_new
                        s_disc[ln] *= GAMMA

                # Leaf evaluation at H=20 (step 19) for S1 (lanes 0..5)
                if h_step == 19:
                    q20_lanes = s_ret[:6].copy()
                    live6 = np.flatnonzero(s_live[:6])
                    if len(live6) > 0:
                        lf_t = torch.as_tensor(next_raw[live6, seat], dtype=torch.int32, device=device)
                        lf_opp_t = torch.as_tensor(next_raw[live6, opp_seat], dtype=torch.int32, device=device)
                        hl, el, eml, _ = gpu_adapter(lf_t, 64)
                        # Pad hl..ep to 14 rows for clean indexing
                        h_pad = torch.zeros_like(h_hist[-1]); h_pad[live6] = hl
                        e_pad = torch.zeros_like(e_hist[-1]); e_pad[live6] = el
                        m_pad = torch.zeros_like(m_hist[-1]); m_pad[live6] = eml
                        ep_pad = torch.zeros_like(ep_hist[-1]); ep_pad[live6] = lf_opp_t[:, ep_idx]
                        v_leaf = _eval_e4_leaf_sequence(
                            critic, crit_mem_14, h_hist + [h_pad], e_hist + [e_pad], m_hist + [m_pad], ep_hist + [ep_pad], live6, device
                        )
                        q20_lanes[live6] += s_disc[live6] * v_leaf
                    q_h20 = q20_lanes.reshape(3, k_search).mean(axis=1)
                    t_h20_ms = (time.perf_counter() - t_s0) * 1000.0 * (6.0 / 14.0)

            # Leaf evaluation at H=60 (step 59) for S2, S2_BlindPriv (lanes 0..5), and S3 (lanes 6..13)
            q60_priv_lanes = s_ret.copy()
            q60_blind_lanes = s_ret[:6].copy()
            live_all = np.flatnonzero(s_live)
            if len(live_all) > 0:
                lf_t = torch.as_tensor(search_env.observations[live_all, seat], dtype=torch.int32, device=device)
                lf_opp_t = torch.as_tensor(search_env.observations[live_all, opp_seat], dtype=torch.int32, device=device)
                hl, el, eml, _ = gpu_adapter(lf_t, 64)
                h_pad = torch.zeros_like(h_hist[-1]); h_pad[live_all] = hl
                e_pad = torch.zeros_like(e_hist[-1]); e_pad[live_all] = el
                m_pad = torch.zeros_like(m_hist[-1]); m_pad[live_all] = eml
                ep_pad = torch.zeros_like(ep_hist[-1]); ep_pad[live_all] = lf_opp_t[:, ep_idx]
                v_priv = _eval_e4_leaf_sequence(
                    critic, crit_mem_14, h_hist + [h_pad], e_hist + [e_pad], m_hist + [m_pad], ep_hist + [ep_pad], live_all, device
                )
                q60_priv_lanes[live_all] += s_disc[live_all] * v_priv

                live6_60 = np.flatnonzero(s_live[:6])
                if len(live6_60) > 0:
                    v_blind = _eval_e4_leaf_sequence(
                        critic, crit_mem_14, h_hist + [h_pad], e_hist + [e_pad], m_hist + [m_pad], None, live6_60, device
                    )
                    q60_blind_lanes[live6_60] += s_disc[live6_60] * v_blind

            tot_ms = (time.perf_counter() - t_s0) * 1000.0
            latency_ms["S1_H20_8s"].append(t_h20_ms)
            latency_ms["S2_H60_24s"].append(tot_ms * (6.0 / 14.0))
            latency_ms["S3_Macro2Card_H60"].append(tot_ms * (8.0 / 14.0))

            assert q_h20 is not None
            q_h60 = q60_priv_lanes[:6].reshape(3, k_search).mean(axis=1)
            q_h60_blind = q60_blind_lanes.reshape(3, k_search).mean(axis=1)
            q_macro60 = q60_priv_lanes[6:].reshape(4, k_search).mean(axis=1)

            c_s0 = cands_3[0]
            c_s1 = cands_3[int(np.argmax(q_h20))]
            c_s2 = cands_3[int(np.argmax(q_h60))]
            c_s2_b = cands_3[int(np.argmax(q_h60_blind))]
            m_s3 = macro_4[int(np.argmax(q_macro60))]

            # --- INDEPENDENT GROUND-TRUTH ROLLOUT EVALUATION (K_eval = 16, disjoint RNG seed!) ---
            # Map each method to a strategy spec: ("act", int_action) or ("macro", (slot1, slot2))
            strat_for_method: dict[str, tuple[str, Any]] = {
                "S0_RawActor": ("act", c_s0),
                "S1_H20_8s": ("act", c_s1),
                "S2_H60_24s": ("act", c_s2),
                "S2_BlindPriv": ("act", c_s2_b),
                "S3_Macro2Card_H60": ("act", c_s0) if m_s3 is None else ("macro", m_s3),
            }
            unique_strats: list[tuple[str, Any]] = []
            for st_spec in strat_for_method.values():
                if st_spec not in unique_strats:
                    unique_strats.append(st_spec)

            n_u = len(unique_strats)
            n_ev_lanes = n_u * k_eval
            eval_env.vector.fork_from_lane(root_env.vector, 0, list(range(n_ev_lanes)))
            _broadcast_turbo_lane0(r_root_act, r_eval_act, max_eval_lanes)
            _broadcast_turbo_lane0(r_root_opp, r_eval_opp, max_eval_lanes)

            ev_macro_states: list[dict[str, Any] | None] = [None] * n_ev_lanes
            for u_i, (kind_s, val_s) in enumerate(unique_strats):
                if kind_s == "macro":
                    for ek in range(k_eval):
                        ev_macro_states[u_i * k_eval + ek] = {"phase": "play_first", "slot1": val_s[0], "slot2": val_s[1], "t1": 0}

            ev_gens = [torch.Generator(device=device) for _ in range(k_eval)]
            for ek, g_e in enumerate(ev_gens):
                g_e.manual_seed(900_000 + accepted_roots * 2027 + ek * 53)

            ev_live = np.zeros(max_eval_lanes, dtype=bool)
            ev_live[:n_ev_lanes] = True
            ev_scores = np.full(n_ev_lanes, 0.5, dtype=np.float64)

            for e_step in range(MAX_EVAL_STEPS):
                if not ev_live[:n_ev_lanes].any():
                    break
                raw2d = eval_env.observations.copy()
                m2d = eval_env.masks.copy()
                act_raw = np.zeros((max_eval_lanes, raw2d.shape[-1]), dtype=np.int32)
                opp_raw = np.zeros((max_eval_lanes, raw2d.shape[-1]), dtype=np.int32)
                act_m = np.zeros((max_eval_lanes, m2d.shape[-1]), dtype=bool)
                opp_m = np.zeros((max_eval_lanes, m2d.shape[-1]), dtype=bool)
                act_m[:, 0] = True
                opp_m[:, 0] = True

                act_raw[:n_ev_lanes] = raw2d[:n_ev_lanes, seat]
                opp_raw[:n_ev_lanes] = raw2d[:n_ev_lanes, opp_seat]
                act_m[:n_ev_lanes] = m2d[:n_ev_lanes, seat]
                opp_m[:n_ev_lanes] = m2d[:n_ev_lanes, opp_seat]
                act_m[~ev_live, 1:] = False
                act_m[~ev_live, 0] = True
                opp_m[~ev_live, 1:] = False
                opp_m[~ev_live, 0] = True

                for ln in range(n_ev_lanes):
                    st_m = ev_macro_states[ln]
                    if ev_live[ln] and st_m is not None and st_m["phase"] != "done":
                        st_m["armed_play"] = 0
                        st_m["armed_wait"] = False
                        _apply_pair_mask(schema, act_raw[ln], m2d[ln, seat], act_m[ln], st_m, e_step, 0, 576, 10000)

                he, ee, eme, hde = gpu_adapter(torch.as_tensor(act_raw, dtype=torch.int32, device=device), 64)
                hoe, eoe, emoe, hdoe = gpu_adapter(torch.as_tensor(opp_raw, dtype=torch.int32, device=device), 64)

                um1 = torch.zeros((max_eval_lanes,), device=device, dtype=torch.float32)
                ut1 = torch.zeros((max_eval_lanes,), device=device, dtype=torch.float32)
                um2 = torch.zeros((max_eval_lanes,), device=device, dtype=torch.float32)
                ut2 = torch.zeros((max_eval_lanes,), device=device, dtype=torch.float32)
                for ek, g_e in enumerate(ev_gens):
                    r_u = torch.rand((4,), generator=g_e, device=device, dtype=torch.float32)
                    for u_i in range(n_u):
                        um1[u_i * k_eval + ek] = r_u[0]
                        ut1[u_i * k_eval + ek] = r_u[1]
                        um2[u_i * k_eval + ek] = r_u[2]
                        ut2[u_i * k_eval + ek] = r_u[3]

                val_t = torch.as_tensor(ev_live, dtype=torch.bool, device=device)
                aa, _ = r_eval_act.step_gpu(he, ee, eme, torch.as_tensor(act_m, dtype=torch.bool, device=device), hde, val_t, um1, ut1)
                ao, _ = r_eval_opp.step_gpu(hoe, eoe, emoe, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdoe, val_t, um2, ut2)
                aa_np = aa.cpu().numpy()[:n_ev_lanes]
                ao_np = ao.cpu().numpy()[:n_ev_lanes]

                if e_step == 0:
                    for u_i, (kind_s, val_s) in enumerate(unique_strats):
                        if kind_s == "act":
                            aa_np[u_i * k_eval : (u_i + 1) * k_eval] = int(val_s)

                for ln in range(n_ev_lanes):
                    st_m = ev_macro_states[ln]
                    if ev_live[ln] and st_m is not None and st_m["phase"] != "done":
                        if st_m.get("armed_play") == 1 and 1 <= aa_np[ln] < 2305:
                            st_m["phase"] = "play_second"
                            st_m["t1"] = e_step
                        elif st_m.get("armed_play") == 2 and 1 <= aa_np[ln] < 2305:
                            st_m["phase"] = "done"

                acts_ev = np.zeros((max_eval_lanes, 2), dtype=np.int32)
                acts_ev[:n_ev_lanes, seat] = aa_np
                acts_ev[:n_ev_lanes, opp_seat] = ao_np
                acts_ev[~ev_live] = 0
                eval_env.vector.actions[:] = acts_ev
                eval_env.vector.step_lanes(np.flatnonzero(ev_live[:n_ev_lanes]))

                newly_done = eval_env.dones[:n_ev_lanes].astype(bool) & ev_live[:n_ev_lanes]
                if newly_done.any():
                    win_col = schema.info["winner"]
                    for ln in np.flatnonzero(newly_done):
                        w = int(eval_env.infos[ln, win_col])
                        ev_scores[ln] = 1.0 if w == seat else (0.0 if w == opp_seat else 0.5)
                        ev_live[ln] = False

            strat_mean_score = {}
            for u_i, st_spec in enumerate(unique_strats):
                strat_mean_score[st_spec] = float(ev_scores[u_i * k_eval : (u_i + 1) * k_eval].mean())

            s0_spec = strat_for_method["S0_RawActor"]
            for m in methods:
                sp = strat_for_method[m]
                sc = strat_mean_score[sp]
                scores_by_method[m].append(sc)
                qwin_by_method[m].append(2.0 * sc - 1.0)
                if sp != s0_spec:
                    disagree_with_s0[m] += 1

            root_clusters.append(str(pl["csig"]))
            ft = str(pl.get("fidelity_tier", "high_fidelity"))
            root_fidelity_counts[ft] = root_fidelity_counts.get(ft, 0) + 1
            accepted_roots += 1
            if accepted_roots % 8 == 0 or accepted_roots == n_roots:
                print(
                    f"[SearchBench {accepted_roots}/{n_roots}] "
                    + " | ".join(f"{m}={100*np.mean(scores_by_method[m]):.2f}%" for m in methods),
                    flush=True,
                )
    finally:
        root_env.close()
        search_env.close()
        eval_env.close()

    summary_methods = {}
    for m in methods:
        summary_methods[m] = {
            "win_score_rate_cluster_ci": _cluster_bootstrap_ci(scores_by_method[m], root_clusters),
            "win_score_rate_root_ci": _paired_bootstrap_ci(scores_by_method[m]),
            "mean_Q_win": round(float(np.mean(qwin_by_method[m])), 4),
            "disagree_roots_vs_S0": f"{disagree_with_s0[m]}/{accepted_roots}",
            "disagree_rate_vs_S0": round(disagree_with_s0[m] / max(1, accepted_roots), 4),
            "mean_latency_ms_per_root": round(float(np.mean(latency_ms[m])), 1) if m in latency_ms else 0.0,
        }

    paired = {
        "S1_H20_vs_S0_Raw_cluster": _cluster_bootstrap_ci(scores_by_method["S1_H20_8s"], root_clusters, scores_by_method["S0_RawActor"], seed=20269101),
        "S2_H60_vs_S0_Raw_cluster": _cluster_bootstrap_ci(scores_by_method["S2_H60_24s"], root_clusters, scores_by_method["S0_RawActor"], seed=20269102),
        "S2_H60_vs_S1_H20_cluster": _cluster_bootstrap_ci(scores_by_method["S2_H60_24s"], root_clusters, scores_by_method["S1_H20_8s"], seed=20269103),
        "S2_Priv_vs_S2_BlindPriv_Bug2_cluster": _cluster_bootstrap_ci(scores_by_method["S2_H60_24s"], root_clusters, scores_by_method["S2_BlindPriv"], seed=20269104),
        "S3_Macro2Card_vs_S0_Raw_cluster": _cluster_bootstrap_ci(scores_by_method["S3_Macro2Card_H60"], root_clusters, scores_by_method["S0_RawActor"], seed=20269105),
    }

    payload = {
        "benchmark": "Zero_Training_Omniscient_Counterfactual_Search_v2_ClusterFidelityGated",
        "ppo_ckpt": str(ppo_ckpt),
        "opp_ckpt": str(opp_ckpt),
        "n_roots": accepted_roots,
        "n_unique_source_matches": len(set(root_clusters)),
        "root_fidelity_strata": root_fidelity_counts,
        "k_search": k_search,
        "k_eval_independent": k_eval,
        "total_independent_eval_games_equivalent": accepted_roots * k_eval,
        "bugs_fixed": [
            "E4 critic.use_multi_head_critic=True + tower_phi_weights=(0.15, 0.20, 0.15)",
            "Real enemy_priv passed during prefix burn-in & leaf forward_state",
            "GAMMA=0.9997 + RewardConfig(0.15, 0.20, 0.15) exact potential cancellation",
            "Independent RNG seed K_eval=16 full-to-terminal evaluation (never internal Q)",
        ],
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "methods": summary_methods,
        "paired_comparisons": paired,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ppo-ckpt", type=Path, required=True)
    ap.add_argument("--opp-ckpt", type=Path, default=Path("/content/crrl_training/runs/seed_u2396_readonly/opponents/opponent_u2080.safetensors"))
    ap.add_argument("--dataset", type=Path, default=Path("/content/crrl_training/datasets/human_replays_8tick_v1"))
    ap.add_argument("--n-roots", type=int, default=64)
    ap.add_argument("--k-search", type=int, default=2)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = run_zero_training_search_benchmark(
        args.ppo_ckpt,
        args.opp_ckpt,
        args.dataset,
        n_roots=args.n_roots,
        k_search=args.k_search,
        k_eval=args.k_eval,
        out_json=args.out,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
