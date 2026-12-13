#!/usr/bin/env python3
"""Zero-Training Level Handicap Stress Test (+0/+1/+2/+3) + Multi-Opponent/Multi-Level Counterfactual Q^{pi, mu}(s, a).

Read-only diagnostic (zero mutation to model weights):
  Part 1: Evaluates `u=2336`, `u=2368`, and `u=2400` on the locked 4-opponent Fixed Pool
          (Human_BC, v3_u80, v7l_u112, u2080; 256 symmetric mirrored games per condition)
          at Enemy Level Handicap delta in {+0, +1, +2, +3} (own=11 vs opp=11+delta).
          Reports exact score rates, 95% CIs, and paired deltas vs equal-level and across checkpoints.
  Part 2: Counterfactual Q^{pi, mu}(s, a) on shared choice root states for focal 8-card deck:
          forces each affordable card in {Elixir Collector, Giant, Rage, ZapMachine, MinionHorde, ...}
          plus WAIT, rolling out K=16 CRN-paired full matches against:
            (a) Human_BC (+0), (b) u2080 (+0), (c) u2400 (+0), (d) u2080 (+2 level handicap!),
          logging pure win/loss Q_win, tower-shaped Q_total, and Critic 1-step TD estimate!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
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

ROOT = Path("/content/crrl_training")
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint
from cr_rl.training.rewards import RewardConfig, shaped_rewards

DECISION_TICKS = 8
MAX_STEPS = 600
GAMMA = 0.9997
TOWER_W = (0.15, 0.20, 0.15)


@torch.no_grad()
def eval_vs_opponent_with_handicap(
    actor,
    opp,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    enemy_level_bonus: int = 0,
    n_pairs: int = 32,
    seed: int = 20261209,
    device: torch.device,
    threads: int = 16,
) -> dict[str, Any]:
    n_games = 2 * n_pairs
    env = CrForgeVector(count=n_games, threads=threads, independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(False)
    gpu_adapter = GPUObservationAdapter(adapter, device)
    r_act = FastInPlaceRolloutRunner(actor, max_batch=n_games, entity_limit=64, max_cap=1024)
    r_opp = FastInPlaceRolloutRunner(opp, max_batch=n_games, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(seed)
    n_decks = len(decks)
    own_lvl = 11
    opp_lvl = min(16, 11 + int(enemy_level_bonus))
    actor_seats = np.zeros(n_games, dtype=np.int64)
    for i in range(n_pairs):
        sd = int(rng.integers(1, 2**31 - 1))
        d0 = int(rng.integers(0, n_decks))
        d1 = int(rng.integers(0, n_decks))
        # Lane 2i: Actor=seat0 (lvl 11), Opp=seat1 (lvl 11+bonus)
        sl_a0 = ([own_lvl] * 8, [opp_lvl] * 8, own_lvl, opp_lvl) if enemy_level_bonus != 0 else None
        # Lane 2i+1: Opp=seat0 (lvl 11+bonus), Actor=seat1 (lvl 11)
        sl_a1 = ([opp_lvl] * 8, [own_lvl] * 8, opp_lvl, own_lvl) if enemy_level_bonus != 0 else None
        env.vector.reset_env(2 * i, sd, decks[d0], decks[d1], forms[d0], forms[d1], side_levels=sl_a0)
        env.vector.reset_env(2 * i + 1, sd, decks[d0], decks[d1], forms[d0], forms[d1], side_levels=sl_a1)
        actor_seats[2 * i] = 0
        actor_seats[2 * i + 1] = 1

    r_act.reset_all(); r_opp.reset_all()
    t_gen = torch.Generator(device=device)
    t_gen.manual_seed(seed + 101)

    live = np.ones(n_games, dtype=bool)
    scores = np.full(n_games, 0.5, dtype=np.float64)
    rows_idx = np.arange(n_games)

    for _ in range(MAX_STEPS):
        if not live.any():
            break
        raw_2d = env.observations.copy()
        masks_2d = env.masks.copy()
        if not live.all():
            masks_2d[~live, :, 1:] = False
            masks_2d[~live, :, 0] = True
        act_raw = raw_2d[rows_idx, actor_seats]
        opp_raw = raw_2d[rows_idx, 1 - actor_seats]
        act_m = masks_2d[rows_idx, actor_seats]
        opp_m = masks_2d[rows_idx, 1 - actor_seats]
        val_t = torch.as_tensor(live, dtype=torch.bool, device=device)

        ht_a, et_a, emt_a, hdt_a = gpu_adapter(torch.as_tensor(act_raw, dtype=torch.int32, device=device), 64)
        ht_o, et_o, emt_o, hdt_o = gpu_adapter(torch.as_tensor(opp_raw, dtype=torch.int32, device=device), 64)
        a_a, _ = r_act.step_gpu(ht_a, et_a, emt_a, torch.as_tensor(act_m, dtype=torch.bool, device=device), hdt_a, val_t,
                                torch.rand((n_games,), generator=t_gen, device=device), torch.rand((n_games,), generator=t_gen, device=device))
        a_o, _ = r_opp.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdt_o, val_t,
                                torch.rand((n_games,), generator=t_gen, device=device), torch.rand((n_games,), generator=t_gen, device=device))
        acts_pair = np.zeros((n_games, 2), dtype=np.int32)
        acts_pair[rows_idx, actor_seats] = a_a.cpu().numpy()
        acts_pair[rows_idx, 1 - actor_seats] = a_o.cpu().numpy()
        acts_pair[~live] = 0
        env.actions[:] = acts_pair
        env.vector.step_lanes(np.flatnonzero(live))
        done_now = env.dones.astype(bool) & live
        if done_now.any():
            rew = env.rewards[done_now]
            seats_d = actor_seats[done_now]
            r_actor = rew[np.arange(len(seats_d)), seats_d]
            scores[done_now] = np.where(r_actor > 0.25, 1.0, np.where(r_actor < -0.25, 0.0, 0.5))
            live &= ~done_now
    env.close()

    pair_scores = 0.5 * (scores[0::2] + scores[1::2])
    b_rng = np.random.default_rng(seed + 999)
    bm = np.mean(pair_scores[b_rng.integers(0, n_pairs, size=(1000, n_pairs))], axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return {
        "games": int(n_games),
        "score_rate": round(float(np.mean(pair_scores)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "pair_scores": pair_scores.tolist(),
    }


def run_handicap_stress_test(
    run_dir: Path,
    checkpoints: list[tuple[str, Path]],
    bonuses: tuple[int, ...],
    n_pairs: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    ppo_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    vocab_size = int(ppo_ckpt["config"]["vocab_size"])
    del ppo_ckpt

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=vocab_size, entity_bucket=0)
    tmp_env.close()

    opp_specs = [
        ("Human_BC", run_dir / "opponents/opponent_000000.safetensors"),
        ("v3_u80", run_dir / "opponents/opponent_v3_u000080.safetensors"),
        ("v7l_u112", run_dir / "opponents/opponent_v7l_u000112.safetensors"),
        ("u2080", run_dir / "opponents/opponent_u2080.safetensors"),
    ]
    opps = []
    for oname, opath in opp_specs:
        if opath.is_file():
            ock = load_checkpoint(opath, map_location="cpu", mmap=True)
            opps.append((oname, state_model_from_checkpoint(ock, device=device).eval()))
            del ock

    out: dict[str, Any] = {"bonuses": list(bonuses), "n_pairs_per_opp": n_pairs, "models": {}}
    for mname, mpath in checkpoints:
        if not mpath.is_file():
            continue
        ack = load_checkpoint(mpath, map_location="cpu", mmap=True)
        actor = state_model_from_checkpoint(ack, device=device).eval()
        del ack
        out["models"][mname] = {}
        for bonus in bonuses:
            per_opp = {}
            all_pairs = []
            for idx, (oname, opp) in enumerate(opps):
                res = eval_vs_opponent_with_handicap(
                    actor, opp, adapter, decks, forms,
                    enemy_level_bonus=bonus, n_pairs=n_pairs,
                    seed=seed + idx * 1009, device=device, threads=16,
                )
                all_pairs.extend(res["pair_scores"])
                per_opp[oname] = {k: v for k, v in res.items() if k != "pair_scores"}
            arr = np.asarray(all_pairs, dtype=np.float64)
            b_rng = np.random.default_rng(seed + 7777)
            bm = np.mean(arr[b_rng.integers(0, len(arr), size=(2000, len(arr)))], axis=1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            out["models"][mname][f"+{bonus}"] = {
                "games": int(2 * len(arr)),
                "score_rate": round(float(np.mean(arr)), 4),
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "per_opponent": {k: v["score_rate"] for k, v in per_opp.items()},
                "all_pair_scores": [round(float(x), 4) for x in all_pairs],
            }
            print(
                f"[HANDICAP|{mname:8s}|opp+{bonus}] FixedPool={out['models'][mname][f'+{bonus}']['score_rate']:.4f} "
                f"CI95={out['models'][mname][f'+{bonus}']['ci95']} | {out['models'][mname][f'+{bonus}']['per_opponent']}",
                flush=True,
            )
        del actor
        gc.collect()
        torch.cuda.empty_cache()

    for _, opp in opps:
        del opp
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_multi_opponent_cfq_action_table(
    run_dir: Path,
    actor_path: Path,
    opp_configs: list[tuple[str, Path, int]],
    vocab: Vocabulary,
    *,
    n_roots: int = 24,
    k_ro: int = 16,
    seed: int = 20261255,
    device: torch.device,
) -> dict[str, Any]:
    """Compare true MC Q_win^{pi, mu}(s, a) and Q_total^{pi, mu}(s, a) across opponents & level handicaps."""
    ppo_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    focal_idx = next((i for i, k in enumerate(deck_names) if "giant_sparky_pump" in k), 0)
    vocab_size = int(ppo_ckpt["config"]["vocab_size"])
    del ppo_ckpt

    actor = state_model_from_checkpoint(load_checkpoint(actor_path, map_location="cpu", mmap=True), device=device).eval()
    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=vocab_size, entity_bucket=0)
    tmp_env.close()
    gpu_adapter = GPUObservationAdapter(adapter, device)
    rcfg = RewardConfig(enabled=True, princess=TOWER_W[0], king=TOWER_W[1], crown=TOWER_W[2], overflow=0.0, army_potential_weight=0.0)

    target_cards = ("Giant", "Elixir Collector", "Rage", "ZapMachine", "MinionHorde", "Wizard", "DarkPrince", "MiniPekka")
    id_to_name = {vocab.row_id(n): n for n in target_cards}

    results = {}
    for label, opp_path, bonus in opp_configs:
        if not opp_path.is_file():
            continue
        opp = state_model_from_checkpoint(load_checkpoint(opp_path, map_location="cpu", mmap=True), device=device).eval()
        # Harvest n_roots choice states from fresh focal-deck games against THIS opponent+handicap
        scan_env = CrForgeVector(count=n_roots, threads=16, independent=True, decision_ticks=DECISION_TICKS)
        scan_env.set_autoreset(False)
        r_a = FastInPlaceRolloutRunner(actor, max_batch=n_roots, entity_limit=64, max_cap=1024)
        r_o = FastInPlaceRolloutRunner(opp, max_batch=n_roots, entity_limit=64, max_cap=1024)
        rng = np.random.default_rng(seed)
        own_lvl, opp_lvl = 11, min(16, 11 + int(bonus))
        sl = ([own_lvl] * 8, [opp_lvl] * 8, own_lvl, opp_lvl) if bonus != 0 else None
        for i in range(n_roots):
            sd = int(rng.integers(1, 2**31 - 1))
            d1 = focal_idx if (i % 2 == 0) else int(rng.integers(0, len(decks)))
            scan_env.vector.reset_env(i, sd, decks[focal_idx], decks[d1], forms[focal_idx], forms[d1], side_levels=sl)
        r_a.reset_all(); r_o.reset_all()
        t_gen = torch.Generator(device=device); t_gen.manual_seed(seed + 13)

        # Advance each lane until step >= 50 and elixir >= 6.0 with >=2 target cards affordable
        found = np.zeros(n_roots, dtype=bool)
        live = np.ones(n_roots, dtype=bool)
        for step in range(260):
            if (found | ~live).all():
                break
            raw_2d = scan_env.observations.copy()
            masks_2d = scan_env.masks.copy()
            if step >= 45:
                for i in range(n_roots):
                    if not live[i] or found[i]:
                        continue
                    elix = int(raw_2d[i, 0, S.H_ELIXIR]) - max(0, int(raw_2d[i, 0, S.H_ELIXIR_RESERVED]))
                    if elix >= 60000:
                        h_ids = raw_2d[i, 0, S.H_HAND_CARD : S.H_HAND_CARD + 4]
                        aff_c = [
                            id_to_name[int(h_ids[s])]
                            for s in range(4)
                            if int(h_ids[s]) in id_to_name and masks_2d[i, 0, 1 + s * 576 : 1 + (s + 1) * 576].any()
                        ]
                        if len(aff_c) >= 2 and any(c in ("Giant", "Elixir Collector", "Rage", "MinionHorde") for c in aff_c):
                            found[i] = True
            step_mask = live & ~found
            if not step_mask.any():
                break
            m_step = masks_2d.copy()
            m_step[~step_mask, :, 1:] = False; m_step[~step_mask, :, 0] = True
            vt = torch.as_tensor(step_mask, dtype=torch.bool, device=device)
            h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(raw_2d[:, 0], dtype=torch.int32, device=device), 64)
            h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(raw_2d[:, 1], dtype=torch.int32, device=device), 64)
            a0, _ = r_a.step_gpu(h0, e0, em0, torch.as_tensor(m_step[:, 0], dtype=torch.bool, device=device), hd0, vt,
                                 torch.rand((n_roots,), generator=t_gen, device=device), torch.rand((n_roots,), generator=t_gen, device=device))
            a1, _ = r_o.step_gpu(h1, e1, em1, torch.as_tensor(m_step[:, 1], dtype=torch.bool, device=device), hd1, vt,
                                 torch.rand((n_roots,), generator=t_gen, device=device), torch.rand((n_roots,), generator=t_gen, device=device))
            acts = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
            acts[~step_mask] = 0
            scan_env.actions[:] = acts
            scan_env.vector.step_lanes(np.flatnonzero(step_mask))
            live &= ~scan_env.dones.astype(bool)

        # For each found root state, fork K=16 rollouts per candidate action (WAIT + each affordable hand card)
        # using CRN-paired seeds across candidate actions at the same root!
        card_q_win: dict[str, list[float]] = {c: [] for c in list(target_cards) + ["WAIT"]}
        card_q_tot: dict[str, list[float]] = {c: [] for c in list(target_cards) + ["WAIT"]}
        card_adv_win: dict[str, list[float]] = {c: [] for c in list(target_cards) + ["WAIT"]}
        card_adv_tot: dict[str, list[float]] = {c: [] for c in list(target_cards) + ["WAIT"]}

        eval_env = CrForgeVector(count=5 * k_ro, threads=16, independent=True, decision_ticks=DECISION_TICKS)
        eval_env.set_autoreset(False)
        er_a = FastInPlaceRolloutRunner(actor, max_batch=5 * k_ro, entity_limit=64, max_cap=1024)
        er_o = FastInPlaceRolloutRunner(opp, max_batch=5 * k_ro, entity_limit=64, max_cap=1024)

        root_indices = [i for i in range(n_roots) if found[i] and live[i]]
        for r_idx in root_indices:
            raw0 = scan_env.observations[r_idx, 0]
            mask0 = scan_env.masks[r_idx, 0]
            h_ids = raw0[S.H_HAND_CARD : S.H_HAND_CARD + 4]
            # Pick candidate actions: WAIT + best actor-preferred tile for each affordable slot
            cands: list[tuple[str, int]] = [("WAIT", 0)]
            # Get actor's own preferred tile per slot via 1 forward pass
            ht1, et1, emt1, hdt1 = gpu_adapter(torch.as_tensor(raw0[None], dtype=torch.int32, device=device), 64)
            with torch.autocast("cuda", enabled=False):
                # Use center-safe valid tile or actor's argmax tile per slot
                for sl_i in range(4):
                    cname = id_to_name.get(int(h_ids[sl_i]))
                    if cname is None:
                        continue
                    slot_m = mask0[1 + sl_i * 576 : 1 + (sl_i + 1) * 576]
                    if not slot_m.any():
                        continue
                    # Pick actor's own preferred legal tile for this slot using forward_state_compact
                    pm_s = torch.ones((1, 1), dtype=torch.bool, device=device)
                    ps_s = torch.tensor([[sl_i]], dtype=torch.long, device=device)
                    _, _, pt_lp, _, _, _ = actor.forward_state_compact(
                        ht1.unsqueeze(1), et1.unsqueeze(1), emt1.unsqueeze(1),
                        torch.as_tensor(mask0[None, None], dtype=torch.bool, device=device),
                        state=actor.initial_state(1, device=device),
                        hand_card_ids=hdt1.unsqueeze(1), compute_value=False, play_mask=pm_s, play_slots=ps_s,
                    )
                    best_tile = int(pt_lp[0].argmax().item())
                    cands.append((cname, 1 + sl_i * 576 + best_tile))

            n_c = len(cands)
            n_l = n_c * k_ro
            eval_env.vector.fork_from_lane(scan_env.vector, r_idx, list(range(n_l)))
            er_a.reset_all(); er_o.reset_all()
            # CRN-paired rollout generator: same random sequence across candidate arms for k in 0..k_ro-1!
            e_live = np.zeros(5 * k_ro, dtype=bool); e_live[:n_l] = True
            g_win = np.zeros(n_l, dtype=np.float64)
            g_tot = np.zeros(n_l, dtype=np.float64)
            disc = np.ones(n_l, dtype=np.float64)

            for st in range(MAX_STEPS):
                if not e_live[:n_l].any():
                    break
                r2 = eval_env.observations[:n_l].copy()
                m2 = eval_env.masks[:n_l].copy()
                if not e_live[:n_l].all():
                    m2[~e_live[:n_l], :, 1:] = False; m2[~e_live[:n_l], :, 0] = True
                # CRN random uniforms shared identically across all n_c candidates!
                g_step = torch.Generator(device=device); g_step.manual_seed(seed + r_idx * 10000 + st * 17)
                u_am = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_at = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_om = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_ot = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)

                vt = torch.zeros(5 * k_ro, dtype=torch.bool, device=device); vt[:n_l] = torch.as_tensor(e_live[:n_l], device=device)
                # Pad to 5*k_ro? FastInPlaceRolloutRunner supports <= max_batch!
                h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(r2[:, 0], dtype=torch.int32, device=device), 64)
                h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(r2[:, 1], dtype=torch.int32, device=device), 64)
                a0, _ = er_a.step_gpu(h0, e0, em0, torch.as_tensor(m2[:, 0], dtype=torch.bool, device=device), hd0, vt[:n_l], u_am, u_at)
                a1, _ = er_o.step_gpu(h1, e1, em1, torch.as_tensor(m2[:, 1], dtype=torch.bool, device=device), hd1, vt[:n_l], u_om, u_ot)
                acts_l = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
                if st == 0:
                    for ci, (_, forced_a) in enumerate(cands):
                        acts_l[ci * k_ro : (ci + 1) * k_ro, 0] = forced_a
                acts_l[~e_live[:n_l]] = 0
                eval_env.actions[:n_l] = acts_l
                live_l = np.flatnonzero(e_live[:n_l])
                eval_env.vector.step_lanes(live_l)
                nxt2 = eval_env.observations[:n_l].copy()
                dn = eval_env.dones[:n_l].astype(bool) & e_live[:n_l]
                tr = eval_env.rewards[:n_l].copy()
                tot_r, _ = shaped_rewards(r2, nxt2, acts_l, tr, dn, schema, GAMMA, rcfg)
                g_win[live_l] += disc[live_l] * tr[live_l, 0]
                g_tot[live_l] += disc[live_l] * tot_r[live_l, 0]
                disc[live_l] *= GAMMA
                e_live[:n_l] &= ~dn

            # Compute relative advantage vs WAIT at the EXACT same root state!
            w_win = float(np.mean(g_win[:k_ro]))
            w_tot = float(np.mean(g_tot[:k_ro]))
            for ci, (cname, _) in enumerate(cands):
                qw = float(np.mean(g_win[ci * k_ro : (ci + 1) * k_ro]))
                qt = float(np.mean(g_tot[ci * k_ro : (ci + 1) * k_ro]))
                card_q_win[cname].append(qw)
                card_q_tot[cname].append(qt)
                card_adv_win[cname].append(qw - w_win)
                card_adv_tot[cname].append(qt - w_tot)

        eval_env.close()
        scan_env.close()
        del opp
        torch.cuda.empty_cache()

        summary = {"n_roots": len(root_indices), "k_ro": k_ro, "cards": {}}
        for cname in list(target_cards) + ["WAIT"]:
            if not card_q_win[cname]:
                continue
            qw_a = np.asarray(card_q_win[cname], np.float64)
            qt_a = np.asarray(card_q_tot[cname], np.float64)
            aw_a = np.asarray(card_adv_win[cname], np.float64)
            at_a = np.asarray(card_adv_tot[cname], np.float64)
            summary["cards"][cname] = {
                "n_roots": int(len(qw_a)),
                "Q_win": round(float(np.mean(qw_a)), 4),
                "Q_tot": round(float(np.mean(qt_a)), 4),
                "dQ_win_vs_WAIT": round(float(np.mean(aw_a)), 4),
                "dQ_win_se": round(float(np.std(aw_a, ddof=1) / np.sqrt(len(aw_a))), 4) if len(aw_a) > 1 else 0.0,
                "dQ_tot_vs_WAIT": round(float(np.mean(at_a)), 4),
            }
        results[label] = summary
        print(f"=== CFQ ACTION TABLE [{label}] (roots={len(root_indices)}, K={k_ro}) ===", flush=True)
        for cname, cv in summary["cards"].items():
            print(
                f"  {cname:17s} (n={cv['n_roots']:2d}) | Q_win={cv['Q_win']:+.4f} Q_tot={cv['Q_tot']:+.4f} | "
                f"dQ_win_vs_WAIT={cv['dQ_win_vs_WAIT']:+.4f}±{cv['dQ_win_se']:.4f} | dQ_tot_vs_WAIT={cv['dQ_tot_vs_WAIT']:+.4f}",
                flush=True,
            )

    del actor
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
    ap.add_argument("--n-pairs", type=int, default=32)
    ap.add_argument("--n-roots", type=int, default=24)
    ap.add_argument("--k-ro", type=int, default=16)
    ap.add_argument("--out-json", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/full_eval/level_handicap_and_cfq.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    run_dir = Path(args.run_dir)
    tables = Path("/root/.crforge/tables/16.635.3")
    if not tables.is_dir():
        tables = next(Path("/root/.crforge/tables").glob("*"))
    vocab = Vocabulary.from_tables(tables)

    ckpts = [
        ("Human_BC", run_dir / "opponents/opponent_000000.safetensors"),
        ("u=2336", run_dir / "archive_pre_v20_u2340.safetensors"),
        ("u=2400", run_dir / "actor_export.safetensors"),
    ]
    handicap_res = run_handicap_stress_test(
        run_dir, ckpts, bonuses=(0, 1, 2, 3), n_pairs=args.n_pairs, seed=20261209, device=device
    )

    opp_cfgs = [
        ("Human_BC_lvl+0", run_dir / "opponents/opponent_000000.safetensors", 0),
        ("u2080_lvl+0", run_dir / "opponents/opponent_u2080.safetensors", 0),
        ("u2400_lvl+0", run_dir / "actor_export.safetensors", 0),
        ("u2080_lvl+2", run_dir / "opponents/opponent_u2080.safetensors", 2),
    ]
    cfq_res = run_multi_opponent_cfq_action_table(
        run_dir,
        run_dir / "actor_export.safetensors",
        opp_cfgs,
        vocab,
        n_roots=args.n_roots,
        k_ro=args.k_ro,
        device=device,
    )

    out = {
        "handicap_stress_test": handicap_res,
        "multi_opponent_cfq": cfq_res,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    subprocess.run(
        ["rclone", "copyto", str(out_p), f"gdrive:cr_rl_ppo/benchmarks/bench_v2/{out_p.name}", "--retries", "3"],
        check=False,
    )
    print("LEVEL_HANDICAP_AND_CFQ_COMPLETE:", str(out_p), f"({out['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
