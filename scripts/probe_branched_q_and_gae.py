#!/usr/bin/env python3
"""Paired-CRN K=32 Action-Branched Q^pi(s,a), Noise-Stripped V^pi(s) EV, and GAE(lambda) Benchmark.

Directly leverages CrForgeVector's native binary state cloning (`fork_from_lane`) and
StateActorCritic's Common Random Numbers (`step_sample_crn`) on live `ppo_latest.safetensors`
to answer three ground-truth questions without single-trajectory MC noise confounding:
  1. Bank B (30 unbiased Early / Mid / Late states x K=32 full-game rollouts = 960 games):
     What is V19 Critic's true noise-reduced EV(V_phi, V_MC32), Pearson r, Spearman rho,
     calibration slope, and noise-ceiling-corrected EV* compared against single-rollout (K=1) EV?
  2. Bank A (20 stratified rare-tactical states x 3 arms [a_good, a_bad, a_pi] x K=32 paired-CRN
     full-game rollouts = 1,920 games):
     On rare tactical choices (bridge Wizard vs MinionHorde/MiniPekka, Balloon vs AntiAir/GroundOnly,
     Heavy Tank vs HighDPS/Passive, Calm 5e Banking vs Premature Bridge Dump), what is the exact
     counterfactual Q^pi(s, a_good) - Q^pi(s, a_bad), and how often does single-trajectory GAE(lambda)
     for lambda in {0.0, 0.50, 0.75, 0.85, 0.90, 0.92, 0.95, 0.975, 1.0} falsely assign POSITIVE
     advantage (A > 0) to a tactical blunder?
  3. Short-horizon VinePPO feasibility: how accurately does an H-step (H in {8, 12, 20}, K in {4, 8})
     Critic-bootstrapped paired-CRN branch Q_{H,K}(s,a) match full-game K=32 Q_MC32(s,a)?
"""
from __future__ import annotations

import argparse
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
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx14g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, resolve_checkpoint_path
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.state_policy import (
    enemy_priv_indices,
    reserve_step_memory,
    slice_memory,
    stack_memories,
    state_model_from_checkpoint,
    state_value_model_from_checkpoint,
)
from cr_rl.models.unit_physics_v4 import get_unit_physics_tensors, get_unit_worth_tensor
from cr_rl.training.rewards import RewardConfig, shaped_rewards


GAMMA = 0.9997
DECISION_TICKS = 8
LAMBDAS = (0.0, 0.50, 0.75, 0.85, 0.90, 0.92, 0.95, 0.975, 1.0)


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks in pure NumPy (zero scipy dependency)."""
    arr = np.asarray(a, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_a = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    vx = float(np.var(x))
    vy = float(np.var(y))
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = float(np.mean((x - np.mean(x)) * (y - np.mean(y))))
    return float(cov / np.sqrt(vx * vy))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _pearson(_rankdata_avg(x), _rankdata_avg(y))


def _ev_metrics(y_pred: np.ndarray, y_true: np.ndarray, within_var: np.ndarray | None = None, k_rollouts: int = 1) -> dict[str, float]:
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_t = np.asarray(y_true, dtype=np.float64)
    err = y_p - y_t
    var_t = float(np.var(y_t))
    var_p = float(np.var(y_p))
    ev = float(1.0 - np.var(y_t - y_p) / var_t) if var_t > 1e-12 else float("nan")
    cov = float(np.mean((y_t - np.mean(y_t)) * (y_p - np.mean(y_p))))
    slope = float(cov / var_p) if var_p > 1e-12 else float("nan")
    out = {
        "n": int(len(y_t)),
        "ev": round(ev, 4),
        "pearson_r": round(_pearson(y_p, y_t), 4),
        "spearman_rho": round(_spearman(y_p, y_t), 4),
        "calib_slope": round(slope, 4),
        "bias": round(float(np.mean(err)), 4),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(np.square(err)))), 4),
        "target_var": round(var_t, 4),
        "pred_var": round(var_p, 4),
    }
    if within_var is not None and k_rollouts > 1:
        rem_mc_noise = float(np.mean(within_var)) / float(k_rollouts)
        true_var_est = max(1e-6, var_t - rem_mc_noise)
        true_mse_est = max(0.0, float(np.var(y_t - y_p)) - rem_mc_noise)
        ev_debiased = float(1.0 - true_mse_est / true_var_est)
        out["rem_mc_noise_var"] = round(rem_mc_noise, 5)
        out["ev_noise_debiased"] = round(ev_debiased, 4)
    return out


def _best_tile_action_in_lane(
    actor: torch.nn.Module,
    ht_1: torch.Tensor,
    et_1: torch.Tensor,
    emt_1: torch.Tensor,
    legal_1d: np.ndarray,
    hand_1d: np.ndarray,
    mem_1,
    slot: int,
    prefer_left: bool | None,
    prefer_bridge: bool = False,
) -> int:
    """Pick Actor's highest-probability legal tile for `slot` (optionally constrained to threat lane / bridge)."""
    dev = ht_1.device
    lt = torch.as_tensor(legal_1d[None, None, :], dtype=torch.bool, device=dev)
    hdt = torch.as_tensor(hand_1d[None, None, :], dtype=torch.long, device=dev)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
        lp, _, _ = actor.forward_state(ht_1[:, None], et_1[:, None], emt_1[:, None], lt, state=mem_1, hand_card_ids=hdt)
    lp_np = lp[0, 0].float().cpu().numpy()
    lo = 1 + slot * 576
    sub_leg = legal_1d[lo : lo + 576].copy()
    assert sub_leg.any(), f"Slot {slot} has no legal tiles!"
    grid = np.arange(576)
    rows = grid // 18
    cols = grid % 18
    mask = sub_leg.copy()
    if prefer_left is not None:
        lane_m = (cols < 9) if prefer_left else (cols >= 9)
        if (mask & lane_m).any():
            mask = mask & lane_m
    if prefer_bridge:
        br_m = (rows >= 11) & (rows <= 15)
        if (mask & br_m).any():
            mask = mask & br_m
    scores = np.where(mask, lp_np[lo : lo + 576], -1e18)
    best_tile = int(np.argmax(scores))
    return int(lo + best_tile)


def _classify_rare_tactical_frame(
    raw_row: np.ndarray,
    legal_row: np.ndarray,
    phys_np: np.ndarray,
    worth_np: np.ndarray,
    vocab_names: list[str],
) -> dict[str, Any] | None:
    """Detect whether `(raw_row, legal_row)` is a genuine rare-tactical multi-choice frame."""
    t_ms = int(raw_row[S.H_TIME_MS])
    if t_ms < 7000 or t_ms > 230000:
        return None
    cr_diff = abs(int(raw_row[S.H_CROWNS]) - int(raw_row[S.H_CROWNS_ENEMY]))
    if cr_diff > 1:
        return None
    avail_e = (int(raw_row[S.H_ELIXIR]) - max(0, int(raw_row[S.H_ELIXIR_RESERVED]))) / 10000.0
    if int(raw_row[S.H_PENDING_COUNT]) != 0 or not legal_row[0]:
        return None

    hands = raw_row[S.H_HAND_CARD : S.H_HAND_CARD + 4].astype(np.int64)
    costs = raw_row[S.H_HAND_COST : S.H_HAND_COST + 4].astype(np.int64)
    slot_leg = np.array([bool(legal_row[1 + s * 576 : 1 + (s + 1) * 576].any()) for s in range(4)], dtype=bool)
    playable_slots = [s for s in range(4) if slot_leg[s] and hands[s] >= 0]
    if not playable_slots:
        return None

    # Parse live entities
    n_ent = min(int(raw_row[S.H_ENTITY_COUNT]), (len(raw_row) - S.HEADER_INTS) // S.ENTITY_INTS)
    ene_chars = []
    own_chars = []
    for i in range(n_ent):
        at = S.HEADER_INTS + i * S.ENTITY_INTS
        kind = int(raw_row[at + S.E_KIND])
        side = int(raw_row[at + S.E_SIDE])
        hp = int(raw_row[at + S.E_HP])
        flg = int(raw_row[at + S.E_FLAGS])
        if kind != S.KIND_CHARACTER or hp <= 0 or (flg & S.F_ALIVE) == 0:
            continue
        rid = int(raw_row[at + S.E_ROW])
        p_idx = rid + 1 if 0 <= rid + 1 < len(phys_np) else 0
        x = int(raw_row[at + S.E_X])
        y = int(raw_row[at + S.E_Y])
        info = {
            "rid": rid,
            "name": vocab_names[rid] if 0 <= rid < len(vocab_names) else str(rid),
            "hp": hp,
            "x": x,
            "y": y,
            "phys": phys_np[p_idx],
            "worth": float(worth_np[p_idx]),
        }
        if side == 1:
            ene_chars.append(info)
        else:
            own_chars.append(info)

    # Card physics helper for hand slots
    c_idx = np.clip(hands + 1, 0, len(phys_np) - 1)
    c_phys = phys_np[c_idx]   # [4, 16]
    c_worth = worth_np[c_idx] # [4]

    # 1. SPLASH_VS_SWARM: Active enemy splasher approaching/crossing bridge (y <= 19500)
    splashers = [
        e for e in ene_chars
        if e["y"] <= 19500 and e["hp"] >= 260 and ((e["phys"][6] >= 0.85) or (e["phys"][7] >= 0.85))
    ]
    if splashers and len(playable_slots) >= 2:
        sp = min(splashers, key=lambda e: e["y"])
        has_aoe_a = sp["phys"][6] >= 0.85
        has_aoe_g = sp["phys"][7] >= 0.85
        left_lane = sp["x"] < 9000
        bad_swarms = []
        good_counters = []
        for s in playable_slots:
            cp = c_phys[s]
            cw = float(c_worth[s])
            is_fly = cp[2] > 0.5
            is_fragile_swm = (cp[12] >= 0.35) and (cp[0] < 0.5) and (cp[1] < 0.5) and (cp[13] <= 0.76) and (cw >= 3.0)
            vuln = (is_fly and has_aoe_a) or ((not is_fly) and has_aoe_g)
            if is_fragile_swm and vuln:
                bad_swarms.append(s)
            elif (cp[12] < 0.35) and (cp[5] < 0.5) and (cp[11] < 0.5) and (cp[10] < 0.5) and (cp[13] >= 0.68 or cp[1] > 0.5) and (cw >= 3.0):
                # Non-swarm solid body troop or direct damage spell (>=3e)
                if (not sp["phys"][2] > 0.5) or (cp[3] > 0.5):
                    good_counters.append(s)
        if bad_swarms and good_counters:
            sb = max(bad_swarms, key=lambda s: float(c_worth[s]))
            sg = max(good_counters, key=lambda s: float(c_phys[s][14]))
            return {
                "category": "splash_vs_swarm",
                "threat": f"{sp['name']}@({sp['x']},{sp['y']})",
                "slot_good": sg,
                "slot_bad": sb,
                "card_good": vocab_names[hands[sg]],
                "card_bad": vocab_names[hands[sb]],
                "prefer_left": left_lane,
                "wait_good": False,
                "prefer_bridge_bad": False,
            }

    # 2. AIR_THREAT_DEFENSE: Enemy flying threat (y <= 18500) with zero enemy ground troops in that lane
    air_threats = [e for e in ene_chars if e["phys"][2] > 0.5 and e["y"] <= 18500 and (e["worth"] >= 3.0 or e["hp"] >= 500)]
    if air_threats and len(playable_slots) >= 2:
        at_u = min(air_threats, key=lambda e: e["y"])
        left_lane = at_u["x"] < 9000
        gnd_same_lane = [
            e for e in ene_chars
            if e["phys"][2] < 0.5 and ((e["x"] < 9000) == left_lane) and e["y"] <= 21000
        ]
        if not gnd_same_lane:
            aa_slots = [s for s in playable_slots if c_phys[s][3] > 0.5 and c_phys[s][10] < 0.5 and c_worth[s] >= 2.0]
            gnd_only_slots = [
                s for s in playable_slots
                if c_phys[s][3] < 0.5 and c_phys[s][0] < 0.5 and c_phys[s][1] < 0.5 and c_phys[s][5] < 0.5 and c_worth[s] >= 3.0
            ]
            if aa_slots and gnd_only_slots:
                sg = max(aa_slots, key=lambda s: float(c_phys[s][14] + 0.5 * c_phys[s][12]))
                sb = max(gnd_only_slots, key=lambda s: float(c_worth[s]))
                return {
                    "category": "air_threat_defense",
                    "threat": f"{at_u['name']}@({at_u['x']},{at_u['y']})",
                    "slot_good": sg,
                    "slot_bad": sb,
                    "card_good": vocab_names[hands[sg]],
                    "card_bad": vocab_names[hands[sb]],
                    "prefer_left": left_lane,
                    "wait_good": False,
                    "prefer_bridge_bad": False,
                }

    # 3. TANK_VS_DPS: Enemy heavy ground tank in our half (y <= 16500)
    tanks = [e for e in ene_chars if e["phys"][2] < 0.5 and e["phys"][13] >= 0.82 and e["worth"] >= 5.0 and e["y"] <= 16500 and e["hp"] >= 1400]
    if tanks and len(playable_slots) >= 2:
        tk = min(tanks, key=lambda e: e["y"])
        left_lane = tk["x"] < 9000
        ene_splash_near = any(
            (e["phys"][6] >= 0.85 or e["phys"][7] >= 0.85) and ((e["x"] < 9000) == left_lane) and e["y"] <= 21000
            for e in ene_chars
        )
        dps_slots = []
        passive_bad_slots = []
        for s in playable_slots:
            cp = c_phys[s]
            dps_score = float(cp[14] + cp[12])
            is_swm = cp[12] >= 0.35 and cp[13] <= 0.74
            if dps_score >= 0.82 and cp[5] < 0.5 and cp[11] < 0.5 and cp[10] < 0.5 and cp[1] < 0.5 and not (ene_splash_near and is_swm):
                dps_slots.append((dps_score, s))
            elif cp[11] > 0.5 or cp[5] > 0.5 or (cp[10] > 0.5 and len(own_chars) == 0):
                passive_bad_slots.append(s)
        if dps_slots and passive_bad_slots:
            sg = max(dps_slots)[1]
            sb = passive_bad_slots[0]
            return {
                "category": "tank_vs_dps",
                "threat": f"{tk['name']}@({tk['x']},{tk['y']})",
                "slot_good": sg,
                "slot_bad": sb,
                "card_good": vocab_names[hands[sg]],
                "card_bad": vocab_names[hands[sb]],
                "prefer_left": left_lane,
                "wait_good": False,
                "prefer_bridge_bad": False,
            }

    # 4. CALM_5E_BANKING: Calm arena at 4.6..5.6e holding an unaffordable 6e+ Collector/Engine + 4-5e dumpable troop
    if 8000 <= t_ms <= 95000 and 4.6 <= avail_e <= 5.6 and not any(e["y"] <= 19000 for e in ene_chars) and len(own_chars) == 0:
        has_locked_6e = any((not slot_leg[s]) and hands[s] >= 0 and costs[s] >= 6 for s in range(4))
        dump_slots = [
            s for s in playable_slots
            if 4 <= costs[s] <= 5 and c_phys[s][0] < 0.5 and c_phys[s][1] < 0.5 and c_phys[s][5] < 0.5
        ]
        if has_locked_6e and dump_slots:
            locked_names = [vocab_names[hands[s]] for s in range(4) if (not slot_leg[s]) and hands[s] >= 0 and costs[s] >= 6]
            sb = dump_slots[0]
            return {
                "category": "calm_5e_banking",
                "threat": f"calm_{avail_e:.1f}e_holding_{locked_names[0]}",
                "slot_good": -1,
                "slot_bad": sb,
                "card_good": "WAIT_BANK_6E",
                "card_bad": f"BRIDGE_DUMP_{vocab_names[hands[sb]]}",
                "prefer_left": True,
                "wait_good": True,
                "prefer_bridge_bad": True,
            }

    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/ppo_latest.safetensors"),
    )
    ap.add_argument("--k-rollouts", type=int, default=32)
    ap.add_argument("--general-per-phase", type=int, default=10)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/probe_branched_q_and_gae.json"))
    args = ap.parse_args()

    t0_all = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt_path = resolve_checkpoint_path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    cur_u = int(ckpt.get("updates", 0) or 0)
    league = ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    n_decks = len(decks)

    actor = state_model_from_checkpoint(ckpt, device=device).eval()
    critic = state_value_model_from_checkpoint(ckpt, device=device).eval()
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    del ckpt

    k_ro = int(args.k_rollouts)
    n_phase = int(args.general_per_phase)
    tac_quotas = {
        "splash_vs_swarm": 6,
        "air_threat_defense": 5,
        "tank_vs_dps": 5,
        "calm_5e_banking": 4,
    }
    n_tac_target = sum(tac_quotas.values())
    n_gen_target = 3 * n_phase
    total_snaps = n_tac_target + n_gen_target

    scan_lanes = 24
    tac_batch_states = 2
    gen_batch_states = 6
    eval_lanes = max(gen_batch_states * k_ro, tac_batch_states * 3 * k_ro)  # 192 lanes!

    print(f"[branched_q] Loaded u={cur_u} on {device} ({n_decks} decks). Allocating CrForgeVector envs (scan={scan_lanes}, snap={total_snaps}, eval={eval_lanes})...", flush=True)
    scan_env = CrForgeVector(count=scan_lanes, threads=min(8, args.threads), independent=True, decision_ticks=DECISION_TICKS)
    snap_env = CrForgeVector(count=total_snaps, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    eval_env = CrForgeVector(count=eval_lanes, threads=args.threads, independent=True, decision_ticks=DECISION_TICKS)
    scan_env.set_autoreset(False)
    snap_env.set_autoreset(False)
    eval_env.set_autoreset(False)

    schema = scan_env.vector.schema
    vocab_names = list(scan_env.vector.vocabulary)
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)
    priv_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    hand_cols = np.asarray([S.H_HAND_CARD + i for i in range(4)], dtype=np.int64)
    phys_t, _ = get_unit_physics_tensors(int(actor.cfg.vocab_size))
    worth_t = get_unit_worth_tensor(int(actor.cfg.vocab_size))
    phys_np = phys_t.numpy()
    worth_np = worth_t.numpy()
    rewards_cfg = RewardConfig(
        enabled=True,
        princess=0.15,
        king=0.20,
        crown=0.15,
        overflow=0.0,
        army_potential_weight=0.0,
        army_reward_mode="uniform",
    )

    # Identify tactical-rich deck subsets so rare tactical states (<1% uniform rate) harvest in seconds!
    swarm_dps_decks = [
        i for i, d in enumerate(decks)
        if any(c in d for c in ("MinionHorde", "SkeletonArmy", "GoblinGang", "Minions", "Barbarians"))
        and any(c in d for c in ("MiniPekka", "DarkPrince", "Knight", "Valkyrie", "Prince"))
    ] or list(range(n_decks))
    splash_air_tank_decks = [
        i for i, d in enumerate(decks)
        if any(c in d for c in ("Wizard", "Executioner", "Witch", "BabyDragon", "Balloon", "LavaHound", "Giant", "Golem", "GoblinGiant"))
    ] or list(range(n_decks))
    pump_heavy_decks = [
        i for i, d in enumerate(decks)
        if any(c in d for c in ("Elixir Collector", "ZapMachine", "Golem", "LavaHound"))
    ] or list(range(n_decks))

    # --- STEP 1: HARVEST BANK A (20 STRATIFIED RARE TACTICAL) & BANK B (30 GENERAL EARLY/MID/LATE) ---
    tac_bank: list[dict[str, Any]] = []
    gen_bank: list[dict[str, Any]] = []
    tac_counts = {k: 0 for k in tac_quotas}
    gen_counts = {"early": 0, "mid": 0, "late": 0}
    snap_cursor = 0

    def _reset_scan_wave(wave_idx: int):
        for l in range(scan_lanes):
            sd = int(rng.integers(1, 2**31 - 1))
            # Half lanes uniform 151-deck for unbiased Bank B; half tactical-enriched for Bank A!
            if l < scan_lanes // 2:
                d0 = int(rng.integers(0, n_decks))
                d1 = int(rng.integers(0, n_decks))
            else:
                if l % 3 == 0:
                    d0 = int(rng.choice(pump_heavy_decks))
                else:
                    d0 = int(rng.choice(swarm_dps_decks))
                d1 = int(rng.choice(splash_air_tank_decks))
            if l % 2 == 1:
                d0, d1 = d1, d0
            scan_env.vector.reset_env(l, sd, decks[d0], decks[d1], forms[d0], forms[d1])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            a_mem = actor.initial_state(2 * scan_lanes, device=device)
            c_mem = critic.initial_state(2 * scan_lanes, device=device)
        return a_mem, c_mem, np.ones(scan_lanes, dtype=bool), np.full(scan_lanes, -999, dtype=np.int32)

    opp_ctx_scan = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * (2 * scan_lanes), dtype=torch.float32, device=device)
    t_harv = time.perf_counter()
    wave_i = 0
    while (len(tac_bank) < n_tac_target or len(gen_bank) < n_gen_target) and wave_i < 16:
        a_mem, c_mem, live_s, last_cap_step = _reset_scan_wave(wave_i)
        wave_i += 1
        for step in range(620):
            if not live_s.any() or (len(tac_bank) >= n_tac_target and len(gen_bank) >= n_gen_target):
                break
            raw_2d = scan_env.observations  # [L, 2, seat_ints]
            masks_2d = scan_env.masks       # [L, 2, 2307]
            flat_raw = raw_2d.reshape(2 * scan_lanes, -1)
            flat_masks = masks_2d.reshape(2 * scan_lanes, -1)
            h_np, e_np, m_np = adapter(flat_raw)
            ht = torch.as_tensor(h_np, device=device)
            et = torch.as_tensor(e_np, device=device)
            emt = torch.as_tensor(m_np, device=device)
            hdt = torch.as_tensor(flat_raw[:, hand_cols], dtype=torch.long, device=device)

            # Build enemy_priv for each seat (seat 0 reads seat 1's header; seat 1 reads seat 0's header)
            ep_pair = np.stack([raw_2d[:, 1, priv_idx], raw_2d[:, 0, priv_idx]], axis=1).reshape(2 * scan_lanes, -1)
            ep_t = torch.as_tensor(ep_pair, dtype=torch.int32, device=device)

            # Check harvest eligibility BEFORE stepping step `step` (using pre-step memories `a_mem, c_mem`!)
            for l in np.flatnonzero(live_s):
                li = int(l)
                if step - int(last_cap_step[li]) < 35:
                    continue
                # 1) Unbiased Bank B from uniform lanes (0 .. scan_lanes//2 - 1)
                if li < scan_lanes // 2 and len(gen_bank) < n_gen_target and step >= 30 and (step + li * 13) % 29 == 0:
                    seat = int((step + li) % 2)
                    t_sec = float(raw_2d[li, seat, S.H_TIME_MS]) / 1000.0
                    ph_key = "early" if t_sec < 60.0 else ("mid" if t_sec < 120.0 else "late")
                    if gen_counts[ph_key] < n_phase:
                        row_i = 2 * li + seat
                        opp_i = 2 * li + (1 - seat)
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                            c_sub = slice_memory(c_mem, [row_i], device=device, detach=True)
                            v_now, _ = critic.forward_state(
                                ht[row_i : row_i + 1, None],
                                et[row_i : row_i + 1, None],
                                emt[row_i : row_i + 1, None],
                                state=c_sub,
                                enemy_priv=ep_t[row_i : row_i + 1, None],
                                opp_context=opp_ctx_scan[:1],
                            )
                        snap_env.vector.fork_from_lane(scan_env.vector, li, [snap_cursor])
                        gen_bank.append({
                            "snap_idx": snap_cursor,
                            "phase": ph_key,
                            "t_sec": round(t_sec, 1),
                            "seat": seat,
                            "v_pred": float(v_now[0, 0].item()),
                            "own_mem": slice_memory(a_mem, [row_i], device=device, detach=True),
                            "opp_mem": slice_memory(a_mem, [opp_i], device=device, detach=True),
                        })
                        snap_cursor += 1
                        gen_counts[ph_key] += 1
                        last_cap_step[li] = step
                        continue

                # 2) Stratified Rare-Tactical Bank A across all lanes
                if len(tac_bank) < n_tac_target:
                    for seat in (0, 1):
                        hit = _classify_rare_tactical_frame(
                            raw_2d[li, seat], masks_2d[li, seat], phys_np, worth_np, vocab_names
                        )
                        if hit is None:
                            continue
                        cat = hit["category"]
                        if tac_counts[cat] >= tac_quotas[cat]:
                            continue
                        row_i = 2 * li + seat
                        opp_i = 2 * li + (1 - seat)
                        own_m1 = slice_memory(a_mem, [row_i], device=device, detach=True)
                        opp_m1 = slice_memory(a_mem, [opp_i], device=device, detach=True)
                        crit_m1 = slice_memory(c_mem, [row_i], device=device, detach=True)
                        if hit["wait_good"]:
                            act_good = 0
                        else:
                            act_good = _best_tile_action_in_lane(
                                actor,
                                ht[row_i : row_i + 1],
                                et[row_i : row_i + 1],
                                emt[row_i : row_i + 1],
                                masks_2d[li, seat],
                                raw_2d[li, seat, hand_cols],
                                own_m1,
                                int(hit["slot_good"]),
                                hit["prefer_left"],
                            )
                        act_bad = _best_tile_action_in_lane(
                            actor,
                            ht[row_i : row_i + 1],
                            et[row_i : row_i + 1],
                            emt[row_i : row_i + 1],
                            masks_2d[li, seat],
                            raw_2d[li, seat, hand_cols],
                            own_m1,
                            int(hit["slot_bad"]),
                            hit["prefer_left"],
                            prefer_bridge=bool(hit["prefer_bridge_bad"]),
                        )
                        snap_env.vector.fork_from_lane(scan_env.vector, li, [snap_cursor])
                        tac_bank.append({
                            **hit,
                            "snap_idx": snap_cursor,
                            "seat": seat,
                            "t_sec": round(float(raw_2d[li, seat, S.H_TIME_MS]) / 1000.0, 1),
                            "act_good": act_good,
                            "act_bad": act_bad,
                            "own_mem": own_m1,
                            "opp_mem": opp_m1,
                            "crit_mem": crit_m1,
                        })
                        snap_cursor += 1
                        tac_counts[cat] += 1
                        last_cap_step[li] = step
                        break

            # Advance scan_env by 1 step
            a_mem = reserve_step_memory(a_mem, 128)
            c_mem = reserve_step_memory(c_mem, 128)
            u_scan = rng.random(2 * scan_lanes, dtype=np.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                acts_flat, a_mem = actor.step_sample_crn(ht, et, emt, flat_masks, u_scan, state=a_mem, hand_card_ids=hdt)
                _, c_mem = critic.forward_state(
                    ht[:, None], et[:, None], emt[:, None], state=c_mem, enemy_priv=ep_t[:, None], opp_context=opp_ctx_scan
                )
            acts_2d = acts_flat.reshape(scan_lanes, 2)
            acts_2d[~live_s] = 0
            scan_env.actions[:] = acts_2d
            scan_env.vector.step_lanes(np.flatnonzero(live_s))
            live_s &= scan_env.dones == 0

    scan_env.close()
    print(
        f"[branched_q] Harvested {len(tac_bank)}/{n_tac_target} tactical ({tac_counts}) & "
        f"{len(gen_bank)}/{n_gen_target} general ({gen_counts}) states in {time.perf_counter() - t_harv:.1f}s!",
        flush=True,
    )

    # --- STEP 2: EVALUATE BANK B (GENERAL EARLY/MID/LATE K=32 NOISE-STRIPPED CRITIC EV) ---
    t_b = time.perf_counter()
    gen_v_pred = []
    gen_v_mc32 = []
    gen_within_var = []
    gen_phases = []
    single_v_pred = []
    single_g_ret = []
    single_phases = []

    # Process `gen_batch_states` (6) general states per 192-lane wave (6 * 32 = 192 lanes -> 5 waves!)
    for g_start in range(0, len(gen_bank), gen_batch_states):
        tw0 = time.perf_counter()
        batch_items = gen_bank[g_start : g_start + gen_batch_states]
        b_cnt = len(batch_items)
        lanes_n = b_cnt * k_ro
        own_mems = []
        opp_mems = []
        lane_seats = np.zeros(lanes_n, dtype=np.int64)
        for bi, item in enumerate(batch_items):
            lo, hi = bi * k_ro, (bi + 1) * k_ro
            eval_env.vector.fork_from_lane(snap_env.vector, int(item["snap_idx"]), list(range(lo, hi)))
            lane_seats[lo:hi] = int(item["seat"])
            own_mems.extend([item["own_mem"]] * k_ro)
            opp_mems.extend([item["opp_mem"]] * k_ro)

        # Interleave seat 0 and seat 1 memories into [2 * lanes_n] order matching observations[:lanes_n].reshape(2*lanes_n, -1)
        seat_mem_list = []
        for l in range(lanes_n):
            if lane_seats[l] == 0:
                seat_mem_list.append(own_mems[l])
                seat_mem_list.append(opp_mems[l])
            else:
                seat_mem_list.append(opp_mems[l])
                seat_mem_list.append(own_mems[l])
        a_mem_b = stack_memories(seat_mem_list, device=device)

        ret_acc = np.zeros(lanes_n, dtype=np.float64)
        disc = np.ones(lanes_n, dtype=np.float64)
        live = np.ones(lanes_n, dtype=bool)
        info_cols = eval_env.vector.schema.info

        for _ in range(900):
            if not live.any():
                break
            raw_pre = eval_env.observations[:lanes_n].copy()
            masks_pre = eval_env.masks[:lanes_n].copy()
            if not live.all():
                masks_pre[~live, :, 1:] = False
                masks_pre[~live, :, 0] = True
            flat_r = raw_pre.reshape(2 * lanes_n, -1)
            flat_m = masks_pre.reshape(2 * lanes_n, -1)
            h_np, e_np, m_np = adapter(flat_r)
            ht = torch.as_tensor(h_np, device=device)
            et = torch.as_tensor(e_np, device=device)
            emt = torch.as_tensor(m_np, device=device)
            hdt = torch.as_tensor(flat_r[:, hand_cols], dtype=torch.long, device=device)
            a_mem_b = reserve_step_memory(a_mem_b, 128)
            u_b = rng.random(2 * lanes_n, dtype=np.float32)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                acts_f, a_mem_b = actor.step_sample_crn(ht, et, emt, flat_m, u_b, state=a_mem_b, hand_card_ids=hdt)
            acts_2 = acts_f.reshape(lanes_n, 2)
            acts_2[~live] = 0
            eval_env.actions[:lanes_n] = acts_2
            eval_env.vector.step_lanes(np.flatnonzero(live))

            raw_post = eval_env.observations[:lanes_n]
            raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
            done_now = eval_env.dones[:lanes_n].astype(bool).copy() & live
            fault_c = eval_env.vector.infos[:lanes_n, info_cols["fault"]].copy() if "fault" in info_cols else np.zeros(lanes_n, np.int32)
            trunc_c = eval_env.vector.infos[:lanes_n, info_cols["truncated"]].copy() if "truncated" in info_cols else np.zeros(lanes_n, np.int32)
            faulted = fault_c != 0
            truncated = done_now & (trunc_c.astype(bool) | faulted)
            terminated = done_now & ~truncated
            shaped, _ = shaped_rewards(
                raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, rewards_cfg, faulted=faulted
            )
            step_r = shaped[np.arange(lanes_n), lane_seats]
            ret_acc[live] += disc[live] * step_r[live]
            disc[live] *= GAMMA
            live &= ~done_now

        for bi, item in enumerate(batch_items):
            g_vec = ret_acc[bi * k_ro : (bi + 1) * k_ro]
            vp = float(item["v_pred"])
            ph = item["phase"]
            gen_v_pred.append(vp)
            gen_v_mc32.append(float(np.mean(g_vec)))
            gen_within_var.append(float(np.var(g_vec, ddof=1)) if k_ro > 1 else 0.0)
            gen_phases.append(ph)
            for gv in g_vec:
                single_v_pred.append(vp)
                single_g_ret.append(float(gv))
                single_phases.append(ph)
        print(f"  [Bank B wave {g_start//gen_batch_states + 1}/{(len(gen_bank)+gen_batch_states-1)//gen_batch_states}] {lanes_n} games simulated in {time.perf_counter()-tw0:.1f}s", flush=True)

    gen_vp_np = np.asarray(gen_v_pred)
    gen_vmc_np = np.asarray(gen_v_mc32)
    gen_wvar_np = np.asarray(gen_within_var)
    sing_vp_np = np.asarray(single_v_pred)
    sing_g_np = np.asarray(single_g_ret)

    bank_b_report = {
        "k1_single_rollout": {
            "overall": _ev_metrics(sing_vp_np, sing_g_np),
            "by_phase": {
                ph: _ev_metrics(
                    sing_vp_np[np.array(single_phases) == ph],
                    sing_g_np[np.array(single_phases) == ph],
                )
                for ph in ("early", "mid", "late")
                if any(p == ph for p in single_phases)
            },
        },
        f"k{k_ro}_multi_rollout_mean": {
            "overall": _ev_metrics(gen_vp_np, gen_vmc_np, within_var=gen_wvar_np, k_rollouts=k_ro),
            "by_phase": {
                ph: _ev_metrics(
                    gen_vp_np[np.array(gen_phases) == ph],
                    gen_vmc_np[np.array(gen_phases) == ph],
                    within_var=gen_wvar_np[np.array(gen_phases) == ph],
                    k_rollouts=k_ro,
                )
                for ph in ("early", "mid", "late")
                if any(p == ph for p in gen_phases)
            },
        },
        "seconds": round(time.perf_counter() - t_b, 1),
    }
    print(f"[branched_q] Finished Bank B ({len(sing_g_np)} games) in {bank_b_report['seconds']}s: K=1 EV={bank_b_report['k1_single_rollout']['overall']['ev']} -> K={k_ro} EV={bank_b_report[f'k{k_ro}_multi_rollout_mean']['overall']['ev']} (debiased={bank_b_report[f'k{k_ro}_multi_rollout_mean']['overall'].get('ev_noise_debiased')})!", flush=True)

    # --- STEP 3: EVALUATE BANK A (20 RARE TACTICAL STATES, 2 STATES PER 192-LANE WAVE x 3 ARMS x K=32 PAIRED CRN) ---
    t_a = time.perf_counter()
    arms_lanes = 3 * k_ro  # 96 lanes per tactical state
    info_cols = eval_env.vector.schema.info
    tactical_records: list[dict[str, Any]] = []

    for t_start in range(0, len(tac_bank), tac_batch_states):
        t_items = tac_bank[t_start : t_start + tac_batch_states]
        lanes_n = len(t_items) * arms_lanes
        opp_ctx_sub = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * lanes_n, dtype=torch.float32, device=device)
        seat_mem_list = []
        crit_mem_list = []
        lane_seats = np.zeros(lanes_n, dtype=np.int64)

        for bi, item in enumerate(t_items):
            lo, hi = bi * arms_lanes, (bi + 1) * arms_lanes
            seat = int(item["seat"])
            lane_seats[lo:hi] = seat
            eval_env.vector.fork_from_lane(snap_env.vector, int(item["snap_idx"]), list(range(lo, hi)))
            for _ in range(arms_lanes):
                if seat == 0:
                    seat_mem_list.extend([item["own_mem"], item["opp_mem"]])
                else:
                    seat_mem_list.extend([item["opp_mem"], item["own_mem"]])
            crit_mem_list.extend([item["crit_mem"]] * arms_lanes)

        a_mem_e = stack_memories(seat_mem_list, device=device)
        c_mem_e = stack_memories(crit_mem_list, device=device)

        max_steps = 900
        crn_list = [rng.random((max_steps, k_ro, 2), dtype=np.float32) for _ in t_items]

        rew_hist: list[np.ndarray] = []
        val_hist: list[np.ndarray] = []
        done_hist: list[np.ndarray] = []
        live = np.ones(lanes_n, dtype=bool)
        own_rows = 2 * np.arange(lanes_n) + lane_seats
        opp_seats = 1 - lane_seats

        for st_i in range(max_steps):
            if not live.any():
                break
            raw_pre = eval_env.observations[:lanes_n].copy()
            masks_pre = eval_env.masks[:lanes_n].copy()
            if not live.all():
                masks_pre[~live, :, 1:] = False
                masks_pre[~live, :, 0] = True
            flat_r = raw_pre.reshape(2 * lanes_n, -1)
            flat_m = masks_pre.reshape(2 * lanes_n, -1)
            h_np, e_np, m_np = adapter(flat_r)
            ht = torch.as_tensor(h_np, device=device)
            et = torch.as_tensor(e_np, device=device)
            emt = torch.as_tensor(m_np, device=device)
            hdt = torch.as_tensor(flat_r[:, hand_cols], dtype=torch.long, device=device)

            ep_own = torch.as_tensor(raw_pre[np.arange(lanes_n), opp_seats][:, priv_idx], dtype=torch.int32, device=device)

            a_mem_e = reserve_step_memory(a_mem_e, 128)
            c_mem_e = reserve_step_memory(c_mem_e, 128)
            u_parts = [np.tile(crn_b[st_i], (3, 1)) for crn_b in crn_list]
            u_step = np.concatenate(u_parts, axis=0).reshape(2 * lanes_n)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                acts_f, a_mem_e = actor.step_sample_crn(ht, et, emt, flat_m, u_step, state=a_mem_e, hand_card_ids=hdt)
                v_step, c_mem_e = critic.forward_state(
                    ht[own_rows, None],
                    et[own_rows, None],
                    emt[own_rows, None],
                    state=c_mem_e,
                    enemy_priv=ep_own[:, None],
                    opp_context=opp_ctx_sub,
                )

            acts_2 = acts_f.reshape(lanes_n, 2)
            if st_i == 0:
                for bi, item in enumerate(t_items):
                    base = bi * arms_lanes
                    s_i = int(item["seat"])
                    acts_2[base : base + k_ro, s_i] = int(item["act_good"])
                    acts_2[base + k_ro : base + 2 * k_ro, s_i] = int(item["act_bad"])
            acts_2[~live] = 0
            eval_env.actions[:lanes_n] = acts_2
            eval_env.vector.step_lanes(np.flatnonzero(live))

            raw_post = eval_env.observations[:lanes_n]
            raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
            done_now = eval_env.dones[:lanes_n].astype(bool).copy() & live
            fault_c = eval_env.vector.infos[:lanes_n, info_cols["fault"]].copy() if "fault" in info_cols else np.zeros(lanes_n, np.int32)
            trunc_c = eval_env.vector.infos[:lanes_n, info_cols["truncated"]].copy() if "truncated" in info_cols else np.zeros(lanes_n, np.int32)
            faulted = fault_c != 0
            truncated = done_now & (trunc_c.astype(bool) | faulted)
            terminated = done_now & ~truncated
            shaped, _ = shaped_rewards(
                raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, rewards_cfg, faulted=faulted
            )
            step_r = np.where(live, shaped[np.arange(lanes_n), lane_seats], 0.0).astype(np.float32)
            v_np = np.where(live, v_step[:, 0].float().cpu().numpy(), 0.0).astype(np.float32)
            rew_hist.append(step_r)
            val_hist.append(v_np)
            done_hist.append(done_now.copy())
            live &= ~done_now

        rew_mat_all = np.stack(rew_hist, axis=0).astype(np.float64)
        val_mat_all = np.stack(val_hist, axis=0).astype(np.float64)
        done_mat_all = np.stack(done_hist, axis=0)
        T_len = rew_mat_all.shape[0]
        active_mat_all = np.ones((T_len, lanes_n), dtype=bool)
        if T_len > 1:
            ended_prev_all = np.cumsum(done_mat_all[:-1].astype(np.int32), axis=0) > 0
            active_mat_all[1:] = ~ended_prev_all
        gam_pow = (GAMMA ** np.arange(T_len, dtype=np.float64))[:, None]

        for bi, item in enumerate(t_items):
            idx_t = t_start + bi
            lo, hi = bi * arms_lanes, (bi + 1) * arms_lanes
            rew_mat = rew_mat_all[:, lo:hi]
            val_mat = val_mat_all[:, lo:hi]
            done_mat = done_mat_all[:, lo:hi]
            active_mat = active_mat_all[:, lo:hi]

            g0_all = (rew_mat * active_mat * gam_pow).sum(axis=0)  # [96]
            q_good_vec = g0_all[0:k_ro]
            q_bad_vec = g0_all[k_ro : 2 * k_ro]
            v_pi_vec = g0_all[2 * k_ro : 3 * k_ro]

            q_good = float(np.mean(q_good_vec))
            q_bad = float(np.mean(q_bad_vec))
            v_pi = float(np.mean(v_pi_vec))
            paired_diff = q_good_vec - q_bad_vec
            dq_mean = float(np.mean(paired_diff))
            dq_se = float(np.std(paired_diff, ddof=1) / np.sqrt(k_ro)) if k_ro > 1 else 0.0

            next_val = np.zeros_like(val_mat)
            if T_len > 1:
                next_val[:-1] = val_mat[1:]
            delta_mat = np.where(
                active_mat,
                rew_mat + GAMMA * (~done_mat).astype(np.float64) * next_val - val_mat,
                0.0,
            )

            gae_by_lam: dict[str, dict[str, Any]] = {}
            for lam in LAMBDAS:
                gl_pow = ((GAMMA * lam) ** np.arange(T_len, dtype=np.float64))[:, None]
                a0_all = (delta_mat * gl_pow).sum(axis=0)
                a_good_v = a0_all[0:k_ro]
                a_bad_v = a0_all[k_ro : 2 * k_ro]
                gae_by_lam[str(lam)] = {
                    "good_mean": float(np.mean(a_good_v)),
                    "good_std": float(np.std(a_good_v, ddof=1)),
                    "bad_mean": float(np.mean(a_bad_v)),
                    "bad_std": float(np.std(a_bad_v, ddof=1)),
                    "blunder_pos_rate": float(np.mean(a_bad_v > 0.0)),
                    "good_pos_rate": float(np.mean(a_good_v > 0.0)),
                    "unpaired_rank_acc": float(np.mean(a_good_v[:, None] > a_bad_v[None, :])),
                    "good_samples": a_good_v.tolist(),
                    "bad_samples": a_bad_v.tolist(),
                }

            short_q: dict[str, Any] = {}
            for H in (8, 12, 20):
                h_eff = min(H, T_len)
                r_pre_h = (rew_mat[:h_eff] * active_mat[:h_eff] * gam_pow[:h_eff]).sum(axis=0)
                if H < T_len:
                    still_alive_h = active_mat[H]
                    boot_h = np.where(still_alive_h, (GAMMA ** H) * val_mat[H], 0.0)
                else:
                    boot_h = np.zeros(arms_lanes, dtype=np.float64)
                qh_all = r_pre_h + boot_h
                qh_good = qh_all[0:k_ro]
                qh_bad = qh_all[k_ro : 2 * k_ro]
                sub_k_stats = {}
                for k_sub in (4, 8):
                    n_blk = k_ro // k_sub
                    g_blks = qh_good[: n_blk * k_sub].reshape(n_blk, k_sub).mean(axis=1)
                    b_blks = qh_bad[: n_blk * k_sub].reshape(n_blk, k_sub).mean(axis=1)
                    d_blks = g_blks - b_blks
                    sub_k_stats[f"K{k_sub}"] = {
                        "dq_mean": round(float(np.mean(d_blks)), 4),
                        "rank_acc": round(float(np.mean(d_blks > 0.0)) if dq_mean >= 0 else float(np.mean(d_blks < 0.0)), 4),
                        "blunder_beats_good_rate": round(float(np.mean(b_blks >= g_blks)), 4),
                    }
                short_q[f"H{H}"] = {
                    "dq_k32": round(float(np.mean(qh_good - qh_bad)), 4),
                    **sub_k_stats,
                }

            rec = {
                "idx": idx_t,
                "category": item["category"],
                "t_sec": item["t_sec"],
                "threat": item["threat"],
                "card_good": item["card_good"],
                "card_bad": item["card_bad"],
                "v_critic_root": round(float(val_mat[0, 0]), 4),
                "v_pi_mc32": round(v_pi, 4),
                "q_good_mc32": round(q_good, 4),
                "q_bad_mc32": round(q_bad, 4),
                "dq_good_minus_bad": round(dq_mean, 4),
                "dq_se_paired": round(dq_se, 4),
                "gae_by_lambda": gae_by_lam,
                "short_horizon_boot_q": short_q,
            }
            tactical_records.append(rec)
            print(
                f"  [tac {idx_t+1:02d}/{len(tac_bank)} {item['category']}] {item['threat']} | "
                f"good={item['card_good']} (Q={q_good:+.3f}) vs bad={item['card_bad']} (Q={q_bad:+.3f}) | "
                f"dQ*={dq_mean:+.3f}±{dq_se:.3f} | blunder_A>0: lam0.975={gae_by_lam['0.975']['blunder_pos_rate']*100:.1f}% vs lam0.90={gae_by_lam['0.9']['blunder_pos_rate']*100:.1f}% vs lam0.75={gae_by_lam['0.75']['blunder_pos_rate']*100:.1f}%",
                flush=True,
            )

    snap_env.close()
    eval_env.close()

    # --- STEP 4: AGGREGATE GAE(LAMBDA) & SHORT-HORIZON Q BENCHMARK ACROSS VALIDATED TACTICAL STATES ---
    # Filter to states where ground-truth paired K=32 confirms good beats bad by at least +0.04 (non-degenerate tactical gap)
    confirmed = [r for r in tactical_records if r["dq_good_minus_bad"] >= 0.04]
    splash_sub = [r for r in confirmed if r["category"] == "splash_vs_swarm"]

    def _agg_lambda_table(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {}
        tbl = {}
        for lam in LAMBDAS:
            lk = str(lam)
            blunder_pos = []
            sign_acc = []
            pair_acc = []
            snr_list = []
            sq_errs = []
            biases = []
            stds = []
            for r in subset:
                g = r["gae_by_lambda"][lk]
                a_star_good = r["q_good_mc32"] - r["v_pi_mc32"]
                a_star_bad = r["q_bad_mc32"] - r["v_pi_mc32"]
                gs = np.asarray(g["good_samples"], dtype=np.float64)
                bs = np.asarray(g["bad_samples"], dtype=np.float64)
                blunder_pos.append(float(np.mean(bs > 0.0)))
                pair_acc.append(float(g["unpaired_rank_acc"]))
                if abs(a_star_good) >= 0.02:
                    sign_acc.append(float(np.mean(np.sign(gs) == np.sign(a_star_good))))
                if abs(a_star_bad) >= 0.02:
                    sign_acc.append(float(np.mean(np.sign(bs) == np.sign(a_star_bad))))
                denom = np.sqrt(0.5 * (np.var(gs, ddof=1) + np.var(bs, ddof=1)))
                snr_list.append(float((np.mean(gs) - np.mean(bs)) / max(1e-6, denom)))
                sq_errs.extend(((gs - a_star_good) ** 2).tolist())
                sq_errs.extend(((bs - a_star_bad) ** 2).tolist())
                biases.append(0.5 * (abs(float(np.mean(gs)) - a_star_good) + abs(float(np.mean(bs)) - a_star_bad)))
                stds.append(0.5 * (float(np.std(gs, ddof=1)) + float(np.std(bs, ddof=1))))
            tbl[lk] = {
                "blunder_false_pos_pct": round(100.0 * float(np.mean(blunder_pos)), 2),
                "single_rollout_pair_rank_pct": round(100.0 * float(np.mean(pair_acc)), 2),
                "adv_sign_acc_pct": round(100.0 * float(np.mean(sign_acc)), 2) if sign_acc else None,
                "mean_snr": round(float(np.mean(snr_list)), 4),
                "rmse_vs_true_adv": round(float(np.sqrt(np.mean(sq_errs))), 4),
                "mean_abs_bias": round(float(np.mean(biases)), 4),
                "mean_within_std": round(float(np.mean(stds)), 4),
            }
        return tbl

    def _agg_short_q(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {}
        out_s = {}
        true_dqs = np.array([r["dq_good_minus_bad"] for r in subset], dtype=np.float64)
        for H in (8, 12, 20):
            hk = f"H{H}"
            pred_dqs = np.array([r["short_horizon_boot_q"][hk]["dq_k32"] for r in subset], dtype=np.float64)
            out_s[hk] = {
                "corr_with_mc32_dq": round(_pearson(pred_dqs, true_dqs), 4),
                "rmse_dq": round(float(np.sqrt(np.mean((pred_dqs - true_dqs) ** 2))), 4),
                "K4_pair_rank_pct": round(100.0 * float(np.mean([r["short_horizon_boot_q"][hk]["K4"]["rank_acc"] for r in subset])), 2),
                "K8_pair_rank_pct": round(100.0 * float(np.mean([r["short_horizon_boot_q"][hk]["K8"]["rank_acc"] for r in subset])), 2),
            }
        return out_s

    summary = {
        "checkpoint_update": cur_u,
        "gamma": GAMMA,
        "k_rollouts": k_ro,
        "total_wall_seconds": round(time.perf_counter() - t0_all, 1),
        "bank_b_critic_ev_k1_vs_k32": bank_b_report,
        "bank_a_counts": {
            "total_tactical_states": len(tactical_records),
            "confirmed_positive_dq_states": len(confirmed),
            "confirmed_splash_vs_swarm_states": len(splash_sub),
            "mean_true_dq_all": round(float(np.mean([r["dq_good_minus_bad"] for r in tactical_records])), 4) if tactical_records else 0.0,
            "mean_true_dq_confirmed": round(float(np.mean([r["dq_good_minus_bad"] for r in confirmed])), 4) if confirmed else 0.0,
            "mean_true_dq_splash_vs_swarm": round(float(np.mean([r["dq_good_minus_bad"] for r in splash_sub])), 4) if splash_sub else 0.0,
        },
        "gae_lambda_benchmark_confirmed_all": _agg_lambda_table(confirmed),
        "gae_lambda_benchmark_splash_vs_swarm": _agg_lambda_table(splash_sub),
        "short_horizon_vine_q_benchmark": _agg_short_q(confirmed),
        "per_state_tactical": [
            {k: v for k, v in r.items() if k != "gae_by_lambda"}
            | {
                "gae_summary": {
                    lk: {kk: round(vv, 4) for kk, vv in gv.items() if kk not in ("good_samples", "bad_samples")}
                    for lk, gv in r["gae_by_lambda"].items()
                    if lk in ("0.0", "0.75", "0.85", "0.9", "0.95", "0.975", "1.0")
                }
            }
            for r in tactical_records
        ],
    }
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[branched_q] Saved full JSON report to {args.out_json} in {summary['total_wall_seconds']}s!", flush=True)
    print("BRANCHED_Q_SUMMARY:" + json.dumps({k: v for k, v in summary.items() if k != "per_state_tactical"}))


if __name__ == "__main__":
    main()
