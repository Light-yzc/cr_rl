#!/usr/bin/env python3
"""Build Frozen, Disjoint, Reproducible Critic + Counterfactual-Q Benchmark (v2).

Strict compliance with the 6-point experimental protocol:
  1. Locked environment & policy metadata (JAR SHA256, checkpoint SHA256, deck pool, seeds).
  2. Strict zero-overlap source-match & RNG-seed separation across 5 splits:
       - `Train_Stream` (seed 10_000_000): `1,024` independent complete 151-deck self-play
         matches (`2,048` seat episodes, ~750K-850K real chronological decision steps) for
         realistic low-reuse online Critic learning.
       - `Val_MC` (seed 20_000_000): `256` root states from `256` DISJOINT matches (1 state/match),
         each rolled out `K=32` independent full games (`8,192` games).
       - `Test_MC` (seed 30_000_000): `256` root states from `256` DISJOINT matches (1 state/match),
         each rolled out `K=32` independent full games (`8,192` games).
       - `Val_CFQ` (seed 40_000_000): `64` choice states from `64` DISJOINT matches, all legal
         macro arms rolled out `K_gt=24` full MC games (Seed Stream A) -> `Q_GT(s,a)`, exact
         policy-weighted `V_GT(s) = sum_a pi(a|s) Q_GT(s,a)`, `A_GT(s,a)`, PLUS `K_est=4`
         strictly independent-seed (Seed Stream B, zero overlap with A!) 1-step & 8s (`H=20`)
         lookahead trajectories.
       - `Test_CFQ` (seed 50_000_000): `64` choice states from `64` DISJOINT matches, identical structure.
  3. Full chronological `raw_prefix` & `ep_prefix` saved for every Val/Test state so ANY unfrozen
     Critic backbone recomputes exact current-weight recurrent states from `t=0`!
  4. CUDA-Graphed `FastInPlaceRolloutRunner` (~1.5ms/step) + exact `kda_states/gqa_caches` snapshot copy.
"""
from __future__ import annotations

import argparse
import hashlib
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

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import (
    enemy_priv_indices,
    state_model_from_checkpoint,
)
from cr_rl.training.rewards import RewardConfig, shaped_rewards


GAMMA = 0.9997
SHORT_GAMMA = 0.975
DECISION_TICKS = 8
MAX_STEPS = 580


def sha256_short(path: Path) -> str:
    if not path.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def _count_live_troops(raw_row: np.ndarray, schema) -> tuple[int, int, bool]:
    h_ints = int(schema.header_ints)
    e_ints = int(schema.entity_ints)
    e_kind = int(schema.entity["kind"])
    e_hp = int(schema.entity["hp"])
    e_flg = int(schema.entity["flags"])
    e_side = int(schema.entity["side"])
    n_ent = min(int(raw_row[S.H_ENTITY_COUNT]), (len(raw_row) - h_ints) // e_ints)
    own_c = 0
    ene_c = 0
    for i in range(n_ent):
        at = h_ints + i * e_ints
        if int(raw_row[at + e_kind]) != S.KIND_CHARACTER:
            continue
        if int(raw_row[at + e_hp]) <= 0 or (int(raw_row[at + e_flg]) & S.F_ALIVE) == 0:
            continue
        if int(raw_row[at + e_side]) == 0:
            own_c += 1
        else:
            ene_c += 1
    return own_c, ene_c, (own_c >= 1 and ene_c >= 1)


def _discounted_mc(rewards: np.ndarray, gamma: float) -> np.ndarray:
    T = len(rewards)
    out = np.zeros(T, dtype=np.float32)
    acc = 0.0
    for t in range(T - 1, -1, -1):
        acc = float(rewards[t]) + gamma * acc
        out[t] = acc
    return out


def _snapshot_runner_lane(runner: FastInPlaceRolloutRunner, lane_i: int) -> dict[str, Any]:
    s_lo, s_hi = 2 * lane_i, 2 * lane_i + 2
    pos2 = runner.positions[s_lo:s_hi].detach().cpu().clone()
    max_p = max(1, int(pos2.max().item()))
    kda2 = [
        s[s_lo:s_hi].detach().cpu().clone() if s is not None else None
        for s in runner.kda_states
    ]
    gk2 = [
        k[s_lo:s_hi, :, :max_p, :].detach().cpu().clone() if k is not None else None
        for k in runner.gqa_k_caches
    ]
    gv2 = [
        v[s_lo:s_hi, :, :max_p, :].detach().cpu().clone() if v is not None else None
        for v in runner.gqa_v_caches
    ]
    return {"pos2": pos2, "max_p": max_p, "kda2": kda2, "gk2": gk2, "gv2": gv2}


def _restore_runner_block(runner: FastInPlaceRolloutRunner, snap: dict[str, Any], lo: int, hi: int, device: torch.device) -> None:
    k_rep = hi - lo
    s_lo, s_hi = 2 * lo, 2 * hi
    mp = int(snap["max_p"])
    runner.positions[s_lo:s_hi].copy_(snap["pos2"].to(device).repeat(k_rep))
    for l_i in range(len(runner.kda_states)):
        if runner.kda_states[l_i] is not None:
            runner.kda_states[l_i][s_lo:s_hi].copy_(snap["kda2"][l_i].to(device).repeat(k_rep, 1, 1, 1))
        else:
            runner.gqa_k_caches[l_i][s_lo:s_hi, :, :mp, :].copy_(
                snap["gk2"][l_i].to(device=device, dtype=runner.kv_dtype).repeat(k_rep, 1, 1, 1)
            )
            runner.gqa_v_caches[l_i][s_lo:s_hi, :, :mp, :].copy_(
                snap["gv2"][l_i].to(device=device, dtype=runner.kv_dtype).repeat(k_rep, 1, 1, 1)
            )


def _step_flags(env: CrForgeVector, live: np.ndarray, lanes_n: int, info_cols: dict[str, int]):
    done_now = env.dones[:lanes_n].astype(bool).copy() & live
    fault_c = env.vector.infos[:lanes_n, info_cols["fault"]].copy() if "fault" in info_cols else np.zeros(lanes_n, np.int32)
    trunc_c = env.vector.infos[:lanes_n, info_cols["truncated"]].copy() if "truncated" in info_cols else np.zeros(lanes_n, np.int32)
    faulted = fault_c != 0
    truncated = done_now & (trunc_c.astype(bool) | faulted)
    terminated = done_now & ~truncated
    return done_now, terminated, truncated, faulted


@torch.no_grad()
def collect_train_stream(
    actor,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_games: int,
    seed_base: int,
    device: torch.device,
    threads: int,
    out_path: Path,
) -> dict[str, Any]:
    """Collect `n_games` independent complete 151-deck self-play games (both seats = `2*n_games` episodes)."""
    t0 = time.perf_counter()
    lanes = min(256, n_games)
    env = CrForgeVector(count=lanes, threads=threads, independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(False)
    schema = env.vector.schema
    info_cols = schema.info
    gpu_adapter = GPUObservationAdapter(adapter, device)
    priv_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    reward_cfg = RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0)
    runner = FastInPlaceRolloutRunner(actor, max_batch=2 * lanes, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(seed_base)
    t_gen = torch.Generator(device=device)
    t_gen.manual_seed(seed_base + 17)
    n_decks = len(decks)
    episodes: list[dict[str, Any]] = []
    n_waves = (n_games + lanes - 1) // lanes
    games_done = 0
    total_frames = 0

    for w in range(n_waves):
        cur_lanes = min(lanes, n_games - games_done)
        for l in range(lanes):
            sd = int(rng.integers(1, 2**31 - 1))
            d0 = int(rng.integers(0, n_decks))
            d1 = int(rng.integers(0, n_decks))
            env.vector.reset_env(l, sd, decks[d0], decks[d1], forms[d0], forms[d1])
        runner.reset_all()
        live = np.zeros(lanes, dtype=bool)
        live[:cur_lanes] = True

        obs_buf = [[] for _ in range(cur_lanes)]
        ep_buf = [[] for _ in range(cur_lanes)]
        rew_buf = [[] for _ in range(cur_lanes)]
        term_rew_buf = [[] for _ in range(cur_lanes)]
        term_buf = [[] for _ in range(cur_lanes)]

        for _ in range(MAX_STEPS):
            if not live.any():
                break
            raw_pre = env.observations.copy()
            masks_2d = env.masks.copy()
            if not live.all():
                masks_2d[~live, :, 1:] = False
                masks_2d[~live, :, 0] = True

            flat_raw = torch.as_tensor(raw_pre.reshape(2 * lanes, -1), dtype=torch.int32, device=device)
            flat_m = torch.as_tensor(masks_2d.reshape(2 * lanes, -1), dtype=torch.bool, device=device)
            ht, et, emt, hdt = gpu_adapter(flat_raw, 64)
            val_2s = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
            u_m = torch.rand((2 * lanes,), generator=t_gen, device=device, dtype=torch.float32)
            u_t = torch.rand((2 * lanes,), generator=t_gen, device=device, dtype=torch.float32)
            acts_g, _ = runner.step_gpu(ht, et, emt, flat_m, hdt, val_2s, u_m, u_t)
            acts = acts_g.cpu().numpy().reshape(lanes, 2).astype(np.int32)
            acts[~live] = 0

            prev_live = live.copy()
            env.actions[:] = acts
            env.vector.step_lanes(np.flatnonzero(live))
            raw_post = env.observations
            raw_rew = env.rewards.copy().astype(np.float32)
            done_now, terminated, truncated, faulted = _step_flags(env, live, lanes, info_cols)
            sr, _ = shaped_rewards(raw_pre, raw_post, acts, raw_rew, terminated, schema, GAMMA, reward_cfg, faulted=faulted)

            for l in range(cur_lanes):
                if not prev_live[l]:
                    continue
                obs_buf[l].append(raw_pre[l])
                ep_buf[l].append(np.stack([raw_pre[l, 1, priv_idx], raw_pre[l, 0, priv_idx]], axis=0))
                rew_buf[l].append(sr[l])
                term_rew_buf[l].append(raw_rew[l])
                term_buf[l].append(bool(terminated[l]))
            live &= ~done_now

        for l in range(cur_lanes):
            if not term_buf[l] or not term_buf[l][-1]:
                continue
            arr_obs = np.stack(obs_buf[l], axis=0)
            arr_ep = np.stack(ep_buf[l], axis=0)
            arr_r = np.stack(rew_buf[l], axis=0).astype(np.float32)
            arr_tr = np.stack(term_rew_buf[l], axis=0).astype(np.float32)
            arr_t = np.asarray(term_buf[l], dtype=bool)
            game_id = games_done + l
            for seat in (0, 1):
                r_s = arr_r[:, seat]
                episodes.append(
                    {
                        "game_id": int(game_id),
                        "seat": int(seat),
                        "raw_obs": arr_obs[:, seat].astype(np.int32, copy=True),
                        "enemy_priv": arr_ep[:, seat].astype(np.int32, copy=True),
                        "rewards": r_s.astype(np.float32, copy=True),
                        "term_rewards": arr_tr[:, seat].astype(np.float32, copy=True),
                        "terminated": arr_t.copy(),
                        "mc_returns": _discounted_mc(r_s, GAMMA),
                        "short_returns": _discounted_mc(r_s, SHORT_GAMMA),
                    }
                )
                total_frames += len(r_s)
        games_done += cur_lanes
        print(
            f"[Train_Stream] wave {w + 1}/{n_waves}: {games_done}/{n_games} games, "
            f"{len(episodes)} seat episodes, {total_frames:,} frames ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    env.close()
    payload = {
        "split": "train_stream",
        "seed_base": seed_base,
        "n_games_requested": n_games,
        "n_episodes": len(episodes),
        "total_frames": total_frames,
        "gamma": GAMMA,
        "short_gamma": SHORT_GAMMA,
        "episodes": episodes,
    }
    torch.save(payload, out_path)
    return {"n_episodes": len(episodes), "total_frames": total_frames, "seconds": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def collect_mc_split(
    split_name: str,
    actor,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_states: int,
    k_ro: int,
    seed_base: int,
    device: torch.device,
    threads: int,
    out_path: Path,
) -> dict[str, Any]:
    """Harvest `n_states` root states from `n_states` DISJOINT matches (1 state/match) + K=32 MC."""
    t0 = time.perf_counter()
    chunk_sz = 64
    assert n_states % chunk_sz == 0
    scan_lanes = 64
    batch_states = 16
    eval_lanes = batch_states * k_ro  # 512 concurrent CUDA-graphed lanes!

    scan_env = CrForgeVector(count=scan_lanes, threads=max(4, threads // 2), independent=True, decision_ticks=DECISION_TICKS)
    snap_env = CrForgeVector(count=chunk_sz, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    eval_env = CrForgeVector(count=eval_lanes, threads=threads, independent=True, decision_ticks=DECISION_TICKS)
    scan_env.set_autoreset(False)
    snap_env.set_autoreset(False)
    eval_env.set_autoreset(False)

    schema = scan_env.vector.schema
    info_cols = schema.info
    gpu_adapter = GPUObservationAdapter(adapter, device)
    priv_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    reward_cfg = RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0)
    runner_scan = FastInPlaceRolloutRunner(actor, max_batch=2 * scan_lanes, entity_limit=64, max_cap=1024)
    runner_eval = FastInPlaceRolloutRunner(actor, max_batch=2 * eval_lanes, entity_limit=64, max_cap=1024)

    eval_raw_pin = torch.empty((eval_lanes, 2, schema.seat_ints), dtype=torch.int32, pin_memory=True)
    eval_mask_pin = torch.empty((eval_lanes, 2, 2307), dtype=torch.bool, pin_memory=True)
    eval_raw_gpu = torch.empty((2 * eval_lanes, schema.seat_ints), dtype=torch.int32, device=device)
    eval_mask_gpu = torch.empty((2 * eval_lanes, 2307), dtype=torch.bool, device=device)

    n_decks = len(decks)
    n_chunks = n_states // chunk_sz
    items: list[dict[str, Any]] = []
    match_uid = 0

    for ch in range(n_chunks):
        rng = np.random.default_rng(seed_base + ch * 100_003)
        t_gen_scan = torch.Generator(device=device)
        t_gen_scan.manual_seed(seed_base + ch * 100_003 + 11)
        t_gen_eval = torch.Generator(device=device)
        t_gen_eval.manual_seed(seed_base + ch * 100_003 + 7919)

        phase_quota = {0: 21, 1: 22, 2: 21}  # 21 Early + 22 Mid + 21 Late = 64
        phase_got = {0: 0, 1: 0, 2: 0}
        chunk_meta: list[dict[str, Any]] = []
        wave_try = 0

        while len(chunk_meta) < chunk_sz:
            wave_try += 1
            for l in range(scan_lanes):
                sd = int(rng.integers(1, 2**31 - 1))
                d0 = int(rng.integers(0, n_decks))
                d1 = int(rng.integers(0, n_decks))
                scan_env.vector.reset_env(l, sd, decks[d0], decks[d1], forms[d0], forms[d1])
            runner_scan.reset_all()
            live = np.ones(scan_lanes, dtype=bool)
            taken = np.zeros(scan_lanes, dtype=bool)  # STRICTLY MAX 1 STATE PER MATCH!
            hist = [[] for _ in range(scan_lanes)]

            for step in range(MAX_STEPS):
                if not live.any() or len(chunk_meta) >= chunk_sz:
                    break
                raw_2d = scan_env.observations.copy()
                masks_2d = scan_env.masks.copy()
                if not live.all():
                    masks_2d[~live, :, 1:] = False
                    masks_2d[~live, :, 0] = True
                for l in range(scan_lanes):
                    if live[l]:
                        hist[l].append(raw_2d[l])

                if step >= 20 and (step % 5 == 0):
                    for l in rng.permutation(np.flatnonzero(live & (~taken))):
                        if len(chunk_meta) >= chunk_sz:
                            break
                        li = int(l)
                        t_sec = float(raw_2d[li, 0, S.H_TIME_MS]) / 1000.0
                        ph = 0 if t_sec < 60.0 else (1 if t_sec < 120.0 else 2)
                        if phase_got[ph] >= phase_quota[ph] and wave_try < 6:
                            continue
                        seat = int(rng.integers(0, 2))
                        own_c, ene_c, is_clash = _count_live_troops(raw_2d[li, seat], schema)
                        if (len(chunk_meta) % 2 == 0) and (not is_clash) and step < 360 and wave_try < 5:
                            continue
                        slot_idx = len(chunk_meta)
                        snap_env.vector.fork_from_lane(scan_env.vector, li, [slot_idx])
                        taken[li] = True
                        phase_got[ph] += 1
                        match_uid += 1
                        pre_both = np.stack(hist[li], axis=0).astype(np.int32)
                        chunk_meta.append(
                            {
                                "snap_slot": slot_idx,
                                "match_uid": int(match_uid),
                                "seat": seat,
                                "step": int(step),
                                "time_sec": round(t_sec, 2),
                                "phase": int(ph),
                                "is_clash": int(is_clash),
                                "own_troops": int(own_c),
                                "ene_troops": int(ene_c),
                                "runner_snap": _snapshot_runner_lane(runner_scan, li),
                                "raw_prefix": pre_both[:, seat].copy(),
                                "ep_prefix": pre_both[:, 1 - seat, :][:, priv_idx].copy(),
                            }
                        )

                flat_raw = torch.as_tensor(raw_2d.reshape(2 * scan_lanes, -1), dtype=torch.int32, device=device)
                flat_m = torch.as_tensor(masks_2d.reshape(2 * scan_lanes, -1), dtype=torch.bool, device=device)
                ht, et, emt, hdt = gpu_adapter(flat_raw, 64)
                val_2s = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
                u_m = torch.rand((2 * scan_lanes,), generator=t_gen_scan, device=device, dtype=torch.float32)
                u_t = torch.rand((2 * scan_lanes,), generator=t_gen_scan, device=device, dtype=torch.float32)
                acts_g, _ = runner_scan.step_gpu(ht, et, emt, flat_m, hdt, val_2s, u_m, u_t)
                acts = acts_g.cpu().numpy().reshape(scan_lanes, 2).astype(np.int32)
                acts[~live] = 0
                scan_env.actions[:] = acts
                scan_env.vector.step_lanes(np.flatnonzero(live))
                live &= ~scan_env.dones.astype(bool)

        # Roll out K=32 games in 4 waves of 512 concurrent CUDA-Graphed lanes
        for w_off in range(0, chunk_sz, batch_states):
            sub_items = chunk_meta[w_off : w_off + batch_states]
            b_n = len(sub_items)
            lanes_n = b_n * k_ro
            lane_seats = np.zeros(lanes_n, dtype=np.int64)
            runner_eval.reset_all()

            for bi, it in enumerate(sub_items):
                lo, hi = bi * k_ro, (bi + 1) * k_ro
                eval_env.vector.fork_from_lane(snap_env.vector, int(it["snap_slot"]), list(range(lo, hi)))
                lane_seats[lo:hi] = int(it["seat"])
                _restore_runner_block(runner_eval, it["runner_snap"], lo, hi, device)

            ret_acc = np.zeros(lanes_n, dtype=np.float64)
            disc = np.ones(lanes_n, dtype=np.float64)
            live = np.ones(lanes_n, dtype=bool)

            for _ in range(850):
                if not live.any():
                    break
                raw_pre = eval_env.observations[:lanes_n].copy()
                eval_raw_pin[:lanes_n].copy_(torch.from_numpy(raw_pre))
                eval_mask_pin[:lanes_n].copy_(torch.from_numpy(eval_env.masks[:lanes_n]))
                if not live.all():
                    dead_t = torch.from_numpy(~live)
                    eval_mask_pin[:lanes_n][dead_t, :, 1:] = False
                    eval_mask_pin[:lanes_n][dead_t, :, 0] = True
                eval_raw_gpu[: 2 * lanes_n].copy_(eval_raw_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
                eval_mask_gpu[: 2 * lanes_n].copy_(eval_mask_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
                ht_e, et_e, emt_e, hdt_e = gpu_adapter(eval_raw_gpu[: 2 * lanes_n], 64)
                val_e = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
                u_m = torch.rand((2 * lanes_n,), generator=t_gen_eval, device=device, dtype=torch.float32)
                u_t = torch.rand((2 * lanes_n,), generator=t_gen_eval, device=device, dtype=torch.float32)
                acts_e, _ = runner_eval.step_gpu(ht_e, et_e, emt_e, eval_mask_gpu[: 2 * lanes_n], hdt_e, val_e, u_m, u_t)
                acts_2 = acts_e.cpu().numpy().reshape(lanes_n, 2)
                acts_2[~live] = 0
                eval_env.actions[:lanes_n] = acts_2
                eval_env.vector.step_lanes(np.flatnonzero(live))

                raw_post = eval_env.observations[:lanes_n]
                raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
                done_now, terminated, _, faulted = _step_flags(eval_env, live, lanes_n, info_cols)
                sr, _ = shaped_rewards(raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, reward_cfg, faulted=faulted)
                step_r = sr[np.arange(lanes_n), lane_seats]
                ret_acc[live] += disc[live] * step_r[live]
                disc[live] *= GAMMA
                live &= ~done_now

            for bi, it in enumerate(sub_items):
                g_k = ret_acc[bi * k_ro : (bi + 1) * k_ro].astype(np.float32)
                it.pop("runner_snap", None)
                it["g_k"] = g_k
                it["v_mc"] = float(np.mean(g_k))
                it["within_var"] = float(np.var(g_k, ddof=1)) if k_ro > 1 else 0.0
                items.append(it)

        print(
            f"[{split_name}] chunk {ch + 1}/{n_chunks}: {len(items)}/{n_states} states "
            f"(mean_within_var={np.mean([x['within_var'] for x in items]):.4f}, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    scan_env.close()
    snap_env.close()
    eval_env.close()
    payload = {
        "split": split_name,
        "seed_base": seed_base,
        "n_states": len(items),
        "k_ro": k_ro,
        "gamma": GAMMA,
        "items": items,
    }
    torch.save(payload, out_path)
    return {"n_states": len(items), "k_ro": k_ro, "seconds": round(time.perf_counter() - t0, 1)}


@torch.no_grad()
def collect_cfq_split(
    split_name: str,
    actor,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_states: int,
    k_gt: int,
    k_est: int,
    h_est: int,
    seed_base: int,
    device: torch.device,
    threads: int,
    out_path: Path,
) -> dict[str, Any]:
    """Harvest `n_states` disjoint choice states + all legal arms with:
       - Seed Stream A (`K_gt=24` full MC games) -> `Q_GT(s,a)`, policy-weighted `V_GT(s)`, `A_GT(s,a)`.
       - Seed Stream B (`K_est=4` independent-seed 1-step & `H=20` lookahead branches, ZERO overlap with A!).
    """
    t0 = time.perf_counter()
    scan_lanes = 64
    eval_lanes = 480  # 20 arms x K_gt=24 concurrently!

    scan_env = CrForgeVector(count=scan_lanes, threads=max(4, threads // 2), independent=True, decision_ticks=DECISION_TICKS)
    snap_env = CrForgeVector(count=n_states, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    eval_env = CrForgeVector(count=eval_lanes, threads=threads, independent=True, decision_ticks=DECISION_TICKS)
    scan_env.set_autoreset(False)
    snap_env.set_autoreset(False)
    eval_env.set_autoreset(False)

    schema = scan_env.vector.schema
    info_cols = schema.info
    gpu_adapter = GPUObservationAdapter(adapter, device)
    priv_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    reward_cfg = RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0)
    runner_scan = FastInPlaceRolloutRunner(actor, max_batch=2 * scan_lanes, entity_limit=64, max_cap=1024)
    runner_eval = FastInPlaceRolloutRunner(actor, max_batch=2 * eval_lanes, entity_limit=64, max_cap=1024)

    eval_raw_pin = torch.empty((eval_lanes, 2, schema.seat_ints), dtype=torch.int32, pin_memory=True)
    eval_mask_pin = torch.empty((eval_lanes, 2, 2307), dtype=torch.bool, pin_memory=True)
    eval_raw_gpu = torch.empty((2 * eval_lanes, schema.seat_ints), dtype=torch.int32, device=device)
    eval_mask_gpu = torch.empty((2 * eval_lanes, 2307), dtype=torch.bool, device=device)

    rng = np.random.default_rng(seed_base)
    t_gen_scan = torch.Generator(device=device)
    t_gen_scan.manual_seed(seed_base + 13)
    n_decks = len(decks)
    states_meta: list[dict[str, Any]] = []
    prefix_both_list: list[np.ndarray] = []

    # 1) Harvest n_states disjoint multi-choice states (1 state per match!)
    while len(states_meta) < n_states:
        for l in range(scan_lanes):
            sd = int(rng.integers(1, 2**31 - 1))
            d0 = int(rng.integers(0, n_decks))
            d1 = int(rng.integers(0, n_decks))
            scan_env.vector.reset_env(l, sd, decks[d0], decks[d1], forms[d0], forms[d1])
        runner_scan.reset_all()
        live = np.ones(scan_lanes, dtype=bool)
        taken = np.zeros(scan_lanes, dtype=bool)
        hist = [[] for _ in range(scan_lanes)]

        for step in range(MAX_STEPS):
            if not live.any() or len(states_meta) >= n_states:
                break
            raw_2d = scan_env.observations.copy()
            masks_2d = scan_env.masks.copy()
            if not live.all():
                masks_2d[~live, :, 1:] = False
                masks_2d[~live, :, 0] = True
            for l in range(scan_lanes):
                if live[l]:
                    hist[l].append(raw_2d[l])

            if step >= 18 and (step % 6 == 0):
                for l in rng.permutation(np.flatnonzero(live & (~taken))):
                    if len(states_meta) >= n_states:
                        break
                    li = int(l)
                    seat = int(rng.integers(0, 2))
                    m_seat = masks_2d[li, seat]
                    slot_leg = m_seat[1:2305].reshape(4, 576).any(axis=-1)
                    if not (bool(m_seat[0]) and int(slot_leg.sum()) >= 2):
                        continue
                    t_sec = float(raw_2d[li, seat, S.H_TIME_MS]) / 1000.0
                    _, _, is_clash = _count_live_troops(raw_2d[li, seat], schema)
                    want_clash = (len(states_meta) % 3) != 0
                    if want_clash and (not is_clash) and step < 300:
                        continue
                    idx = len(states_meta)
                    snap_env.vector.fork_from_lane(scan_env.vector, li, [idx])
                    taken[li] = True
                    pre_both = np.stack(hist[li], axis=0).astype(np.int32)
                    prefix_both_list.append(pre_both)
                    arms = [0] + [s + 1 for s in range(4) if bool(slot_leg[s])]
                    states_meta.append(
                        {
                            "state_idx": idx,
                            "seat": seat,
                            "step": int(step),
                            "time_sec": round(t_sec, 2),
                            "is_clash": int(is_clash),
                            "arms": arms,
                            "root_mask_both": masks_2d[li].copy(),
                            "runner_snap": _snapshot_runner_lane(runner_scan, li),
                            "raw_prefix": pre_both[:, seat].copy(),
                            "ep_prefix": pre_both[:, 1 - seat, :][:, priv_idx].copy(),
                        }
                    )

            flat_raw = torch.as_tensor(raw_2d.reshape(2 * scan_lanes, -1), dtype=torch.int32, device=device)
            flat_m = torch.as_tensor(masks_2d.reshape(2 * scan_lanes, -1), dtype=torch.bool, device=device)
            ht, et, emt, hdt = gpu_adapter(flat_raw, 64)
            val_2s = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
            u_m = torch.rand((2 * scan_lanes,), generator=t_gen_scan, device=device, dtype=torch.float32)
            u_t = torch.rand((2 * scan_lanes,), generator=t_gen_scan, device=device, dtype=torch.float32)
            acts_g, _ = runner_scan.step_gpu(ht, et, emt, flat_m, hdt, val_2s, u_m, u_t)
            acts = acts_g.cpu().numpy().reshape(scan_lanes, 2).astype(np.int32)
            acts[~live] = 0
            scan_env.actions[:] = acts
            scan_env.vector.step_lanes(np.flatnonzero(live))
            live &= ~scan_env.dones.astype(bool)

    # 2) Compute exact actor pi(a|s) & argmax tile action for every arm at root
    for i, sm in enumerate(states_meta):
        pre_both = prefix_both_list[i]
        t_pre = len(pre_both)
        if t_pre <= 1:
            m_pair = actor.initial_state(2, device=device)
        else:
            pre_t = torch.as_tensor(pre_both[:-1].transpose(1, 0, 2).reshape(2 * (t_pre - 1), -1), dtype=torch.int32, device=device)
            h_p, e_p, em_p, _ = gpu_adapter(pre_t, 64)
            h_p = h_p.reshape(2, t_pre - 1, -1)
            e_p = e_p.reshape(2, t_pre - 1, 64, -1)
            em_p = em_p.reshape(2, t_pre - 1, 64)
            _, _, _, _, m_pair, _, _, _, _ = actor._encode_state_sequence(h_p, e_p, em_p, need_tokens=False)

        seat = sm["seat"]
        root_raw = torch.as_tensor(pre_both[-1], dtype=torch.int32, device=device)
        root_mask = torch.as_tensor(sm["root_mask_both"], dtype=torch.bool, device=device)
        h_r, e_r, em_r, hd_r = gpu_adapter(root_raw, 64)
        card_lp, card_leg, tile_leg, _, ctx_r, tok_r, fe_r, fm_r, cf_r, hands_r, zc_r, _ = actor._step_card_logp(
            h_r, e_r, em_r, root_mask, state=m_pair, hand_card_ids=hd_r
        )
        probs_seat = (card_lp[seat].float().exp() * card_leg[seat].float()).cpu().numpy()
        arm_probs = np.asarray([probs_seat[a] for a in sm["arms"]], dtype=np.float64)
        arm_probs = arm_probs / max(1e-12, float(arm_probs.sum()))
        sm["arm_probs"] = arm_probs.astype(np.float32)

        arm_actions = []
        for a in sm["arms"]:
            if a == 0:
                arm_actions.append(0)
            else:
                slot = a - 1
                pr = torch.tensor([seat], dtype=torch.long, device=device)
                cs = torch.tensor([slot], dtype=torch.long, device=device)
                t_logits = actor._eval_selected_slot_tiles(pr, cs, ctx_r, tok_r, fe_r, fm_r, cf_r, hands_r, z_coarse=zc_r)
                t_leg = tile_leg[seat, slot]
                best_t = int(t_logits[0].masked_fill(~t_leg, -torch.inf).argmax().item())
                arm_actions.append(1 + slot * 576 + best_t)
        sm["arm_actions"] = arm_actions

    arm_tasks: list[tuple[int, int]] = [(i, ap) for i, sm in enumerate(states_meta) for ap in range(len(sm["arms"]))]

    # 3A) Ground-truth K_gt=24 full MC rollouts (Seed Stream A: seed_base + 1_000_000)
    t_gen_gt = torch.Generator(device=device)
    t_gen_gt.manual_seed(seed_base + 1_000_000)
    max_arms_gt = eval_lanes // k_gt  # 20 arms concurrently!
    q_gt_map: dict[tuple[int, int], np.ndarray] = {}

    for t_off in range(0, len(arm_tasks), max_arms_gt):
        batch_tasks = arm_tasks[t_off : t_off + max_arms_gt]
        cur_a = len(batch_tasks)
        lanes_n = cur_a * k_gt
        forced_act = np.zeros(lanes_n, dtype=np.int32)
        seat_vec = np.zeros(lanes_n, dtype=np.int64)
        runner_eval.reset_all()

        for bi, (si, ap) in enumerate(batch_tasks):
            sm = states_meta[si]
            lo, hi = bi * k_gt, (bi + 1) * k_gt
            eval_env.vector.fork_from_lane(snap_env.vector, si, list(range(lo, hi)))
            _restore_runner_block(runner_eval, sm["runner_snap"], lo, hi, device)
            forced_act[lo:hi] = int(sm["arm_actions"][ap])
            seat_vec[lo:hi] = int(sm["seat"])

        ret_acc = np.zeros(lanes_n, dtype=np.float64)
        disc = np.ones(lanes_n, dtype=np.float64)
        live = np.ones(lanes_n, dtype=bool)

        for step in range(850):
            if not live.any():
                break
            raw_pre = eval_env.observations[:lanes_n].copy()
            eval_raw_pin[:lanes_n].copy_(torch.from_numpy(raw_pre))
            eval_mask_pin[:lanes_n].copy_(torch.from_numpy(eval_env.masks[:lanes_n]))
            if not live.all():
                dead_t = torch.from_numpy(~live)
                eval_mask_pin[:lanes_n][dead_t, :, 1:] = False
                eval_mask_pin[:lanes_n][dead_t, :, 0] = True
            eval_raw_gpu[: 2 * lanes_n].copy_(eval_raw_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
            eval_mask_gpu[: 2 * lanes_n].copy_(eval_mask_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
            ht_e, et_e, emt_e, hdt_e = gpu_adapter(eval_raw_gpu[: 2 * lanes_n], 64)
            val_e = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
            u_m = torch.rand((2 * lanes_n,), generator=t_gen_gt, device=device, dtype=torch.float32)
            u_t = torch.rand((2 * lanes_n,), generator=t_gen_gt, device=device, dtype=torch.float32)
            acts_e, _ = runner_eval.step_gpu(ht_e, et_e, emt_e, eval_mask_gpu[: 2 * lanes_n], hdt_e, val_e, u_m, u_t)
            acts_2 = acts_e.cpu().numpy().reshape(lanes_n, 2)
            if step == 0:
                acts_2[np.arange(lanes_n), seat_vec] = forced_act
            acts_2[~live] = 0
            eval_env.actions[:lanes_n] = acts_2
            eval_env.vector.step_lanes(np.flatnonzero(live))

            raw_post = eval_env.observations[:lanes_n]
            raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
            done_now, terminated, _, faulted = _step_flags(eval_env, live, lanes_n, info_cols)
            sr, _ = shaped_rewards(raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, reward_cfg, faulted=faulted)
            step_r = sr[np.arange(lanes_n), seat_vec]
            ret_acc[live] += disc[live] * step_r[live]
            disc[live] *= GAMMA
            live &= ~done_now

        for bi, key in enumerate(batch_tasks):
            q_gt_map[key] = ret_acc[bi * k_gt : (bi + 1) * k_gt].astype(np.float32)

    # 3B) Strictly Independent-Seed K_est=4 1-step & H=20 (8.0s) lookahead (Seed Stream B: seed_base + 2_000_000!)
    t_gen_est = torch.Generator(device=device)
    t_gen_est.manual_seed(seed_base + 2_000_000)
    max_arms_est = eval_lanes // k_est
    est_map: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for t_off in range(0, len(arm_tasks), max_arms_est):
        batch_tasks = arm_tasks[t_off : t_off + max_arms_est]
        cur_a = len(batch_tasks)
        lanes_n = cur_a * k_est
        forced_act = np.zeros(lanes_n, dtype=np.int32)
        seat_vec = np.zeros(lanes_n, dtype=np.int64)
        runner_eval.reset_all()

        for bi, (si, ap) in enumerate(batch_tasks):
            sm = states_meta[si]
            lo, hi = bi * k_est, (bi + 1) * k_est
            eval_env.vector.fork_from_lane(snap_env.vector, si, list(range(lo, hi)))
            _restore_runner_block(runner_eval, sm["runner_snap"], lo, hi, device)
            forced_act[lo:hi] = int(sm["arm_actions"][ap])
            seat_vec[lo:hi] = int(sm["seat"])

        ret_h = np.zeros(lanes_n, dtype=np.float64)
        disc = np.ones(lanes_n, dtype=np.float64)
        live = np.ones(lanes_n, dtype=bool)
        r_1 = np.zeros(lanes_n, dtype=np.float32)
        done_1 = np.zeros(lanes_n, dtype=bool)
        obs_steps = [[] for _ in range(lanes_n)]
        ep_steps = [[] for _ in range(lanes_n)]
        r_steps = [[] for _ in range(lanes_n)]
        tr_steps = [[] for _ in range(lanes_n)]
        term_steps = [[] for _ in range(lanes_n)]

        for step in range(h_est):
            if not live.any():
                break
            raw_pre = eval_env.observations[:lanes_n].copy()
            eval_raw_pin[:lanes_n].copy_(torch.from_numpy(raw_pre))
            eval_mask_pin[:lanes_n].copy_(torch.from_numpy(eval_env.masks[:lanes_n]))
            if not live.all():
                dead_t = torch.from_numpy(~live)
                eval_mask_pin[:lanes_n][dead_t, :, 1:] = False
                eval_mask_pin[:lanes_n][dead_t, :, 0] = True
            eval_raw_gpu[: 2 * lanes_n].copy_(eval_raw_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
            eval_mask_gpu[: 2 * lanes_n].copy_(eval_mask_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
            ht_e, et_e, emt_e, hdt_e = gpu_adapter(eval_raw_gpu[: 2 * lanes_n], 64)
            val_e = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
            u_m = torch.rand((2 * lanes_n,), generator=t_gen_est, device=device, dtype=torch.float32)
            u_t = torch.rand((2 * lanes_n,), generator=t_gen_est, device=device, dtype=torch.float32)
            acts_e, _ = runner_eval.step_gpu(ht_e, et_e, emt_e, eval_mask_gpu[: 2 * lanes_n], hdt_e, val_e, u_m, u_t)
            acts_2 = acts_e.cpu().numpy().reshape(lanes_n, 2)
            if step == 0:
                acts_2[np.arange(lanes_n), seat_vec] = forced_act
            acts_2[~live] = 0
            eval_env.actions[:lanes_n] = acts_2
            eval_env.vector.step_lanes(np.flatnonzero(live))

            raw_post = eval_env.observations[:lanes_n].copy()
            raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
            done_now, terminated, _, faulted = _step_flags(eval_env, live, lanes_n, info_cols)
            sr, _ = shaped_rewards(raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, reward_cfg, faulted=faulted)
            step_r = sr[np.arange(lanes_n), seat_vec]
            step_tr = raw_rew[np.arange(lanes_n), seat_vec]

            for lane in range(lanes_n):
                if not live[lane]:
                    continue
                s_l = int(seat_vec[lane])
                obs_steps[lane].append(raw_post[lane, s_l])
                ep_steps[lane].append(raw_post[lane, 1 - s_l, priv_idx])
                r_steps[lane].append(float(step_r[lane]))
                tr_steps[lane].append(float(step_tr[lane]))
                term_steps[lane].append(bool(terminated[lane]))
                if step == 0:
                    r_1[lane] = float(step_r[lane])
                    done_1[lane] = bool(terminated[lane])

            ret_h[live] += disc[live] * step_r[live]
            disc[live] *= GAMMA
            live &= ~done_now

        for bi, key in enumerate(batch_tasks):
            branches = []
            for k in range(k_est):
                lane = bi * k_est + k
                branches.append(
                    {
                        "r_1": float(r_1[lane]),
                        "done_1": bool(done_1[lane]),
                        "sum_r_h": float(ret_h[lane]),
                        "disc_h": float(disc[lane]),
                        "done_h": bool(not live[lane]),
                        "post_raw": np.stack(obs_steps[lane], axis=0).astype(np.int32),
                        "post_ep": np.stack(ep_steps[lane], axis=0).astype(np.int32),
                        "post_r": np.asarray(r_steps[lane], dtype=np.float32),
                        "post_tr": np.asarray(tr_steps[lane], dtype=np.float32),
                        "post_term": np.asarray(term_steps[lane], dtype=bool),
                    }
                )
            est_map[key] = branches

    records = []
    for si, sm in enumerate(states_meta):
        n_a = len(sm["arms"])
        q_mat = np.stack([q_gt_map[(si, ap)] for ap in range(n_a)], axis=0)
        q_mean = q_mat.mean(axis=1).astype(np.float32)
        q_var = q_mat.var(axis=1, ddof=1).astype(np.float32)
        v_pi = float(np.sum(sm["arm_probs"] * q_mean))
        adv_gt = (q_mean - v_pi).astype(np.float32)
        records.append(
            {
                "state_idx": si,
                "seat": sm["seat"],
                "step": sm["step"],
                "time_sec": sm["time_sec"],
                "is_clash": sm["is_clash"],
                "arms": sm["arms"],
                "arm_actions": sm["arm_actions"],
                "arm_probs": sm["arm_probs"],
                "raw_prefix": sm["raw_prefix"],
                "ep_prefix": sm["ep_prefix"],
                "q_gt_mat": q_mat,
                "q_gt": q_mean,
                "q_gt_var": q_var,
                "v_pi_gt": v_pi,
                "adv_gt": adv_gt,
                "est_branches": [est_map[(si, ap)] for ap in range(n_a)],
            }
        )

    scan_env.close()
    snap_env.close()
    eval_env.close()
    payload = {
        "split": split_name,
        "seed_base": seed_base,
        "n_states": len(records),
        "k_gt": k_gt,
        "k_est": k_est,
        "h_est": h_est,
        "gamma": GAMMA,
        "records": records,
    }
    torch.save(payload, out_path)
    print(
        f"[{split_name}] DONE: {len(records)} states, {len(arm_tasks)} arms "
        f"(K_gt={k_gt}, indep K_est={k_est} x H={h_est}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return {"n_states": len(records), "n_arms": len(arm_tasks), "seconds": round(time.perf_counter() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/tmp/bench_v2")
    ap.add_argument("--train-games", type=int, default=1024)
    ap.add_argument("--mc-states", type=int, default=256)
    ap.add_argument("--mc-k", type=int, default=32)
    ap.add_argument("--cfq-states", type=int, default=64)
    ap.add_argument("--cfq-k-gt", type=int, default=24)
    ap.add_argument("--cfq-k-est", type=int, default=4)
    ap.add_argument("--cfq-h-est", type=int, default=20)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
    ppo_path = run_dir / "ppo_latest.safetensors"
    actor_path = run_dir / "opponents/opponent_000000.safetensors"
    jar_path = ROOT / ".cache/vendor/crforge/env/build/install/env/lib/env-1.0-SNAPSHOT.jar"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ppo_ckpt = load_checkpoint(ppo_path, map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ppo_ckpt

    actor_ckpt = load_checkpoint(actor_path, map_location="cpu", mmap=True)
    actor = state_model_from_checkpoint(actor_ckpt, device=device).eval()
    del actor_ckpt

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    tmp_env.close()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)

    meta: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "actor_ckpt": str(actor_path),
        "actor_sha256": sha256_short(actor_path),
        "jar_sha256": sha256_short(jar_path),
        "n_decks": len(decks),
        "gamma": GAMMA,
        "short_gamma": SHORT_GAMMA,
        "decision_ticks": DECISION_TICKS,
        "splits": {},
    }

    p_train = out_dir / "train_stream.pt"
    if not p_train.is_file():
        meta["splits"]["train_stream"] = collect_train_stream(
            actor, adapter, decks, forms, n_games=args.train_games, seed_base=10_000_000,
            device=device, threads=args.threads, out_path=p_train,
        )
    else:
        meta["splits"]["train_stream"] = {"cached": True}

    p_val_mc = out_dir / "val_mc.pt"
    if not p_val_mc.is_file():
        meta["splits"]["val_mc"] = collect_mc_split(
            "val_mc", actor, adapter, decks, forms, n_states=args.mc_states, k_ro=args.mc_k,
            seed_base=20_000_000, device=device, threads=args.threads, out_path=p_val_mc,
        )
    else:
        meta["splits"]["val_mc"] = {"cached": True}

    p_test_mc = out_dir / "test_mc.pt"
    if not p_test_mc.is_file():
        meta["splits"]["test_mc"] = collect_mc_split(
            "test_mc", actor, adapter, decks, forms, n_states=args.mc_states, k_ro=args.mc_k,
            seed_base=30_000_000, device=device, threads=args.threads, out_path=p_test_mc,
        )
    else:
        meta["splits"]["test_mc"] = {"cached": True}

    p_val_cfq = out_dir / "val_cfq.pt"
    if not p_val_cfq.is_file():
        meta["splits"]["val_cfq"] = collect_cfq_split(
            "val_cfq", actor, adapter, decks, forms, n_states=args.cfq_states, k_gt=args.cfq_k_gt,
            k_est=args.cfq_k_est, h_est=args.cfq_h_est, seed_base=40_000_000,
            device=device, threads=args.threads, out_path=p_val_cfq,
        )
    else:
        meta["splits"]["val_cfq"] = {"cached": True}

    p_test_cfq = out_dir / "test_cfq.pt"
    if not p_test_cfq.is_file():
        meta["splits"]["test_cfq"] = collect_cfq_split(
            "test_cfq", actor, adapter, decks, forms, n_states=args.cfq_states, k_gt=args.cfq_k_gt,
            k_est=args.cfq_k_est, h_est=args.cfq_h_est, seed_base=50_000_000,
            device=device, threads=args.threads, out_path=p_test_cfq,
        )
    else:
        meta["splits"]["test_cfq"] = {"cached": True}

    (out_dir / "benchmark_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("BENCHMARK_V2_COMPLETE:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
