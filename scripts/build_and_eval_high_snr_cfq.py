#!/usr/bin/env python3
"""Build High-SNR CRN-Paired Counterfactual-Q Benchmark (`CFQ_v2`) & Score All Saved Step-3 Critics.

Strict adherence to the 6-point experimental protocol:
  1. High-SNR Ground Truth (Seed Stream A):
     - Harvests `N = 48` disjoint high-leverage choice states for `Val_CFQ_v2` (seed 60_000_000)
       and `N = 48` disjoint states for `Test_CFQ_v2` (seed 70_000_000) — strictly 1 state/match,
       active combat with `>= 2` legal playable cards + `elixir >= 5.0`.
     - Uses `K_gt = 48` Common Random Numbers (CRN) **paired across arms of the same state** inside
       Seed Stream A so common future luck cancels out of `Q_GT(s, a) - Q_GT(s, b)`.
     - Explicitly verifies and reports `24v24 split-half Adv Pearson r` on both Val and Test!
  2. Zero-Overlap Estimator Evaluation (Seed Stream B):
     - Rolls out `K_est = 4` x `H = 20 (8.0s)` trajectories using **strictly independent RNG seeds**
       (`seed_base + 9_000_000`) — ZERO seed/trajectory overlap with Seed Stream A!
  3. Evaluates ALL saved Step-3 Critic checkpoints (`M0, E0, E0_TD, E1a, E1b, E2, E3`):
     - For `E3` (Scheme 2 Multi-Head), tunes `(w_tower, w_combat, w_elixir)` **strictly on `Val_CFQ_v2`**
       and evaluates ONCE on `Test_CFQ_v2` with state-level bootstrap 95% CIs!
"""
from __future__ import annotations

import argparse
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

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.critic_multitask import MultiHeadDecomposedValueHead
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import (
    enemy_priv_indices,
    state_model_from_checkpoint,
    state_value_model_from_checkpoint,
)
from cr_rl.models.unit_physics_v4 import get_unit_worth_tensor
from cr_rl.training.rewards import RewardConfig, shaped_rewards

from build_critic_benchmark_v2 import (
    DECISION_TICKS,
    GAMMA,
    MAX_STEPS,
    _count_live_troops,
    _restore_runner_block,
    _snapshot_runner_lane,
    _step_flags,
)
from run_critic_ablations_v2 import TOWER_PHI_W, evaluate_on_cfq_split


def _split_half_adv_r(records: list[dict[str, Any]]) -> tuple[float, float]:
    pa, pb = [], []
    pair_ok = 0
    pair_tot = 0
    for r in records:
        m = r["q_gt_mat"]  # [n_a, K_gt]
        qa = m[:, 0::2].mean(axis=1)
        qb = m[:, 1::2].mean(axis=1)
        pr = np.asarray(r["arm_probs"], dtype=np.float64)
        pa.append(qa - float(np.sum(pr * qa)))
        pb.append(qb - float(np.sum(pr * qb)))
        for i in range(len(qa)):
            for j in range(i + 1, len(qa)):
                if abs(qa[i] - qa[j]) >= 0.08:
                    pair_tot += 1
                    pair_ok += int((qa[i] - qa[j]) * (qb[i] - qb[j]) > 0)
    pa_v = np.concatenate(pa)
    pb_v = np.concatenate(pb)
    r_half = float(np.corrcoef(pa_v, pb_v)[0, 1]) if len(pa_v) > 2 else 0.0
    return r_half, float(pair_ok / max(1, pair_tot))


@torch.no_grad()
def build_crn_cfq_split(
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
    if out_path.is_file():
        return torch.load(out_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    scan_lanes = 64
    # Process 1 state (up to 5 arms) x K_gt=48 = 240 lanes at a time (or 2 states = 480 lanes!)
    eval_lanes = 480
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

    # 1) Harvest high-leverage active-combat / high-elixir choice states (1 state per match!)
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

            if step >= 24 and (step % 5 == 0):
                for l in rng.permutation(np.flatnonzero(live & (~taken))):
                    if len(states_meta) >= n_states:
                        break
                    li = int(l)
                    seat = int(rng.integers(0, 2))
                    m_seat = masks_2d[li, seat]
                    slot_leg = m_seat[1:2305].reshape(4, 576).any(axis=-1)
                    elix = float(raw_2d[li, seat, S.H_ELIXIR]) / float(S.ELIXIR_SCALE)
                    if not (bool(m_seat[0]) and int(slot_leg.sum()) >= 3 and elix >= 5.0):
                        continue
                    own_c, ene_c, is_clash = _count_live_troops(raw_2d[li, seat], schema)
                    if (own_c + ene_c) < 2:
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
                            "time_sec": round(float(raw_2d[li, seat, S.H_TIME_MS]) / 1000.0, 2),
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

    # 2) Compute exact root pi(a|s) & argmax tile action for every arm
    for i, sm in enumerate(states_meta):
        pre_both = prefix_both_list[i]
        t_pre = len(pre_both)
        if t_pre <= 1:
            m_pair = actor.initial_state(2, device=device)
        else:
            pre_t = torch.as_tensor(pre_both[:-1].transpose(1, 0, 2).reshape(2 * (t_pre - 1), -1), dtype=torch.int32, device=device)
            h_p, e_p, em_p, _ = gpu_adapter(pre_t, 64)
            _, _, _, _, m_pair, _, _, _, _ = actor._encode_state_sequence(
                h_p.reshape(2, t_pre - 1, -1), e_p.reshape(2, t_pre - 1, 64, -1), em_p.reshape(2, t_pre - 1, 64), need_tokens=False
            )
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

    # 3A) Ground-truth K_gt=48 CRN-PAIRED across arms of each state (Seed Stream A: seed_base + 1_000_000)
    # Process 2 states at a time (<= 10 arms x 48 = 480 lanes!) with per-state shared CRN uniforms!
    t_gen_gt = torch.Generator(device=device)
    t_gen_gt.manual_seed(seed_base + 1_000_000)
    q_gt_map: dict[tuple[int, int], np.ndarray] = {}

    for s_off in range(0, n_states, 2):
        sub_states = states_meta[s_off : s_off + 2]
        arm_list = []
        lanes_n = 0
        state_arm_slices = []
        for sm in sub_states:
            s_start = lanes_n
            for ap in range(len(sm["arms"])):
                arm_list.append((sm["state_idx"], ap, lanes_n, lanes_n + k_gt))
                lanes_n += k_gt
            state_arm_slices.append((sm, s_start, lanes_n, len(sm["arms"])))

        forced_act = np.zeros(lanes_n, dtype=np.int32)
        seat_vec = np.zeros(lanes_n, dtype=np.int64)
        runner_eval.reset_all()
        for si, ap, lo, hi in arm_list:
            sm = states_meta[si]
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

            # CRN PAIRING: Every arm of the SAME state shares exact identical [k_gt, 2] uniforms at every step!
            u_m_parts, u_t_parts = [], []
            for _sm, _lo, _hi, n_a in state_arm_slices:
                um_base = torch.rand((k_gt, 2), generator=t_gen_gt, device=device, dtype=torch.float32)
                ut_base = torch.rand((k_gt, 2), generator=t_gen_gt, device=device, dtype=torch.float32)
                u_m_parts.append(um_base.repeat(n_a, 1).reshape(-1))
                u_t_parts.append(ut_base.repeat(n_a, 1).reshape(-1))
            u_m = torch.cat(u_m_parts, dim=0)
            u_t = torch.cat(u_t_parts, dim=0)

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

        for si, ap, lo, hi in arm_list:
            q_gt_map[(si, ap)] = ret_acc[lo:hi].astype(np.float32)

    # 3B) Strictly Independent-Seed K_est=4 x H=20 lookahead (Seed Stream B: seed_base + 9_000_000 — ZERO overlap!)
    t_gen_est = torch.Generator(device=device)
    t_gen_est.manual_seed(seed_base + 9_000_000)
    arm_tasks = [(i, ap) for i, sm in enumerate(states_meta) for ap in range(len(sm["arms"]))]
    max_arms_est = eval_lanes // k_est
    est_map: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for t_off in range(0, len(arm_tasks), max_arms_est):
        batch_tasks = arm_tasks[t_off : t_off + max_arms_est]
        lanes_n = len(batch_tasks) * k_est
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
            est_map[key] = [
                {
                    "r_1": float(r_1[bi * k_est + k]),
                    "done_1": bool(done_1[bi * k_est + k]),
                    "sum_r_h": float(ret_h[bi * k_est + k]),
                    "disc_h": float(disc[bi * k_est + k]),
                    "done_h": bool(not live[bi * k_est + k]),
                    "post_raw": np.stack(obs_steps[bi * k_est + k], axis=0).astype(np.int32),
                    "post_ep": np.stack(ep_steps[bi * k_est + k], axis=0).astype(np.int32),
                    "post_r": np.asarray(r_steps[bi * k_est + k], dtype=np.float32),
                    "post_tr": np.asarray(tr_steps[bi * k_est + k], dtype=np.float32),
                    "post_term": np.asarray(term_steps[bi * k_est + k], dtype=bool),
                }
                for k in range(k_est)
            ]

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
    r_half, pair_half = _split_half_adv_r(records)
    payload = {
        "split": split_name,
        "seed_base": seed_base,
        "n_states": len(records),
        "k_gt": k_gt,
        "k_est": k_est,
        "h_est": h_est,
        "split_half_adv_r": round(r_half, 4),
        "split_half_pair08": round(pair_half, 4),
        "records": records,
    }
    torch.save(payload, out_path)
    print(
        f"[{split_name}] DONE: {len(records)} states, split_half_24v24_adv_r={r_half:.4f}, "
        f"pair08_agreement={pair_half:.4f} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=str, default="/tmp/bench_v2")
    ap.add_argument("--n-states", type=int, default=48)
    ap.add_argument("--k-gt", type=int, default=48)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    bench_dir = Path(args.bench_dir)
    run_dir = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ppo_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    decks = [list(league["decks"][k]) for k in league["decks"]]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in league["decks"]]

    actor_ckpt = load_checkpoint(run_dir / "opponents/opponent_000000.safetensors", map_location="cpu", mmap=True)
    actor = state_model_from_checkpoint(actor_ckpt, device=device).eval()
    del actor_ckpt

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    tmp_env.close()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)
    unit_worth_np = get_unit_worth_tensor(int(actor.cfg.vocab_size)).numpy()

    val_cfq = build_crn_cfq_split(
        "val_cfq_v2", actor, adapter, decks, forms, n_states=args.n_states, k_gt=args.k_gt,
        k_est=4, h_est=20, seed_base=60_000_000, device=device, threads=args.threads,
        out_path=bench_dir / "val_cfq_v2.pt",
    )
    test_cfq = build_crn_cfq_split(
        "test_cfq_v2", actor, adapter, decks, forms, n_states=args.n_states, k_gt=args.k_gt,
        k_est=4, h_est=20, seed_base=70_000_000, device=device, threads=args.threads,
        out_path=bench_dir / "test_cfq_v2.pt",
    )
    del actor
    gc.collect()
    torch.cuda.empty_cache()

    gpu_adapter = GPUObservationAdapter(adapter, device)
    ckpt_dir = bench_dir / "ablation_results/ckpts"
    results = {
        "val_split_half_adv_r": val_cfq["split_half_adv_r"],
        "test_split_half_adv_r": test_cfq["split_half_adv_r"],
        "models": [],
    }

    # Evaluate M0 + every saved Step-3 Critic checkpoint!
    eval_list: list[tuple[str, Path | None]] = [("M0_Live_ZeroShot", None)]
    for p in sorted(ckpt_dir.glob("*.pt")):
        eval_list.append((p.stem, p))

    for name, ck_p in eval_list:
        critic = state_value_model_from_checkpoint(ppo_ckpt, device=device).eval()
        critic.frame_microbatch = 1024
        critic.tower_phi_weights = TOWER_PHI_W
        deck_cols = tuple(critic.critic_dual_head.own_deck_cols)
        mask_deck = False
        multi_head = None
        is_single_ctrl = False
        if ck_p is not None:
            saved = torch.load(ck_p, map_location="cpu", weights_only=False)
            critic.load_state_dict(saved["critic"], strict=False)
            mask_deck = bool(saved.get("mask_deck_ids", False))
            is_single_ctrl = bool(saved.get("use_single_head_ctrl", False))
            if saved.get("use_multi_head", False) or is_single_ctrl:
                multi_head = MultiHeadDecomposedValueHead(critic.cfg.temporal_dim, scoreboard_dim=73).to(device).eval()
                multi_head.load_state_dict(saved["multi_head"], strict=True)

        mix_w = (1.0, 0.0, 0.0) if is_single_ctrl else None
        val_rep = evaluate_on_cfq_split(
            critic, gpu_adapter, val_cfq["records"], schema, unit_worth_np,
            mask_deck_ids=mask_deck, deck_cols=deck_cols, multi_head=multi_head,
            mix_weights=mix_w, device=device, n_boot=300,
        )
        if multi_head is not None and not is_single_ctrl:
            mix_w = tuple(val_rep["best_val_weights"])
        test_rep = evaluate_on_cfq_split(
            critic, gpu_adapter, test_cfq["records"], schema, unit_worth_np,
            mask_deck_ids=mask_deck, deck_cols=deck_cols, multi_head=multi_head,
            mix_weights=mix_w, device=device, n_boot=1000,
        )
        entry = {"name": name, "val_weights": list(mix_w) if mix_w else None, "val": val_rep, "test": test_rep}
        results["models"].append(entry)
        t1, th = test_rep["td1"], test_rep["h20_indep"]
        print(
            f"[CFQ_V2 TEST | {name}] td1(pair08={t1['pairwise_acc_gap08']}, reg={t1['top1_regret']}, adv_rho={t1['adv_spearman_rho']}) | "
            f"h20(pair08={th['pairwise_acc_gap08']}, reg={th['top1_regret']}, adv_rho={th['adv_spearman_rho']}) "
            f"{'w=' + str(list(mix_w)) if mix_w else ''}",
            flush=True,
        )
        del critic, multi_head
        gc.collect()
        torch.cuda.empty_cache()

    out_json = bench_dir / "ablation_results/cfq_v2_all_models.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("CFQ_V2_EVAL_COMPLETE:", str(out_json), flush=True)


if __name__ == "__main__":
    main()
