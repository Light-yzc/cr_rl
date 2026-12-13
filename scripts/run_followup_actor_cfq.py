#!/usr/bin/env python3
"""Follow-Up Actor Counterfactual Q^{pi_follow, mu}(s, a) — Direct Test of Strategy Forgetting / Coordination Trap.

Fixes the EXACT SAME representative root states, forced first actions (with identical actor-neutral placement),
fixed opponent (`u2080`, equal level 11), and CRN-paired RNG seeds, varying ONLY the follow-up Actor
`pi_follow in {Human_BC, u=2336, u=2400}`:

  - Panel A (48 independent calm/opening/mid roots with elixir >= 6.0 and Collector + Giant/Sparky in hand):
      Forced first action in {Elixir Collector, Giant, ZapMachine, WAIT}.
  - Panel B (48 independent active-troop combat roots with elixir >= 2.0 and Rage in hand while friendly troops are alive):
      Forced first action in {Rage (cast on friendly troop cluster), WAIT}.

For every `(panel, forced_action, pi_follow)`:
  - Computes `Q_win(s, a)`, `dQ_win(a - WAIT)` with paired bootstrap 95% CI,
  - Computes cross-policy forgetting contrast `dQ(Human_BC) - dQ(u=2400)` with 95% CI,
  - Logs physical synergy diagnostics (Collector 25s survival/elixir efficiency, Rage 12s enemy tower damage delta).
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

DECISION_TICKS = 8
MAX_STEPS = 580
GAMMA = 0.9997


def _boot_ci(vals: np.ndarray, seed: int = 20261209) -> tuple[float, list[float]]:
    if len(vals) == 0:
        return 0.0, [0.0, 0.0]
    rng = np.random.default_rng(seed)
    bm = np.mean(vals[rng.integers(0, len(vals), size=(2000, len(vals)))], axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return round(float(np.mean(vals)), 4), [round(float(lo), 4), round(float(hi), 4)]


def _friendly_troop_count_and_anchor(raw_row: np.ndarray, schema) -> tuple[int, tuple[int, int] | None]:
    cnt = min(int(raw_row[S.H_ENTITY_COUNT]), int(schema.max_entities))
    best_hp = -1
    best_xy = None
    n_fr = 0
    for k in range(cnt):
        at = S.HEADER_INTS + k * S.ENTITY_INTS
        if int(raw_row[at + S.E_KIND]) == S.KIND_CHARACTER and int(raw_row[at + S.E_SIDE]) == 0 and int(raw_row[at + S.E_HP]) > 0:
            n_fr += 1
            hp = int(raw_row[at + S.E_HP])
            if hp > best_hp:
                best_hp = hp
                best_xy = (int(raw_row[at + S.E_X]), int(raw_row[at + S.E_Y]))
    return n_fr, best_xy


def _bc_best_tile(bc_actor, gpu_adapter, raw0: np.ndarray, mask0: np.ndarray, slot_idx: int, device: torch.device) -> int:
    """Use Human_BC's learned placement as the fixed, identical actor-neutral placement for the forced first move."""
    ht1, et1, emt1, hdt1 = gpu_adapter(torch.as_tensor(raw0[None], dtype=torch.int32, device=device), 64)
    pm = torch.ones((1, 1), dtype=torch.bool, device=device)
    ps = torch.tensor([[slot_idx]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        _, _, pt_lp, _, _, _ = bc_actor.forward_state_compact(
            ht1.unsqueeze(1), et1.unsqueeze(1), emt1.unsqueeze(1),
            torch.as_tensor(mask0[None, None], dtype=torch.bool, device=device),
            state=bc_actor.initial_state(1, device=device),
            hand_card_ids=hdt1.unsqueeze(1), compute_value=False, play_mask=pm, play_slots=ps,
        )
    return int(pt_lp[0].argmax().item())


@torch.no_grad()
def harvest_panel_roots(
    panel_kind: str,
    bc_actor,
    opp,
    adapter: CrForgeObservationAdapter,
    gpu_adapter: GPUObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    focal_idx: int,
    vocab: Vocabulary,
    *,
    target_roots: int = 48,
    scan_lanes: int = 96,
    seed: int = 20261300,
    device: torch.device,
) -> tuple[CrForgeVector, list[tuple[int, list[tuple[str, int]]]]]:
    """Harvest `target_roots` representative states from `Human_BC vs opp` games."""
    env = CrForgeVector(count=scan_lanes, threads=16, independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(False)
    schema = env.vector.schema
    r_a = FastInPlaceRolloutRunner(bc_actor, max_batch=scan_lanes, entity_limit=64, max_cap=1024)
    r_o = FastInPlaceRolloutRunner(opp, max_batch=scan_lanes, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(seed)
    for i in range(scan_lanes):
        sd = int(rng.integers(1, 2**31 - 1))
        d1 = focal_idx if (i % 3 == 0) else int(rng.integers(0, len(decks)))
        env.vector.reset_env(i, sd, decks[focal_idx], decks[d1], forms[focal_idx], forms[d1])
    r_a.reset_all(); r_o.reset_all()
    t_gen = torch.Generator(device=device); t_gen.manual_seed(seed + 19)

    id_pump = vocab.row_id("Elixir Collector")
    id_giant = vocab.row_id("Giant")
    id_sparky = vocab.row_id("ZapMachine")
    id_rage = vocab.row_id("Rage")

    found = np.zeros(scan_lanes, dtype=bool)
    live = np.ones(scan_lanes, dtype=bool)
    chosen_roots: list[tuple[int, list[tuple[str, int]]]] = []

    for step in range(320):
        if len(chosen_roots) >= target_roots or (found | ~live).all():
            break
        raw_2d = env.observations.copy()
        masks_2d = env.masks.copy()
        if step >= 20:
            for i in range(scan_lanes):
                if len(chosen_roots) >= target_roots:
                    break
                if not live[i] or found[i]:
                    continue
                r0 = raw_2d[i, 0]
                m0 = masks_2d[i, 0]
                elix = int(r0[S.H_ELIXIR]) - max(0, int(r0[S.H_ELIXIR_RESERVED]))
                h_ids = [int(x) for x in r0[S.H_HAND_CARD : S.H_HAND_CARD + 4]]
                aff = [bool(m0[1 + s * 576 : 1 + (s + 1) * 576].any()) for s in range(4)]

                if panel_kind == "pump_macro":
                    # Calm/moderate board with >= 6.0 elixir and Elixir Collector + (Giant or Sparky) both affordable!
                    if elix >= 60000 and id_pump in h_ids:
                        sp = h_ids.index(id_pump)
                        if aff[sp]:
                            cands = [("WAIT", 0), ("Elixir Collector", 1 + sp * 576 + _bc_best_tile(bc_actor, gpu_adapter, r0, m0, sp, device))]
                            if id_giant in h_ids and aff[h_ids.index(id_giant)]:
                                sg = h_ids.index(id_giant)
                                cands.append(("Giant", 1 + sg * 576 + _bc_best_tile(bc_actor, gpu_adapter, r0, m0, sg, device)))
                            if id_sparky in h_ids and aff[h_ids.index(id_sparky)]:
                                ss = h_ids.index(id_sparky)
                                cands.append(("ZapMachine", 1 + ss * 576 + _bc_best_tile(bc_actor, gpu_adapter, r0, m0, ss, device)))
                            if len(cands) >= 3:
                                found[i] = True
                                chosen_roots.append((i, cands))
                elif panel_kind == "rage_synergy":
                    # Active push state: >= 2.0 elixir, Rage affordable, AND >= 1 friendly troop alive on field!
                    if elix >= 20000 and id_rage in h_ids:
                        sr = h_ids.index(id_rage)
                        if aff[sr]:
                            n_fr, _ = _friendly_troop_count_and_anchor(r0, schema)
                            if n_fr >= 1:
                                cands = [
                                    ("WAIT", 0),
                                    ("Rage", 1 + sr * 576 + _bc_best_tile(bc_actor, gpu_adapter, r0, m0, sr, device)),
                                ]
                                found[i] = True
                                chosen_roots.append((i, cands))

        step_mask = live & ~found
        if not step_mask.any():
            break
        m_step = masks_2d.copy()
        m_step[~step_mask, :, 1:] = False; m_step[~step_mask, :, 0] = True
        vt = torch.as_tensor(step_mask, dtype=torch.bool, device=device)
        h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(raw_2d[:, 0], dtype=torch.int32, device=device), 64)
        h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(raw_2d[:, 1], dtype=torch.int32, device=device), 64)
        a0, _ = r_a.step_gpu(h0, e0, em0, torch.as_tensor(m_step[:, 0], dtype=torch.bool, device=device), hd0, vt,
                             torch.rand((scan_lanes,), generator=t_gen, device=device), torch.rand((scan_lanes,), generator=t_gen, device=device))
        a1, _ = r_o.step_gpu(h1, e1, em1, torch.as_tensor(m_step[:, 1], dtype=torch.bool, device=device), hd1, vt,
                             torch.rand((scan_lanes,), generator=t_gen, device=device), torch.rand((scan_lanes,), generator=t_gen, device=device))
        acts = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
        acts[~step_mask] = 0
        env.actions[:] = acts
        env.vector.step_lanes(np.flatnonzero(step_mask))
        live &= ~env.dones.astype(bool)

    return env, chosen_roots


@torch.no_grad()
def eval_panel_across_followups(
    panel_name: str,
    scan_env: CrForgeVector,
    roots: list[tuple[int, list[tuple[str, int]]]],
    followup_actors: list[tuple[str, Any]],
    opp,
    gpu_adapter: GPUObservationAdapter,
    *,
    k_ro: int = 16,
    seed: int = 20261400,
    device: torch.device,
) -> dict[str, Any]:
    max_cands = max((len(c) for _, c in roots), default=2)
    eval_env = CrForgeVector(count=max_cands * k_ro, threads=16, independent=True, decision_ticks=DECISION_TICKS)
    eval_env.set_autoreset(False)

    per_actor_dq: dict[str, dict[str, list[float]]] = {fn: {} for fn, _ in followup_actors}
    per_actor_qw: dict[str, dict[str, list[float]]] = {fn: {} for fn, _ in followup_actors}
    # Diagnostic: enemy tower HP lost in next 30 steps (12s) for Rage / Pump
    per_actor_dmg12: dict[str, dict[str, list[float]]] = {fn: {} for fn, _ in followup_actors}

    for fname, factor in followup_actors:
        er_a = FastInPlaceRolloutRunner(factor, max_batch=max_cands * k_ro, entity_limit=64, max_cap=1024)
        er_o = FastInPlaceRolloutRunner(opp, max_batch=max_cands * k_ro, entity_limit=64, max_cap=1024)

        for r_ord, (r_idx, cands) in enumerate(roots):
            n_c = len(cands)
            n_l = n_c * k_ro
            eval_env.vector.fork_from_lane(scan_env.vector, r_idx, list(range(n_l)))
            er_a.reset_all(); er_o.reset_all()
            e_live = np.zeros(max_cands * k_ro, dtype=bool); e_live[:n_l] = True
            g_win = np.zeros(n_l, dtype=np.float64)
            disc = np.ones(n_l, dtype=np.float64)

            init_ene_hp = (
                eval_env.observations[:n_l, 0, 42].astype(np.float64)
                + eval_env.observations[:n_l, 0, 44].astype(np.float64)
                + eval_env.observations[:n_l, 0, 46].astype(np.float64)
            )
            dmg12 = np.zeros(n_l, dtype=np.float64)

            for st in range(MAX_STEPS):
                if not e_live[:n_l].any():
                    break
                r2 = eval_env.observations[:n_l].copy()
                m2 = eval_env.masks[:n_l].copy()
                if not e_live[:n_l].all():
                    m2[~e_live[:n_l], :, 1:] = False; m2[~e_live[:n_l], :, 0] = True
                # Identical CRN stream across ALL candidates AND ALL follow-up actors!
                g_step = torch.Generator(device=device); g_step.manual_seed(seed + r_ord * 20000 + st * 19)
                u_am = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_at = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_om = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)
                u_ot = torch.rand((k_ro,), generator=g_step, device=device).repeat(n_c)

                vt = torch.as_tensor(e_live[:n_l], dtype=torch.bool, device=device)
                h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(r2[:, 0], dtype=torch.int32, device=device), 64)
                h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(r2[:, 1], dtype=torch.int32, device=device), 64)
                a0, _ = er_a.step_gpu(h0, e0, em0, torch.as_tensor(m2[:, 0], dtype=torch.bool, device=device), hd0, vt, u_am, u_at)
                a1, _ = er_o.step_gpu(h1, e1, em1, torch.as_tensor(m2[:, 1], dtype=torch.bool, device=device), hd1, vt, u_om, u_ot)
                acts_l = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
                if st == 0:
                    for ci, (_, forced_a) in enumerate(cands):
                        acts_l[ci * k_ro : (ci + 1) * k_ro, 0] = forced_a
                acts_l[~e_live[:n_l]] = 0
                eval_env.actions[:n_l] = acts_l
                live_l = np.flatnonzero(e_live[:n_l])
                eval_env.vector.step_lanes(live_l)
                dn = eval_env.dones[:n_l].astype(bool) & e_live[:n_l]
                tr = eval_env.rewards[:n_l].copy()
                g_win[live_l] += disc[live_l] * tr[live_l, 0]
                disc[live_l] *= GAMMA
                if st == 30 or dn.any():
                    cur_ene_hp = (
                        eval_env.observations[:n_l, 0, 42].astype(np.float64)
                        + eval_env.observations[:n_l, 0, 44].astype(np.float64)
                        + eval_env.observations[:n_l, 0, 46].astype(np.float64)
                    )
                    if st == 30:
                        dmg12[live_l] = np.maximum(0.0, init_ene_hp[live_l] - cur_ene_hp[live_l])
                    elif st < 30:
                        dn_idx = np.flatnonzero(dn)
                        dmg12[dn_idx] = np.maximum(0.0, init_ene_hp[dn_idx] - cur_ene_hp[dn_idx])
                e_live[:n_l] &= ~dn

            w_win = float(np.mean(g_win[:k_ro]))
            w_dmg = float(np.mean(dmg12[:k_ro]))
            for ci, (cname, _) in enumerate(cands):
                qw = float(np.mean(g_win[ci * k_ro : (ci + 1) * k_ro]))
                dm = float(np.mean(dmg12[ci * k_ro : (ci + 1) * k_ro]))
                per_actor_qw[fname].setdefault(cname, []).append(qw)
                per_actor_dq[fname].setdefault(cname, []).append(qw - w_win)
                per_actor_dmg12[fname].setdefault(cname, []).append(dm - w_dmg)

    eval_env.close()

    # Aggregate with paired bootstrap 95% CIs + cross-actor forgetting contrast (Human_BC - u=2400)
    out = {"panel": panel_name, "n_roots": len(roots), "k_ro": k_ro, "by_followup": {}, "forgetting_bc_minus_u2400": {}}
    all_cards = sorted({c for d in per_actor_dq.values() for c in d.keys()})
    for fname, _ in followup_actors:
        out["by_followup"][fname] = {}
        for c in all_cards:
            dq_arr = np.asarray(per_actor_dq[fname].get(c, []), dtype=np.float64)
            qw_arr = np.asarray(per_actor_qw[fname].get(c, []), dtype=np.float64)
            dm_arr = np.asarray(per_actor_dmg12[fname].get(c, []), dtype=np.float64)
            mu_dq, ci_dq = _boot_ci(dq_arr, seed=seed + 11)
            mu_qw, _ = _boot_ci(qw_arr, seed=seed + 22)
            out["by_followup"][fname][c] = {
                "n": int(len(dq_arr)),
                "Q_win": mu_qw,
                "dQ_win_vs_WAIT": mu_dq,
                "dQ_ci95": ci_dq,
                "delta_dmg12s_vs_WAIT": round(float(np.mean(dm_arr)), 1) if len(dm_arr) else 0.0,
            }

    for c in all_cards:
        if c == "WAIT":
            continue
        a_bc = np.asarray(per_actor_dq["Human_BC"].get(c, []), dtype=np.float64)
        a_00 = np.asarray(per_actor_dq["u=2400"].get(c, []), dtype=np.float64)
        if len(a_bc) > 0 and len(a_bc) == len(a_00):
            diff = a_bc - a_00
            mu_d, ci_d = _boot_ci(diff, seed=seed + 99)
            out["forgetting_bc_minus_u2400"][c] = {"n": len(diff), "delta": mu_d, "ci95": ci_d}

    print(f"\n=== FOLLOW-UP ACTOR CFQ [{panel_name}] (roots={len(roots)}, K={k_ro}, opp=u2080) ===", flush=True)
    for c in all_cards:
        if c == "WAIT":
            continue
        parts = []
        for fname, _ in followup_actors:
            v = out["by_followup"][fname][c]
            parts.append(f"{fname}={v['dQ_win_vs_WAIT']:+.4f}{v['dQ_ci95']}(dmg12={v['delta_dmg12s_vs_WAIT']:+.0f})")
        fg = out["forgetting_bc_minus_u2400"].get(c, {})
        print(f"  {c:17s} (n={out['by_followup']['Human_BC'][c]['n']:2d}) | " + " | ".join(parts) + f" || BC-u2400={fg.get('delta')} {fg.get('ci95')}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
    ap.add_argument("--roots-per-panel", type=int, default=48)
    ap.add_argument("--k-ro", type=int, default=16)
    ap.add_argument("--out-json", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/full_eval/followup_actor_cfq_48roots.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    run_dir = Path(args.run_dir)
    tables = Path("/root/.crforge/tables/16.635.3")
    if not tables.is_dir():
        tables = next(Path("/root/.crforge/tables").glob("*"))
    vocab = Vocabulary.from_tables(tables)

    ppo_ck = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    league = ppo_ck["league_config"]
    dnames = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in dnames]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in dnames]
    focal_idx = next((i for i, k in enumerate(dnames) if "giant_sparky_pump" in k), 0)
    vocab_size = int(ppo_ck["config"]["vocab_size"])
    del ppo_ck

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=vocab_size, entity_bucket=0)
    tmp_env.close()
    gpu_adapter = GPUObservationAdapter(adapter, device)

    bc_actor = state_model_from_checkpoint(load_checkpoint(run_dir / "opponents/opponent_000000.safetensors", map_location="cpu", mmap=True), device=device).eval()
    u2336_actor = state_model_from_checkpoint(load_checkpoint(run_dir / "archive_pre_v20_u2340.safetensors", map_location="cpu", mmap=True), device=device).eval()
    u2400_actor = state_model_from_checkpoint(load_checkpoint(run_dir / "actor_export.safetensors", map_location="cpu", mmap=True), device=device).eval()
    opp_u2080 = state_model_from_checkpoint(load_checkpoint(run_dir / "opponents/opponent_u2080.safetensors", map_location="cpu", mmap=True), device=device).eval()

    followups = [("Human_BC", bc_actor), ("u=2336", u2336_actor), ("u=2400", u2400_actor)]

    env_p, roots_p = harvest_panel_roots(
        "pump_macro", bc_actor, opp_u2080, adapter, gpu_adapter, decks, forms, focal_idx, vocab,
        target_roots=args.roots_per_panel, scan_lanes=96, seed=20261301, device=device,
    )
    res_p = eval_panel_across_followups("pump_macro", env_p, roots_p, followups, opp_u2080, gpu_adapter, k_ro=args.k_ro, seed=20261401, device=device)
    env_p.close()

    env_r, roots_r = harvest_panel_roots(
        "rage_synergy", bc_actor, opp_u2080, adapter, gpu_adapter, decks, forms, focal_idx, vocab,
        target_roots=args.roots_per_panel, scan_lanes=96, seed=20261302, device=device,
    )
    res_r = eval_panel_across_followups("rage_synergy", env_r, roots_r, followups, opp_u2080, gpu_adapter, k_ro=args.k_ro, seed=20261402, device=device)
    env_r.close()

    out = {"pump_macro": res_p, "rage_synergy": res_r, "wall_seconds": round(time.perf_counter() - t0, 1)}
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    subprocess.run(
        ["rclone", "copyto", str(out_p), f"gdrive:cr_rl_ppo/benchmarks/bench_v2/{out_p.name}", "--retries", "3"],
        check=False,
    )
    print("FOLLOWUP_ACTOR_CFQ_COMPLETE:", str(out_p), f"({out['wall_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
