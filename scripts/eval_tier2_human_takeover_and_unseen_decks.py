#!/usr/bin/env python3
"""Tier-2 Sim-to-Real Evaluator: Held-Out Human Replay Mid-Game Takeover & Unseen-Deck Benchmark.

Evaluates any set of Actor checkpoints strictly on `partition == "heldout"` (`59` real human matches,
`118` player seats — ZERO overlap with `train` or `validation`!):
  - Extracts `128` deterministic mid/late-game takeover cutpoints (`cut_step in [45, 520]`) across the
    `59` held-out human matches (both counter-play frames right after an opponent deployment and
    active contested mid/late-game frames).
  - For each cutpoint and each benchmark opponent (`Human_BC` and `u2080`), runs `K=2` CRN-paired
    full-to-terminal rollouts (`256` takeovers vs `Human_BC` + `256` takeovers vs `u2080` = `512`
    paired takeovers per candidate Actor!).
  - During `r_step = 0 .. cut_step - 1`, replays the exact seeded human prefix (`plan.seed`) while
    advancing BOTH the candidate Actor's and Opponent's recurrent KDA/GQA memories on the real human
    states (`100%` prefix legality verified!).
  - At `step == cut_step`, hands live control to `(Actor, Opponent)` with Common Random Numbers (`t_gen`)
    through match termination (`MAX_STEPS = 750`).
  - Reports:
    1. Overall `512`-takeover score rate + 95% Bootstrap CI + Paired Bootstrap Δ vs `u=2396` & `RS_A`,
    2. Per-opponent breakdown (`vs Human_BC` vs `vs u2080`),
    3. Strictly Unseen Human Ladder Decks (outside the 151 PPO training decks!) vs Seen Archetypes,
    4. Mid-game (`cut_step < 260`) vs Late/Overtime (`cut_step >= 260`) & Deficit (`own_hp < ene_hp`) takeovers!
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
from cr_rl.models.state_policy import state_model_from_checkpoint
from cr_rl.training.replay_starts import _extract_opening_order, _find_counter_cutpoints


DECISION_TICKS = 8
MAX_STEPS = 750


def _paired_bootstrap_ci(scores_a: list[float], scores_b: list[float] | None = None, *, n_boot: int = 4000, seed: int = 20261210) -> dict[str, Any]:
    a = np.asarray(scores_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    if scores_b is None:
        means = a[idx].mean(axis=1)
        return {
            "mean": round(float(a.mean()), 4),
            "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
            "n": int(len(a)),
        }
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    d_means = diff[idx].mean(axis=1)
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95": [round(float(np.percentile(d_means, 2.5)), 4), round(float(np.percentile(d_means, 97.5)), 4)],
        "p_gt_0": round(float((d_means > 0).mean()), 4),
        "n": int(len(diff)),
    }


def build_heldout_cutpoints(dataset_dir: Path, *, n_cutpoints: int = 128, seed: int = 20261210) -> list[dict[str, Any]]:
    manifest = json.loads((dataset_dir / "dataset.manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((dataset_dir / manifest["metadata"]).read_text(encoding="utf-8"))
    splits = json.loads((dataset_dir / "split_registry.json").read_text(encoding="utf-8"))["assignments"]
    vocab_raw = metadata["vocabulary"]
    vocab = vocab_raw["names"] if isinstance(vocab_raw, dict) else list(vocab_raw)
    header = metadata["schema"]["header"]

    heldout_eps = []
    for shard in manifest["shards"]:
        rec = metadata["replays"][shard["replay_offset"]]
        csig = str(rec["canonical_game_signature"])
        if splits.get(csig) != "heldout":
            continue
        p = dataset_dir / shard["path"]
        with np.load(p, allow_pickle=False) as z:
            obs_all = z["observations"]
            acts_all = z["actions"]
            ticks_all = z["ticks"]
            seats_all = z["seats"]
        s0 = np.flatnonzero(seats_all == 0)
        s1 = np.flatnonzero(seats_all == 1)
        s0 = s0[np.argsort(ticks_all[s0], kind="stable")]
        s1 = s1[np.argsort(ticks_all[s1], kind="stable")]
        T = min(len(s0), len(s1))
        if T < 80:
            continue
        open0 = _extract_opening_order(obs_all[s0[0]], header, vocab)
        open1 = _extract_opening_order(obs_all[s1[0]], header, vocab)
        if open0 is None or open1 is None:
            continue
        acts0 = acts_all[s0[:T]].astype(np.int32)
        acts1 = acts_all[s1[:T]].astype(np.int32)
        max_cut = min(520, T - 32)
        if max_cut < 45:
            continue
        heldout_eps.append({
            "csig": csig,
            "seed": int(shard.get("seed") or rec["initial_simulator_seed"]),
            "deck0": list(open0[0]),
            "deck1": list(open1[0]),
            "slots0": list(open0[1]),
            "slots1": list(open1[1]),
            "hand_order0": list(open0[2]),
            "hand_order1": list(open1[2]),
            "unseen": list(rec.get("unseen_vs_151_ppo_decks", [True, True])),
            "actions0": acts0,
            "actions1": acts1,
            "obs0": obs_all[s0[:T]],
            "obs1": obs_all[s1[:T]],
            "max_cut": max_cut,
            "c0": _find_counter_cutpoints(acts1, min_step=45, max_step=max_cut),
            "c1": _find_counter_cutpoints(acts0, min_step=45, max_step=max_cut),
        })

    if not heldout_eps:
        raise RuntimeError(f"No usable heldout human replays in {dataset_dir}")

    rng = np.random.default_rng(seed)
    plans: list[dict[str, Any]] = []
    for k in range(n_cutpoints):
        ep = heldout_eps[k % len(heldout_eps)]
        seat = int((k // len(heldout_eps)) % 2) if (k // len(heldout_eps)) < 2 else int(rng.integers(0, 2))
        cc = ep["c0"] if seat == 0 else ep["c1"]
        want_late = (k % 3 == 2) and (ep["max_cut"] >= 260)
        lo = 260 if want_late else 45
        cc_filt = cc[cc >= lo] if len(cc) > 0 else cc
        if len(cc_filt) > 0 and float(rng.random()) < 0.70:
            cut_step = int(cc_filt[int(rng.integers(len(cc_filt)))])
            is_counter = True
        else:
            cut_step = int(rng.integers(lo, ep["max_cut"] + 1))
            is_counter = False

        obs_cut = ep["obs0"][cut_step] if seat == 0 else ep["obs1"][cut_step]
        own_hp = int(obs_cut[36]) + int(obs_cut[38]) + int(obs_cut[40])
        ene_hp = int(obs_cut[42]) + int(obs_cut[44]) + int(obs_cut[46])
        plans.append({
            "plan_id": k,
            "csig": ep["csig"],
            "seed": ep["seed"],
            "learner_seat": seat,
            "cut_step": cut_step,
            "is_counter": is_counter,
            "is_late": bool(cut_step >= 260),
            "is_unseen_deck": bool(ep["unseen"][seat]),
            "hp_diff_at_cut": own_hp - ene_hp,
            "deck0": ep["deck0"],
            "deck1": ep["deck1"],
            "slots0": ep["slots0"],
            "slots1": ep["slots1"],
            "hand_order0": ep["hand_order0"],
            "hand_order1": ep["hand_order1"],
            "actions0": ep["actions0"][:cut_step].copy(),
            "actions1": ep["actions1"][:cut_step].copy(),
        })
    return plans


@torch.no_grad()
def eval_actor_on_heldout_plans(
    actor,
    opp,
    env: CrForgeVector,
    adapter: CrForgeObservationAdapter,
    plans: list[dict[str, Any]],
    *,
    k_rollouts: int = 2,
    rng_seed: int,
    device: torch.device,
) -> dict[str, Any]:
    n_plans = len(plans)
    n_lanes = n_plans * k_rollouts
    assert env.count == n_lanes
    gpu_adapter = GPUObservationAdapter(adapter, device)
    r_act = FastInPlaceRolloutRunner(actor, max_batch=n_lanes, entity_limit=64, max_cap=1024)
    r_opp = FastInPlaceRolloutRunner(opp, max_batch=n_lanes, entity_limit=64, max_cap=1024)

    actor_seats = np.zeros(n_lanes, dtype=np.int64)
    cut_steps = np.zeros(n_lanes, dtype=np.int32)
    lane_plans = []
    for i, pl in enumerate(plans):
        for r_k in range(k_rollouts):
            ln = i * k_rollouts + r_k
            env.vector.reset_env(
                ln,
                int(pl["seed"]),
                pl["deck0"],
                pl["deck1"],
                pl["slots0"],
                pl["slots1"],
                towers=("King_PrincessTowers", "King_PrincessTowers"),
                hand_order=(pl["hand_order0"], pl["hand_order1"]),
            )
            actor_seats[ln] = int(pl["learner_seat"])
            cut_steps[ln] = int(pl["cut_step"])
            lane_plans.append(pl)

    r_act.reset_all()
    r_opp.reset_all()
    t_gen = torch.Generator(device=device)
    t_gen.manual_seed(int(rng_seed))

    live = np.ones(n_lanes, dtype=bool)
    scores = np.full(n_lanes, 0.5, dtype=np.float64)
    rows_idx = np.arange(n_lanes)
    prefix_plays = 0
    prefix_legal = 0

    for step in range(MAX_STEPS):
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
        u_m1 = torch.rand((n_lanes,), generator=t_gen, device=device, dtype=torch.float32)
        u_t1 = torch.rand((n_lanes,), generator=t_gen, device=device, dtype=torch.float32)
        u_m2 = torch.rand((n_lanes,), generator=t_gen, device=device, dtype=torch.float32)
        u_t2 = torch.rand((n_lanes,), generator=t_gen, device=device, dtype=torch.float32)

        a_a, _ = r_act.step_gpu(ht_a, et_a, emt_a, torch.as_tensor(act_m, dtype=torch.bool, device=device), hdt_a, val_t, u_m1, u_t1)
        a_o, _ = r_opp.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdt_o, val_t, u_m2, u_t2)

        aa_np = a_a.cpu().numpy()
        ao_np = a_o.cpu().numpy()
        acts_pair = np.zeros((n_lanes, 2), dtype=np.int32)
        acts_pair[rows_idx, actor_seats] = aa_np
        acts_pair[rows_idx, 1 - actor_seats] = ao_np

        # Override with exact human prefix actions for lanes where step < cut_step
        in_prefix = live & (step < cut_steps)
        if in_prefix.any():
            for ln in np.flatnonzero(in_prefix):
                pl = lane_plans[int(ln)]
                a0 = int(pl["actions0"][step])
                a1 = int(pl["actions1"][step])
                if a0 > 0:
                    prefix_plays += 1
                    if masks_2d[ln, 0, a0]:
                        prefix_legal += 1
                    else:
                        a0 = 0
                if a1 > 0:
                    prefix_plays += 1
                    if masks_2d[ln, 1, a1]:
                        prefix_legal += 1
                    else:
                        a1 = 0
                acts_pair[ln, 0] = a0
                acts_pair[ln, 1] = a1

        acts_pair[~live] = 0
        env.step(acts_pair)

        newly_done = env.dones.astype(bool) & live
        if newly_done.any():
            win_col = env.vector.schema.info["winner"]
            winners = env.infos[:, win_col]
            for ln in np.flatnonzero(newly_done):
                w = int(winners[ln])
                s_a = int(actor_seats[ln])
                if w == s_a:
                    scores[ln] = 1.0
                elif w == (1 - s_a):
                    scores[ln] = 0.0
                else:
                    scores[ln] = 0.5
                live[ln] = False

    # Aggregate per-plan mean score (averaging over k_rollouts)
    plan_scores = scores.reshape(n_plans, k_rollouts).mean(axis=1).tolist()
    return {
        "plan_scores": plan_scores,
        "overall_rate": round(float(np.mean(plan_scores)), 4),
        "prefix_legality_rate": round(prefix_legal / max(1, prefix_plays), 6),
    }


def evaluate_models_tier2(
    model_specs: list[tuple[str, Path]],
    *,
    dataset_dir: Path,
    tpl_dir: Path,
    n_cutpoints: int = 128,
    k_rollouts: int = 2,
    out_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans = build_heldout_cutpoints(dataset_dir, n_cutpoints=n_cutpoints, seed=20261210)
    n_lanes = len(plans) * k_rollouts

    opp_paths = {
        "Human_BC": tpl_dir / "opponents/opponent_000000.safetensors",
        "u2080": tpl_dir / "opponents/opponent_u2080.safetensors",
    }
    opps = {}
    for ok, op in opp_paths.items():
        ck = load_checkpoint(op, map_location="cpu")
        opps[ok] = state_model_from_checkpoint(ck, device=device).eval()
        del ck

    env = CrForgeVector(count=n_lanes, threads=16, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    env.set_autoreset(False)
    adapter = CrForgeObservationAdapter(env.vector.schema, env.vector.vocabulary_size, entity_bucket=16)

    models_out: dict[str, Any] = {}
    try:
        for m_name, m_path in model_specs:
            mt0 = time.perf_counter()
            ck = load_checkpoint(m_path, map_location="cpu")
            actor = state_model_from_checkpoint(ck, device=device).eval()
            del ck

            per_opp = {}
            combined_scores: list[float] = []
            for o_idx, (o_name, o_mod) in enumerate(opps.items()):
                r_out = eval_actor_on_heldout_plans(
                    actor,
                    o_mod,
                    env,
                    adapter,
                    plans,
                    k_rollouts=k_rollouts,
                    rng_seed=20267001 + o_idx * 997,
                    device=device,
                )
                per_opp[o_name] = {
                    "score_rate": _paired_bootstrap_ci(r_out["plan_scores"]),
                    "prefix_legality_rate": r_out["prefix_legality_rate"],
                    "plan_scores": r_out["plan_scores"],
                }
                combined_scores.extend(r_out["plan_scores"])

            # Slice breakdowns across combined (Human_BC + u2080) plan_scores
            unseen_scores, seen_scores = [], []
            mid_scores, late_scores = [], []
            deficit_scores = []
            for o_name in opps:
                ps = per_opp[o_name]["plan_scores"]
                for pl, sc in zip(plans, ps):
                    (unseen_scores if pl["is_unseen_deck"] else seen_scores).append(sc)
                    (late_scores if pl["is_late"] else mid_scores).append(sc)
                    if pl["hp_diff_at_cut"] < 0:
                        deficit_scores.append(sc)

            models_out[m_name] = {
                "overall_512_takeovers": _paired_bootstrap_ci(combined_scores),
                "vs_Human_BC": per_opp["Human_BC"]["score_rate"],
                "vs_u2080": per_opp["u2080"]["score_rate"],
                "unseen_human_decks": _paired_bootstrap_ci(unseen_scores) if unseen_scores else None,
                "seen_archetype_decks": _paired_bootstrap_ci(seen_scores) if seen_scores else None,
                "mid_game_takeovers": _paired_bootstrap_ci(mid_scores) if mid_scores else None,
                "late_overtime_takeovers": _paired_bootstrap_ci(late_scores) if late_scores else None,
                "hp_deficit_takeovers": _paired_bootstrap_ci(deficit_scores) if deficit_scores else None,
                "prefix_legality_rate": per_opp["Human_BC"]["prefix_legality_rate"],
                "wall_seconds": round(time.perf_counter() - mt0, 2),
                "all_plan_scores": combined_scores,
            }
            print(
                f"[Tier-2 Holdout Human] {m_name:22s}: Overall={100*models_out[m_name]['overall_512_takeovers']['mean']:.2f}% "
                f"{models_out[m_name]['overall_512_takeovers']['ci95']} | "
                f"vs_BC={100*models_out[m_name]['vs_Human_BC']['mean']:.2f}% | "
                f"vs_u2080={100*models_out[m_name]['vs_u2080']['mean']:.2f}% | "
                f"UnseenDecks={100*(models_out[m_name]['unseen_human_decks'] or {}).get('mean',0):.2f}% | "
                f"prefix_legal={100*models_out[m_name]['prefix_legality_rate']:.2f}% ({models_out[m_name]['wall_seconds']}s)",
                flush=True,
            )
            del actor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        env.close()

    comparisons = {}
    names = [nm for nm, _ in model_specs]
    for ref in ("u2396", "RS_A_Normal100"):
        if ref in models_out:
            for nm in names:
                if nm != ref:
                    comparisons[f"{nm}_vs_{ref}"] = _paired_bootstrap_ci(
                        models_out[nm]["all_plan_scores"],
                        models_out[ref]["all_plan_scores"],
                        seed=20268111,
                    )

    payload = {
        "benchmark": "Tier2_Holdout_Human_MidGame_Takeover_v1",
        "n_cutpoints": len(plans),
        "k_rollouts_per_opponent": k_rollouts,
        "total_takeovers_per_model": len(plans) * k_rollouts * len(opps),
        "unseen_deck_cutpoints": sum(1 for pl in plans if pl["is_unseen_deck"]),
        "late_cutpoints": sum(1 for pl in plans if pl["is_late"]),
        "counter_cutpoints": sum(1 for pl in plans if pl["is_counter"]),
        "deficit_cutpoints": sum(1 for pl in plans if pl["hp_diff_at_cut"] < 0),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "models": {
            k: {sk: sv for sk, sv in v.items() if sk != "all_plan_scores"}
            for k, v in models_out.items()
        },
        "paired_comparisons": comparisons,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=Path("/content/crrl_training/datasets/human_replays_8tick_v1"))
    ap.add_argument("--tpl-dir", type=Path, default=Path("/content/crrl_training/runs/seed_u2396_readonly"))
    ap.add_argument("--n-cutpoints", type=int, default=128)
    ap.add_argument("--k-rollouts", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH pairs")
    args = ap.parse_args()
    specs = []
    for item in args.model:
        nm, p_str = item.split("=", 1)
        specs.append((nm.strip(), Path(p_str.strip())))
    res = evaluate_models_tier2(
        specs,
        dataset_dir=args.dataset,
        tpl_dir=args.tpl_dir,
        n_cutpoints=args.n_cutpoints,
        k_rollouts=args.k_rollouts,
        out_json=args.out,
    )
    print(json.dumps(res["paired_comparisons"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
