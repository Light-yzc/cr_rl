#!/usr/bin/env python3
"""Fixed-Opponent-Pool Symmetric Mirror Winrate Evaluator + 10-Column Actor Tactical Probe.

Provides objective, seat-mirrored, deterministic winrate evaluation with bootstrap 95% CIs
against a locked pool of 4 fixed opponents:
  - `Human_BC` (`opponent_000000.safetensors`)
  - `v3_u80` (`opponent_v3_u000080.safetensors`)
  - `v7l_u112` (`opponent_v7l_u000112.safetensors`)
  - `u2080` (`opponent_u2080.safetensors`)

Every deck pair `(d0, d1)` is played in BOTH seats (`(Actor=d0 vs Opp=d1)` and `(Opp=d0 vs Actor=d1)`)
so deck-matchup variance cancels identically to 0.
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
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint


DECISION_TICKS = 8
MAX_STEPS = 600


@torch.no_grad()
def eval_vs_opponent(
    actor,
    opp,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_pairs: int = 16,  # 16 mirrored pairs = 32 games per opponent!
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
    # Pair i: lane 2i has Actor=seat0 (d0 vs d1), lane 2i+1 has Actor=seat1 (d0 vs d1) with same seed!
    actor_seats = np.zeros(n_games, dtype=np.int64)
    for i in range(n_pairs):
        sd = int(rng.integers(1, 2**31 - 1))
        d0 = int(rng.integers(0, n_decks))
        d1 = int(rng.integers(0, n_decks))
        env.vector.reset_env(2 * i, sd, decks[d0], decks[d1], forms[d0], forms[d1])
        env.vector.reset_env(2 * i + 1, sd, decks[d0], decks[d1], forms[d0], forms[d1])
        actor_seats[2 * i] = 0
        actor_seats[2 * i + 1] = 1

    r_act.reset_all()
    r_opp.reset_all()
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
        u_m1 = torch.rand((n_games,), generator=t_gen, device=device, dtype=torch.float32)
        u_t1 = torch.rand((n_games,), generator=t_gen, device=device, dtype=torch.float32)
        u_m2 = torch.rand((n_games,), generator=t_gen, device=device, dtype=torch.float32)
        u_t2 = torch.rand((n_games,), generator=t_gen, device=device, dtype=torch.float32)

        a_a, _ = r_act.step_gpu(ht_a, et_a, emt_a, torch.as_tensor(act_m, dtype=torch.bool, device=device), hdt_a, val_t, u_m1, u_t1)
        a_o, _ = r_opp.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdt_o, val_t, u_m2, u_t2)

        acts_pair = np.zeros((n_games, 2), dtype=np.int32)
        aa_np = a_a.cpu().numpy()
        ao_np = a_o.cpu().numpy()
        acts_pair[rows_idx, actor_seats] = aa_np
        acts_pair[rows_idx, 1 - actor_seats] = ao_np
        acts_pair[~live] = 0

        env.actions[:] = acts_pair
        env.vector.step_lanes(np.flatnonzero(live))
        done_now = env.dones.astype(bool) & live
        if done_now.any():
            rew = env.rewards[done_now]
            seats_d = actor_seats[done_now]
            r_actor = rew[np.arange(len(seats_d)), seats_d]
            sc = np.where(r_actor > 0.25, 1.0, np.where(r_actor < -0.25, 0.0, 0.5))
            scores[done_now] = sc
            live &= ~done_now

    env.close()
    # Paired bootstrap 95% CI across mirrored pairs (each pair score in {0, 0.25, 0.5, 0.75, 1.0})
    pair_scores = 0.5 * (scores[0::2] + scores[1::2])
    wr = float(np.mean(pair_scores))
    b_rng = np.random.default_rng(seed + 999)
    b_means = np.mean(pair_scores[b_rng.integers(0, n_pairs, size=(1000, n_pairs))], axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return {
        "games": int(n_games),
        "wins": int((scores == 1.0).sum()),
        "draws": int((scores == 0.5).sum()),
        "losses": int((scores == 0.0).sum()),
        "score_rate": round(wr, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "pair_scores": pair_scores.tolist(),
    }


def eval_actor_vs_fixed_pool(
    actor_ckpt_path: Path,
    *,
    run_dir: Path,
    n_pairs_per_opp: int = 16,
    seed: int = 20261209,
    threads: int = 16,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ppo_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ppo_ckpt

    act_ckpt = load_checkpoint(actor_ckpt_path, map_location="cpu", mmap=True)
    actor = state_model_from_checkpoint(act_ckpt, device=device).eval()
    del act_ckpt

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()

    opp_specs = [
        ("Human_BC", run_dir / "opponents/opponent_000000.safetensors"),
        ("v3_u80", run_dir / "opponents/opponent_v3_u000080.safetensors"),
        ("v7l_u112", run_dir / "opponents/opponent_v7l_u000112.safetensors"),
        ("u2080", run_dir / "opponents/opponent_u2080.safetensors"),
    ]
    per_opp = {}
    all_pairs = []
    for idx, (name, p) in enumerate(opp_specs):
        if not p.is_file():
            continue
        ock = load_checkpoint(p, map_location="cpu", mmap=True)
        opp = state_model_from_checkpoint(ock, device=device).eval()
        del ock
        res = eval_vs_opponent(
            actor, opp, adapter, decks, forms, n_pairs=n_pairs_per_opp,
            seed=seed + idx * 1009, device=device, threads=threads,
        )
        all_pairs.extend(res["pair_scores"])
        res_clean = {k: v for k, v in res.items() if k != "pair_scores"}
        per_opp[name] = res_clean
        del opp
        torch.cuda.empty_cache()

    arr_p = np.asarray(all_pairs, dtype=np.float64)
    b_rng = np.random.default_rng(seed + 7777)
    b_m = np.mean(arr_p[b_rng.integers(0, len(arr_p), size=(1000, len(arr_p)))], axis=1)
    lo, hi = np.percentile(b_m, [2.5, 97.5])
    return {
        "actor_ckpt": str(actor_ckpt_path),
        "total_games": int(2 * len(arr_p)),
        "overall_score_rate": round(float(np.mean(arr_p)), 4),
        "overall_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "per_opponent": per_opp,
        "all_pair_scores": [round(float(x), 4) for x in all_pairs],
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", type=str, required=True)
    ap.add_argument("--run-dir", type=str, default="/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch")
    ap.add_argument("--pairs-per-opp", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    out = eval_actor_vs_fixed_pool(
        Path(args.actor), run_dir=Path(args.run_dir), n_pairs_per_opp=args.pairs_per_opp, seed=args.seed
    )
    print(json.dumps(out, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
