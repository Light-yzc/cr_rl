#!/usr/bin/env python3
"""Comprehensive Multi-Axis Evaluator for Fresh Large-Scale `Medium-44.30M` BC Checkpoints.

Compares newly trained `Medium-44.30M` (`44,300,113` params) Large-Scale BC checkpoints against:
  - `Old_187M_Human_BC` (`opponent_000000.safetensors`, `187.22M` params trained on old `10,654`-game BC)
  - `MED42M_0u_Distilled` (optional `44.30M` distilled reference)
across:
  1. Direct CRN-Paired Head-to-Head Match Play (`New_44M_BC vs Old_187M_Human_BC`, `256` games across `151` decks).
  2. `FixedPool-4` (`1,024` games: `256` each vs `Human_BC`, `v3_u80`, `v7l_u112`, `u2080`).
  3. Tier-2 Unseen Real-Human Mid-Game Takeover (`59g Heldout v1` + `64g Blind Holdout v2` — `0` training overlap).
  4. 10-Column Tactical & Behavioral Probes (`Collector`, `Rage`, `Giant`, `Wait5e`, `Wizard->Horde`, `Card Entropy`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path("/content/crrl_training")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.state_policy import state_model_from_checkpoint
from eval_fixed_opponent_pool import eval_actor_vs_fixed_pool, eval_vs_opponent
from eval_tier2_human_takeover_and_unseen_decks import _cluster_bootstrap_ci, evaluate_models_tier2
import run_controlled_lambda_ppo_ablation as abl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", action="append", required=True, help="NAME=PATH pairs for candidate actors")
    ap.add_argument("--tpl-dir", type=Path, default=ROOT / "runs/seed_u2396_readonly")
    ap.add_argument("--v1-dataset", type=Path, default=ROOT / "datasets/human_replays_8tick_v1")
    ap.add_argument("--v2-dataset", type=Path, default=ROOT / "datasets/human_blind_holdout_v2_8tick")
    ap.add_argument("--pairs-per-opp", type=int, default=128, help="128 pairs = 256 games per opponent (1,024g FixedPool-4)")
    ap.add_argument("--head-to-head-pairs", type=int, default=128, help="128 pairs = 256 CRN-paired games vs Old 187M Human_BC")
    ap.add_argument("--threads", type=int, default=min(24, os.cpu_count() or 12))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    old_bc_path = args.tpl_dir / "opponents/opponent_000000.safetensors"
    assert old_bc_path.is_file(), f"Missing baseline Human_BC: {old_bc_path}"

    # Ensure ppo_latest.safetensors symlink/copy exists in tpl_dir for eval_actor_vs_fixed_pool
    ppo_latest = args.tpl_dir / "ppo_latest.safetensors"
    if not ppo_latest.is_file() and (args.tpl_dir / "ppo_u2396.safetensors").is_file():
        ppo_latest.symlink_to(args.tpl_dir / "ppo_u2396.safetensors")

    ppo_ck = load_checkpoint(ppo_latest, map_location="cpu", mmap=True)
    league = ppo_ck["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ppo_ck

    candidates: list[tuple[str, Path]] = [("Old_187M_Human_BC", old_bc_path)]
    for item in args.candidate:
        nm, p_str = item.split("=", 1)
        p = Path(p_str)
        assert p.is_file(), f"Missing candidate checkpoint {nm}: {p}"
        candidates.append((nm.strip(), p))

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=8)
    old_bc_model = state_model_from_checkpoint(load_checkpoint(old_bc_path, map_location="cpu", mmap=True), device=device).eval()
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(old_bc_model.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()

    results: dict[str, Any] = {
        "benchmark": "Massive_44M_BC_MultiAxis_Evaluation",
        "models": {},
        "tier2_heldout_v1_59g": None,
        "tier2_blind_v2_64g": None,
    }

    for nm, ck_p in candidates:
        print(f"\n[Eval] Evaluating {nm} ({ck_p})...", flush=True)
        mod = state_model_from_checkpoint(load_checkpoint(ck_p, map_location="cpu", mmap=True), device=device).eval()
        param_cnt = int(sum(p.numel() for p in mod.parameters()))

        h2h = eval_vs_opponent(
            mod,
            old_bc_model,
            adapter,
            decks,
            forms,
            n_pairs=args.head_to_head_pairs,
            seed=20261211,
            device=device,
            threads=args.threads,
        )
        del mod
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        fp4 = eval_actor_vs_fixed_pool(
            ck_p,
            run_dir=args.tpl_dir,
            n_pairs_per_opp=args.pairs_per_opp,
            seed=20261209,
            threads=args.threads,
        )
        probe = abl.raa.run_actor_tactical_probe(ck_p)
        results["models"][nm] = {
            "checkpoint": str(ck_p),
            "total_params": param_cnt,
            "head_to_head_vs_old_187m_human_bc": {k: v for k, v in h2h.items() if k != "pair_scores"},
            "fixed_pool_4": {k: v for k, v in fp4.items() if k != "all_pair_scores"},
            "tactical_probe": probe,
        }

    del old_bc_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if (args.v1_dataset / "dataset.manifest.json").is_file():
        print("\n[Eval Tier-2] Running Heldout v1 (59g, 512 takeovers)...", flush=True)
        t2_v1 = evaluate_models_tier2(
            candidates,
            dataset_dir=args.v1_dataset,
            tpl_dir=args.tpl_dir,
            partition="heldout",
            n_cutpoints=128,
            k_rollouts=2,
            seed=20267001,
        )
        results["tier2_heldout_v1_59g"] = t2_v1

    if (args.v2_dataset / "dataset.manifest.json").is_file():
        print("\n[Eval Tier-2] Running Blind Holdout v2 (64g, 512 takeovers)...", flush=True)
        t2_v2 = evaluate_models_tier2(
            candidates,
            dataset_dir=args.v2_dataset,
            tpl_dir=args.tpl_dir,
            partition="blind_holdout_v2",
            n_cutpoints=128,
            k_rollouts=2,
            seed=20267002,
        )
        results["tier2_blind_v2_64g"] = t2_v2

    results["wall_seconds"] = round(time.perf_counter() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Eval Complete] Saved -> {args.out_json} ({results['wall_seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
