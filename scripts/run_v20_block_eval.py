#!/usr/bin/env python3
"""Standardized v20 Block Evaluation Hook (Paired Fixed-Pool Winrate + 10-Col Probe + Frozen & On-Policy MC).

Zero algorithm/weight modification: runs cleanly between 32-update training blocks to produce a
consistent long-horizon learning curve anchored to the `u=2336` production baseline:
  - Every 32 updates (`u % 64 != 0`): 256-game Symmetric Mirror Fixed-Opponent-Pool (`n_pairs=32`)
  - Every 64 updates (`u % 64 == 0`): 512-game Symmetric Mirror Fixed-Opponent-Pool (`n_pairs=64`)
  - Exact paired difference & paired bootstrap 95% CI vs `u=2336` (`archive_pre_v20_u2340.safetensors`)
    using identical opponents, symmetric decks, and paired RNG seeds.
  - 10-column Actor 8-card/tactical probe.
  - Frozen `Bench_V2 Test_MC` Critic audit + Fresh Current-Actor On-Policy MC audit (`64 roots x K=16`),
    directly distinguishing Critic degradation from policy distribution shift.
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

import numpy as np
import torch

ROOT = Path("/content/crrl_training")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def _paired_bootstrap_delta(cur_pairs: list[float], base_pairs: list[float], seed: int = 20261209) -> dict[str, Any] | None:
    if not cur_pairs or len(cur_pairs) != len(base_pairs):
        return None
    diff = np.asarray(cur_pairs, dtype=np.float64) - np.asarray(base_pairs, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed + 4242)
    boot = np.mean(diff[rng.integers(0, n, size=(2000, n))], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_pairs": int(n),
        "delta": round(float(np.mean(diff)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_positive": round(float(np.mean(boot > 0.0)), 4),
    }


def run_frozen_test_mc_audit(ppo_ckpt_path: Path, test_mc_path: Path) -> dict[str, Any] | None:
    if not ppo_ckpt_path.is_file() or not test_mc_path.is_file():
        return None
    import run_critic_ablations_v2 as rca
    from cr_rl.checkpoint_io import load_checkpoint
    from cr_rl.models.rollout_turbo import GPUObservationAdapter
    from cr_rl.models.state_policy import state_value_model_from_checkpoint

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    test_mc = torch.load(test_mc_path, map_location="cpu", weights_only=False)
    items = test_mc["items"]
    k_ro = int(test_mc.get("k_ro", 32))

    ck = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    tmp_env = rca.CrForgeVector(count=1, threads=1, independent=True, decision_ticks=8)
    schema = tmp_env.vector.schema
    tmp_env.close()
    vocab_size = int(ck["critic_config"]["vocab_size"])
    adapter = rca.CrForgeObservationAdapter(schema, vocabulary_size=vocab_size, entity_bucket=0)
    gpu_adapter = GPUObservationAdapter(adapter, device=device)

    critic = state_value_model_from_checkpoint(ck, device=device)
    use_mh = bool((ck.get("training_args") or {}).get("use_multi_head_critic", False)) or any(
        k.startswith("critic_multi_head.") for k in (ck.get("critic") or {})
    )
    critic.use_multi_head_critic = use_mh
    critic.frame_microbatch = 1024
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    critic.eval()
    mh = critic.critic_multi_head if use_mh else None
    rep, _ = rca.evaluate_on_mc_split(
        critic,
        gpu_adapter,
        items,
        k_ro=k_ro,
        mask_deck_ids=False,
        deck_cols=(),
        multi_head=mh,
        device=device,
        n_boot=500,
    )
    ov = rep["overall"]
    out = {
        "ev_raw": round(float(ov["ev_raw"]), 4),
        "ev_star": round(float(ov["ev_star"]), 4),
        "ev_star_ci95": ov.get("ci95", {}).get("ev_star"),
        "pearson_r": round(float(ov["pearson_r"]), 4),
        "spearman_rho": round(float(ov["spearman_rho"]), 4),
        "slope": round(float(ov["slope"]), 4),
        "bias": round(float(ov["bias"]), 4),
        "mae": round(float(ov["mae"]), 4),
        "early_ev_star": round(float(rep["early"]["ev_star"]), 4),
        "mid_ev_star": round(float(rep["mid"]["ev_star"]), 4),
        "late_ev_star": round(float(rep["late"]["ev_star"]), 4),
    }
    del critic, ck, gpu_adapter, adapter, test_mc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def run_onpolicy_fresh_mc_audit(
    actor_ckpt_path: Path,
    ppo_ckpt_path: Path,
    *,
    n_roots: int = 64,
    k_ro: int = 16,
    seed: int = 91_000_000,
) -> dict[str, Any] | None:
    """Sample `n_roots` fresh states under the CURRENT Actor and roll out `K=k_ro` times per root."""
    if not actor_ckpt_path.is_file() or not ppo_ckpt_path.is_file():
        return None
    import build_critic_benchmark_v2 as bcb
    import run_critic_ablations_v2 as rca
    from cr_rl.checkpoint_io import load_checkpoint
    from cr_rl.models.rollout_turbo import GPUObservationAdapter
    from cr_rl.models.state_policy import state_model_from_checkpoint, state_value_model_from_checkpoint

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ppo_ck = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    league = ppo_ck["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]

    act_ck = load_checkpoint(actor_ckpt_path, map_location="cpu")
    actor = state_model_from_checkpoint(act_ck, device=device).eval()
    del act_ck

    tmp_env = rca.CrForgeVector(count=1, threads=1, independent=True, decision_ticks=8)
    schema = tmp_env.vector.schema
    tmp_env.close()
    vocab_size = int(ppo_ck["critic_config"]["vocab_size"])
    adapter = rca.CrForgeObservationAdapter(schema, vocabulary_size=vocab_size, entity_bucket=0)
    gpu_adapter = GPUObservationAdapter(adapter, device=device)

    tmp_mc_pt = Path(f"/tmp/onpolicy_mc_u{seed}.pt")
    try:
        bcb.collect_mc_split(
            split_name=f"onpolicy_{seed}",
            actor=actor,
            adapter=adapter,
            decks=decks,
            forms=forms,
            n_states=n_roots,
            k_ro=k_ro,
            seed_base=seed,
            device=device,
            threads=16,
            out_path=tmp_mc_pt,
        )
        mc_bundle = torch.load(tmp_mc_pt, map_location="cpu", weights_only=False)
    finally:
        if tmp_mc_pt.exists():
            tmp_mc_pt.unlink()
    del actor
    torch.cuda.empty_cache()

    critic = state_value_model_from_checkpoint(ppo_ck, device=device)
    use_mh = bool((ppo_ck.get("training_args") or {}).get("use_multi_head_critic", False)) or any(
        k.startswith("critic_multi_head.") for k in (ppo_ck.get("critic") or {})
    )
    critic.use_multi_head_critic = use_mh
    critic.frame_microbatch = 1024
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    critic.eval()
    mh = critic.critic_multi_head if use_mh else None

    rep, _ = rca.evaluate_on_mc_split(
        critic,
        gpu_adapter,
        mc_bundle["items"],
        k_ro=k_ro,
        mask_deck_ids=False,
        deck_cols=(),
        multi_head=mh,
        device=device,
        n_boot=500,
    )
    ov = rep["overall"]
    out = {
        "n_roots": int(len(mc_bundle["items"])),
        "k_ro": int(k_ro),
        "split_half_r": mc_bundle.get("split_half_r"),
        "ev_raw": round(float(ov["ev_raw"]), 4),
        "ev_star": round(float(ov["ev_star"]), 4),
        "ev_star_ci95": ov.get("ci95", {}).get("ev_star"),
        "pearson_r": round(float(ov["pearson_r"]), 4),
        "spearman_rho": round(float(ov["spearman_rho"]), 4),
        "slope": round(float(ov["slope"]), 4),
        "bias": round(float(ov["bias"]), 4),
        "mae": round(float(ov["mae"]), 4),
        "early_ev_star": round(float(rep["early"]["ev_star"]), 4),
        "mid_ev_star": round(float(rep["mid"]["ev_star"]), 4),
        "late_ev_star": round(float(rep["late"]["ev_star"]), 4),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    del critic, ppo_ck, gpu_adapter, adapter, mc_bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> None:
    os.environ["CRRL_ALLOW_TF32"] = "0"
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default=str(ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"))
    ap.add_argument("--actor", type=str, default=None)
    ap.add_argument("--ppo", type=str, default=None)
    ap.add_argument("--update", type=int, required=True)
    ap.add_argument("--n-pairs", type=int, default=0, help="0 = auto (64 on u%64==0 -> 512g, else 32 -> 256g)")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--test-mc", type=str, default="/tmp/bench_v2/test_mc.pt")
    ap.add_argument("--skip-onpolicy-mc", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    actor_p = Path(args.actor) if args.actor else (run_dir / "actor_export.safetensors")
    ppo_p = Path(args.ppo) if args.ppo else (run_dir / "ppo_latest.safetensors")
    n_pairs = int(args.n_pairs) if int(args.n_pairs) > 0 else (64 if (int(args.update) % 64 == 0) else 32)

    import run_actor_anticollapse_ablation as raa

    probe = raa.run_actor_tactical_probe(actor_p)
    pool_eval = raa.eval_actor_vs_fixed_pool(actor_p, run_dir=run_dir, n_pairs_per_opp=n_pairs, seed=int(args.seed))

    # Exact paired baseline evaluation of u=2336 under identical opponents, decks, and paired RNG seeds
    base_cache_p = run_dir / f"full_eval/baseline_u2336_pairs{n_pairs}_seed{int(args.seed)}.json"
    base_ckpt = run_dir / "archive_pre_v20_u2340.safetensors"
    base_eval = None
    if base_cache_p.is_file():
        base_eval = json.loads(base_cache_p.read_text(encoding="utf-8"))
    elif base_ckpt.is_file():
        base_eval = raa.eval_actor_vs_fixed_pool(base_ckpt, run_dir=run_dir, n_pairs_per_opp=n_pairs, seed=int(args.seed))
        base_cache_p.parent.mkdir(parents=True, exist_ok=True)
        base_cache_p.write_text(json.dumps(base_eval, indent=2), encoding="utf-8")

    paired_vs_u2336 = (
        _paired_bootstrap_delta(
            pool_eval.get("all_pair_scores") or [],
            (base_eval or {}).get("all_pair_scores") or [],
            seed=int(args.seed),
        )
        if base_eval is not None
        else None
    )

    test_mc_rep = run_frozen_test_mc_audit(ppo_p, Path(args.test_mc))
    onpolicy_mc_rep = None
    if not args.skip_onpolicy_mc:
        try:
            onpolicy_mc_rep = run_onpolicy_fresh_mc_audit(
                actor_p, ppo_p, n_roots=64, k_ro=16, seed=91_000_000 + int(args.update) * 1000
            )
        except Exception as exc:
            onpolicy_mc_rep = {"error": str(exc)}

    score = float(pool_eval["overall_score_rate"])
    base_score = float(base_eval["overall_score_rate"]) if base_eval is not None else 0.5039
    row = {
        "update": int(args.update),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games": int(pool_eval.get("total_games", n_pairs * 8)),
        "n_pairs_per_opp": n_pairs,
        "baseline_u2336_score_rate": round(base_score, 4),
        "baseline_u2336_ci95": (base_eval or {}).get("overall_ci95"),
        "fixed_pool_score_rate": round(score, 4),
        "fixed_pool_ci95": pool_eval["overall_ci95"],
        "delta_vs_u2336": round(score - base_score, 4),
        "paired_vs_u2336": paired_vs_u2336,
        "per_opponent": {k: round(float(v["score_rate"]), 4) for k, v in (pool_eval.get("per_opponent") or {}).items()},
        "probe": probe,
        "frozen_test_mc": test_mc_rep,
        "onpolicy_fresh_mc": onpolicy_mc_rep,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }

    out_dir = run_dir / f"full_eval/update_{int(args.update):06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v20_fixed_eval.json").write_text(json.dumps(row, indent=2), encoding="utf-8")

    curve_path = run_dir / "v20_eval_curve.jsonl"
    with curve_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    subprocess.run(
        [
            "rclone", "copyto", str(curve_path),
            f"gdrive:cr_rl_ppo/training/{run_dir.name}/v20_eval_curve.jsonl",
            "--retries", "3",
        ],
        check=False,
    )
    print(
        f"[v20_block_eval] u={args.update} ({row['games']}g) FixedPool={row['fixed_pool_score_rate']:.4f} "
        f"vs u2336={row['baseline_u2336_score_rate']:.4f} "
        f"paired_delta={(paired_vs_u2336 or {}).get('delta')} CI95={(paired_vs_u2336 or {}).get('ci95')} | "
        f"Pump={probe['empty_8']['Elixir Collector']}% Rage={probe['empty_8']['Rage']}% "
        f"Giant={probe['empty_8']['Giant']}% HordeVsWiz={probe['horde_vs_wiz']}% Wait5e={probe['wait_5e']}% | "
        f"Frozen_EV*={(test_mc_rep or {}).get('ev_star')} OnPol_EV*={(onpolicy_mc_rep or {}).get('ev_star')} "
        f"({row['wall_seconds']}s)",
        flush=True,
    )

    # One-time backfill for u=2368 (only audit u=2368's own Critic if full ppo_u2368.safetensors exists!)
    if int(args.update) == 2400:
        u2368_ae = run_dir / "full_eval/update_002368/actor_export.safetensors"
        u2368_ppo = run_dir / "full_eval/update_002368/ppo_u2368.safetensors"
        u2368_js = run_dir / "full_eval/update_002368/v20_fixed_eval.json"
        if u2368_ae.is_file() and not u2368_js.is_file():
            cmd_bf = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--run-dir", str(run_dir),
                "--actor", str(u2368_ae),
                "--ppo", str(u2368_ppo) if u2368_ppo.is_file() else "/nonexistent_u2368_critic",
                "--update", "2368",
                "--n-pairs", "32",
            ]
            if not u2368_ppo.is_file():
                cmd_bf.append("--skip-onpolicy-mc")
            subprocess.run(cmd_bf, check=False)


if __name__ == "__main__":
    main()
