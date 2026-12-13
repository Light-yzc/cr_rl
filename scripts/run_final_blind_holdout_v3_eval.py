#!/usr/bin/env python3
"""Single One-Shot Final Blind Evaluation on Locked 128-Game `Blind Holdout v3` (`human_blind_holdout_v3_8tick`).

Evaluates all finalized Phase 1 (RND), Phase 2 (Deck-Bound Exploiter League & League+RND 2x2),
Phase 3 (Medium-44.3M & Small-18.3M Downsized Actors), and historical anchor baselines ONCE AND ONLY ONCE
across all 128 strictly zero-repair native 8-tick human matches (256 player seats, k=2 rollouts x 2 opponents
= 1,024 CRN-paired takeovers per model; 66.02% unseen human decks; 0 overlap with v1 and v2).

Supports deterministic CRN-paired multi-G4 batch execution (`--batch g4_1` / `--batch g4_2`) followed by
`--merge` to produce a single unified JSON with match-clustered Bootstrap 95% CIs across High-Fidelity,
All-Strata, and Unseen-Human-Deck subsets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path("/content/crrl_training")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_tier2_human_takeover_and_unseen_decks import _cluster_bootstrap_ci, evaluate_models_tier2
import run_controlled_lambda_ppo_ablation as abl
from run_phase4_u2080_and_extensions import DEFAULT_REMOTE


# Locked candidate roster (fixed BEFORE unlocking Blind Holdout v3; zero post-hoc selection!)
# Format: (canonical_name, local_rel_to_work_or_tpl, remote_rel_to_phase4)
G4_1_CANDIDATES: list[tuple[str, str, str | None]] = [
    ("Human_BC", "__TPL__/opponents/opponent_000000.safetensors", None),
    ("u2396", "actor_u2396.safetensors", None),
    ("R0_u2080", "__TPL__/opponents/opponent_u2080.safetensors", None),
    ("R2_u2080_PPO_HumanBC_12u", "R2_u2080_PPO_HumanBC/actor_export.safetensors", "R2_u2080_PPO_HumanBC/actor_u002096.safetensors"),
    ("CTRL_00pct_12u", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002096.safetensors", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002096.safetensors"),
    ("CTRL_00pct_24u", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002108.safetensors", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002108.safetensors"),
    ("CTRL_00pct_32u", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002116.safetensors", "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002116.safetensors"),
    ("RND_02pct_24u", "RND_u2080_RS20_02pct/actor_u002108.safetensors", "RND_u2080_RS20_02pct/actor_u002108.safetensors"),
    ("RND_02pct_32u", "RND_u2080_RS20_02pct/actor_u002116.safetensors", "RND_u2080_RS20_02pct/actor_u002116.safetensors"),
    ("RND_05pct_12u", "RND_u2080_RS20_05pct/actor_u002096.safetensors", "RND_u2080_RS20_05pct/actor_u002096.safetensors"),
    ("RND_05pct_32u", "RND_u2080_RS20_05pct/actor_u002116.safetensors", "RND_u2080_RS20_05pct/actor_u002116.safetensors"),
    ("MED42M_0u_Distilled", "MED42M_u2080_RS20_24u/actor_u002084.safetensors", "MED42M_u2080_RS20_24u/actor_u002084.safetensors"),
    ("MED42M_12u_EqSample", "MED42M_u2080_RS20_24u/actor_u002096.safetensors", "MED42M_u2080_RS20_24u/actor_u002096.safetensors"),
    ("MED42M_16u_EqGPUTime", "MED42M_u2080_RS20_24u/actor_u002100.safetensors", "MED42M_u2080_RS20_24u/actor_u002100.safetensors"),
    ("MED42M_20u_EqGPUTime", "MED42M_u2080_RS20_24u/actor_u002104.safetensors", "MED42M_u2080_RS20_24u/actor_u002104.safetensors"),
    ("MED42M_24u_EqSample", "MED42M_u2080_RS20_24u/actor_u002108.safetensors", "MED42M_u2080_RS20_24u/actor_u002108.safetensors"),
    ("SMALL18M_0u_Distilled", "DISTILL_Small18M_FastCycle_Exploiter/actor_export.safetensors", "DISTILL_Small18M_FastCycle_Exploiter/actor_export.safetensors"),
]

G4_2_CANDIDATES: list[tuple[str, str, str | None]] = [
    ("RND_10pct_32u", "RND_u2080_RS20_10pct/actor_u002116.safetensors", "RND_u2080_RS20_10pct/actor_u002116.safetensors"),
    ("LEAGUE_DB_12u", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002096.safetensors", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002096.safetensors"),
    ("LEAGUE_DB_24u", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002108.safetensors", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002108.safetensors"),
    ("LEAGUE_DB_32u", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002116.safetensors", "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002116.safetensors"),
    ("LEAGUE_DB_RND02_12u", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002096.safetensors", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002096.safetensors"),
    ("LEAGUE_DB_RND02_24u", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002108.safetensors", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002108.safetensors"),
    ("LEAGUE_DB_RND02_32u", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002116.safetensors", "LEAGUE_DB_RND02_u2080_Exploiters_RS20_32u/actor_u002116.safetensors"),
]


def ensure_blind_v3_dataset(crrl_root: Path, remote_root: str) -> Path:
    ds_dir = crrl_root / "datasets/human_blind_holdout_v3_8tick"
    if (ds_dir / "dataset.manifest.json").is_file():
        return ds_dir
    ds_dir.parent.mkdir(parents=True, exist_ok=True)
    tar_p = crrl_root / "datasets/human_blind_holdout_v3_8tick.tar.gz"
    if not tar_p.is_file():
        print("[Blind v3] Downloading locked human_blind_holdout_v3_8tick.tar.gz from Drive...", flush=True)
        subprocess.run(
            ["rclone", "copyto", f"{remote_root}/human_blind_holdout_v3_8tick.tar.gz", str(tar_p), "--retries", "6"],
            check=True,
        )
    # Extract cleanly into datasets/
    tmp_ext = crrl_root / "datasets/_tmp_blind_v3"
    tmp_ext.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(tar_p), "-C", str(tmp_ext)], check=True)
    found = list(tmp_ext.rglob("dataset.manifest.json"))
    assert found, f"dataset.manifest.json not found inside {tar_p}"
    src_root = found[0].parent
    if ds_dir.exists():
        subprocess.run(["rm", "-rf", str(ds_dir)], check=True)
    src_root.rename(ds_dir)
    subprocess.run(["rm", "-rf", str(tmp_ext)], check=False)
    manifest = json.loads((ds_dir / "dataset.manifest.json").read_text(encoding="utf-8"))
    print(f"[Blind v3] Unpacked {len(manifest.get('shards', []))} strictly unseen matches at {ds_dir}", flush=True)
    return ds_dir


def resolve_candidates(
    specs: list[tuple[str, str, str | None]],
    *,
    crrl_root: Path,
    tpl_dir: Path,
    work_dir: Path,
    remote_root: str,
) -> list[tuple[str, Path]]:
    u2396_act = work_dir / "actor_u2396.safetensors"
    if not u2396_act.is_file():
        alt = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
        if alt.is_file():
            u2396_act = alt
        else:
            abl.export_actor_only(tpl_dir / "ppo_u2396.safetensors", u2396_act)

    resolved: list[tuple[str, Path]] = []
    for name, rel_local, rel_remote in specs:
        if name == "u2396":
            p = u2396_act
        elif rel_local.startswith("__TPL__/"):
            p = tpl_dir / rel_local.replace("__TPL__/", "", 1)
        else:
            p = work_dir / rel_local
        if not p.is_file() and rel_remote:
            p.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Blind v3] Pulling {name} from {remote_root}/{rel_remote}...", flush=True)
            subprocess.run(
                ["rclone", "copyto", f"{remote_root}/{rel_remote}", str(p), "--drive-chunk-size", "256M", "--retries", "6"],
                check=False,
            )
            # Fallback for shared previous-account Google Drive folder (1OxzfumXsWSEYcYyTAISEcAJ3avZCK8o2)
            if not p.is_file():
                subprocess.run(
                    [
                        "rclone", "copyto",
                        f"gdrive:experiments/phase4_u2080_20261210/{rel_remote}",
                        str(p),
                        "--drive-root-folder-id", "1OxzfumXsWSEYcYyTAISEcAJ3avZCK8o2",
                        "--drive-chunk-size", "256M",
                        "--retries", "4",
                    ],
                    check=False,
                )
        if p.is_file():
            resolved.append((name, p))
        else:
            print(f"[Blind v3 WARNING] Missing checkpoint for {name} ({p}); skipping.", flush=True)
    return resolved


def merge_blind_v3_batches(batch_paths: list[Path], out_json: Path) -> dict[str, Any]:
    merged_models: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    total_wall = 0.0
    for bp in batch_paths:
        obj = json.loads(bp.read_text(encoding="utf-8"))
        total_wall += float(obj.get("wall_seconds", 0.0))
        if not meta:
            meta = {k: v for k, v in obj.items() if k not in ("models", "paired_comparisons_match_clustered", "wall_seconds")}
        for m_nm, m_val in obj["models"].items():
            merged_models[m_nm] = m_val

    canonical_order = [nm for nm, _, _ in (G4_1_CANDIDATES + G4_2_CANDIDATES) if nm in merged_models]
    for extra_nm in merged_models:
        if extra_nm not in canonical_order:
            canonical_order.append(extra_nm)

    comparisons: dict[str, Any] = {}
    for i, nm in enumerate(canonical_order):
        for ref in canonical_order[:i]:
            m_a, m_b = merged_models[nm], merged_models[ref]
            if len(m_a.get("hf_plan_scores", [])) == len(m_b.get("hf_plan_scores", [])):
                comparisons[f"{nm}_vs_{ref}_high_fidelity_cluster"] = _cluster_bootstrap_ci(
                    m_a["hf_plan_scores"], m_a["hf_plan_clusters"], m_b["hf_plan_scores"], seed=20268111
                )
            if len(m_a.get("all_plan_scores", [])) == len(m_b.get("all_plan_scores", [])):
                comparisons[f"{nm}_vs_{ref}_all_strata_cluster"] = _cluster_bootstrap_ci(
                    m_a["all_plan_scores"], m_a["all_plan_clusters"], m_b["all_plan_scores"], seed=20268112
                )
            if m_a.get("unseen_plan_scores") and len(m_a["unseen_plan_scores"]) == len(m_b.get("unseen_plan_scores", [])):
                comparisons[f"{nm}_vs_{ref}_unseen_decks_cluster"] = _cluster_bootstrap_ci(
                    m_a["unseen_plan_scores"], m_a["unseen_plan_clusters"], m_b["unseen_plan_scores"], seed=20268113
                )

    summary_models = {
        nm: {
            sk: sv for sk, sv in merged_models[nm].items()
            if not sk.endswith(("_plan_scores", "_plan_clusters"))
        }
        for nm in canonical_order
    }
    payload = {
        **meta,
        "benchmark": "Final_Locked_Blind_Holdout_v3_128Matches_256Seats_1024Takeovers",
        "evaluation_policy": "Single one-shot locked final blind evaluation; zero checkpoint or hyperparameter selection performed on Blind Holdout v3.",
        "n_evaluated_models": len(canonical_order),
        "cumulative_gpu_wall_seconds": round(total_wall, 2),
        "models_summary": summary_models,
        "paired_comparisons_match_clustered": comparisons,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", choices=["g4_1", "g4_2", "all"], default="g4_1")
    ap.add_argument("--merge", nargs="+", type=Path, default=None, help="Merge batch JSONs locally into final report JSON")
    ap.add_argument("--n-cutpoints", type=int, default=256)
    ap.add_argument("--k-rollouts", type=int, default=2)
    ap.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-drive", action="store_true")
    args = ap.parse_args()

    if args.merge:
        res = merge_blind_v3_batches(args.merge, args.out)
        print(f"[Blind v3 Merge] Merged {res['n_evaluated_models']} models & {len(res['paired_comparisons_match_clustered'])} paired CIs -> {args.out}")
        return 0

    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    ds_dir = ensure_blind_v3_dataset(crrl_root, remote_root)

    if args.batch == "g4_1":
        raw_specs = G4_1_CANDIDATES
    elif args.batch == "g4_2":
        raw_specs = G4_2_CANDIDATES
    else:
        raw_specs = G4_1_CANDIDATES + G4_2_CANDIDATES

    model_specs = resolve_candidates(
        raw_specs, crrl_root=crrl_root, tpl_dir=tpl_dir, work_dir=work_dir, remote_root=remote_root
    )
    print(f"[Blind v3 {args.batch}] Evaluating {len(model_specs)} locked candidates on 128g Blind Holdout v3:", [n for n, _ in model_specs], flush=True)

    t0 = time.perf_counter()
    evaluate_models_tier2(
        model_specs,
        dataset_dir=ds_dir,
        tpl_dir=tpl_dir,
        n_cutpoints=int(args.n_cutpoints),
        k_rollouts=int(args.k_rollouts),
        partition="blind_holdout_v3",
        out_json=args.out,
    )
    if not args.skip_drive:
        manifest_p = work_dir / "drive_manifest.json"
        abl.rclone_upload_verified(args.out, f"{remote_root}/{args.out.name}", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")
    print(f"[Blind v3 {args.batch}] COMPLETE in {time.perf_counter() - t0:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
