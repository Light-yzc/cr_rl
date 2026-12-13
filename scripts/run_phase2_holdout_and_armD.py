#!/usr/bin/env python3
"""Phase 2A Clean Single-Arm Orchestrator:
  Runs pinned low-LR control `arm_D_lam0975_lr14e8_s1` (λ=0.975, pinned Actor LR = 1.4e-7,
  min_lr = max_lr = 1.4e-7 so AdaptiveActorLearningRate cannot ratchet back to 2.0e-7, 32 updates u=2396->2428),
  then immediately evaluates `arm_D` on:
    - Disjoint-Seed FixedPool-4 Seed 2 (512g -> 1,024g combined paired CI vs u=2396, Arm A, Arm B)
    - In-Pool PFSP-6 (384g paired CI vs u=2396, Arm A, Arm B)
    - Dynamic On-Policy Fresh MC Critic Audit (64 roots x K=16 under Arm D's own Actor policy)
  and exits cleanly so Cloud G4 pivots directly to Phase 2B Sim-to-Real!
"""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

ROOT = Path("/content/crrl_training")
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_controlled_lambda_ppo_ablation as abl
import run_v20_block_eval as v20e
from eval_fixed_opponent_pool import eval_actor_vs_fixed_pool

TPL = ROOT / "runs/seed_u2396_readonly"
WORK = ROOT / "runs/exp_lambda_20261210"
REMOTE = "gdrive:cr_rl_ppo/experiments/exp_lambda_20261210"
ARM_D_NAME = "arm_D_lam0975_lr14e8_s1"


def eval_arm_d_expanded() -> None:
    p2_path = WORK / "phase2_expanded_eval_s1.json"
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    if ARM_D_NAME in p2.get("models", {}):
        print(f"[arm_D_expanded] {ARM_D_NAME} already in phase2_expanded_eval_s1.json", flush=True)
        return

    eval_view = WORK / "_eval_env_view"
    eval_view.mkdir(parents=True, exist_ok=True)
    if not (eval_view / "ppo_latest.safetensors").exists():
        os.link(TPL / "ppo_u2396.safetensors", eval_view / "ppo_latest.safetensors")
    if not (eval_view / "opponents").exists():
        os.symlink(TPL / "opponents", eval_view / "opponents")

    arm_dir = WORK / ARM_D_NAME
    act_p = arm_dir / "actor_export.safetensors"
    ppo_p = arm_dir / "ppo_latest.safetensors"
    sum_p = arm_dir / "arm_summary.json"
    prev = json.loads(sum_p.read_text(encoding="utf-8"))
    sel_pairs = prev["sel_fixed4_512g"]["all_pair_scores"]

    print(f"[arm_D_expanded] Evaluating {ARM_D_NAME} on FixedPool-4 Seed 2 (512g) + PFSP-6 (384g) + On-Policy MC (64x16)...", flush=True)
    f4_new = eval_actor_vs_fixed_pool(act_p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.HOLDOUT_SEED)
    ood6 = abl.eval_actor_vs_holdout_pool6(act_p, tpl_dir=TPL, n_pairs_per_opp=32, seed=abl.OOD6_SEED)
    onpol_mc = v20e.run_onpolicy_fresh_mc_audit(act_p, ppo_p, n_roots=64, k_ro=16, seed=91_500_000)
    comb_pairs = list(sel_pairs) + list(f4_new["all_pair_scores"])

    p2["models"][ARM_D_NAME] = {
        "fixed4_seed2_512g": f4_new,
        "fixed4_combined_1024g_rate": round(float(sum(comb_pairs) / len(comb_pairs)), 4),
        "fixed4_combined_pairs": comb_pairs,
        "ood6_384g": ood6,
        "onpolicy_mc_64x16": onpol_mc,
    }
    res = p2["models"]
    comp = p2["paired_comparisons"]
    for ref_key, ref_label in [("u2396", "u2396"), ("arm_A_lam0975_s1", "armA"), ("arm_B_lam0995_s1", "armB")]:
        comp[f"{ARM_D_NAME}_vs_{ref_label}_fixed4_1024g"] = v20e._paired_bootstrap_delta(
            comb_pairs, res[ref_key]["fixed4_combined_pairs"], seed=20265011
        )
        comp[f"{ARM_D_NAME}_vs_{ref_label}_ood6_384g"] = v20e._paired_bootstrap_delta(
            ood6["all_pair_scores"], res[ref_key]["ood6_384g"]["all_pair_scores"], seed=20265012
        )
    p2["timestamp_arm_D"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    p2_path.write_text(json.dumps(p2, indent=2), encoding="utf-8")
    abl.rclone_upload_verified(p2_path, f"{REMOTE}/phase2_expanded_eval_s1.json", manifest_path=WORK / "drive_manifest.json")
    print(
        f"=== ARM_D_EXPANDED_COMPLETE ===\n"
        f"  Fixed4_1024g={100*p2['models'][ARM_D_NAME]['fixed4_combined_1024g_rate']:.2f}% | "
        f"PFSP6_384g={100*ood6['overall_score_rate']:.2f}% {ood6['overall_ci95']} | "
        f"OnPolicyMC={onpol_mc}\n"
        f"  vs u2396 (1024g): {comp[f'{ARM_D_NAME}_vs_u2396_fixed4_1024g']}\n"
        f"  vs ArmA  (1024g): {comp[f'{ARM_D_NAME}_vs_armA_fixed4_1024g']}\n"
        f"  vs ArmB  (1024g): {comp[f'{ARM_D_NAME}_vs_armB_fixed4_1024g']}\n",
        flush=True,
    )


def main() -> None:
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm", "--arm-name", ARM_D_NAME, "--gae-lambda", "0.975",
        "--target-delta", "32", "--seed-offset", "0", "--actor-lr", "1.4e-7",
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    eval_arm_d_expanded()


if __name__ == "__main__":
    main()
