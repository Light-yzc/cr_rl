#!/usr/bin/env python3
"""Phase 2B Autonomous Sim-to-Real Master Pipeline on Cloud G4.

Executes in strict single-variable scientific sequence right after `arm_D_lam0975_lr14e8_s1` completes:
  1. Builds & audits distribution-matched 8-tick self-play replay starts (`selfplay_replays_8tick_v1`, 174 games)
     and archives both `human_replays_8tick_v1` and `selfplay_replays_8tick_v1` to Google Drive (`Size + MD5`).
  2. Evaluates Phase 1 & 2A baselines (`u2396, Arm A, Arm B, Arm C, Arm D`) on the Tier-2 Held-Out Human
     Mid-Game Takeover & Unseen-Deck Benchmark (`512` CRN-paired takeovers across `59` strictly held-out human games).
  3. Executes the 4-bug-fixed Zero-Training Counterfactual Search Benchmark (`S0, S1_H20, S2_H60, S2_BlindPriv, S3_Macro2Card`)
     on `64` held-out human contested/macro root states using `Arm B` (`ppo_latest.safetensors` with E4 Critic),
     evaluated strictly via independent RNG seed `K_eval=16` full-to-terminal rollouts.
  4. Executes the Controlled 3-Arm Replay Start PPO Ablation from shared `u=2396` (`Actor λ = 0.995`, `LR = 2.0e-7`, MCTS off):
       - `RS_A_Normal100`:  `100%` normal opening (`replay_start_prob=0.0`, `12` updates `u=2396->2408`)
       - `RS_B_SelfPlay20`: `80%` normal + `20%` matched self-play mid-game takeover (`14` updates `u=2396->2410`, saving `u=2408` & `u=2410`)
       - `RS_C_Human20`:    `80%` normal + `20%` real human mid-game takeover (`train_only=True`, `14` updates `u=2396->2410`, saving `u=2408` & `u=2410`)
     enabling BOTH equal-update (`u=2408`, `12u`) AND equal-effective-PPO-frame (`RS_A@u2408` vs `RS_B/C@u2410`) comparisons!
  5. Evaluates all Replay Start checkpoints (`RS_A@2408, RS_B@2408, RS_B@2410, RS_C@2408, RS_C@2410`) on:
       - Tier-1 `FixedPool-4` (`1,024` paired games: Seed 1 `512g` + Seed 2 `512g`),
       - Tier-2 `Holdout_Human_Starts` (`512` paired mid-game takeovers + Strictly Unseen Human Ladder Decks),
     and persists all summaries, manifests, and checkpoints to `gdrive:cr_rl_ppo/experiments/sim2real_20261210/` with `Size + MD5` verification.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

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
from eval_tier2_human_takeover_and_unseen_decks import evaluate_models_tier2

TPL = ROOT / "runs/seed_u2396_readonly"
LAMBDA_WORK = ROOT / "runs/exp_lambda_20261210"
S2R_WORK = ROOT / "runs/sim2real_20261210"
S2R_REMOTE = "gdrive:cr_rl_ppo/experiments/sim2real_20261210"
HUMAN_DS = ROOT / "datasets/human_replays_8tick_v1"
SELFPLAY_DS = ROOT / "datasets/selfplay_replays_8tick_v1"


def _archive_and_upload_dataset(ds_dir: Path, remote_tar_name: str, manifest_p: Path) -> None:
    tar_p = S2R_WORK / remote_tar_name
    with tarfile.open(tar_p, "w:gz") as tf:
        tf.add(ds_dir, arcname=ds_dir.name)
    abl.rclone_upload_verified(tar_p, f"{S2R_REMOTE}/{remote_tar_name}", manifest_path=manifest_p, timeout=1200)


def step1_build_matched_selfplay_dataset(manifest_p: Path) -> None:
    if not (SELFPLAY_DS / "matching_audit.json").is_file():
        print("[Sim2Real Step 1] Building distribution-matched 8-tick self-play ReplayStart dataset...", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / "scripts/build_matched_selfplay_replays_8tick.py")], cwd=str(ROOT), check=True)
    abl.rclone_upload_verified(HUMAN_DS / "fidelity_audit_8tick.json", f"{S2R_REMOTE}/human_fidelity_audit_8tick.json", manifest_path=manifest_p)
    abl.rclone_upload_verified(SELFPLAY_DS / "matching_audit.json", f"{S2R_REMOTE}/selfplay_matching_audit_8tick.json", manifest_path=manifest_p)
    _archive_and_upload_dataset(HUMAN_DS, "human_replays_8tick_v1.tar.gz", manifest_p)
    _archive_and_upload_dataset(SELFPLAY_DS, "selfplay_replays_8tick_v1.tar.gz", manifest_p)


def step2_eval_lambda_arms_on_tier2_human(manifest_p: Path) -> None:
    out_p = S2R_WORK / "tier2_holdout_human_lambda_arms.json"
    if out_p.is_file():
        print("[Sim2Real Step 2] tier2_holdout_human_lambda_arms.json already exists, skipping.", flush=True)
        return
    specs = [
        ("u2396", LAMBDA_WORK / "actor_u2396.safetensors"),
        ("arm_A_lam0975_s1", LAMBDA_WORK / "arm_A_lam0975_s1/actor_export.safetensors"),
        ("arm_B_lam0995_s1", LAMBDA_WORK / "arm_B_lam0995_s1/actor_export.safetensors"),
        ("arm_C_lam1000_s1", LAMBDA_WORK / "arm_C_lam1000_s1/actor_export.safetensors"),
    ]
    arm_d_act = LAMBDA_WORK / "arm_D_lam0975_lr14e8_s1/actor_export.safetensors"
    if arm_d_act.is_file():
        specs.append(("arm_D_lam0975_lr14e8_s1", arm_d_act))
    print("[Sim2Real Step 2] Evaluating Phase 1/2A models on Tier-2 Holdout Human Takeovers (512 takeovers/model)...", flush=True)
    evaluate_models_tier2(specs, dataset_dir=HUMAN_DS, tpl_dir=TPL, n_cutpoints=128, k_rollouts=2, out_json=out_p)
    abl.rclone_upload_verified(out_p, f"{S2R_REMOTE}/tier2_holdout_human_lambda_arms.json", manifest_path=manifest_p)


def step3_run_zero_training_search_benchmark(manifest_p: Path) -> None:
    out_p = S2R_WORK / "zero_train_search_64roots.json"
    if out_p.is_file():
        print("[Sim2Real Step 3] zero_train_search_64roots.json already exists, skipping.", flush=True)
        return
    ppo_b = LAMBDA_WORK / "arm_B_lam0995_s1/ppo_latest.safetensors"
    print("[Sim2Real Step 3] Running 4-bug-fixed Zero-Training Counterfactual Search Benchmark (64 roots x K_eval=16)...", flush=True)
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/run_sim2real_zero_train_search.py"),
        "--ppo-ckpt", str(ppo_b),
        "--dataset", str(HUMAN_DS),
        "--n-roots", "64",
        "--k-search", "2",
        "--k-eval", "16",
        "--out", str(out_p),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    abl.rclone_upload_verified(out_p, f"{S2R_REMOTE}/zero_train_search_64roots.json", manifest_path=manifest_p)


def step4_and_5_run_replay_start_ablation(manifest_p: Path) -> None:
    # Ensure baseline eval exists in S2R_WORK so run-arm doesn't recompute u2396 baseline
    s2r_base = S2R_WORK / "u2396_baseline_eval.json"
    s2r_act0 = S2R_WORK / "actor_u2396.safetensors"
    if not s2r_base.is_file() and (LAMBDA_WORK / "u2396_baseline_eval.json").is_file():
        s2r_base.write_bytes((LAMBDA_WORK / "u2396_baseline_eval.json").read_bytes())
    if not s2r_act0.is_file() and (LAMBDA_WORK / "actor_u2396.safetensors").is_file():
        s2r_act0.write_bytes((LAMBDA_WORK / "actor_u2396.safetensors").read_bytes())

    arms = [
        ("RS_A_Normal100", 12, 2, 0.0, None),
        ("RS_B_SelfPlay20", 14, 2, 0.20, str(SELFPLAY_DS)),
        ("RS_C_Human20", 14, 2, 0.20, str(HUMAN_DS)),
    ]
    for arm_name, delta_u, ckpt_int, rs_prob, rs_ds in arms:
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(S2R_WORK),
            "--remote-root", S2R_REMOTE,
            "--arm-name", arm_name,
            "--gae-lambda", "0.995",
            "--target-delta", str(delta_u),
            "--checkpoint-interval", str(ckpt_int),
            "--replay-start-prob", str(rs_prob),
            "--replay-start-counter-prob", "0.60",
            "--replay-start-sparky-prob", "0.0",
            "--replay-start-late-prob", "0.0",
            "--replay-start-live-prob", "0.0",
        ]
        if rs_ds is not None:
            cmd.extend(["--replay-start-dataset", rs_ds])
        print(f"[Sim2Real Step 4] Running {arm_name} (delta_u={delta_u}, prob={rs_prob}, ds={rs_ds})...", flush=True)
        subprocess.run(cmd, cwd=str(ROOT), check=True)

        # Export intermediate 2-update milestone actors (u=2406, u=2408) so empirical equal-time & equal-frame
        # comparisons use MEASURED GPU wall-seconds and MEASURED actor_training_samples rather than pre-assumed counts!
        arm_dir = S2R_WORK / arm_name
        for m_u in (2406, 2408):
            ck_m = arm_dir / f"checkpoints/update_{m_u:06d}.safetensors"
            act_m = arm_dir / f"actor_u{m_u:06d}.safetensors"
            if ck_m.is_file() and not act_m.is_file():
                abl.export_actor_only(ck_m, act_m)
                abl.rclone_upload_verified(act_m, f"{S2R_REMOTE}/{arm_name}/actor_u{m_u:06d}.safetensors", manifest_path=arm_dir / "drive_manifest.json")

    out_eval = S2R_WORK / "replay_start_3arm_full_eval.json"
    if out_eval.is_file():
        print("[Sim2Real Step 5] replay_start_3arm_full_eval.json already exists.", flush=True)
        return

    # Empirical cumulative GPU wall-clock seconds & effective PPO frames (`actor_training_samples`) accounting
    budget_accounting: dict[str, dict] = {}
    for arm_name, delta_u, _, rs_prob, _ in arms:
        p_path = S2R_WORK / arm_name / "progress.jsonl"
        ppo_rows = [json.loads(ln) for ln in p_path.read_text(encoding="utf-8").splitlines() if '"phase": "state_ppo"' in ln]
        def _agg(sub):
            tot_act_s = sum(int(r.get("actor_training_samples") or r.get("valid_learner_samples") or 0) for r in sub)
            tot_choice_s = sum(int(r.get("actor_choice_samples") or 0) for r in sub)
            tot_sec = sum(float(r.get("seconds") or 0.0) for r in sub)
            roll_sec = sum(float(r.get("rollout_seconds") or 0.0) for r in sub)
            rs_eps = sum(int((r.get("replay_starts") or {}).get("episodes", 0)) for r in sub)
            rs_p_plays = sum(int((r.get("replay_starts") or {}).get("prefix_plays", 0)) for r in sub)
            rs_p_leg = sum(int((r.get("replay_starts") or {}).get("prefix_legal_plays", 0)) for r in sub)
            rs_p_steps = sum(int((r.get("replay_starts") or {}).get("prefix_steps", 0)) for r in sub)
            return {
                "updates": len(sub),
                "end_update": int(sub[-1]["update"]) if sub else 2396,
                "actor_training_samples": tot_act_s,
                "actor_choice_samples": tot_choice_s,
                "gpu_wall_seconds": round(tot_sec, 1),
                "rollout_seconds": round(roll_sec, 1),
                "effective_samples_per_sec": round(tot_act_s / max(1e-6, tot_sec), 1),
                "replay_takeover_episodes": rs_eps,
                "replay_prefix_steps": rs_p_steps,
                "replay_prefix_legality_rate": round(rs_p_leg / max(1, rs_p_plays), 6) if rs_p_plays else None,
            }
        for n_sub in (10, 12, 14):
            if len(ppo_rows) >= n_sub:
                budget_accounting[f"{arm_name}_{n_sub}u"] = _agg(ppo_rows[:n_sub])

    # Record exact measured ratios vs RS_A_Normal100_12u so no equivalence is assumed without measurement!
    ref_b = budget_accounting.get("RS_A_Normal100_12u", {})
    ref_frames = max(1, int(ref_b.get("actor_training_samples", 1)))
    ref_sec = max(1e-6, float(ref_b.get("gpu_wall_seconds", 1.0)))
    for k, v in budget_accounting.items():
        v["ratio_actor_samples_vs_RSA_12u"] = round(v["actor_training_samples"] / ref_frames, 4)
        v["ratio_gpu_seconds_vs_RSA_12u"] = round(v["gpu_wall_seconds"] / ref_sec, 4)

    # 1. Screen intermediate milestone checkpoints (u=2406, 2408, 2410) strictly on the 58-game VALIDATION split!
    val_specs = [
        ("Human_BC", TPL / "opponents/opponent_000000.safetensors"),
        ("u2396", s2r_act0),
        ("RS_A_Normal100_u2408", S2R_WORK / "RS_A_Normal100/actor_export.safetensors"),
        ("RS_B_SelfPlay20_u2406", S2R_WORK / "RS_B_SelfPlay20/actor_u002406.safetensors"),
        ("RS_B_SelfPlay20_u2408", S2R_WORK / "RS_B_SelfPlay20/actor_u002408.safetensors"),
        ("RS_B_SelfPlay20_u2410", S2R_WORK / "RS_B_SelfPlay20/actor_export.safetensors"),
        ("RS_C_Human20_u2406", S2R_WORK / "RS_C_Human20/actor_u002406.safetensors"),
        ("RS_C_Human20_u2408", S2R_WORK / "RS_C_Human20/actor_u002408.safetensors"),
        ("RS_C_Human20_u2410", S2R_WORK / "RS_C_Human20/actor_export.safetensors"),
    ]
    val_specs = [(nm, p) for nm, p in val_specs if p.is_file()]
    val_json = S2R_WORK / "tier2_validation_replay_start_arms.json"
    if val_json.is_file():
        tier2_val_res = json.loads(val_json.read_text(encoding="utf-8"))
    else:
        tier2_val_res = evaluate_models_tier2(
            val_specs, dataset_dir=HUMAN_DS, tpl_dir=TPL, n_cutpoints=128, k_rollouts=2,
            partition="validation", out_json=val_json
        )
    abl.rclone_upload_verified(val_json, f"{S2R_REMOTE}/tier2_validation_replay_start_arms.json", manifest_path=manifest_p)

    # 2. Pick exact empirically closest-effective-sample checkpoint per arm strictly from `budget_accounting` (ZERO Heldout peeking!)
    def _pick_closest_sample_ckpt(arm_prefix: str) -> tuple[str, Path]:
        cands = [
            (10, 2406, S2R_WORK / f"{arm_prefix}/actor_u002406.safetensors"),
            (12, 2408, S2R_WORK / f"{arm_prefix}/actor_u002408.safetensors"),
            (14, 2410, S2R_WORK / f"{arm_prefix}/actor_export.safetensors"),
        ]
        avail = [(nu, mu, mp) for nu, mu, mp in cands if mp.is_file() and f"{arm_prefix}_{nu}u" in budget_accounting]
        best_nu, best_mu, best_mp = min(
            avail,
            key=lambda x: abs(float(budget_accounting[f"{arm_prefix}_{x[0]}u"]["ratio_actor_samples_vs_RSA_12u"]) - 1.0),
        )
        return f"{arm_prefix}_u{best_mu}", best_mp

    b_emp_nm, b_emp_p = _pick_closest_sample_ckpt("RS_B_SelfPlay20")
    c_emp_nm, c_emp_p = _pick_closest_sample_ckpt("RS_C_Human20")

    # 3. Single locked one-shot evaluation on 59-game HELDOUT test set (Human_BC, u2396, fixed-12u u=2408, and empirical sample-matched)!
    holdout_specs = [
        ("Human_BC", TPL / "opponents/opponent_000000.safetensors"),
        ("u2396", s2r_act0),
        ("RS_A_Normal100_u2408", S2R_WORK / "RS_A_Normal100/actor_export.safetensors"),
        ("RS_B_SelfPlay20_u2408", S2R_WORK / "RS_B_SelfPlay20/actor_u002408.safetensors"),
        ("RS_C_Human20_u2408", S2R_WORK / "RS_C_Human20/actor_u002408.safetensors"),
    ]
    for enm, ep in ((b_emp_nm, b_emp_p), (c_emp_nm, c_emp_p)):
        if all(enm != x[0] for x in holdout_specs) and ep.is_file():
            holdout_specs.append((enm, ep))
    holdout_specs = [(nm, p) for nm, p in holdout_specs if p.is_file()]

    ho_json = S2R_WORK / "tier2_replay_start_arms.json"
    if ho_json.is_file():
        tier2_res = json.loads(ho_json.read_text(encoding="utf-8"))
    else:
        tier2_res = evaluate_models_tier2(
            holdout_specs, dataset_dir=HUMAN_DS, tpl_dir=TPL, n_cutpoints=128, k_rollouts=2,
            partition="heldout", out_json=ho_json
        )
    abl.rclone_upload_verified(ho_json, f"{S2R_REMOTE}/tier2_replay_start_arms.json", manifest_path=manifest_p)
    eval_specs = [(nm, p) for nm, p in holdout_specs if nm != "Human_BC"]

    eval_view = S2R_WORK / "_eval_env_view"
    eval_view.mkdir(parents=True, exist_ok=True)
    if not (eval_view / "ppo_latest.safetensors").exists():
        os.link(TPL / "ppo_u2396.safetensors", eval_view / "ppo_latest.safetensors")
    if not (eval_view / "opponents").exists():
        os.symlink(TPL / "opponents", eval_view / "opponents")

    fixed4_1024 = {}
    for nm, p in eval_specs:
        f_s1 = eval_actor_vs_fixed_pool(p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.SEL_SEED)
        f_s2 = eval_actor_vs_fixed_pool(p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.HOLDOUT_SEED)
        comb = list(f_s1["all_pair_scores"]) + list(f_s2["all_pair_scores"])
        fixed4_1024[nm] = {
            "seed1_512g": f_s1["overall_score_rate"],
            "seed2_512g": f_s2["overall_score_rate"],
            "combined_1024g": round(float(sum(comb) / len(comb)), 4),
            "pairs": comb,
        }
    f4_paired = {}
    for ref in ("u2396", "RS_A_Normal100_u2408", "RS_B_SelfPlay20_u2408", "RS_B_SelfPlay20_u2410"):
        if ref in fixed4_1024:
            for nm in fixed4_1024:
                if nm != ref:
                    f4_paired[f"{nm}_vs_{ref}_1024g"] = v20e._paired_bootstrap_delta(
                        fixed4_1024[nm]["pairs"], fixed4_1024[ref]["pairs"], seed=20269555
                    )

    full_payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "budget_accounting": budget_accounting,
        "tier1_fixed4_1024g": {k: {sk: sv for sk, sv in v.items() if sk != "pairs"} for k, v in fixed4_1024.items()},
        "tier1_fixed4_paired_comparisons": f4_paired,
        "tier2_validation_human_512_takeovers": tier2_val_res,
        "tier2_holdout_human_512_takeovers": tier2_res,
    }
    out_eval.write_text(json.dumps(full_payload, indent=2) + "\n", encoding="utf-8")
    abl.rclone_upload_verified(out_eval, f"{S2R_REMOTE}/replay_start_3arm_full_eval.json", manifest_path=manifest_p)
    abl.rclone_upload_verified(manifest_p, f"{S2R_REMOTE}/drive_manifest.json")
    print("=== SIM2REAL_MASTER_PIPELINE_COMPLETE ===", flush=True)


def main() -> int:
    S2R_WORK.mkdir(parents=True, exist_ok=True)
    manifest_p = S2R_WORK / "drive_manifest.json"
    step1_build_matched_selfplay_dataset(manifest_p)
    step2_eval_lambda_arms_on_tier2_human(manifest_p)
    step3_run_zero_training_search_benchmark(manifest_p)
    step4_and_5_run_replay_start_ablation(manifest_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
