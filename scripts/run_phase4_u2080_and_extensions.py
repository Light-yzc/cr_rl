#!/usr/bin/env python3
"""Phase 4 Dual-GPU Controlled Runner:
  1. Phase 4A (`R0 / R1 / R2_HumanRS20 / R2_HumanBC / R3`):
     - `R0`: `u2080` (`0` updates; historical generalizing checkpoint).
     - `U2080_E4_Align_4u`: Graft `u2080` Actor onto `ppo_u2396` (`E4` Multi-Head MSE Critic + 14-opponent league),
       clear stale `u2396` Actor AdamW/EMA states, run `4` updates (`u=2080 -> u=2084`) with `critic_warmup_updates=2084`
       (Actor 100% frozen; bit-exact `max_abs_actor_diff == 0.0` verified!), then reset `critic_warmup_updates=0`.
     - `R1_u2080_PPO_lam0995`: `12` updates (`u=2084 -> 2096`) Normal PPO (`λ=0.995`).
     - `R2_u2080_PPO_HumanRS20`: `12` updates (`u=2084 -> 2096`) PPO (`λ=0.995`) + `20%` Human Replay Start (Phase 3 winner).
     - `R2_u2080_PPO_HumanBC`: `12` updates (`u=2084 -> 2096`) PPO (`λ=0.995`) + Direct Human Expert BC (`interval=4, lr=1.5e-6`).
     - `R3_u2396_PPO_Distill_u2080`: `12` updates (`u=2396 -> 2408`) PPO (`λ=0.995`) + `u2080` Policy Distillation
       (`kl_anchor=opponent_u2080.safetensors`, `anchor_kl_coef=0.030`, `anchor_kl_deadzone=0.0`, `anchor_card_forward_weight=0.5`).
  2. Phase 4B (`RS_C_Human20_32u`):
     - Extend `RS_C_Human20` from `u=2410 -> u=2428` (`32` total updates from `u=2396`), directly apples-to-apples
       with `32`-update `Arm A / B / C / D` (`u=2428`).
  3. `unified-eval`:
     - Unified `58`-game Validation + `59`-game Heldout (match-clustered Bootstrap 95% CIs) + `FixedPool-4` + `PFSP-6` + Probes.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("/content/crrl_training")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
import run_controlled_lambda_ppo_ablation as abl
import run_v20_block_eval as v20e
from run_sim2real_master_pipeline import evaluate_models_tier2

E1_FAST_CYCLE_DECKS = [
    "bc_0002_f347_princess_fc180dfe",
    "bc_0022_f134_princess_2a8af13e",
    "bc_0007_f181_princess_5d02cf13",
    "bc_0016_f156_princess_55f76b0d",
    "bc_0001_f419_princess_3e05ba9c",
    "bc_0036_f108_princess_112a3589",
    "meta_megaknight_wallbreakers_lp",
    "meta_hog_exenado_valk",
]

E2_HEAVY_AIR_DECKS = [
    "meta_lavaloon_idrag_barbs",
    "meta_egolem_healer_edrag",
    "meta_goblin_giant_machine_witch",
    "meta_lumberloon_freeze_ronin",
    "bc_0008_f177_princess_9e993a50",
    "bc_0030_f118_chef_1d524003",
    "bc_0035_f113_princess_24d1f33c",
    "user_giant_sparky_pump_horde_evo_hero_giant",
]


def build_actor_e4_aligned_root(
    *,
    label: str,
    actor_ckpt_p: Path,
    base_u: int,
    crrl_root: Path,
    work_dir: Path,
    remote_root: str,
    a100_vram_mode: bool = False,
    skip_drive: bool = False,
    pure_win_loss: bool = False,
    target_opponent_p: Path | None = None,
) -> Path:
    """Generic helper: graft any v3 8-tick Actor (`u2080` or `Human_BC`) onto `E4` Critic + 4 frozen-Actor warmup updates."""
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    aligned_ckpt = work_dir / f"ppo_{label}_e4_aligned_u{base_u + 4}.safetensors"
    audit_json = work_dir / f"{label}_critic_alignment_audit.json"
    manifest_p = work_dir / "drive_manifest.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    if aligned_ckpt.is_file() and audit_json.is_file():
        return aligned_ckpt

    t0 = time.perf_counter()
    ck_act = load_checkpoint(actor_ckpt_p, map_location="cpu")
    act_sd = ck_act.get("actor") or ck_act["model"]
    ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu")
    ck["actor"] = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in act_sd.items()}
    ck["model"] = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in act_sd.items()}
    for stale_k in (
        "optimizer", "actor_optimizer", "actor_amp_scaler", "scaler", "ema_model",
        "adaptive_actor_lr", "expert_bc", "awbc_playbuffer",
        "numpy_rng_state", "torch_rng_state", "cuda_rng_state",
    ):
        ck.pop(stale_k, None)
    ck["updates"] = int(base_u)
    if isinstance(ck.get("progress"), dict):
        ck["progress"] = dict(ck["progress"], update=int(base_u))
    ta = dict(ck.get("training_args") or {})
    ta["critic_warmup_updates"] = int(base_u + 4)
    ta["critic_warmup_games"] = 0
    ck["training_args"] = ta
    grafted_p = work_dir / f"_grafted_{label}_u{base_u}.safetensors"
    save_safetensors_checkpoint(ck, grafted_p)
    del ck
    gc.collect()

    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", f"Align_{label}_4u",
        "--base-ckpt", str(grafted_p),
        "--base-u", str(base_u),
        "--target-delta", "4",
        "--checkpoint-interval", "4",
        "--gae-lambda", "0.995",
        "--critic-warmup-updates", str(base_u + 4),
        "--skip-eval",
    ]
    if pure_win_loss:
        cmd.append("--pure-win-loss")
    if target_opponent_p is not None:
        cmd.extend(["--bc-anchor-override", str(target_opponent_p), "--exploiter-vs-anchor-only", "--anchor-kl-coef", "0.0"])
    if skip_drive:
        cmd.append("--skip-drive")
    if a100_vram_mode:
        cmd.extend(["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])
    subprocess.run(cmd, cwd=str(crrl_root), check=True)

    raw_aligned_p = work_dir / f"Align_{label}_4u/ppo_latest.safetensors"
    ck_al = load_checkpoint(raw_aligned_p, map_location="cpu")
    al_sd = ck_al.get("actor") or ck_al["model"]
    max_diff = max(
        float((v_ref.float() - al_sd[k].float()).abs().max().item())
        for k, v_ref in act_sd.items() if torch.is_tensor(v_ref)
    )
    if max_diff != 0.0:
        raise RuntimeError(f"Actor drifted during {label} Critic alignment! max_diff={max_diff}")
    ta_clean = dict(ck_al.get("training_args") or {})
    ta_clean["critic_warmup_updates"] = 0
    ta_clean["critic_warmup_games"] = 0
    ck_al["training_args"] = ta_clean
    for stale_k in ("optimizer", "actor_optimizer", "actor_amp_scaler", "scaler", "adaptive_actor_lr"):
        ck_al.pop(stale_k, None)
    save_safetensors_checkpoint(ck_al, aligned_ckpt)
    del ck_al, ck_act
    gc.collect()
    if grafted_p.is_file():
        grafted_p.unlink()

    audit_json.write_text(json.dumps({
        "label": label,
        "actor_ckpt": str(actor_ckpt_p),
        "aligned_ckpt": str(aligned_ckpt),
        "max_abs_actor_diff": max_diff,
        "actor_frozen_bit_exact": (max_diff == 0.0),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }, indent=2) + "\n", encoding="utf-8")
    if not skip_drive:
        abl.rclone_upload_verified(audit_json, f"{remote_root}/{audit_json.name}", manifest_path=manifest_p)
        abl.rclone_upload_verified(aligned_ckpt, f"{remote_root}/{aligned_ckpt.name}", manifest_path=manifest_p, timeout=2400)
    return aligned_ckpt


def run_rsc_32u_g4(args: argparse.Namespace) -> int:
    """Fast 48-vCPU G4 extension of RS_C_Human20 from u=2410 -> u=2428 (full 32 updates matching Arm A/B/C/D)."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    rsc_seed_p = work_dir / "_seed_RS_C_u2410.safetensors"
    local_g4_rsc = crrl_root / "runs/sim2real_20261210/RS_C_Human20/ppo_latest.safetensors"
    if not rsc_seed_p.is_file():
        if local_g4_rsc.is_file():
            shutil.copyfile(local_g4_rsc, rsc_seed_p)
        else:
            subprocess.run([
                "rclone", "copyto",
                "gdrive:cr_rl_ppo/experiments/sim2real_20261210/RS_C_Human20/ppo_u002410.safetensors",
                str(rsc_seed_p),
                "--drive-chunk-size", "256M", "--retries", "6",
            ], check=True)
    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", "RS_C_Human20_32u",
        "--base-ckpt", str(rsc_seed_p),
        "--base-u", "2396",
        "--target-delta", "32",
        "--checkpoint-interval", "6",
        "--gae-lambda", "0.995",
        "--replay-start-prob", "0.20",
        "--replay-start-dataset", str(human_rs_ds),
        "--replay-start-counter-prob", "0.60",
        "--replay-start-sparky-prob", "0.0",
        "--replay-start-late-prob", "0.0",
        "--replay-start-live-prob", "0.0",
    ]
    if args.skip_drive:
        cmd.append("--skip-drive")
    subprocess.run(cmd, cwd=str(crrl_root), check=True)
    return 0


def run_exploiters(args: argparse.Namespace) -> int:
    """First-Round Exploiter League (E1 / E2 / E3) + Cross-Play Payoff Matrix on unseen seeds & decks."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    human_bc_p = tpl_dir / "opponents/opponent_000000.safetensors"
    u2080_p = tpl_dir / "opponents/opponent_u2080.safetensors"
    arm_b_p = crrl_root / "runs/exp_lambda_20261210/arm_B_lam0995_s1/actor_export.safetensors"
    if not arm_b_p.is_file():
        arm_b_p = work_dir / "_target_arm_B_u2428.safetensors"
        if not arm_b_p.is_file():
            subprocess.run([
                "rclone", "copyto",
                "gdrive:cr_rl_ppo/experiments/exp_lambda_20261210/arm_B_lam0995_s1/actor_u002428.safetensors",
                str(arm_b_p), "--retries", "6",
            ], check=True)

    a100_mode = bool(args.a100_vram_mode)
    vram_flags = ["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"] if a100_mode else []
    delta_u = int(args.target_delta)
    want = [x.strip() for x in str(args.arms).split(",") if x.strip()] if args.arms else ["E1_HumanBC_vs_ArmB_FastCycle", "E2_u2080_vs_ArmB_HeavyAir", "E3_HumanBC_vs_u2080_AllMeta"]

    specs = {
        "E1_HumanBC_vs_ArmB_FastCycle": dict(init_label="humanbc_vs_armb", init_actor=human_bc_p, base_u=1000, target_opp=arm_b_p, focal=E1_FAST_CYCLE_DECKS),
        "E2_u2080_vs_ArmB_HeavyAir": dict(init_label="u2080_vs_armb", init_actor=u2080_p, base_u=2080, target_opp=arm_b_p, focal=E2_HEAVY_AIR_DECKS),
        "E3_HumanBC_vs_u2080_AllMeta": dict(init_label="humanbc_vs_u2080", init_actor=human_bc_p, base_u=1000, target_opp=u2080_p, focal=[]),
    }
    for arm_name in want:
        sp = specs[arm_name]
        aligned_p = build_actor_e4_aligned_root(
            label=sp["init_label"],
            actor_ckpt_p=sp["init_actor"],
            base_u=sp["base_u"],
            crrl_root=crrl_root,
            work_dir=work_dir,
            remote_root=remote_root,
            a100_vram_mode=a100_mode,
            skip_drive=bool(args.skip_drive),
            pure_win_loss=True,
            target_opponent_p=sp["target_opp"],
        )
        cmd = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", arm_name,
            "--base-ckpt", str(aligned_p),
            "--base-u", str(sp["base_u"] + 4),
            "--target-delta", str(delta_u),
            "--checkpoint-interval", "4",
            "--gae-lambda", "0.995",
            "--critic-warmup-updates", "0",
            "--actor-lr", "1.0e-6",
            "--pure-win-loss",
            "--exploiter-vs-anchor-only",
            "--bc-anchor-override", str(sp["target_opp"]),
            "--kl-anchor-override", str(sp["init_actor"]),
            "--anchor-kl-coef", "0.005",
            "--anchor-kl-deadzone", "0.0",
            *vram_flags,
        ]
        if sp["focal"]:
            cmd.extend(["--focal-decks", ",".join(sp["focal"]), "--focal-deck-prob", "1.0", "--focal-learner-only"])
        if args.skip_drive:
            cmd.append("--skip-drive")
        print(f"[Phase 4 Exploiter] Launching {arm_name} (delta_u={delta_u}, a100_mode={a100_mode})...", flush=True)
        subprocess.run(cmd, cwd=str(crrl_root), check=True)

    return 0


DEFAULT_REMOTE = "gdrive:cr_rl_ppo/experiments/phase4_u2080_20261210"


def build_u2080_aligned_root(
    *,
    crrl_root: Path,
    work_dir: Path,
    remote_root: str,
    a100_vram_mode: bool = False,
    skip_drive: bool = False,
) -> Path:
    """Graft `u2080` Actor onto `ppo_u2396` E4 Critic and align Critic for 4 frozen-Actor updates (`u=2080 -> 2084`)."""
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    aligned_ckpt = work_dir / "ppo_u2080_e4_aligned_u2084.safetensors"
    audit_json = work_dir / "u2080_critic_alignment_audit.json"
    manifest_p = work_dir / "drive_manifest.json"
    work_dir.mkdir(parents=True, exist_ok=True)

    if aligned_ckpt.is_file() and audit_json.is_file():
        print(f"[Phase 4A] Found existing verified aligned root: {aligned_ckpt}", flush=True)
        return aligned_ckpt

    t0 = time.perf_counter()
    u2080_opp_p = tpl_dir / "opponents/opponent_u2080.safetensors"
    u2396_ppo_p = tpl_dir / "ppo_u2396.safetensors"
    grafted_p = work_dir / "ppo_u2080_grafted_u2080.safetensors"

    print("[Phase 4A] Grafting opponent_u2080 Actor onto ppo_u2396 E4 Multi-Head Critic...", flush=True)
    ck_2080 = load_checkpoint(u2080_opp_p, map_location="cpu")
    u2080_actor_sd = ck_2080.get("actor") or ck_2080["model"]
    ck = load_checkpoint(u2396_ppo_p, map_location="cpu")

    # Replace Actor weights verbatim while dropping stale u2396 Actor optimizer, EMA, adaptive LR, & RNG states
    ck["actor"] = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in u2080_actor_sd.items()}
    ck["model"] = {k: (v.clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in u2080_actor_sd.items()}
    for stale_k in (
        "optimizer",
        "actor_optimizer",
        "actor_amp_scaler",
        "scaler",
        "ema_model",
        "adaptive_actor_lr",
        "expert_bc",
        "awbc_playbuffer",
        "numpy_rng_state",
        "torch_rng_state",
        "cuda_rng_state",
    ):
        ck.pop(stale_k, None)

    ck["updates"] = 2080
    if isinstance(ck.get("progress"), dict):
        ck["progress"] = dict(ck["progress"], update=2080)
    ta = dict(ck.get("training_args") or {})
    ta["critic_warmup_updates"] = 2084
    ta["critic_warmup_games"] = 0
    ck["training_args"] = ta
    save_safetensors_checkpoint(ck, grafted_p)
    del ck
    gc.collect()

    val_mc_before = None
    bench_val_p = crrl_root / "benchmarks/bench_v2/val_mc.pt"
    if bench_val_p.is_file():
        val_mc_before = v20e.run_frozen_test_mc_audit(grafted_p, bench_val_p)

    # Run 4 frozen-Actor updates (`u=2080 -> 2084`) to align E4 Critic & replay buffer to pi_{u2080}
    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", "U2080_E4_Align_4u",
        "--base-ckpt", str(grafted_p),
        "--base-u", "2080",
        "--target-delta", "4",
        "--checkpoint-interval", "4",
        "--gae-lambda", "0.995",
        "--critic-warmup-updates", "2084",
        "--skip-eval",
    ]
    if skip_drive:
        cmd.append("--skip-drive")
    if a100_vram_mode:
        cmd.extend(["--actor-batch-size", "4", "--critic-batch-size", "8", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])

    print("[Phase 4A] Running 4 frozen-Actor updates (u=2080 -> u=2084) for E4 Critic alignment...", flush=True)
    subprocess.run(cmd, cwd=str(crrl_root), check=True)

    raw_aligned_p = work_dir / "U2080_E4_Align_4u/ppo_latest.safetensors"
    ck_aligned = load_checkpoint(raw_aligned_p, map_location="cpu")
    aligned_actor_sd = ck_aligned.get("actor") or ck_aligned["model"]

    # Strictly verify 0.000000 Actor weight drift during Critic alignment!
    max_diff = 0.0
    checked_tensors = 0
    for k, v_ref in u2080_actor_sd.items():
        if not torch.is_tensor(v_ref):
            continue
        v_now = aligned_actor_sd[k]
        diff = float((v_ref.float() - v_now.float()).abs().max().item())
        if diff > max_diff:
            max_diff = diff
        checked_tensors += 1
    if max_diff != 0.0:
        raise RuntimeError(f"FATAL: Actor weights drifted during frozen Critic warmup! max_abs_diff={max_diff}")

    # Zero out critic_warmup_updates in saved root so downstream R1 / R2 train Actor immediately at u=2085!
    ta_clean = dict(ck_aligned.get("training_args") or {})
    ta_clean["critic_warmup_updates"] = 0
    ta_clean["critic_warmup_games"] = 0
    ck_aligned["training_args"] = ta_clean
    for stale_k in ("optimizer", "actor_optimizer", "actor_amp_scaler", "scaler", "adaptive_actor_lr"):
        ck_aligned.pop(stale_k, None)
    save_safetensors_checkpoint(ck_aligned, aligned_ckpt)
    del ck_aligned, ck_2080
    gc.collect()

    val_mc_after = v20e.run_frozen_test_mc_audit(aligned_ckpt, bench_val_p) if bench_val_p.is_file() else None
    align_rows = abl.parse_progress_rows(work_dir / "U2080_E4_Align_4u/progress.jsonl")
    audit = {
        "base_actor": str(u2080_opp_p),
        "base_critic_donor": str(u2396_ppo_p),
        "aligned_ckpt": str(aligned_ckpt),
        "aligned_ckpt_hashes": abl.compute_file_hashes(aligned_ckpt),
        "checked_actor_tensors": checked_tensors,
        "max_abs_actor_weight_diff_vs_u2080": max_diff,
        "actor_frozen_bit_exact": (max_diff == 0.0),
        "alignment_updates": 4,
        "start_u": 2080,
        "end_u": 2084,
        "alignment_curve": align_rows,
        "val_mc_before_alignment": val_mc_before,
        "val_mc_after_alignment": val_mc_after,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    audit_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    if grafted_p.is_file():
        grafted_p.unlink()

    if not skip_drive:
        abl.rclone_upload_verified(audit_json, f"{remote_root}/u2080_critic_alignment_audit.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(aligned_ckpt, f"{remote_root}/ppo_u2080_e4_aligned_u2084.safetensors", manifest_path=manifest_p, timeout=2400)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")

    print(
        f"[Phase 4A] Aligned u2080+E4 root READY (max_abs_actor_diff={max_diff}, "
        f"Val_MC EV* {val_mc_before and val_mc_before.get('ev_star')} -> {val_mc_after and val_mc_after.get('ev_star')})!",
        flush=True,
    )
    return aligned_ckpt


def _ensure_u2396_baseline_copied(crrl_root: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    src_b = crrl_root / "runs/exp_lambda_20261210/u2396_baseline_eval.json"
    if not src_b.is_file():
        src_b = crrl_root / "runs/phase3_bc_awbc_20261210/u2396_baseline_eval.json"
    if src_b.is_file() and not (work_dir / "u2396_baseline_eval.json").is_file():
        shutil.copyfile(src_b, work_dir / "u2396_baseline_eval.json")


def run_g4_pipeline(args: argparse.Namespace) -> int:
    """Execute Phase 4A u2080 Root Alignment + R1 + R2_HumanRS20 + R2_HumanBC on G4 (96 GiB, 48 vCPUs)."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    human_bc_ds = crrl_root / "datasets/human_expert_bc_8tick_v1"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    aligned_ckpt = build_u2080_aligned_root(
        crrl_root=crrl_root,
        work_dir=work_dir,
        remote_root=remote_root,
        a100_vram_mode=False,
        skip_drive=bool(args.skip_drive),
    )

    delta_u = int(args.target_delta)
    arm_specs = [
        (
            "R1_u2080_PPO_lam0995",
            ["--replay-start-prob", "0.0"],
        ),
        (
            "R2_u2080_PPO_HumanRS20",
            [
                "--replay-start-prob", "0.20",
                "--replay-start-dataset", str(human_rs_ds),
                "--replay-start-counter-prob", "0.60",
                "--replay-start-sparky-prob", "0.0",
                "--replay-start-late-prob", "0.0",
                "--replay-start-live-prob", "0.0",
            ],
        ),
        (
            "R2_u2080_PPO_HumanBC",
            [
                "--replay-start-prob", "0.0",
                "--expert-bc-dataset", str(human_bc_ds),
                "--expert-bc-interval", "4",
                "--expert-bc-offset", "0",
                "--expert-bc-sequences", "16",
                "--expert-bc-lr", "1.5e-6",
                "--expert-bc-max-kl", "0.005",
            ],
        ),
    ]

    want = [x.strip() for x in str(args.arms).split(",") if x.strip()] if args.arms else [k for k, _ in arm_specs]
    for arm_name, extra in arm_specs:
        if arm_name not in want:
            continue
        cmd = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", arm_name,
            "--base-ckpt", str(aligned_ckpt),
            "--base-u", "2084",
            "--target-delta", str(delta_u),
            "--checkpoint-interval", "4",
            "--gae-lambda", "0.995",
            "--critic-warmup-updates", "0",
            *extra,
        ]
        if args.skip_drive:
            cmd.append("--skip-drive")
        print(f"[Phase 4A G4] Launching {arm_name} (u=2084 -> {2084 + delta_u})...", flush=True)
        subprocess.run(cmd, cwd=str(crrl_root), check=True)

    print("[Phase 4A G4] All G4 u2080 arms COMPLETE!", flush=True)
    return 0


def run_a100_pipeline(args: argparse.Namespace) -> int:
    """Execute 1-Update VRAM Smoke Check + R3 (u2396 + u2080 Policy Distillation) + RS_C_Human20_32u (u=2410->2428) on A100-40GB."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    u2080_opp_p = tpl_dir / "opponents/opponent_u2080.safetensors"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    vram_flags = [
        "--actor-batch-size", "2",
        "--critic-batch-size", "4",
        "--frame-microbatch", "1024",
        "--gradient-checkpointing", "1",
    ]

    # Step 0: Mandatory 1-update VRAM & parity verification on A100-40GB before long runs
    smoke_done_p = work_dir / "a100_vram_smoke_verified.json"
    if not smoke_done_p.is_file():
        smoke_dir = Path("/tmp/a100_phase4_smoke_1u")
        shutil.rmtree(smoke_dir, ignore_errors=True)
        cmd_sm = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(smoke_dir),
            "--remote-root", f"{remote_root}/_a100_smoke",
            "--arm-name", "smoke_r3_1u",
            "--gae-lambda", "0.995",
            "--target-delta", "1",
            "--checkpoint-interval", "1",
            "--kl-anchor-override", str(u2080_opp_p),
            "--anchor-kl-coef", "0.030",
            "--anchor-kl-deadzone", "0.0",
            "--anchor-card-forward-weight", "0.5",
            "--skip-eval",
            "--skip-drive",
            *vram_flags,
        ]
        print("[Phase 4 A100] Running 1-update A100-40GB VRAM & distillation parity smoke check...", flush=True)
        t_sm = time.perf_counter()
        subprocess.run(cmd_sm, cwd=str(crrl_root), check=True)
        rows = abl.parse_progress_rows(smoke_dir / "smoke_r3_1u/progress.jsonl")
        assert len(rows) == 1 and rows[0]["u"] == 2397, f"Smoke failed: {rows}"
        assert rows[0]["anchor_kl"] > 0.0, f"Distillation anchor_kl was zero: {rows[0]}"
        smoke_done_p.write_text(json.dumps({
            "verified": True,
            "wall_seconds": round(time.perf_counter() - t_sm, 2),
            "row_u2397": rows[0],
        }, indent=2) + "\n", encoding="utf-8")
        shutil.rmtree(smoke_dir, ignore_errors=True)
        print(f"[Phase 4 A100] 1-update smoke check PASSED: {rows[0]}", flush=True)

    want = [x.strip() for x in str(args.arms).split(",") if x.strip()] if args.arms else ["R3_u2396_PPO_Distill_u2080", "RS_C_Human20_32u"]

    # Step 1: R3 — u2396 + PPO (λ=0.995) + u2080 Policy Distillation (12 updates -> u=2408)
    if "R3_u2396_PPO_Distill_u2080" in want:
        cmd_r3 = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", "R3_u2396_PPO_Distill_u2080",
            "--gae-lambda", "0.995",
            "--target-delta", str(int(args.r3_delta)),
            "--checkpoint-interval", "2",
            "--kl-anchor-override", str(u2080_opp_p),
            "--anchor-kl-coef", str(float(args.distill_coef)),
            "--anchor-kl-deadzone", "0.0",
            "--anchor-card-forward-weight", "0.5",
            *vram_flags,
        ]
        if args.skip_drive:
            cmd_r3.append("--skip-drive")
        print(f"[Phase 4 A100] Launching R3_u2396_PPO_Distill_u2080 (coef={args.distill_coef}, delta={args.r3_delta})...", flush=True)
        subprocess.run(cmd_r3, cwd=str(crrl_root), check=True)

    # Step 2: RS_C_Human20_32u — Extend RS_C_Human20 from u=2410 -> u=2428 (full 32 updates matching Arm A/B/C/D!)
    if "RS_C_Human20_32u" in want:
        rsc_seed_p = work_dir / "_seed_RS_C_u2410.safetensors"
        local_g4_rsc = crrl_root / "runs/sim2real_20261210/RS_C_Human20/ppo_latest.safetensors"
        if not rsc_seed_p.is_file():
            if local_g4_rsc.is_file():
                shutil.copyfile(local_g4_rsc, rsc_seed_p)
            else:
                print("[Phase 4B A100] Fetching RS_C_Human20/ppo_u002410.safetensors from Google Drive...", flush=True)
                subprocess.run([
                    "rclone", "copyto",
                    "gdrive:cr_rl_ppo/experiments/sim2real_20261210/RS_C_Human20/ppo_u002410.safetensors",
                    str(rsc_seed_p),
                    "--drive-chunk-size", "256M", "--retries", "6",
                ], check=True)
        cmd_rsc = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", "RS_C_Human20_32u",
            "--base-ckpt", str(rsc_seed_p),
            "--base-u", "2396",
            "--target-delta", "32",
            "--checkpoint-interval", "6",
            "--gae-lambda", "0.995",
            "--replay-start-prob", "0.20",
            "--replay-start-dataset", str(human_rs_ds),
            "--replay-start-counter-prob", "0.60",
            "--replay-start-sparky-prob", "0.0",
            "--replay-start-late-prob", "0.0",
            "--replay-start-live-prob", "0.0",
            *vram_flags,
        ]
        if args.skip_drive:
            cmd_rsc.append("--skip-drive")
        print("[Phase 4B A100] Launching RS_C_Human20_32u (extending u=2410 -> u=2428, 32 total updates)...", flush=True)
        subprocess.run(cmd_rsc, cwd=str(crrl_root), check=True)

    print("[Phase 4 A100] All A100 arms COMPLETE!", flush=True)
    return 0


def run_unified_eval(args: argparse.Namespace) -> int:
    """Run unified Validation (58g) + Heldout (59g) + Holdout FixedPool-4/PFSP-6 evaluation across all Phase 4 arms."""
    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"
    human_ds = crrl_root / "datasets/human_replays_8tick_v1"

    # Pull A100-produced actor exports from Drive if running unified-eval on 48-vCPU G4
    for remote_arm, actor_fn in [
        ("R3_u2396_PPO_Distill_u2080", "actor_u002408.safetensors"),
        ("RS_C_Human20_32u", "actor_u002428.safetensors"),
    ]:
        local_act = work_dir / remote_arm / "actor_export.safetensors"
        if not local_act.is_file():
            local_act.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                "rclone", "copyto",
                f"{remote_root}/{remote_arm}/{actor_fn}",
                str(local_act),
                "--retries", "6",
            ], check=False)
        local_sum = work_dir / remote_arm / "arm_summary.json"
        if not local_sum.is_file():
            subprocess.run([
                "rclone", "copyto",
                f"{remote_root}/{remote_arm}/arm_summary.json",
                str(local_sum),
                "--retries", "6",
            ], check=False)

    u2396_actor = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    if not u2396_actor.is_file():
        u2396_actor = abl.export_actor_only(tpl_dir / "ppo_u2396.safetensors", work_dir / "actor_u2396.safetensors")

    candidates = [
        ("Human_BC", tpl_dir / "opponents/opponent_000000.safetensors"),
        ("u2396", u2396_actor),
        ("R0_u2080", tpl_dir / "opponents/opponent_u2080.safetensors"),
        ("R1_u2080_PPO_lam0995", work_dir / "R1_u2080_PPO_lam0995/actor_export.safetensors"),
        ("R2_u2080_PPO_HumanRS20", work_dir / "R2_u2080_PPO_HumanRS20/actor_export.safetensors"),
        ("R2_u2080_PPO_HumanBC", work_dir / "R2_u2080_PPO_HumanBC/actor_export.safetensors"),
        ("R3_u2396_PPO_Distill_u2080", work_dir / "R3_u2396_PPO_Distill_u2080/actor_export.safetensors"),
        ("RS_C_Human20_12u", crrl_root / "runs/sim2real_20261210/RS_C_Human20/actor_u002408.safetensors"),
        ("RS_C_Human20_32u", work_dir / "RS_C_Human20_32u/actor_export.safetensors"),
        ("Arm_B_lam0995_32u", crrl_root / "runs/exp_lambda_20261210/arm_B_lam0995_s1/actor_export.safetensors"),
    ]
    eval_specs = [(name, p) for name, p in candidates if p.is_file()]
    print("[Phase 4 Eval] Evaluating models:", [n for n, _ in eval_specs], flush=True)

    t2_val = evaluate_models_tier2(
        eval_specs,
        dataset_dir=human_ds,
        tpl_dir=tpl_dir,
        n_cutpoints=128,
        k_rollouts=2,
        partition="validation",
        out_json=work_dir / "phase4_tier2_validation.json",
    )
    t2_ho = evaluate_models_tier2(
        eval_specs,
        dataset_dir=human_ds,
        tpl_dir=tpl_dir,
        n_cutpoints=128,
        k_rollouts=2,
        partition="heldout",
        out_json=work_dir / "phase4_tier2_heldout.json",
    )

    blind_v2_ds = crrl_root / "datasets/human_blind_holdout_v2_8tick"
    t2_blind_v2 = None
    if (blind_v2_ds / "dataset.manifest.json").is_file():
        print("[Phase 4 Eval] Evaluating on Brand-New Zero-Repair Native-8Tick Blind Final Holdout v2 (64 unseen matches)...", flush=True)
        t2_blind_v2 = evaluate_models_tier2(
            eval_specs,
            dataset_dir=blind_v2_ds,
            tpl_dir=tpl_dir,
            n_cutpoints=128,
            k_rollouts=2,
            partition="blind_holdout_v2",
            out_json=work_dir / "phase4_tier2_blind_holdout_v2.json",
        )

    # Also evaluate PFSP-6 (384g) & FixedPool-4 Holdout (512g) + 10-col probe for R0_u2080 & Phase 4 arms
    eval_view = work_dir / "_eval_env_view"
    eval_view.mkdir(parents=True, exist_ok=True)
    if not (eval_view / "ppo_latest.safetensors").exists():
        os.link(tpl_dir / "ppo_u2396.safetensors", eval_view / "ppo_latest.safetensors")
    if not (eval_view / "opponents").exists():
        os.symlink(tpl_dir / "opponents", eval_view / "opponents")

    pool_and_probes = {}
    for name, act_p in eval_specs:
        if name in ("Human_BC", "u2396", "Arm_B_lam0995_32u"):
            continue
        print(f"[Phase 4 Eval] Running PFSP-6 (384g) + Selection/Holdout FixedPool-4 + 10-col probe for {name}...", flush=True)
        pr = abl.raa.run_actor_tactical_probe(act_p)
        sel_f4 = abl.eval_actor_vs_fixed_pool(act_p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.SEL_SEED)
        ho_f4 = abl.eval_actor_vs_fixed_pool(act_p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.HOLDOUT_SEED)
        ood6 = abl.eval_actor_vs_holdout_pool6(act_p, tpl_dir=tpl_dir, n_pairs_per_opp=32, seed=abl.OOD6_SEED)
        comb_pairs = list(sel_f4["all_pair_scores"]) + list(ho_f4["all_pair_scores"])
        arm_sum_p = work_dir / name / "arm_summary.json"
        arm_meta = {}
        if arm_sum_p.is_file():
            s_obj = json.loads(arm_sum_p.read_text(encoding="utf-8"))
            arm_meta = {
                "updates_completed": s_obj.get("updates_completed"),
                "mean_sec_per_update": s_obj.get("mean_sec_per_update"),
                "val_mc": s_obj.get("val_mc"),
                "last_ppo_row": (s_obj.get("ppo_curve") or [None])[-1],
            }
        pool_and_probes[name] = {
            "probe": pr,
            "fixed4_sel_512g": round(float(sel_f4["overall_score_rate"]), 4),
            "fixed4_holdout_512g": round(float(ho_f4["overall_score_rate"]), 4),
            "fixed4_1024g_mean": round(float(sum(comb_pairs) / len(comb_pairs)), 4),
            "pfsp6_384g": round(float(ood6["overall_score_rate"]), 4),
            "pfsp6_ci95": ood6["overall_ci95"],
            "pfsp6_per_opponent": ood6["per_opponent"],
            **arm_meta,
        }

    summary = {
        "phase": "Phase_4_u2080_Retraining_PolicyDistillation_and_RSC_32u",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "alignment_audit": json.loads((work_dir / "u2080_critic_alignment_audit.json").read_text(encoding="utf-8"))
        if (work_dir / "u2080_critic_alignment_audit.json").is_file() else None,
        "pool_and_probes": pool_and_probes,
        "tier2_validation": t2_val,
        "tier2_heldout": t2_ho,
        "tier2_blind_holdout_v2": t2_blind_v2,
    }
    sum_p = work_dir / "phase4_unified_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(work_dir / "phase4_tier2_validation.json", f"{remote_root}/phase4_tier2_validation.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(work_dir / "phase4_tier2_heldout.json", f"{remote_root}/phase4_tier2_heldout.json", manifest_path=manifest_p)
        if t2_blind_v2 is not None:
            abl.rclone_upload_verified(work_dir / "phase4_tier2_blind_holdout_v2.json", f"{remote_root}/phase4_tier2_blind_holdout_v2.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(sum_p, f"{remote_root}/phase4_unified_summary.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")

    print("[Phase 4 Eval] Unified evaluation COMPLETE! Written to:", sum_p, flush=True)
    return 0


def run_handicap_curriculum(args: argparse.Namespace) -> int:
    """Controlled Handicap Level Curriculum (`60% +0 / 35% +1 / 5% +2`, learner always lvl 11) + E4 + λ=0.995 + 20% Human RS."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else (work_dir / "ppo_u2080_e4_aligned_u2084.safetensors")
    base_u = int(args.base_u)
    delta_u = int(args.target_delta)
    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", str(args.arm_name),
        "--base-ckpt", str(base_ckpt),
        "--base-u", str(base_u),
        "--target-delta", str(delta_u),
        "--checkpoint-interval", "2",
        "--gae-lambda", "0.995",
        "--critic-warmup-updates", "0",
        "--replay-start-prob", str(float(args.replay_start_prob)),
        "--replay-start-dataset", str(human_rs_ds),
        "--replay-start-counter-prob", "0.60",
        "--replay-start-sparky-prob", "0.0",
        "--replay-start-late-prob", "0.0",
        "--replay-start-live-prob", "0.0",
        "--enemy-handicap-probs", str(args.handicap_probs),
    ]
    if args.a100_vram_mode:
        cmd.extend(["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])
    if args.skip_drive:
        cmd.append("--skip-drive")
    print(f"[Phase 4 Handicap] Launching {args.arm_name} (cond_normal_probs={args.handicap_probs}, rs_prob={args.replay_start_prob}, base={base_ckpt.name}, delta={delta_u})...", flush=True)
    subprocess.run(cmd, cwd=str(crrl_root), check=True)

    # Export intermediate 2-update milestone actors (e.g. u=2096 equal-update & u=2098 equal-actor-samples!)
    arm_dir = work_dir / str(args.arm_name)
    manifest_p = arm_dir / "drive_manifest.json"
    for m_u in range(base_u + 10, base_u + delta_u + 1, 2):
        ck_m = arm_dir / f"checkpoints/update_{m_u:06d}.safetensors"
        act_m = arm_dir / f"actor_u{m_u:06d}.safetensors"
        if ck_m.is_file() and not act_m.is_file():
            abl.export_actor_only(ck_m, act_m)
            if not args.skip_drive:
                abl.rclone_upload_verified(act_m, f"{remote_root}/{args.arm_name}/actor_u{m_u:06d}.safetensors", manifest_path=manifest_p)
    return 0


def eval_exploiter_payoff_matrix(args: argparse.Namespace) -> int:
    """Evaluate E1/E2/E3 Exploiters (and pre-train baselines) vs main league targets across focal & full-meta decks."""
    from cr_rl.data.observations import CrForgeObservationAdapter
    from cr_rl.envs.crforge import CrForgeVector
    from cr_rl.models.state_policy import state_model_from_checkpoint
    from eval_fixed_opponent_pool import DECISION_TICKS, eval_vs_opponent

    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ppo_ckpt = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league = ppo_ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    all_decks = [list(league["decks"][k]) for k in deck_names]
    all_forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ppo_ckpt

    e1_idx = [deck_names.index(k) for k in E1_FAST_CYCLE_DECKS if k in deck_names]
    e2_idx = [deck_names.index(k) for k in E2_HEAVY_AIR_DECKS if k in deck_names]
    e1_decks, e1_forms = [all_decks[i] for i in e1_idx], [all_forms[i] for i in e1_idx]
    e2_decks, e2_forms = [all_decks[i] for i in e2_idx], [all_forms[i] for i in e2_idx]

    # Pull any A100-trained exploiter actors from Drive if missing locally
    for exp_arm, exp_fn in [
        ("E1_HumanBC_vs_ArmB_FastCycle", "actor_u001020.safetensors"),
        ("E2_u2080_vs_ArmB_HeavyAir", "actor_u002100.safetensors"),
        ("E3_HumanBC_vs_u2080_AllMeta", "actor_u001020.safetensors"),
    ]:
        lp = work_dir / exp_arm / "actor_export.safetensors"
        if not lp.is_file():
            lp.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rclone", "copyto", f"{remote_root}/{exp_arm}/{exp_fn}", str(lp), "--retries", "4"], check=False)

    u2396_act = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    targets = [
        ("Human_BC", tpl_dir / "opponents/opponent_000000.safetensors"),
        ("R0_u2080", tpl_dir / "opponents/opponent_u2080.safetensors"),
        ("u2396", u2396_act),
        ("Arm_B_lam0995_32u", crrl_root / "runs/exp_lambda_20261210/arm_B_lam0995_s1/actor_export.safetensors"),
        ("RS_C_Human20_32u", work_dir / "RS_C_Human20_32u/actor_export.safetensors"),
        ("R2_u2080_PPO_HumanRS20", work_dir / "R2_u2080_PPO_HumanRS20/actor_export.safetensors"),
    ]
    targets = [(n, p) for n, p in targets if p.is_file()]

    exploiters = [
        ("E1_HumanBC_vs_ArmB_FastCycle", work_dir / "E1_HumanBC_vs_ArmB_FastCycle/actor_export.safetensors", e1_decks, e1_forms),
        ("E2_u2080_vs_ArmB_HeavyAir", work_dir / "E2_u2080_vs_ArmB_HeavyAir/actor_export.safetensors", e2_decks, e2_forms),
        ("E3_HumanBC_vs_u2080_AllMeta", work_dir / "E3_HumanBC_vs_u2080_AllMeta/actor_export.safetensors", all_decks, all_forms),
    ]
    exploiters = [(n, p, fd, ff) for n, p, fd, ff in exploiters if p.is_file()]

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    sample_ck = load_checkpoint(targets[0][1], map_location="cpu", mmap=True)
    sample_m = state_model_from_checkpoint(sample_ck, device=device).eval()
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(sample_m.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    del sample_ck, sample_m

    matrix: dict[str, Any] = {}
    n_pairs = int(args.n_pairs)
    for ei, (ename, ep, f_decks, f_forms) in enumerate(exploiters):
        eck = load_checkpoint(ep, map_location="cpu", mmap=True)
        emod = state_model_from_checkpoint(eck, device=device).eval()
        del eck
        matrix[ename] = {"full_meta_151decks": {}, "focal_archetype_decks": {}}
        for ti, (tname, tp) in enumerate(targets):
            tck = load_checkpoint(tp, map_location="cpu", mmap=True)
            tmod = state_model_from_checkpoint(tck, device=device).eval()
            del tck
            r_meta = eval_vs_opponent(
                emod, tmod, adapter, all_decks, all_forms,
                n_pairs=n_pairs, seed=20267700 + ei * 101 + ti * 13, device=device, threads=16,
            )
            matrix[ename]["full_meta_151decks"][tname] = {k: v for k, v in r_meta.items() if k != "pair_scores"}
            if len(f_decks) < len(all_decks):
                r_foc = eval_vs_opponent(
                    emod, tmod, adapter, f_decks, f_forms,
                    n_pairs=n_pairs, seed=20268800 + ei * 101 + ti * 13, device=device, threads=16,
                )
                matrix[ename]["focal_archetype_decks"][tname] = {k: v for k, v in r_foc.items() if k != "pair_scores"}
            del tmod
            torch.cuda.empty_cache()
        del emod
        torch.cuda.empty_cache()

    out_p = work_dir / "phase4_exploiter_payoff_matrix.json"
    out_p.write_text(json.dumps({
        "n_pairs_per_cell": n_pairs,
        "games_per_cell": 2 * n_pairs,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "payoff_matrix": matrix,
    }, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(out_p, f"{remote_root}/phase4_exploiter_payoff_matrix.json", manifest_path=manifest_p)
    print("[Phase 4 Exploiter Payoff Matrix] Saved:", out_p, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_g4 = sub.add_parser("g4-pipeline")
    p_g4.add_argument("--arms", type=str, default="")
    p_g4.add_argument("--target-delta", type=int, default=12)
    p_g4.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_g4.add_argument("--skip-drive", action="store_true")

    p_a100 = sub.add_parser("a100-pipeline")
    p_a100.add_argument("--arms", type=str, default="")
    p_a100.add_argument("--r3-delta", type=int, default=12)
    p_a100.add_argument("--distill-coef", type=float, default=0.030)
    p_a100.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_a100.add_argument("--skip-drive", action="store_true")

    p_ev = sub.add_parser("unified-eval")
    p_ev.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_ev.add_argument("--skip-drive", action="store_true")

    p_rsc = sub.add_parser("rsc-32u-g4")
    p_rsc.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_rsc.add_argument("--skip-drive", action="store_true")

    p_exp = sub.add_parser("run-exploiters")
    p_exp.add_argument("--arms", type=str, default="")
    p_exp.add_argument("--target-delta", type=int, default=16)
    p_exp.add_argument("--a100-vram-mode", action="store_true")
    p_exp.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_exp.add_argument("--skip-drive", action="store_true")

    p_hc = sub.add_parser("run-handicap")
    p_hc.add_argument("--arm-name", type=str, default="HC1_u2080_20RS_40Eq_35P1_05P2")
    p_hc.add_argument("--base-ckpt", type=str, default="")
    p_hc.add_argument("--base-u", type=int, default=2084)
    p_hc.add_argument("--target-delta", type=int, default=14)
    p_hc.add_argument("--replay-start-prob", type=float, default=0.20)
    # Conditional on the 80% normal-opening lanes: [0.5000, 0.4375, 0.0625] * 0.80 = [40% +0, 35% +1, 5% +2] overall (+ 20% original-level human RS)!
    p_hc.add_argument("--handicap-probs", type=str, default="0.5000,0.4375,0.0625")
    p_hc.add_argument("--a100-vram-mode", action="store_true")
    p_hc.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_hc.add_argument("--skip-drive", action="store_true")

    p_pm = sub.add_parser("eval-payoff-matrix")
    p_pm.add_argument("--n-pairs", type=int, default=64)
    p_pm.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_pm.add_argument("--skip-drive", action="store_true")

    args = ap.parse_args()
    if args.cmd == "g4-pipeline":
        return run_g4_pipeline(args)
    if args.cmd == "a100-pipeline":
        return run_a100_pipeline(args)
    if args.cmd == "unified-eval":
        return run_unified_eval(args)
    if args.cmd == "rsc-32u-g4":
        return run_rsc_32u_g4(args)
    if args.cmd == "run-exploiters":
        return run_exploiters(args)
    if args.cmd == "run-handicap":
        return run_handicap_curriculum(args)
    if args.cmd == "eval-payoff-matrix":
        return eval_exploiter_payoff_matrix(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
