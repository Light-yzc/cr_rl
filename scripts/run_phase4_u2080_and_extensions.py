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
import socket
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
    default_delta = int(args.target_delta)
    want = [x.strip() for x in str(args.arms).split(",") if x.strip()] if args.arms else ["E1_HumanBC_vs_ArmB_FastCycle", "E2_u2080_vs_ArmB_HeavyAir", "E3_HumanBC_vs_u2080_AllMeta"]

    specs = {
        "E1_HumanBC_vs_ArmB_FastCycle": dict(init_label="humanbc_vs_armb", init_actor=human_bc_p, base_u=1000, target_opp=arm_b_p, focal=E1_FAST_CYCLE_DECKS, delta=int(getattr(args, "e1_delta", 0) or default_delta)),
        "E2_u2080_vs_ArmB_HeavyAir": dict(init_label="u2080_vs_armb", init_actor=u2080_p, base_u=2080, target_opp=arm_b_p, focal=E2_HEAVY_AIR_DECKS, delta=int(getattr(args, "e2_delta", 0) or default_delta)),
        "E3_HumanBC_vs_u2080_AllMeta": dict(init_label="humanbc_vs_u2080", init_actor=human_bc_p, base_u=1000, target_opp=u2080_p, focal=[], delta=int(getattr(args, "e3_delta", 0) or default_delta)),
    }
    for arm_name in want:
        sp = specs[arm_name]
        arm_delta = int(sp["delta"])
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
            "--target-delta", str(arm_delta),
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
        print(f"[Phase 4 Exploiter] Launching {arm_name} (delta_u={arm_delta}, a100_mode={a100_mode})...", flush=True)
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
    ]
    if str(args.handicap_probs).strip():
        cmd.extend(["--enemy-handicap-probs", str(args.handicap_probs).strip()])
    if args.a100_vram_mode:
        cmd.extend(["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])
    if args.skip_drive:
        cmd.append("--skip-drive")
    print(f"[Phase 4 Handicap] Launching {args.arm_name} (cond_normal_probs={args.handicap_probs}, rs_prob={args.replay_start_prob}, base={base_ckpt.name}, delta={delta_u})...", flush=True)
    subprocess.run(cmd, cwd=str(crrl_root), check=True)

    # Export intermediate 2-update milestone actors (e.g. u=2096 equal-update & u=2098 equal-actor-samples!)
    arm_dir = work_dir / str(args.arm_name)
    _export_and_bg_upload_milestones(
        arm_dir, remote_root, str(args.arm_name),
        list(range(base_u + 10, base_u + delta_u + 1, 2)),
        skip_drive=bool(args.skip_drive),
    )
    return 0


def _export_and_bg_upload_milestones(
    arm_dir: Path,
    remote_root: str,
    arm_name: str,
    milestones: list[int],
    *,
    skip_drive: bool = False,
) -> None:
    """Export all milestone actor_uXXXXXX.safetensors synchronously on SSD (<3s), then upload sequentially in background."""
    to_upload: list[tuple[Path, str]] = []
    for m_u in milestones:
        ck_m = arm_dir / f"checkpoints/update_{m_u:06d}.safetensors"
        act_m = arm_dir / f"actor_u{m_u:06d}.safetensors"
        if ck_m.is_file() and not act_m.is_file():
            abl.export_actor_only(ck_m, act_m)
        if act_m.is_file():
            to_upload.append((act_m, f"{remote_root.rstrip('/')}/{arm_name}/actor_u{m_u:06d}.safetensors"))
    if skip_drive or not to_upload:
        return
    manifest_p = arm_dir / "drive_manifest.json"
    code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r}); sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "import run_controlled_lambda_ppo_ablation as abl; "
        f"mp = Path({str(manifest_p)!r}); "
        f"jobs = {[(str(lp), rp) for lp, rp in to_upload]!r}; "
        "[abl.rclone_upload_verified(Path(lp), rp, manifest_path=mp, timeout=2400) for lp, rp in jobs]; "
        f"abl.rclone_upload_verified(mp, {f'{remote_root.rstrip(chr(47))}/{arm_name}/drive_manifest.json'!r}, timeout=300)"
    )
    bg_log = arm_dir / "bg_milestones_upload.log"
    subprocess.Popen([sys.executable, "-u", "-c", code], stdout=bg_log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
def _pull_latest_remote_actor(remote_root: str, arm_name: str, local_dst: Path) -> bool:
    if local_dst.is_file() and local_dst.stat().st_size > 0:
        return True
    r = subprocess.run(
        ["rclone", "lsf", f"{remote_root.rstrip('/')}/{arm_name}/", "--files-only", "--retries", "3"],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return False
    cands = sorted(fn.strip() for fn in r.stdout.splitlines() if fn.strip().startswith("actor_u") and fn.strip().endswith(".safetensors"))
    if not cands:
        return False
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(["rclone", "copyto", f"{remote_root.rstrip('/')}/{arm_name}/{cands[-1]}", str(local_dst), "--retries", "4"])
    return cp.returncode == 0 and local_dst.is_file()


def _remote_arm_owned_by_other_vm(remote_root: str, arm_name: str) -> str | None:
    """Return owning hostname if another VM claimed `arm_name` on Google Drive, else None."""
    my_host = socket.gethostname()
    tmp_p = Path(f"/tmp/_owner_check_{arm_name}_{os.getpid()}.json")
    try:
        r = subprocess.run(
            ["rclone", "copyto", f"{remote_root.rstrip('/')}/{arm_name}/_owner_vm.json", str(tmp_p), "--retries", "2"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and tmp_p.is_file():
            obj = json.loads(tmp_p.read_text(encoding="utf-8"))
            owner = str(obj.get("hostname", "")).strip()
            if owner and owner != my_host:
                return owner
    except Exception:
        pass
    finally:
        tmp_p.unlink(missing_ok=True)
    return None


def _claim_remote_arm(remote_root: str, arm_dir: Path, arm_name: str, *, skip_drive: bool = False) -> bool:
    """Claim `arm_name` on Google Drive for this VM; return False if already claimed by another VM."""
    if not skip_drive:
        other = _remote_arm_owned_by_other_vm(remote_root, arm_name)
        if other:
            print(f"[Multi-VM Lock] {arm_name} is already owned by VM {other}; skipping on {socket.gethostname()}.", flush=True)
            return False
    arm_dir.mkdir(parents=True, exist_ok=True)
    own_p = arm_dir / "_owner_vm.json"
    own_p.write_text(json.dumps({
        "hostname": socket.gethostname(),
        "arm_name": arm_name,
        "claimed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, indent=2) + "\n", encoding="utf-8")
    if not skip_drive:
        subprocess.run(
            ["rclone", "copyto", str(own_p), f"{remote_root.rstrip('/')}/{arm_name}/_owner_vm.json", "--retries", "4"],
            check=False,
        )
    return True


def eval_handicap_arm(args: argparse.Namespace) -> int:
    """Comprehensive evaluation of Handicap Curriculum arm (e.g., HC1@u2096 12u & HC1@u2098 14u, or League/RND@32u):
      1. 58g Validation + 59g Heldout v1 + 64g Blind Holdout v2 with CRN-paired match-clustered CIs vs all 10 Phase 4 models.
      2. 1024g FixedPool-4 + 384g PFSP-6 + 10-column tactical probe + budget accounting (actor_training_samples).
      3. +0 / +1 / +2 Level Handicap Stress Test (256 symmetric games per level vs FixedPool-4).
    """
    from eval_tier2_human_takeover_and_unseen_decks import _cluster_bootstrap_ci
    from run_level_handicap_and_cfq import run_handicap_stress_test

    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    arm_name = str(args.arm_name)
    arm_dir = work_dir / arm_name
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not args.skip_drive and not (arm_dir / "progress.jsonl").is_file():
        other = _remote_arm_owned_by_other_vm(remote_root, arm_name)
        if other:
            print(f"[Handicap Eval] {arm_name} is owned by VM {other} and has no local run dir; skipping duplicate eval.", flush=True)
            return 0

    # Collect all exported milestone actors inside arm_dir (e.g., actor_u002096 .. actor_u002116)
    all_milestone_specs: list[tuple[str, Path]] = []
    for act_p in sorted(arm_dir.glob("actor_u*.safetensors")):
        tag = f"{arm_name}_{act_p.stem.replace('actor_', '')}"
        all_milestone_specs.append((tag, act_p))
    exp_p = arm_dir / "actor_export.safetensors"
    if exp_p.is_file() and not all_milestone_specs:
        all_milestone_specs.append((arm_name, exp_p))
    assert all_milestone_specs, f"No exported milestone actors found in {arm_dir}"

    # Run fast 10-column tactical probe on EVERY exported milestone (<10s each)
    all_milestone_probes: dict[str, dict] = {}
    for m_nm, act_p in all_milestone_specs:
        all_milestone_probes[m_nm] = abl.raa.run_actor_tactical_probe(act_p)

    # For 32u runs (6 milestones: 12u, 16u, 20u, 24u, 28u, 32u), evaluate canonical [12u, 24u, 32u] trajectory points unless --eval-all-milestones
    if not getattr(args, "eval_all_milestones", False) and len(all_milestone_specs) > 3:
        mid_idx = next((i for i, (nm, _) in enumerate(all_milestone_specs) if nm.endswith("u002108")), len(all_milestone_specs) // 2)
        sel_indices = sorted({0, mid_idx, len(all_milestone_specs) - 1})
        milestone_specs = [all_milestone_specs[i] for i in sel_indices]
    else:
        milestone_specs = list(all_milestone_specs)
    print(f"[Handicap Eval] All probed milestones ({len(all_milestone_specs)}): {[n for n, _ in all_milestone_specs]}", flush=True)
    print(f"[Handicap Eval] Full-rollout milestones ({len(milestone_specs)}): {[n for n, _ in milestone_specs]}", flush=True)

    # Budget accounting from progress.jsonl
    prog_p = arm_dir / "progress.jsonl"
    budget_by_u: dict[str, dict] = {}
    if prog_p.is_file():
        raw_rows = [json.loads(ln) for ln in prog_p.read_text(encoding="utf-8", errors="replace").splitlines() if '"phase": "state_ppo"' in ln]
        by_u_raw = {int(r["update"]): r for r in raw_rows}
        ordered = [by_u_raw[u] for u in sorted(by_u_raw.keys())]
        for idx in range(len(ordered)):
            sub = ordered[: idx + 1]
            u_end = int(sub[-1]["update"])
            budget_by_u[f"u{u_end:06d}"] = {
                "updates": len(sub),
                "end_update": u_end,
                "actor_training_samples": sum(int(r.get("actor_training_samples") or r.get("valid_learner_samples") or 0) for r in sub),
                "actor_choice_samples": sum(int(r.get("actor_choice_samples") or 0) for r in sub),
                "gpu_wall_seconds": round(sum(float(r.get("seconds") or 0.0) for r in sub), 1),
            }

    # 1. Tier-2 Human Benchmarks (Validation 58g, Heldout v1 59g, Blind Holdout v2 64g) + CRN-paired CIs vs committed Phase 4 baselines
    human_ds = crrl_root / "datasets/human_replays_8tick_v1"
    blind_v2_ds = crrl_root / "datasets/human_blind_holdout_v2_8tick"
    ref_doc_dir = crrl_root / "docs/benchmark_results_20261209"

    tier2_results: dict[str, dict] = {}
    for part, ds_p, ref_fn in [
        ("validation", human_ds, "phase4_tier2_validation.json"),
        ("heldout", human_ds, "phase4_tier2_heldout.json"),
        ("blind_holdout_v2", blind_v2_ds, "phase4_tier2_blind_holdout_v2.json"),
    ]:
        if not (ds_p / "dataset.manifest.json").is_file():
            continue
        out_part_p = work_dir / f"{arm_name}_tier2_{part}.json"
        res_part = evaluate_models_tier2(
            milestone_specs,
            dataset_dir=ds_p,
            tpl_dir=tpl_dir,
            n_cutpoints=128,
            k_rollouts=2,
            partition=part,
            out_json=out_part_p,
        )
        # Compute exact CRN-paired match-clustered 95% CIs against all 10 committed Phase 4 models
        vs_phase4_refs: dict[str, dict] = {}
        ref_json_p = ref_doc_dir / ref_fn
        if ref_json_p.is_file():
            ref_data = json.loads(ref_json_p.read_text(encoding="utf-8")).get("models", {})
            for m_nm, m_obj in res_part["models"].items():
                for r_nm, r_obj in ref_data.items():
                    if len(m_obj["hf_plan_scores"]) == len(r_obj.get("hf_plan_scores", [])):
                        vs_phase4_refs[f"{m_nm}_vs_{r_nm}_high_fidelity_cluster"] = _cluster_bootstrap_ci(
                            m_obj["hf_plan_scores"], m_obj["hf_plan_clusters"], r_obj["hf_plan_scores"], seed=20268111
                        )
                    if len(m_obj["all_plan_scores"]) == len(r_obj.get("all_plan_scores", [])):
                        vs_phase4_refs[f"{m_nm}_vs_{r_nm}_all_strata_cluster"] = _cluster_bootstrap_ci(
                            m_obj["all_plan_scores"], m_obj["all_plan_clusters"], r_obj["all_plan_scores"], seed=20268112
                        )
        res_part["paired_vs_phase4_baselines"] = vs_phase4_refs
        out_part_p.write_text(json.dumps(res_part, indent=2) + "\n", encoding="utf-8")
        tier2_results[part] = {
            "models_summary": {
                k: {sk: sv for sk, sv in v.items() if not sk.endswith(("_plan_scores", "_plan_clusters"))}
                for k, v in res_part["models"].items()
            },
            "paired_within_arm": res_part["paired_comparisons_match_clustered"],
            "paired_vs_phase4_baselines": vs_phase4_refs,
        }
        if not args.skip_drive:
            abl.rclone_upload_verified(out_part_p, f"{remote_root}/{out_part_p.name}", manifest_path=manifest_p)

    # 2. FixedPool-4 (1024g), PFSP-6 (384g), and 10-column tactical probe
    eval_view = work_dir / "_eval_env_view"
    eval_view.mkdir(parents=True, exist_ok=True)
    if not (eval_view / "ppo_latest.safetensors").exists():
        os.link(tpl_dir / "ppo_u2396.safetensors", eval_view / "ppo_latest.safetensors")
    if not (eval_view / "opponents").exists():
        os.symlink(tpl_dir / "opponents", eval_view / "opponents")

    pool_and_probes: dict[str, dict] = {}
    for m_nm, act_p in milestone_specs:
        pr = all_milestone_probes.get(m_nm) or abl.raa.run_actor_tactical_probe(act_p)
        sel_f4 = abl.eval_actor_vs_fixed_pool(act_p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.SEL_SEED)
        ho_f4 = abl.eval_actor_vs_fixed_pool(act_p, run_dir=eval_view, n_pairs_per_opp=64, seed=abl.HOLDOUT_SEED)
        ood6 = abl.eval_actor_vs_holdout_pool6(act_p, tpl_dir=tpl_dir, n_pairs_per_opp=32, seed=abl.OOD6_SEED)
        comb = list(sel_f4["all_pair_scores"]) + list(ho_f4["all_pair_scores"])
        u_key = act_p.stem.replace("actor_", "")
        pool_and_probes[m_nm] = {
            "budget": budget_by_u.get(u_key),
            "probe": pr,
            "fixed4_sel_512g": round(float(sel_f4["overall_score_rate"]), 4),
            "fixed4_holdout_512g": round(float(ho_f4["overall_score_rate"]), 4),
            "fixed4_1024g_mean": round(float(sum(comb) / len(comb)), 4),
            "pfsp6_384g": round(float(ood6["overall_score_rate"]), 4),
            "pfsp6_ci95": ood6["overall_ci95"],
            "pfsp6_per_opponent": ood6["per_opponent"],
        }

    # 3. +0 / +1 / +2 Handicap Stress Test against FixedPool-4 (256 games/level, paired with R0_u2080 & R2_HumanRS20)
    stress_ckpts: list[tuple[str, Path]] = [
        ("R0_u2080", tpl_dir / "opponents/opponent_u2080.safetensors"),
    ]
    r2_rs_p = work_dir / "R2_u2080_PPO_HumanRS20/actor_export.safetensors"
    if r2_rs_p.is_file():
        stress_ckpts.append(("R2_u2080_PPO_HumanRS20", r2_rs_p))
    stress_milestones = (
        [milestone_specs[0], milestone_specs[-1]]
        if (not getattr(args, "eval_all_milestones", False) and len(milestone_specs) > 2)
        else list(milestone_specs)
    )
    stress_ckpts.extend(stress_milestones)
    handicap_stress = run_handicap_stress_test(
        run_dir=eval_view,
        checkpoints=stress_ckpts,
        bonuses=(0, 1, 2),
        n_pairs=32,
        seed=20261210,
        device=device,
    )
    # Compute paired deltas vs R0_u2080 and R2_u2080_PPO_HumanRS20 at +0, +1, +2
    stress_paired: dict[str, dict] = {}
    for ref_nm in ("R0_u2080", "R2_u2080_PPO_HumanRS20"):
        if ref_nm not in handicap_stress["models"]:
            continue
        for m_nm, _ in milestone_specs:
            if m_nm not in handicap_stress["models"]:
                continue
            for b_key in ("+0", "+1", "+2"):
                stress_paired[f"{m_nm}_vs_{ref_nm}_{b_key}"] = v20e._paired_bootstrap_delta(
                    handicap_stress["models"][m_nm][b_key]["all_pair_scores"],
                    handicap_stress["models"][ref_nm][b_key]["all_pair_scores"],
                    seed=20269555,
                )

    out_sum_p = work_dir / f"{arm_name}_full_eval.json"
    out_sum_p.write_text(json.dumps({
        "arm_name": arm_name,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "budget_by_update": budget_by_u,
        "all_milestone_probes": all_milestone_probes,
        "pool_and_probes": pool_and_probes,
        "tier2_human_benchmarks": tier2_results,
        "handicap_stress_test": {
            "bonuses": handicap_stress["bonuses"],
            "n_pairs_per_opp": handicap_stress["n_pairs_per_opp"],
            "models": {
                mn: {bk: {sk: sv for sk, sv in bv.items() if sk != "all_pair_scores"} for bk, bv in mv.items()}
                for mn, mv in handicap_stress["models"].items()
            },
            "paired_deltas": stress_paired,
        },
    }, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(out_sum_p, f"{remote_root}/{out_sum_p.name}", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")
    print(f"[Handicap Eval] COMPLETE! Saved {out_sum_p}", flush=True)
    return 0


def run_league_handicap(args: argparse.Namespace) -> int:
    """Track 3 Closed-Loop Convergence: Inject E1, E2, E3 Exploiters into u2080's opponent_pool.json + Handicap Curriculum (32u)."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    arm_name = str(args.arm_name)
    arm_dir = work_dir / arm_name
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else (work_dir / "ppo_u2080_e4_aligned_u2084.safetensors")
    base_u = int(args.base_u)
    delta_u = int(args.target_delta)

    # 1. Pre-initialize arm directory & inject E1, E2, E3 into opponent_pool.json (with safe max_entries bump!)
    abl.prepare_arm_directory(arm_dir, tpl_dir, seed_offset=0, base_ckpt=base_ckpt)
    pool_p = arm_dir / "opponent_pool.json"
    pool_raw = json.loads(pool_p.read_text(encoding="utf-8"))
    existing_ckpts = {Path(e["checkpoint"]).name for e in pool_raw["entries"]}
    next_pid = max((int(e["policy_id"]) for e in pool_raw["entries"]), default=2000000000) + 1001

    injected = []
    exp_specs = [
        ("E1_HumanBC_vs_ArmB_FastCycle", list(E1_FAST_CYCLE_DECKS)),
        ("E2_u2080_vs_ArmB_HeavyAir", list(E2_HEAVY_AIR_DECKS)),
        ("E3_HumanBC_vs_u2080_AllMeta", None),
    ]
    for idx, (exp_arm, spec_decks) in enumerate(exp_specs, start=1):
        exp_local = work_dir / exp_arm / "actor_export.safetensors"
        if not exp_local.is_file():
            _pull_latest_remote_actor(remote_root, exp_arm, exp_local)
        assert exp_local.is_file(), f"Missing Exploiter actor for {exp_arm}: {exp_local}"
        dst_name = f"opponent_exploiter_E{idx}.safetensors"
        dst_opp = arm_dir / "opponents" / dst_name
        if not dst_opp.is_file():
            shutil.copyfile(exp_local, dst_opp)
        if dst_name not in existing_ckpts:
            pool_raw["entries"].append({
                "policy_id": int(next_pid + idx),
                "checkpoint": f"opponents/{dst_name}",
                "generation": int(base_u),
                "games": 0,
                "score_sum": 0.0,
                "deck_id": "default",
                "role": "historical",
                "ema_score": 0.45,
                "last_learner_version": int(base_u),
                "matchup_scores": {},
                "origin": "seed",
                "admitted_update": int(base_u),
                "specialist_decks": spec_decks,
                "is_exploiter": True,
            })
            injected.append(dst_name)
        else:
            for ent in pool_raw["entries"]:
                if Path(ent["checkpoint"]).name == dst_name:
                    ent["role"] = "historical"
                    ent["is_exploiter"] = True
                    ent["specialist_decks"] = spec_decks

    if pool_raw.get("max_entries") is not None:
        pool_raw["max_entries"] = max(int(pool_raw["max_entries"]), len(pool_raw["entries"]) + 8)
    pool_p.write_text(json.dumps(pool_raw, indent=2) + "\n", encoding="utf-8")
    print(f"[Track 3 Deck-Bound League] Injected Exploiters {injected} (role='historical', is_exploiter=True, exploiter_pfsp_mix={args.exploiter_pfsp_mix}, total={len(pool_raw['entries'])})", flush=True)

    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", arm_name,
        "--base-ckpt", str(base_ckpt),
        "--base-u", str(base_u),
        "--target-delta", str(delta_u),
        "--checkpoint-interval", "4",
        "--gae-lambda", "0.995",
        "--critic-warmup-updates", "0",
        "--replay-start-prob", str(float(args.replay_start_prob)),
        "--replay-start-dataset", str(human_rs_ds),
        "--replay-start-counter-prob", "0.60",
        "--replay-start-sparky-prob", "0.0",
        "--replay-start-late-prob", "0.0",
        "--replay-start-live-prob", "0.0",
        "--exploiter-pfsp-mix", str(float(args.exploiter_pfsp_mix)),
    ]
    if float(getattr(args, "rnd_adv_ratio", 0.0) or 0.0) > 0.0:
        cmd.extend([
            "--rnd-adv-ratio", str(float(args.rnd_adv_ratio)),
            "--rnd-gamma", str(float(getattr(args, "rnd_gamma", 0.99))),
            "--rnd-gae-lambda", str(float(getattr(args, "rnd_gae_lambda", 0.95))),
        ])
    if str(args.handicap_probs).strip():
        cmd.extend(["--enemy-handicap-probs", str(args.handicap_probs).strip()])
    if args.a100_vram_mode:
        cmd.extend(["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])
    if args.skip_drive:
        cmd.append("--skip-drive")
    subprocess.run(cmd, cwd=str(crrl_root), check=True)

    _export_and_bg_upload_milestones(
        arm_dir, remote_root, arm_name,
        list(range(base_u + 12, base_u + delta_u + 1, 4)),
        skip_drive=bool(args.skip_drive),
    )
    return 0


def run_rnd_ablation(args: argparse.Namespace) -> int:
    """Single-variable Tactical-Feature RND Exploration Ablation on u2080 + E4 + 20% Human Replay Start (λ=0.995).

    Holds base checkpoint (ppo_u2080_e4_aligned_u2084), opponent pool, 20% Human Replay Start, handicap probs
    (optional, defaults to equal-level unless specified), extrinsic GAE λ=0.995, and E4 Critic 100% identical,
    varying ONLY RND intrinsic advantage std ratio `rho in {0.00, 0.02, 0.05, 0.10}`.
    """
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = crrl_root / "runs/phase4_u2080_20261210"
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    _ensure_u2396_baseline_copied(crrl_root, work_dir)

    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else (work_dir / "ppo_u2080_e4_aligned_u2084.safetensors")
    base_u = int(args.base_u)
    delta_u = int(args.target_delta)
    ratios = [float(x.strip()) for x in str(args.ratios).split(",") if x.strip()]

    for rho in ratios:
        pct_tag = f"{int(round(rho * 100)):02d}pct"
        arm_name = f"{args.arm_prefix}_{pct_tag}"
        arm_dir = work_dir / arm_name
        if not _claim_remote_arm(remote_root, arm_dir, arm_name, skip_drive=bool(args.skip_drive)):
            continue
        cmd = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", arm_name,
            "--base-ckpt", str(base_ckpt),
            "--base-u", str(base_u),
            "--target-delta", str(delta_u),
            "--checkpoint-interval", "4",
            "--gae-lambda", "0.995",
            "--critic-warmup-updates", "0",
            "--replay-start-prob", str(float(args.replay_start_prob)),
            "--replay-start-dataset", str(human_rs_ds),
            "--replay-start-counter-prob", "0.60",
            "--replay-start-sparky-prob", "0.0",
            "--replay-start-late-prob", "0.0",
            "--replay-start-live-prob", "0.0",
            "--rnd-adv-ratio", str(rho),
            "--rnd-gamma", str(float(args.rnd_gamma)),
            "--rnd-gae-lambda", str(float(args.rnd_gae_lambda)),
        ]
        if args.handicap_probs:
            cmd.extend(["--enemy-handicap-probs", str(args.handicap_probs)])
        if args.a100_vram_mode:
            cmd.extend(["--actor-batch-size", "2", "--critic-batch-size", "4", "--frame-microbatch", "1024", "--gradient-checkpointing", "1"])
        if args.skip_drive:
            cmd.append("--skip-drive")
        print(f"[Phase 4 RND Ablation] Launching {arm_name} (rho={rho}, gamma_int={args.rnd_gamma}, delta_u={delta_u})...", flush=True)
        subprocess.run(cmd, cwd=str(crrl_root), check=True)

        arm_dir = work_dir / arm_name
        _export_and_bg_upload_milestones(
            arm_dir, remote_root, arm_name,
            list(range(base_u + 12, base_u + delta_u + 1, 4)),
            skip_drive=bool(args.skip_drive),
        )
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

    # Pull any remote-trained exploiter or HC1 actors from Drive if missing locally
    for exp_arm in (
        "E1_HumanBC_vs_ArmB_FastCycle",
        "E2_u2080_vs_ArmB_HeavyAir",
        "E3_HumanBC_vs_u2080_AllMeta",
        "HC1_u2080_20RS_40Eq_35P1_05P2",
    ):
        _pull_latest_remote_actor(remote_root, exp_arm, work_dir / exp_arm / "actor_export.safetensors")

    u2396_act = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    if not u2396_act.is_file():
        u2396_act = abl.export_actor_only(tpl_dir / "ppo_u2396.safetensors", work_dir / "actor_u2396.safetensors")

    arm_b_act = crrl_root / "runs/exp_lambda_20261210/arm_B_lam0995_s1/actor_export.safetensors"
    if not arm_b_act.is_file():
        arm_b_act = work_dir / "_target_arm_B_u2428.safetensors"

    targets = [
        ("Human_BC", tpl_dir / "opponents/opponent_000000.safetensors"),
        ("R0_u2080", tpl_dir / "opponents/opponent_u2080.safetensors"),
        ("u2396", u2396_act),
        ("Arm_B_lam0995_32u", arm_b_act),
        ("RS_C_Human20_32u", work_dir / "RS_C_Human20_32u/actor_export.safetensors"),
        ("R1_u2080_PPO_lam0995", work_dir / "R1_u2080_PPO_lam0995/actor_export.safetensors"),
        ("R2_u2080_PPO_HumanRS20", work_dir / "R2_u2080_PPO_HumanRS20/actor_export.safetensors"),
        ("R2_u2080_PPO_HumanBC", work_dir / "R2_u2080_PPO_HumanBC/actor_export.safetensors"),
        ("HC1_u2080_Handicap", work_dir / "HC1_u2080_20RS_40Eq_35P1_05P2/actor_export.safetensors"),
        ("LEAGUE_u2080_Exploiters_12u", work_dir / "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002096.safetensors"),
        ("LEAGUE_u2080_Exploiters_32u", work_dir / "LEAGUE_u2080_Exploiters_RS20_32u/actor_u002116.safetensors"),
        ("LEAGUE_DB_u2080_Exploiters_12u", work_dir / "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002096.safetensors"),
        ("LEAGUE_DB_u2080_Exploiters_32u", work_dir / "LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002116.safetensors"),
    ]
    only_set = {s.strip() for s in str(getattr(args, "only_targets", "")).split(",") if s.strip()}
    indexed_targets = [
        (ti, n, p) for ti, (n, p) in enumerate(targets)
        if p.is_file() and (not only_set or n in only_set)
    ]

    # Include initialization baselines (Human_BC_FastCycle_Init, R0_u2080_HeavyAir_Init) so paired Exploitation Gain is exact!
    exploiters = [
        ("Init_HumanBC_FastCycle", tpl_dir / "opponents/opponent_000000.safetensors", e1_decks, e1_forms),
        ("E1_HumanBC_vs_ArmB_FastCycle", work_dir / "E1_HumanBC_vs_ArmB_FastCycle/actor_export.safetensors", e1_decks, e1_forms),
        ("Init_u2080_HeavyAir", tpl_dir / "opponents/opponent_u2080.safetensors", e2_decks, e2_forms),
        ("E2_u2080_vs_ArmB_HeavyAir", work_dir / "E2_u2080_vs_ArmB_HeavyAir/actor_export.safetensors", e2_decks, e2_forms),
        ("Init_HumanBC_AllMeta", tpl_dir / "opponents/opponent_000000.safetensors", all_decks, all_forms),
        ("E3_HumanBC_vs_u2080_AllMeta", work_dir / "E3_HumanBC_vs_u2080_AllMeta/actor_export.safetensors", all_decks, all_forms),
    ]
    exploiters = [(n, p, fd, ff) for n, p, fd, ff in exploiters if p.is_file()]

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    sample_ck = load_checkpoint(indexed_targets[0][2], map_location="cpu", mmap=True)
    sample_m = state_model_from_checkpoint(sample_ck, device=device).eval()
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(sample_m.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    del sample_ck, sample_m

    matrix: dict[str, Any] = {}
    pair_cache: dict[tuple[str, str, str], list[float]] = {}
    n_pairs = int(args.n_pairs)
    for ei, (ename, ep, f_decks, f_forms) in enumerate(exploiters):
        eck = load_checkpoint(ep, map_location="cpu", mmap=True)
        emod = state_model_from_checkpoint(eck, device=device).eval()
        del eck
        matrix[ename] = {"full_meta_151decks": {}, "focal_archetype_decks": {}}
        # Pair CRN seeds between Init_* and E* so paired Exploitation Gain CI95 is variance-reduced!
        seed_grp = ei // 2
        for ti, tname, tp in indexed_targets:
            tck = load_checkpoint(tp, map_location="cpu", mmap=True)
            tmod = state_model_from_checkpoint(tck, device=device).eval()
            del tck
            r_meta = eval_vs_opponent(
                emod, tmod, adapter, all_decks, all_forms,
                n_pairs=n_pairs, seed=20267700 + seed_grp * 101 + ti * 13, device=device, threads=16,
            )
            pair_cache[(ename, tname, "meta")] = list(r_meta["pair_scores"])
            matrix[ename]["full_meta_151decks"][tname] = {k: v for k, v in r_meta.items() if k != "pair_scores"}
            if len(f_decks) < len(all_decks):
                r_foc = eval_vs_opponent(
                    emod, tmod, adapter, f_decks, f_forms,
                    n_pairs=n_pairs, seed=20268800 + seed_grp * 101 + ti * 13, device=device, threads=16,
                )
                pair_cache[(ename, tname, "focal")] = list(r_foc["pair_scores"])
                matrix[ename]["focal_archetype_decks"][tname] = {k: v for k, v in r_foc.items() if k != "pair_scores"}
            del tmod
            torch.cuda.empty_cache()
        del emod
        torch.cuda.empty_cache()

    paired_gains: dict[str, dict] = {}
    for exp_nm, init_nm, mode in [
        ("E1_HumanBC_vs_ArmB_FastCycle", "Init_HumanBC_FastCycle", "focal"),
        ("E1_HumanBC_vs_ArmB_FastCycle", "Init_HumanBC_FastCycle", "meta"),
        ("E2_u2080_vs_ArmB_HeavyAir", "Init_u2080_HeavyAir", "focal"),
        ("E2_u2080_vs_ArmB_HeavyAir", "Init_u2080_HeavyAir", "meta"),
        ("E3_HumanBC_vs_u2080_AllMeta", "Init_HumanBC_AllMeta", "meta"),
    ]:
        for _, tname, _ in indexed_targets:
            if (exp_nm, tname, mode) in pair_cache and (init_nm, tname, mode) in pair_cache:
                paired_gains[f"{exp_nm}_minus_{init_nm}_vs_{tname}_{mode}"] = v20e._paired_bootstrap_delta(
                    pair_cache[(exp_nm, tname, mode)],
                    pair_cache[(init_nm, tname, mode)],
                    seed=20269555,
                )

    out_fn = str(getattr(args, "out_name", "phase4_exploiter_payoff_matrix.json")).strip() or "phase4_exploiter_payoff_matrix.json"
    out_p = work_dir / out_fn
    out_p.write_text(json.dumps({
        "n_pairs_per_cell": n_pairs,
        "games_per_cell": 2 * n_pairs,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "payoff_matrix": matrix,
        "paired_exploitation_gains_vs_init": paired_gains,
    }, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(out_p, f"{remote_root}/{out_fn}", manifest_path=manifest_p)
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
    p_exp.add_argument("--target-delta", type=int, default=24)
    p_exp.add_argument("--e1-delta", type=int, default=28)
    p_exp.add_argument("--e2-delta", type=int, default=24)
    p_exp.add_argument("--e3-delta", type=int, default=24)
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

    p_ehc = sub.add_parser("eval-handicap-arm")
    p_ehc.add_argument("--arm-name", type=str, default="HC1_u2080_20RS_40Eq_35P1_05P2")
    p_ehc.add_argument("--eval-all-milestones", action="store_true")
    p_ehc.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_ehc.add_argument("--skip-drive", action="store_true")

    p_lhc = sub.add_parser("run-league-handicap")
    p_lhc.add_argument("--arm-name", type=str, default="LHC1_u2080_Exploiters_Handicap_32u")
    p_lhc.add_argument("--base-ckpt", type=str, default="")
    p_lhc.add_argument("--base-u", type=int, default=2084)
    p_lhc.add_argument("--target-delta", type=int, default=32)
    p_lhc.add_argument("--replay-start-prob", type=float, default=0.20)
    p_lhc.add_argument("--handicap-probs", type=str, default="0.5000,0.4375,0.0625")
    p_lhc.add_argument("--exploiter-pfsp-mix", type=float, default=0.35)
    p_lhc.add_argument("--rnd-adv-ratio", type=float, default=0.0)
    p_lhc.add_argument("--rnd-gamma", type=float, default=0.99)
    p_lhc.add_argument("--rnd-gae-lambda", type=float, default=0.95)
    p_lhc.add_argument("--a100-vram-mode", action="store_true")
    p_lhc.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_lhc.add_argument("--skip-drive", action="store_true")

    p_rnd = sub.add_parser("run-rnd-ablation")
    p_rnd.add_argument("--arm-prefix", type=str, default="RND_u2080_RS20")
    p_rnd.add_argument("--ratios", type=str, default="0.02,0.05,0.10")
    p_rnd.add_argument("--base-ckpt", type=str, default="")
    p_rnd.add_argument("--base-u", type=int, default=2084)
    p_rnd.add_argument("--target-delta", type=int, default=32)
    p_rnd.add_argument("--replay-start-prob", type=float, default=0.20)
    p_rnd.add_argument("--handicap-probs", type=str, default="")
    p_rnd.add_argument("--rnd-gamma", type=float, default=0.99)
    p_rnd.add_argument("--rnd-gae-lambda", type=float, default=0.95)
    p_rnd.add_argument("--a100-vram-mode", action="store_true")
    p_rnd.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_rnd.add_argument("--skip-drive", action="store_true")

    p_pm = sub.add_parser("eval-payoff-matrix")
    p_pm.add_argument("--n-pairs", type=int, default=64)
    p_pm.add_argument("--only-targets", type=str, default="")
    p_pm.add_argument("--out-name", type=str, default="phase4_exploiter_payoff_matrix.json")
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
    if args.cmd == "eval-handicap-arm":
        return eval_handicap_arm(args)
    if args.cmd == "run-league-handicap":
        return run_league_handicap(args)
    if args.cmd == "run-rnd-ablation":
        return run_rnd_ablation(args)
    if args.cmd == "eval-payoff-matrix":
        return eval_exploiter_payoff_matrix(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
