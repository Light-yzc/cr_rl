#!/usr/bin/env python3
"""Controlled Single-Variable Online PPO Ablation Runner & Paired Evaluator (Starting from u=2396).

Strictly enforces all autonomous research & engineering safeguards:
  1. Isolated workspace (`/content/crrl_training/runs/exp_lambda_20261210/<arm_name>`) — NEVER touches production!
  2. Exact single-variable inheritance from `seed_u2396_readonly/ppo_u2396.safetensors` (`training_args` copied verbatim,
     varying ONLY `gae_lambda` in Phase 1; supports exact RNG restoration for Seed-1 pairing and clean RNG re-seeding
     for Seed-2+ replication when `--seed-offset != 0`).
  3. Continuous single-process execution with `checkpoint_interval=8` (preserving in-RAM 512 continuing episodes and
     Critic replay buffer without reset artifacts) + resumable recovery from `ppo_latest.safetensors` if interrupted.
  4. Cryptographic Drive persistence (`rclone copyto` + `rclone lsjson --hash` server-side `Size + MD5` verification +
     local `SHA256` recorded in `drive_manifest.json`).
  5. Strict Train / Validation / Holdout-Test separation:
       - Selection / Ablation comparison uses `FixedPool-4 (512g, seed=20261209)` + `Bench_V2 Val_MC (val_mc.pt)`.
       - Holdout verification (`--eval-holdout`) uses disjoint `FixedPool-4 (512g, seed=20269901)` +
         `HoldoutPool-6 (384g across 6 unseen historical models, seed=20268801)` + `Bench_V2 Test_MC (test_mc.pt)`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("CRRL_ALLOW_TF32", "0")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
os.environ.setdefault("CRRL_COMPILE_TEMPORAL_FFN", "0")
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path("/content/crrl_training")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, load_checkpoint_header, save_safetensors_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.state_policy import state_model_from_checkpoint
from eval_fixed_opponent_pool import DECISION_TICKS, eval_actor_vs_fixed_pool, eval_vs_opponent
import run_actor_anticollapse_ablation as raa
import run_v20_block_eval as v20e

DEFAULT_TPL = ROOT / "runs/seed_u2396_readonly"
DEFAULT_WORK_ROOT = ROOT / "runs/exp_lambda_20261210"
DEFAULT_REMOTE_ROOT = "gdrive:cr_rl_ppo/experiments/exp_lambda_20261210"
BENCH_DIR = ROOT / "benchmarks/bench_v2"

SEL_SEED = 20261209
HOLDOUT_SEED = 20269901
OOD6_SEED = 20268801


def compute_file_hashes(path: Path) -> dict[str, Any]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    sz = 0
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            sz += len(buf)
            md5.update(buf)
            sha256.update(buf)
    return {"size": sz, "md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def rclone_upload_verified(local_path: Path, remote_path: str, *, manifest_path: Path | None = None, timeout: int = 2400) -> dict[str, Any]:
    if not local_path.is_file():
        raise FileNotFoundError(f"Cannot upload missing file: {local_path}")
    info = compute_file_hashes(local_path)
    cmd_cp = [
        "rclone", "copyto", str(local_path), remote_path,
        "--drive-chunk-size", "256M", "--retries", "8", "--retries-sleep", "8s", "--low-level-retries", "10",
    ]
    last_err = ""
    for attempt in range(3):
        try:
            res = subprocess.run(cmd_cp, capture_output=True, text=True, timeout=max(300, timeout))
            if res.returncode == 0:
                break
            last_err = res.stderr[-400:]
        except subprocess.TimeoutExpired as exc:
            last_err = f"copyto timeout: {exc}"
        time.sleep(8 * (attempt + 1))
    else:
        raise RuntimeError(f"rclone copyto failed ({local_path} -> {remote_path}): {last_err}")

    cmd_ls = ["rclone", "lsjson", "--hash", "--retries", "6", "--retries-sleep", "5s", remote_path]
    ls_res = None
    for attempt in range(3):
        try:
            r_try = subprocess.run(cmd_ls, capture_output=True, text=True, timeout=240)
            if r_try.returncode == 0 and r_try.stdout.strip():
                ls_res = r_try
                break
            last_err = r_try.stderr[-400:]
        except subprocess.TimeoutExpired as exc:
            last_err = f"lsjson timeout: {exc}"
        time.sleep(6 * (attempt + 1))
    if ls_res is None:
        raise RuntimeError(f"rclone lsjson verification failed ({remote_path}): {last_err}")
    items = json.loads(ls_res.stdout)
    if not items:
        raise RuntimeError(f"Remote file missing after upload: {remote_path}")
    rem = items[0]
    rem_size = int(rem.get("Size", -1))
    rem_md5 = str((rem.get("Hashes") or {}).get("md5", "")).lower()
    if rem_size != info["size"]:
        raise RuntimeError(f"Remote size mismatch for {remote_path}: remote={rem_size} != local={info['size']}")
    if rem_md5 and rem_md5 != info["md5"].lower():
        raise RuntimeError(f"Remote MD5 mismatch for {remote_path}: remote={rem_md5} != local={info['md5']}")

    rec = {
        "local_name": local_path.name,
        "remote_path": remote_path,
        "size": info["size"],
        "md5": info["md5"],
        "sha256": info["sha256"],
        "remote_md5": rem_md5,
        "verified": True,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        cur = {}
        if manifest_path.is_file():
            try:
                cur = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
        cur[remote_path] = rec
        manifest_path.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return rec


def export_actor_only(ppo_ckpt_path: Path, out_actor_path: Path) -> Path:
    if out_actor_path.is_file():
        return out_actor_path
    ck = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    actor_weights = ck.get("actor") or ck.get("model")
    payload = {
        "format": ck.get("format", "cr_rl_safetensors_v1"),
        "model_architecture_version": ck.get("model_architecture_version"),
        "decision_ticks": ck.get("decision_ticks", 8),
        "config": ck["config"],
        "temporal_config": ck.get("temporal_config"),
        "learned_placement_definition": ck.get("learned_placement_definition"),
        "model": actor_weights,
        "actor": actor_weights,
        "updates": int(ck.get("updates", 0)),
    }
    out_actor_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_checkpoint(payload, out_actor_path)
    del ck, payload
    gc.collect()
    return out_actor_path


def eval_actor_vs_holdout_pool6(
    actor_ckpt_path: Path,
    *,
    tpl_dir: Path,
    n_pairs_per_opp: int = 32,
    seed: int = OOD6_SEED,
    threads: int = 16,
) -> dict[str, Any]:
    """Evaluate against 6 distinct historical/champion opponents disjoint from FixedPool-4."""
    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ppo_ckpt = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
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
        ("v3_u21", tpl_dir / "opponents/opponent_v3_u000021.safetensors"),
        ("v7f_u100", tpl_dir / "opponents/opponent_v7f_u000100.safetensors"),
        ("v7g_u100", tpl_dir / "opponents/opponent_v7g_u000100.safetensors"),
        ("v7h_u100", tpl_dir / "opponents/opponent_v7h_u000100.safetensors"),
        ("u2140", tpl_dir / "opponents/opponent_u2140.safetensors"),
        ("hist_2753", tpl_dir / "opponents/opponent_1073742753.safetensors"),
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
        per_opp[name] = {k: v for k, v in res.items() if k != "pair_scores"}
        del opp
        torch.cuda.empty_cache()

    arr_p = np.asarray(all_pairs, dtype=np.float64)
    b_rng = np.random.default_rng(seed + 7777)
    b_m = np.mean(arr_p[b_rng.integers(0, len(arr_p), size=(2000, len(arr_p)))], axis=1)
    lo, hi = np.percentile(b_m, [2.5, 97.5])
    del actor
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "actor_ckpt": str(actor_ckpt_path),
        "total_games": int(2 * len(arr_p)),
        "overall_score_rate": round(float(np.mean(arr_p)), 4),
        "overall_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "per_opponent": per_opp,
        "all_pair_scores": [round(float(x), 4) for x in all_pairs],
        "seconds": round(time.perf_counter() - t0, 1),
    }


def ensure_u2396_baseline(tpl_dir: Path, work_root: Path, remote_root: str, *, include_holdout: bool = False) -> dict[str, Any]:
    work_root.mkdir(parents=True, exist_ok=True)
    base_json = work_root / "u2396_baseline_eval.json"
    manifest_p = work_root / "drive_manifest.json"
    data: dict[str, Any] = {}
    if base_json.is_file():
        data = json.loads(base_json.read_text(encoding="utf-8"))

    u2396_ppo = tpl_dir / "ppo_u2396.safetensors"
    u2396_actor = work_root / "actor_u2396.safetensors"
    export_actor_only(u2396_ppo, u2396_actor)

    # Create a temporary eval run_dir view with ppo_latest + opponents symlinked/linked
    eval_view = work_root / "_eval_env_view"
    eval_view.mkdir(parents=True, exist_ok=True)
    if not (eval_view / "ppo_latest.safetensors").exists():
        os.link(u2396_ppo, eval_view / "ppo_latest.safetensors")
    if not (eval_view / "opponents").exists():
        os.symlink(tpl_dir / "opponents", eval_view / "opponents")

    changed = False
    if "probe" not in data:
        print("[baseline u=2396] Running 10-col tactical probe...", flush=True)
        data["probe"] = raa.run_actor_tactical_probe(u2396_actor)
        changed = True
    if "sel_fixed4_512g" not in data:
        print("[baseline u=2396] Running Selection FixedPool-4 (512g, seed=20261209)...", flush=True)
        data["sel_fixed4_512g"] = eval_actor_vs_fixed_pool(u2396_actor, run_dir=eval_view, n_pairs_per_opp=64, seed=SEL_SEED)
        changed = True
    if "val_mc" not in data and (BENCH_DIR / "val_mc.pt").is_file():
        print("[baseline u=2396] Running Bench_V2 Val_MC...", flush=True)
        data["val_mc"] = v20e.run_frozen_test_mc_audit(u2396_ppo, BENCH_DIR / "val_mc.pt")
        changed = True

    if include_holdout:
        if "holdout_fixed4_512g" not in data:
            print("[baseline u=2396] Running Independent Holdout FixedPool-4 (512g, seed=20269901)...", flush=True)
            data["holdout_fixed4_512g"] = eval_actor_vs_fixed_pool(u2396_actor, run_dir=eval_view, n_pairs_per_opp=64, seed=HOLDOUT_SEED)
            changed = True
        if "holdout_ood6_384g" not in data:
            print("[baseline u=2396] Running Independent OOD HoldoutPool-6 (384g, seed=20268801)...", flush=True)
            data["holdout_ood6_384g"] = eval_actor_vs_holdout_pool6(u2396_actor, tpl_dir=tpl_dir, n_pairs_per_opp=32, seed=OOD6_SEED)
            changed = True
        if "test_mc" not in data and (BENCH_DIR / "test_mc.pt").is_file():
            print("[baseline u=2396] Running Bench_V2 Test_MC...", flush=True)
            data["test_mc"] = v20e.run_frozen_test_mc_audit(u2396_ppo, BENCH_DIR / "test_mc.pt")
            changed = True

    if changed:
        data["u2396_hashes"] = compute_file_hashes(u2396_ppo)
        base_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        rclone_upload_verified(base_json, f"{remote_root}/u2396_baseline_eval.json", manifest_path=manifest_p)
    return data


def prepare_arm_directory(arm_dir: Path, tpl_dir: Path, *, seed_offset: int, base_ckpt: Path | None = None) -> Path:
    arm_dir.mkdir(parents=True, exist_ok=True)
    opp_dst = arm_dir / "opponents"
    opp_dst.mkdir(parents=True, exist_ok=True)
    for src_p in (tpl_dir / "opponents").glob("*.safetensors"):
        dst_p = opp_dst / src_p.name
        if not dst_p.exists():
            os.link(src_p, dst_p)

    pool_dst = arm_dir / "opponent_pool.json"
    if not pool_dst.is_file():
        shutil.copyfile(tpl_dir / "opponent_pool_clean.json", pool_dst)

    src_ckpt = Path(base_ckpt) if base_ckpt is not None else (tpl_dir / "ppo_u2396.safetensors")
    arm_ckpt = arm_dir / "ppo_latest.safetensors"
    if not arm_ckpt.is_file():
        if int(seed_offset) == 0:
            shutil.copyfile(src_ckpt, arm_ckpt)
        else:
            # Replication seed: strip saved RNG states on initial copy so PersistentStateSelfplay seeds freshly from args.seed!
            ck = load_checkpoint(src_ckpt, map_location="cpu")
            for rng_k in ("numpy_rng_state", "torch_rng_state", "cuda_rng_state"):
                ck.pop(rng_k, None)
            save_safetensors_checkpoint(ck, arm_ckpt)
            del ck
            gc.collect()
    return arm_ckpt


def parse_progress_rows(progress_path: Path) -> list[dict[str, Any]]:
    rows = []
    if not progress_path.is_file():
        return rows
    for ln in progress_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"phase": "state_ppo"' not in ln:
            continue
        try:
            d = json.loads(ln)
            m = d.get("metrics") or {}
            ph = m.get("phase_ev_mc") or {}
            twr = d.get("training_win_rates") or {}
            cbp = d.get("critic_banking_probe") or {}
            rnd = d.get("tactical_rnd") or {}
            rows.append({
                "u": int(d.get("update", 0)),
                "sec": round(float(d.get("seconds", 0.0) or 0.0), 2),
                "actor_steps": int(d.get("optimizer_steps", 0) or 0),
                "critic_steps": int(d.get("critic_optimizer_steps", 0) or 0),
                "rejected_groups": int(d.get("rejected_groups", 0) or 0),
                "ev_mc": round(float(m.get("ev_mc", 0.0) or 0.0), 4),
                "early_ev": round(float(ph.get("early_0_60s", 0.0) or 0.0), 4),
                "mid_ev": round(float(ph.get("mid_60_120s", 0.0) or 0.0), 4),
                "late_ev": round(float(ph.get("late_120s_plus", 0.0) or 0.0), 4),
                "pearson_r": round(float(m.get("mc_corr", 0.0) or 0.0), 4),
                "spearman_rho": round(float(m.get("mc_spearman", 0.0) or 0.0), 4),
                "slope": round(float(m.get("mc_calib_slope", 0.0) or 0.0), 4),
                "bias": round(float(m.get("mc_bias", 0.0) or 0.0), 4),
                "mc_mae": round(float(m.get("mc_mae", 0.0) or 0.0), 4),
                "td_err_rms": round(float(m.get("td_err_rms", 0.0) or 0.0), 4),
                "adv_std": round(float(m.get("advantage_std", 0.0) or 0.0), 4),
                "play_raw_adv_std": round(float(m.get("play_raw_adv_std", 0.0) or 0.0), 4),
                "wait_raw_adv_std": round(float(m.get("wait_raw_adv_std", 0.0) or 0.0), 4),
                "play_norm_adv_mean": round(float(m.get("play_norm_adv_mean", 0.0) or 0.0), 4),
                "wait_norm_adv_mean": round(float(m.get("wait_norm_adv_mean", 0.0) or 0.0), 4),
                "play_frac": round(float(m.get("play_frac", 0.0) or 0.0), 4),
                "play_adv_mc_sign_agree": round(float(m.get("play_adv_mc_sign_agree", 0.0) or 0.0), 4),
                "clip_fraction": round(float(m.get("clip_fraction", 0.0) or 0.0), 5),
                "card_kl": round(float(m.get("card_kl", 0.0) or 0.0), 6),
                "tile_kl": round(float(m.get("tile_kl", 0.0) or 0.0), 6),
                "approx_kl": round(float(m.get("approx_kl", 0.0) or 0.0), 6),
                "anchor_kl": round(float(m.get("anchor_kl", 0.0) or 0.0), 5),
                "anchor_card_kl": round(float(m.get("anchor_card_kl", 0.0) or 0.0), 5),
                "card_ent": round(float(m.get("card_entropy", 0.0) or 0.0), 4),
                "tile_ent": round(float(m.get("tile_entropy", 0.0) or 0.0), 4),
                "actor_grad_norm": round(float(m.get("actor_grad_norm", 0.0) or 0.0), 4),
                "value_loss": round(float(m.get("value_loss", 0.0) or 0.0), 5),
                "hist_ema_wr": round(float(twr.get("historical_pool_mean_ema_win_rate") or 0.0), 4),
                "anc_wr": round(float(twr.get("anchor_win_rate") or 0.0), 4),
                "pump_minus_4e": round(float(cbp.get("pump_minus_4e", 0.0) or 0.0), 4) if cbp else None,
                "push_minus_6e": round(float(cbp.get("push_minus_6e", 0.0) or 0.0), 4) if cbp else None,
                **({
                    "rnd_ratio": m.get("rnd_adv_ratio_achieved"),
                    "rnd_err": rnd.get("rnd_raw_err_mean"),
                    "rnd_pump_err": rnd.get("rnd_pump_board_err"),
                    "rnd_rage_err": rnd.get("rnd_rage_board_err"),
                    "rnd_val_ev": rnd.get("rnd_val_ev"),
                } if rnd.get("rnd_active") else {}),
            })
        except Exception:
            pass
    # Deduplicate by update number keeping latest
    by_u = {r["u"]: r for r in rows}
    return [by_u[k] for k in sorted(by_u.keys())]


def run_arm(args: argparse.Namespace) -> dict[str, Any]:
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    tpl_dir = Path(args.tpl_dir)
    work_root = Path(args.work_root)
    remote_root = str(args.remote_root).rstrip("/")
    arm_name = str(args.arm_name)
    arm_dir = work_root / arm_name
    remote_arm = f"{remote_root}/{arm_name}"
    manifest_p = arm_dir / "drive_manifest.json"

    t_start = time.perf_counter()
    base_ckpt_arg = Path(args.base_ckpt) if getattr(args, "base_ckpt", None) else None
    arm_ckpt = prepare_arm_directory(arm_dir, tpl_dir, seed_offset=int(args.seed_offset), base_ckpt=base_ckpt_arg)

    hdr = load_checkpoint(arm_ckpt, map_location="cpu")
    cur_u = int(hdr.get("updates", 2396))
    if getattr(args, "base_u", None) is not None:
        base_u = int(args.base_u)
    elif base_ckpt_arg is not None:
        base_u = int(load_checkpoint_header(base_ckpt_arg).get("updates", cur_u))
    else:
        base_u = 2396
    target_u = base_u + int(args.target_delta)
    rem_u = max(0, target_u - cur_u)

    saved = copy.deepcopy(hdr.get("training_args") or {})
    del hdr

    bc_anchor_p = Path(args.bc_anchor_override) if getattr(args, "bc_anchor_override", None) else (tpl_dir / "opponents/opponent_000000.safetensors")
    if getattr(args, "kl_anchor_override", None):
        kl_anchor_p = Path(args.kl_anchor_override)
    else:
        orig_kl = str(saved.get("kl_anchor") or "")
        if "magnet_anchor" in orig_kl and (tpl_dir / "magnet_anchor.safetensors").is_file():
            kl_anchor_p = tpl_dir / "magnet_anchor.safetensors"
        else:
            kl_anchor_p = tpl_dir / "opponents/opponent_000000.safetensors"

    base_seed = int(saved.get("seed", 22542698)) + int(args.seed_offset)
    ckpt_int = max(1, int(args.checkpoint_interval))

    saved.update(
        out=str(arm_dir),
        resume=str(arm_ckpt),
        backup_dir=None,
        async_publication=False,
        async_checkpoint=False,
        bc_anchor=str(bc_anchor_p),
        kl_anchor=str(kl_anchor_p),
        updates=int(rem_u),
        seed=int(base_seed),
        env_threads=min(48, len(os.sched_getaffinity(0))),
        torch_threads=16,
        torch_interop_threads=4,
        decks=str(ROOT / "configs/decks_curated_100.yaml"),
        expand_decks=str(ROOT / "configs/decks_expansion_full_meta.yaml"),
        allow_backend_migration=True,
        continuous_pool_admission=False,
        checkpoint_first_update=False,
        checkpoint_interval=ckpt_int,
        publication_interval=ckpt_int,
        keep_checkpoints=16,
        keep_periodic_checkpoints=16,
        validation_interval=0,
        progress_jsonl=str(arm_dir / "progress.jsonl"),
        tensorboard_dir=None,
        wandb=False,
        # Controlled variable(s):
        gae_lambda=float(args.gae_lambda),
    )
    if args.critic_gae_lambda is not None:
        saved["critic_gae_lambda"] = float(args.critic_gae_lambda)
    if args.critic_lr is not None:
        saved["critic_learning_rate"] = float(args.critic_lr)
        saved["resume_critic_learning_rate"] = float(args.critic_lr)
    if getattr(args, "actor_lr", None) is not None:
        lr_val = float(args.actor_lr)
        saved["learning_rate"] = lr_val
        saved["resume_actor_learning_rate"] = lr_val
        saved["adaptive_actor_lr"] = True
        saved["adaptive_actor_lr_min"] = lr_val
        saved["adaptive_actor_lr_max"] = lr_val
        saved["override_adaptive_actor_lr"] = True
    if getattr(args, "replay_start_prob", None) is not None:
        saved["replay_start_prob"] = float(args.replay_start_prob)
    if getattr(args, "replay_start_dataset", None) is not None:
        saved["replay_start_dataset"] = str(args.replay_start_dataset)
    if getattr(args, "replay_start_late_prob", None) is not None:
        saved["replay_start_late_prob"] = float(args.replay_start_late_prob)
    if getattr(args, "replay_start_live_prob", None) is not None:
        saved["replay_start_live_prob"] = float(args.replay_start_live_prob)
    if getattr(args, "replay_start_sparky_prob", None) is not None:
        saved["replay_start_sparky_prob"] = float(args.replay_start_sparky_prob)
    if getattr(args, "replay_start_counter_prob", None) is not None:
        saved["replay_start_counter_prob"] = float(args.replay_start_counter_prob)
    if getattr(args, "replay_start_min_steps", None) is not None:
        saved["replay_start_min_steps"] = int(args.replay_start_min_steps)
    # Migrate legacy tick-unit (6, 12) bug (which executed as 2.4-4.8s in 8-tick decision steps!) to (1, 2) = 400-800ms
    if getattr(args, "action_delay_min", None) is not None:
        saved["action_delay_min"] = int(args.action_delay_min)
    elif int(saved.get("action_delay_min") or 0) == 6 and int(saved.get("action_delay_max") or 0) == 12:
        saved["action_delay_min"] = 1
    if getattr(args, "action_delay_max", None) is not None:
        saved["action_delay_max"] = int(args.action_delay_max)
    elif int(saved.get("action_delay_max") or 0) == 12 and int(saved.get("action_delay_min") or 0) in (1, 6):
        saved["action_delay_max"] = 2

    # Optional Phase 3 Auxiliary Expert BC / AWBC single-variable flags (default untouched)
    has_aux_bc = bool(getattr(args, "expert_bc_dataset", None) or getattr(args, "awbc_sessions", None))
    if has_aux_bc:
        saved["ppo_only"] = False
    if getattr(args, "expert_bc_dataset", None) is not None:
        saved["expert_bc_dataset"] = str(args.expert_bc_dataset)
        saved["expert_bc_plan_b"] = bool(getattr(args, "expert_bc_plan_b", False))
        saved["expert_bc_experimental"] = True
        saved["reset_expert_bc_state"] = True
        if getattr(args, "expert_bc_interval", None) is not None:
            saved["expert_bc_interval"] = int(args.expert_bc_interval)
        if getattr(args, "expert_bc_offset", None) is not None:
            saved["expert_bc_offset"] = int(args.expert_bc_offset)
        if getattr(args, "expert_bc_sequences", None) is not None:
            saved["expert_bc_sequences"] = int(args.expert_bc_sequences)
        if getattr(args, "expert_bc_lr", None) is not None:
            saved["expert_bc_learning_rate"] = float(args.expert_bc_lr)
        if getattr(args, "expert_bc_max_kl", None) is not None:
            saved["expert_bc_max_kl"] = float(args.expert_bc_max_kl)
    else:
        saved["expert_bc_dataset"] = None
        saved["expert_bc_plan_b"] = False

    if getattr(args, "awbc_sessions", None) is not None:
        saved["awbc_sessions"] = str(args.awbc_sessions)
        saved["reset_awbc_buffer_state"] = True
        if getattr(args, "awbc_interval", None) is not None:
            saved["awbc_interval"] = int(args.awbc_interval)
        if getattr(args, "awbc_offset", None) is not None:
            saved["awbc_offset"] = int(args.awbc_offset)
        if getattr(args, "awbc_min_new_games", None) is not None:
            saved["awbc_min_new_games"] = int(args.awbc_min_new_games)
        if getattr(args, "awbc_batch_games", None) is not None:
            saved["awbc_batch_games"] = int(args.awbc_batch_games)
        if getattr(args, "awbc_max_reuse", None) is not None:
            saved["awbc_max_reuse"] = int(args.awbc_max_reuse)
        if getattr(args, "awbc_epochs", None) is not None:
            saved["awbc_epochs"] = int(args.awbc_epochs)
        if getattr(args, "awbc_value_epochs", None) is not None:
            saved["awbc_value_epochs"] = int(args.awbc_value_epochs)
        if getattr(args, "awbc_lr", None) is not None:
            saved["awbc_learning_rate"] = float(args.awbc_lr)
        if getattr(args, "awbc_max_kl", None) is not None:
            saved["awbc_max_kl"] = float(args.awbc_max_kl)
    else:
        saved["awbc_sessions"] = None

    if getattr(args, "allow_joint_aux_bc", False):
        saved["allow_joint_aux_bc"] = True
    if getattr(args, "critic_warmup_delta", None) is not None:
        saved["critic_warmup_updates"] = int(base_u) + max(0, int(args.critic_warmup_delta))
        saved["critic_warmup_games"] = 0
    elif getattr(args, "critic_warmup_updates", None) is not None:
        saved["critic_warmup_updates"] = int(args.critic_warmup_updates)
        saved["critic_warmup_games"] = 0
    if getattr(args, "actor_head_lr_scale", None) is not None:
        saved["actor_head_lr_scale"] = float(args.actor_head_lr_scale)
    if getattr(args, "actor_bridge_lr_scale", None) is not None:
        saved["actor_bridge_lr_scale"] = float(args.actor_bridge_lr_scale)
    if getattr(args, "actor_tactical_direct_lr_scale", None) is not None:
        saved["actor_tactical_direct_lr_scale"] = float(args.actor_tactical_direct_lr_scale)
    if getattr(args, "anchor_kl_coef", None) is not None:
        saved["anchor_kl_coef"] = float(args.anchor_kl_coef)
    if getattr(args, "anchor_kl_deadzone", None) is not None:
        saved["anchor_kl_deadzone"] = float(args.anchor_kl_deadzone)
    if getattr(args, "anchor_card_forward_weight", None) is not None:
        saved["anchor_card_forward_weight"] = float(args.anchor_card_forward_weight)
    orig_base_batch = int(saved.get("batch_size") or 8)
    orig_grad_acc = int(saved.get("grad_accumulation") or 1)
    orig_actor_eff = int(saved.get("actor_effective_batch_size") or (orig_base_batch * orig_grad_acc))
    orig_critic_eff = int(saved.get("critic_effective_batch_size") or (orig_base_batch * orig_grad_acc))
    if getattr(args, "actor_batch_size", None) is not None:
        saved["actor_batch_size"] = int(args.actor_batch_size)
        saved["batch_size"] = int(args.actor_batch_size)
        saved["actor_effective_batch_size"] = orig_actor_eff
        saved["critic_effective_batch_size"] = orig_critic_eff
        if int(args.actor_batch_size) <= 2:
            saved["cache_state_frames"] = False
            saved["rollout_opponent_cache_size"] = min(2, int(saved.get("rollout_opponent_cache_size") or 2))
    if getattr(args, "critic_batch_size", None) is not None:
        saved["critic_batch_size"] = int(args.critic_batch_size)
        saved.setdefault("critic_effective_batch_size", orig_critic_eff)
    if getattr(args, "frame_microbatch", None) is not None:
        saved["frame_microbatch"] = int(args.frame_microbatch)
    if getattr(args, "gradient_checkpointing", None) is not None:
        saved["gradient_checkpointing"] = bool(int(args.gradient_checkpointing))
    if getattr(args, "critic_gradient_checkpointing", None) is not None:
        saved["critic_gradient_checkpointing"] = bool(int(args.critic_gradient_checkpointing))
    if getattr(args, "play_only_placement", None) is not None:
        saved["play_only_placement"] = bool(int(args.play_only_placement))
    if getattr(args, "cache_reference", None) is not None:
        saved["cache_reference"] = bool(int(args.cache_reference))
    if getattr(args, "cache_state_frames", None) is not None:
        saved["cache_state_frames"] = bool(int(args.cache_state_frames))
    if getattr(args, "async_checkpoint", None) is not None:
        saved["async_checkpoint"] = bool(int(args.async_checkpoint))
    if getattr(args, "precision", None) is not None:
        saved["precision"] = str(args.precision)
    if getattr(args, "ppo_actor_fp32", None) is not None:
        use_fp32_actor = bool(int(args.ppo_actor_fp32))
        saved["ppo_actor_fp32"] = use_fp32_actor
        if not use_fp32_actor and float(saved.get("max_initial_logp_error") or 0.05) <= 0.05:
            saved["max_initial_logp_error"] = 0.15
    if getattr(args, "allow_tf32", None) is not None and int(args.allow_tf32) != 0:
        if float(saved.get("max_initial_logp_error") or 0.05) <= 0.05:
            saved["max_initial_logp_error"] = 0.15
    if getattr(args, "opponent_cache_size", None) is not None:
        saved["opponent_cache_size"] = int(args.opponent_cache_size)
        saved["rollout_opponent_cache_size"] = int(args.opponent_cache_size)
        saved["training_opponent_cache_size"] = int(args.opponent_cache_size)
    if getattr(args, "keep_checkpoints", None) is not None:
        saved["keep_checkpoints"] = int(args.keep_checkpoints)
        saved["keep_periodic_checkpoints"] = int(args.keep_checkpoints)
    if getattr(args, "pure_win_loss", False):
        saved["tower_shaping"] = False
        saved["allow_reward_migration"] = True
        if saved.get("army_reward_mode") == "elixir_potential":
            saved["army_reward_mode"] = "uniform"
            saved["army_reward"] = 0.0
    if getattr(args, "enemy_handicap_probs", None) is not None:
        saved["enemy_handicap_probs"] = str(args.enemy_handicap_probs)
    if getattr(args, "rnd_adv_ratio", None) is not None:
        saved["rnd_adv_ratio"] = float(args.rnd_adv_ratio)
    if getattr(args, "rnd_gamma", None) is not None:
        saved["rnd_gamma"] = float(args.rnd_gamma)
    if getattr(args, "rnd_gae_lambda", None) is not None:
        saved["rnd_gae_lambda"] = float(args.rnd_gae_lambda)
    if getattr(args, "rnd_decay_mode", None) is not None:
        saved["rnd_decay_mode"] = str(args.rnd_decay_mode)
    if getattr(args, "rnd_active_actor_updates", None) is not None:
        saved["rnd_active_actor_updates"] = int(args.rnd_active_actor_updates)
    if getattr(args, "rnd_end_ratio", None) is not None:
        saved["rnd_end_ratio"] = float(args.rnd_end_ratio)
    if getattr(args, "rnd_cross_gen_init", None) is not None:
        saved["rnd_cross_gen_init"] = str(args.rnd_cross_gen_init)
    saved["rnd_schedule_origin_u"] = int(base_u)
    saved["rnd_schedule_total_u"] = max(1, int(target_u - base_u))
    if getattr(args, "track_tactical_coverage", False):
        saved["track_tactical_coverage"] = True
    if getattr(args, "exploiter_pfsp_mix", None) is not None:
        saved["exploiter_pfsp_mix"] = float(args.exploiter_pfsp_mix)
    if getattr(args, "pfsp_exponent", None) is not None:
        saved["pfsp_exponent"] = float(args.pfsp_exponent)
    if getattr(args, "pfsp_variance_mix", None) is not None:
        saved["pfsp_variance_mix"] = float(args.pfsp_variance_mix)
    if getattr(args, "max_single_exploiter_share", None) is not None:
        saved["max_single_exploiter_share"] = float(args.max_single_exploiter_share)
    if getattr(args, "max_archetype_exploiter_share", None) is not None:
        saved["max_archetype_exploiter_share"] = float(args.max_archetype_exploiter_share)
    if getattr(args, "anti_forgetting_mix", None) is not None:
        saved["anti_forgetting_mix"] = float(args.anti_forgetting_mix)
    if getattr(args, "current_opponent_fraction", None) is not None:
        saved["current_opponent_fraction"] = float(args.current_opponent_fraction)
    if getattr(args, "historical_opponent_fraction", None) is not None:
        saved["historical_opponent_fraction"] = float(args.historical_opponent_fraction)
    if getattr(args, "anchor_opponent_fraction", None) is not None:
        saved["anchor_opponent_fraction"] = float(args.anchor_opponent_fraction)
    if getattr(args, "exploiter_vs_anchor_only", False):
        saved["current_opponent_fraction"] = 0.0
        saved["historical_opponent_fraction"] = 0.0
        saved["anchor_opponent_fraction"] = 1.0
    if getattr(args, "focal_decks", None) is not None:
        saved["focal_decks"] = str(args.focal_decks)
        saved["focal_deck_prob"] = float(getattr(args, "focal_deck_prob", 1.0) or 1.0)
        saved["focal_learner_only"] = bool(getattr(args, "focal_learner_only", False))

    arm_cfg_p = arm_dir / "arm_config.json"
    arm_cfg_p.write_text(json.dumps({
        "arm_name": arm_name,
        "base_u": base_u,
        "start_u": cur_u,
        "target_u": target_u,
        "gae_lambda": saved["gae_lambda"],
        "critic_gae_lambda": saved.get("critic_gae_lambda"),
        "critic_mc_mix": saved.get("critic_mc_mix"),
        "critic_learning_rate": saved.get("critic_learning_rate"),
        "actor_learning_rate": saved.get("learning_rate"),
        "seed": base_seed,
        "seed_offset": int(args.seed_offset),
        "bc_anchor": str(bc_anchor_p),
        "kl_anchor": str(kl_anchor_p),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip(),
    }, indent=2), encoding="utf-8")
    if not args.skip_drive:
        rclone_upload_verified(arm_cfg_p, f"{remote_arm}/arm_config.json", manifest_path=manifest_p)

    uploaded_milestones: set[str] = set()
    last_prog_size = [0]

    def _sync_drive_once() -> None:
        if args.skip_drive:
            return
        try:
            prog_p = arm_dir / "progress.jsonl"
            if prog_p.is_file():
                cur_sz = prog_p.stat().st_size
                if cur_sz > 0 and cur_sz != last_prog_size[0]:
                    snap_p = arm_dir / "_progress_snap.jsonl"
                    shutil.copyfile(prog_p, snap_p)
                    rclone_upload_verified(snap_p, f"{remote_arm}/progress.jsonl", manifest_path=manifest_p, timeout=180)
                    last_prog_size[0] = cur_sz
            ck_dir = arm_dir / "checkpoints"
            if ck_dir.is_dir():
                for cp in sorted(ck_dir.glob("update_*.safetensors")):
                    if cp.name in uploaded_milestones:
                        continue
                    u_num = int(cp.stem.split("_")[1])
                    if (u_num - base_u) % 8 == 0 and u_num < target_u:
                        act_p = ck_dir / f"actor_{u_num:06d}.safetensors"
                        export_actor_only(cp, act_p)
                        rclone_upload_verified(act_p, f"{remote_arm}/checkpoints/{act_p.name}", manifest_path=manifest_p, timeout=600)
                    if (u_num - base_u) % 16 == 0 and u_num < target_u:
                        rclone_upload_verified(cp, f"{remote_arm}/checkpoints/{cp.name}", manifest_path=manifest_p, timeout=2400)
                    uploaded_milestones.add(cp.name)
        except Exception as exc:
            print(f"[{arm_name} supervisor sync warning] {exc}", flush=True)

    if rem_u > 0:
        attempts = 0
        max_attempts = 4
        while cur_u < target_u:
            attempts += 1
            rem_now = target_u - cur_u
            saved["updates"] = int(rem_now)
            worker_json = arm_dir / "_worker_args.json"
            worker_json.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            is_fresh = 1 if (int(args.seed_offset) != 0 and cur_u == base_u) else 0
            print(
                f"[{arm_name}] Spawning isolated CUDA train-worker (attempt {attempts}/{max_attempts}): "
                f"u={cur_u} -> u={target_u} ({rem_now} updates, gae_lambda={saved['gae_lambda']}, seed_offset={args.seed_offset})...",
                flush=True,
            )
            cmd_w = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "_train-worker",
                "--saved-json", str(worker_json),
                "--base-seed", str(base_seed),
                "--is-fresh", str(is_fresh),
            ]
            env_w = os.environ.copy()
            env_w.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if getattr(args, "allow_tf32", None) is not None:
                env_w["CRRL_ALLOW_TF32"] = "1" if int(args.allow_tf32) != 0 else "0"
            proc = subprocess.Popen(cmd_w, cwd=str(ROOT), env=env_w)
            while proc.poll() is None:
                time.sleep(20.0)
                _sync_drive_once()
            _sync_drive_once()
            cur_u = int(load_checkpoint_header(arm_ckpt).get("updates", cur_u))
            if cur_u >= target_u:
                break
            if attempts >= max_attempts:
                raise RuntimeError(f"[{arm_name}] train-worker failed after {attempts} attempts at u={cur_u} < {target_u} (last rc={proc.returncode})")
            print(
                f"[{arm_name}] WARNING: train-worker exited rc={proc.returncode} at u={cur_u} < {target_u}; "
                f"respawning fresh CUDA worker from latest checkpoint u={cur_u}...",
                flush=True,
            )
            time.sleep(3.0)
    else:
        print(f"[{arm_name}] Already at target u={cur_u} >= {target_u}, proceeding directly to evaluation & sync.", flush=True)

    # Export final_actor freshly from final_ppo to guarantee exact match with u=target_u!
    final_ppo = arm_dir / "ppo_latest.safetensors"
    final_actor = arm_dir / "actor_export.safetensors"
    if final_actor.is_file():
        final_actor.unlink()
    export_actor_only(final_ppo, final_actor)

    if not args.skip_drive:
        print(f"[{arm_name}] Uploading & MD5-verifying lightweight final actor + logs on Drive...", flush=True)
        rclone_upload_verified(final_actor, f"{remote_arm}/actor_u{target_u:06d}.safetensors", manifest_path=manifest_p, timeout=900)
        if (arm_dir / "progress.jsonl").is_file():
            rclone_upload_verified(arm_dir / "progress.jsonl", f"{remote_arm}/progress.jsonl", manifest_path=manifest_p, timeout=240)
        if (arm_dir / "opponent_pool.json").is_file():
            rclone_upload_verified(arm_dir / "opponent_pool.json", f"{remote_arm}/opponent_pool.json", manifest_path=manifest_p, timeout=240)
        if (arm_dir / "tactical_rnd_state.pt").is_file():
            rclone_upload_verified(arm_dir / "tactical_rnd_state.pt", f"{remote_arm}/tactical_rnd_state.pt", manifest_path=manifest_p, timeout=600)
        if args.skip_eval and not getattr(args, "bg_final_ppo_upload", False):
            # Synchronous upload for smoke-test so manifest is immediately complete
            rclone_upload_verified(final_ppo, f"{remote_arm}/ppo_u{target_u:06d}.safetensors", manifest_path=manifest_p, timeout=2400)
        else:
            # Launch isolated zero-CUDA background process to upload & MD5-verify 3.72GB final_ppo while GPU runs eval & next arm!
            bg_log = arm_dir / "bg_final_ppo_upload.log"
            cmd_bg = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "_verify-upload-file",
                "--local", str(final_ppo),
                "--remote", f"{remote_arm}/ppo_u{target_u:06d}.safetensors",
                "--manifest", str(manifest_p),
                "--remote-manifest", f"{remote_arm}/drive_manifest.json",
            ]
            subprocess.Popen(cmd_bg, cwd=str(ROOT), stdout=bg_log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)

    if args.skip_eval:
        return {"arm_name": arm_name, "target_u": target_u, "wall_seconds": round(time.perf_counter() - t_start, 1)}

    # Standardized evaluation (probes across all 8-update milestones + 512g paired FixedPool-4 + Bench_V2 Val_MC)
    baseline = ensure_u2396_baseline(tpl_dir, work_root, remote_root, include_holdout=bool(args.eval_holdout))

    probe_curve: dict[str, Any] = {"u2396": baseline["probe"]}
    ck_dir = arm_dir / "checkpoints"
    if ck_dir.is_dir():
        for cp in sorted(ck_dir.glob("update_*.safetensors")):
            u_num = int(cp.stem.split("_")[1])
            if (u_num - base_u) % 8 != 0 and u_num != target_u:
                continue
            act_p = ck_dir / f"actor_{u_num:06d}.safetensors"
            export_actor_only(cp, act_p)
            probe_curve[f"u{u_num}"] = raa.run_actor_tactical_probe(act_p)
    if f"u{target_u}" not in probe_curve:
        probe_curve[f"u{target_u}"] = raa.run_actor_tactical_probe(final_actor)

    print(f"[{arm_name}] Running 512-game Paired Selection FixedPool-4 (seed={SEL_SEED})...", flush=True)
    sel_eval = eval_actor_vs_fixed_pool(final_actor, run_dir=arm_dir, n_pairs_per_opp=64, seed=SEL_SEED)
    paired_vs_u2396 = v20e._paired_bootstrap_delta(sel_eval["all_pair_scores"], baseline["sel_fixed4_512g"]["all_pair_scores"], seed=SEL_SEED)

    paired_vs_armA = None
    armA_sum_p = work_root / "arm_A_lam0975_s1/arm_summary.json"
    if arm_name != "arm_A_lam0975_s1" and armA_sum_p.is_file():
        armA_sum = json.loads(armA_sum_p.read_text(encoding="utf-8"))
        armA_pairs = (armA_sum.get("sel_fixed4_512g") or {}).get("all_pair_scores")
        if armA_pairs:
            paired_vs_armA = v20e._paired_bootstrap_delta(sel_eval["all_pair_scores"], armA_pairs, seed=SEL_SEED + 33)

    val_mc = None
    if (BENCH_DIR / "val_mc.pt").is_file():
        print(f"[{arm_name}] Running Bench_V2 Val_MC Critic evaluation...", flush=True)
        val_mc = v20e.run_frozen_test_mc_audit(final_ppo, BENCH_DIR / "val_mc.pt")

    holdout_res = {}
    if args.eval_holdout:
        print(f"[{arm_name}] Running Independent Holdout evaluations (Fixed4-Holdout + OOD6 + Test_MC)...", flush=True)
        ho_f4 = eval_actor_vs_fixed_pool(final_actor, run_dir=arm_dir, n_pairs_per_opp=64, seed=HOLDOUT_SEED)
        ho_ood6 = eval_actor_vs_holdout_pool6(final_actor, tpl_dir=tpl_dir, n_pairs_per_opp=32, seed=OOD6_SEED)
        test_mc = v20e.run_frozen_test_mc_audit(final_ppo, BENCH_DIR / "test_mc.pt") if (BENCH_DIR / "test_mc.pt").is_file() else None
        holdout_res = {
            "holdout_fixed4_512g": ho_f4,
            "holdout_fixed4_paired_vs_u2396": v20e._paired_bootstrap_delta(ho_f4["all_pair_scores"], baseline["holdout_fixed4_512g"]["all_pair_scores"], seed=HOLDOUT_SEED),
            "holdout_ood6_384g": ho_ood6,
            "holdout_ood6_paired_vs_u2396": v20e._paired_bootstrap_delta(ho_ood6["all_pair_scores"], baseline["holdout_ood6_384g"]["all_pair_scores"], seed=OOD6_SEED),
            "test_mc": test_mc,
        }

    rows = parse_progress_rows(arm_dir / "progress.jsonl")
    summary = {
        "arm_name": arm_name,
        "config": json.loads(arm_cfg_p.read_text(encoding="utf-8")),
        "final_ppo_hashes": compute_file_hashes(final_ppo),
        "final_actor_hashes": compute_file_hashes(final_actor),
        "updates_completed": len(rows),
        "mean_sec_per_update": round(float(np.mean([r["sec"] for r in rows])), 2) if rows else 0.0,
        "ppo_curve": rows,
        "probe_curve": probe_curve,
        "sel_fixed4_512g": sel_eval,
        "paired_vs_u2396": paired_vs_u2396,
        "paired_vs_armA": paired_vs_armA,
        "val_mc": val_mc,
        "holdout": holdout_res,
        "wall_seconds": round(time.perf_counter() - t_start, 1),
    }
    sum_p = arm_dir / "arm_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.skip_drive:
        rclone_upload_verified(sum_p, f"{remote_arm}/arm_summary.json", manifest_path=manifest_p)
        rclone_upload_verified(manifest_p, f"{remote_arm}/drive_manifest.json")

    ep_f = probe_curve[f"u{target_u}"]["empty_8"]
    tac_f = probe_curve[f"u{target_u}"]
    print(
        f"\n=== ARM COMPLETE: {arm_name} (λ={saved['gae_lambda']}, u={target_u}) ===\n"
        f"  FixedPool-4 (512g): {100*sel_eval['overall_score_rate']:.2f}% {sel_eval['overall_ci95']} | "
        f"vs u2396: {paired_vs_u2396} | vs ArmA: {paired_vs_armA}\n"
        f"  Val_MC Critic: {val_mc}\n"
        f"  Final Probe: Pump={ep_f['Elixir Collector']}% Rage={ep_f['Rage']}% Giant={ep_f['Giant']}% "
        f"Sparky={ep_f['ZapMachine']}% Horde={ep_f['MinionHorde']}% HordeVsWiz={tac_f['horde_vs_wiz']}% Wait5e={tac_f['wait_5e']}%\n",
        flush=True,
    )
    return summary


def run_smoke_test(args: argparse.Namespace) -> None:
    """1-update isolated smoke test verifying gae_lambda, read-only diagnostics, resume idempotence, throughput, & MD5 Drive sync."""
    smoke_root = Path("/tmp/smoke_lambda_1u")
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    ns = argparse.Namespace(
        tpl_dir=args.tpl_dir,
        work_root=str(smoke_root),
        remote_root=f"{args.remote_root.rstrip('/')}/_smoke_test",
        arm_name="smoke_lam0995_1u",
        gae_lambda=0.995,
        critic_gae_lambda=None,
        critic_lr=None,
        target_delta=1,
        seed_offset=0,
        checkpoint_interval=1,
        skip_eval=True,
        skip_drive=False,
        eval_holdout=False,
    )
    t0 = time.perf_counter()
    run_arm(ns)
    arm_dir = smoke_root / "smoke_lam0995_1u"
    rows = parse_progress_rows(arm_dir / "progress.jsonl")
    assert len(rows) == 1 and rows[0]["u"] == 2397, f"Unexpected smoke progress rows: {rows}"
    r0 = rows[0]
    assert r0["play_frac"] > 0.0 and r0["adv_std"] > 0.0, f"New WAIT/PLAY diagnostics missing: {r0}"
    manifest = json.loads((arm_dir / "drive_manifest.json").read_text(encoding="utf-8"))
    assert any("ppo_u002397.safetensors" in k and v["verified"] for k, v in manifest.items()), "Drive MD5 verification missing!"
    # Test resume idempotence (target_delta=1 when already at u=2397 should run 0 updates cleanly)
    run_arm(ns)
    vram_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    print(
        f"SMOKE_TEST_PASSED: u=2397 sec={r0['sec']}s vram_peak={vram_gib}GiB "
        f"adv_std={r0['adv_std']} play_std={r0['play_raw_adv_std']} wait_std={r0['wait_raw_adv_std']} "
        f"play_norm_mean={r0['play_norm_adv_mean']} wait_norm_mean={r0['wait_norm_adv_mean']} "
        f"play_mc_agree={r0['play_adv_mc_sign_agree']} clip={r0['clip_fraction']} "
        f"drive_verified_files={len(manifest)} total_wall={round(time.perf_counter()-t0, 1)}s",
        flush=True,
    )
    shutil.rmtree(smoke_root, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sm = sub.add_parser("smoke-test")
    p_sm.add_argument("--tpl-dir", type=str, default=str(DEFAULT_TPL))
    p_sm.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE_ROOT)

    p_bl = sub.add_parser("eval-baseline")
    p_bl.add_argument("--tpl-dir", type=str, default=str(DEFAULT_TPL))
    p_bl.add_argument("--work-root", type=str, default=str(DEFAULT_WORK_ROOT))
    p_bl.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE_ROOT)
    p_bl.add_argument("--eval-holdout", action="store_true")

    p_arm = sub.add_parser("run-arm")
    p_arm.add_argument("--arm-name", type=str, required=True)
    p_arm.add_argument("--gae-lambda", type=float, required=True)
    p_arm.add_argument("--target-delta", type=int, default=32)
    p_arm.add_argument("--seed-offset", type=int, default=0)
    p_arm.add_argument("--checkpoint-interval", type=int, default=4)
    p_arm.add_argument("--critic-gae-lambda", type=float, default=None)
    p_arm.add_argument("--critic-lr", type=float, default=None)
    p_arm.add_argument("--actor-lr", type=float, default=None)
    p_arm.add_argument("--replay-start-prob", type=float, default=None)
    p_arm.add_argument("--replay-start-dataset", type=str, default=None)
    p_arm.add_argument("--replay-start-late-prob", type=float, default=None)
    p_arm.add_argument("--replay-start-live-prob", type=float, default=None)
    p_arm.add_argument("--replay-start-sparky-prob", type=float, default=None)
    p_arm.add_argument("--replay-start-counter-prob", type=float, default=None)
    p_arm.add_argument("--replay-start-min-steps", type=int, default=None)
    p_arm.add_argument("--action-delay-min", type=int, default=None)
    p_arm.add_argument("--action-delay-max", type=int, default=None)
    p_arm.add_argument("--expert-bc-dataset", type=str, default=None)
    p_arm.add_argument("--expert-bc-plan-b", action="store_true")
    p_arm.add_argument("--expert-bc-interval", type=int, default=None)
    p_arm.add_argument("--expert-bc-offset", type=int, default=None)
    p_arm.add_argument("--expert-bc-sequences", type=int, default=None)
    p_arm.add_argument("--expert-bc-lr", type=float, default=None)
    p_arm.add_argument("--expert-bc-max-kl", type=float, default=None)
    p_arm.add_argument("--awbc-sessions", type=str, default=None)
    p_arm.add_argument("--awbc-interval", type=int, default=None)
    p_arm.add_argument("--awbc-offset", type=int, default=None)
    p_arm.add_argument("--awbc-min-new-games", type=int, default=None)
    p_arm.add_argument("--awbc-batch-games", type=int, default=None)
    p_arm.add_argument("--awbc-max-reuse", type=int, default=None)
    p_arm.add_argument("--awbc-epochs", type=int, default=None)
    p_arm.add_argument("--awbc-value-epochs", type=int, default=None)
    p_arm.add_argument("--awbc-lr", type=float, default=None)
    p_arm.add_argument("--awbc-max-kl", type=float, default=None)
    p_arm.add_argument("--allow-joint-aux-bc", action="store_true")
    p_arm.add_argument("--base-ckpt", type=str, default=None)
    p_arm.add_argument("--base-u", type=int, default=None)
    p_arm.add_argument("--critic-warmup-updates", type=int, default=None)
    p_arm.add_argument("--critic-warmup-delta", type=int, default=None)
    p_arm.add_argument("--actor-head-lr-scale", type=float, default=None)
    p_arm.add_argument("--actor-bridge-lr-scale", type=float, default=None)
    p_arm.add_argument("--actor-tactical-direct-lr-scale", type=float, default=None)
    p_arm.add_argument("--ppo-actor-fp32", type=int, default=None)
    p_arm.add_argument("--allow-tf32", type=int, default=None)
    p_arm.add_argument("--kl-anchor-override", type=str, default=None)
    p_arm.add_argument("--anchor-kl-coef", type=float, default=None)
    p_arm.add_argument("--anchor-kl-deadzone", type=float, default=None)
    p_arm.add_argument("--anchor-card-forward-weight", type=float, default=None)
    p_arm.add_argument("--actor-batch-size", type=int, default=None)
    p_arm.add_argument("--critic-batch-size", type=int, default=None)
    p_arm.add_argument("--frame-microbatch", type=int, default=None)
    p_arm.add_argument("--gradient-checkpointing", type=int, default=None)
    p_arm.add_argument("--critic-gradient-checkpointing", type=int, default=None)
    p_arm.add_argument("--play-only-placement", type=int, default=None)
    p_arm.add_argument("--cache-reference", type=int, default=None)
    p_arm.add_argument("--cache-state-frames", type=int, default=None)
    p_arm.add_argument("--async-checkpoint", type=int, default=None)
    p_arm.add_argument("--precision", type=str, default=None)
    p_arm.add_argument("--opponent-cache-size", type=int, default=None)
    p_arm.add_argument("--keep-checkpoints", type=int, default=None)
    p_arm.add_argument("--bc-anchor-override", type=str, default=None)
    p_arm.add_argument("--pure-win-loss", action="store_true")
    p_arm.add_argument("--exploiter-vs-anchor-only", action="store_true")
    p_arm.add_argument("--current-opponent-fraction", type=float, default=None)
    p_arm.add_argument("--historical-opponent-fraction", type=float, default=None)
    p_arm.add_argument("--anchor-opponent-fraction", type=float, default=None)
    p_arm.add_argument("--focal-decks", type=str, default=None)
    p_arm.add_argument("--focal-deck-prob", type=float, default=1.0)
    p_arm.add_argument("--focal-learner-only", action="store_true")
    p_arm.add_argument("--enemy-handicap-probs", type=str, default=None)
    p_arm.add_argument("--rnd-adv-ratio", type=float, default=None)
    p_arm.add_argument("--rnd-gamma", type=float, default=None)
    p_arm.add_argument("--rnd-gae-lambda", type=float, default=None)
    p_arm.add_argument("--rnd-decay-mode", type=str, default=None)
    p_arm.add_argument("--rnd-active-actor-updates", type=int, default=None)
    p_arm.add_argument("--rnd-end-ratio", type=float, default=None)
    p_arm.add_argument("--rnd-cross-gen-init", type=str, default=None)
    p_arm.add_argument("--track-tactical-coverage", action="store_true")
    p_arm.add_argument("--exploiter-pfsp-mix", type=float, default=None)
    p_arm.add_argument("--pfsp-exponent", type=float, default=None)
    p_arm.add_argument("--pfsp-variance-mix", type=float, default=None)
    p_arm.add_argument("--max-single-exploiter-share", type=float, default=None)
    p_arm.add_argument("--max-archetype-exploiter-share", type=float, default=None)
    p_arm.add_argument("--anti-forgetting-mix", type=float, default=None)
    p_arm.add_argument("--tpl-dir", type=str, default=str(DEFAULT_TPL))
    p_arm.add_argument("--work-root", type=str, default=str(DEFAULT_WORK_ROOT))
    p_arm.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE_ROOT)
    p_arm.add_argument("--skip-eval", action="store_true")
    p_arm.add_argument("--bg-final-ppo-upload", action="store_true")
    p_arm.add_argument("--skip-drive", action="store_true")
    p_arm.add_argument("--eval-holdout", action="store_true")

    p_wk = sub.add_parser("_train-worker")
    p_wk.add_argument("--saved-json", type=str, required=True)
    p_wk.add_argument("--base-seed", type=int, required=True)
    p_wk.add_argument("--is-fresh", type=int, default=0)

    p_up = sub.add_parser("_verify-upload-file")
    p_up.add_argument("--local", type=str, required=True)
    p_up.add_argument("--remote", type=str, required=True)
    p_up.add_argument("--manifest", type=str, required=True)
    p_up.add_argument("--remote-manifest", type=str, default="")

    args = ap.parse_args()
    if args.cmd == "_verify-upload-file":
        rec = rclone_upload_verified(Path(args.local), args.remote, manifest_path=Path(args.manifest), timeout=3600)
        if args.remote_manifest:
            rclone_upload_verified(Path(args.manifest), args.remote_manifest, timeout=180)
        print("BG_UPLOAD_VERIFIED:", json.dumps(rec), flush=True)
        return
    if args.cmd == "_train-worker":
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.985, 0)
        if int(args.is_fresh) != 0:
            torch.manual_seed(int(args.base_seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(args.base_seed))
        from cr_rl.training.state_selfplay import PersistentStateSelfplay
        saved_w = json.loads(Path(args.saved_json).read_text(encoding="utf-8"))
        trainer = PersistentStateSelfplay(SimpleNamespace(**saved_w))
        try:
            trainer.run()
        finally:
            trainer.close()
        return
    if args.cmd == "smoke-test":
        run_smoke_test(args)
    elif args.cmd == "eval-baseline":
        res = ensure_u2396_baseline(Path(args.tpl_dir), Path(args.work_root), args.remote_root, include_holdout=bool(args.eval_holdout))
        print("BASELINE_EVAL_COMPLETE:", res["sel_fixed4_512g"]["overall_score_rate"], res.get("val_mc"), flush=True)
    elif args.cmd == "run-arm":
        run_arm(args)


if __name__ == "__main__":
    main()
