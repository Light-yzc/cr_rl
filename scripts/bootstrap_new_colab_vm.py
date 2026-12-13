#!/usr/bin/env python3
"""Turnkey 1-Command Bootstrap for a Fresh Colab Account / Fresh G4 or A100 VM.

Supports EITHER:
  1. Mounted Google Drive / Shared Folder shortcut on filesystem:
       python3 scripts/bootstrap_new_colab_vm.py --source-root "/content/drive/MyDrive/experiments"
  2. An rclone remote pointing to the shared `experiments` directory (or `gdrive:cr_rl_ppo/experiments`):
       python3 scripts/bootstrap_new_colab_vm.py --source-root "gdrive:cr_rl_ppo/experiments"
  3. A public/shared Google Drive folder URL (via `gdown` / `rclone --drive-root-folder-id`):
       python3 scripts/bootstrap_new_colab_vm.py --drive-folder-id "<FOLDER_ID>"

Restores in ~2 minutes:
  - `/root/.crforge` (`16.635.3` tables)
  - `/content/crrl_training/.cache/vendor/crforge` (compiled Java/JNI simulator)
  - `/content/crrl_training/runs/seed_u2396_readonly/` (`ppo_u2396.safetensors` + `opponent_pool_clean.json` + all `14/14` opponents)
  - `/content/crrl_training/benchmarks/bench_v2/{val_mc.pt, test_mc.pt}`
  - `/content/crrl_training/datasets/{human_replays_8tick_v1, human_blind_holdout_v2_8tick}`
  - `/content/crrl_training/runs/phase4_u2080_20261210/` (`ppo_u2080_e4_aligned_u2084.safetensors`,
    `ppo_humanbc_vs_armb_e4_aligned_u1004.safetensors`, `_target_arm_B_u2428.safetensors`, and `E1_HumanBC_vs_ArmB_FastCycle` resumable state).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time


DEFAULT_SHARED_FALLBACK_FOLDER_ID = "1OxzfumXsWSEYcYyTAISEcAJ3avZCK8o2"


def _resolve_fid_prefix(folder_id: str) -> str:
    if not folder_id:
        return ""
    r = subprocess.run(
        ["rclone", "lsd", "gdrive:experiments", "--drive-root-folder-id", folder_id, "--retries", "3"],
        capture_output=True,
        text=True,
    )
    return "experiments/" if r.returncode == 0 else ""


def _fetch(
    src_root: str,
    rel_path: str,
    dst: Path,
    *,
    folder_id: str = "",
    fid_prefix: str = "",
    fallback_folder_id: str = DEFAULT_SHARED_FALLBACK_FOLDER_ID,
) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        return True
    if folder_id:
        rem_rel = f"{fid_prefix}{rel_path.lstrip('/')}"
        cmd = [
            "rclone", "copyto", f"gdrive:{rem_rel}", str(dst),
            "--drive-root-folder-id", folder_id, "--drive-chunk-size", "256M", "--retries", "3",
        ]
        r = subprocess.run(cmd)
        if r.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return True
    if ":" in src_root and not Path(src_root).exists():
        rem = f"{src_root.rstrip('/')}/{rel_path.lstrip('/')}"
        cmd = ["rclone", "copyto", rem, str(dst), "--drive-chunk-size", "256M", "--retries", "2"]
        r = subprocess.run(cmd)
        if r.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            return True
    if fallback_folder_id and fallback_folder_id != folder_id:
        for pref in ("experiments/", ""):
            rem_rel = f"{pref}{rel_path.lstrip('/')}"
            cmd = [
                "rclone", "copyto", f"gdrive:{rem_rel}", str(dst),
                "--drive-root-folder-id", fallback_folder_id, "--drive-chunk-size", "256M", "--retries", "4",
            ]
            r = subprocess.run(cmd)
            if r.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
                return True
    local_src = Path(src_root) / rel_path
    if local_src.is_file():
        shutil.copyfile(local_src, dst)
        return True
    return False


def _fetch_dir(
    src_root: str,
    rel_dir: str,
    dst_dir: Path,
    *,
    folder_id: str = "",
    fid_prefix: str = "",
    fallback_folder_id: str = DEFAULT_SHARED_FALLBACK_FOLDER_ID,
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if folder_id:
        rem_rel = f"{fid_prefix}{rel_dir.lstrip('/')}"
        r = subprocess.run([
            "rclone", "copy", f"gdrive:{rem_rel}", str(dst_dir),
            "--drive-root-folder-id", folder_id, "--drive-chunk-size", "256M", "--transfers", "4", "--retries", "3",
        ])
        if r.returncode == 0 and any(dst_dir.iterdir()):
            return
    if ":" in src_root and not Path(src_root).exists():
        rem = f"{src_root.rstrip('/')}/{rel_dir.lstrip('/')}"
        r = subprocess.run(["rclone", "copy", rem, str(dst_dir), "--drive-chunk-size", "256M", "--transfers", "4", "--retries", "2"])
        if r.returncode == 0 and any(dst_dir.iterdir()):
            return
    if fallback_folder_id and fallback_folder_id != folder_id:
        for pref in ("experiments/", ""):
            rem_rel = f"{pref}{rel_dir.lstrip('/')}"
            r = subprocess.run([
                "rclone", "copy", f"gdrive:{rem_rel}", str(dst_dir),
                "--drive-root-folder-id", fallback_folder_id, "--drive-chunk-size", "256M", "--transfers", "4", "--retries", "4",
            ])
            if r.returncode == 0 and any(dst_dir.iterdir()):
                return
    local_src = Path(src_root) / rel_dir
    if local_src.is_dir():
        for f in local_src.iterdir():
            if f.is_file() and not (dst_dir / f.name).is_file():
                shutil.copyfile(f, dst_dir / f.name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-root", type=str, default="gdrive:cr_rl_ppo/experiments")
    ap.add_argument("--drive-folder-id", type=str, default="")
    ap.add_argument("--crrl-root", type=Path, default=Path("/content/crrl_training"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    crrl = args.crrl_root
    src = args.source_root
    fid = args.drive_folder_id.strip()
    fpref = _resolve_fid_prefix(fid)
    if fid:
        print(f"[Bootstrap] Using shared Drive folder_id={fid} (resolved prefix='{fpref}')", flush=True)

    # 0. Ensure git repo at /content/crrl_training on codex/training-game-budget
    if not (crrl / ".git").is_dir():
        crrl.parent.mkdir(parents=True, exist_ok=True)
        if not crrl.exists():
            subprocess.run(["git", "clone", "-b", "codex/training-game-budget", "https://github.com/Light-yzc/cr_rl.git", str(crrl)], check=True)
    else:
        subprocess.run(["git", "fetch", "origin", "codex/training-game-budget"], cwd=str(crrl), check=True)
        subprocess.run(["git", "reset", "--hard", "origin/codex/training-game-budget"], cwd=str(crrl), check=True)

    # 0b. Ensure lightweight Python runtime dependencies (jpype1 for CrForge JVM bridge, msgpack, zstandard, pettingzoo)
    missing_pkgs = []
    for mod_name, pip_spec in [
        ("jpype", "jpype1>=1.5,<2"),
        ("msgpack", "msgpack>=1.0"),
        ("zstandard", "zstandard>=0.23,<1"),
        ("pettingzoo", "pettingzoo>=1.24,<2"),
        ("gymnasium", "gymnasium>=1.0,<2"),
        ("safetensors", "safetensors>=0.4"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing_pkgs.append(pip_spec)
    if missing_pkgs:
        print(f"[Bootstrap] Installing missing Python packages: {missing_pkgs}", flush=True)
        subprocess.run(["python3", "-m", "pip", "install", "-q", *missing_pkgs], check=True)

    tmp = Path("/tmp/_crrl_bootstrap")
    tmp.mkdir(parents=True, exist_ok=True)

    # 1. Restore /root/.crforge tables (archive members start with `.crforge/...` or `root/.crforge/...`)
    if not Path("/root/.crforge/tables/16.635.3").is_dir():
        tar_cf = tmp / "root_crforge.tar.gz"
        assert _fetch(src, "phase3_bc_awbc_20261210/_bootstrap/root_crforge.tar.gz", tar_cf, folder_id=fid, fid_prefix=fpref)
        with tarfile.open(tar_cf, "r:gz") as tf:
            names = tf.getnames()
            ext_dst = "/" if any(n.startswith(("root/", "./root/")) for n in names) else "/root"
            tf.extractall(ext_dst)
        tar_cf.unlink()

    # 2. Restore compiled CrForge vendor + opponent_pool_clean.json
    if not (crrl / ".cache/vendor/crforge").is_dir():
        tar_v = tmp / "a100_vendor_and_pool.tar.gz"
        assert _fetch(src, "phase3_bc_awbc_20261210/_bootstrap/a100_vendor_and_pool.tar.gz", tar_v, folder_id=fid, fid_prefix=fpref)
        with tarfile.open(tar_v, "r:gz") as tf:
            tf.extractall(str(crrl))
        tar_v.unlink()

    # 3. Restore seed_u2396_readonly + all 14/14 opponents + bench_v2
    tpl = crrl / "runs/seed_u2396_readonly"
    (tpl / "opponents").mkdir(parents=True, exist_ok=True)
    assert _fetch(src, "phase3_bc_awbc_20261210/_bootstrap/ppo_u2396.safetensors", tpl / "ppo_u2396.safetensors", folder_id=fid, fid_prefix=fpref)
    _fetch_dir(src, "phase3_bc_awbc_20261210/_bootstrap/opponents", tpl / "opponents", folder_id=fid, fid_prefix=fpref)
    _fetch(src, "phase4_u2080_20261210/_bootstrap/opponent_v7h_u000100.safetensors", tpl / "opponents/opponent_v7h_u000100.safetensors", folder_id=fid, fid_prefix=fpref)
    for bf in ("val_mc.pt", "test_mc.pt"):
        dst_bf = crrl / f"benchmarks/bench_v2/{bf}"
        if not _fetch(src, f"phase4_u2080_20261210/_bootstrap/{bf}", dst_bf, folder_id=fid, fid_prefix=fpref) and fid:
            _fetch(src, f"benchmarks/bench_v2/{bf}", dst_bf, folder_id=fid, fid_prefix="")

    # 4. Restore 8-tick human replay datasets (Train/Val/Heldout v1 + Blind Holdout v2)
    ds_dir = crrl / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for tar_rel, sub_name in [
        ("sim2real_20261210/human_replays_8tick_v1.tar.gz", "human_replays_8tick_v1"),
        ("phase4_u2080_20261210/human_blind_holdout_v2_8tick.tar.gz", "human_blind_holdout_v2_8tick"),
        ("phase4_u2080_20261210/human_blind_holdout_v3_8tick.tar.gz", "human_blind_holdout_v3_8tick"),
    ]:
        if not (ds_dir / sub_name / "dataset.manifest.json").is_file():
            tp = tmp / Path(tar_rel).name
            if _fetch(src, tar_rel, tp, folder_id=fid, fid_prefix=fpref):
                with tarfile.open(tp, "r:gz") as tf:
                    tf.extractall(str(ds_dir))
                tp.unlink()

    # 5. Restore Phase 4 aligned u2080+E4 root, Arm B target, reference actors, & E1 Exploiter resumable checkpoint in parallel
    p4 = crrl / "runs/phase4_u2080_20261210"
    p4.mkdir(parents=True, exist_ok=True)
    fetch_jobs = [
        ("exp_lambda_20261210/u2396_baseline_eval.json", p4 / "u2396_baseline_eval.json"),
        ("exp_lambda_20261210/arm_B_lam0995_s1/actor_u002428.safetensors", p4 / "_target_arm_B_u2428.safetensors"),
        ("sim2real_20261210/RS_C_Human20/actor_u002408.safetensors", crrl / "runs/sim2real_20261210/RS_C_Human20/actor_u002408.safetensors"),
        ("phase4_u2080_20261210/ppo_u2080_e4_aligned_u2084.safetensors", p4 / "ppo_u2080_e4_aligned_u2084.safetensors"),
        ("phase4_u2080_20261210/u2080_critic_alignment_audit.json", p4 / "u2080_critic_alignment_audit.json"),
        ("phase4_u2080_20261210/ppo_humanbc_vs_armb_e4_aligned_u1004.safetensors", p4 / "ppo_humanbc_vs_armb_e4_aligned_u1004.safetensors"),
        ("phase4_u2080_20261210/humanbc_vs_armb_critic_alignment_audit.json", p4 / "humanbc_vs_armb_critic_alignment_audit.json"),
        ("phase4_u2080_20261210/R1_u2080_PPO_lam0995/actor_u002096.safetensors", p4 / "R1_u2080_PPO_lam0995/actor_export.safetensors"),
        ("phase4_u2080_20261210/R2_u2080_PPO_HumanRS20/actor_u002096.safetensors", p4 / "R2_u2080_PPO_HumanRS20/actor_export.safetensors"),
        ("phase4_u2080_20261210/R2_u2080_PPO_HumanBC/actor_u002096.safetensors", p4 / "R2_u2080_PPO_HumanBC/actor_export.safetensors"),
        ("phase4_u2080_20261210/R3_u2396_PPO_Distill_u2080/actor_u002408.safetensors", p4 / "R3_u2396_PPO_Distill_u2080/actor_export.safetensors"),
        ("phase4_u2080_20261210/RS_C_Human20_32u/actor_u002428.safetensors", p4 / "RS_C_Human20_32u/actor_export.safetensors"),
        ("phase4_u2080_20261210/LEAGUE_u2080_Exploiters_RS20_32u/actor_u002116.safetensors", p4 / "CTRL_00pct_32u/actor_u002116.safetensors"),
        ("phase4_u2080_20261210/LEAGUE_u2080_Exploiters_RS20_32u/ppo_u002116.safetensors", p4 / "CTRL_00pct_32u/ppo_u002116.safetensors"),
        ("phase4_u2080_20261210/LEAGUE_u2080_Exploiters_RS20_32u/opponent_pool.json", p4 / "CTRL_00pct_32u/opponent_pool.json"),
        ("phase4_u2080_20261210/LEAGUE_DB_u2080_Exploiters_RS20_32u/actor_u002108.safetensors", p4 / "LEAGUE_DB_24u/actor_u002108.safetensors"),
        ("phase4_u2080_20261210/LEAGUE_DB_u2080_Exploiters_RS20_32u/opponent_pool.json", p4 / "LEAGUE_DB_24u/opponent_pool.json"),
        ("phase4_u2080_20261210/DISTILL_Small18M_FastCycle_Exploiter/ppo_small_17m_e4_grafted_u2084.safetensors", p4 / "DISTILL_Small18M_FastCycle_Exploiter/ppo_small_17m_e4_grafted_u2084.safetensors"),
        ("phase4_u2080_20261210/DISTILL_Small18M_FastCycle_Exploiter/actor_export.safetensors", p4 / "DISTILL_Small18M_FastCycle_Exploiter/actor_export.safetensors"),
        ("phase4_u2080_20261210/MED42M_u2080_RS20_24u/ppo_u002108.safetensors", p4 / "MED42M_u2080_RS20_24u/ppo_u002108.safetensors"),
        ("phase4_u2080_20261210/MED42M_u2080_RS20_24u/actor_u002108.safetensors", p4 / "MED42M_u2080_RS20_24u/actor_u002108.safetensors"),
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda jb: _fetch(src, jb[0], jb[1], folder_id=fid, fid_prefix=fpref), fetch_jobs))
    if (p4 / "_target_arm_B_u2428.safetensors").is_file():
        armb_dst = crrl / "runs/exp_lambda_20261210/arm_B_lam0995_s1/actor_export.safetensors"
        if not armb_dst.is_file():
            armb_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p4 / "_target_arm_B_u2428.safetensors", armb_dst)

    # Restore latest E1 Exploiter checkpoint if present
    e1_dir = p4 / "E1_HumanBC_vs_ArmB_FastCycle"
    e1_dir.mkdir(parents=True, exist_ok=True)
    for cand_e1 in (
        "phase4_u2080_20261210/E1_HumanBC_vs_ArmB_FastCycle/ppo_u001020.safetensors",
        "phase4_u2080_20261210/E1_HumanBC_vs_ArmB_FastCycle/checkpoints/update_001016.safetensors",
        "phase4_u2080_20261210/E1_HumanBC_vs_ArmB_FastCycle/checkpoints/update_001012.safetensors",
    ):
        if _fetch(src, cand_e1, e1_dir / "ppo_latest.safetensors", folder_id=fid, fid_prefix=fpref):
            _fetch(src, "phase4_u2080_20261210/E1_HumanBC_vs_ArmB_FastCycle/progress.jsonl", e1_dir / "progress.jsonl", folder_id=fid, fid_prefix=fpref)
            print(f"[Bootstrap] Restored E1 Exploiter resumable checkpoint from {cand_e1}!")
            break

    n_opps = len(list((tpl / "opponents").glob("*.safetensors")))
    assert n_opps >= 14, f"Expected >=14 opponents, got {n_opps}"
    print(f"[Bootstrap] NEW COLAB VM READY in {round(time.perf_counter() - t0, 1)}s (opponents={n_opps}/14)!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
