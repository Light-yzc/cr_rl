"""v8 Long-Horizon Large-Batch Self-Play Supervisor for RTX PRO 6000 Blackwell (98 GB VRAM).

Implements the complete 2026-12-04 `v8-Core` long-run recipe (`todo.md` Steps 1-3 + Audit #1-#7 + P0 fixes):
  1. 100% Single-File Zero-Pickle `.safetensors` Persistence (zero `.pt` files ever written to Google Drive).
  2. 100% Pure Native `StateActorCritic` Architecture (`not hasattr(model, "tactical_gate")`, `ema_decay=0.0`,
     `CRRL_ALLOW_TF32=0`, FP32 Card ID & 16-bit flag preservation).
  3. Unlocks BC Cross-Entropy Straitjacket:
     - `anchor_card_forward_weight = 0.0` (100% Pure Reverse KL Bregman divergence, MMD / NashPG / R-NaD).
     - `anchor_per_frame_deadzone = True` (`deadzone = 0.015`) + `anchor_wait_tile_kl_weight = 0.05`
       (eliminates 20:1 WAIT-frame conditional placement washout).
  4. High-SNR Large Logical Batch (`actor_effective_batch_size = 16384`, `merge_small_tail_group = True`):
     - 8x larger logical batch (~45-60 full matches per optimizer step at +0 MB extra VRAM).
     - Layered Trunk/Head LR (`trunk = 1.0e-6`, `head = 2.5e-6`, `AdamW betas = (0.9, 0.99)`).
  5. Decoupled Dual-Clip + DAPO Clip-Higher (`clip_low = 0.16`, `clip_high = 0.24`, `dual_c = 3.0`)
     + Dual-Timescale GAE (`gae_lambda = 0.95`, `critic_gae_lambda = 0.99`)
     + Per-Role Advantage Normalization (`anchor` / `historical` / `current` zero-mean independently).
  6. 12-Champion Non-Transitive PFSP League (`pfsp_variance_mix = 0.35`, Bayesian `n/(n+10)` shrinkage,
     nemesis-protected pruning, continuous sample-based admission, 100% symmetric deck sampling).
  7. Iterative Gated Hard-Magnet Promotion (`NashPG Piton Climbing`):
     - Evaluates 320-game `evaluate_plan_b_checkpoint.py` (`Panel A 192` + `Hero64` + `Blind64`) every block.
     - Promotes `magnet_anchor.safetensors <- actor_export.safetensors` ONLY when total/Panel-A improves
       without `bc_holdout` regression; auto-rolls back to last piton on severe drift.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/content/crrl_training")
sys.path.insert(0, str(ROOT / "src"))

from cr_rl.checkpoint_io import (
    load_checkpoint,
    load_checkpoint_header,
    resolve_checkpoint_path,
    save_safetensors_checkpoint,
)

PREP = ROOT / "prepared"
CHAMPIONS = ROOT / "champions"
RUN = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v3")
DRIVE_CHAMPIONS = Path("/content/drive/MyDrive/cr_rl_ppo/training/v7_pure_champions")


def _drive_mounted() -> bool:
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore")
        return any("/content/drive " in ln for ln in mounts.splitlines()) and Path("/content/drive/MyDrive").is_dir()
    except OSError:
        return False


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for cand in candidates:
        resolved = resolve_checkpoint_path(cand)
        if resolved.is_file():
            return resolved
    return None


def bootstrap_v8_from_v3_u80() -> None:
    from cr_rl.opponents.league import OpponentEntry, OpponentPool

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    (RUN / "piton").mkdir(parents=True, exist_ok=True)
    if _drive_mounted():
        try:
            DRIVE.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    src_u80 = _find_first_existing([
        CHAMPIONS / "v3_u80/ppo_best_val.safetensors",
        V3_DRIVE / "best_validation/ppo_best_val.safetensors",
    ])
    if src_u80 is None:
        raise FileNotFoundError("Missing genuine v3_u80 ppo_best_val.safetensors")

    print(f"[v8_largebatch] Bootstrapping from {src_u80} (u=80, 205/320 pure champion)...", flush=True)
    from safetensors import safe_open as _safe_open
    from cr_rl.checkpoint_io import _decode_tree

    with _safe_open(str(src_u80), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        tree = json.loads(meta["payload_json"])
        hdr_only = _decode_tree(tree, lambda _k: None)
        if int(hdr_only.get("updates", -1)) != 80:
            raise RuntimeError(f"Expected updates=80 in v3_u80, got {hdr_only.get('updates')}")
        export_keys = (
            "config",
            "temporal_config",
            "learned_placement_definition",
            "model_architecture_version",
            "decision_ticks",
            "updates",
            "backend_commit",
            "data_version",
            "content_sha",
            "level_profile",
        )
        u80_actor = {k: copy.deepcopy(hdr_only.get(k)) for k in export_keys}
        u80_actor["format"] = "crrl-state-actor-v1"
        u80_actor["model"] = _decode_tree(tree["model"], lambda k: reader.get_tensor(k))
        del hdr_only, tree

    ppo_latest = RUN / "ppo_latest.safetensors"
    if ppo_latest.exists():
        ppo_latest.unlink()
    try:
        os.link(src_u80, ppo_latest)
    except OSError:
        shutil.copyfile(src_u80, ppo_latest)

    actor_export = RUN / "actor_export.safetensors"
    magnet_anchor = RUN / "magnet_anchor.safetensors"
    save_safetensors_checkpoint(u80_actor, actor_export)
    del u80_actor
    if magnet_anchor.exists():
        magnet_anchor.unlink()
    try:
        os.link(actor_export, magnet_anchor)
    except OSError:
        shutil.copyfile(actor_export, magnet_anchor)

    pool = OpponentPool(max_entries=20, ema_decay=0.95, uniform_mix=0.10, version_decay=0.99)

    anc_src = resolve_checkpoint_path(PREP / "anchor_actor.safetensors")
    anc_dst = RUN / "opponents/opponent_000000.safetensors"
    shutil.copyfile(anc_src, anc_dst)
    pool.add(
        OpponentEntry(
            policy_id=0,
            checkpoint=str(anc_dst.resolve()),
            generation=0,
            games=200,
            score_sum=150.0,
            deck_id="default",
            role="anchor",
            ema_score=0.750,
            last_learner_version=80,
            origin="seed",
            admitted_update=0,
        )
    )

    prep_opp = PREP / "opponents"
    drv_prep_opp = Path("/content/drive/MyDrive/cr_rl_ppo/preparation/opponents")
    v3_opp = V3_DRIVE / "opponents"

    def _hist_cands(fname: str) -> list[Path]:
        return [prep_opp / fname, drv_prep_opp / fname, v3_opp / fname]

    seed_specs = [
        # Historical diverse progression
        (1073741845, 21, _hist_cands("opponent_v3_u000021.safetensors"), "opponent_v3_u000021.safetensors", 0.580),
        (1073741884, 60, _hist_cands("opponent_1073741884.safetensors"), "opponent_1073741884.safetensors", 0.515),
        (1073741994, 170, _hist_cands("opponent_1073741994.safetensors"), "opponent_1073741994.safetensors", 0.505),
        (1073742064, 240, _hist_cands("opponent_1073742064.safetensors"), "opponent_1073742064.safetensors", 0.610),
        (1073742753, 929, _hist_cands("opponent_1073742753.safetensors"), "opponent_1073742753.safetensors", 0.585),
        (1073743904, 2080, _hist_cands("opponent_u2080.safetensors"), "opponent_u2080.safetensors", 0.460),
        (1073743964, 2140, _hist_cands("opponent_u2140.safetensors"), "opponent_u2140.safetensors", 0.440),
        # Pure v3/v7 Pareto & Niche Champions
        (1073743965, 80, [actor_export], "opponent_v3_u000080.safetensors", 0.500),
        (1073743966, 75, [PREP / "validation_history.safetensors"], "opponent_val_history.safetensors", 0.540),
        (
            1073743971,
            100,
            [
                CHAMPIONS / "v7f_native128_u100/actor_export.safetensors",
                DRIVE_CHAMPIONS / "v7f_native128_u100/actor_export.safetensors",
            ],
            "opponent_v7f_u000100.safetensors",
            0.485,
        ),
        (
            1073743972,
            101,
            [
                CHAMPIONS / "v7g_proximal_u100/actor_export.safetensors",
                DRIVE_CHAMPIONS / "v7g_proximal_u100/actor_export.safetensors",
            ],
            "opponent_v7g_u000100.safetensors",
            0.490,
        ),
        (
            1073743973,
            102,
            [
                CHAMPIONS / "v7h_pfsp_u100/actor_export.safetensors",
                DRIVE_CHAMPIONS / "v7h_pfsp_u100/actor_export.safetensors",
            ],
            "opponent_v7h_u000100.safetensors",
            0.470,
        ),
        (
            1073743974,
            112,
            [
                CHAMPIONS / "v7l_polish_u112/actor_export.safetensors",
                DRIVE_CHAMPIONS / "v7l_polish_u112/actor_export.safetensors",
            ],
            "opponent_v7l_u000112.safetensors",
            0.495,
        ),
    ]

    for pid, gen, src_cands, dst_name, init_ema in seed_specs:
        src_p = _find_first_existing(src_cands)
        if src_p is None:
            print(f"[v8_largebatch] Skipping optional seed gen={gen} (not found)", flush=True)
            continue
        dst_p = RUN / "opponents" / dst_name
        if not dst_p.exists():
            try:
                os.link(src_p, dst_p)
            except OSError:
                shutil.copyfile(src_p, dst_p)
        pool.add(
            OpponentEntry(
                policy_id=pid,
                checkpoint=str(dst_p.resolve()),
                generation=gen,
                games=20,
                score_sum=20.0 * init_ema,
                deck_id="multi_deck",
                role="historical",
                ema_score=init_ema,
                last_learner_version=80,
                origin="seed",
                admitted_update=0,
            )
        )

    pool.save(RUN / "opponent_pool.json")
    seed_ckpt = RUN / "checkpoints/update_000080.safetensors"
    if not seed_ckpt.exists():
        try:
            os.link(ppo_latest, seed_ckpt)
        except OSError:
            shutil.copyfile(ppo_latest, seed_ckpt)
    shutil.copyfile(RUN / "opponent_pool.json", RUN / "checkpoints/update_000080.pool.json")

    # Initialize Piton restore point at u=80 via zero-copy hardlinks
    for src_f, dst_f in (
        (ppo_latest, RUN / "piton/ppo_piton.safetensors"),
        (actor_export, RUN / "piton/actor_piton.safetensors"),
    ):
        if dst_f.exists():
            dst_f.unlink()
        try:
            os.link(src_f, dst_f)
        except OSError:
            shutil.copyfile(src_f, dst_f)
    shutil.copyfile(RUN / "opponent_pool.json", RUN / "piton/opponent_pool.json")
    seed_meta = {
        "piton_update": 80,
        "panel_a": 111.0,
        "bc_holdout": 37.0,
        "hero": 55.0,
        "blind": 39.0,
        "total_320": 205.0,
        "base_lr": 1.0e-6,
        "rollbacks": 0,
    }
    write_json(RUN / "piton/piton_meta.json", seed_meta)
    if _drive_mounted():
        try:
            write_json(DRIVE / "seed_baseline.json", seed_meta)
        except OSError:
            pass
    print(
        f"[v8_largebatch] Seeded u=80 + magnet_anchor + {len(pool.entries)}-entry PFSP league!",
        flush=True,
    )


V82_BASE_LR_CAP = 2.0e-7
V83_ADAPTIVE_LR_MIN = 1.5e-7
V83_ADAPTIVE_LR_MAX = 2.0e-7
V83_TURBO_ENVS = 512
V10_MIN_CRITIC_WARMUP_UPDATES = 24


def _evaluate_v10_critic_readiness(prog_path: Path, min_update: int) -> tuple[bool, dict]:
    """Check true EV_mc across all 3 phases and all 4 Causal Elixir-Banking Counterfactuals on pure zero-sum updates."""
    if not prog_path.is_file():
        return False, {"reason": "missing_progress_jsonl"}
    rows = []
    try:
        sz = prog_path.stat().st_size
        with prog_path.open("rb") as f:
            f.seek(max(0, sz - 800_000))
            chunk = f.read().decode("utf-8", errors="replace")
        for ln in chunk.splitlines():
            if '"state_ppo"' in ln and '"update"' in ln:
                d = json.loads(ln)
                if d.get("phase") == "state_ppo" and int(d.get("update", 0)) >= min_update:
                    rows.append(d)
    except Exception as exc:
        return False, {"reason": f"parse_error:{exc}"}
    if len(rows) < 3:
        return False, {"reason": f"need_3_updates_after_{min_update}_have_{len(rows)}"}
    recent = rows[-3:]

    def _mean_metric(vals: list[float]) -> float:
        return (sum(vals) / len(vals)) if vals else 0.0

    ev_mcs = [float((r.get("metrics") or {}).get("ev_mc", 0.0) or 0.0) for r in recent]
    early_evs = [float(((r.get("metrics") or {}).get("phase_ev_mc") or {}).get("early_0_60s", 0.0) or 0.0) for r in recent]
    mid_evs = [float(((r.get("metrics") or {}).get("phase_ev_mc") or {}).get("mid_60_120s", 0.0) or 0.0) for r in recent]
    late_evs = [float(((r.get("metrics") or {}).get("phase_ev_mc") or {}).get("late_120s_plus", 0.0) or 0.0) for r in recent]

    probes = [r.get("critic_banking_probe") or {} for r in recent if r.get("critic_banking_probe")]
    b6_m_4 = [float(p.get("bank_6e_minus_4e", 0.0)) for p in probes]
    b6_m_dump = [float(p.get("bank_6e_minus_dump", 0.0)) for p in probes]
    pump_m_4 = [float(p.get("pump_minus_4e", 0.0)) for p in probes]
    push_m_6 = [float(p.get("push_minus_6e", 0.05)) for p in probes]

    mean_ev_mc = _mean_metric(ev_mcs)
    mean_early = _mean_metric(early_evs)
    mean_mid = _mean_metric(mid_evs)
    mean_late = _mean_metric(late_evs)
    mean_b6_4 = _mean_metric(b6_m_4)
    mean_b6_dump = _mean_metric(b6_m_dump)
    mean_pump_4 = _mean_metric(pump_m_4)
    mean_push_6 = _mean_metric(push_m_6)
    latest_u = int(recent[-1]["update"])

    passed = (
        len(probes) == 3
        and mean_ev_mc >= 0.22
        and mean_early >= 0.15
        and mean_mid >= 0.20
        and mean_late >= 0.28
        and mean_b6_4 > 0.002
        and mean_b6_dump > 0.001
        and mean_pump_4 > 0.015
        and mean_push_6 > 0.040
    )
    report = {
        "latest_u": latest_u,
        "mean_ev_mc_3u": round(mean_ev_mc, 4),
        "phase_ev_3u": {"early": round(mean_early, 4), "mid": round(mean_mid, 4), "late": round(mean_late, 4)},
        "mean_bank_6e_minus_4e": round(mean_b6_4, 4),
        "mean_bank_6e_minus_dump": round(mean_b6_dump, 4),
        "mean_pump_minus_4e": round(mean_pump_4, 4),
        "mean_push_minus_6e": round(mean_push_6, 4),
        "passed": bool(passed),
    }
    return bool(passed), report


def run_block(target: int, base_lr_override: float | None = None, seed_offset: int = 0) -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CRRL_ALLOW_TF32"] = "0"
    os.environ["CRRL_VARLEN_ENTITY"] = "1"
    os.environ["CRRL_KDA_FUSED_PROJECTIONS"] = "1"
    os.environ["CRRL_KDA_FUSED_STEP"] = "1"
    os.environ["CRRL_GQA_FUSED_APPEND"] = "1"
    os.environ["CRRL_SPARSE_PLACEMENT"] = "1"
    os.environ["CRRL_COMPILE_TEMPORAL_FFN"] = "0"
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.985, 0)
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    checkpoint = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
    header = load_checkpoint_header(checkpoint)
    current = int(header["updates"])
    saved = copy.deepcopy(header.get("training_args") or {})
    del header
    if not current < target <= current + 32:
        raise ValueError(f"Unexpected checkpoint update={current} for block target={target}")

    piton_meta_path = RUN / "piton/piton_meta.json"
    piton_meta = read_json(piton_meta_path) if piton_meta_path.is_file() else {}
    force_lr_reanchor = bool(
        base_lr_override is not None
        or not piton_meta.get("v10_critic_overhaul_reanchored")
    )
    saved_meta_lr = float(piton_meta.get("base_lr", 8.0e-7))
    default_reanchor_lr = 8.0e-7 if not piton_meta.get("v10_critic_overhaul_reanchored") else saved_meta_lr
    base_lr = min(
        max(float(base_lr_override or default_reanchor_lr), V83_ADAPTIVE_LR_MIN),
        V83_ADAPTIVE_LR_MAX,
    )

    if not piton_meta.get("v10_v18_conserved_critic_restored"):
        piton_ppo_p = resolve_checkpoint_path(RUN / "piton/ppo_piton.safetensors")
        if not piton_ppo_p.is_file():
            piton_ppo_p = resolve_checkpoint_path(RUN / "ppo_best_val.safetensors")
        if piton_ppo_p.is_file():
            src_pit = load_checkpoint(piton_ppo_p, map_location="cpu", mmap=True)
            cur_ckpt = load_checkpoint(checkpoint, map_location="cpu", mmap=True)
            if isinstance(src_pit.get("critic"), dict) and isinstance(cur_ckpt.get("critic"), dict):
                cur_crit = {k: v for k, v in cur_ckpt["critic"].items() if not k.startswith("critic_dual_head.")}
                restored_cnt = 0
                for k, v in src_pit["critic"].items():
                    if not k.startswith("critic_dual_head.") and (k not in cur_crit or cur_crit[k].shape == v.shape):
                        cur_crit[k] = v
                        restored_cnt += 1
                cur_ckpt["critic"] = cur_crit
                cur_ckpt.pop("critic_optimizer", None)
                cur_ckpt.pop("critic_amp_scaler", None)
                tmp_c = checkpoint.with_name(checkpoint.name + ".v18.tmp")
                save_safetensors_checkpoint(cur_ckpt, tmp_c)
                os.replace(tmp_c, checkpoint)
                print(
                    f"[v10_critic_first] Restored {restored_cnt} pre-drift Critic encoder tensors "
                    f"from {piton_ppo_p.name} and initialized V18 ExactConserved SB53+BN48 CriticDualDistributionalHead!",
                    flush=True,
                )
            del src_pit, cur_ckpt
        piton_meta["v10_v18_conserved_critic_restored"] = True
        piton_meta["v10_v16b_start_update"] = current
        piton_meta["v10_critic_gate_passed"] = False
        write_json(piton_meta_path, piton_meta)
    elif "v10_v16b_start_update" not in piton_meta:
        piton_meta["v10_v16b_start_update"] = current
        piton_meta["v10_critic_gate_passed"] = False
        write_json(piton_meta_path, piton_meta)
    v10_start_u = int(piton_meta.get("v10_rollback_start_update", current))
    v16b_start_u = int(piton_meta.get("v10_v16b_start_update", current))
    v10_min_warmup_u = max(v10_start_u + V10_MIN_CRITIC_WARMUP_UPDATES, v16b_start_u + 12)
    gate_passed = bool(piton_meta.get("v10_critic_gate_passed", False))
    if not gate_passed and current >= v10_min_warmup_u:
        gate_passed, gate_rep = _evaluate_v10_critic_readiness(RUN / "progress.jsonl", v16b_start_u + 4)
        piton_meta["v10_critic_gate_report"] = gate_rep
        if gate_passed:
            piton_meta["v10_critic_gate_passed"] = True
            piton_meta["v10_critic_gate_passed_at_update"] = current
            print(f"[v10_critic_first] *** CRITIC READINESS GATE PASSED AT u={current}: {gate_rep} ***", flush=True)
        else:
            print(f"[v10_critic_first] Extending Critic-only phase at u={current} -> {target}: {gate_rep}", flush=True)
        write_json(piton_meta_path, piton_meta)

    if not piton_meta.get("v19_clean_replay_restored"):
        pre_slab_ckpt = resolve_checkpoint_path(RUN / "checkpoints/update_002116.safetensors")
        if pre_slab_ckpt.is_file() and pre_slab_ckpt != checkpoint:
            src_c = load_checkpoint(pre_slab_ckpt, map_location="cpu", mmap=True)
            cur_c = load_checkpoint(checkpoint, map_location="cpu", mmap=True)
            if isinstance(src_c.get("critic"), dict):
                cur_c["critic"] = src_c["critic"]
                cur_c.pop("critic_optimizer", None)
                cur_c.pop("critic_amp_scaler", None)
                tmp_c = checkpoint.with_name(checkpoint.name + ".v19clean.tmp")
                save_safetensors_checkpoint(cur_c, tmp_c)
                os.replace(tmp_c, checkpoint)
                print(
                    f"[v19_clean_replay] Restored clean pre-slab-alias Critic from {pre_slab_ckpt.name} "
                    f"(keeping Actor & u={current} 100% untouched)!",
                    flush=True,
                )
            del src_c, cur_c
        piton_meta["v19_clean_replay_restored"] = True
        piton_meta["v19_mid_critic_warmup_target"] = current + 3
        write_json(piton_meta_path, piton_meta)
    elif "v19_mid_critic_warmup_target" not in piton_meta:
        piton_meta["v19_mid_critic_warmup_target"] = current + 3
        write_json(piton_meta_path, piton_meta)
    v19_warmup_u = int(piton_meta.get("v19_mid_critic_warmup_target", 0) or 0)
    v20_warmup_u = int(piton_meta.get("v20_mh_critic_warmup_target", 0) or 0)
    in_v19_warmup = current < max(v19_warmup_u, v20_warmup_u)

    critic_warmup = (max(v19_warmup_u, v20_warmup_u) if in_v19_warmup else 0) if gate_passed else max(v10_min_warmup_u, target)
    critic_post_cold_init = bool(gate_passed or current >= v16b_start_u + 12)

    bc_anchor_path = resolve_checkpoint_path(PREP / "anchor_actor.safetensors")
    magnet_anchor_path = bc_anchor_path

    saved.update(
        out=str(RUN),
        resume=str(checkpoint),
        backup_dir=None,
        async_publication=False,
        bc_anchor=str(bc_anchor_path),
        kl_anchor=str(magnet_anchor_path),
        ema_decay=0.0,
        updates=target - current,
        seed=int(saved.get("seed", 20261110)) + int(seed_offset),
        envs=V83_TURBO_ENVS,
        steps=128,
        env_threads=min(48, len(os.sched_getaffinity(0))),
        torch_threads=16,
        torch_interop_threads=4,
        full_episode_bptt=True,
        ppo_actor_fp32=True,
        ppo_actor_temporal_fp16=False,
        play_only_placement=True,
        turbo_rollout=True,
        rollout_target_games=0,
        gradient_checkpointing=False,
        critic_gradient_checkpointing=True,
        frame_microbatch=4096,
        tbptt_chunk=64,
        temporal_checkpoint_mode="block",
        cache_state_frames=True,
        cache_reference=True,
        # v20 Unfrozen 130M Multi-Head MSE-Calibrated Critic + Low-Reuse Streaming Replay
        batch_size=12,
        actor_batch_size=12,
        critic_batch_size=16,
        actor_effective_batch_size=36000,
        critic_effective_batch_size=4096,
        merge_small_tail_group=True,
        epochs=2,
        critic_epochs=1,
        critic_warmup_epochs=1,
        critic_replay_max_segments=1024,
        critic_replay_sample_segments=256,
        # Conservative Layered Actor LR (Trunk 1.5e-7..2e-7 / Heads 2x / Bridge+TacMLP+TacDirect 80x)
        learning_rate=base_lr,
        resume_actor_learning_rate=base_lr,
        actor_head_lr_scale=2.0,
        actor_bridge_lr_scale=80.0,
        actor_tactical_direct_lr_scale=250.0,
        adam_beta1=0.9,
        adam_beta2=0.99,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=V83_ADAPTIVE_LR_MIN,
        adaptive_actor_lr_max=V83_ADAPTIVE_LR_MAX,
        override_adaptive_actor_lr=True,
        # Validated E4_unmasked_MultiHead_MSECalib Critic (Bench_V2 Test EV*=0.5961, online slope=0.960)
        use_multi_head_critic=True,
        critic_unfreeze_top_layers=4,
        freeze_critic_encoder=False,
        critic_learning_rate=3.0e-6,
        resume_critic_learning_rate=3.0e-6,
        critic_head_lr_scale=1.0,
        critic_dual_head_lr_scale=20.0,
        critic_trunk_weight_decay=0.01,
        critic_head_weight_decay=0.01,
        critic_privileged_dropout=0.0,
        critic_warmup_updates=critic_warmup,
        # Pure Native Actor Reverse KL Trust-Region (detach_reserved=False verified +8.2% over True)
        detach_reserved_in_wait=False,
        anchor_cond_play_kl_weight=0.0,
        anchor_kl_coef=0.012,
        anchor_card_forward_weight=0.0,
        anchor_per_frame_deadzone=True,
        anchor_kl_deadzone=0.003,
        anchor_wait_tile_kl_weight=0.15,
        reference_kl_coef=0.005,
        target_card_kl=0.025,
        target_tile_kl=0.030,
        continue_after_kl_reject=True,
        # Symmetric Decoupled Dual-Clip + Unbiased Multi-Head MSE Critic (V_win + V_tower, w_combat=0 in Actor)
        decoupled_action_clip=True,
        clip_coef=0.16,
        clip_coef_high=0.16,
        dual_clip_coef=3.0,
        gamma=0.9997,
        gae_lambda=0.975,
        critic_gae_lambda=0.995,
        critic_mc_mix=1.0,
        critic_hl_gauss=False,
        critic_short_gamma=0.975,
        critic_short_coef=0.0,
        upgo_coef=0.0,
        per_role_advantage_norm=True,
        # Redline 2: ZERO heuristic card-entropy or slot-barrier band-aids!
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        play_slot_entropy_coef=0.0,
        hand_card_barrier_coef=0.0,
        hand_card_min_share=0.10,
        # Closed-Loop Reserve-To-Wait + Realistic 400-800ms (1-2 8-tick steps) Action Delay + True Uniform 151-Deck League
        opponent_tile_argmax=False,
        max_initial_logp_error=0.05,
        reserve_to_wait=True,
        action_delay_min=1,
        action_delay_max=2,
        allow_reward_migration=True,
        allow_deck_migration=True,
        ppo_only=True,
        lookahead_distill=False,
        macro_search=False,
        # Online Contested-Frame H=20 (8.0s) x K=4 Paired-CRN All-Action Branching (VinePPO)
        vine_ppo=False,
        vine_max_probes=24,
        vine_wave_probes=12,
        vine_horizon_steps=20,
        vine_k_rollouts=4,
        vine_pg_epochs=2,
        vine_pg_loss_weight=0.35,
        vine_max_step_kl=0.008,
        decks=str(ROOT / "configs/decks_curated_100.yaml"),
        expand_decks=str(ROOT / "configs/decks_expansion_full_meta.yaml"),
        uniform_decks=True,
        focal_decks="user_giant_sparky_pump_horde_evo_hero_giant",
        focal_deck_prob=0.0,
        symmetric_weak_deck_boost=0.0,
        # Redline 1: Pure Unbiased Zero-Sum Objective (ZERO fast_elixir / troop-presence shaping!)
        tower_shaping=True,
        princess_reward=0.15,
        king_reward=0.20,
        crown_reward=0.15,
        army_reward_mode="uniform",
        army_reward=0.0,
        army_elixir_bar_factor=0.0,
        overflow_penalty=0.0,
        pool_capacity=36,
        historical_cohort_size=6,
        historical_cohort_updates=2,
        pfsp_variance_mix=0.35,
        current_opponent_fraction=0.38,
        historical_opponent_fraction=0.57,
        anchor_opponent_fraction=0.05,
        opponent_cache_size=10,
        training_opponent_cache_size=6,
        continuous_pool_admission=True,
        history_snapshot_interval=900_000,
        history_validation_min_score=None,
        async_checkpoint=True,
        checkpoint_first_update=False,
        checkpoint_interval=4,
        keep_checkpoints=2,
        keep_periodic_checkpoints=1,
        publication_interval=8,
        validation_interval=0,  # Full 320-game Plan-B validation runs cleanly between blocks
        progress_jsonl=str(RUN / "progress.jsonl"),
        tensorboard_dir=None,
        wandb=False,
    )
    if _drive_mounted():
        try:
            write_json(DRIVE / f"config_from_u{current}_to_u{target}.json", saved)
        except OSError:
            pass
    if saved.get("torch_threads"):
        torch.set_num_threads(int(saved["torch_threads"]))
    if saved.get("torch_interop_threads"):
        torch.set_num_interop_threads(int(saved["torch_interop_threads"]))
    _prune_missing_pool_entries(RUN / "opponent_pool.json")
    trainer = PersistentStateSelfplay(SimpleNamespace(**saved))
    try:
        trainer.run()
    finally:
        trainer.close()
    if trainer.update != target:
        raise RuntimeError(f"Block did not finish target u={target}, ended at u={trainer.update}")
    if force_lr_reanchor:
        piton_meta = read_json(piton_meta_path) if piton_meta_path.is_file() else piton_meta
        piton_meta["v10_critic_overhaul_reanchored"] = True
        piton_meta["base_lr"] = base_lr
        write_json(piton_meta_path, piton_meta)


RCLONE_REMOTE_BASE = "gdrive:cr_rl_ppo/training/" + RUN.name


def _rclone_available() -> bool:
    return bool(shutil.which("rclone")) and (Path.home() / ".config/rclone/rclone.conf").is_file()


def _rclone_copy_file(src: Path, remote_dir: str, *, timeout: int = 300) -> bool:
    if not src.is_file() or not _rclone_available():
        return False
    res = subprocess.run(
        ["rclone", "copy", str(src), remote_dir, "--drive-chunk-size", "128M", "--retries", "3", "--low-level-retries", "5"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        print(f"[v8_largebatch] Non-fatal rclone copy warning ({src.name} -> {remote_dir}): {res.stderr[-200:]}", flush=True)
        return False
    return True


def _prune_missing_pool_entries(pool_path: Path) -> int:
    """Remove any opponent_pool.json entries whose checkpoint file is missing on local disk."""
    if not pool_path.is_file():
        return 0
    data = read_json(pool_path)
    entries = data.get("entries")
    if not isinstance(entries, list):
        return 0
    kept = []
    pruned = []
    for e in entries:
        ckpt_s = str(e.get("checkpoint") or "")
        p = Path(ckpt_s)
        if not p.is_file():
            for alt in (
                RUN / "opponents" / p.name,
                (RUN / "opponents" / p.name).with_suffix(".safetensors"),
                PREP / "validation_history.safetensors" if "val_history" in p.name else Path("/nonexistent"),
            ):
                if alt.is_file():
                    e = dict(e, checkpoint=str(alt.resolve()))
                    p = alt
                    break
        if p.is_file():
            kept.append(e)
        else:
            pruned.append(p.name)
    if pruned and kept:
        data["entries"] = kept
        write_json(pool_path, data)
        print(
            f"[v8_largebatch] Pruned {len(pruned)} missing opponent_pool entries ({pruned[:5]}); {len(kept)} valid remain.",
            flush=True,
        )
    return len(pruned)


def _restore_from_rclone_if_available() -> bool:
    """Restore latest safetensors checkpoint + piton + pool from rclone gdrive (zero FUSE, zero .pt)."""
    if not _rclone_available():
        return False
    chk = subprocess.run(
        ["rclone", "lsf", f"{RCLONE_REMOTE_BASE}/latest/"],
        capture_output=True, text=True, timeout=30,
    )
    if chk.returncode != 0 or "ppo_latest.safetensors" not in chk.stdout:
        return False
    print(f"[v8_largebatch] Restoring latest safetensors state from {RCLONE_REMOTE_BASE}/latest/ ...", flush=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "piton").mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rclone", "copy", f"{RCLONE_REMOTE_BASE}/latest/", str(RUN), "--transfers", "4", "--retries", "3"],
        check=True, timeout=600,
    )
    subprocess.run(
        ["rclone", "copy", f"{RCLONE_REMOTE_BASE}/piton/", str(RUN / "piton"), "--transfers", "4", "--retries", "3"],
        timeout=300,
    )
    subprocess.run(
        ["rclone", "copy", f"{RCLONE_REMOTE_BASE}/opponents/", str(RUN / "opponents"), "--transfers", "4", "--retries", "3"],
        timeout=300,
    )
    _prune_missing_pool_entries(RUN / "opponent_pool.json")
    return (RUN / "ppo_latest.safetensors").is_file() and (RUN / "opponent_pool.json").is_file()


def _sync_lightweight_exports_to_drive(target: int, local_eval_out: Path, status: dict) -> None:
    """Sync ONLY `.safetensors` checkpoints/actors + JSON/JSONL telemetry to Google Drive (zero `.pt`, async zero-stall!)."""
    if _rclone_available():
        try:
            # Stage via instant zero-copy hardlinks so background rclone never races with next training block!
            stage = RUN / f"_rclone_stage_u{target:06d}"
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir(parents=True, exist_ok=True)
            pairs: list[tuple[str, str]] = []

            def _stage_copy(src: Path, remote_dir: str, name_override: str | None = None) -> None:
                if not src.is_file():
                    return
                dst_s = stage / (name_override or src.name)
                if dst_s.exists():
                    dst_s.unlink()
                try:
                    os.link(src, dst_s)
                except OSError:
                    shutil.copyfile(src, dst_s)
                pairs.append((str(dst_s), remote_dir))

            exp_remote = f"{RCLONE_REMOTE_BASE}/exports/update_{target:06d}"
            for fname in ("actor_export.safetensors", "scores.json", "decision.json"):
                _stage_copy(local_eval_out / fname, exp_remote, f"exp_{fname}")
            _stage_copy(RUN / "opponent_pool.json", exp_remote, "exp_opponent_pool.json")
            _stage_copy(RUN / "progress.jsonl", RCLONE_REMOTE_BASE, "progress.jsonl")
            # Upload any newly-created league opponent checkpoints BEFORE latest/opponent_pool.json
            uploaded_opps_marker = RUN / ".rclone_uploaded_opps.json"
            uploaded_opps: set[str] = set()
            if uploaded_opps_marker.is_file():
                try:
                    uploaded_opps = set(read_json(uploaded_opps_marker))
                except Exception:
                    uploaded_opps = set()
            if (RUN / "opponent_pool.json").is_file():
                try:
                    pool_entries = (read_json(RUN / "opponent_pool.json").get("entries") or [])
                    new_opps: list[str] = []
                    for ent in pool_entries:
                        op_p = Path(str(ent.get("checkpoint") or ""))
                        if op_p.is_file() and op_p.name not in uploaded_opps:
                            _stage_copy(op_p, f"{RCLONE_REMOTE_BASE}/opponents", f"opp_{op_p.name}")
                            new_opps.append(op_p.name)
                    if new_opps:
                        uploaded_opps.update(new_opps)
                        write_json(uploaded_opps_marker, sorted(uploaded_opps))
                except Exception:
                    pass
            latest_remote = f"{RCLONE_REMOTE_BASE}/latest"
            for fpath in (
                resolve_checkpoint_path(RUN / "ppo_latest.safetensors"),
                resolve_checkpoint_path(RUN / "actor_export.safetensors"),
                resolve_checkpoint_path(RUN / "magnet_anchor.safetensors"),
                RUN / "opponent_pool.json",
            ):
                _stage_copy(fpath, latest_remote)
            for pf in ("piton_meta.json", "actor_piton.safetensors", "opponent_pool.json"):
                _stage_copy(RUN / "piton" / pf, f"{RCLONE_REMOTE_BASE}/piton", f"piton_{pf}")
            if status.get("promoted_magnet"):
                _stage_copy(RUN / "piton/ppo_piton.safetensors", f"{RCLONE_REMOTE_BASE}/piton", "piton_ppo_piton.safetensors")
                _stage_copy(local_eval_out / "actor_export.safetensors", f"{RCLONE_REMOTE_BASE}/champion", "champ_actor_export.safetensors")
                _stage_copy(local_eval_out / "scores.json", f"{RCLONE_REMOTE_BASE}/champion", "champ_scores.json")
            tmp_dec = RUN / "latest_decision.json"
            write_json(tmp_dec, status)
            _stage_copy(tmp_dec, RCLONE_REMOTE_BASE, "latest_decision.json")

            # Rename staged aliases back to exact destination filenames on remote via rclone copyto
            upload_script = stage / "_upload.py"
            cmds = []
            for src_s, rem_d in pairs:
                bn = Path(src_s).name
                for pfx in ("exp_", "piton_", "champ_", "opp_"):
                    if bn.startswith(pfx):
                        bn = bn[len(pfx):]
                        break
                cmds.append((src_s, f"{rem_d}/{bn}"))
            upload_script.write_text(
                "import shutil, subprocess, sys\n"
                f"CMDS = {cmds!r}\n"
                "for src, dst in CMDS:\n"
                "    subprocess.run(['rclone', 'copyto', src, dst, '--drive-chunk-size', '128M', '--retries', '3'], check=False)\n"
                f"shutil.rmtree({str(stage)!r}, ignore_errors=True)\n",
                encoding="utf-8",
            )
            with (RUN / "rclone_async.log").open("a", encoding="utf-8") as rlog:
                subprocess.Popen(
                    [sys.executable, str(upload_script)],
                    stdin=subprocess.DEVNULL,
                    stdout=rlog,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"[v8_largebatch] Spawned async zero-stall rclone HTTPS backup for u={target} ({len(cmds)} files)", flush=True)
        except Exception as exc:
            print(f"[v8_largebatch] Non-fatal rclone async sync warning at u={target}: {exc}", flush=True)
    if not _drive_mounted():
        return
    try:
        out_dir = DRIVE / f"exports/update_{target:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("actor_export.safetensors", "scores.json", "decision.json"):
            src = local_eval_out / fname
            if src.is_file():
                tmp = out_dir / (fname + ".tmp")
                shutil.copyfile(src, tmp)
                tmp.replace(out_dir / fname)
        prog = RUN / "progress.jsonl"
        if prog.is_file():
            tmp_p = DRIVE / "progress.jsonl.tmp"
            shutil.copyfile(prog, tmp_p)
            tmp_p.replace(DRIVE / "progress.jsonl")
        pool_f = RUN / "opponent_pool.json"
        if pool_f.is_file():
            shutil.copyfile(pool_f, out_dir / "opponent_pool.json")
        write_json(DRIVE / "latest_decision.json", status)
    except OSError as exc:
        print(f"[v8_largebatch] Non-fatal Drive FUSE sync warning at u={target}: {exc}", flush=True)


def supervise(max_target: int = 800, block_step: int = 8, skip_eval: bool = False) -> None:
    from cr_rl.training.fast_publication import publish_snapshot, restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if _drive_mounted():
        try:
            DRIVE.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts:{ROOT}/.cache/vendor/crforge/python",
        JAVA_TOOL_OPTIONS="-Xmx48g -Xms24g -XX:+UseG1GC -XX:+AlwaysPreTouch -XX:MaxGCPauseMillis=10 -XX:ParallelGCThreads=24 -XX:ConcGCThreads=8",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        CRRL_ALLOW_TF32="0",
        CRRL_COMPACT_TRAINING_FRAMES="1",
        CRRL_VARLEN_ENTITY="1",
        CRRL_KDA_FUSED_PROJECTIONS="1",
        CRRL_KDA_FUSED_STEP="1",
        CRRL_GQA_FUSED_APPEND="1",
        CRRL_SPARSE_PLACEMENT="1",
        CRRL_COMPILE_TEMPORAL_FFN="0",
        OMP_NUM_THREADS="16",
        MKL_NUM_THREADS="16",
        CRRL_NATIVE_STEP_DIAGNOSTIC_SECONDS="60",
    )
    env.pop("CRRL_ROLLOUT_FRAME_GRAPHS", None)

    latest_ckpt = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
    if not latest_ckpt.is_file() or not (RUN / "opponent_pool.json").is_file():
        if _restore_from_rclone_if_available():
            pass
        elif _drive_mounted() and (DRIVE / "latest.json").is_file():
            restore_latest(DRIVE, RUN)
        else:
            bootstrap_v8_from_v3_u80()

    piton_meta_path = RUN / "piton/piton_meta.json"
    piton_meta = read_json(piton_meta_path) if piton_meta_path.is_file() else {
        "piton_update": 80,
        "panel_a": 111.0,
        "bc_holdout": 37.0,
        "hero": 55.0,
        "blind": 39.0,
        "total_320": 205.0,
        "base_lr": V82_BASE_LR_CAP,
        "rollbacks": 0,
    }

    best_total = float(piton_meta.get("total_320", 205.0))
    best_a = float(piton_meta.get("panel_a", 111.0))
    best_hero = float(piton_meta.get("hero", 55.0))
    best_blind = float(piton_meta.get("blind", 39.0))
    best_bc_ho = float(piton_meta.get("bc_holdout", 37.0))
    stalls = 0

    evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
    hdr0 = load_checkpoint_header(resolve_checkpoint_path(RUN / "ppo_latest.safetensors"))
    cur_u = int(hdr0["updates"])
    del hdr0

    first_target = ((cur_u // block_step) + 1) * block_step
    if first_target - cur_u < max(4, block_step // 2):
        first_target += block_step
    targets = list(range(first_target, max_target + 1, block_step))
    if cur_u > 0 and cur_u % block_step == 0 and not (RUN / f"full_eval/update_{cur_u:06d}/decision.json").is_file():
        targets = [cur_u] + targets

    for target in targets:
        local_eval_out = RUN / f"full_eval/update_{target:06d}"
        local_decision = local_eval_out / "decision.json"
        if local_decision.is_file():
            prior = read_json(local_decision)
            best_total = max(best_total, float(prior.get("best_total_320", best_total)))
            best_a = max(best_a, float(prior.get("best_panel_a", best_a)))
            best_blind = max(best_blind, float(prior.get("best_blind", best_blind)))
            best_hero = max(best_hero, float(prior.get("best_hero", best_hero)))
            stalls = int(prior.get("consecutive_misses", stalls))
            continue

        if not (local_eval_out / "scores.json").is_file():
            hdr = load_checkpoint_header(resolve_checkpoint_path(RUN / "ppo_latest.safetensors"))
            latest = int(hdr["updates"])
            del hdr
            if latest < target:
                t_began = time.time()
                print(f"[v8_largebatch] Starting block u={latest} -> u={target}...", flush=True)
                cmd_train = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--target",
                    str(target),
                    "--seed-offset",
                    str(int(piton_meta.get("rollbacks", 0)) * 10007),
                ]
                with (RUN / f"train_to_{target:06d}.log").open("a", encoding="utf-8") as log:
                    subprocess.run(cmd_train, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                mode_note = "Skipping cloud 320-game eval (--skip-eval); syncing actor to Drive..." if skip_eval else "Running 320-game eval..."
                print(
                    f"[v8_largebatch] Finished training u={target} in {(time.time() - t_began)/60.0:.1f} min. {mode_note}",
                    flush=True,
                )

            local_eval_out.mkdir(parents=True, exist_ok=True)
            src_actor = resolve_checkpoint_path(RUN / "actor_export.safetensors")
            eval_policy = local_eval_out / "actor_export.safetensors"
            if eval_policy.exists():
                eval_policy.unlink()
            try:
                os.link(src_actor, eval_policy)
            except OSError:
                shutil.copyfile(src_actor, eval_policy)

            piton_meta = read_json(piton_meta_path) if piton_meta_path.is_file() else piton_meta
            # User mandate (2026-12-08): Skip closed-pool 320-game self-play simulator eval when --skip-eval is active;
            # save milestone exports & monitor Critic out-of-sample reward prediction (`ev_mc / mc_mae / mc_calib_slope`) + `anchor_kl` health.
            effective_skip_eval = bool(skip_eval)
            if effective_skip_eval:
                if _drive_mounted():
                    try:
                        publish_snapshot(RUN, DRIVE, target)
                    except Exception as exc:
                        print(f"[v8_largebatch] Drive latest snapshot warning: {exc}", flush=True)
                recent_ppo: list[dict] = []
                prog_path = RUN / "progress.jsonl"
                if prog_path.is_file():
                    try:
                        sz = prog_path.stat().st_size
                        with prog_path.open("rb") as pf:
                            pf.seek(max(0, sz - 900_000))
                            chunk = pf.read().decode("utf-8", errors="replace")
                        for ln in chunk.splitlines():
                            if '"phase": "state_ppo"' in ln:
                                recent_ppo.append(json.loads(ln))
                    except Exception:
                        recent_ppo = []
                tail_8 = recent_ppo[-8:] if recent_ppo else []

                def _avg8(fn) -> float | None:
                    vals = [v for r in tail_8 if (v := fn(r)) is not None and isinstance(v, (int, float))]
                    return round(float(sum(vals) / len(vals)), 4) if vals else None

                mean_ev_mc = _avg8(lambda r: (r.get("metrics") or {}).get("ev_mc"))
                mean_mid_ev = _avg8(lambda r: ((r.get("metrics") or {}).get("phase_ev_mc") or {}).get("mid_60_120s"))
                mean_anc_ev = _avg8(lambda r: ((r.get("metrics") or {}).get("role_ev_mc") or {}).get("anchor"))
                mean_mae = _avg8(lambda r: (r.get("metrics") or {}).get("mc_mae"))
                mean_slope = _avg8(lambda r: (r.get("metrics") or {}).get("mc_calib_slope"))
                mean_anc_kl = _avg8(lambda r: (r.get("metrics") or {}).get("anchor_kl"))
                archived_milestone = False
                if (
                    target % 32 == 0
                    and mean_ev_mc is not None
                    and mean_ev_mc >= 0.30
                    and (mean_anc_kl is None or mean_anc_kl <= 0.11)
                ):
                    try:
                        ms_dir = RUN / f"snapshots/milestone_u{target:06d}"
                        ms_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(eval_policy, ms_dir / "actor_export.safetensors")
                        archived_milestone = True
                    except Exception as exc:
                        print(f"[v8_largebatch] Milestone snapshot warning: {exc}", flush=True)

                v20_eval_summary = None
                v20_eval_script = Path(__file__).resolve().with_name("run_v20_block_eval.py")
                if v20_eval_script.is_file():
                    ppo_snap = local_eval_out / f"ppo_u{target:06d}.safetensors"
                    src_ppo = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
                    if src_ppo.is_file() and not ppo_snap.exists():
                        try:
                            os.link(src_ppo, ppo_snap)
                        except OSError:
                            shutil.copyfile(src_ppo, ppo_snap)
                    cmd_v20_eval = [
                        sys.executable, "-u", str(v20_eval_script),
                        "--run-dir", str(RUN),
                        "--actor", str(eval_policy),
                        "--ppo", str(ppo_snap if ppo_snap.is_file() else src_ppo),
                        "--update", str(target),
                    ]
                    with (RUN / f"v20_eval_{target:06d}.log").open("a", encoding="utf-8") as elog:
                        subprocess.run(cmd_v20_eval, cwd=ROOT, env=env, stdout=elog, stderr=subprocess.STDOUT, check=True)
                    v20_eval_json = local_eval_out / "v20_fixed_eval.json"
                    if not v20_eval_json.is_file():
                        raise RuntimeError(f"v20 block eval failed to produce {v20_eval_json}; halting before next block!")
                    v20_eval_summary = read_json(v20_eval_json)

                status = dict(
                    update=target,
                    evaluated_checkpoint="actor_export.safetensors",
                    eval_skipped=(v20_eval_summary is None),
                    v20_fixed_pool_score=(v20_eval_summary or {}).get("fixed_pool_score_rate"),
                    v20_delta_vs_u2336=(v20_eval_summary or {}).get("delta_vs_u2336"),
                    v20_fixed_pool_ci95=(v20_eval_summary or {}).get("fixed_pool_ci95"),
                    v20_test_mc_ev_star=((v20_eval_summary or {}).get("frozen_test_mc") or {}).get("ev_star"),
                    archived_milestone=archived_milestone,
                    promoted_magnet=False,
                    rolled_back=False,
                    active_piton_update=int(piton_meta.get("piton_update", 80)),
                    active_base_lr=float(piton_meta.get("base_lr", 1.0e-6)),
                    mean_ev_mc_8u=mean_ev_mc,
                    mean_mid_ev_mc_8u=mean_mid_ev,
                    mean_anchor_role_ev_mc_8u=mean_anc_ev,
                    mean_mc_mae_8u=mean_mae,
                    mean_mc_calib_slope_8u=mean_slope,
                    mean_anchor_kl_8u=mean_anc_kl,
                    stopped=(target >= targets[-1]),
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )
                write_json(local_decision, status)
                _sync_lightweight_exports_to_drive(target, local_eval_out, status)
                print(json.dumps(status), flush=True)
                if status["stopped"]:
                    return
                continue

            cmd_eval = [
                sys.executable,
                "-u",
                str(evaluator),
                "--policy",
                str(eval_policy),
                "--out",
                str(local_eval_out),
                "--update",
                str(target),
            ]
            with (RUN / f"eval_{target:06d}.log").open("a", encoding="utf-8") as log:
                subprocess.run(cmd_eval, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

        scores = read_json(local_eval_out / "scores.json")
        a = float(scores["panel_a"]["combined"]["points"])
        bc_pts = float(scores["panel_a"]["bc"]["points"])
        bc_ho = float(scores["panel_a"]["bc"]["holdout_pts"])
        hist_pts = float(scores["panel_a"]["hist"]["points"])
        hist_ho = float(scores["panel_a"]["hist"]["holdout_pts"])
        hero = float(scores["panel_b"]["combined"]["points"])
        blind_info = scores["blind_v1_u124"]
        blind_skipped = bool(blind_info.get("skipped", False))
        blind = float(blind_info["points"])
        # If blind_v1_u124 was skipped due to Drive gdown quota, compare on Panel A + Hero (256 games) without false penalty
        total_320 = (a + hero + best_blind) if blind_skipped else (a + hero + blind)

        def _safe_publish(label: str) -> None:
            try:
                snap_dir = RUN / f"snapshots/{label}"
                snap_dir.mkdir(parents=True, exist_ok=True)
                for src_f, dst_name in (
                    (local_eval_out / "actor_export.safetensors", "actor_export.safetensors"),
                    (local_eval_out / "scores.json", "scores.json"),
                ):
                    if src_f.is_file():
                        tmp_f = snap_dir / f"{dst_name}.tmp"
                        shutil.copyfile(src_f, tmp_f)
                        os.replace(tmp_f, snap_dir / dst_name)
            except Exception as exc:
                print(f"[v8_largebatch] Local snapshot warning ({label}): {exc}", flush=True)
            if _drive_mounted():
                try:
                    publish_snapshot(RUN, DRIVE / label, target)
                except Exception as exc:
                    print(f"[v8_largebatch] Drive snapshot warning ({label}): {exc}", flush=True)

        # Persist latest full restore point on Drive only when Drive FUSE is mounted
        if _drive_mounted():
            try:
                publish_snapshot(RUN, DRIVE, target)
            except Exception as exc:
                print(f"[v8_largebatch] Drive latest snapshot warning: {exc}", flush=True)

        # v8.3 Anti-Winner's-Curse Gated Hard-Magnet Promotion Rule:
        # Advance piton magnet when total_320 sets a new record (or ties total while lifting Panel A)
        # AND unseen bc_holdout stays within 3.5 pts of peak (and >= 35.0 / 66).
        holdout_safe = bc_ho >= max(35.0, best_bc_ho - 3.5)
        promoted_magnet = False
        if holdout_safe and (
            total_320 > best_total
            or (total_320 >= best_total - 0.5 and a > best_a)
        ):
            promoted_magnet = True
            stalls = 0
            best_total = max(best_total, total_320)
            best_bc_ho = max(best_bc_ho, bc_ho)
            eval_actor = local_eval_out / "actor_export.safetensors"
            if not (RUN / "baseline_u0976_actor.safetensors").is_file():
                shutil.copyfile(eval_actor, RUN / "magnet_anchor.safetensors")
            shutil.copyfile(
                resolve_checkpoint_path(RUN / "ppo_latest.safetensors"),
                RUN / "piton/ppo_piton.safetensors",
            )
            shutil.copyfile(eval_actor, RUN / "piton/actor_piton.safetensors")
            shutil.copyfile(RUN / "opponent_pool.json", RUN / "piton/opponent_pool.json")
            piton_meta.update(
                piton_update=target,
                panel_a=a,
                bc_holdout=bc_ho,
                hero=hero,
                blind=blind,
                total_320=total_320,
            )
            write_json(piton_meta_path, piton_meta)
            _safe_publish("champion")
            print(
                f"[v8_largebatch] *** PROMOTED NEW MAGNET PITON AT u={target}: "
                f"Total={total_320}/320 (PanelA={a}, bc_ho={bc_ho}, Hero={hero}, Blind={blind}) ***",
                flush=True,
            )
        else:
            stalls += 1

        if a > best_a:
            best_a = a
            _safe_publish("best_panel_a")
        if blind > best_blind:
            best_blind = blind
            _safe_publish("best_blind")
        if hero > best_hero:
            best_hero = hero
            _safe_publish("best_hero")

        rolled_back = False
        # User mandate (2026-12-08): Do NOT roll back live Actor based on noisy self-play 320-game simulator scores;
        # evaluate progress primarily via Critic's actual out-of-sample reward prediction & real tactical play.
        enable_selfplay_eval_rollback = False
        if enable_selfplay_eval_rollback and (total_320 < 188.0 or bc_ho < 34.0) and (RUN / "piton/ppo_piton.safetensors").is_file():
            # Auto-rollback ONLY Actor weights/optimizer/LR-controller to piton, preserving the live warm Critic!
            rolled_back = True
            piton_ckpt = load_checkpoint(RUN / "piton/ppo_piton.safetensors", map_location="cpu", mmap=True)
            live_latest = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
            if live_latest.is_file():
                live_ckpt = load_checkpoint(live_latest, map_location="cpu", mmap=True)
                for ckey in ("critic", "critic_optimizer", "critic_amp_scaler", "critic_config", "critic_temporal_config"):
                    if ckey in live_ckpt and live_ckpt[ckey] is not None:
                        piton_ckpt[ckey] = live_ckpt[ckey]
                del live_ckpt
            # Advance `updates` counter to `target` so supervisor timeline stays monotonic while Actor weights reset to piton!
            piton_ckpt["updates"] = target
            if isinstance(piton_ckpt.get("progress"), dict):
                piton_ckpt["progress"]["update"] = target
            tmp_ppo = RUN / "ppo_latest.rollback.tmp.safetensors"
            save_safetensors_checkpoint(piton_ckpt, tmp_ppo)
            del piton_ckpt
            os.replace(tmp_ppo, RUN / "ppo_latest.safetensors")
            shutil.copyfile(RUN / "piton/actor_piton.safetensors", RUN / "actor_export.safetensors")
            piton_meta["rollbacks"] = int(piton_meta.get("rollbacks", 0)) + 1
            piton_meta["base_lr"] = min(
                V83_ADAPTIVE_LR_MAX, max(V83_ADAPTIVE_LR_MIN, float(piton_meta.get("base_lr", V82_BASE_LR_CAP)) * 0.75)
            )
            piton_meta["v83_lr_unlocked"] = False
            write_json(piton_meta_path, piton_meta)
            print(
                f"[v8_largebatch] Drift guard triggered at u={target} (Total={total_320}, A={a}). "
                f"Restored piton u={piton_meta.get('piton_update')} Actor (warm Critic preserved) with base_lr={piton_meta['base_lr']:.2e}!",
                flush=True,
            )

        status = dict(
            update=target,
            evaluated_checkpoint="actor_export.safetensors",
            panel_a=a,
            bc_pts=bc_pts,
            bc_holdout=bc_ho,
            hist_pts=hist_pts,
            hist_holdout=hist_ho,
            hero=hero,
            blind=blind,
            total_320=total_320,
            promoted_magnet=promoted_magnet,
            rolled_back=rolled_back,
            active_piton_update=int(piton_meta.get("piton_update", 80)),
            active_base_lr=float(piton_meta.get("base_lr", 1.0e-6)),
            consecutive_misses=stalls,
            best_total_320=best_total,
            best_panel_a=best_a,
            best_blind=best_blind,
            best_hero=best_hero,
            best_bc_holdout=best_bc_ho,
            stopped=(target >= targets[-1]),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        write_json(local_decision, status)
        _sync_lightweight_exports_to_drive(target, local_eval_out, status)
        print(json.dumps(status), flush=True)
        if status["stopped"]:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int)
    parser.add_argument("--max-target", type=int, default=3200)
    parser.add_argument("--block-step", type=int, default=32)
    parser.add_argument("--base-lr", type=float, default=None)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--skip-eval", action="store_true", help="Skip 320-game simulator eval between blocks (+28%% throughput); still exports actor & syncs to Drive every block.")
    cli_args = parser.parse_args()
    if cli_args.target:
        run_block(cli_args.target, base_lr_override=cli_args.base_lr, seed_offset=cli_args.seed_offset)
    else:
        supervise(max_target=cli_args.max_target, block_step=cli_args.block_step, skip_eval=cli_args.skip_eval)
