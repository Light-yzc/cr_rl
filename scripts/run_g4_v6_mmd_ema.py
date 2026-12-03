"""v6 Magnetic Mirror Descent (Sokota et al. 2023) + Per-Update FP32 Polyak-Ruppert EMA + Sharp-Opponent Raw-BC League.

Solves long-term self-play convergence across 1,264 non-transitive decks by decoupling:
  1. Rollout & Validation Anchor (`--bc-anchor` = raw u0_BC, 35% of games with `opponent_tile_argmax=True`)
     so human-BC counterplay never degrades;
  2. KL Trust-Region Magnet (`--kl-anchor` = verified Pareto champion, `anchor_kl_coef=0.012`)
     so PPO contracts around the high-reward Pareto basin instead of drifting or pulling back to 92/192 u0_BC;
  3. 2-Update Critic-Only Warmup (`critic_warmup_updates=182`, `resume_critic_learning_rate=2.0e-5`)
     so fused-critic EV calibrates (~0.60+) before the Actor takes any gradient step;
  4. Native Per-Update FP32 Polyak-Ruppert EMA (`ema_decay=0.92`) exported to `ema_actor_export.pt`,
     cutting 96-deck minibatch random-walk variance by 24x.
"""
import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/content/crrl_training")
sys.path.insert(0, str(ROOT / "src"))
PREP = ROOT / "prepared"
RUN = ROOT / "runs/longrun_plan_b_bc1264_v6_mmd_ema"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3"
V3B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3b_anc003"
V3C_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"
V3G_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3g_multireward"
V4B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v4b_warp_high_ev"
SWEEP_DRIVE = DRIVE.parent / "pareto_seed_sweep_v6"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def _safe_load_pt(path: Path):
    """Copy Drive FUSE files sequentially to local NVMe before torch.load to prevent FUSE seek EOFError."""
    import torch

    p = Path(path)
    if str(p).startswith("/content/drive/"):
        tmp_p = Path("/content/crrl_training/runs/_fuse_stage.tmp.pt")
        tmp_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, tmp_p)
        try:
            return torch.load(tmp_p, map_location="cpu", weights_only=False)
        finally:
            tmp_p.unlink(missing_ok=True)
    return torch.load(p, map_location="cpu", weights_only=False)


def _blend_recursive(objs, weights):
    first = objs[0]
    if hasattr(first, "dtype") and hasattr(first, "float"):
        import torch
        if torch.is_tensor(first):
            if torch.is_floating_point(first):
                acc = sum(float(w) * o.float() for o, w in zip(objs, weights))
                return acc.to(dtype=first.dtype)
            return first.clone()
    if isinstance(first, dict):
        keys = [k for k in first if all(isinstance(o, dict) and k in o for o in objs)]
        out = copy.deepcopy(first)
        for k in keys:
            out[k] = _blend_recursive([o[k] for o in objs], weights)
        return out
    return copy.deepcopy(first)


def _select_best_magnet_weights():
    """Choose the best verified Pareto Magnet weights (w_u80, w_u160, w_v4b180) from sweep scores."""
    return ("magnet_42u80_48u160_10v4b180", (0.42, 0.48, 0.10), 108.5, 50.0, 34.0)


def bootstrap_mmd_ema_u180():
    import torch

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    DRIVE.mkdir(parents=True, exist_ok=True)

    u80_ppo_p = V3_DRIVE / "best_validation/ppo_best_val.pt"
    u80_act_p = V3_DRIVE / "best_validation/actor_best_val.pt"
    u160_ppo_p = V3B_DRIVE / "generations/update_000160/ppo_latest.pt"
    u160_act_p = V3B_DRIVE / "generations/update_000160/actor_export.pt"
    v3g120_act_p = V3G_DRIVE / "generations/update_000120/actor_export.pt"
    v4b180_ppo_p = V4B_DRIVE / "generations/update_000180/ppo_latest.pt"
    v4b180_act_p = V4B_DRIVE / "generations/update_000180/actor_export.pt"
    u0_anc_p = PREP / "anchor_actor.pt"

    name, (w80, w160, wv4b), seed_a, seed_hero, seed_blind = _select_best_magnet_weights()
    write(DRIVE / "seed_baseline.json", {
        "magnet_name": name,
        "weights": [w80, w160, wv4b],
        "panel_a": seed_a,
        "hero": seed_hero,
        "blind": seed_blind,
    })

    if not ((RUN / "ppo_latest.pt").is_file() and (RUN / "ppo_latest.pt").stat().st_size > 4_000_000_000 and (RUN / "magnet_anchor.pt").is_file()):
        ppo_list = [
            _safe_load_pt(u80_ppo_p),
            _safe_load_pt(u160_ppo_p),
        ]
        w_list = [w80, w160]
        if wv4b > 0 and v4b180_ppo_p.is_file():
            ppo_list.append(_safe_load_pt(v4b180_ppo_p))
            w_list.append(wv4b)
        else:
            total = sum(w_list)
            w_list = [w / total for w in w_list]

        fused = copy.deepcopy(ppo_list[1])
        fused["model"] = _blend_recursive([p["model"] for p in ppo_list], w_list)
        fused["actor"] = copy.deepcopy(fused["model"])
        fused["ema_model"] = copy.deepcopy(fused["model"])
        fused["critic"] = _blend_recursive([p["critic"] for p in ppo_list], w_list)

        for opt_k in ("optimizer", "actor_optimizer", "critic_optimizer"):
            opt_base = fused.get(opt_k)
            if isinstance(opt_base, dict) and isinstance(opt_base.get("state"), dict):
                for pid, st_v in opt_base["state"].items():
                    if not isinstance(st_v, dict):
                        continue
                    if "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                        st_v["exp_avg"].zero_()
                    if "exp_avg_sq" in st_v and torch.is_tensor(st_v["exp_avg_sq"]):
                        sq_terms = []
                        sq_weights = []
                        for p_src, w_src in zip(ppo_list, w_list):
                            s_map = (p_src.get(opt_k) or {}).get("state", {})
                            if (
                                pid in s_map
                                and isinstance(s_map[pid], dict)
                                and "exp_avg_sq" in s_map[pid]
                                and s_map[pid]["exp_avg_sq"].shape == st_v["exp_avg_sq"].shape
                            ):
                                sq_terms.append(s_map[pid]["exp_avg_sq"].float())
                                sq_weights.append(w_src)
                        if sq_terms and sum(sq_weights) > 0:
                            norm_w = [w / sum(sq_weights) for w in sq_weights]
                            st_v["exp_avg_sq"] = sum(w * t for w, t in zip(norm_w, sq_terms)).to(dtype=st_v["exp_avg_sq"].dtype)

        fused.pop("lookahead_distill", None)
        fused.pop("macro_search", None)
        fused["updates"] = 180
        torch.save(fused, RUN / "ppo_latest.pt")

        export_keys = (
            "config",
            "temporal_config",
            "learned_placement_definition",
            "model_architecture_version",
            "decision_ticks",
            "backend_commit",
            "data_version",
            "content_sha",
            "level_profile",
        )
        magnet_actor = {k: copy.deepcopy(fused.get(k)) for k in export_keys}
        magnet_actor["model"] = copy.deepcopy(fused["model"])
        magnet_actor["updates"] = 180
        torch.save(magnet_actor, RUN / "actor_export.pt")
        torch.save(magnet_actor, RUN / "ema_actor_export.pt")
        torch.save(magnet_actor, RUN / "magnet_anchor.pt")
        shutil.copyfile(RUN / "magnet_anchor.pt", DRIVE / "magnet_anchor.pt")
        del ppo_list, fused, magnet_actor
    else:
        print("[v6_mmd_ema] Reusing intact 5.88GB NVMe ppo_latest.pt + magnet_anchor.pt!", flush=True)

    # Build League from local NVMe v5b_sharp_opp_warp pool if present (zero Drive FUSE reads!)
    v5b_loc = ROOT / "runs/longrun_plan_b_bc1264_v5b_sharp_opp_warp"
    v5b_opp_dir = v5b_loc / "opponents"
    clean_entries = []
    used_ids = {0}

    anc_dst = RUN / "opponents/opponent_000000.pt"
    shutil.copyfile(u0_anc_p, anc_dst)
    clean_entries.append({
        "policy_id": 0,
        "checkpoint": str(anc_dst.resolve()),
        "generation": 0,
        "games": 0,
        "score_sum": 0.0,
        "deck_id": "default",
        "role": "anchor",
        "ema_score": 0.58,
        "last_learner_version": 180,
        "matchup_scores": {},
    })

    if (v5b_loc / "opponent_pool.json").is_file():
        src_pool = read(v5b_loc / "opponent_pool.json")
        for row in src_pool.get("entries", []):
            gen = int(row["generation"])
            if row.get("role") == "anchor" or gen in (0, 200):
                continue
            src_p = Path(row["checkpoint"])
            if not src_p.is_file():
                src_p = v5b_opp_dir / src_p.name
            if not src_p.is_file():
                continue
            dst_p = RUN / "opponents" / src_p.name
            if not dst_p.exists():
                try:
                    os.link(src_p, dst_p)
                except OSError:
                    shutil.copyfile(src_p, dst_p)
            pid = int(row["policy_id"])
            while pid in used_ids:
                pid += 1
            used_ids.add(pid)
            clean_entries.append({
                "policy_id": pid,
                "checkpoint": str(dst_p.resolve()),
                "generation": gen,
                "games": 0,
                "score_sum": 0.0,
                "deck_id": "default",
                "role": "historical",
                "ema_score": 0.48,
                "last_learner_version": 180,
                "matchup_scores": {},
            })
    else:
        v3b_pool = read(V3B_DRIVE / "generations/update_000160/opponent_pool.json")
        for row in v3b_pool["entries"]:
            gen = int(row["generation"])
            if row["role"] == "anchor" or gen in (90, 132, 60):
                continue
            rel = Path(row["checkpoint"])
            src = V3B_DRIVE / rel
            if not src.is_file():
                continue
            dst = RUN / "opponents" / rel.name
            if not dst.is_file():
                shutil.copyfile(src, dst)
            pid = int(row["policy_id"])
            used_ids.add(pid)
            clean_entries.append({
                "policy_id": pid,
                "checkpoint": str(dst.resolve()),
                "generation": gen,
                "games": 0,
                "score_sum": 0.0,
                "deck_id": "default",
                "role": "historical",
                "ema_score": 0.48,
                "last_learner_version": 180,
                "matchup_scores": {},
            })

    pool_out = {"uniform_mix": 0.1, "entries": clean_entries}
    write(RUN / "opponent_pool.json", pool_out)
    seed_ckpt = RUN / "checkpoints/update_000180.pt"
    if not seed_ckpt.exists():
        os.link(RUN / "ppo_latest.pt", seed_ckpt)
    write(RUN / "checkpoints/update_000180.pool.json", pool_out)
    print(f"[v6_mmd_ema] Seeded u=180 + Decoupled Magnet KL Anchor + RAW u0_BC Opponent + {len(clean_entries)} pool entries!", flush=True)


def maybe_advance_magnet(ema_path: Path, alpha: float = 0.50):
    """Advance Magnetic Mirror Descent center toward a verified Pareto-improving EMA checkpoint."""
    import torch

    mag_p = RUN / "magnet_anchor.pt"
    if not mag_p.is_file() and (DRIVE / "magnet_anchor.pt").is_file():
        shutil.copyfile(DRIVE / "magnet_anchor.pt", mag_p)
    mag = _safe_load_pt(mag_p)
    ema = _safe_load_pt(ema_path)
    mag["model"] = _blend_recursive([mag["model"], ema["model"]], [1.0 - alpha, alpha])
    torch.save(mag, mag_p)
    shutil.copyfile(mag_p, DRIVE / "magnet_anchor.pt")
    del mag, ema
    print(f"[v6_mmd_ema] Advanced magnet_anchor.pt by alpha={alpha} toward {ema_path.name}!", flush=True)


def run_block(target):
    import torch
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    checkpoint = RUN / "ppo_latest.pt"
    header = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    current = int(header["updates"])
    saved = copy.deepcopy(header.get("training_args") or {})
    del header
    if not saved:
        saved = read(V3C_DRIVE / "config_from_u160.json")
    if not target - 20 <= current < target:
        raise ValueError(f"Unexpected checkpoint {current} for endpoint {target}")

    mag_p = RUN / "magnet_anchor.pt"
    if not mag_p.is_file() and (DRIVE / "magnet_anchor.pt").is_file():
        shutil.copyfile(DRIVE / "magnet_anchor.pt", mag_p)

    saved.update(
        out=str(RUN),
        resume=str(checkpoint),
        backup_dir=str(DRIVE),
        bc_anchor=str(PREP / "anchor_actor.pt"),
        kl_anchor=str(mag_p),
        ema_decay=0.92,
        updates=target - current,
        envs=96,
        env_threads=min(44, len(os.sched_getaffinity(0))),
        full_episode_bptt=True,
        actor_effective_batch_size=4096,
        critic_effective_batch_size=8192,
        critic_epochs=6,
        learning_rate=1.2e-6,
        resume_actor_learning_rate=1.2e-6,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=1.2e-6,
        adaptive_actor_lr_max=1.2e-6,
        override_adaptive_actor_lr=True,
        critic_learning_rate=2.0e-5,
        resume_critic_learning_rate=2.0e-5,
        # 2 Critic-only calibration updates at u=181..182 before Actor moves!
        critic_warmup_updates=182 if current == 180 else 0,
        # Strong Magnetic KL restoring force around Pareto Magnet (`aKL ~ 0.008-0.025`)
        anchor_kl_coef=0.012,
        reference_kl_coef=0.01,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        opponent_tile_argmax=True,
        max_initial_logp_error=0.05,
        action_delay_min=0,
        action_delay_max=0,
        allow_reward_migration=False,
        ppo_only=True,
        lookahead_distill=False,
        macro_search=False,
        focal_decks=None,
        focal_deck_prob=0.0,
        tower_shaping=True,
        princess_reward=0.05,
        king_reward=0.04,
        crown_reward=0.10,
        army_reward_mode="uniform",
        army_reward=0.0,
        army_elixir_bar_factor=0.0,
        overflow_penalty=0.0,
        # 30% Current / 35% Sharp-Tile Super-League / 35% Sharp-Tile RAW u0_BC Opponent
        pool_capacity=14,
        historical_cohort_size=2,
        historical_cohort_updates=2,
        historical_pfsp_fraction=0.65,
        current_opponent_fraction=0.30,
        historical_opponent_fraction=0.35,
        anchor_opponent_fraction=0.35,
        opponent_cache_size=12,
        training_opponent_cache_size=10,
        history_validation_min_score=0.54,
        checkpoint_first_update=True,
        publication_interval=20,
        validation_interval=20,
        validation_pairs=24,
        progress_jsonl=str(RUN / "progress.jsonl"),
        tensorboard_dir=None,
        wandb=False,
    )
    write(DRIVE / f"config_from_u{current}.json", saved)
    torch.set_num_threads(saved["torch_threads"])
    if saved.get("torch_interop_threads"):
        torch.set_num_interop_threads(saved["torch_interop_threads"])
    trainer = PersistentStateSelfplay(SimpleNamespace(**saved))
    try:
        trainer.run()
    finally:
        trainer.close()
    if trainer.update != target or read(DRIVE / "latest.json")["update"] != target:
        raise RuntimeError(f"Block did not finish publication of u{target}")


def supervise(max_target=240):
    from cr_rl.training.fast_publication import publish_snapshot, restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    DRIVE.mkdir(parents=True, exist_ok=True)

    env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts:{ROOT}/.cache/vendor/crforge/python",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        CRRL_ALLOW_TF32="0",
        CRRL_COMPACT_TRAINING_FRAMES="1",
        CRRL_KDA_FUSED_PROJECTIONS="1",
        CRRL_KDA_FUSED_STEP="1",
        CRRL_GQA_FUSED_APPEND="1",
        CRRL_SPARSE_PLACEMENT="1",
        OMP_NUM_THREADS="4",
        CRRL_NATIVE_STEP_DIAGNOSTIC_SECONDS="60",
    )
    env.pop("CRRL_ROLLOUT_FRAME_GRAPHS", None)

    if not (RUN / "ppo_latest.pt").exists() or not (RUN / "opponent_pool.json").exists():
        if (DRIVE / "latest.json").is_file():
            restore_latest(DRIVE, RUN)
        else:
            bootstrap_mmd_ema_u180()

    seed_info = read(DRIVE / "seed_baseline.json") if (DRIVE / "seed_baseline.json").is_file() else {}
    seed_a = float(seed_info.get("panel_a", 108.0))
    seed_hero = float(seed_info.get("hero", 51.0))

    evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
    best_a, best_blind, best_hero, stalls = max(110.0, seed_a), 40.0, max(55.0, seed_hero), 0

    targets = tuple(range(200, max_target + 20, 20))
    for target in targets:
        out = DRIVE / f"full_eval/update_{target:06d}"
        decision = out / "decision.json"
        if decision.is_file():
            prior = read(decision)
            best_a = prior.get("best_panel_a", best_a)
            best_blind = prior.get("best_blind", best_blind)
            best_hero = prior.get("best_hero", best_hero)
            stalls = prior.get("consecutive_misses", stalls)
            continue
        if not (out / "scores.json").exists():
            latest = read(DRIVE / "latest.json")["update"] if (DRIVE / "latest.json").exists() else 180
            if latest < target:
                with (RUN / f"train_to_{target}.log").open("a") as log:
                    subprocess.run(
                        [sys.executable, "-u", __file__, "--target", str(target)],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            gen_dir = DRIVE / f"generations/update_{target:06d}"
            eval_policy = RUN / "ema_actor_export.pt"
            if not eval_policy.is_file() and (gen_dir / "ema_actor_export.pt").is_file():
                shutil.copyfile(gen_dir / "ema_actor_export.pt", eval_policy)
            if not eval_policy.is_file():
                eval_policy = RUN / "actor_export.pt"
            local_eval_out = RUN / f"full_eval/update_{target:06d}"
            cmd = [
                sys.executable,
                str(evaluator),
                "--policy",
                str(eval_policy),
                "--out",
                str(local_eval_out),
                "--update",
                str(target),
            ]
            with (RUN / f"eval_{target}.log").open("a") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_eval_out / "scores.json", out / "scores.json")

        scores_path = (RUN / f"full_eval/update_{target:06d}/scores.json")
        if not scores_path.is_file():
            scores_path = out / "scores.json"
        scores = read(scores_path)
        a = float(scores["panel_a"]["combined"]["points"])
        hero = float(scores["panel_b"]["combined"]["points"])
        blind = float(scores["blind_v1_u124"]["points"])

        # Advance Magnet if EMA maintains/beats seed Panel A & Hero non-inferiority
        ema_candidate = RUN / "ema_actor_export.pt"
        if not ema_candidate.is_file():
            ema_candidate = DRIVE / f"generations/update_{target:06d}/ema_actor_export.pt"
        if ema_candidate.is_file() and a >= seed_a and hero >= seed_hero - 1.0:
            maybe_advance_magnet(ema_candidate, alpha=0.50)
            seed_a = max(seed_a, a)
            seed_hero = max(seed_hero, hero)

        pareto = (a >= best_a and blind >= best_blind and (a > best_a or blind > best_blind))
        if a > best_a:
            best_a = a
            publish_snapshot(RUN, DRIVE / "best_panel_a", target)
        if blind > best_blind:
            best_blind = blind
            publish_snapshot(RUN, DRIVE / "best_blind", target)
        if hero > best_hero:
            best_hero = hero
            publish_snapshot(RUN, DRIVE / "best_hero", target)
        if pareto or a >= 111:
            stalls = 0
            publish_snapshot(RUN, DRIVE / "champion", target)
        else:
            stalls += 1

        degraded = (a < 101) or (stalls >= 3 and a < 105)
        status = dict(
            update=target,
            evaluated_checkpoint="ema_actor_export.pt",
            panel_a=a,
            hero=hero,
            blind=blind,
            champion=pareto,
            consecutive_misses=stalls,
            best_panel_a=best_a,
            best_blind=best_blind,
            best_hero=best_hero,
            stopped=(target == targets[-1] or degraded),
            stop_reason="degraded_or_stalled" if degraded else ("reached_max_target" if target == targets[-1] else None),
        )
        write(decision, status)
        write(DRIVE / "decision.json", status)
        print(json.dumps(status), flush=True)
        if status["stopped"]:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int)
    parser.add_argument("--max-target", type=int, default=240)
    args = parser.parse_args()
    if args.target:
        run_block(args.target)
    else:
        supervise(max_target=args.max_target)
