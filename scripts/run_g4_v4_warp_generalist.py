"""v4 WARP + Zero-Bias Generalist AlphaZero MCTS + Domain-Randomized Delay (0..1) + Unified Zero-Sum Potential."""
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
RUN = ROOT / "runs/longrun_plan_b_bc1264_v4_warp"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3"
V3B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3b_anc003"
V3C_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"
V3G_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3g_multireward"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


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


def bootstrap_warp_u160():
    import torch

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)

    u80_ppo_p = V3_DRIVE / "best_validation/ppo_best_val.pt"
    u80_act_p = V3_DRIVE / "best_validation/actor_best_val.pt"
    u160_ppo_p = V3B_DRIVE / "generations/update_000160/ppo_latest.pt"
    u160_act_p = V3B_DRIVE / "generations/update_000160/actor_export.pt"
    u0_anc_p = PREP / "anchor_actor.pt"

    for req in (u80_ppo_p, u80_act_p, u160_ppo_p, u160_act_p, u0_anc_p):
        if not req.is_file():
            raise FileNotFoundError(req)

    print("[v4_warp] Loading u80 & u160 full PPO checkpoints for WARP fusion...", flush=True)
    ppo80 = torch.load(u80_ppo_p, map_location="cpu", weights_only=False)
    ppo160 = torch.load(u160_ppo_p, map_location="cpu", weights_only=False)

    # 1. Fuse full PPO checkpoint: 0.45 * v3_u80 + 0.55 * v3b_u160 (Actor + Critic + 2nd-moment variance, 0 1st-moment)
    w_80, w_160 = 0.45, 0.55
    fused = copy.deepcopy(ppo160)
    for k in ("model", "actor", "critic"):
        if k in ppo80 and k in ppo160 and ppo80[k] is not None and ppo160[k] is not None:
            fused[k] = _blend_recursive([ppo80[k], ppo160[k]], [w_80, w_160])

    for opt_k in ("optimizer", "actor_optimizer", "critic_optimizer"):
        opt160 = fused.get(opt_k)
        opt80 = ppo80.get(opt_k)
        if isinstance(opt160, dict) and isinstance(opt160.get("state"), dict):
            st80_map = opt80.get("state", {}) if isinstance(opt80, dict) else {}
            for pid, st_v in opt160["state"].items():
                if not isinstance(st_v, dict):
                    continue
                if "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                    st_v["exp_avg"].zero_()
                if (
                    "exp_avg_sq" in st_v
                    and torch.is_tensor(st_v["exp_avg_sq"])
                    and pid in st80_map
                    and isinstance(st80_map[pid], dict)
                    and "exp_avg_sq" in st80_map[pid]
                    and st80_map[pid]["exp_avg_sq"].shape == st_v["exp_avg_sq"].shape
                ):
                    st_v["exp_avg_sq"] = (
                        w_80 * st80_map[pid]["exp_avg_sq"].float() + w_160 * st_v["exp_avg_sq"].float()
                    ).to(dtype=st_v["exp_avg_sq"].dtype)

    fused.pop("lookahead_distill", None)
    fused.pop("macro_search", None)
    fused["updates"] = 160
    torch.save(fused, RUN / "ppo_latest.pt")
    del ppo80, ppo160, fused

    # 2. Build fused actor_export.pt (seed u=160) AND upgraded WARP Anchor (0.25*u0_BC + 0.35*u80 + 0.40*u160)
    act80 = torch.load(u80_act_p, map_location="cpu", weights_only=False)
    act160 = torch.load(u160_act_p, map_location="cpu", weights_only=False)
    act_u0 = torch.load(u0_anc_p, map_location="cpu", weights_only=False)

    seed_actor = copy.deepcopy(act160)
    seed_actor["model"] = _blend_recursive([act80["model"], act160["model"]], [w_80, w_160])
    seed_actor["updates"] = 160
    torch.save(seed_actor, RUN / "actor_export.pt")

    warp_anchor = copy.deepcopy(act160)
    warp_anchor["model"] = _blend_recursive([act_u0["model"], act80["model"], act160["model"]], [0.25, 0.35, 0.40])
    warp_anchor["updates"] = 0
    torch.save(warp_anchor, RUN / "anchor_warp_v1.pt")
    shutil.copyfile(RUN / "anchor_warp_v1.pt", DRIVE / "anchor_warp_v1.pt")
    del act80, act160, act_u0, seed_actor, warp_anchor

    # 3. Build rich 12-entry Super-League Opponent Pool (WARP anchor + raw u0_BC + u80 + u160 + v3g_u120 + historical bosses!)
    v3b_pool = read(V3B_DRIVE / "generations/update_000160/opponent_pool.json")
    clean_entries = []
    used_ids = {0}

    # Entry 0: Upgraded WARP Anchor
    anc_dst = RUN / "opponents/opponent_000000.pt"
    shutil.copyfile(RUN / "anchor_warp_v1.pt", anc_dst)
    clean_entries.append({
        "policy_id": 0,
        "checkpoint": str(anc_dst.resolve()),
        "generation": 0,
        "games": 0,
        "score_sum": 0.0,
        "deck_id": "default",
        "role": "anchor",
        "ema_score": 0.52,
        "last_learner_version": 160,
        "matchup_scores": {},
    })

    # Copy verified historical seeds from v3b (skipping old gen=0 anchor and unplayed gen=132 to make room for stronger bosses)
    for row in v3b_pool["entries"]:
        gen = int(row["generation"])
        if row["role"] == "anchor" or gen in (90, 132):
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
            "last_learner_version": 160,
            "matchup_scores": {},
        })

    # Add raw u0_BC (gen=1), v3_u80 (gen=80), v3b_u160 (gen=160), and v3g_u120 (gen=120) so learner beats ALL archetypes!
    extra_bosses = [
        (1, u0_anc_p, "opponent_raw_u0_bc.pt", 0.58),
        (80, u80_act_p, "opponent_v3_u000080.pt", 0.48),
        (160, u160_act_p, "opponent_v3b_u000160.pt", 0.48),
        (120, V3G_DRIVE / "generations/update_000120/actor_export.pt", "opponent_v3g_u000120.pt", 0.49),
    ]
    next_pid = max(used_ids) + 1
    for gen, src_p, fn, init_ema in extra_bosses:
        if src_p.is_file():
            dst_p = RUN / "opponents" / fn
            shutil.copyfile(src_p, dst_p)
            clean_entries.append({
                "policy_id": next_pid,
                "checkpoint": str(dst_p.resolve()),
                "generation": gen,
                "games": 0,
                "score_sum": 0.0,
                "deck_id": "default",
                "role": "historical",
                "ema_score": init_ema,
                "last_learner_version": 160,
                "matchup_scores": {},
            })
            used_ids.add(next_pid)
            next_pid += 1

    pool_out = {"uniform_mix": 0.1, "entries": clean_entries}
    write(RUN / "opponent_pool.json", pool_out)
    seed_ckpt = RUN / "checkpoints/update_000160.pt"
    if not seed_ckpt.exists():
        os.link(RUN / "ppo_latest.pt", seed_ckpt)
    write(RUN / "checkpoints/update_000160.pool.json", pool_out)
    print(f"[v4_warp] Ready! Seeded WARP u=160 + WARP Anchor + {len(clean_entries)} pool entries: {[e['generation'] for e in clean_entries]}", flush=True)


def run_block(target):
    import torch
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    saved = read(V3C_DRIVE / "config_from_u160.json")
    checkpoint = RUN / "ppo_latest.pt"
    header = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    current = int(header["updates"])
    del header
    if not target - 20 <= current < target:
        raise ValueError(f"Unexpected checkpoint {current} for endpoint {target}")

    warp_anchor_path = RUN / "anchor_warp_v1.pt"
    if not warp_anchor_path.is_file() and (DRIVE / "anchor_warp_v1.pt").is_file():
        shutil.copyfile(DRIVE / "anchor_warp_v1.pt", warp_anchor_path)

    saved.update(
        out=str(RUN),
        resume=str(checkpoint),
        backup_dir=str(DRIVE),
        bc_anchor=str(warp_anchor_path),
        updates=target - current,
        envs=96,
        env_threads=min(44, len(os.sched_getaffinity(0))),
        full_episode_bptt=True,
        # Gentle low-variance 10-12 step/update budget
        actor_effective_batch_size=4096,
        critic_effective_batch_size=8192,
        learning_rate=1.8e-6,
        resume_actor_learning_rate=1.8e-6,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=1.8e-6,
        adaptive_actor_lr_max=1.8e-6,
        override_adaptive_actor_lr=True,
        critic_learning_rate=2.5e-5,
        # 4 Critic-only warmup updates (u=161..164) to calibrate Critic to WARP policy + unified potential + 0..1 delay!
        critic_warmup_updates=164 if current == 160 else 0,
        anchor_kl_coef=0.004,
        reference_kl_coef=0.01,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        max_initial_logp_error=0.05,
        # Sim-to-Real domain randomization: 50% 0-tick (offline parity) + 50% 1-tick (400ms live Null's Royale latency!)
        action_delay_min=0,
        action_delay_max=1,
        # Balanced Super-League
        pool_capacity=14,
        historical_cohort_size=0,
        historical_pfsp_fraction=0.75,
        current_opponent_fraction=0.32,
        historical_opponent_fraction=0.43,
        anchor_opponent_fraction=0.25,
        opponent_cache_size=12,
        training_opponent_cache_size=10,
        history_validation_min_score=0.54,
        # Unified Zero-Sum Tower + Uniform Board Potential (100% shared between PPO GAE & MCTS _critic_aligned_potential!)
        allow_reward_migration=True,
        ppo_only=False,
        focal_decks=None,
        focal_deck_prob=0.0,
        tower_shaping=True,
        princess_reward=0.06,
        king_reward=0.05,
        crown_reward=0.12,
        army_reward_mode="uniform",
        army_reward=0.025,
        army_elixir_bar_factor=0.0,
        overflow_penalty=0.0008,
        # ZERO-BIAS GENERALIST ALPHAZERO MCTS (pure model-prior candidates, wait_actor FROZEN, 32-game diverse batch!)
        lookahead_distill=True,
        lookahead_distill_generalist=True,
        lookahead_distill_historical=True,
        lookahead_distill_interval=5,
        lookahead_distill_offset=4,  # Runs at u=169, 174, 179 (strictly AFTER u=161..164 Critic warmup!)
        lookahead_distill_games=32,
        lookahead_distill_parallel_games=32,
        lookahead_distill_parallel_searches=8,
        lookahead_distill_threads=24,
        lookahead_distill_candidates=6,
        lookahead_distill_rollouts=3,
        lookahead_distill_horizon=38,
        lookahead_distill_min_episodes=16,
        lookahead_distill_batch_episodes=32,
        lookahead_distill_steps=2,
        lookahead_distill_learning_rate=1.5e-6,
        lookahead_distill_max_kl=0.0012,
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


def supervise(max_target=260):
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
        CRRL_LOOKAHEAD_FRAME_GRAPHS="1",
    )
    env.pop("CRRL_ROLLOUT_FRAME_GRAPHS", None)

    if not (RUN / "ppo_latest.pt").exists():
        if (DRIVE / "latest.json").is_file():
            restore_latest(DRIVE, RUN)
        else:
            bootstrap_warp_u160()

    evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")

    # Evaluate the exact u=160 WARP starting seed first so all +20u comparisons have an exact baseline!
    seed_eval_out = DRIVE / "full_eval/update_000160"
    if not (seed_eval_out / "scores.json").is_file() and (RUN / "actor_export.pt").is_file():
        with (RUN / "eval_160_seed.log").open("a") as log:
            subprocess.run(
                [sys.executable, str(evaluator), "--policy", str(RUN / "actor_export.pt"), "--out", str(seed_eval_out), "--update", "160"],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    best_a, best_blind, best_hero, stalls = 110, 40, 55, 0
    if (seed_eval_out / "scores.json").is_file():
        s0 = read(seed_eval_out / "scores.json")
        best_a = max(best_a, s0["panel_a"]["combined"]["points"])
        best_hero = max(best_hero, s0["panel_b"]["combined"]["points"])
        best_blind = max(best_blind, s0["blind_v1_u124"]["points"])

    targets = tuple(range(180, max_target + 20, 20))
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
            latest = read(DRIVE / "latest.json")["update"] if (DRIVE / "latest.json").exists() else 160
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
            generation = DRIVE / f"generations/update_{target:06d}"
            if not (generation / "ppo_latest.pt").exists():
                raise FileNotFoundError(generation)
            cmd = [
                sys.executable,
                str(evaluator),
                "--policy",
                str(generation / "actor_export.pt"),
                "--out",
                str(out),
                "--update",
                str(target),
            ]
            with (RUN / f"eval_{target}.log").open("a") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

        scores = read(out / "scores.json")
        a = scores["panel_a"]["combined"]["points"]
        hero = scores["panel_b"]["combined"]["points"]
        blind = scores["blind_v1_u124"]["points"]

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

        degraded = (a < 94) or (stalls >= 4 and a < 106)
        status = dict(
            update=target,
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
    parser.add_argument("--max-target", type=int, default=260)
    args = parser.parse_args()
    if args.target:
        run_block(args.target)
    else:
        supervise(max_target=args.max_target)
