"""Clean Stage-1 overnight run (v3e): untainted v3b_u160 (111/192) + variance-reduced 10-step PPO + MCTS distillation."""
import argparse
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
RUN = ROOT / "runs/longrun_plan_b_bc1264_v3e_clean_mcts"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3b_anc003"
V3C_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"
V3D_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3d_hist_search"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def inject_u80_into_pool():
    """Ensure all-time champion v3_u80 (gen=80) is in the historical sparring pool."""
    pool_file = RUN / "opponent_pool.json"
    if not pool_file.is_file():
        return
    pool = read(pool_file)
    gens = {int(e.get("generation", -1)) for e in pool.get("entries", [])}
    if 80 in gens:
        return
    v3d_gen_dir = V3D_DRIVE / "generations/update_000300"
    if not (v3d_gen_dir / "opponent_pool.json").is_file():
        return
    v3d_pool = read(v3d_gen_dir / "opponent_pool.json")
    u80_entries = [e for e in v3d_pool.get("entries", []) if int(e.get("generation", -1)) == 80]
    if not u80_entries:
        return
    src_entry = dict(u80_entries[0])
    src_pt = V3D_DRIVE / src_entry["checkpoint"]
    if not src_pt.is_file():
        return
    dst_pt = RUN / "opponents" / src_pt.name
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    if not dst_pt.is_file():
        shutil.copyfile(src_pt, dst_pt)
    used_ids = {int(e.get("policy_id", 0)) for e in pool["entries"]}
    pid = int(src_entry.get("policy_id", 1073741904))
    while pid in used_ids:
        pid += 1
    new_entry = {
        "policy_id": pid,
        "checkpoint": str(dst_pt.resolve()),
        "generation": 80,
        "games": 0,
        "score_sum": 0.0,
        "deck_id": "default",
        "role": "historical",
        "ema_score": 0.50,
        "last_learner_version": 160,
        "matchup_scores": {},
    }
    pool["entries"].append(new_entry)
    write(pool_file, pool)
    seed_pool = RUN / "checkpoints/update_000160.pool.json"
    if seed_pool.is_file():
        write(seed_pool, pool)
    print(f"[v3e] Injected v3_u80 (gen=80) into opponent pool -> total={len(pool['entries'])}", flush=True)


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

    saved.update(
        out=str(RUN),
        resume=str(checkpoint),
        backup_dir=str(DRIVE),
        updates=target - current,
        envs=96,
        env_threads=min(44, len(os.sched_getaffinity(0))),
        full_episode_bptt=True,
        actor_effective_batch_size=4096,
        critic_effective_batch_size=16384,
        learning_rate=2.0e-6,
        resume_actor_learning_rate=2.0e-6,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=2.0e-6,
        adaptive_actor_lr_max=2.0e-6,
        override_adaptive_actor_lr=True,
        critic_learning_rate=1.5e-5,
        anchor_kl_coef=0.005,
        reference_kl_coef=0.01,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=-0.00015,
        max_initial_logp_error=0.05,
        historical_cohort_size=0,
        current_opponent_fraction=0.32,
        historical_opponent_fraction=0.38,
        anchor_opponent_fraction=0.30,
        opponent_cache_size=12,
        training_opponent_cache_size=10,
        history_validation_min_score=0.54,
        ppo_only=False,
        focal_decks=None,
        focal_deck_prob=0.0,
        tower_shaping=True,
        princess_reward=0.05,
        king_reward=0.04,
        crown_reward=0.10,
        army_reward=0.0,
        army_reward_mode="uniform",
        army_elixir_bar_factor=0.0,
        overflow_penalty=0.0,
        lookahead_distill=True,
        lookahead_distill_historical=True,
        lookahead_distill_interval=4,
        lookahead_distill_offset=2,
        lookahead_distill_games=24,
        lookahead_distill_parallel_games=24,
        lookahead_distill_parallel_searches=8,
        lookahead_distill_threads=24,
        lookahead_distill_candidates=8,
        lookahead_distill_rollouts=3,
        lookahead_distill_horizon=38,
        lookahead_distill_min_episodes=8,
        lookahead_distill_batch_episodes=16,
        lookahead_distill_steps=3,
        lookahead_distill_learning_rate=2.0e-6,
        lookahead_distill_max_kl=0.0015,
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


def supervise(max_target=320):
    from cr_rl.training.fast_publication import publish_snapshot, restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    DRIVE.mkdir(parents=True, exist_ok=True)

    if not (RUN / "ppo_latest.pt").exists():
        source = DRIVE if (DRIVE / "latest.json").is_file() else V3B_DRIVE
        if restore_latest(source, RUN) is None:
            raise FileNotFoundError(source / "latest.json")
        if source == V3B_DRIVE:
            if (RUN / "progress.jsonl").is_file():
                (RUN / "progress.jsonl").replace(RUN / "progress_v3b_to_u160.jsonl")
            inject_u80_into_pool()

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

    best_a, best_blind, best_hero, stalls = 111, 39, 55, 0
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
            evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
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
        if pareto or a >= 112:
            stalls = 0
            publish_snapshot(RUN, DRIVE / "champion", target)
        else:
            stalls += 1

        degraded = (a < 98) or (stalls >= 3 and a < 109)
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
    parser.add_argument("--max-target", type=int, default=320)
    args = parser.parse_args()
    if args.target:
        run_block(args.target)
    else:
        supervise(max_target=args.max_target)
