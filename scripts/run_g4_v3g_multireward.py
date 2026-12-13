"""Stage-3 overnight run (v3g): Balanced Multi-Reward (Conserved Army-Elixir + Tower + Overflow) from v3_u80."""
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
RUN = ROOT / "runs/longrun_plan_b_bc1264_v3g_multireward"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3"
V3B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3b_anc003"
V3C_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def bootstrap_from_v3_u80():
    import torch

    u80_ckpt = V3_DRIVE / "best_validation/ppo_best_val.pt"
    u80_actor = V3_DRIVE / "best_validation/actor_best_val.pt"
    if not u80_ckpt.is_file():
        raise FileNotFoundError(u80_ckpt)

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)

    raw = torch.load(u80_ckpt, map_location="cpu", weights_only=False)
    if int(raw["updates"]) != 80:
        raise ValueError(f"Expected u=80 in {u80_ckpt}, got {raw['updates']}")
    for opt_k in ("optimizer", "actor_optimizer"):
        opt_s = raw.get(opt_k)
        if isinstance(opt_s, dict) and isinstance(opt_s.get("state"), dict):
            for st_v in opt_s["state"].values():
                if isinstance(st_v, dict) and "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                    st_v["exp_avg"].zero_()
    torch.save(raw, RUN / "ppo_latest.pt")
    del raw
    if u80_actor.is_file():
        shutil.copyfile(u80_actor, RUN / "actor_export.pt")

    v3b_pool = read(V3B_DRIVE / "generations/update_000160/opponent_pool.json")
    clean_entries = []
    used_ids = set()
    for row in v3b_pool["entries"]:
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
            "generation": int(row["generation"]),
            "games": 0,
            "score_sum": 0.0,
            "deck_id": "default",
            "role": row["role"],
            "ema_score": 0.50 if row["role"] != "anchor" else 0.60,
            "last_learner_version": 80,
            "matchup_scores": {},
        })

    u160_actor = V3B_DRIVE / "generations/update_000160/actor_export.pt"
    if u160_actor.is_file():
        pid160 = max(used_ids) + 1
        dst160 = RUN / "opponents/opponent_v3b_u000160.pt"
        shutil.copyfile(u160_actor, dst160)
        clean_entries.append({
            "policy_id": pid160,
            "checkpoint": str(dst160.resolve()),
            "generation": 160,
            "games": 0,
            "score_sum": 0.0,
            "deck_id": "default",
            "role": "historical",
            "ema_score": 0.48,
            "last_learner_version": 80,
            "matchup_scores": {},
        })

    pool_out = {"uniform_mix": 0.1, "entries": clean_entries}
    write(RUN / "opponent_pool.json", pool_out)
    seed_ckpt = RUN / "checkpoints/update_000080.pt"
    if not seed_ckpt.exists():
        os.link(RUN / "ppo_latest.pt", seed_ckpt)
    write(RUN / "checkpoints/update_000080.pool.json", pool_out)
    print(f"[v3g] Bootstrapped v3_u80 cleanly with {len(clean_entries)} opponents: {[e['generation'] for e in clean_entries]}", flush=True)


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
        critic_learning_rate=2.0e-5,
        critic_warmup_updates=84 if current == 80 else 0,
        anchor_kl_coef=0.0035,
        reference_kl_coef=0.01,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        max_initial_logp_error=0.05,
        historical_cohort_size=0,
        historical_pfsp_fraction=0.75,
        current_opponent_fraction=0.35,
        historical_opponent_fraction=0.38,
        anchor_opponent_fraction=0.27,
        opponent_cache_size=12,
        training_opponent_cache_size=10,
        history_validation_min_score=0.54,
        ppo_only=True,
        lookahead_distill=False,
        macro_search=False,
        expert_bc=False,
        awbc=False,
        focal_decks=None,
        focal_deck_prob=0.0,
        allow_reward_migration=True,
        tower_shaping=True,
        princess_reward=0.07,
        king_reward=0.06,
        crown_reward=0.12,
        overflow_penalty=0.001,
        army_reward=0.0,
        army_reward_mode="elixir_potential",
        army_elixir_config=str(ROOT / "configs/army_elixir_balanced_1264.yaml"),
        army_elixir_beta=0.0035,
        army_elixir_bar_factor=0.85,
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


def supervise(max_target=140):
    from cr_rl.training.fast_publication import publish_snapshot, restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    DRIVE.mkdir(parents=True, exist_ok=True)

    if not (RUN / "ppo_latest.pt").exists():
        if (DRIVE / "latest.json").is_file():
            restore_latest(DRIVE, RUN)
        else:
            bootstrap_from_v3_u80()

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

    best_a, best_blind, best_hero, stalls = 110, 40, 55, 0
    targets = tuple(range(100, max_target + 20, 20))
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
            latest = read(DRIVE / "latest.json")["update"] if (DRIVE / "latest.json").exists() else 80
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
        if pareto or a >= 111:
            stalls = 0
            publish_snapshot(RUN, DRIVE / "champion", target)
        else:
            stalls += 1

        degraded = (a < 88)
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
            stop_reason="severe_collapse" if degraded else ("reached_max_target" if target == targets[-1] else None),
        )
        write(decision, status)
        write(DRIVE / "decision.json", status)
        print(json.dumps(status), flush=True)
        if status["stopped"]:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int)
    parser.add_argument("--max-target", type=int, default=140)
    args = parser.parse_args()
    if args.target:
        run_block(args.target)
    else:
        supervise(max_target=args.max_target)
