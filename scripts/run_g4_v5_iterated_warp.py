"""v5 Iterated WARP (DeepMind Rame et al. 2024) + Raw u0_BC Anchor (fixes BC forgetting) + 3x-Budget High-EV Critic."""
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
RUN = ROOT / "runs/longrun_plan_b_bc1264_v5b_sharp_opp_warp"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3"
V3B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3b_anc003"
V3C_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"
V3G_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3g_multireward"
V4B_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v4b_warp_high_ev"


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


def bootstrap_iterated_warp_u180():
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

    print("[v5b_sharp_opp] Loading u80 & u160 for clean 0.35/0.65 WARP seed...", flush=True)
    ppo80 = torch.load(u80_ppo_p, map_location="cpu", weights_only=False)
    ppo160 = torch.load(u160_ppo_p, map_location="cpu", weights_only=False)

    fused = copy.deepcopy(ppo160)
    fused["model"] = _blend_recursive([ppo80["model"], ppo160["model"]], [0.35, 0.65])
    if "actor" in fused and fused["actor"] is not None:
        fused["actor"] = copy.deepcopy(fused["model"])
    fused["critic"] = _blend_recursive([ppo80["critic"], ppo160["critic"]], [0.35, 0.65])

    for opt_k in ("optimizer", "actor_optimizer", "critic_optimizer"):
        opt = fused.get(opt_k)
        if isinstance(opt, dict) and isinstance(opt.get("state"), dict):
            for st_v in opt["state"].values():
                if isinstance(st_v, dict) and "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                    st_v["exp_avg"].zero_()

    fused.pop("lookahead_distill", None)
    fused.pop("macro_search", None)
    fused["updates"] = 180
    torch.save(fused, RUN / "ppo_latest.pt")

    act160 = torch.load(u160_act_p, map_location="cpu", weights_only=False)
    ema_actor = copy.deepcopy(act160)
    ema_actor["model"] = copy.deepcopy(fused["model"])
    ema_actor["updates"] = 180
    torch.save(ema_actor, RUN / "actor_export.pt")
    torch.save(ema_actor, RUN / "ema_actor.pt")
    shutil.copyfile(RUN / "ema_actor.pt", DRIVE / "ema_actor.pt")
    del ppo80, ppo160, act160, fused, ema_actor

    # Build League: Entry 0 MUST BE RAW u0_BC (so 32% of games maintain razor-sharp BC domination!),
    # while Historical League (36%) contains u80, u160, v3g_u120, v4b_u180, soup_50_50, u2080, u2140!
    v3b_pool = read(V3B_DRIVE / "generations/update_000160/opponent_pool.json")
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
        "ema_score": 0.60,
        "last_learner_version": 180,
        "matchup_scores": {},
    })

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

    soup50_p = DRIVE.parent / "policy_soups_20261202/soup_50u80_50u160/actor_export.pt"
    extra_bosses = [
        (80, u80_act_p, "opponent_v3_u000080.pt", 0.48),
        (120, v3g120_act_p, "opponent_v3g_u000120.pt", 0.49),
        (160, u160_act_p, "opponent_v3b_u000160.pt", 0.48),
        (175, soup50_p, "opponent_soup_50_50.pt", 0.47),
        (180, v4b180_act_p, "opponent_v4b_u000180.pt", 0.48),
    ]
    next_pid = max(used_ids) + 1
    for gen, src_p, fn, init_ema in extra_bosses:
        if src_p.is_file():
            dst_p = RUN / "opponents" / fn
            if not dst_p.is_file():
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
                "last_learner_version": 180,
                "matchup_scores": {},
            })
            used_ids.add(next_pid)
            next_pid += 1

    pool_out = {"uniform_mix": 0.1, "entries": clean_entries}
    write(RUN / "opponent_pool.json", pool_out)
    seed_ckpt = RUN / "checkpoints/update_000180.pt"
    if not seed_ckpt.exists():
        os.link(RUN / "ppo_latest.pt", seed_ckpt)
    write(RUN / "checkpoints/update_000180.pool.json", pool_out)
    print(f"[v5_iter_warp] Ready! Seeded u=180 + RAW u0_BC Anchor + {len(clean_entries)} pool entries: {[e['generation'] for e in clean_entries]}", flush=True)


def apply_iterated_warp_step(target: int, eta: float = 0.35):
    """DeepMind Iterated WARP step: update EMA shadow policy & gently recenter active PPO policy onto EMA."""
    import torch

    ema_p = RUN / "ema_actor.pt"
    if not ema_p.is_file() and (DRIVE / "ema_actor.pt").is_file():
        shutil.copyfile(DRIVE / "ema_actor.pt", ema_p)

    ppo_p = RUN / "ppo_latest.pt"
    act_p = RUN / "actor_export.pt"
    ema_ckpt = torch.load(ema_p, map_location="cpu", weights_only=False)
    cur_act = torch.load(act_p, map_location="cpu", weights_only=False)

    new_ema_model = _blend_recursive([ema_ckpt["model"], cur_act["model"]], [1.0 - eta, eta])
    ema_ckpt["model"] = new_ema_model
    ema_ckpt["updates"] = int(target)
    torch.save(ema_ckpt, ema_p)
    shutil.copyfile(ema_p, DRIVE / "ema_actor.pt")
    gen_dir = DRIVE / f"generations/update_{target:06d}"
    if gen_dir.is_dir():
        shutil.copyfile(ema_p, gen_dir / "ema_actor_export.pt")

    # Recenter active PPO learner halfway toward EMA (0.50 * EMA + 0.50 * RL) and zero 1st-moment momentum
    ppo = torch.load(ppo_p, map_location="cpu", weights_only=False)
    recentered = _blend_recursive([new_ema_model, ppo["model"]], [0.50, 0.50])
    ppo["model"] = recentered
    if "actor" in ppo and ppo["actor"] is not None:
        ppo["actor"] = copy.deepcopy(recentered)
    for opt_k in ("optimizer", "actor_optimizer"):
        opt = ppo.get(opt_k)
        if isinstance(opt, dict) and isinstance(opt.get("state"), dict):
            for st_v in opt["state"].values():
                if isinstance(st_v, dict) and "exp_avg" in st_v and torch.is_tensor(st_v["exp_avg"]):
                    st_v["exp_avg"].zero_()
    torch.save(ppo, ppo_p)
    del ppo, ema_ckpt, cur_act
    print(f"[v5_iter_warp] Applied Iterated WARP step at u={target} (eta={eta}, learner recentered 50% toward EMA)!", flush=True)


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
        bc_anchor=str(PREP / "anchor_actor.pt"),
        updates=target - current,
        envs=96,
        env_threads=min(44, len(os.sched_getaffinity(0))),
        full_episode_bptt=True,
        # 3x Critic fitting budget + ultra-gentle 1.2e-6 Actor LR around Pareto basin
        actor_effective_batch_size=4096,
        critic_effective_batch_size=4096,
        critic_epochs=6,
        learning_rate=1.8e-6,
        resume_actor_learning_rate=1.8e-6,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=1.8e-6,
        adaptive_actor_lr_max=1.8e-6,
        override_adaptive_actor_lr=True,
        critic_learning_rate=2.2e-5,
        critic_warmup_updates=0,
        anchor_kl_coef=0.0035,
        reference_kl_coef=0.01,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=-0.00025,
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
        # Balanced 32% Current / 33% Sharp-Tile Super-League / 35% Sharp-Tile RAW u0_BC Anchor!
        pool_capacity=14,
        historical_cohort_size=2,
        historical_cohort_updates=2,
        historical_pfsp_fraction=0.65,
        current_opponent_fraction=0.32,
        historical_opponent_fraction=0.33,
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
    )
    env.pop("CRRL_ROLLOUT_FRAME_GRAPHS", None)

    if not (RUN / "ppo_latest.pt").exists():
        if (DRIVE / "latest.json").is_file():
            restore_latest(DRIVE, RUN)
        else:
            bootstrap_iterated_warp_u180()

    evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
    best_a, best_blind, best_hero, stalls = 110, 40, 55, 0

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
                apply_iterated_warp_step(target, eta=0.65)
            eval_policy = DRIVE / f"generations/update_{target:06d}/actor_export.pt"
            cmd = [
                sys.executable,
                str(evaluator),
                "--policy",
                str(eval_policy),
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

        degraded = (a < 100) or (stalls >= 3 and a < 106)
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
