"""v7d Pure-Architecture Multi-Block Convergence from Genuine v3_u80 (206/320 Pareto Champion).

Incorporates ALL FIVE empirically proven fixes from our G4 forensic ablations:
  1. Pure End-to-End Architecture (`not hasattr(model, "tactical_gate")`) — zero hand-crafted cycle gates.
  2. ZERO Weight-Space Averaging on KDA Recurrent Attention (`ema_decay=0.0`, un-blended `v3_u80` seed):
     Ablations proved Polyak EMA / multi-checkpoint weight averaging causes 7-8 point KDA recurrent
     phase mismatch (`111 -> 104` on `magnet_u180`, `102 -> 94` on `v7c_u180_ema` vs `v7c_u180_raw`).
  3. Direct FP32-CardID `u0_BC` KL Anchor (`kl_anchor=None`, `anchor_kl_coef=0.008`):
     `KL_to_BC` ablation proved `v3_u80` (`KL_to_BC=0.288`, `206/320`) preserves zero-shot generalization
     to the 66 unseen `holdout_*` decks, whereas detaching `kl_anchor` from `u0_BC` pushes `KL_to_BC > 0.46`
     and loses 10 wins on `bc_holdout` even while `in_pool` (`70%`), `hist` (`+3`), and `Blind` (`+3`) rise.
  4. Blackwell BF16 FP32-CardID & 16-bit Flag Preservation (`_prepare_frozen_opponent` + `policy.py`),
     dropping `KL(actor_fp32 || frozen_bf16)` from `0.2329` -> `0.000013` so `u0_BC` KL regularization
     never pulls toward BF16-corrupted card IDs (which previously caused `v3b`'s `u=80->100` `111->94` dip).
  5. Symmetric Rollout (`opponent_tile_argmax=False`, `envs=48`, `ppo_actor_fp32=True`, `actor_lr=1.0e-6`)
     + Active PFSP `OpponentPool(max_entries=12, ema_decay=0.95)` with clean 1,264-deck generalists.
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
RUN = ROOT / "runs/longrun_plan_b_bc1264_v7m_sharp_u112"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
V3_DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training/longrun_plan_b_bc1264_v3")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def bootstrap_v7d_from_v3_u80():
    import torch
    from cr_rl.opponents.league import OpponentEntry, OpponentPool

    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "opponents").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    try:
        DRIVE.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    nvme_u80 = ROOT / "runs/_tmp_v3_u80.pt"
    if not nvme_u80.is_file():
        src_u80 = V3_DRIVE / "best_validation/ppo_best_val.pt"
        if not src_u80.is_file():
            raise FileNotFoundError(f"Missing genuine v3_u80 checkpoint: {src_u80}")
        shutil.copyfile(src_u80, nvme_u80)

    print("[v7d_pure_u80] Restoring genuine un-blended v3_u80 (111/192, Hero 55/64, Blind 40/64)...", flush=True)
    ppo = torch.load(nvme_u80, map_location="cpu", weights_only=False)
    if int(ppo.get("updates", -1)) != 80:
        raise RuntimeError(f"Expected updates=80 in v3_u80, got {ppo.get('updates')}")
    ppo.pop("ema_model", None)
    ppo.pop("lookahead_distill", None)
    ppo.pop("macro_search", None)
    torch.save(ppo, RUN / "ppo_latest.pt")

    export_keys = (
        "config", "temporal_config", "learned_placement_definition",
        "model_architecture_version", "decision_ticks", "updates",
        "backend_commit", "data_version", "content_sha", "level_profile",
    )
    u80_actor = {k: copy.deepcopy(ppo.get(k)) for k in export_keys}
    u80_actor["model"] = copy.deepcopy(ppo["model"])
    del ppo
    torch.save(u80_actor, RUN / "actor_export.pt")
    del u80_actor

    try:
        write(DRIVE / "seed_baseline.json", {
            "seed_name": "genuine_v3_u80_pure_arch",
            "update": 80,
            "panel_a": 111.0,
            "bc": 58.0,
            "hist": 53.0,
            "hero": 55.0,
            "blind": 40.0,
        })
    except OSError as exc:
        print(f"[v7d_pure_u80] Non-fatal Drive FUSE warning during bootstrap: {exc}", flush=True)

    pool = OpponentPool(max_entries=14, ema_decay=0.95, uniform_mix=0.1, version_decay=0.99)

    anc_dst = RUN / "opponents/opponent_000000.pt"
    shutil.copyfile(PREP / "anchor_actor.pt", anc_dst)
    pool.add(
        OpponentEntry(
            policy_id=0,
            checkpoint=str(anc_dst.resolve()),
            generation=0,
            games=200,
            score_sum=117.0,
            deck_id="default",
            role="anchor",
            ema_score=0.585,
            last_learner_version=80,
            origin="seed",
            admitted_update=0,
        )
    )

    v3_opp = V3_DRIVE / "opponents"
    v5b_opp = ROOT / "runs/longrun_plan_b_bc1264_v5b_sharp_opp_warp/opponents"
    v7d_u100 = ROOT / "runs/longrun_plan_b_bc1264_v7d_pure_u80/full_eval/update_000100/actor_export.pt"
    seed_specs = [
        (1073741884, 60, v3_opp / "opponent_1073741884.pt", None, "opponent_1073741884.pt", 0.512),
        (1073741994, 170, v3_opp / "opponent_1073741994.pt", None, "opponent_1073741994.pt", 0.500),
        (1073742064, 240, v3_opp / "opponent_1073742064.pt", None, "opponent_1073742064.pt", 0.620),
        (1073742753, 929, v3_opp / "opponent_1073742753.pt", None, "opponent_1073742753.pt", 0.590),
        (1073743904, 2080, v5b_opp / "opponent_1073743904.pt", v3_opp / "opponent_1073743904.pt", "opponent_u2080.pt", 0.450),
        (1073743964, 2140, v5b_opp / "opponent_1073743964.pt", v3_opp / "opponent_1073743964.pt", "opponent_u2140.pt", 0.420),
        (1073741845, 21, v3_opp / "opponent_1073741845.pt", None, "opponent_v3_u000021.pt", 0.580),
        (1073743965, 80, RUN / "actor_export.pt", v5b_opp / "opponent_v3_u000080.pt", "opponent_v3_u000080.pt", 0.500),
    ]
    if v7d_u100.is_file():
        seed_specs.append((1073743970, 100, v7d_u100, None, "opponent_v7d_u000100.pt", 0.490))
    v7f_u100 = ROOT / "runs/longrun_plan_b_bc1264_v7f_native128_u80/full_eval/update_000100/actor_export.pt"
    if v7f_u100.is_file():
        seed_specs.append((1073743971, 101, v7f_u100, None, "opponent_v7f_u000100.pt", 0.480))
    for pid, gen, primary_src, fallback_src, dst_name, init_ema in seed_specs:
        src_p = primary_src if primary_src.is_file() else fallback_src
        if src_p is None or not src_p.is_file():
            raise FileNotFoundError(f"Missing required clean historical seed gen={gen}: {primary_src}")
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
                games=0,
                score_sum=0.0,
                deck_id="multi_deck",
                role="historical",
                ema_score=init_ema,
                last_learner_version=80,
                origin="seed",
                admitted_update=0,
            )
        )

    pool.save(RUN / "opponent_pool.json")
    seed_ckpt = RUN / "checkpoints/update_000080.pt"
    if not seed_ckpt.exists():
        os.link(RUN / "ppo_latest.pt", seed_ckpt)
    shutil.copyfile(RUN / "opponent_pool.json", RUN / "checkpoints/update_000080.pool.json")
    print(
        f"[v7d_pure_u80] Seeded genuine u=80 (206/320) + active PFSP pool "
        f"(ema_decay={pool.ema_decay}, max_entries={pool.max_entries}, entries={len(pool.entries)})!",
        flush=True,
    )


def run_block(target):
    import torch
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    checkpoint = RUN / "ppo_latest.pt"
    header = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    current = int(header["updates"])
    saved = copy.deepcopy(header.get("training_args") or {})
    del header
    if not target - 20 <= current < target:
        raise ValueError(f"Unexpected checkpoint {current} for endpoint {target}")

    saved.update(
        out=str(RUN),
        resume=str(checkpoint),
        backup_dir=None,
        async_publication=False,
        bc_anchor=str(PREP / "anchor_actor.pt"),
        kl_anchor=None,
        ema_decay=0.0,
        updates=target - current,
        envs=96,
        steps=128,
        env_threads=min(44, len(os.sched_getaffinity(0))),
        full_episode_bptt=True,
        ppo_actor_fp32=True,
        actor_effective_batch_size=2048,
        critic_effective_batch_size=8192,
        critic_epochs=4,
        learning_rate=8.0e-7,
        resume_actor_learning_rate=8.0e-7,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=8.0e-7,
        adaptive_actor_lr_max=8.0e-7,
        override_adaptive_actor_lr=True,
        critic_learning_rate=1.0e-5,
        resume_critic_learning_rate=None,
        critic_warmup_updates=0,
        anchor_kl_coef=0.008,
        anchor_kl_deadzone=0.08,
        reference_kl_coef=0.005,
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        opponent_tile_argmax=False,
        max_initial_logp_error=0.05,
        reserve_to_wait=False,
        action_delay_min=0,
        action_delay_max=0,
        allow_reward_migration=False,
        ppo_only=True,
        lookahead_distill=False,
        macro_search=False,
        expand_decks=None,
        focal_decks="user_giant_sparky_pump_horde_evo_hero_giant",
        focal_deck_prob=0.10,
        tower_shaping=True,
        princess_reward=0.05,
        king_reward=0.04,
        crown_reward=0.10,
        army_reward_mode="uniform",
        army_reward=0.0,
        army_elixir_bar_factor=0.0,
        overflow_penalty=0.0,
        pool_capacity=16,
        historical_cohort_size=8,
        historical_cohort_updates=2,
        historical_pfsp_fraction=0.50,
        current_opponent_fraction=0.25,
        historical_opponent_fraction=0.50,
        anchor_opponent_fraction=0.25,
        opponent_cache_size=12,
        training_opponent_cache_size=12,
        history_validation_min_score=0.54,
        checkpoint_first_update=False,
        publication_interval=20,
        validation_interval=20,
        validation_pairs=24,
        progress_jsonl=str(RUN / "progress.jsonl"),
        tensorboard_dir=None,
        wandb=False,
    )
    try:
        write(DRIVE / f"config_from_u{current}.json", saved)
    except OSError:
        pass
    torch.set_num_threads(saved["torch_threads"])
    if saved.get("torch_interop_threads"):
        torch.set_num_interop_threads(saved["torch_interop_threads"])
    trainer = PersistentStateSelfplay(SimpleNamespace(**saved))
    try:
        trainer.run()
    finally:
        trainer.close()
    if trainer.update != target:
        raise RuntimeError(f"Block did not finish u{target}")


def supervise(max_target=140):
    from cr_rl.training.fast_publication import publish_snapshot, restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        DRIVE.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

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
            bootstrap_v7d_from_v3_u80()

    evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
    best_a, best_blind, best_hero, stalls = 111.0, 39.0, 55.0, 0

    targets = tuple(t for t in (124, 140, 160, 180, 200) if t <= max_target)
    for target in targets:
        out = DRIVE / f"full_eval/update_{target:06d}"
        local_eval_out = RUN / f"full_eval/update_{target:06d}"
        local_decision = local_eval_out / "decision.json"
        decision = out / "decision.json"
        if local_decision.is_file() or decision.is_file():
            prior = read(local_decision if local_decision.is_file() else decision)
            best_a = prior.get("best_panel_a", best_a)
            best_blind = prior.get("best_blind", best_blind)
            best_hero = prior.get("best_hero", best_hero)
            stalls = prior.get("consecutive_misses", stalls)
            continue
        if not (local_eval_out / "scores.json").exists():
            hdr = __import__("torch").load(RUN / "ppo_latest.pt", map_location="cpu", mmap=True, weights_only=False)
            latest = int(hdr["updates"])
            del hdr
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
            local_eval_out.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(RUN / "actor_export.pt", local_eval_out / "actor_export.pt")
            eval_policy = local_eval_out / "actor_export.pt"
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
            try:
                out.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local_eval_out / "scores.json", out / "scores.json")
                shutil.copyfile(eval_policy, out / eval_policy.name)
            except OSError as exc:
                print(f"[v7d_pure_u80] Non-fatal Drive FUSE warning syncing eval {target}: {exc}", flush=True)

        scores = read(local_eval_out / "scores.json")
        a = float(scores["panel_a"]["combined"]["points"])
        hero = float(scores["panel_b"]["combined"]["points"])
        blind = float(scores["blind_v1_u124"]["points"])

        def _safe_publish(label: str):
            try:
                publish_snapshot(RUN, RUN / f"snapshots/{label}", target)
            except Exception as exc:
                print(f"[v7d_pure_u80] Warning local snapshot {label}: {exc}", flush=True)
            try:
                publish_snapshot(RUN, DRIVE / label, target)
            except Exception as exc:
                print(f"[v7d_pure_u80] Non-fatal Drive FUSE warning publish {label}: {exc}", flush=True)

        pareto = (a >= best_a and blind >= best_blind and (a > best_a or blind > best_blind))
        if a > best_a:
            best_a = a
            _safe_publish("best_panel_a")
        if blind > best_blind:
            best_blind = blind
            _safe_publish("best_blind")
        if hero > best_hero:
            best_hero = hero
            _safe_publish("best_hero")
        if pareto or (a >= 109.0 and blind >= 37.0):
            stalls = 0
            _safe_publish("champion")
        else:
            stalls += 1

        degraded = (a < 90.0)
        status = dict(
            update=target,
            evaluated_checkpoint="actor_export.pt",
            panel_a=a,
            hero=hero,
            blind=blind,
            total_320=a + hero + blind,
            champion=pareto,
            consecutive_misses=stalls,
            best_panel_a=best_a,
            best_blind=best_blind,
            best_hero=best_hero,
            stopped=(target == targets[-1] or degraded),
            stop_reason="degraded_or_stalled" if degraded else ("reached_max_target" if target == targets[-1] else None),
        )
        write(local_decision, status)
        try:
            write(decision, status)
            write(DRIVE / "decision.json", status)
        except OSError as exc:
            print(f"[v7d_pure_u80] Non-fatal Drive FUSE warning writing decision: {exc}", flush=True)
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

