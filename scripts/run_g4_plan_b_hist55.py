"""Train the historical-search fork from the archived u165 checkpoint on a prepared G4."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace


ROOT = Path("/content/crrl_training")
sys.path.insert(0, str(ROOT / "src"))
PREP = ROOT / "prepared"
RUN = ROOT / "runs/longrun_plan_b_bc1264_v3d_hist_search"
DRIVE = Path("/content/drive/MyDrive/cr_rl_ppo/training") / RUN.name
CONTROL_DRIVE = DRIVE.parent / "longrun_plan_b_bc1264_v3c_hist55"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def run_block(target):
    import torch
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    saved = read(CONTROL_DRIVE / "config_from_u165.json")
    checkpoint = RUN / "ppo_latest.pt"
    header = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    current = int(header["updates"])
    del header
    if not target - 20 <= current < target:
        raise ValueError(f"Unexpected checkpoint {current} for endpoint {target}")
    saved.update(out=str(RUN), resume=str(checkpoint), backup_dir=str(DRIVE), updates=target-current,
                 envs=96, env_threads=min(44, len(os.sched_getaffinity(0))), historical_cohort_size=0,
                 current_opponent_fraction=0.30, historical_opponent_fraction=0.55, anchor_opponent_fraction=0.15,
                 opponent_cache_size=12, training_opponent_cache_size=10, history_validation_min_score=0.54,
                 ppo_only=False, focal_decks=None, focal_deck_prob=0.0,
                 lookahead_distill=True, lookahead_distill_historical=True,
                 lookahead_distill_interval=5, lookahead_distill_offset=3,
                 lookahead_distill_games=24, lookahead_distill_parallel_games=24,
                 lookahead_distill_parallel_searches=8, lookahead_distill_threads=24,
                 lookahead_distill_candidates=8, lookahead_distill_rollouts=3, lookahead_distill_horizon=38,
                 lookahead_distill_min_episodes=8, lookahead_distill_batch_episodes=16,
                 lookahead_distill_steps=3, lookahead_distill_learning_rate=2e-6, lookahead_distill_max_kl=0.0015,
                 checkpoint_first_update=True, publication_interval=20, validation_interval=20, validation_pairs=24,
                 progress_jsonl=str(RUN / "progress.jsonl"), tensorboard_dir=None, wandb=False)
    assert saved["full_episode_bptt"] and saved["anchor_kl_coef"] == .003
    assert saved["learning_rate"] == 2.5e-6 and saved["max_initial_logp_error"] == .05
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


def health():
    while True:
        try:
            p = RUN / "summary.json"
            summary = read(p) if p.exists() else {}
            row = {k: summary.get(k) for k in ("update","seconds","samples_per_second","initial_logp_max_error",
                    "faulted_samples","rejected_groups","completed_training_games","max_frozen_opponent_groups")}
            row.update(unix_time=time.time(), gpu=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                       "--format=csv,noheader"], text=True).strip())
            with (DRIVE / "health_30min.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print("Health probe", repr(exc), flush=True)
        time.sleep(1800)


def supervise():
    from cr_rl.training.fast_publication import restore_latest

    RUN.mkdir(parents=True, exist_ok=True)
    # Wait for any already-running --target worker before taking over supervision
    while True:
        inflight = []
        for cmd_p in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                raw = cmd_p.read_bytes()
            except OSError:
                continue
            if (b"run_g4_plan_b_hist55.py" in raw and b"--target" in raw) or b"evaluate_plan_b_checkpoint.py" in raw:
                inflight.append(int(cmd_p.parent.name))
        if not inflight:
            break
        time.sleep(5)
    lock = (RUN / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    DRIVE.mkdir(parents=True, exist_ok=True)
    if not (RUN / "ppo_latest.pt").exists():
        source = DRIVE if (DRIVE / "latest.json").is_file() else CONTROL_DRIVE / "before_lookahead"
        if source != DRIVE and read(source / "latest.json")["update"] != 165:
            raise ValueError("Expected the pre-distillation u165 control")
        if restore_latest(source, RUN) is None:
            raise FileNotFoundError(source / "latest.json")
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}/scripts:{ROOT}/.cache/vendor/crforge/python",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", CRRL_ALLOW_TF32="0",
               CRRL_COMPACT_TRAINING_FRAMES="1", CRRL_KDA_FUSED_PROJECTIONS="1", CRRL_KDA_FUSED_STEP="1",
               CRRL_GQA_FUSED_APPEND="1", CRRL_SPARSE_PLACEMENT="1", OMP_NUM_THREADS="4",
               CRRL_NATIVE_STEP_DIAGNOSTIC_SECONDS="60", CRRL_LOOKAHEAD_FRAME_GRAPHS="1")
    env.pop("CRRL_ROLLOUT_FRAME_GRAPHS", None)
    threading.Thread(target=health, daemon=True).start()
    baseline = read(CONTROL_DRIVE / "full_eval/update_000080/scores.json")["blind_v1_u124"]["points"]
    best_a, best_blind, stalls = 111, baseline, 0
    targets = tuple(range(180, 1020, 20))
    for target in targets:
        out = DRIVE / f"full_eval/update_{target:06d}"
        decision = out / "decision.json"
        if decision.is_file():
            prior = read(decision)
            best_a, best_blind, stalls = prior["best_panel_a"], prior["best_blind"], prior["consecutive_misses"]
            continue
        if not (out / "scores.json").exists():
            latest = read(DRIVE / "latest.json")["update"] if (DRIVE / "latest.json").exists() else 160
            if latest < target:
                with (RUN / f"train_to_{target}.log").open("a") as log:
                    subprocess.run([sys.executable, "-u", __file__, "--target", str(target)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            generation = DRIVE / f"generations/update_{target:06d}"
            if not (generation / "ppo_latest.pt").exists():
                raise FileNotFoundError(generation)
            evaluator = Path(__file__).resolve().with_name("evaluate_plan_b_checkpoint.py")
            cmd = [sys.executable, str(evaluator), "--policy", str(generation/"actor_export.pt"),
                   "--out", str(out), "--update", str(target)]
            with (RUN / f"eval_{target}.log").open("a") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        scores = read(out / "scores.json")
        a, blind = scores["panel_a"]["combined"]["points"], scores["blind_v1_u124"]["points"]
        improved = (a >= best_a and blind >= best_blind and (a > best_a or blind > best_blind))
        if improved:
            best_a, best_blind, stalls = a, blind, 0
            # Keep a complete winning generation even after rolling publication prunes it.
            from cr_rl.training.fast_publication import publish_snapshot
            if read(RUN / "summary.json")["update"] != target:
                raise RuntimeError("Local weights no longer match the evaluated champion")
            publish_snapshot(RUN, DRIVE / "champion", target)
        else:
            stalls += 1
        status = dict(update=target, panel_a=a, blind=blind, champion=improved, consecutive_misses=stalls,
                      baseline_blind=baseline, best_panel_a=best_a, best_blind=best_blind,
                      stopped=target==targets[-1])
        write(decision, status)
        write(DRIVE / "decision.json", status)
        print(json.dumps(status), flush=True)
        if status["stopped"]:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int)
    args = parser.parse_args()
    if args.target:
        run_block(args.target)
    else:
        supervise()
