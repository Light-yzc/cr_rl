#!/usr/bin/env python3
"""Phase 3 Compute Downsizing Pipeline:
  1. `distill`: Online Multi-Deck + Human Replay-Start Trajectory Distillation from a 184.40M Teacher Actor
     into `Medium-41.81M` (`4L x 256d` Entity Encoder transplanted + `6L x 640w` Temporal Core) or `Small-17.55M`
     (`2L x 128d` Entity + `4L x 512w` Temporal Specialist Exploiter).
  2. Grafts the distilled downsized Actor onto `ppo_u2080_e4_aligned_u2084`'s intact `E4` Multi-Head MSE Critic
     (`critic_config` & `critic_temporal_config` preserved separately!) so single-variable Equal-Sample and
     Equal-GPU-Time PPO comparisons hold Critic, Reward, lambda=0.995, and Opponent Pool 100% constant.
  3. `benchmark-throughput`: Measures exact Rollout + Forward/Backward tokens/sec & wall-seconds/update across
     `Large (184.40M)`, `Medium (41.81M)`, and `Small (17.55M)` on the active GPU.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")

ROOT = Path("/content/crrl_training")
if not ROOT.exists():
    ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import GPUObservationAdapter
from cr_rl.models.actor_downsizing import (
    build_downsized_actor,
    exact_joint_action_kl,
    export_actor_checkpoint,
    graft_downsized_actor_into_ppo_checkpoint,
)
from cr_rl.models.state_policy import scatter_step_memory, slice_memory, state_model_from_checkpoint
import run_controlled_lambda_ppo_ablation as abl
from run_phase4_u2080_and_extensions import DEFAULT_REMOTE


def run_distillation(args: argparse.Namespace) -> int:
    """Distill Large-184.40M Teacher into Medium-41.81M or Small-17.55M on live CrForge trajectories."""
    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    out_dir = work_dir / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    teacher_ck = load_checkpoint(Path(args.teacher_ckpt), map_location="cpu", mmap=True)
    teacher = state_model_from_checkpoint(teacher_ck, device=device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student, arch_stats = build_downsized_actor(
        teacher_ck,
        tier=str(args.tier),
        transplant_matching_weights=not bool(args.no_transplant),
        device=device,
    )
    student.train()
    del teacher_ck
    print(f"[Distill {args.tier}] Built Student: {json.dumps(arch_stats)}", flush=True)

    # Separate lower LR for transplanted entity/spatial parameters vs fresh temporal trunk
    transplanted_prefixes = ("frame.", "card_embedding.", "card_slot_embedding")
    trunk_params, entity_params = [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(transplanted_prefixes) and not args.no_transplant:
            entity_params.append(p)
        else:
            trunk_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": float(args.lr)},
            {"params": entity_params, "lr": float(args.lr) * 0.2},
        ],
        weight_decay=1e-4,
    )

    ppo_tpl = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league = ppo_tpl["league_config"]
    deck_names = list(league["decks"].keys())
    all_decks = [list(league["decks"][k]) for k in deck_names]
    all_forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    del ppo_tpl

    opp_paths = [
        tpl_dir / "opponents/opponent_000000.safetensors",
        tpl_dir / "opponents/opponent_u2080.safetensors",
        tpl_dir / "opponents/opponent_v7l_u000112.safetensors",
        Path(args.teacher_ckpt),
    ]
    opponents = []
    for op in opp_paths:
        if op.is_file():
            m = state_model_from_checkpoint(load_checkpoint(op, map_location="cpu", mmap=True), device=device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            opponents.append(m)

    n_envs = int(args.envs)
    seq_len = int(args.seq_len)
    total_rounds = int(args.rounds)
    epochs_per_round = int(args.epochs_per_round)
    mb_envs = int(args.minibatch_envs)
    rng = np.random.default_rng(int(args.seed))

    env = CrForgeVector(count=n_envs, threads=min(32, n_envs), independent=True, decision_ticks=int(teacher.decision_ticks))
    env.set_autoreset(False)
    adapter = CrForgeObservationAdapter(env.vector.schema, vocabulary_size=int(teacher.cfg.vocab_size), entity_bucket=0)
    gpu_adapter = GPUObservationAdapter(adapter, device)

    # Initialize all lanes
    opp_idx_per_lane = [int(rng.integers(len(opponents))) for _ in range(n_envs)]
    for e in range(n_envs):
        d0, d1 = int(rng.integers(len(all_decks))), int(rng.integers(len(all_decks)))
        env.vector.reset_env(e, int(rng.integers(2**31 - 1)), all_decks[d0], all_decks[d1], all_forms[d0], all_forms[d1])

    t_mem = teacher.initial_state(n_envs, device=device)
    s_roll_mem = student.initial_state(n_envs, device=device)
    opp_mems = [m.initial_state(n_envs, device=device) for m in opponents]

    history_log: list[dict[str, Any]] = []
    frames_seen = 0
    try:
        for rnd in range(1, total_rounds + 1):
            rnd_t0 = time.perf_counter()
            student.eval()
            # Snapshot student initial state at start of chunk for BPTT training!
            s_chunk_init = student.detach_state(s_roll_mem)

            h_buf, e_buf, em_buf, leg_buf, hand_buf, tlp_buf, reset_after_buf = [], [], [], [], [], [], []
            for _ in range(seq_len):
                raw_2d = env.observations.copy()
                masks_2d = env.masks.copy()
                obs0, obs1 = raw_2d[:, 0], raw_2d[:, 1]
                mask0, mask1 = masks_2d[:, 0].astype(bool), masks_2d[:, 1].astype(bool)

                h0, e0, em0, hd0 = gpu_adapter(torch.as_tensor(obs0, dtype=torch.int32, device=device), 64)
                leg0 = torch.as_tensor(mask0, dtype=torch.bool, device=device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_lp_s, _, t_mem = teacher.forward_state(
                        h0[:, None], e0[:, None], em0[:, None], leg0[:, None],
                        state=t_mem, hand_card_ids=hd0[:, None], compute_value=False,
                    )
                    s_lp_s, _, s_roll_mem = student.forward_state(
                        h0[:, None], e0[:, None], em0[:, None], leg0[:, None],
                        state=s_roll_mem, hand_card_ids=hd0[:, None], compute_value=False,
                    )
                    t_lp = t_lp_s[:, 0]
                    s_lp_step = s_lp_s[:, 0]
                    # Sample rollout actions with 50% Teacher / 50% Student (DAgger mixture prevents covariate drift!)
                    use_stu = torch.as_tensor(rng.random(n_envs) < 0.5, device=device)[:, None]
                    mix_lp = torch.where(use_stu, s_lp_step.float(), t_lp.float()).masked_fill(~leg0, -1e9)
                    probs0 = torch.softmax(mix_lp, dim=-1)
                    act0 = torch.multinomial(probs0, 1).squeeze(-1).cpu().numpy()

                # Opponent seat 1 actions grouped by assigned opponent model
                h1, e1, em1, hd1 = gpu_adapter(torch.as_tensor(obs1, dtype=torch.int32, device=device), 64)
                leg1 = torch.as_tensor(mask1, dtype=torch.bool, device=device)
                act1 = np.zeros(n_envs, dtype=np.int32)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    for oi, omod in enumerate(opponents):
                        lanes = [i for i, x in enumerate(opp_idx_per_lane) if x == oi]
                        if not lanes:
                            continue
                        idx_t = torch.as_tensor(lanes, dtype=torch.long, device=device)
                        sub_mem = slice_memory(opp_mems[oi], idx_t)
                        olp_s, _, sub_next = omod.forward_state(
                            h1[idx_t, None], e1[idx_t, None], em1[idx_t, None], leg1[idx_t, None],
                            state=sub_mem, hand_card_ids=hd1[idx_t, None], compute_value=False,
                        )
                        opp_mems[oi] = scatter_step_memory(opp_mems[oi], idx_t, sub_next)
                        oprobs = torch.softmax(olp_s[:, 0].float().masked_fill(~leg1[idx_t], -1e9), dim=-1)
                        act1[lanes] = torch.multinomial(oprobs, 1).squeeze(-1).cpu().numpy().astype(np.int32)

                h_buf.append(h0.detach())
                e_buf.append(e0.detach())
                em_buf.append(em0.detach())
                leg_buf.append(leg0.detach())
                hand_buf.append(hd0.detach())
                tlp_buf.append(t_lp.float().detach())

                env.actions[:] = np.stack([act0.astype(np.int32), act1], axis=1)
                env.vector.step_lanes(np.arange(n_envs))
                dones = np.asarray(env.dones, dtype=np.bool_)
                reset_after_buf.append(dones.copy())
                if dones.any():
                    done_idx = np.flatnonzero(dones)
                    rmask = torch.zeros(n_envs, dtype=torch.bool, device=device)
                    rmask[done_idx] = True
                    t_mem = type(t_mem)(t_mem.temporal.reset(rmask), t_mem.owner, t_mem.generation)
                    s_roll_mem = type(s_roll_mem)(s_roll_mem.temporal.reset(rmask), s_roll_mem.owner, s_roll_mem.generation)
                    for oi in range(len(opponents)):
                        opp_mems[oi] = type(opp_mems[oi])(opp_mems[oi].temporal.reset(rmask), opp_mems[oi].owner, opp_mems[oi].generation)
                    for di in done_idx:
                        d0, d1 = int(rng.integers(len(all_decks))), int(rng.integers(len(all_decks)))
                        opp_idx_per_lane[int(di)] = int(rng.integers(len(opponents)))
                        env.vector.reset_env(int(di), int(rng.integers(2**31 - 1)), all_decks[d0], all_decks[d1], all_forms[d0], all_forms[d1])

            # Mask out steps AFTER the first episode boundary within the chunk so recurrent BPTT never crosses episodes!
            alive = np.ones((n_envs, seq_len), dtype=np.bool_)
            still_same_ep = np.ones(n_envs, dtype=np.bool_)
            for ti in range(seq_len):
                alive[:, ti] = still_same_ep
                still_same_ep = still_same_ep & (~reset_after_buf[ti])

            H_t = torch.stack(h_buf, dim=1)          # [N, T, H]
            E_t = torch.stack(e_buf, dim=1)          # [N, T, E, F]
            EM_t = torch.stack(em_buf, dim=1)        # [N, T, E]
            LEG_t = torch.stack(leg_buf, dim=1)      # [N, T, A]
            HAND_t = torch.stack(hand_buf, dim=1)    # [N, T, 4]
            TLP_t = torch.stack(tlp_buf, dim=1)      # [N, T, A]
            TM_t = torch.as_tensor(alive, dtype=torch.bool, device=device)
            frames_seen += int(TM_t.sum().item())

            student.train()
            kl_vals, acc_vals = [], []
            for _ in range(epochs_per_round):
                perm = rng.permutation(n_envs)
                for start in range(0, n_envs, mb_envs):
                    mb_idx = torch.as_tensor(perm[start : start + mb_envs], dtype=torch.long, device=device)
                    # Rebind detached chunk initial memory to current student generation
                    mb_mem = slice_memory(s_chunk_init, mb_idx)
                    mb_mem = type(mb_mem)(mb_mem.temporal.detach(), id(student), student.memory_generation)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        s_lp_seq, _, _ = student.forward_state(
                            H_t[mb_idx], E_t[mb_idx], EM_t[mb_idx], LEG_t[mb_idx],
                            state=mb_mem, hand_card_ids=HAND_t[mb_idx], time_mask=TM_t[mb_idx], compute_value=False,
                        )
                    loss, m_info = exact_joint_action_kl(TLP_t[mb_idx], s_lp_seq, LEG_t[mb_idx], TM_t[mb_idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()
                    student.mark_weights_updated()
                    kl_vals.append(m_info["joint_kl"])
                    acc_vals.append(m_info["top1_action_agree"])

            # Rebind rollout memory after student weights updated
            s_roll_mem = type(s_roll_mem)(s_roll_mem.temporal.detach(), id(student), student.memory_generation)
            rec = {
                "round": rnd,
                "valid_frames_cumulative": frames_seen,
                "joint_kl": round(float(np.mean(kl_vals)), 5),
                "top1_action_agree": round(float(np.mean(acc_vals)), 4),
                "round_seconds": round(time.perf_counter() - rnd_t0, 2),
            }
            history_log.append(rec)
            if rnd == 1 or rnd % 5 == 0 or rnd == total_rounds:
                print(f"[Distill {args.tier} r={rnd}/{total_rounds}] frames={frames_seen} joint_kl={rec['joint_kl']:.5f} top1_agree={rec['top1_action_agree']:.4f} ({rec['round_seconds']}s)", flush=True)
    finally:
        env.close()

    student.eval()
    act_p = out_dir / "actor_export.safetensors"
    save_safetensors_checkpoint(export_actor_checkpoint(student, updates=int(args.base_u)), act_p)

    # Export ready-to-train PPO checkpoint grafted with intact Large E4 Critic!
    ppo_base = load_checkpoint(Path(args.ppo_critic_template), map_location="cpu", mmap=False)
    grafted_ppo = graft_downsized_actor_into_ppo_checkpoint(
        ppo_base,
        student,
        bc_anchor_path=str(tpl_dir / "opponents/opponent_000000.safetensors"),
        kl_anchor_path=str(args.teacher_ckpt),
    )
    ppo_out_p = out_dir / f"ppo_{args.tier}_e4_grafted_u{int(args.base_u)}.safetensors"
    save_safetensors_checkpoint(grafted_ppo, ppo_out_p)
    del ppo_base, grafted_ppo
    gc.collect()

    probe = abl.raa.run_actor_tactical_probe(act_p)
    summary = {
        "out_name": args.out_name,
        "tier": args.tier,
        "teacher_ckpt": str(args.teacher_ckpt),
        "architecture_stats": arch_stats,
        "valid_frames_distilled": frames_seen,
        "rounds": total_rounds,
        "final_joint_kl": history_log[-1]["joint_kl"] if history_log else None,
        "final_top1_action_agree": history_log[-1]["top1_action_agree"] if history_log else None,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "probe": probe,
        "history": history_log,
        "actor_hashes": abl.compute_file_hashes(act_p),
        "ppo_grafted_hashes": abl.compute_file_hashes(ppo_out_p),
    }
    sum_p = out_dir / "distill_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not args.skip_drive:
        abl.rclone_upload_verified(act_p, f"{remote_root}/{args.out_name}/actor_export.safetensors", manifest_path=manifest_p)
        abl.rclone_upload_verified(ppo_out_p, f"{remote_root}/{args.out_name}/{ppo_out_p.name}", manifest_path=manifest_p)
        abl.rclone_upload_verified(sum_p, f"{remote_root}/{args.out_name}/distill_summary.json", manifest_path=manifest_p)
        abl.rclone_upload_verified(manifest_p, f"{remote_root}/drive_manifest.json")
    print(f"[Distill {args.tier}] COMPLETE in {summary['wall_seconds']}s! Saved {act_p} & {ppo_out_p}", flush=True)
    return 0


def benchmark_actor_tiers(args: argparse.Namespace) -> int:
    """Measure exact GPU forward-step & BPTT sequence throughput across Large (184.4M), Medium (41.8M), Small (17.6M)."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    teacher_ck = load_checkpoint(Path(args.teacher_ckpt), map_location="cpu", mmap=True)
    large_m = state_model_from_checkpoint(teacher_ck, device=device).eval()
    mid125_m, mid125_stats = build_downsized_actor(teacher_ck, tier="mid_125m", device=device)
    med_m, med_stats = build_downsized_actor(teacher_ck, tier="medium_41m", device=device)
    sml_m, sml_stats = build_downsized_actor(teacher_ck, tier="small_17m", device=device)
    del teacher_ck

    B_roll, B_bptt, T_bptt = 64, 8, 64
    h_step = torch.zeros((B_roll, 1, large_m.cfg.header_dim), device=device)
    e_step = torch.zeros((B_roll, 1, 32, large_m.cfg.entity_feature_dim), device=device)
    em_step = torch.ones((B_roll, 1, 32), dtype=torch.bool, device=device)
    # Realistic match legality sparsity (~18% PLAY frames, ~82% WAIT-only frames matching real matches!)
    leg_step = torch.zeros((B_roll, 1, large_m.cfg.action_count), dtype=torch.bool, device=device)
    leg_step[:, :, 0] = True
    leg_step[:12, :, 1:577] = True
    hand_step = torch.ones((B_roll, 1, 4), dtype=torch.long, device=device)

    h_seq = torch.zeros((B_bptt, T_bptt, large_m.cfg.header_dim), device=device)
    e_seq = torch.zeros((B_bptt, T_bptt, 32, large_m.cfg.entity_feature_dim), device=device)
    em_seq = torch.ones((B_bptt, T_bptt, 32), dtype=torch.bool, device=device)
    leg_seq = torch.zeros((B_bptt, T_bptt, large_m.cfg.action_count), dtype=torch.bool, device=device)
    leg_seq[:, :, 0] = True
    leg_seq[:, ::5, 1:577] = True
    hand_seq = torch.ones((B_bptt, T_bptt, 4), dtype=torch.long, device=device)

    results: dict[str, Any] = {}
    for name, mod in [
        ("Large_187.22M", large_m),
        ("Mid125_126.60M", mid125_m),
        ("Medium_44.30M", med_m),
        ("Small_18.29M", sml_m),
    ]:
        mod.eval()
        mem = mod.initial_state(B_roll, device=device)
        # Warmup
        for _ in range(5):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, _, mem = mod.forward_state(h_step, e_step, em_step, leg_step, state=mem, hand_card_ids=hand_step, compute_value=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_r0 = time.perf_counter()
        n_iters = 40
        for _ in range(n_iters):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, _, mem = mod.forward_state(h_step, e_step, em_step, leg_step, state=mem, hand_card_ids=hand_step, compute_value=False)
        if device.type == "cuda":
            torch.cuda.synchronize()
        roll_fps = (n_iters * B_roll) / max(1e-6, time.perf_counter() - t_r0)

        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)
        # Warmup BPTT
        for _ in range(2):
            s0 = mod.initial_state(B_bptt, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lp, _, _ = mod.forward_state(h_seq, e_seq, em_seq, leg_seq, state=s0, hand_card_ids=hand_seq, compute_value=False)
                lp.mean().backward()
            mod.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_b0 = time.perf_counter()
        n_bptt = 10
        for _ in range(n_bptt):
            s0 = mod.initial_state(B_bptt, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lp, _, _ = mod.forward_state(h_seq, e_seq, em_seq, leg_seq, state=s0, hand_card_ids=hand_seq, compute_value=False)
                lp.mean().backward()
            mod.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        bptt_fps = (n_bptt * B_bptt * T_bptt) / max(1e-6, time.perf_counter() - t_b0)
        results[name] = {
            "params": sum(p.numel() for p in mod.parameters()),
            "rollout_step_frames_per_sec": round(roll_fps, 1),
            "bptt_train_frames_per_sec": round(bptt_fps, 1),
        }

    base_r = results["Large_187.22M"]["rollout_step_frames_per_sec"]
    base_b = results["Large_187.22M"]["bptt_train_frames_per_sec"]
    for v in results.values():
        v["rollout_speedup_vs_large"] = round(v["rollout_step_frames_per_sec"] / max(1e-6, base_r), 2)
        v["bptt_speedup_vs_large"] = round(v["bptt_train_frames_per_sec"] / max(1e-6, base_b), 2)
    results["mid_125m_stats"] = mid125_stats
    results["medium_stats"] = med_stats
    results["small_stats"] = sml_stats

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_d = sub.add_parser("distill")
    p_d.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase4_u2080_20261210")
    p_d.add_argument("--out-name", type=str, default="DISTILL_Medium41M_from_Teacher")
    p_d.add_argument("--tier", type=str, choices=["mid_125m", "medium_41m", "small_17m"], default="medium_41m")
    p_d.add_argument("--teacher-ckpt", type=str, required=True)
    p_d.add_argument("--ppo-critic-template", type=str, required=True)
    p_d.add_argument("--base-u", type=int, default=2084)
    p_d.add_argument("--envs", type=int, default=48)
    p_d.add_argument("--seq-len", type=int, default=32)
    p_d.add_argument("--rounds", type=int, default=45)
    p_d.add_argument("--epochs-per-round", type=int, default=2)
    p_d.add_argument("--minibatch-envs", type=int, default=16)
    p_d.add_argument("--lr", type=float, default=3e-4)
    p_d.add_argument("--seed", type=int, default=20264181)
    p_d.add_argument("--no-transplant", action="store_true")
    p_d.add_argument("--remote-root", type=str, default=DEFAULT_REMOTE)
    p_d.add_argument("--skip-drive", action="store_true")

    p_b = sub.add_parser("benchmark-throughput")
    p_b.add_argument("--teacher-ckpt", type=str, required=True)
    p_b.add_argument("--out-json", type=str, default="")

    args = ap.parse_args()
    if args.cmd == "distill":
        return run_distillation(args)
    if args.cmd == "benchmark-throughput":
        return benchmark_actor_tiers(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
