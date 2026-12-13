#!/usr/bin/env python3
"""Step 5 Controlled Single-Variable Actor Anti-Collapse Ablation + Fixed-Opponent-Pool Eval.

Strictly complies with all 6 experimental norms:
  1. Isolated experimental workspace (`/tmp/actor_ablation_v2`) — NEVER mutates production checkpoints!
  2. Identical locked starting state across all Actor arms:
       - Clean `Human_BC` Actor (`opponent_000000.safetensors`, `adcfc54c811f7725`) + `kl_anchor = Human_BC`
       - Winning Step-4 Unfrozen-130M Multi-Head Critic (`E3_unmasked_MultiHead`, already aligned to `Human_BC`,
         `Test_MC EV* = 0.5594`, `Spearman rho = 0.7479`, `Bias = -0.024`)
       - Identical 151-deck symmetric league, identical pure zero-sum Reward (`army=0, overflow=0`),
         zero heuristic entropy/barrier band-aids, identical RNG seeds.
  3. Single-variable Actor ablations (`--updates 12` live PPO updates = ~2M frames / ~5,000 full games each):
       - `A0_Base`: Production v8 Actor (`detach_reserved_in_wait=False`, `anchor_cond_play_kl_weight=0.0`,
         `anchor_kl_deadzone=0.003`).
       - `A1_DetachReserved` (1 var vs A0): `detach_reserved_in_wait=True` (zero forward diff, eliminates
         unaffordable-slot positive gradient leak on WAIT frames).
       - `A2_DetachAndCondKL` (1 var vs A1): `detach_reserved_in_wait=True`, `anchor_cond_play_kl_weight=0.25`,
         `anchor_kl_deadzone=0.0` (de-attenuated pure Reverse-KL on conditional playable-slot distribution).
  4. Evaluates EVERY arm (and `Human_BC` baseline) on BOTH:
       - Standardized 10-column Actor tactical & 8-card probability probe (`mac_cloud_monitor.py` exact probe!)
       - Fixed-Opponent-Pool 128-game Symmetric Mirror Winrate (`eval_fixed_opponent_pool.py`) with 95% CIs!
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.models.state_policy import state_value_model_from_checkpoint
from eval_fixed_opponent_pool import eval_actor_vs_fixed_pool


def build_base_start_checkpoint(
    *,
    run_dir: Path,
    mh_critic_pt: Path,
    out_path: Path,
) -> Path:
    """Create a clean starting `.safetensors` with `Human_BC` Actor + `E3_unmasked_MultiHead` Critic."""
    if out_path.is_file():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prod_ckpt = load_checkpoint(run_dir / "ppo_latest.safetensors", map_location="cpu")
    bc_ckpt = load_checkpoint(run_dir / "opponents/opponent_000000.safetensors", map_location="cpu")

    # Load winning E3_unmasked_MultiHead critic weights cleanly into a StateValueNetwork state_dict
    critic = state_value_model_from_checkpoint(prod_ckpt, device="cpu")
    saved_mh = torch.load(mh_critic_pt, map_location="cpu", weights_only=False)
    critic.load_state_dict(saved_mh["critic"], strict=False)
    if saved_mh.get("multi_head") is not None:
        critic.critic_multi_head.load_state_dict(saved_mh["multi_head"], strict=True)

    # Assemble clean base checkpoint (fresh optimizers, clean Human_BC actor, aligned MultiHead critic!)
    base = dict(prod_ckpt)
    base["model"] = copy.deepcopy(bc_ckpt["model"])
    base["critic"] = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    base["updates"] = 0
    for drop_k in ("optimizer", "actor_optimizer", "critic_optimizer", "amp_scaler", "critic_amp_scaler", "adaptive_actor_lr"):
        base.pop(drop_k, None)
    save_safetensors_checkpoint(base, out_path)
    del prod_ckpt, bc_ckpt, critic, saved_mh, base
    gc.collect()
    return out_path


def run_actor_tactical_probe(actor_ckpt_path: Path) -> dict[str, Any]:
    """Run the exact standardized 10-column Actor tactical probe matching `mac_cloud_monitor.py`."""
    probe_script = f"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch

os.environ["CRRL_ALLOW_TF32"] = "0"
ROOT = Path("/content/crrl_training")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".cache/vendor/crforge/python"))

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from run_nulls_dryrun import build_policy_inference

tables = Path("/root/.crforge/tables/16.635.3")
if not tables.is_dir():
    tables = next(Path("/root/.crforge/tables").glob("*"))
vocab = Vocabulary.from_tables(tables)

ckpt_a = load_checkpoint(Path({str(actor_ckpt_path)!r}), map_location="cpu", mmap=True)
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model, infer, _ = build_policy_inference(ckpt_a, device, compute_value=False, precision="fp16", use_cuda_graph=False)

CARDS_8 = [
    ("Elixir Collector", 6), ("ZapMachine", 6), ("Giant", 5), ("Rage", 2),
    ("Wizard", 5), ("DarkPrince", 4), ("MinionHorde", 5), ("MiniPekka", 4),
]

def eval_actor_state(hand_names, hand_costs, elixir_int, enemy_spec, enemy_y=14500):
    hand_ids = [vocab.row_id(n) for n in hand_names]
    deck_full = list(dict.fromkeys(hand_names + [c[0] for c in CARDS_8]))[:8]
    deck_ids = [vocab.row_id(n) for n in deck_full]
    obs = np.zeros(S.SEAT_INTS, dtype=np.int32)
    obs[S.H_TICK] = 1200
    obs[S.H_ELIXIR] = elixir_int
    obs[S.H_HAND_CARD:S.H_HAND_CARD + 4] = hand_ids
    obs[S.H_HAND_COST:S.H_HAND_COST + 4] = hand_costs
    obs[S.H_NEXT_CARD] = vocab.row_id("Giant")
    obs[S.H_DECK:S.H_DECK + 8] = deck_ids
    obs[S.H_DECISION_TICKS] = 8
    obs[S.H_PLAY_DELAY_TICKS] = 20
    obs[S.H_EPISODE_STEP] = 150
    obs[S.H_TIME_MS] = 60000
    obs[S.H_SECTION_LEFT_MS] = 120000
    obs[S.H_DECK_LEVEL:S.H_DECK_LEVEL + 8] = 11
    obs[S.H_TOWERS:S.H_TOWERS + 12] = [4837, 4837, 3041, 3041, 3041, 3041, 4837, 4837, 3041, 3041, 3041, 3041]
    towers = [
        (0, 9000, 3000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (0, 3500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (0, 14500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 9000, 29000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
        (1, 3500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
        (1, 14500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
    ]
    idx = 0
    for side, x, y, hp, mhp, tname, flg in towers:
        at = S.HEADER_INTS + idx * S.ENTITY_INTS
        obs[at + S.E_ID] = idx + 1; obs[at + S.E_KIND] = S.KIND_TOWER; obs[at + S.E_SIDE] = side
        obs[at + S.E_ROW] = vocab.row_id(tname); obs[at + S.E_X] = x; obs[at + S.E_Y] = y
        obs[at + S.E_HP] = hp; obs[at + S.E_MAX_HP] = mhp; obs[at + S.E_FLAGS] = flg; obs[at + S.E_LEVEL] = 11
        idx += 1
    ename, ehp, eair, count = enemy_spec
    if ename:
        for k in range(count):
            at = S.HEADER_INTS + idx * S.ENTITY_INTS
            obs[at + S.E_ID] = 100 + k; obs[at + S.E_KIND] = S.KIND_CHARACTER; obs[at + S.E_SIDE] = 1
            obs[at + S.E_ROW] = vocab.row_id(ename)
            obs[at + S.E_X] = 3500 + (k % 3) * 600; obs[at + S.E_Y] = enemy_y + (k // 3) * 600
            obs[at + S.E_HP] = ehp; obs[at + S.E_MAX_HP] = ehp; obs[at + S.E_STATE] = 1
            obs[at + S.E_FLAGS] = S.F_ALIVE | S.F_AWAKE | (S.F_AIR if eair else 0); obs[at + S.E_LEVEL] = 11
            idx += 1
    obs[S.H_ENTITY_COUNT] = idx
    leg = np.zeros(2307, dtype=bool); leg[0] = True
    cur_e = elixir_int // 10000
    for s in range(4):
        if hand_costs[s] <= cur_e:
            r_lim = 32 if hand_names[s] == "Rage" else 15
            for r in range(r_lim):
                leg[1 + s * 576 + r * 18 : 1 + s * 576 + (r + 1) * 18] = True
    infer.reset()
    for _ in range(3):
        lp, _ = infer.evaluate(obs[None], leg[None], compute_value=False)
    p = np.exp(np.clip(lp[0].cpu().numpy(), -80, 0)); p[~leg] = 0; p /= p.sum()
    sp = [float(p[1 + i * 576 : 1 + (i + 1) * 576].sum()) for i in range(4)]
    tot_play = max(1e-9, sum(sp))
    return float(p[0]), {{hand_names[i]: round(100.0 * sp[i] / tot_play, 1) for i in range(4)}}

h4 = ["Wizard", "DarkPrince", "MiniPekka", "MinionHorde"]
c4 = [5, 4, 4, 5]
_, vs_empty = eval_actor_state(h4, c4, 85000, ("", 0, False, 0))
_, vs_wiz = eval_actor_state(h4, c4, 85000, ("Wizard", 755, False, 1))
_, vs_bal = eval_actor_state(h4, c4, 85000, ("Balloon", 1680, True, 1))
wait_5e, _ = eval_actor_state(["Elixir Collector", "ZapMachine", "Rage", "Wizard"], [6, 6, 2, 5], 50000, ("", 0, False, 0))
_, heavy_empty = eval_actor_state(["Elixir Collector", "ZapMachine", "Giant", "Rage"], [6, 6, 5, 2], 85000, ("", 0, False, 0))
empty_8 = {{**vs_empty, **heavy_empty}}
out = {{
    "empty_8": empty_8,
    "horde_vs_wiz": vs_wiz["MinionHorde"],
    "vs_wiz": vs_wiz,
    "vs_bal": vs_bal,
    "wait_5e": round(100.0 * wait_5e, 1),
}}
print("PROBE_RESULT:" + json.dumps(out))
"""
    p = subprocess.run([sys.executable, "-u", "-c", probe_script], capture_output=True, text=True)
    for ln in reversed(p.stdout.splitlines()):
        if ln.startswith("PROBE_RESULT:"):
            return json.loads(ln[len("PROBE_RESULT:"):])
    raise RuntimeError(f"Probe failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")


def run_one_actor_arm(
    arm_name: str,
    *,
    base_ckpt_path: Path,
    run_dir: Path,
    work_root: Path,
    updates: int,
    detach_reserved: bool,
    cond_play_kl_w: float,
    anchor_deadzone: float,
    critic_lr: float = 5.0e-6,
    critic_head_scale: float = 60.0,
    n_pairs_per_opp: int = 16,
    seed: int,
) -> dict[str, Any]:
    from cr_rl.training.state_selfplay import PersistentStateSelfplay

    arm_dir = work_root / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    res_json = arm_dir / "arm_summary.json"
    if res_json.is_file():
        return json.loads(res_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Link opponents & copy base checkpoint into isolated arm_dir
    opp_link = arm_dir / "opponents"
    if not opp_link.exists():
        os.symlink(run_dir / "opponents", opp_link)
    arm_ckpt = arm_dir / "ppo_latest.safetensors"
    shutil.copyfile(base_ckpt_path, arm_ckpt)
    pool_src = run_dir / "opponent_pool.json"
    if pool_src.is_file():
        pool_data = json.loads(pool_src.read_text(encoding="utf-8"))
        existing_opps = {p.name for p in (run_dir / "opponents").glob("*.safetensors")}
        clean_entries = []
        for entry in pool_data.get("entries", []):
            ckpt_name = Path(str(entry.get("checkpoint", ""))).name
            if ckpt_name in existing_opps:
                entry = dict(entry)
                entry["checkpoint"] = f"opponents/{ckpt_name}"
                clean_entries.append(entry)
        pool_data["entries"] = clean_entries
        (arm_dir / "opponent_pool.json").write_text(json.dumps(pool_data, indent=2), encoding="utf-8")

    prod_hdr = load_checkpoint(base_ckpt_path, map_location="cpu")
    saved = copy.deepcopy(prod_hdr.get("training_args") or prod_hdr.get("args") or {})
    del prod_hdr

    bc_anchor = run_dir / "opponents/opponent_000000.safetensors"
    saved.update(
        out=str(arm_dir),
        resume=str(arm_ckpt),
        backup_dir=None,
        async_publication=False,
        bc_anchor=str(bc_anchor),
        kl_anchor=str(bc_anchor),
        ema_decay=0.0,
        updates=int(updates),
        seed=int(seed),
        envs=512,
        steps=128,
        env_threads=min(32, len(os.sched_getaffinity(0))),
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
        batch_size=12,
        actor_batch_size=12,
        critic_batch_size=16,
        actor_effective_batch_size=36000,
        critic_effective_batch_size=4096,
        merge_small_tail_group=True,
        epochs=2,
        critic_epochs=1,  # 1.0x streaming pass — matches our verified Step-4 recipe!
        critic_warmup_epochs=1,
        critic_replay_max_segments=1024,
        critic_replay_sample_segments=256,
        learning_rate=2.0e-7,
        resume_actor_learning_rate=2.0e-7,
        actor_head_lr_scale=2.0,
        actor_bridge_lr_scale=80.0,
        actor_tactical_direct_lr_scale=250.0,
        adam_beta1=0.9,
        adam_beta2=0.99,
        adaptive_actor_lr=True,
        adaptive_actor_lr_min=1.5e-7,
        adaptive_actor_lr_max=2.0e-7,
        override_adaptive_actor_lr=True,
        # Winning Step-4 Multi-Head Unfrozen 130M Critic settings!
        use_multi_head_critic=True,
        critic_unfreeze_top_layers=4,
        freeze_critic_encoder=False,
        critic_learning_rate=float(critic_lr),
        resume_critic_learning_rate=float(critic_lr),
        critic_head_lr_scale=1.0,
        critic_dual_head_lr_scale=float(critic_head_scale),
        critic_trunk_weight_decay=0.01,
        critic_head_weight_decay=0.01,
        critic_privileged_dropout=0.0,
        critic_warmup_updates=0,  # Critic ALREADY aligned on 802K Human_BC frames!
        # Single-variable Actor controls!
        detach_reserved_in_wait=bool(detach_reserved),
        anchor_cond_play_kl_weight=float(cond_play_kl_w),
        anchor_kl_coef=0.012,
        anchor_card_forward_weight=0.0,
        anchor_per_frame_deadzone=True,
        anchor_kl_deadzone=float(anchor_deadzone),
        anchor_wait_tile_kl_weight=0.15,
        reference_kl_coef=0.005,
        target_card_kl=0.025,
        target_tile_kl=0.030,
        continue_after_kl_reject=True,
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
        entropy_coef=0.0,
        card_entropy_coef=0.0,
        tile_entropy_coef=0.0,
        play_slot_entropy_coef=0.0,
        hand_card_barrier_coef=0.0,
        opponent_tile_argmax=False,
        max_initial_logp_error=0.05,
        reserve_to_wait=True,
        action_delay_min=6,
        action_delay_max=12,
        allow_reward_migration=True,
        allow_deck_migration=True,
        ppo_only=True,
        lookahead_distill=False,
        macro_search=False,
        vine_ppo=False,
        decks=str(ROOT / "configs/decks_curated_100.yaml"),
        expand_decks=str(ROOT / "configs/decks_expansion_full_meta.yaml"),
        uniform_decks=True,
        focal_deck_prob=0.0,
        symmetric_weak_deck_boost=0.0,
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
        continuous_pool_admission=False,
        async_checkpoint=False,
        checkpoint_first_update=False,
        checkpoint_interval=updates,
        publication_interval=updates,
        validation_interval=0,
        progress_jsonl=str(arm_dir / "progress.jsonl"),
        tensorboard_dir=None,
        wandb=False,
    )

    trainer = PersistentStateSelfplay(SimpleNamespace(**saved))
    try:
        trainer.run()
    finally:
        trainer.close()
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # Parse per-update metrics from arm_dir/progress.jsonl
    upd_rows = []
    prog = arm_dir / "progress.jsonl"
    if prog.is_file():
        for ln in prog.read_text(encoding="utf-8").splitlines():
            if '"phase": "state_ppo"' in ln:
                d = json.loads(ln)
                m = d.get("metrics") or {}
                ph = m.get("phase_ev_mc") or {}
                upd_rows.append(
                    {
                        "u": int(d.get("update", 0)),
                        "ev_mc": round(float(m.get("ev_mc", 0) or 0), 4),
                        "early": round(float(ph.get("early_0_60s", 0) or 0), 4),
                        "mid": round(float(ph.get("mid_60_120s", 0) or 0), 4),
                        "late": round(float(ph.get("late_120s_plus", 0) or 0), 4),
                        "slope": round(float(m.get("mc_calib_slope", 0) or 0), 4),
                        "bias": round(float(m.get("mc_bias", 0) or 0), 4),
                        "mae": round(float(m.get("mc_mae", 0) or 0), 4),
                        "anchor_kl": round(float(m.get("anchor_kl", 0) or 0), 5),
                        "card_ent": round(float(m.get("card_entropy", 0) or 0), 4),
                    }
                )

    actor_exp = arm_dir / "actor_export.safetensors"
    if not actor_exp.is_file():
        actor_exp = arm_dir / "ppo_latest.safetensors"

    probe_out = run_actor_tactical_probe(actor_exp)
    pool_eval = eval_actor_vs_fixed_pool(actor_exp, run_dir=run_dir, n_pairs_per_opp=int(n_pairs_per_opp), seed=20261209)
    summary = {
        "arm_name": arm_name,
        "updates": updates,
        "config": {
            "detach_reserved_in_wait": detach_reserved,
            "anchor_cond_play_kl_weight": cond_play_kl_w,
            "anchor_kl_deadzone": anchor_deadzone,
            "critic_lr": critic_lr,
            "critic_head_scale": critic_head_scale,
            "n_pairs_per_opp": n_pairs_per_opp,
        },
        "update_curve": upd_rows,
        "probe": probe_out,
        "fixed_pool_eval": pool_eval,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    res_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    subprocess.run(
        ["rclone", "copyto", str(res_json), f"gdrive:cr_rl_ppo/benchmarks/actor_ablation_v2/{arm_name}_summary.json", "--retries", "3"],
        check=False,
    )
    print(
        f"=== ACTOR ARM [{arm_name}] FixedPool={pool_eval['overall_score_rate']} CI95={pool_eval['overall_ci95']} | "
        f"Rage={probe_out['empty_8']['Rage']}% Pump={probe_out['empty_8']['Elixir Collector']}% "
        f"HordeVsWiz={probe_out['horde_vs_wiz']}% Wait5e={probe_out['wait_5e']}% ({summary['wall_seconds']}s) ===",
        flush=True,
    )
    return summary


def main() -> None:
    os.chdir(ROOT)
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=str, default="/tmp/actor_ablation_v2")
    ap.add_argument("--mh-critic", type=str, default="/tmp/bench_v2/ablation_results/ckpts/E3_unmasked_MultiHead_s202.pt")
    ap.add_argument("--base-name", type=str, default="base_start.safetensors")
    ap.add_argument("--updates", type=int, default=12)
    ap.add_argument("--critic-lr", type=float, default=5.0e-6)
    ap.add_argument("--critic-head-scale", type=float, default=60.0)
    ap.add_argument("--n-pairs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--arms", type=str, default="Human_BC,A0_Base,A1_DetachReserved,A2_DetachAndCondKL")
    args = ap.parse_args()

    run_dir = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    base_ckpt_path = build_base_start_checkpoint(
        run_dir=run_dir, mh_critic_pt=Path(args.mh_critic), out_path=work_root / args.base_name
    )

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = []

    if "Human_BC" in arm_list:
        bc_p = run_dir / "opponents/opponent_000000.safetensors"
        bc_json = work_root / "Human_BC_baseline.json"
        if bc_json.is_file():
            bc_res = json.loads(bc_json.read_text(encoding="utf-8"))
        else:
            pr = run_actor_tactical_probe(bc_p)
            ev = eval_actor_vs_fixed_pool(bc_p, run_dir=run_dir, n_pairs_per_opp=16, seed=20261209)
            bc_res = {"arm_name": "Human_BC", "probe": pr, "fixed_pool_eval": ev}
            bc_json.write_text(json.dumps(bc_res, indent=2), encoding="utf-8")
        results.append(bc_res)
        print(
            f"=== BASELINE [Human_BC] FixedPool={bc_res['fixed_pool_eval']['overall_score_rate']} "
            f"CI95={bc_res['fixed_pool_eval']['overall_ci95']} | "
            f"Rage={bc_res['probe']['empty_8']['Rage']}% Pump={bc_res['probe']['empty_8']['Elixir Collector']}% "
            f"HordeVsWiz={bc_res['probe']['horde_vs_wiz']}% Wait5e={bc_res['probe']['wait_5e']}% ===",
            flush=True,
        )

    specs = {
        "A0_Base": dict(detach_reserved=False, cond_play_kl_w=0.0, anchor_deadzone=0.003),
        "A1_DetachReserved": dict(detach_reserved=True, cond_play_kl_w=0.0, anchor_deadzone=0.003),
        "A2_DetachAndCondKL": dict(detach_reserved=True, cond_play_kl_w=0.25, anchor_deadzone=0.0),
        "A3_CondKLOnly": dict(detach_reserved=False, cond_play_kl_w=0.25, anchor_deadzone=0.0),
        "A4_E4MSE_Live": dict(detach_reserved=False, cond_play_kl_w=0.0, anchor_deadzone=0.003),
    }
    for name in arm_list:
        if name not in specs:
            continue
        res = run_one_actor_arm(
            name, base_ckpt_path=base_ckpt_path, run_dir=run_dir, work_root=work_root,
            updates=args.updates, seed=args.seed,
            critic_lr=args.critic_lr, critic_head_scale=args.critic_head_scale,
            n_pairs_per_opp=args.n_pairs, **specs[name],
        )
        results.append(res)

    out_all = work_root / "actor_ablation_summary.json"
    out_all.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ACTOR_ABLATION_V2_COMPLETE:", str(out_all), flush=True)


if __name__ == "__main__":
    main()
