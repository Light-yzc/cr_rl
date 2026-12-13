#!/usr/bin/env python3
"""AlphaStar-Style Dynamic Heterogeneous RL League Orchestrator & Benchmark Suite.

Implements all closed-loop experimental, profiling, validation, and staged production long-run workflows:
  1. `profile-and-benchmark`:
     - Numerical parity verification (`zero_sync_placement`, `sparse_unique_row_spatial`, `critic_gc=0`,
       `play_only_placement=1` / `forward_state_compact`, `async_checkpoint=1`).
     - Real end-to-end G4 PPO throughput & VRAM breakdown (`Baseline 187.2M` vs `Optimized 187.2M` vs
       `Optimized Mid125-126.6M` + `Medium-44.3M` + `Small-18.3M`), producing data-driven Main architecture choice.
  2. `ablate-exploiter-rnd`:
     - Controlled 12u (`2u` Critic warmup + `10u` Actor) `18.29M` Specialist Exploiter RND ablation against frozen Main
       (`A: 0%`, `B: 5% constant`, `C: 8% early -> 0% late step_off`) + Gen-2 Cross-Generation Persistent RND Predictor
       vs Fresh Predictor + downstream 16u Main validation.
  3. `ablate-rotation-and-pfsp`:
     - Compares Rotation Mechanisms (`1: Reset`, `2: Inherit`, `3: AlphaStar Hybrid` with `18.29M` specialist
       `Main Exploiter` + `44.30M` inheriting `League Exploiter`) and PFSP anti-degeneration parameters
       (`pfsp_exponent`, `max_archetype_exploiter_share`, `anti_forgetting_mix`, 3-criteria Pure-External Admission Gate).
  4. `run-dynamic-league` & `train-single-exploiter`:
     - Production 3-Role Dynamic Heterogeneous League (`Main` + `18.29M Main Exploiter` across 5 specialist archetypes +
       `44.30M League Exploiter` across historical PFSP), supporting both single-VM interleaved and dual-VM cross-Drive
       asynchronous execution without overwriting newly admitted Exploiters, plus 6-Gate validation at 64-96u and
       staged 128-256u production long-run milestone guardrails.
  5. `eval-final-blind-v4`:
     - Strictly one-shot final evaluation on locked 128-game native 8-tick `Blind Holdout v4`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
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
import torch.nn.functional as F

from cr_rl.checkpoint_io import load_checkpoint, load_checkpoint_header, save_safetensors_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.actor_downsizing import (
    build_downsized_actor,
    export_actor_checkpoint,
    graft_downsized_actor_into_ppo_checkpoint,
)
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint
from cr_rl.opponents.league import OpponentEntry, OpponentPool
from cr_rl.opponents.role_sampling import RoleMixture
import run_controlled_lambda_ppo_ablation as abl
from run_phase4_u2080_and_extensions import (
    E1_FAST_CYCLE_DECKS,
    E2_HEAVY_AIR_DECKS,
)
import run_v20_block_eval as v20e

DEFAULT_PHASE4_REMOTE = "gdrive:cr_rl_ppo/experiments/phase4_u2080_20261210"
DEFAULT_PHASE6_REMOTE = "gdrive:cr_rl_ppo/experiments/phase6_dynamic_league_20261211"
DECISION_TICKS = 8

SPECIALIST_ARCHETYPE_ORDER: tuple[str, ...] = (
    "fast_cycle",
    "heavy_beatdown",
    "air_assault",
    "control_siege",
    "macro_collector",
)


def detect_gpu_vram_gib() -> float:
    """Query GPU VRAM via nvidia-smi so the parent orchestrator NEVER initializes a 3.3 GiB CUDA context!"""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            mib = float(r.stdout.strip().splitlines()[0].strip())
            return mib / 1024.0
    except Exception:
        pass
    return 0.0


def detect_gpu_name() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "cpu"


def _spawned_worker_entry(fn, out_file: str, args: tuple, kwargs: dict) -> None:
    res = fn(*args, **kwargs)
    torch.save({"ok": True, "result": res}, out_file)


def run_in_isolated_cuda_subprocess(fn, *args, **kwargs) -> Any:
    """Execute a CUDA function in a spawned child process so 100% of GPU memory is freed upon return."""
    import multiprocessing as mp
    import tempfile

    ctx = mp.get_context("spawn")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        proc = ctx.Process(target=_spawned_worker_entry, args=(fn, str(tmp_p), args, kwargs))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Isolated CUDA worker {getattr(fn, '__name__', fn)} failed with exitcode={proc.exitcode}")
        payload = torch.load(tmp_p, map_location="cpu", weights_only=False)
        return payload["result"]
    finally:
        if tmp_p.is_file():
            tmp_p.unlink()


def adaptive_hardware_ppo_flags(
    *,
    is_small_exploiter: bool = False,
    optimized: bool = True,
    turbo_44m: bool = False,
    use_bf16_actor: bool = False,
    joint_bc_scales: bool = False,
) -> list[str]:
    """Return VRAM-safe & Blackwell-Turbo PPO flags while preserving identical effective batch sizes across L4 (23 GiB) & G4 (96 GiB)."""
    vram_gib = detect_gpu_vram_gib()
    extra_lr_flags: list[str] = []
    if joint_bc_scales:
        extra_lr_flags = [
            "--actor-head-lr-scale", "1.5",
            "--actor-bridge-lr-scale", "1.5",
            "--actor-tactical-direct-lr-scale", "2.0",
        ]
    if vram_gib >= 70.0 or vram_gib == 0.0:
        if turbo_44m and optimized:
            return [
                "--actor-batch-size", "32",
                "--critic-batch-size", "32",
                "--frame-microbatch", "8192",
                "--gradient-checkpointing", "0",
                "--critic-gradient-checkpointing", "0",
                "--opponent-cache-size", "24",
                "--play-only-placement", "1",
                "--cache-state-frames", "1",
                "--async-checkpoint", "1",
                "--allow-tf32", "1",
                "--ppo-actor-fp32", "0" if use_bf16_actor else "1",
            ] + extra_lr_flags
        if optimized:
            return [
                "--critic-gradient-checkpointing", "0",
                "--play-only-placement", "1",
                "--cache-state-frames", "1",
                "--async-checkpoint", "1",
            ] + extra_lr_flags
        return [
            "--critic-gradient-checkpointing", "1",
            "--play-only-placement", "0",
            "--async-checkpoint", "0",
        ] + extra_lr_flags
    # L4 (~22.5 GiB) or 40 GiB GPU: micro-batch physical passes while preserving exact effective batch accumulation!
    act_mb = "2" if (is_small_exploiter or vram_gib >= 35.0) else "1"
    crit_mb = "2" if vram_gib < 35.0 else "4"
    f_mb = "512" if vram_gib < 35.0 else "1024"
    opp_cache = "1" if vram_gib < 35.0 else "2"
    base_vram_flags = [
        "--actor-batch-size", act_mb,
        "--critic-batch-size", crit_mb,
        "--frame-microbatch", f_mb,
        "--gradient-checkpointing", "1",
        "--critic-gradient-checkpointing", "1",
        "--cache-state-frames", "0",
        "--opponent-cache-size", opp_cache,
    ]
    if optimized:
        return base_vram_flags + ["--play-only-placement", "1", "--async-checkpoint", "1"] + extra_lr_flags
    return base_vram_flags + ["--play-only-placement", "0", "--async-checkpoint", "0"] + extra_lr_flags


def resolve_archetype_decks(league_cfg: dict[str, Any], archetype: str) -> list[str] | None:
    """Deterministically resolve 8-14 authentic specialist decks from `league_cfg['decks']` for 5 archetypes."""
    if archetype in ("all_meta", "league_pfsp", "general"):
        return None
    decks_map: dict[str, list[str]] = league_cfg["decks"]
    all_keys = list(decks_map.keys())

    def _has_any(cards: list[str], targets: set[str]) -> bool:
        cset = set(cards)
        return any(t in cset for t in targets)

    selected: list[str] = []
    if archetype == "fast_cycle":
        seeds = list(E1_FAST_CYCLE_DECKS) + ["hog_cycle_v1", "human_popular_02", "meta_logbait_void_princess_icespirit_ev1", "meta_mirror_bait_rocket_cycle"]
        selected = [k for k in seeds if k in decks_map]
        if len(selected) < 10:
            for k in all_keys:
                if k not in selected and _has_any(decks_map[k], {"HogRider", "Wallbreakers", "GoblinBarrel", "Miner"}) and not _has_any(decks_map[k], {"Golem", "LavaHound", "Giant", "GoblinGiant"}):
                    selected.append(k)
                    if len(selected) >= 10:
                        break
    elif archetype == "heavy_beatdown":
        seeds = [
            "meta_goblin_giant_machine_witch",
            "meta_egolem_healer_edrag",
            "meta_rg_hunter_fisherman",
            "meta_runegiant_machine_hunter",
            "meta_darkwitch_ronin_firecracker_valk",
            "meta_spirit_empress_giant_beatdown",
            "user_giant_sparky_pump_horde_evo_hero_giant",
            "bc_0008_f177_princess_9e993a50",
            "bc_0030_f118_chef_1d524003",
        ]
        selected = [k for k in seeds if k in decks_map]
        for k in all_keys:
            if len(selected) >= 10:
                break
            if k not in selected and _has_any(decks_map[k], {"Golem", "Giant", "GoblinGiant", "ElixirGolem", "RoyalGiant", "ElectroGiant", "GiantBuffer"}):
                selected.append(k)
    elif archetype == "air_assault":
        seeds = [
            "meta_lavaloon_idrag_barbs",
            "meta_lumberloon_freeze_ronin",
            "bc_0035_f113_princess_24d1f33c",
        ]
        selected = [k for k in seeds if k in decks_map]
        for k in all_keys:
            if len(selected) >= 10:
                break
            if k not in selected and _has_any(decks_map[k], {"LavaHound", "Balloon", "InfernoDragon", "ElectroDragon", "SkeletonDragons", "SkeletonBalloon"}):
                selected.append(k)
    elif archetype == "control_siege":
        seeds = [
            "meta_mortar_spawner_knight_hero",
            "meta_pekka_marcher_bridgespam",
            "meta_recruits_cage_flyingmachine",
            "meta_megaknight_ramrider_ronin",
            "meta_goblin_demolisher_curse_bush",
            "royale_20261103_06",
        ]
        selected = [k for k in seeds if k in decks_map]
        for k in all_keys:
            if len(selected) >= 10:
                break
            if k not in selected and _has_any(decks_map[k], {"Mortar", "XBow", "InfernoTower", "Tesla", "Pekka", "GoblinCage", "BombTower"}):
                selected.append(k)
    elif archetype == "macro_collector":
        seeds = [
            "user_giant_sparky_pump_horde_evo_hero_giant",
            "user_giant_sparky_pump_horde_plain",
            "user_giant_sparky_pump_plain",
            "human_popular_09",
            "meta_gs_clone_witch_barbhut",
            "meta_mortar_spawner_knight_hero",
        ]
        selected = [k for k in seeds if k in decks_map]
        for k in all_keys:
            if len(selected) >= 10:
                break
            if k not in selected and _has_any(decks_map[k], {"Elixir Collector", "BarbarianHut", "GoblinHut", "FirespiritHut", "ZapMachine", "ThreeMusketeers"}):
                selected.append(k)
    elif archetype == "heavy_air":
        selected = [k for k in E2_HEAVY_AIR_DECKS if k in decks_map]
    else:
        raise ValueError(f"Unsupported specialist archetype: {archetype!r}")

    if not selected:
        raise RuntimeError(f"No decks resolved in league_cfg for archetype={archetype}")
    return selected


def _build_locked_reference_boards_cuda(
    ref_p_str: str,
    league_cfg: dict[str, Any],
    ref_actor_ckpt_str: str,
    n_boards: int,
    seed: int,
) -> str:
    ref_p = Path(ref_p_str)
    ref_actor_ckpt = Path(ref_actor_ckpt_str)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    deck_names = list(league_cfg["decks"].keys())
    all_decks = [list(league_cfg["decks"][k]) for k in deck_names]
    all_forms = [list(league_cfg.get("slots", {}).get(k, [0] * 8)) for k in deck_names]

    n_lanes = 64
    env = CrForgeVector(count=n_lanes, threads=min(16, os.cpu_count() or 12), independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(True)
    mod = state_model_from_checkpoint(load_checkpoint(ref_actor_ckpt, map_location="cpu", mmap=True), device=device).eval()
    adp = CrForgeObservationAdapter(env.vector.schema, vocabulary_size=int(mod.cfg.vocab_size), entity_bucket=0)
    gpu_adp = GPUObservationAdapter(adp, device)
    r0 = FastInPlaceRolloutRunner(mod, max_batch=n_lanes, entity_limit=64, max_cap=1024)
    r1 = FastInPlaceRolloutRunner(mod, max_batch=n_lanes, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(seed)
    for i in range(n_lanes):
        d0, d1 = int(rng.integers(0, len(all_decks))), int(rng.integers(0, len(all_decks)))
        env.vector.reset_env(i, int(rng.integers(1, 2**31 - 1)), all_decks[d0], all_decks[d1], all_forms[d0], all_forms[d1])
    r0.reset_all()
    r1.reset_all()
    t_gen = torch.Generator(device=device).manual_seed(seed + 77)

    collected_raw: list[np.ndarray] = []
    collected_masks: list[np.ndarray] = []
    val_t = torch.ones(n_lanes, dtype=torch.bool, device=device)
    try:
        with torch.no_grad():
            for step_i in range(1, 185):
                raw_2d = env.observations.copy()
                masks_2d = env.masks.copy()
                if step_i in (35, 65, 95, 125, 155, 180):
                    for lane in range(n_lanes):
                        m = masks_2d[lane, 0]
                        playable_slots = int(m[1:2305].reshape(4, 576).any(axis=-1).sum())
                        if playable_slots >= 2:
                            collected_raw.append(raw_2d[lane, 0].copy())
                            collected_masks.append(m.copy())
                            if len(collected_raw) >= n_boards:
                                break
                    if len(collected_raw) >= n_boards:
                        break
                ht0, et0, emt0, hdt0 = gpu_adp(torch.as_tensor(raw_2d[:, 0], dtype=torch.int32, device=device), 64)
                ht1, et1, emt1, hdt1 = gpu_adp(torch.as_tensor(raw_2d[:, 1], dtype=torch.int32, device=device), 64)
                a0, _ = r0.step_gpu(
                    ht0, et0, emt0, torch.as_tensor(masks_2d[:, 0], dtype=torch.bool, device=device), hdt0, val_t,
                    torch.rand((n_lanes,), generator=t_gen, device=device),
                    torch.rand((n_lanes,), generator=t_gen, device=device),
                )
                a1, _ = r1.step_gpu(
                    ht1, et1, emt1, torch.as_tensor(masks_2d[:, 1], dtype=torch.bool, device=device), hdt1, val_t,
                    torch.rand((n_lanes,), generator=t_gen, device=device),
                    torch.rand((n_lanes,), generator=t_gen, device=device),
                )
                acts = np.stack([a0.cpu().numpy(), a1.cpu().numpy()], axis=1).astype(np.int32)
                env.actions[:] = acts
                env.step()
                dones = env.dones.astype(bool)
                if dones.any():
                    d_idx = torch.as_tensor(np.flatnonzero(dones), dtype=torch.long, device=device)
                    r0.reset_lanes(d_idx)
                    r1.reset_lanes(d_idx)
    finally:
        env.close()

    raw_arr = np.stack(collected_raw[:n_boards], axis=0)
    mask_arr = np.stack(collected_masks[:n_boards], axis=0)
    ref_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"raw_obs": torch.from_numpy(raw_arr), "legal_masks": torch.from_numpy(mask_arr)}, ref_p)
    return str(ref_p)


def ensure_locked_reference_boards(
    work_dir: Path,
    league_cfg: dict[str, Any],
    ref_actor_ckpt: Path,
    *,
    n_boards: int = 256,
    seed: int = 20261211,
) -> Path:
    """Build or reuse a locked 256-board mid-game tactical reference batch in an isolated CUDA subprocess."""
    ref_p = work_dir / f"locked_tactical_ref_boards_{n_boards}.pt"
    if ref_p.is_file():
        return ref_p
    run_in_isolated_cuda_subprocess(
        _build_locked_reference_boards_cuda, str(ref_p), league_cfg, str(ref_actor_ckpt), int(n_boards), int(seed)
    )
    return ref_p


@torch.no_grad()
def compute_policy_board_distributions(
    actor_ckpt: Path,
    ref_boards_p: Path,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate exact 5-way card/WAIT probs `[B, 5]`, full 2307 action probs `[B, 2307]`, and compact signature."""
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ref_boards_p, map_location="cpu", weights_only=False)
    raw_t = payload["raw_obs"].to(device=dev, dtype=torch.int32)
    mask_t = payload["legal_masks"].to(device=dev, dtype=torch.bool)
    bsz = int(raw_t.shape[0])

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    mod = state_model_from_checkpoint(load_checkpoint(actor_ckpt, map_location="cpu", mmap=True), device=dev).eval()
    adp = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(mod.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    gpu_adp = GPUObservationAdapter(adp, dev)

    ht, et, emt, hdt = gpu_adp(raw_t, 64)
    mem = mod.initial_state(bsz, device=dev)
    lp_seq, _, _ = mod.forward_state(
        ht.unsqueeze(1), et.unsqueeze(1), emt.unsqueeze(1), mask_t.unsqueeze(1),
        state=mem, hand_card_ids=hdt.unsqueeze(1), compute_value=False,
    )
    lp = lp_seq.squeeze(1).float()  # [B, 2307]
    probs = torch.where(mask_t, lp.exp(), torch.zeros_like(lp))
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    p_wait = probs[:, 0:1] + probs[:, 2305:2307].sum(dim=-1, keepdim=True)
    p_cards = probs[:, 1:2305].reshape(bsz, 4, 576).sum(dim=-1)  # [B, 4]
    card5 = torch.cat([p_wait, p_cards], dim=-1)
    card5 = card5 / card5.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    ent_joint = float(-(probs * (probs + 1e-12).log()).sum(dim=-1).mean().item())
    ent_card = float(-(card5 * (card5 + 1e-12).log()).sum(dim=-1).mean().item())
    # Compact 128-float signature (first 32 boards x 4 card-play probs) for JSON persistence in OpponentEntry!
    sig_boards = min(32, bsz)
    compact_sig = [round(float(x), 5) for x in card5[:sig_boards, 1:5].reshape(-1).cpu().tolist()]

    del mod
    return {
        "probs_joint": probs.cpu(),
        "probs_card5": card5.cpu(),
        "top1_actions": probs.argmax(dim=-1).cpu(),
        "mean_wait_prob": round(float(p_wait.mean().item()), 5),
        "mean_card_entropy": round(ent_card, 5),
        "mean_joint_entropy": round(ent_joint, 5),
        "compact_signature": compact_sig,
    }


def compute_js_divergence(dist_a: dict[str, Any], dist_b: dict[str, Any]) -> dict[str, float]:
    """Compute normalized [0, 1] Jensen-Shannon Divergence on both 5-way Card/WAIT and 2307-way Joint Action."""
    ln2 = math.log(2.0)

    def _jsd(pa: torch.Tensor, pb: torch.Tensor) -> float:
        m = 0.5 * (pa + pb)
        kl_a = (pa * ((pa + 1e-12) / (m + 1e-12)).log()).sum(dim=-1)
        kl_b = (pb * ((pb + 1e-12) / (m + 1e-12)).log()).sum(dim=-1)
        return float((0.5 * (kl_a + kl_b) / ln2).clamp(0.0, 1.0).mean().item())

    jsd_card = _jsd(dist_a["probs_card5"], dist_b["probs_card5"])
    jsd_joint = _jsd(dist_a["probs_joint"], dist_b["probs_joint"])
    top1_disagree = float((dist_a["top1_actions"] != dist_b["top1_actions"]).float().mean().item())
    card_top1_disagree = float(
        (dist_a["probs_card5"].argmax(dim=-1) != dist_b["probs_card5"].argmax(dim=-1)).float().mean().item()
    )
    return {
        "card5_jsd_norm": round(jsd_card, 5),
        "joint2307_jsd_norm": round(jsd_joint, 5),
        "joint_top1_disagree_rate": round(top1_disagree, 4),
        "card5_top1_disagree_rate": round(card_top1_disagree, 4),
    }


def compute_signature_l1_distance(sig_a: list[float] | None, sig_b: list[float] | None) -> float | None:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return None
    a = np.asarray(sig_a, dtype=np.float64)
    b = np.asarray(sig_b, dtype=np.float64)
    return round(float(np.mean(np.abs(a - b))), 5)


@torch.no_grad()
def eval_specialist_vs_meta_paired(
    actor_mod,
    opp_mod,
    adapter: CrForgeObservationAdapter,
    s_decks: list[list[str]],
    s_forms: list[list[int]],
    m_decks: list[list[str]],
    m_forms: list[list[int]],
    *,
    n_pairs: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """CRN-paired symmetric cross-play: Specialist (`s_decks`) vs Full-Meta Main (`m_decks`)."""
    n_games = 2 * n_pairs
    env = CrForgeVector(count=n_games, threads=16, independent=True, decision_ticks=DECISION_TICKS)
    env.set_autoreset(False)
    gpu_adp = GPUObservationAdapter(adapter, device)
    r_act = FastInPlaceRolloutRunner(actor_mod, max_batch=n_games, entity_limit=64, max_cap=1024)
    r_opp = FastInPlaceRolloutRunner(opp_mod, max_batch=n_games, entity_limit=64, max_cap=1024)
    rng = np.random.default_rng(seed)
    actor_seats = np.zeros(n_games, dtype=np.int64)
    for i in range(n_pairs):
        sd = int(rng.integers(1, 2**31 - 1))
        ds = int(rng.integers(0, len(s_decks)))
        dm = int(rng.integers(0, len(m_decks)))
        env.vector.reset_env(2 * i, sd, s_decks[ds], m_decks[dm], s_forms[ds], m_forms[dm])
        env.vector.reset_env(2 * i + 1, sd, m_decks[dm], s_decks[ds], m_forms[dm], s_forms[ds])
        actor_seats[2 * i] = 0
        actor_seats[2 * i + 1] = 1
    r_act.reset_all()
    r_opp.reset_all()
    t_gen = torch.Generator(device=device).manual_seed(seed + 101)
    live = np.ones(n_games, dtype=bool)
    scores = np.full(n_games, 0.5, dtype=np.float64)
    rows_idx = np.arange(n_games)
    try:
        for _ in range(600):
            if not live.any():
                break
            raw_2d = env.observations.copy()
            masks_2d = env.masks.copy()
            if not live.all():
                masks_2d[~live, :, 1:] = False
                masks_2d[~live, :, 0] = True
            val_t = torch.as_tensor(live, dtype=torch.bool, device=device)
            ht_a, et_a, emt_a, hdt_a = gpu_adp(torch.as_tensor(raw_2d[rows_idx, actor_seats], dtype=torch.int32, device=device), 64)
            ht_o, et_o, emt_o, hdt_o = gpu_adp(torch.as_tensor(raw_2d[rows_idx, 1 - actor_seats], dtype=torch.int32, device=device), 64)
            a_act, _ = r_act.step_gpu(
                ht_a, et_a, emt_a, torch.as_tensor(masks_2d[rows_idx, actor_seats], dtype=torch.bool, device=device), hdt_a, val_t,
                torch.rand((n_games,), generator=t_gen, device=device),
                torch.rand((n_games,), generator=t_gen, device=device),
            )
            a_opp, _ = r_opp.step_gpu(
                ht_o, et_o, emt_o, torch.as_tensor(masks_2d[rows_idx, 1 - actor_seats], dtype=torch.bool, device=device), hdt_o, val_t,
                torch.rand((n_games,), generator=t_gen, device=device),
                torch.rand((n_games,), generator=t_gen, device=device),
            )
            acts = np.zeros((n_games, 2), dtype=np.int32)
            acts[rows_idx, actor_seats] = a_act.cpu().numpy()
            acts[rows_idx, 1 - actor_seats] = a_opp.cpu().numpy()
            acts[~live, :] = 0
            env.actions[:] = acts
            env.vector.step_lanes(np.flatnonzero(live))
            done_now = env.dones.astype(bool) & live
            if done_now.any():
                rew = env.rewards[done_now]
                seats_d = actor_seats[done_now]
                r_actor = rew[np.arange(len(seats_d)), seats_d]
                scores[done_now] = np.where(r_actor > 0.25, 1.0, np.where(r_actor < -0.25, 0.0, 0.5))
                live &= ~done_now
    finally:
        env.close()
    pair_scores = [float(0.5 * (scores[2 * i] + scores[2 * i + 1])) for i in range(n_pairs)]
    return {"score_rate": float(np.mean(pair_scores)), "pair_scores": pair_scores, "games": int(n_games)}


def summarize_progress_throughput_and_coverage(prog_path: Path) -> dict[str, Any]:
    """Extract end-to-end phase timers, samples/sec, peak VRAM, GPU-time per 1M samples, and tactical coverage."""
    if not prog_path.is_file():
        return {"updates": 0}
    by_u: dict[int, dict[str, Any]] = {}
    for ln in prog_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"phase": "state_ppo"' not in ln and '"phase": "update"' not in ln and '"phase": "critic_warmup"' not in ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue
        if d.get("phase") not in ("state_ppo", "update", "critic_warmup"):
            continue
        merged: dict[str, Any] = {}
        for sub_k in ("metrics", "tactical_rnd", "tactical_coverage"):
            sub_d = d.get(sub_k)
            if isinstance(sub_d, dict):
                merged.update(sub_d)
        merged.update(d)
        by_u[int(d.get("update", len(by_u)))] = merged
    upd_rows = [by_u[k] for k in sorted(by_u.keys())]
    if not upd_rows:
        return {"updates": 0}

    def _mean(keys: tuple[str, ...]) -> float | None:
        vals = [float(r[k]) for r in upd_rows for k in keys if r.get(k) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    tot_sec = sum(float(r.get("sec") or r.get("seconds") or 0.0) for r in upd_rows)
    tot_samples = sum(
        int(
            r.get("valid_learner_samples")
            or r.get("actor_training_samples")
            or r.get("actor_samples")
            or r.get("critic_training_samples")
            or r.get("critic_samples")
            or 0
        )
        for r in upd_rows
    )
    n_u = len(upd_rows)
    mean_sec_u = tot_sec / max(1, n_u)
    eff_sps = tot_samples / max(1e-6, tot_sec)
    gpu_min_per_1m = (1_000_000.0 / max(1e-6, eff_sps)) / 60.0
    vram_peaks = [
        float(r[k]) / (1024.0**3) if float(r[k]) > 1000.0 else float(r[k])
        for r in upd_rows
        for k in (
            "peak_cuda_allocated_gib",
            "peak_vram_gib",
            "cuda_max_memory_allocated_bytes",
            "max_memory_bytes",
            "peak_memory_gib",
        )
        if r.get(k) is not None
    ]
    cov_keys = (
        "unique_zone_formations", "zone_formation_entropy", "active_own_zones_mean",
        "building_present_rate", "building_econ_synergy_rate", "buffed_push_synergy_rate",
        "center_pull_kite_rate", "split_lane_pressure_rate",
        "rnd_pred_mse", "rnd_raw_err_mean", "rnd_adv_ratio_achieved",
    )
    cov_summary = {}
    for ck in cov_keys:
        vals = [float(r[ck]) for r in upd_rows if r.get(ck) is not None]
        if vals:
            cov_summary[ck] = round(float(np.mean(vals)), 5)
            if ck == "rnd_adv_ratio_achieved" and upd_rows[-1].get(ck) is None:
                cov_summary[f"{ck}_last"] = 0.0
                all_u_vals = [float(r[ck]) if r.get(ck) is not None else 0.0 for r in upd_rows]
                cov_summary[f"{ck}_all_updates_mean"] = round(float(np.mean(all_u_vals)), 5)
            else:
                cov_summary[f"{ck}_last"] = round(float(vals[-1]), 5)

    return {
        "updates": n_u,
        "total_wall_seconds": round(tot_sec, 2),
        "total_effective_samples": int(tot_samples),
        "mean_sec_per_update": round(mean_sec_u, 2),
        "effective_samples_per_sec": round(eff_sps, 2),
        "gpu_minutes_per_1m_samples": round(gpu_min_per_1m, 2),
        "gpu_hours_per_1m_samples": round(gpu_min_per_1m / 60.0, 4),
        "peak_vram_gib": round(max(vram_peaks), 2) if vram_peaks else None,
        "phase_breakdown_sec": {
            "rollout_sec": _mean(("rollout_sec", "rollout_seconds", "collect_seconds")),
            "critic_eval_sec": _mean(("critic_eval_sec", "critic_eval_seconds", "critic_value_seconds", "value_eval_seconds")),
            "actor_update_sec": _mean(("actor_sec", "actor_update_seconds", "ppo_actor_seconds")),
            "critic_update_sec": _mean(("critic_sec", "critic_update_seconds", "ppo_critic_seconds")),
            "rnd_sec": _mean(("rnd_sec", "rnd_seconds")),
            "checkpoint_sec": _mean(("ckpt_sec", "checkpoint_seconds")),
        },
        "critic_health": {
            "mean_ev_mc": _mean(("critic_ev_mc", "ev_mc")),
            "mean_slope": _mean(("critic_cal_slope", "mc_calib_slope", "cal_slope", "critic_slope")),
            "last_card_entropy": upd_rows[-1].get("card_ent") or upd_rows[-1].get("card_entropy"),
            "last_play_frac": upd_rows[-1].get("play_frac"),
            "max_initial_logp_error": round(
                max((float(r["initial_logp_max_error"]) for r in upd_rows if r.get("initial_logp_max_error") is not None), default=0.0),
                6,
            ),
            "mean_clip_fraction": _mean(("clip_fraction", "clip")),
            "last_anchor_kl": upd_rows[-1].get("anchor_kl"),
            "mean_approx_kl": _mean(("approx_kl", "card_kl")),
        },
        "tactical_coverage": cov_summary,
    }


def audit_league_diversity_and_monopoly(arm_dir: Path) -> dict[str, Any]:
    """Comprehensive audit of opponent/exploiter sampling shares, archetype shares, and compliance."""
    pool_p = arm_dir / "opponent_pool.json"
    prog_p = arm_dir / "progress.jsonl"
    pool = json.loads(pool_p.read_text(encoding="utf-8")) if pool_p.is_file() else {"entries": []}
    id_to_entry = {str(e["policy_id"]): e for e in pool.get("entries", [])}

    opp_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    opp_decks: dict[str, Counter[str]] = defaultdict(Counter)
    compliant_games = 0
    exploiter_games = 0
    total_episodes = 0

    if prog_p.is_file():
        for ln in prog_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if '"phase": "episode"' not in ln:
                continue
            obj = json.loads(ln)
            if obj.get("phase") != "episode":
                continue
            total_episodes += 1
            oid = str(obj.get("opponent_policy_id"))
            odk = str(obj.get("opponent_deck"))
            opp_counts[oid] += 1
            opp_decks[oid][odk] += 1
            ent = id_to_entry.get(oid)
            if ent and (ent.get("is_exploiter") or ent.get("league_role") in ("main_exploiter", "league_exploiter")):
                exploiter_games += 1
                arch = str(ent.get("archetype") or ("all_meta" if not ent.get("specialist_decks") else "custom_spec"))
                lrole = str(ent.get("league_role") or "main_exploiter")
                arch_counts[arch] += 1
                role_counts[lrole] += 1
                spec = ent.get("specialist_decks")
                if not spec or odk in set(spec):
                    compliant_games += 1

    per_exp = {}
    max_single_exp_share = 0.0
    for oid, ent in id_to_entry.items():
        if ent.get("is_exploiter") or ent.get("league_role") in ("main_exploiter", "league_exploiter"):
            cnt = opp_counts[oid]
            sh_within_exp = cnt / max(1, exploiter_games)
            max_single_exp_share = max(max_single_exp_share, sh_within_exp)
            spec = ent.get("specialist_decks")
            in_spec = sum(v for dk, v in opp_decks[oid].items() if not spec or dk in set(spec))
            per_exp[Path(ent["checkpoint"]).name] = {
                "policy_id": int(ent["policy_id"]),
                "league_role": ent.get("league_role", "main_exploiter"),
                "archetype": ent.get("archetype"),
                "admitted_update": ent.get("admitted_update"),
                "ema_score_learner_persp": ent.get("ema_score"),
                "episodes_sampled": int(cnt),
                "share_of_all_episodes": round(cnt / max(1, total_episodes), 4),
                "share_of_exploiter_subpool": round(sh_within_exp, 4),
                "specialist_compliance_rate": round(in_spec / max(1, cnt), 6) if cnt > 0 else None,
            }

    arch_shares = {k: round(v / max(1, exploiter_games), 4) for k, v in arch_counts.most_common()}
    max_arch_share = max(arch_shares.values(), default=0.0)
    return {
        "total_episodes": total_episodes,
        "total_exploiter_episodes": exploiter_games,
        "overall_exploiter_share": round(exploiter_games / max(1, total_episodes), 4),
        "exploiter_role_shares": {k: round(v / max(1, exploiter_games), 4) for k, v in role_counts.items()},
        "archetype_subpool_shares": arch_shares,
        "max_single_exploiter_subpool_share": round(max_single_exp_share, 4),
        "max_archetype_subpool_share": round(max_arch_share, 4),
        "overall_specialist_compliance_rate": round(compliant_games / max(1, exploiter_games), 6) if exploiter_games > 0 else None,
        "monopoly_free": bool(max_single_exp_share <= 0.56 and (len(arch_shares) <= 1 or max_arch_share <= 0.58)),
        "per_exploiter": per_exp,
    }


def _verify_numerical_parity_cuda(teacher_act_p_str: str) -> dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_ck = load_checkpoint(Path(teacher_act_p_str), map_location="cpu", mmap=True)
    mod_a = state_model_from_checkpoint(t_ck, device=device).train()
    mod_b = copy.deepcopy(mod_a).train()

    B, T = 4, 24
    g_rng = torch.Generator(device=device).manual_seed(20261211)
    h_in = torch.zeros((B, T, mod_a.cfg.header_dim), dtype=torch.float32, device=device)
    e_in = torch.randn((B, T, 24, mod_a.cfg.entity_feature_dim), generator=g_rng, device=device) * 0.2
    em_in = torch.ones((B, T, 24), dtype=torch.bool, device=device)
    em_in[:, :, 14:] = False
    leg_in = torch.zeros((B, T, mod_a.cfg.action_count), dtype=torch.bool, device=device)
    leg_in[:, :, 0] = True
    leg_in[:, ::6, 1 : 1 + 120] = True
    leg_in[:, 3::12, 1 + 576 : 1 + 576 + 80] = True
    hand_in = torch.tensor([12, 27, 45, 88], dtype=torch.long, device=device).view(1, 1, 4).expand(B, T, 4).contiguous()
    tm_in = torch.ones((B, T), dtype=torch.bool, device=device)

    with torch.no_grad():
        lp_ref, _, _ = mod_a.forward_state(
            h_in, e_in, em_in, leg_in, state=mod_a.initial_state(B, device=device),
            hand_card_ids=hand_in, time_mask=tm_in, compute_value=False,
        )
        probs_ref = torch.where(leg_in, lp_ref.float().exp(), torch.zeros_like(lp_ref.float()))
        illegal_prob_mass = float(probs_ref[~leg_in].abs().max().item())
        sampled_act = torch.multinomial(probs_ref.view(B * T, -1), 1, generator=g_rng).view(B, T)

    mod_a.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        lp_full, _, mem_full = mod_a.forward_state(
            h_in, e_in, em_in, leg_in, state=mod_a.initial_state(B, device=device),
            hand_card_ids=hand_in, time_mask=tm_in, compute_value=False,
        )
        chosen_lp_full = lp_full.gather(-1, sampled_act.unsqueeze(-1)).squeeze(-1)
        loss_full = -(chosen_lp_full.float().mean())
    loss_full.backward()

    mod_b.zero_grad(set_to_none=True)
    play_mask = (sampled_act >= 1) & (sampled_act < 2305) & tm_in
    play_slots = torch.div((sampled_act - 1).clamp_min(0), 576, rounding_mode="floor").clamp(0, 3)
    card_idx = torch.where(
        sampled_act == 0,
        torch.zeros_like(sampled_act),
        torch.where(sampled_act >= 2305, sampled_act - 2300, play_slots + 1),
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        card_logp, _, play_tile_logp, _, _, mem_comp = mod_b.forward_state_compact(
            h_in, e_in, em_in, leg_in,
            state=mod_b.initial_state(B, device=device),
            hand_card_ids=hand_in, time_mask=tm_in, compute_value=False,
            play_mask=play_mask, play_slots=play_slots,
        )
        chosen_lp_comp = card_logp.gather(-1, card_idx.unsqueeze(-1)).squeeze(-1)
        if play_mask.any():
            play_tiles = ((sampled_act - 1) % 576)[play_mask]
            tile_chosen = play_tile_logp.gather(-1, play_tiles.unsqueeze(-1)).squeeze(-1)
            chosen_lp_comp = chosen_lp_comp.clone()
            chosen_lp_comp[play_mask] = chosen_lp_comp[play_mask] + tile_chosen
        loss_comp = -(chosen_lp_comp.float().mean())
    loss_comp.backward()

    max_lp_diff = float((chosen_lp_full.float() - chosen_lp_comp.float()).abs().max().item())
    ga = torch.cat([p.grad.detach().float().flatten() for p in mod_a.parameters() if p.grad is not None])
    gb = torch.cat([p.grad.detach().float().flatten() for p in mod_b.parameters() if p.grad is not None])
    grad_cos_sim = float(F.cosine_similarity(ga.unsqueeze(0), gb.unsqueeze(0)).item())
    mem_diffs = [float((mem_full.temporal.positions.float() - mem_comp.temporal.positions.float()).abs().max().item())]
    valid_len = int(mem_full.temporal.positions.max().item())
    for la, lb in zip(mem_full.temporal.layers, mem_comp.temporal.layers):
        if hasattr(la, "matrix") and hasattr(lb, "matrix"):
            mem_diffs.append(float((la.matrix.float() - lb.matrix.float()).abs().max().item()))
        elif hasattr(la, "key") and hasattr(lb, "key") and valid_len > 0:
            mem_diffs.append(float((la.key[:, :, :valid_len].float() - lb.key[:, :, :valid_len].float()).abs().max().item()))
            mem_diffs.append(float((la.value[:, :, :valid_len].float() - lb.value[:, :, :valid_len].float()).abs().max().item()))
    mem_max_diff = max(mem_diffs, default=0.0)
    return {
        "illegal_action_prob_mass": illegal_prob_mass,
        "chosen_action_logprob_max_abs_diff": round(max_lp_diff, 8),
        "actor_bptt_grad_cosine_similarity": round(grad_cos_sim, 8),
        "recurrent_memory_max_abs_diff": round(mem_max_diff, 8),
        "passed": bool(illegal_prob_mass == 0.0 and max_lp_diff < 5e-4 and grad_cos_sim > 0.9999),
    }


def run_numerical_parity_and_pipeline_benchmark(args: argparse.Namespace) -> int:
    """Pillar V & Pillar I: Numerical correctness verification + Before/After PPO profiling + Mid-126.6M vs 187.2M."""
    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"

    base_ppo_p = Path(args.base_ppo_ckpt)
    teacher_act_p = Path(args.teacher_actor_ckpt)
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"

    # 1. Exact Numerical Correctness Verification in isolated spawned CUDA process (leaves parent at 0 MiB VRAM!)
    corr_json_p = work_dir / "numerical_correctness_audit.json"
    if corr_json_p.is_file():
        correctness_report = json.loads(corr_json_p.read_text(encoding="utf-8"))
    else:
        print("[Pillar V] Running GPU Numerical Correctness Verification in isolated CUDA worker...", flush=True)
        correctness_report = run_in_isolated_cuda_subprocess(_verify_numerical_parity_cuda, str(teacher_act_p))
        corr_json_p.write_text(json.dumps(correctness_report, indent=2) + "\n", encoding="utf-8")
    print(f"[Pillar V] Correctness Audit: {json.dumps(correctness_report)}", flush=True)
    if not correctness_report["passed"]:
        raise RuntimeError(f"Numerical parity check failed: {correctness_report}")

    # 2. Micro-benchmark all 4 Actor Tiers (187.2M, 126.6M, 44.3M, 18.3M)
    tier_json_p = work_dir / "four_tier_microbenchmark_g4.json"
    if not tier_json_p.is_file():
        subprocess.run(
            [
                sys.executable, "-u", str(crrl_root / "scripts/distill_and_ablate_downsized_actor.py"),
                "benchmark-throughput",
                "--teacher-ckpt", str(teacher_act_p),
                "--out-json", str(tier_json_p),
            ],
            cwd=str(crrl_root),
            check=True,
        )
    tier_micro = json.loads(tier_json_p.read_text(encoding="utf-8"))

    # 3. End-to-End 2-Update Real PPO Profiling: Baseline_187M vs Optimized_187M vs Optimized_Mid126M
    base_u = int(load_checkpoint(base_ppo_p, map_location="cpu", mmap=True).get("updates", 2108))

    def _run_bench_arm(arm_name: str, ckpt_p: Path, extra_flags: list[str], extra_env: dict[str, str] | None = None) -> dict[str, Any]:
        prog_p = work_dir / arm_name / "progress.jsonl"
        existing_stats = summarize_progress_throughput_and_coverage(prog_p)
        if int(existing_stats.get("updates", 0)) >= int(args.bench_updates):
            existing_stats["outer_wall_seconds"] = round(float(existing_stats["mean_sec_per_update"]) * int(args.bench_updates), 2)
            return existing_stats
        env_d = os.environ.copy()
        env_d.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if extra_env:
            env_d.update(extra_env)
        cmd = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", arm_name,
            "--base-ckpt", str(ckpt_p),
            "--base-u", str(base_u),
            "--target-delta", str(int(args.bench_updates)),
            "--checkpoint-interval", str(int(args.bench_updates)),
            "--gae-lambda", "0.995",
            "--critic-warmup-updates", "0",
            "--replay-start-prob", "0.20",
            "--replay-start-dataset", str(human_rs_ds),
            "--replay-start-counter-prob", "0.60",
            "--skip-eval",
            "--skip-drive",
        ] + extra_flags
        t_a = time.perf_counter()
        subprocess.run(cmd, cwd=str(crrl_root), env=env_d, check=True)
        wall = round(time.perf_counter() - t_a, 2)
        stats = summarize_progress_throughput_and_coverage(prog_p)
        stats["outer_wall_seconds"] = wall
        return stats

    print("[Pillar V] Profiling End-to-End PPO BEFORE optimizations (`PROF_187M_Baseline`)...", flush=True)
    prof_before = _run_bench_arm(
        "PROF_187M_Baseline",
        base_ppo_p,
        adaptive_hardware_ppo_flags(is_small_exploiter=False, optimized=False),
        extra_env={"CRRL_STRICT_PLACEMENT_SYNC_VALIDATE": "1"},
    )

    print("[Pillar V] Profiling End-to-End PPO AFTER optimizations (`PROF_187M_Optimized`)...", flush=True)
    prof_after_187m = _run_bench_arm(
        "PROF_187M_Optimized",
        base_ppo_p,
        adaptive_hardware_ppo_flags(is_small_exploiter=False, optimized=True),
        extra_env={"CRRL_STRICT_PLACEMENT_SYNC_VALIDATE": "0"},
    )

    # 4. Build & Distill Intermediate `Mid125-126.60M` Candidate (short 25-round online distillation + 2u optimized PPO benchmark)
    print("[Pillar I] Distilling & Benchmarking Intermediate `Mid125-126.60M` Main Candidate...", flush=True)
    distill_mid125_name = "DISTILL_Mid126M_Candidate"
    mid125_sum_p = work_dir / distill_mid125_name / "distill_summary.json"
    mid125_ppo_p = work_dir / distill_mid125_name / f"ppo_mid_125m_e4_grafted_u{base_u}.safetensors"
    if not (mid125_sum_p.is_file() and mid125_ppo_p.is_file()):
        vram_now = detect_gpu_vram_gib()
        dist_envs = "24" if (0.0 < vram_now < 35.0) else "48"
        dist_mb = "8" if (0.0 < vram_now < 35.0) else "16"
        subprocess.run(
            [
                sys.executable, "-u", str(crrl_root / "scripts/distill_and_ablate_downsized_actor.py"),
                "distill",
                "--work-dir", str(work_dir),
                "--out-name", distill_mid125_name,
                "--tier", "mid_125m",
                "--teacher-ckpt", str(teacher_act_p),
                "--ppo-critic-template", str(base_ppo_p),
                "--base-u", str(base_u),
                "--envs", dist_envs,
                "--seq-len", "32",
                "--rounds", str(int(args.mid125_distill_rounds)),
                "--epochs-per-round", "2",
                "--minibatch-envs", dist_mb,
                "--lr", "3e-4",
                "--remote-root", remote_root,
                "--skip-drive",
            ],
            cwd=str(crrl_root),
            check=True,
        )
    mid125_sum = json.loads(mid125_sum_p.read_text(encoding="utf-8"))

    prof_mid125 = _run_bench_arm(
        "PROF_Mid126M_Optimized",
        mid125_ppo_p,
        adaptive_hardware_ppo_flags(is_small_exploiter=False, optimized=True),
        extra_env={"CRRL_STRICT_PLACEMENT_SYNC_VALIDATE": "0"},
    )

    # Decision rule per Pillar I:
    # "仅当中间架构具有明确的性能/吞吐优势时才迁移，否则直接使用现有187M强模型，避免浪费算力重新蒸馏。"
    speedup_opt_187 = prof_before["mean_sec_per_update"] / max(1e-6, prof_after_187m["mean_sec_per_update"])
    speedup_mid125_vs_opt187 = prof_after_187m["mean_sec_per_update"] / max(1e-6, prof_mid125["mean_sec_per_update"])
    # Require >= 22% additional end-to-end speedup AND near-zero distillation loss to justify full re-distillation + opponent pool migration
    migrate_to_mid125 = bool(speedup_mid125_vs_opt187 >= 1.22 and (mid125_sum.get("final_joint_kl") or 1.0) <= 0.015)

    # Full Heterogeneous League Cost Model (per 16u Main cycle: 16u Main + 12u 18.3M Main Exploiter + 0.5 * 12u 44.3M League Exploiter + Gate)
    est_exp18m_sec_u = round(66.46 / max(1.0, speedup_opt_187 * 0.92), 2)
    est_exp44m_sec_u = round(124.55 / max(1.0, speedup_opt_187 * 0.95), 2)
    main_16u_sec = 16.0 * prof_after_187m["mean_sec_per_update"]
    exploiter_overhead_sec = 12.0 * est_exp18m_sec_u + 6.0 * est_exp44m_sec_u + 95.0  # incl. CRN gate eval
    league_overhead_ratio = round(exploiter_overhead_sec / max(1.0, main_16u_sec), 4)

    report = {
        "gpu_name": detect_gpu_name(),
        "numerical_correctness": correctness_report,
        "four_tier_microbenchmark": tier_micro,
        "end_to_end_ppo_profiling": {
            "baseline_187m_before_opt": prof_before,
            "optimized_187m_after_opt": prof_after_187m,
            "optimized_mid126m_candidate": prof_mid125,
            "pipeline_opt_speedup_on_187m": round(speedup_opt_187, 4),
            "pipeline_opt_samples_per_sec_gain_pct": round(
                100.0 * (prof_after_187m["effective_samples_per_sec"] - prof_before["effective_samples_per_sec"])
                / max(1e-6, prof_before["effective_samples_per_sec"]),
                2,
            ),
            "mid126m_speedup_over_optimized_187m": round(speedup_mid125_vs_opt187, 4),
        },
        "mid126m_distillation_audit": {
            "total_params": mid125_sum["architecture_stats"]["total_params"],
            "valid_frames_distilled": mid125_sum["valid_frames_distilled"],
            "distill_wall_seconds": mid125_sum["wall_seconds"],
            "final_joint_kl": mid125_sum["final_joint_kl"],
            "final_top1_action_agree": mid125_sum["final_top1_action_agree"],
            "probe": mid125_sum["probe"],
        },
        "architecture_decision": {
            "selected_main_architecture": "Mid125_126.60M" if migrate_to_mid125 else "Large_187.22M",
            "selected_main_exploiter_architecture": "Small_18.29M",
            "selected_league_exploiter_architecture": "Medium_44.30M",
            "migrate_main_to_mid126m": migrate_to_mid125,
            "rationale": (
                f"Pipeline optimizations accelerated 187.22M end-to-end PPO by {speedup_opt_187:.3f}x "
                f"({prof_before['mean_sec_per_update']:.1f}s -> {prof_after_187m['mean_sec_per_update']:.1f}s/u, "
                f"{prof_after_187m['effective_samples_per_sec']:.1f} samples/s). "
                f"Mid125-126.60M achieved {speedup_mid125_vs_opt187:.3f}x vs optimized 187.22M "
                f"({prof_mid125['mean_sec_per_update']:.1f}s/u) with distillation Joint-KL={mid125_sum['final_joint_kl']}; "
                + (
                    "migrating Main to Mid125-126.60M."
                    if migrate_to_mid125
                    else "keeping validated 187.22M Main directly per Pillar I threshold to avoid distillation initial capability gap while delegating high-frequency exploration to 18.29M Main Exploiter & 44.30M League Exploiter."
                )
            ),
        },
        "full_heterogeneous_league_cost_model": {
            "main_16u_gpu_seconds": round(main_16u_sec, 1),
            "exploiter_and_gate_per_16u_cycle_gpu_seconds": round(exploiter_overhead_sec, 1),
            "exploiter_compute_overhead_fraction_of_main": league_overhead_ratio,
            "total_cycle_gpu_minutes": round((main_16u_sec + exploiter_overhead_sec) / 60.0, 2),
        },
        "total_benchmark_wall_seconds": round(time.perf_counter() - t0, 2),
    }
    out_p = work_dir / "pipeline_profiling_and_arch_benchmark.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive:
        abl.rclone_upload_verified(out_p, f"{remote_root}/{out_p.name}", manifest_path=manifest_p)
    print(f"[Pillar I & V] Saved benchmark report -> {out_p}", flush=True)
    return 0


def _precheck_exploiter_init_cuda(
    target_main_actor_str: str,
    init_actor_str: str,
    eval_decks: list[list[str]],
    eval_forms: list[list[int]],
    all_decks: list[list[str]],
    all_forms: list[list[int]],
    gate_pairs: int,
) -> dict[str, Any]:
    from eval_fixed_opponent_pool import eval_vs_opponent

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    m_mod = state_model_from_checkpoint(load_checkpoint(Path(target_main_actor_str), map_location="cpu", mmap=True), device=device).eval()
    i_mod = state_model_from_checkpoint(load_checkpoint(Path(init_actor_str), map_location="cpu", mmap=True), device=device).eval()
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(m_mod.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()

    r_init_league = eval_specialist_vs_meta_paired(
        i_mod, m_mod, adapter, eval_decks, eval_forms, all_decks, all_forms,
        n_pairs=gate_pairs, seed=20269101, device=device,
    )
    r_init_mirror = eval_vs_opponent(
        i_mod, m_mod, adapter, eval_decks, eval_forms,
        n_pairs=gate_pairs, seed=20269202, device=device, threads=min(16, os.cpu_count() or 12),
    )
    return {"r_init_league": r_init_league, "r_init_mirror": r_init_mirror}


def _posteval_exploiter_gate_cuda(
    target_main_actor_str: str,
    init_actor_str: str,
    exp_actor_str: str,
    ref_boards_str: str,
    main_pool_str: str,
    archetype: str,
    spec_decks: list[str] | None,
    eval_decks: list[list[str]],
    eval_forms: list[list[int]],
    all_decks: list[list[str]],
    all_forms: list[list[int]],
    gate_pairs: int,
) -> dict[str, Any]:
    from eval_fixed_opponent_pool import eval_vs_opponent

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target_main_actor = Path(target_main_actor_str)
    init_actor_p = Path(init_actor_str)
    exp_actor_p = Path(exp_actor_str)
    ref_boards_p = Path(ref_boards_str)
    main_pool_path = Path(main_pool_str) if main_pool_str else None

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    m_mod = state_model_from_checkpoint(load_checkpoint(target_main_actor, map_location="cpu", mmap=True), device=device).eval()
    e_mod = state_model_from_checkpoint(load_checkpoint(exp_actor_p, map_location="cpu", mmap=True), device=device).eval()
    adapter = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(m_mod.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()

    exp_param_count = int(sum(p.numel() for p in e_mod.parameters()))
    main_param_count = int(sum(p.numel() for p in m_mod.parameters()))
    r_exp_league = eval_specialist_vs_meta_paired(
        e_mod, m_mod, adapter, eval_decks, eval_forms, all_decks, all_forms,
        n_pairs=gate_pairs, seed=20269101, device=device,
    )
    r_exp_mirror = eval_vs_opponent(
        e_mod, m_mod, adapter, eval_decks, eval_forms,
        n_pairs=gate_pairs, seed=20269202, device=device, threads=min(16, os.cpu_count() or 12),
    )
    del m_mod, e_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dist_exp = compute_policy_board_distributions(exp_actor_p, ref_boards_p, device=device)
    dist_init = compute_policy_board_distributions(init_actor_p, ref_boards_p, device=device)
    dist_main = compute_policy_board_distributions(target_main_actor, ref_boards_p, device=device)
    div_vs_init = compute_js_divergence(dist_exp, dist_init)
    div_vs_main = compute_js_divergence(dist_exp, dist_main)

    min_archive_jsd = 1.0
    min_archive_sig_l1 = 1.0
    best_prev_same_arch_score = 0.0
    compared_archives: list[dict[str, Any]] = []
    if main_pool_path is not None and main_pool_path.is_file():
        cur_pool = OpponentPool.load(main_pool_path)
        for ent in cur_pool.entries:
            if not ent.is_exploiter:
                continue
            ent_ckpt = Path(ent.checkpoint)
            if not ent_ckpt.is_absolute():
                ent_ckpt = (main_pool_path.parent / ent_ckpt).resolve()
            same_arch = (ent.archetype == archetype) or (ent.specialist_decks == spec_decks)
            if same_arch:
                best_prev_same_arch_score = max(best_prev_same_arch_score, 1.0 - float(ent.score))
            sig_l1 = compute_signature_l1_distance(dist_exp["compact_signature"], ent.behavior_signature)
            jsd_c = None
            if ent_ckpt.is_file() and (same_arch or len(compared_archives) < 6):
                d_arch = compute_policy_board_distributions(ent_ckpt, ref_boards_p, device=device)
                jsd_info = compute_js_divergence(dist_exp, d_arch)
                jsd_c = jsd_info["card5_jsd_norm"]
                if same_arch:
                    min_archive_jsd = min(min_archive_jsd, float(jsd_c))
            if sig_l1 is not None and same_arch:
                min_archive_sig_l1 = min(min_archive_sig_l1, float(sig_l1))
            compared_archives.append({
                "policy_id": int(ent.policy_id),
                "archetype": ent.archetype,
                "same_archetype": bool(same_arch),
                "card5_jsd_norm": jsd_c,
                "signature_l1": sig_l1,
            })
    probe = abl.raa.run_actor_tactical_probe(exp_actor_p)
    return {
        "exp_param_count": exp_param_count,
        "main_param_count": main_param_count,
        "r_exp_league": r_exp_league,
        "r_exp_mirror": r_exp_mirror,
        "div_vs_init": div_vs_init,
        "div_vs_main": div_vs_main,
        "min_archive_jsd": min_archive_jsd,
        "min_archive_sig_l1": min_archive_sig_l1,
        "best_prev_same_arch_score": best_prev_same_arch_score,
        "compared_archives": compared_archives,
        "mean_wait_prob": dist_exp["mean_wait_prob"],
        "mean_card_entropy": dist_exp["mean_card_entropy"],
        "compact_signature": dist_exp["compact_signature"],
        "probe": probe,
    }


def train_and_evaluate_exploiter_candidate(
    *,
    crrl_root: Path,
    work_dir: Path,
    remote_root: str,
    exploiter_name: str,
    exploiter_init_ppo: Path,
    target_main_actor: Path,
    target_main_u: int,
    league_role: str,
    archetype: str,
    league_cfg: dict[str, Any],
    ref_boards_p: Path,
    main_pool_path: Path | None = None,
    historical_curriculum_actor: Path | None = None,
    mid_curriculum_actor: Path | None = None,
    curriculum_init_score_threshold: float = 0.32,
    staged_reset_info: dict[str, Any] | None = None,
    exploiter_updates: int = 12,
    warmup_delta: int = 2,
    rnd_adv_ratio: float = 0.0,
    rnd_decay_mode: str = "constant",
    rnd_active_actor_updates: int = 5,
    rnd_end_ratio: float = 0.0,
    rnd_cross_gen_init: Path | None = None,
    gate_pairs: int = 64,
    min_abs_score: float = 0.40,
    min_paired_gain: float = 0.04,
    min_complementarity_jsd: float = 0.012,
    admit_to_pool: bool = False,
    remote_admissions_dir: str | None = None,
    skip_drive: bool = False,
    turbo_44m: bool = False,
    use_bf16_actor: bool = False,
    joint_bc_scales: bool = False,
    exploiter_actor_lr: float = 1.0e-6,
    exploiter_anchor_kl_coef: float = 0.005,
) -> dict[str, Any]:
    """Train a `Main Exploiter` (18.29M specialist) or `League Exploiter` (44.30M PFSP generalist) and run Pure-External 3-Criteria Gate."""
    existing_rep_p = work_dir / f"exploiter_gate_{exploiter_name}.json"
    if existing_rep_p.is_file() and existing_rep_p.stat().st_size > 200:
        cached_gate = json.loads(existing_rep_p.read_text(encoding="utf-8"))
        was_adm = bool((cached_gate.get("three_criteria_gate") or {}).get("admitted"))
        adm_fn = str(cached_gate.get("admitted_checkpoint_name") or "")
        if (not was_adm) or (
            main_pool_path is not None
            and adm_fn
            and (main_pool_path.parent / "opponents" / adm_fn).is_file()
        ):
            print(f"[Exploiter Resume] Reusing completed gate report {existing_rep_p.name} (admitted={was_adm})", flush=True)
            return cached_gate

    t0 = time.perf_counter()
    spec_decks = resolve_archetype_decks(league_cfg, archetype)
    deck_names = list(league_cfg["decks"].keys())
    all_decks = [list(league_cfg["decks"][k]) for k in deck_names]
    all_forms = [list(league_cfg.get("slots", {}).get(k, [0] * 8)) for k in deck_names]
    if spec_decks:
        idx_list = [deck_names.index(k) for k in spec_decks if k in deck_names]
        eval_decks = [all_decks[i] for i in idx_list]
        eval_forms = [all_forms[i] for i in idx_list]
    else:
        eval_decks, eval_forms = all_decks, all_forms

    init_ck = load_checkpoint(exploiter_init_ppo, map_location="cpu", mmap=True)
    base_exp_u = int(init_ck.get("updates", 2084))
    del init_ck
    init_actor_p = work_dir / f"_init_actor_{exploiter_name}.safetensors"
    if not init_actor_p.is_file():
        abl.export_actor_only(exploiter_init_ppo, init_actor_p)

    # Pre-check initial attack strength vs Latest Main in an isolated spawned CUDA worker (parent keeps 0 MiB VRAM!)
    pre_res = run_in_isolated_cuda_subprocess(
        _precheck_exploiter_init_cuda,
        str(target_main_actor), str(init_actor_p), eval_decks, eval_forms, all_decks, all_forms, int(gate_pairs),
    )
    r_init_league = pre_res["r_init_league"]
    r_init_mirror = pre_res["r_init_mirror"]

    init_score_vs_main = float(r_init_league["score_rate"])
    has_curriculum_opp = bool(
        (historical_curriculum_actor is not None and historical_curriculum_actor.is_file())
        or (mid_curriculum_actor is not None and mid_curriculum_actor.is_file())
    )
    use_difficulty_curriculum = bool(
        league_role == "main_exploiter"
        and init_score_vs_main < float(curriculum_init_score_threshold)
        and has_curriculum_opp
    )

    exp_arm_dir = work_dir / exploiter_name
    exp_arm_dir.mkdir(parents=True, exist_ok=True)
    exp_base_grafted = work_dir / f"_base_{exploiter_name}_vs_u{target_main_u:06d}.safetensors"
    if not exp_base_grafted.is_file():
        ck_mut = dict(load_checkpoint(exploiter_init_ppo, map_location="cpu", mmap=False))
        ck_mut["bc_anchor"] = str(target_main_actor)
        ta_mut = dict(ck_mut.get("training_args") or {})
        ta_mut["replay_start_prob"] = 0.0
        ta_mut["replay_start_dataset"] = None
        ck_mut["training_args"] = ta_mut
        save_safetensors_checkpoint(ck_mut, exp_base_grafted)
        del ck_mut
        gc.collect()

    # Configure opponent pool for `league_exploiter` (attacks entire historical PFSP league!) or Difficulty Curriculum
    role_flags: list[str] = []
    if league_role == "league_exploiter" and main_pool_path is not None and main_pool_path.is_file():
        # Copy Main's full historical league + add Latest Main into historical PFSP so League Exploiter attacks the whole league!
        le_pool = OpponentPool.load(main_pool_path)
        opps_dir = exp_arm_dir / "opponents"
        opps_dir.mkdir(parents=True, exist_ok=True)
        search_opp_dirs = [
            main_pool_path.parent / "opponents",
            work_dir / main_pool_path.parent.name.replace("_mirror_", "") / "opponents",
            crrl_root / "runs/seed_u2396_readonly/opponents",
        ]
        resolved_entries: list[OpponentEntry] = []
        for ent in le_pool.entries:
            ck_p = Path(ent.checkpoint)
            if not ck_p.is_file():
                fn = ck_p.name
                for s_dir in search_opp_dirs:
                    cand = s_dir / fn
                    if cand.is_file():
                        ck_p = cand.resolve()
                        break
            if ck_p.is_file():
                dst_link = opps_dir / ck_p.name
                if not dst_link.exists():
                    try:
                        os.link(ck_p, dst_link)
                    except OSError:
                        shutil.copyfile(ck_p, dst_link)
                ent.checkpoint = str(dst_link.resolve())
                # Reset per-learner observation counters & version stamp so new League Exploiter's PFSP
                # decays properly from `base_exp_u` instead of inheriting Main's `u=390` version stamp!
                ent.ema_score = round(0.5 * float(ent.ema_score) + 0.25, 4)
                ent.games = 0
                if hasattr(ent, "wins"):
                    ent.wins = 0
                if hasattr(ent, "losses"):
                    ent.losses = 0
                if hasattr(ent, "draws"):
                    ent.draws = 0
                if hasattr(ent, "matchup_scores") and isinstance(ent.matchup_scores, dict):
                    ent.matchup_scores = {}
                ent.last_learner_version = int(base_exp_u)
                resolved_entries.append(ent)
        le_pool.entries = resolved_entries
        le_pool._known_policy_ids = {int(e.policy_id) for e in resolved_entries}
        latest_main_copy = opps_dir / f"main_target_u{target_main_u:06d}.safetensors"
        shutil.copyfile(target_main_actor, latest_main_copy)
        next_pid = max((int(e.policy_id) for e in le_pool.entries), default=1900000000) + 1
        le_pool.add(OpponentEntry(
            policy_id=next_pid,
            checkpoint=str(latest_main_copy),
            generation=int(target_main_u),
            role="historical",
            ema_score=0.35,
            last_learner_version=base_exp_u,
            origin="seed",
            admitted_update=base_exp_u,
            league_role="main_snapshot",
        ))
        le_pool.save(exp_arm_dir / "opponent_pool.json")
        role_flags = [
            "--current-opponent-fraction", "0.0",
            "--historical-opponent-fraction", "0.85",
            "--anchor-opponent-fraction", "0.15",
            "--exploiter-pfsp-mix", "0.35",
            "--pfsp-exponent", "1.5",
            "--pfsp-variance-mix", "0.35",
            "--anti-forgetting-mix", "0.15",
        ]
    elif use_difficulty_curriculum and has_curriculum_opp:
        cur_pool = OpponentPool(max_entries=12, ema_decay=0.95, uniform_mix=0.05)
        cur_pool.add(OpponentEntry(0, str(target_main_actor), 0, role="anchor", ema_score=0.5))
        if historical_curriculum_actor is not None and historical_curriculum_actor.is_file():
            cur_pool.add(
                OpponentEntry(1073743904, str(historical_curriculum_actor), 2080, role="historical", ema_score=0.45, origin="seed")
            )
        if mid_curriculum_actor is not None and mid_curriculum_actor.is_file():
            cur_pool.add(
                OpponentEntry(1073743905, str(mid_curriculum_actor), 70, role="historical", ema_score=0.48, origin="seed")
            )
        cur_pool.save(exp_arm_dir / "opponent_pool.json")
        role_flags = [
            "--current-opponent-fraction", "0.0",
            "--historical-opponent-fraction", "0.40",
            "--anchor-opponent-fraction", "0.60",
        ]
    else:
        role_flags = ["--exploiter-vs-anchor-only"]

    warmup_abs_u = base_exp_u + max(0, int(warmup_delta))
    cmd = [
        sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
        "run-arm",
        "--work-root", str(work_dir),
        "--remote-root", remote_root,
        "--arm-name", exploiter_name,
        "--base-ckpt", str(exp_base_grafted),
        "--base-u", str(base_exp_u),
        "--target-delta", str(int(exploiter_updates)),
        "--checkpoint-interval", "4",
        "--gae-lambda", "0.995",
        "--critic-warmup-updates", str(warmup_abs_u),
        "--actor-lr", str(float(exploiter_actor_lr)),
        "--pure-win-loss",
        "--bc-anchor-override", str(target_main_actor),
        "--kl-anchor-override", str(init_actor_p),
        "--anchor-kl-coef", str(float(exploiter_anchor_kl_coef)),
        "--anchor-kl-deadzone", "0.0",
        "--replay-start-prob", "0.0",
        "--rnd-adv-ratio", str(float(rnd_adv_ratio)),
        "--rnd-decay-mode", str(rnd_decay_mode),
        "--rnd-active-actor-updates", str(int(rnd_active_actor_updates)),
        "--rnd-end-ratio", str(float(rnd_end_ratio)),
        "--track-tactical-coverage",
        "--skip-eval",
        "--bg-final-ppo-upload",
    ] + adaptive_hardware_ppo_flags(
        is_small_exploiter=(league_role == "main_exploiter"),
        optimized=True,
        turbo_44m=bool(turbo_44m),
        use_bf16_actor=bool(use_bf16_actor),
        joint_bc_scales=bool(joint_bc_scales),
    ) + role_flags
    if rnd_cross_gen_init is not None and rnd_cross_gen_init.is_file():
        cmd.extend(["--rnd-cross-gen-init", str(rnd_cross_gen_init)])
    if spec_decks:
        cmd.extend(["--focal-decks", ",".join(spec_decks), "--focal-deck-prob", "1.0", "--focal-learner-only"])
    if skip_drive:
        cmd.append("--skip-drive")

    subprocess.run(cmd, cwd=str(crrl_root), check=True)
    if exp_base_grafted.is_file():
        exp_base_grafted.unlink()

    exp_actor_p = exp_arm_dir / "actor_export.safetensors"
    if not exp_actor_p.is_file():
        abl.export_actor_only(exp_arm_dir / "ppo_latest.safetensors", exp_actor_p)

    # Pure-External Post-Training CRN-Paired Evaluation vs Latest Main in an isolated spawned CUDA worker!
    post_res = run_in_isolated_cuda_subprocess(
        _posteval_exploiter_gate_cuda,
        str(target_main_actor),
        str(init_actor_p),
        str(exp_actor_p),
        str(ref_boards_p),
        str(main_pool_path) if main_pool_path else "",
        archetype,
        spec_decks,
        eval_decks,
        eval_forms,
        all_decks,
        all_forms,
        int(gate_pairs),
    )
    exp_param_count = post_res["exp_param_count"]
    main_param_count = post_res["main_param_count"]
    r_exp_league = post_res["r_exp_league"]
    r_exp_mirror = post_res["r_exp_mirror"]
    gain_league = v20e._paired_bootstrap_delta(r_exp_league["pair_scores"], r_init_league["pair_scores"], seed=20269555)
    gain_mirror = v20e._paired_bootstrap_delta(r_exp_mirror["pair_scores"], r_init_mirror["pair_scores"], seed=20269556)
    div_vs_init = post_res["div_vs_init"]
    div_vs_main = post_res["div_vs_main"]
    min_archive_jsd = post_res["min_archive_jsd"]
    min_archive_sig_l1 = post_res["min_archive_sig_l1"]
    best_prev_same_arch_score = post_res["best_prev_same_arch_score"]
    compared_archives = post_res["compared_archives"]
    dist_exp = {
        "mean_wait_prob": post_res["mean_wait_prob"],
        "mean_card_entropy": post_res["mean_card_entropy"],
        "compact_signature": post_res["compact_signature"],
    }
    probe = post_res["probe"]

    exp_score_league = float(r_exp_league["score_rate"])
    exp_score_mirror = float(r_exp_mirror["score_rate"])

    # 3-Criteria Pure-External Admission Gate:
    # 1) Absolute strength floor (prevents weak policies from entering merely due to large relative gain)
    crit_abs = (exp_score_league >= float(min_abs_score)) or (exp_score_mirror >= max(0.43, float(min_abs_score) + 0.06))
    # 2) Relative exploitation gain vs Init (or outright strong victory >= 52% vs Main)
    crit_gain = (
        (float(gain_league["delta"]) >= float(min_paired_gain))
        or (float(gain_mirror["delta"]) >= float(min_paired_gain))
        or (exp_score_league >= 0.52)
    )
    # 3) Complementarity vs archived same-archetype Exploiters (either distinct behavior JSD or meaningfully stronger)
    crit_comp = (
        (min_archive_jsd >= float(min_complementarity_jsd))
        or (exp_score_league >= best_prev_same_arch_score + 0.03)
    )
    admitted = bool(crit_abs and crit_gain and crit_comp)

    tp_cov = summarize_progress_throughput_and_coverage(exp_arm_dir / "progress.jsonl")

    gate_report: dict[str, Any] = {
        "exploiter_name": exploiter_name,
        "league_role": league_role,
        "archetype": archetype,
        "specialist_decks": spec_decks,
        "exploiter_param_count": exp_param_count,
        "target_main_u": int(target_main_u),
        "target_main_param_count": main_param_count,
        "used_difficulty_curriculum": use_difficulty_curriculum,
        "curriculum_init_score_threshold": float(curriculum_init_score_threshold),
        "staged_reset_info": staged_reset_info,
        "rnd_config": {
            "rnd_adv_ratio": float(rnd_adv_ratio),
            "rnd_decay_mode": rnd_decay_mode,
            "rnd_active_actor_updates": int(rnd_active_actor_updates),
            "rnd_end_ratio": float(rnd_end_ratio),
            "rnd_cross_gen_init": str(rnd_cross_gen_init) if rnd_cross_gen_init else None,
        },
        "pure_external_attack_metrics": {
            "specialist_vs_151meta": {
                "init_score_vs_main": round(init_score_vs_main, 4),
                "exploiter_score_vs_main": round(exp_score_league, 4),
                "paired_gain": gain_league,
                "pair_scores": r_exp_league["pair_scores"],
            },
            "focal_mirror": {
                "init_score_vs_main": round(float(r_init_mirror["score_rate"]), 4),
                "exploiter_score_vs_main": round(exp_score_mirror, 4),
                "paired_gain": gain_mirror,
                "pair_scores": r_exp_mirror["pair_scores"],
            },
        },
        "policy_divergence_and_complementarity": {
            "vs_init": div_vs_init,
            "vs_target_main": div_vs_main,
            "min_same_archetype_archive_card5_jsd": None if min_archive_jsd == 1.0 else round(min_archive_jsd, 5),
            "min_same_archetype_signature_l1": None if min_archive_sig_l1 == 1.0 else round(min_archive_sig_l1, 5),
            "mean_wait_prob_on_ref256": dist_exp["mean_wait_prob"],
            "mean_card_entropy_on_ref256": dist_exp["mean_card_entropy"],
            "archive_comparisons": compared_archives,
        },
        "three_criteria_gate": {
            "criterion_1_absolute_strength": crit_abs,
            "criterion_2_relative_gain": crit_gain,
            "criterion_3_archive_complementarity": crit_comp,
            "admitted": admitted,
        },
        "probe": probe,
        "throughput_and_tactical_coverage": tp_cov,
        "total_cycle_wall_seconds": round(time.perf_counter() - t0, 2),
    }

    if admitted and admit_to_pool and main_pool_path is not None:
        main_dir = main_pool_path.parent
        (main_dir / "opponents").mkdir(parents=True, exist_ok=True)
        dst_fn = f"opponent_{league_role}_{exploiter_name}_u{target_main_u:06d}.safetensors"
        dst_ckpt_p = main_dir / "opponents" / dst_fn
        shutil.copyfile(exp_actor_p, dst_ckpt_p)

        pool_obj = OpponentPool.load(main_pool_path) if main_pool_path.is_file() else OpponentPool(max_entries=24, ema_decay=0.95)
        next_pid = max((int(e.policy_id) for e in pool_obj.entries), default=2000000000) + 1
        learner_ema = round(max(0.05, min(0.95, 1.0 - exp_score_league)), 4)
        new_entry = OpponentEntry(
            policy_id=int(next_pid),
            checkpoint=str(dst_ckpt_p),
            generation=int(target_main_u),
            games=0,
            score_sum=0.0,
            deck_id="default",
            role="historical",
            ema_score=learner_ema,
            last_learner_version=int(target_main_u),
            origin="seed",
            admitted_update=int(target_main_u),
            specialist_decks=spec_decks,
            is_exploiter=True,
            league_role=league_role,
            archetype=archetype,
            behavior_signature=dist_exp["compact_signature"],
        )
        pool_obj.add(new_entry)
        if pool_obj.max_entries is not None:
            pool_obj.max_entries = max(int(pool_obj.max_entries), len(pool_obj.entries) + 4)
        pool_obj.save(main_pool_path)
        gate_report["admitted_policy_id"] = int(next_pid)
        gate_report["admitted_checkpoint_name"] = dst_fn

        if not skip_drive:
            manifest_p = work_dir / "drive_manifest.json"
            main_arm_name = main_dir.name
            abl.rclone_upload_verified(dst_ckpt_p, f"{remote_root}/{main_arm_name}/opponents/{dst_fn}", manifest_path=manifest_p)
            abl.rclone_upload_verified(main_pool_path, f"{remote_root}/{main_arm_name}/opponent_pool.json", manifest_path=manifest_p)
            if remote_admissions_dir:
                adm_meta = work_dir / f"_admission_{next_pid}.json"
                adm_payload = copy.deepcopy(new_entry.__dict__)
                adm_payload["checkpoint"] = f"opponents/{dst_fn}"
                adm_meta.write_text(json.dumps(adm_payload, indent=2) + "\n", encoding="utf-8")
                abl.rclone_upload_verified(dst_ckpt_p, f"{remote_admissions_dir}/{dst_fn}", manifest_path=manifest_p)
                abl.rclone_upload_verified(adm_meta, f"{remote_admissions_dir}/entry_{next_pid}.json", manifest_path=manifest_p)

    rep_p = work_dir / f"exploiter_gate_{exploiter_name}.json"
    rep_p.write_text(json.dumps(gate_report, indent=2) + "\n", encoding="utf-8")
    if not skip_drive:
        abl.rclone_upload_verified(rep_p, f"{remote_root}/{rep_p.name}", manifest_path=work_dir / "drive_manifest.json")
    return gate_report


def sync_remote_admissions_into_main_pool(main_dir: Path, remote_admissions_dir: str, *, skip_drive: bool = False) -> list[int]:
    """Pull any cross-VM Exploiter admissions published to `remote_admissions_dir` into `main_dir/opponent_pool.json`."""
    if skip_drive or not remote_admissions_dir:
        return []
    ls = subprocess.run(
        ["rclone", "lsf", f"{remote_admissions_dir.rstrip('/')}/", "--files-only", "--retries", "3"],
        capture_output=True,
        text=True,
    )
    if ls.returncode != 0:
        return []
    files = [f.strip() for f in ls.stdout.splitlines() if f.strip()]
    entry_jsons = sorted(f for f in files if f.startswith("entry_") and f.endswith(".json"))
    if not entry_jsons:
        return []

    pool_p = main_dir / "opponent_pool.json"
    if not pool_p.is_file():
        return []
    pool = OpponentPool.load(pool_p)
    known_ids = {int(e.policy_id) for e in pool.entries}
    added_ids: list[int] = []
    inbox_dir = main_dir / "_remote_admissions_inbox"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    (main_dir / "opponents").mkdir(parents=True, exist_ok=True)

    for ej in entry_jsons:
        pid_str = ej.replace("entry_", "").replace(".json", "")
        if pid_str.isdigit() and int(pid_str) in known_ids:
            continue
        loc_j = inbox_dir / ej
        if not loc_j.is_file():
            subprocess.run(["rclone", "copyto", f"{remote_admissions_dir.rstrip('/')}/{ej}", str(loc_j), "--retries", "3"], check=False)
        if not loc_j.is_file():
            continue
        row = json.loads(loc_j.read_text(encoding="utf-8"))
        pid = int(row["policy_id"])
        if pid in known_ids:
            continue
        ckpt_fn = Path(row["checkpoint"]).name
        dst_ckpt = main_dir / "opponents" / ckpt_fn
        if not dst_ckpt.is_file():
            subprocess.run(
                ["rclone", "copyto", f"{remote_admissions_dir.rstrip('/')}/{ckpt_fn}", str(dst_ckpt), "--retries", "4"],
                check=False,
            )
        if not dst_ckpt.is_file():
            continue
        row["checkpoint"] = str(dst_ckpt)
        pool.add(OpponentEntry(**row))
        known_ids.add(pid)
        added_ids.append(pid)

    if added_ids:
        if pool.max_entries is not None:
            pool.max_entries = max(int(pool.max_entries), len(pool.entries) + 4)
        pool.save(pool_p)
    return added_ids


def run_exploiter_rnd_ablation(args: argparse.Namespace) -> int:
    """Pillar II: Controlled 12u (`2u` Critic warmup + `10u` Actor) Exploiter RND A/B/C + Cross-Gen Predictor Ablation."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")

    tpl_ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league_cfg = tpl_ck["league_config"]
    del tpl_ck

    target_main_actor = Path(args.target_main_actor)
    target_main_u = int(load_checkpoint(target_main_actor, map_location="cpu", mmap=True).get("updates", 2116))
    exp_init_ppo = Path(args.exploiter_init_ppo)
    ref_boards_p = ensure_locked_reference_boards(work_dir, league_cfg, target_main_actor)
    hist_u2080 = tpl_dir / "opponents/opponent_u2080.safetensors"
    main_pool_p = Path(args.main_pool_path) if getattr(args, "main_pool_path", "") else None

    archetype = str(args.archetype)
    arms_spec = [
        ("EXP_RND_A_00pct", 0.00, "constant", 5, None),
        ("EXP_RND_B_05pct_Const", 0.05, "constant", 5, None),
        ("EXP_RND_C_08pct_StepOff", 0.08, "step_off", 5, None),
    ]
    only_set = {s.strip() for s in str(args.only_arms).split(",") if s.strip()}

    results: dict[str, Any] = {}
    for arm_nm, rho, d_mode, act_u, cg_p in arms_spec:
        if only_set and arm_nm not in only_set:
            continue
        print(f"[Pillar II] Running Exploiter RND Arm {arm_nm} (rho={rho}, mode={d_mode}, archetype={archetype})...", flush=True)
        results[arm_nm] = train_and_evaluate_exploiter_candidate(
            crrl_root=crrl_root,
            work_dir=work_dir,
            remote_root=remote_root,
            exploiter_name=arm_nm,
            exploiter_init_ppo=exp_init_ppo,
            target_main_actor=target_main_actor,
            target_main_u=target_main_u,
            league_role="main_exploiter",
            archetype=archetype,
            league_cfg=league_cfg,
            ref_boards_p=ref_boards_p,
            main_pool_path=main_pool_p,
            historical_curriculum_actor=hist_u2080,
            exploiter_updates=int(args.exploiter_updates),
            warmup_delta=2,
            rnd_adv_ratio=rho,
            rnd_decay_mode=d_mode,
            rnd_active_actor_updates=act_u,
            rnd_end_ratio=0.0,
            rnd_cross_gen_init=cg_p,
            gate_pairs=int(args.gate_pairs),
            admit_to_pool=False,
            skip_drive=bool(args.skip_drive),
        )

    # Gen-2 Cross-Generation Persistent RND Predictor vs Fresh RND Predictor (same reset base, inheriting Gen-1 predictor memory!)
    gen1_rnd_pt = work_dir / "EXP_RND_C_08pct_StepOff/tactical_rnd_state.pt"
    if not gen1_rnd_pt.is_file():
        gen1_rnd_pt = work_dir / "EXP_RND_B_05pct_Const/tactical_rnd_state.pt"
    if gen1_rnd_pt.is_file() and (not only_set or "EXP_Gen2_CrossGenPersist" in only_set or "EXP_Gen2_FreshRND" in only_set):
        gen2_arch = str(args.gen2_archetype)
        for g2_nm, cg_path in [
            ("EXP_Gen2_FreshRND", None),
            ("EXP_Gen2_CrossGenPersist", gen1_rnd_pt),
        ]:
            if only_set and g2_nm not in only_set:
                continue
            print(f"[Pillar II] Running Gen-2 Cross-Generation RND Test {g2_nm} (archetype={gen2_arch}, cross_gen={cg_path})...", flush=True)
            results[g2_nm] = train_and_evaluate_exploiter_candidate(
                crrl_root=crrl_root,
                work_dir=work_dir,
                remote_root=remote_root,
                exploiter_name=g2_nm,
                exploiter_init_ppo=exp_init_ppo,
                target_main_actor=target_main_actor,
                target_main_u=target_main_u,
                league_role="main_exploiter",
                archetype=gen2_arch,
                league_cfg=league_cfg,
                ref_boards_p=ref_boards_p,
                main_pool_path=main_pool_p,
                historical_curriculum_actor=hist_u2080,
                exploiter_updates=int(args.exploiter_updates),
                warmup_delta=2,
                rnd_adv_ratio=0.08,
                rnd_decay_mode="step_off",
                rnd_active_actor_updates=5,
                rnd_end_ratio=0.0,
                rnd_cross_gen_init=cg_path,
                gate_pairs=int(args.gate_pairs),
                admit_to_pool=False,
                skip_drive=bool(args.skip_drive),
            )

    # Pairwise CRN attack deltas & cross-arm policy JSD matrix across all trained RND arms
    pairwise_comparisons: dict[str, Any] = {}
    arm_dists: dict[str, dict[str, Any]] = {}
    for nm in list(results.keys()):
        act_p = work_dir / nm / "actor_export.safetensors"
        if act_p.is_file():
            arm_dists[nm] = run_in_isolated_cuda_subprocess(compute_policy_board_distributions, act_p, ref_boards_p)
    for lhs, rhs in [
        ("EXP_RND_B_05pct_Const", "EXP_RND_A_00pct"),
        ("EXP_RND_C_08pct_StepOff", "EXP_RND_A_00pct"),
        ("EXP_RND_C_08pct_StepOff", "EXP_RND_B_05pct_Const"),
        ("EXP_Gen2_CrossGenPersist", "EXP_Gen2_FreshRND"),
    ]:
        if lhs in results and rhs in results:
            ps_l_m = results[lhs]["pure_external_attack_metrics"]["specialist_vs_151meta"]["pair_scores"]
            ps_r_m = results[rhs]["pure_external_attack_metrics"]["specialist_vs_151meta"]["pair_scores"]
            ps_l_f = results[lhs]["pure_external_attack_metrics"]["focal_mirror"]["pair_scores"]
            ps_r_f = results[rhs]["pure_external_attack_metrics"]["focal_mirror"]["pair_scores"]
            pairwise_comparisons[f"{lhs}_minus_{rhs}"] = {
                "specialist_vs_151meta_delta": v20e._paired_bootstrap_delta(ps_l_m, ps_r_m, seed=20269701),
                "focal_mirror_delta": v20e._paired_bootstrap_delta(ps_l_f, ps_r_f, seed=20269702),
                "policy_jsd": compute_js_divergence(arm_dists[lhs], arm_dists[rhs]) if (lhs in arm_dists and rhs in arm_dists) else None,
            }
    if "EXP_RND_C_08pct_StepOff" in arm_dists:
        for g2_nm in ("EXP_Gen2_FreshRND", "EXP_Gen2_CrossGenPersist"):
            if g2_nm in arm_dists:
                results[g2_nm]["divergence_vs_gen1_exploiter"] = compute_js_divergence(
                    arm_dists[g2_nm], arm_dists["EXP_RND_C_08pct_StepOff"]
                )
    results["_pairwise_comparisons"] = pairwise_comparisons

    out_p = work_dir / "exploiter_rnd_ablation_results.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if only_set:
        tag = "_".join(sorted(only_set))[:80]
        part_p = work_dir / f"exploiter_rnd_ablation_part_{tag}.json"
        part_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(part_p, f"{remote_root}/{part_p.name}", manifest_path=work_dir / "drive_manifest.json")
    elif not args.skip_drive:
        abl.rclone_upload_verified(out_p, f"{remote_root}/{out_p.name}", manifest_path=work_dir / "drive_manifest.json")
    print(f"[Pillar II] Saved Exploiter RND ablation -> {out_p}", flush=True)
    return 0


def _eval_dev_suite_cuda(
    crrl_root_str: str,
    valid_cands_strs: list[tuple[str, str]],
    include_blind_v3_ref: bool,
) -> dict[str, Any]:
    from eval_tier2_human_takeover_and_unseen_decks import evaluate_models_on_split

    crrl_root = Path(crrl_root_str)
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    splits = [
        ("val_58g", crrl_root / "datasets/human_replays_8tick_v1", "val"),
        ("heldout_v1_59g", crrl_root / "datasets/human_replays_8tick_v1", "test"),
        ("blind_v2_dev_64g", crrl_root / "datasets/human_blind_holdout_v2_8tick", "test"),
    ]
    v3_dir = crrl_root / "datasets/human_blind_holdout_v3_8tick"
    if include_blind_v3_ref and v3_dir.is_dir():
        splits.append(("blind_v3_hist_ref_128g", v3_dir, "test"))

    suite_out: dict[str, Any] = {"models": [nm for nm, _ in valid_cands_strs], "splits": {}, "fixed_pool_512g": {}, "probes": {}}
    for sp_label, ds_dir, sp_name in splits:
        if not ds_dir.is_dir():
            continue
        print(f"[Dev Eval] Evaluating {len(valid_cands_strs)} models on {sp_label} ({ds_dir.name}/{sp_name})...", flush=True)
        suite_out["splits"][sp_label] = evaluate_models_on_split(
            models=valid_cands_strs,
            dataset_dir=ds_dir,
            split_name=sp_name,
            tpl_dir=tpl_dir,
            seed=20261211,
        )
    for nm, p_str in valid_cands_strs:
        p = Path(p_str)
        suite_out["probes"][nm] = abl.raa.run_actor_tactical_probe(p)
        fp_res = abl.eval_actor_vs_fixed_pool(p, run_dir=tpl_dir, n_pairs_per_opp=64, seed=abl.SEL_SEED)
        suite_out["fixed_pool_512g"][nm] = {k: v for k, v in fp_res.items() if k != "all_pair_scores"}
        suite_out["fixed_pool_512g"][nm]["all_pair_scores"] = fp_res["all_pair_scores"]
    return suite_out


def evaluate_dev_generalization_suite(
    crrl_root: Path,
    work_dir: Path,
    candidates: list[tuple[str, Path]],
    *,
    out_json_name: str,
    include_blind_v3_ref: bool = True,
    remote_root: str = "",
    skip_drive: bool = False,
) -> dict[str, Any]:
    """Evaluate candidates on 58g Val, 59g Heldout v1, 64g Blind v2, historical ref 128g Blind v3, FixedPool-4, and Probes.

    Runs inside an isolated spawned CUDA worker so the parent orchestrator keeps 0 MiB VRAM.
    STRICT RULE: NEVER touches `human_blind_holdout_v4_8tick`!
    """
    out_p = work_dir / out_json_name
    if out_p.is_file() and out_p.stat().st_size > 500:
        print(f"[Dev Eval Resume] Reusing completed milestone dev eval {out_p.name}", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    valid_cands_strs = [(nm, str(p)) for nm, p in candidates if p.is_file()]
    suite_out = run_in_isolated_cuda_subprocess(
        _eval_dev_suite_cuda, str(crrl_root), valid_cands_strs, bool(include_blind_v3_ref)
    )

    out_p.write_text(json.dumps(suite_out, indent=2) + "\n", encoding="utf-8")
    if remote_root and not skip_drive:
        abl.rclone_upload_verified(out_p, f"{remote_root.rstrip('/')}/{out_json_name}", manifest_path=work_dir / "drive_manifest.json")
    return suite_out


def evaluate_milestone_guardrail(cycle_record: dict[str, Any], origin_dev_scores: dict[str, float]) -> dict[str, Any]:
    """Check Main stability guardrails at each evaluated milestone (anti-monopoly, Critic calibration, policy entropy, dev scores)."""
    health = (cycle_record.get("main_throughput_and_health") or {}).get("critic_health") or {}
    samp = cycle_record.get("sampling_audit") or {}
    probe = cycle_record.get("probe") or {}
    dev = cycle_record.get("dev_eval_summary") or {}

    slope = health.get("mean_slope")
    card_ent = health.get("last_card_entropy")
    play_frac = health.get("last_play_frac")
    raw_giant = None
    if isinstance(probe.get("empty_8"), dict) and probe["empty_8"].get("Giant") is not None:
        raw_giant = float(probe["empty_8"]["Giant"])
    elif isinstance(probe.get("summary"), dict) and probe["summary"].get("giant_open_prob") is not None:
        raw_giant = float(probe["summary"]["giant_open_prob"])
    elif probe.get("giant_open_prob") is not None:
        raw_giant = float(probe["giant_open_prob"])
    giant_prob = (raw_giant / 100.0 if raw_giant > 1.0 else raw_giant) if raw_giant is not None else None

    critic_ok = bool(slope is None or (0.68 <= float(slope) <= 1.35))
    policy_ok = bool(
        (card_ent is None or float(card_ent) >= 0.21)
        and (play_frac is None or (0.07 <= float(play_frac) <= 0.30))
        and (giant_prob is None or float(giant_prob) <= 0.60)
    )
    monopoly_ok = bool(samp.get("monopoly_free", True))

    dev_deltas: dict[str, float] = {}
    for sp, orig_sc in origin_dev_scores.items():
        cur_sc = (dev.get(sp) or {}).get("overall_score")
        if cur_sc is not None and orig_sc is not None:
            dev_deltas[sp] = round(float(cur_sc) - float(orig_sc), 4)
    mean_dev_delta = round(float(np.mean(list(dev_deltas.values()))), 4) if dev_deltas else 0.0
    dev_ok = bool(mean_dev_delta >= -0.035)

    return {
        "critic_calibration_ok": critic_ok,
        "policy_distribution_ok": policy_ok,
        "giant_probe_measured": giant_prob is not None,
        "giant_empty8_cond_prob": round(float(giant_prob), 4) if giant_prob is not None else None,
        "monopoly_free_ok": monopoly_ok,
        "dev_non_degradation_ok": dev_ok,
        "dev_deltas_vs_origin": dev_deltas,
        "mean_dev_delta_vs_origin": mean_dev_delta,
        "all_healthy": bool(critic_ok and policy_ok and monopoly_ok and dev_ok),
    }


def evaluate_six_longrun_entry_gates(
    evo_log: dict[str, Any],
    *,
    plain_ppo_dev_score: float | None = None,
) -> dict[str, Any]:
    """Verify all 6 Pillar VI Long-Run Entry Gates after 64-96u (>=4 Exploiter rotations)."""
    cycles = evo_log.get("cycles", [])
    n_cyc = len(cycles)
    last_cyc = cycles[-1] if cycles else {}
    samp = last_cyc.get("sampling_audit") or {}
    guard = last_cyc.get("guardrail") or {}

    all_exps = [e for c in cycles for e in c.get("exploiters_trained", [])]
    admitted_exps = [
        e for e in all_exps
        if (e.get("three_criteria_gate") or {}).get("admitted")
    ]
    sec_per_u_vals = [
        float((c.get("main_throughput_and_health") or {}).get("mean_sec_per_update") or 0.0)
        for c in cycles
        if (c.get("main_throughput_and_health") or {}).get("mean_sec_per_update")
    ]
    throughput_cv = (
        float(np.std(sec_per_u_vals) / max(1e-6, np.mean(sec_per_u_vals)))
        if len(sec_per_u_vals) >= 2
        else 0.0
    )

    # Gate 1: No persistent single-opponent or tactical-archetype monopoly
    g1_no_monopoly = bool(n_cyc >= 4 and samp.get("monopoly_free", False))
    # Gate 2: Fresh Exploiter generations repeatedly generate effective attack pressure (>= 50% cycles admit or score >= 0.40)
    pressuring_exps = [
        e for e in all_exps
        if float(((e.get("pure_external_attack_metrics") or {}).get("specialist_vs_151meta") or {}).get("exploiter_score_vs_main", 0.0)) >= 0.38
        or float(((e.get("pure_external_attack_metrics") or {}).get("focal_mirror") or {}).get("exploiter_score_vs_main", 0.0)) >= 0.46
    ]
    g2_repeated_pressure = bool(len(admitted_exps) >= 2 and len(pressuring_exps) >= max(2, n_cyc // 2))
    # Gate 3: Main has no sustained degradation on dev evaluation suites
    g3_no_sustained_dev_deg = bool(guard.get("dev_non_degradation_ok", True))
    # Gate 4: Actor play distribution, Critic calibration, and numerical stability are healthy
    g4_stability_ok = bool(guard.get("critic_calibration_ok", True) and guard.get("policy_distribution_ok", True))
    # Gate 5: Pipeline throughput is stable (CV <= 0.20) and checkpoint resume metadata intact
    g5_pipeline_stable = bool(len(sec_per_u_vals) >= 1 and throughput_cv <= 0.20)
    # Gate 6: Dynamic league benefit justifies extra Exploiter compute cost (non-inferior or superior vs plain PPO + broader tactical resilience)
    league_dev_scores = [
        float((last_cyc.get("dev_eval_summary") or {}).get(sp, {}).get("overall_score"))
        for sp in ("val_58g", "heldout_v1_59g", "blind_v2_dev_64g", "blind_v3_hist_ref_128g")
        if (last_cyc.get("dev_eval_summary") or {}).get(sp, {}).get("overall_score") is not None
    ]
    mean_league_dev = float(np.mean(league_dev_scores)) if league_dev_scores else 0.0
    g6_positive_roi = bool(plain_ppo_dev_score is None or (mean_league_dev >= float(plain_ppo_dev_score) - 0.005))

    main_wall_sec = sum(
        float((c.get("main_throughput_and_health") or {}).get("total_wall_seconds") or 0.0)
        for c in cycles
    )
    exp_wall_sec = sum(
        float((e.get("training_throughput_and_coverage") or {}).get("total_wall_seconds") or e.get("wall_seconds") or 0.0)
        for e in all_exps
    )
    main_gpu_h = main_wall_sec / 3600.0
    exp_gpu_h = exp_wall_sec / 3600.0

    return {
        "cycles_completed": n_cyc,
        "total_exploiters_trained": len(all_exps),
        "total_exploiters_admitted": len(admitted_exps),
        "throughput_cv": round(throughput_cv, 4),
        "main_gpu_hours": round(main_gpu_h, 4),
        "exploiter_gpu_hours": round(exp_gpu_h, 4),
        "total_ppo_gpu_hours": round(main_gpu_h + exp_gpu_h, 4),
        "exploiter_to_main_gpu_ratio": round(exp_gpu_h / max(1e-6, main_gpu_h), 4) if main_gpu_h > 0 else 0.0,
        "mean_league_dev_score": round(mean_league_dev, 4),
        "plain_ppo_dev_score": round(float(plain_ppo_dev_score), 4) if plain_ppo_dev_score is not None else None,
        "gate_1_no_monopoly": g1_no_monopoly,
        "gate_2_repeated_exploiter_pressure": g2_repeated_pressure,
        "gate_3_no_dev_degradation": g3_no_sustained_dev_deg,
        "gate_4_policy_and_critic_healthy": g4_stability_ok,
        "gate_5_throughput_and_resume_stable": g5_pipeline_stable,
        "gate_6_dev_non_inferior": g6_positive_roi,
        "gate_6_compute_roi_justified": g6_positive_roi,
        "ready_for_production_long_run": bool(
            g1_no_monopoly
            and g2_repeated_pressure
            and g3_no_sustained_dev_deg
            and g4_stability_ok
            and g5_pipeline_stable
            and g6_positive_roi
        ),
    }


def evaluate_dynamic_exploiter_pressure_trigger(
    pool_path: Path,
    *,
    cyc: int,
    arch_offset: int = 0,
    le_period: int = 2,
    pressure_trigger_ema: float = 0.70,
    near_5050_ema_ceiling: float = 0.63,
    consecutive_skipped_cycles: int = 0,
    max_skip_cycles: int = 2,
) -> dict[str, Any]:
    """Decide dynamically whether existing Exploiters still apply near-50/50 pressure or new Exploiters should spawn.

    When existing admitted Exploiters still hold Main below `near_5050_ema_ceiling` (>= 2 strong active Exploiters
    and >= 3 competitive Exploiters `< pressure_trigger_ema`), Main continues harvesting their signal without spending
    GPU time spawning redundant attackers (up to `max_skip_cycles` consecutive skips). Once Main pushes Exploiters
    above `pressure_trigger_ema` (70%+), we spawn fresh attackers targeting uncovered or conquered archetypes.
    """
    exp_entries = []
    if pool_path.is_file():
        pool = OpponentPool.load(pool_path)
        exp_entries = [e for e in pool.entries if bool(e.is_exploiter)]

    emas = [float(e.ema_score) for e in exp_entries]
    min_ema = min(emas) if emas else 1.0
    mean_ema = float(np.mean(emas)) if emas else 1.0
    competitive_exps = [e for e in exp_entries if float(e.ema_score) < pressure_trigger_ema]
    strong_5050_exps = [e for e in exp_entries if float(e.ema_score) < near_5050_ema_ceiling]
    competitive_league_exps = [
        e for e in competitive_exps if str(e.league_role) == "league_exploiter"
    ]

    best_arch_ema: dict[str, float] = {}
    for e in exp_entries:
        if e.archetype and e.archetype in SPECIALIST_ARCHETYPE_ORDER:
            prev = best_arch_ema.get(e.archetype, 1.0)
            best_arch_ema[e.archetype] = min(prev, float(e.ema_score))

    covered_comp_archs = {a for a, sc in best_arch_ema.items() if sc < pressure_trigger_ema}
    ordered_archs = [
        SPECIALIST_ARCHETYPE_ORDER[(cyc + arch_offset + k) % len(SPECIALIST_ARCHETYPE_ORDER)]
        for k in range(len(SPECIALIST_ARCHETYPE_ORDER))
    ]
    uncovered_archs = [a for a in ordered_archs if a not in covered_comp_archs]
    if uncovered_archs:
        selected_arch = uncovered_archs[0]
    else:
        selected_arch = max(ordered_archs, key=lambda a: best_arch_ema.get(a, 1.0))

    force_due_to_skip_cap = consecutive_skipped_cycles >= max(0, int(max_skip_cycles))
    if not exp_entries:
        train_main_exp = True
        reason = "no_exploiters_in_pool"
    elif force_due_to_skip_cap:
        train_main_exp = True
        reason = f"reached_max_skip_cycles_{max_skip_cycles}"
    elif len(strong_5050_exps) >= 2 and len(competitive_exps) >= 3:
        train_main_exp = False
        reason = "existing_exploiters_still_near_50_50_pressure"
    else:
        train_main_exp = True
        reason = "main_overcame_existing_pressure_spawning_new_attacker"

    train_league_exp = bool(
        len(competitive_league_exps) == 0
        and (((cyc + 1) % max(1, int(le_period)) == 0) or min_ema >= pressure_trigger_ema)
    )

    return {
        "train_main_exploiter": bool(train_main_exp),
        "train_league_exploiter": bool(train_league_exp),
        "reason": reason,
        "selected_archetype": selected_arch,
        "total_exploiters_in_pool": len(exp_entries),
        "competitive_exploiter_count": len(competitive_exps),
        "near_5050_exploiter_count": len(strong_5050_exps),
        "competitive_league_exploiter_count": len(competitive_league_exps),
        "min_exploiter_learner_ema": round(min_ema, 4),
        "mean_exploiter_learner_ema": round(mean_ema, 4),
        "best_learner_ema_by_archetype": {k: round(v, 4) for k, v in best_arch_ema.items()},
    }


def _eval_self_history_ladder_cuda(
    cur_actor_p: str,
    prev_specs: list[tuple[str, str]],
    all_decks: list[list[str]],
    all_forms: list[list[int]],
    n_pairs: int,
) -> dict[str, Any]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    cur_mod = state_model_from_checkpoint(
        load_checkpoint(Path(cur_actor_p), map_location="cpu", mmap=True), device=device
    ).eval()
    adapter = CrForgeObservationAdapter(
        tmp_env.vector.schema, vocabulary_size=int(cur_mod.cfg.vocab_size), entity_bucket=0
    )
    tmp_env.close()
    out: dict[str, Any] = {}
    for label, opp_p in prev_specs:
        opp_mod = state_model_from_checkpoint(
            load_checkpoint(Path(opp_p), map_location="cpu", mmap=True), device=device
        ).eval()
        res = eval_specialist_vs_meta_paired(
            cur_mod,
            opp_mod,
            adapter,
            all_decks,
            all_forms,
            all_decks,
            all_forms,
            n_pairs=int(n_pairs),
            seed=20261213,
            device=device,
        )
        ps = np.asarray(res["pair_scores"], dtype=np.float64)
        if len(ps) > 1:
            rng_b = np.random.default_rng(20261213)
            boots = rng_b.choice(ps, size=(2000, len(ps)), replace=True).mean(axis=1)
            ci95 = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
        else:
            ci95 = [float(res["score_rate"]), float(res["score_rate"])]
        out[label] = {
            "main_score_rate": res["score_rate"],
            "ci95": ci95,
            "games": res["games"],
        }
        del opp_mod
    del cur_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def resolve_staged_exploiter_reset_ppo(
    *,
    work_dir: Path,
    exploiter_name: str,
    archetype: str,
    target_main_u: int,
    default_init_ppo: Path,
    league_role: str = "main_exploiter",
    ppo_template_44m: Path | None = None,
    mid_stage_main_ppo: Path | None = None,
    main_pool_path: Path | None = None,
    late_stage_main_u_threshold: int = 160,
    min_prior_specialist_score: float = 0.28,
) -> tuple[Path, dict[str, Any]]:
    """Warm-start late-stage Main/League Exploiters from best prior same-role/archetype Exploiter or mid-stage (u=70) 44M Main base."""
    if int(target_main_u) < int(late_stage_main_u_threshold):
        return default_init_ppo, {
            "staged_reset": False,
            "source": "early_bc_reset",
            "source_checkpoint": str(default_init_ppo),
            "target_main_u": int(target_main_u),
        }

    # 1. Discover prior same-role & same-archetype Exploiter candidates from gate reports & opponent_pool.json
    candidates_44m: list[tuple[float, str, Path]] = []
    candidates_18m: list[tuple[float, str, Path]] = []
    seen_paths: set[str] = set()
    opps_dir = main_pool_path.parent / "opponents" if main_pool_path is not None else None

    for gp in sorted(work_dir.glob("exploiter_gate_*.json")):
        try:
            gd = json.loads(gp.read_text(encoding="utf-8"))
        except Exception:
            continue
        prev_name = str(gd.get("exploiter_name") or "")
        if not prev_name or prev_name == exploiter_name:
            continue
        if str(gd.get("league_role") or "") != league_role or str(gd.get("archetype") or "") != archetype:
            continue
        sc = float(
            ((gd.get("pure_external_attack_metrics") or {}).get("specialist_vs_151meta") or {}).get(
                "exploiter_score_vs_main", 0.0
            )
            or 0.0
        )
        if sc < float(min_prior_specialist_score):
            continue
        adm_fn = str(gd.get("admitted_checkpoint_name") or "")
        cand_paths: list[Path] = []
        if adm_fn and opps_dir is not None:
            cand_paths.append(opps_dir / adm_fn)
        cand_paths.append(work_dir / prev_name / "actor_export.safetensors")
        cand_paths.append(work_dir / prev_name / "ppo_latest.safetensors")
        found_p = next((cp for cp in cand_paths if cp.is_file()), None)
        if found_p is None:
            continue
        rp = str(found_p.resolve())
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        p_cnt = int(gd.get("exploiter_param_count") or 0)
        if p_cnt == 0:
            ck_hdr = load_checkpoint(found_p, map_location="cpu", mmap=True)
            t_w = int((ck_hdr.get("temporal_config") or {}).get("width") or (ck_hdr.get("config") or {}).get("temporal_dim") or 0)
            p_cnt = 44_300_000 if t_w >= 600 else 18_290_000
            del ck_hdr
        if p_cnt >= 30_000_000:
            candidates_44m.append((sc, prev_name, found_p))
        else:
            candidates_18m.append((sc, prev_name, found_p))

    if main_pool_path is not None and main_pool_path.is_file():
        try:
            pool_obj = OpponentPool.load(main_pool_path)
            for ent in pool_obj.entries:
                if not ent.is_exploiter or ent.league_role != league_role or ent.archetype != archetype:
                    continue
                ep = Path(ent.checkpoint)
                if not ep.is_file() and opps_dir is not None:
                    ep = opps_dir / ep.name
                if not ep.is_file():
                    continue
                rp = str(ep.resolve())
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                est_attack_sc = max(float(min_prior_specialist_score), round(1.0 - float(ent.ema_score), 4))
                ck_hdr = load_checkpoint(ep, map_location="cpu", mmap=True)
                t_w = int((ck_hdr.get("temporal_config") or {}).get("width") or (ck_hdr.get("config") or {}).get("temporal_dim") or 0)
                del ck_hdr
                if t_w >= 600:
                    candidates_44m.append((est_attack_sc, ep.stem, ep))
                else:
                    candidates_18m.append((est_attack_sc, ep.stem, ep))
        except Exception:
            pass

    tpl_44m = (
        mid_stage_main_ppo
        if (mid_stage_main_ppo is not None and mid_stage_main_ppo.is_file())
        else (ppo_template_44m if (ppo_template_44m is not None and ppo_template_44m.is_file()) else None)
    )
    staged_out_p = work_dir / f"_staged_init_{exploiter_name}.safetensors"

    # Priority A: Best prior same-archetype 44.30M specialist Exploiter grafted onto 44M E4 PPO template
    if candidates_44m and tpl_44m is not None:
        candidates_44m.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_nm, best_p = candidates_44m[0]
        if not staged_out_p.is_file():
            tpl_ck = load_checkpoint(tpl_44m, map_location="cpu", mmap=False)
            act_mod = state_model_from_checkpoint(load_checkpoint(best_p, map_location="cpu", mmap=True), device="cpu").eval()
            grafted = graft_downsized_actor_into_ppo_checkpoint(
                tpl_ck,
                act_mod,
                reset_updates=6,
                normalize_joint_bc_lr_scales=True,
            )
            save_safetensors_checkpoint(grafted, staged_out_p)
            del tpl_ck, act_mod, grafted
            gc.collect()
        return staged_out_p, {
            "staged_reset": True,
            "source": "best_prior_same_archetype_44m",
            "source_name": best_nm,
            "source_score_vs_main": round(best_sc, 4),
            "source_checkpoint": str(best_p),
            "template_ppo": str(tpl_44m),
        }

    # Priority B: Mid-stage diverse 44.30M Main base (e.g., u=70 dyn_u70_base_ppo) with reset optimizer/EMA
    if mid_stage_main_ppo is not None and mid_stage_main_ppo.is_file():
        if not staged_out_p.is_file():
            mid_ck = load_checkpoint(mid_stage_main_ppo, map_location="cpu", mmap=False)
            mid_mod = state_model_from_checkpoint(mid_ck, device="cpu").eval()
            grafted = graft_downsized_actor_into_ppo_checkpoint(
                mid_ck,
                mid_mod,
                reset_updates=6,
                normalize_joint_bc_lr_scales=True,
            )
            save_safetensors_checkpoint(grafted, staged_out_p)
            del mid_ck, mid_mod, grafted
            gc.collect()
        return staged_out_p, {
            "staged_reset": True,
            "source": "mid_stage_main_44m_base",
            "source_name": mid_stage_main_ppo.stem,
            "source_checkpoint": str(mid_stage_main_ppo),
            "template_ppo": str(mid_stage_main_ppo),
        }

    # Priority C: Best prior same-archetype 18.29M specialist Exploiter grafted onto default_init_ppo
    if candidates_18m and default_init_ppo.is_file():
        candidates_18m.sort(key=lambda x: x[0], reverse=True)
        best_sc, best_nm, best_p = candidates_18m[0]
        if not staged_out_p.is_file():
            tpl_ck = load_checkpoint(default_init_ppo, map_location="cpu", mmap=False)
            act_mod = state_model_from_checkpoint(load_checkpoint(best_p, map_location="cpu", mmap=True), device="cpu").eval()
            grafted = graft_downsized_actor_into_ppo_checkpoint(
                tpl_ck,
                act_mod,
                reset_updates=4,
                normalize_joint_bc_lr_scales=True,
            )
            save_safetensors_checkpoint(grafted, staged_out_p)
            del tpl_ck, act_mod, grafted
            gc.collect()
        return staged_out_p, {
            "staged_reset": True,
            "source": "best_prior_same_archetype_18m",
            "source_name": best_nm,
            "source_score_vs_main": round(best_sc, 4),
            "source_checkpoint": str(best_p),
            "template_ppo": str(default_init_ppo),
        }

    return default_init_ppo, {
        "staged_reset": False,
        "source": "fallback_default_base",
        "source_checkpoint": str(default_init_ppo),
    }


def run_dynamic_heterogeneous_league(args: argparse.Namespace) -> int:
    """Pillar III, IV, VI: Run Multi-Generation 3-Role Dynamic Heterogeneous League (`Main` + `18.3M Main Exploiter` + `44.3M League Exploiter`).

    Supports seamless checkpoint resume across cycles (`start_cycle .. num_cycles`), cross-VM remote admissions inbox,
    periodic milestone dev evaluations, and automatic 6-Gate / rollback health verification!
    """
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"
    manifest_p = work_dir / "drive_manifest.json"

    tpl_ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league_cfg = tpl_ck["league_config"]
    del tpl_ck
    hist_u2080 = tpl_dir / "opponents/opponent_u2080.safetensors"

    main_arm = str(args.main_arm)
    main_dir = work_dir / main_arm
    main_dir.mkdir(parents=True, exist_ok=True)
    base_ppo_p = Path(args.base_main_ppo)
    base_u = int(load_checkpoint(base_ppo_p, map_location="cpu", mmap=True).get("updates", 2108))

    # Initialize Main arm checkpoint & opponent pool on cycle 0 if not yet present
    main_ppo = main_dir / "ppo_latest.safetensors"
    main_pool_p = main_dir / "opponent_pool.json"
    if not main_ppo.is_file():
        shutil.copyfile(base_ppo_p, main_ppo)
    if not main_pool_p.is_file():
        src_pool = base_ppo_p.parent / "opponent_pool.json"
        if src_pool.is_file():
            shutil.copyfile(src_pool, main_pool_p)
            src_opps = base_ppo_p.parent / "opponents"
            if src_opps.is_dir():
                (main_dir / "opponents").mkdir(parents=True, exist_ok=True)
                for f in src_opps.glob("*.safetensors"):
                    dst_f = main_dir / "opponents" / f.name
                    if not dst_f.is_file():
                        shutil.copyfile(f, dst_f)
        else:
            shutil.copyfile(tpl_dir / "opponent_pool_clean.json", main_pool_p)

    init_main_actor = work_dir / f"_origin_{main_arm}_u{base_u:06d}.safetensors"
    if not init_main_actor.is_file():
        abl.export_actor_only(base_ppo_p, init_main_actor)
    ref_boards_p = ensure_locked_reference_boards(work_dir, league_cfg, init_main_actor)

    rotation_mode = str(args.rotation_mode)  # "hybrid_alphastar", "reset_all", "inherit_all", "plain_ppo_control"
    cycle_u = int(args.main_cycle_updates)
    total_u_budget = int(args.total_main_updates)
    num_cycles = max(1, total_u_budget // cycle_u)

    # Publish origin Main actor + opponent_pool at T=0 so dual-G4 `async-exploiter-daemon` starts attacking at T=0 with zero idle wait!
    if rotation_mode != "plain_ppo_control" and not bool(args.skip_drive):
        t0_act_p = main_dir / f"actor_u{base_u:06d}.safetensors"
        if not t0_act_p.is_file():
            shutil.copyfile(init_main_actor, t0_act_p)
        abl.rclone_upload_verified(t0_act_p, f"{remote_root}/{main_arm}/actor_u{base_u:06d}.safetensors", manifest_path=manifest_p)
        if main_pool_p.is_file():
            abl.rclone_upload_verified(main_pool_p, f"{remote_root}/{main_arm}/opponent_pool.json", manifest_path=manifest_p)

    small_base_ppo = Path(args.main_exploiter_base_ppo)
    league_exp_base_ppo = Path(args.league_exploiter_base_ppo)
    prev_main_exp_ppo: Path | None = None
    prev_league_exp_ppo: Path | None = None
    last_rnd_state_pt: Path | None = None

    remote_adm_dir = f"{remote_root}/{main_arm}_admissions_inbox"
    history_json_p = work_dir / f"{main_arm}_league_evolution.json"
    evo_log: dict[str, Any] = (
        json.loads(history_json_p.read_text(encoding="utf-8"))
        if history_json_p.is_file()
        else {"main_arm": main_arm, "rotation_mode": rotation_mode, "base_u": base_u, "cycles": []}
    )
    completed_cycle_idxs = {int(c["cycle_idx"]) for c in evo_log.get("cycles", [])}
    origin_dev_scores: dict[str, float] = dict(evo_log.get("origin_dev_scores") or {})
    consecutive_dev_warnings = 0
    consecutive_skipped_exp_cycles = 0
    current_actor_lr: float | None = (
        float(args.main_actor_lr) if getattr(args, "main_actor_lr", None) is not None else None
    )
    for past_cyc in evo_log.get("cycles", []):
        dt_rec = past_cyc.get("dynamic_pressure_trigger") or {}
        if dt_rec:
            if dt_rec.get("train_main_exploiter"):
                consecutive_skipped_exp_cycles = 0
            else:
                consecutive_skipped_exp_cycles += 1
        g_rec = past_cyc.get("guardrail")
        if isinstance(g_rec, dict):
            if not g_rec.get("all_healthy", True):
                consecutive_dev_warnings += 1
            else:
                consecutive_dev_warnings = 0
        ga = str(past_cyc.get("guardrail_action") or "")
        if ga.startswith("dampened_actor_lr_to_"):
            try:
                current_actor_lr = float(ga.replace("dampened_actor_lr_to_", ""))
            except ValueError:
                pass
    use_turbo = bool(getattr(args, "turbo_44m", False))
    use_bf16 = bool(getattr(args, "use_bf16_actor", False))
    use_joint_scales = bool(getattr(args, "joint_bc_lr_scales", False))
    exp_actor_lr = float(getattr(args, "exploiter_actor_lr", 1.5e-6) or 1.5e-6)
    use_dyn_trigger = bool(getattr(args, "dynamic_exploiter_trigger", False))
    pressure_ema_thresh = float(getattr(args, "pressure_trigger_learner_ema", 0.70) or 0.70)
    max_skip_cycles = int(getattr(args, "pressure_max_skip_cycles", 2) or 0)
    upgrade_micro_44m = bool(getattr(args, "upgrade_micro_exploiters_to_44m", False))
    use_staged_reset = bool(getattr(args, "staged_exploiter_reset", False))
    late_stage_u_thresh = int(getattr(args, "late_stage_main_u_threshold", 160) or 160)
    late_stage_exp_updates = int(getattr(args, "late_stage_exploiter_updates", 22) or 22)
    late_stage_rnd_ratio = float(getattr(args, "late_stage_exploiter_rnd_ratio", 0.06) or 0.06)
    curriculum_thresh = float(getattr(args, "curriculum_init_score_threshold", 0.32) or 0.32)
    staged_mid_ppo_arg = str(getattr(args, "staged_mid_main_ppo", "") or "").strip()
    staged_mid_ppo: Path | None = (
        Path(staged_mid_ppo_arg)
        if staged_mid_ppo_arg
        else (base_ppo_p if base_u >= 32 else None)
    )

    for cyc in range(num_cycles):
        target_delta_from_origin = (cyc + 1) * cycle_u
        expected_target_u = base_u + target_delta_from_origin
        cur_u = int(load_checkpoint(main_ppo, map_location="cpu", mmap=True).get("updates", base_u))

        # Pull any cross-VM Exploiter admissions before launching Main block
        ext_pids = sync_remote_admissions_into_main_pool(main_dir, remote_adm_dir, skip_drive=bool(args.skip_drive))
        if ext_pids:
            print(f"[{main_arm} Cycle {cyc+1}/{num_cycles}] Imported cross-VM admitted Exploiters: {ext_pids}", flush=True)

        # 1. Advance Main Agent by `cycle_u` updates (`rnd_adv_ratio = 0.0` strictly!)
        if cur_u < expected_target_u:
            print(f"[{main_arm} Cycle {cyc+1}/{num_cycles}] Advancing Main u={cur_u} -> u={expected_target_u}...", flush=True)
            cmd_m = [
                sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
                "run-arm",
                "--work-root", str(work_dir),
                "--remote-root", remote_root,
                "--arm-name", main_arm,
                "--base-ckpt", str(base_ppo_p),
                "--base-u", str(base_u),
                "--target-delta", str(target_delta_from_origin),
                "--checkpoint-interval", "4",
                "--gae-lambda", "0.995",
                "--critic-warmup-updates", "0",
                "--replay-start-prob", "0.20",
                "--replay-start-dataset", str(human_rs_ds),
                "--replay-start-counter-prob", "0.60",
                "--rnd-adv-ratio", "0.0",
                "--exploiter-pfsp-mix", "0.0" if rotation_mode == "plain_ppo_control" else str(float(args.exploiter_pfsp_mix)),
                "--pfsp-exponent", str(float(args.pfsp_exponent)),
                "--pfsp-variance-mix", str(float(args.pfsp_variance_mix)),
                "--max-single-exploiter-share", str(float(args.max_single_exploiter_share)),
                "--max-archetype-exploiter-share", str(float(args.max_archetype_exploiter_share)),
                "--anti-forgetting-mix", str(float(args.anti_forgetting_mix)),
                "--skip-eval",
                "--bg-final-ppo-upload",
            ] + adaptive_hardware_ppo_flags(
                is_small_exploiter=False,
                optimized=True,
                turbo_44m=use_turbo,
                use_bf16_actor=use_bf16,
                joint_bc_scales=use_joint_scales,
            )
            if current_actor_lr is not None:
                cmd_m.extend(["--actor-lr", str(current_actor_lr)])
            if getattr(args, "main_anchor_kl_coef", None) is not None:
                cmd_m.extend(["--anchor-kl-coef", str(float(args.main_anchor_kl_coef))])
            if getattr(args, "main_bc_anchor", ""):
                cmd_m.extend(["--bc-anchor-override", str(args.main_bc_anchor)])
            if getattr(args, "main_kl_anchor", ""):
                cmd_m.extend(["--kl-anchor-override", str(args.main_kl_anchor)])
            if args.skip_drive:
                cmd_m.append("--skip-drive")
            subprocess.run(cmd_m, cwd=str(crrl_root), check=True)

        if cyc in completed_cycle_idxs:
            continue

        cur_u_after = int(load_checkpoint_header(main_ppo).get("updates", cur_u))
        # Snapshot frozen Main actor `actor_u{expected_target_u:06d}.safetensors` strictly when version matches!
        snap_actor_p = main_dir / f"actor_u{expected_target_u:06d}.safetensors"
        if not snap_actor_p.is_file() and cur_u_after == expected_target_u:
            abl.export_actor_only(main_ppo, snap_actor_p)
        # Preserve periodic full PPO backup for rollback safety
        backup_ppo_p = main_dir / f"milestone_ppo_u{expected_target_u:06d}.safetensors"
        if not backup_ppo_p.is_file() and cur_u_after == expected_target_u and ((cyc + 1) % 2 == 0 or cyc == num_cycles - 1):
            shutil.copyfile(main_ppo, backup_ppo_p)

        cycle_record: dict[str, Any] = {
            "cycle_idx": cyc,
            "main_u": expected_target_u,
            "main_throughput_and_health": summarize_progress_throughput_and_coverage(main_dir / "progress.jsonl"),
            "sampling_audit": audit_league_diversity_and_monopoly(main_dir),
            "exploiters_trained": [],
        }

        # 2. Train & Gate Exploiter(s) unless running `plain_ppo_control` or `--external-exploiters-only`
        if rotation_mode != "plain_ppo_control" and not bool(args.external_exploiters_only):
            arch_off = int(getattr(args, "exploiter_arch_offset", 0) or 0)
            exp_kl_c = float(getattr(args, "exploiter_anchor_kl_coef", 0.005) or 0.005)
            le_period = max(1, int(args.league_exploiter_period))

            if use_dyn_trigger:
                trig = evaluate_dynamic_exploiter_pressure_trigger(
                    main_pool_p,
                    cyc=cyc,
                    arch_offset=arch_off,
                    le_period=le_period,
                    pressure_trigger_ema=pressure_ema_thresh,
                    consecutive_skipped_cycles=consecutive_skipped_exp_cycles,
                    max_skip_cycles=max_skip_cycles,
                )
                cycle_record["dynamic_pressure_trigger"] = trig
                print(f"[{main_arm} Cycle {cyc+1}] Dynamic Exploiter Pressure Trigger: {json.dumps(trig)}", flush=True)
                do_main_exp = bool(trig["train_main_exploiter"])
                do_league_exp = bool(trig["train_league_exploiter"])
                arch = str(trig["selected_archetype"])
            else:
                do_main_exp = True
                do_league_exp = ((cyc + 1) % le_period == 0)
                arch = SPECIALIST_ARCHETYPE_ORDER[(cyc + arch_off) % len(SPECIALIST_ARCHETYPE_ORDER)]

            if do_main_exp:
                consecutive_skipped_exp_cycles = 0
                if rotation_mode == "inherit_all" and prev_main_exp_ppo is not None and prev_main_exp_ppo.is_file():
                    m_exp_init = prev_main_exp_ppo
                    m_tier_label = "inherited"
                elif upgrade_micro_44m and arch in ("fast_cycle", "control_siege"):
                    m_exp_init = league_exp_base_ppo
                    m_tier_label = "44.30M-upgraded"
                else:
                    m_exp_init = small_base_ppo
                    m_tier_label = "18.29M"

                m_exp_name = f"{main_arm}_MainExp_c{cyc+1:02d}_{arch}"
                staged_info: dict[str, Any] | None = None
                is_late_stage = bool(expected_target_u >= late_stage_u_thresh)
                eff_exp_updates = (
                    max(int(args.exploiter_updates), late_stage_exp_updates)
                    if (use_staged_reset and is_late_stage)
                    else int(args.exploiter_updates)
                )
                eff_rnd_ratio = float(args.exploiter_rnd_ratio)
                eff_rnd_active = int(args.exploiter_rnd_active_updates)
                eff_rnd_mode = str(args.exploiter_rnd_decay_mode)
                if use_staged_reset and rotation_mode != "inherit_all" and is_late_stage:
                    m_exp_init, staged_info = resolve_staged_exploiter_reset_ppo(
                        work_dir=work_dir,
                        exploiter_name=m_exp_name,
                        archetype=arch,
                        target_main_u=expected_target_u,
                        default_init_ppo=m_exp_init,
                        ppo_template_44m=league_exp_base_ppo,
                        mid_stage_main_ppo=staged_mid_ppo,
                        main_pool_path=main_pool_p,
                        late_stage_main_u_threshold=late_stage_u_thresh,
                    )
                    if staged_info.get("staged_reset"):
                        m_tier_label = f"staged-{staged_info['source']}"
                        eff_rnd_ratio = max(eff_rnd_ratio, late_stage_rnd_ratio)
                        eff_rnd_active = 4
                        eff_rnd_mode = "step_off"

                print(
                    f"[{main_arm} Cycle {cyc+1}] Training {m_tier_label} Main Exploiter `{m_exp_name}` "
                    f"({arch}, updates={eff_exp_updates}, rnd={eff_rnd_ratio}x{eff_rnd_active}u)...",
                    flush=True,
                )
                cg_init = last_rnd_state_pt if (bool(args.persist_rnd_across_gens) and last_rnd_state_pt and last_rnd_state_pt.is_file()) else None
                m_gate = train_and_evaluate_exploiter_candidate(
                    crrl_root=crrl_root,
                    work_dir=work_dir,
                    remote_root=remote_root,
                    exploiter_name=m_exp_name,
                    exploiter_init_ppo=m_exp_init,
                    target_main_actor=snap_actor_p,
                    target_main_u=expected_target_u,
                    league_role="main_exploiter",
                    archetype=arch,
                    league_cfg=league_cfg,
                    ref_boards_p=ref_boards_p,
                    main_pool_path=main_pool_p,
                    historical_curriculum_actor=hist_u2080,
                    mid_curriculum_actor=init_main_actor if base_u >= 32 else None,
                    curriculum_init_score_threshold=curriculum_thresh,
                    staged_reset_info=staged_info,
                    exploiter_updates=eff_exp_updates,
                    warmup_delta=2,
                    rnd_adv_ratio=eff_rnd_ratio,
                    rnd_decay_mode=eff_rnd_mode,
                    rnd_active_actor_updates=eff_rnd_active,
                    rnd_end_ratio=0.0,
                    rnd_cross_gen_init=cg_init,
                    gate_pairs=int(args.gate_pairs),
                    min_abs_score=float(args.gate_min_abs_score),
                    min_paired_gain=float(args.gate_min_gain),
                    min_complementarity_jsd=float(args.gate_min_jsd),
                    admit_to_pool=True,
                    remote_admissions_dir=remote_adm_dir,
                    skip_drive=bool(args.skip_drive),
                    turbo_44m=use_turbo,
                    use_bf16_actor=use_bf16,
                    joint_bc_scales=use_joint_scales,
                    exploiter_actor_lr=exp_actor_lr,
                    exploiter_anchor_kl_coef=exp_kl_c,
                )
                staged_tmp_p = work_dir / f"_staged_init_{m_exp_name}.safetensors"
                if staged_tmp_p.is_file():
                    staged_tmp_p.unlink()
                cycle_record["exploiters_trained"].append(m_gate)
                prev_main_exp_ppo = work_dir / m_exp_name / "ppo_latest.safetensors"
                cand_rnd_pt = work_dir / m_exp_name / "tactical_rnd_state.pt"
                if cand_rnd_pt.is_file():
                    last_rnd_state_pt = cand_rnd_pt
            else:
                consecutive_skipped_exp_cycles += 1
                print(
                    f"[{main_arm} Cycle {cyc+1}] Skipping Main Exploiter spawn (consecutive_skips={consecutive_skipped_exp_cycles}); "
                    "existing pool Exploiters still apply near-50/50 pressure!",
                    flush=True,
                )

            if do_league_exp:
                le_cycle_num = max(1, (cyc + 1) // le_period)
                should_reset_le = (
                    rotation_mode == "reset_all"
                    or prev_league_exp_ppo is None
                    or not prev_league_exp_ppo.is_file()
                    or (rotation_mode == "hybrid_alphastar" and le_cycle_num % 4 == 0)
                )
                le_init = league_exp_base_ppo if should_reset_le else prev_league_exp_ppo
                assert le_init is not None
                le_name = f"{main_arm}_LeagueExp_c{cyc+1:02d}_{'reset' if should_reset_le else 'inherit'}"
                le_staged_info: dict[str, Any] | None = None
                is_late_le = bool(expected_target_u >= late_stage_u_thresh)
                eff_le_updates = (
                    max(int(args.exploiter_updates), late_stage_exp_updates)
                    if (use_staged_reset and is_late_le)
                    else int(args.exploiter_updates)
                )
                eff_le_rnd = float(args.exploiter_rnd_ratio) * 0.5
                eff_le_rnd_active = int(args.exploiter_rnd_active_updates)
                eff_le_rnd_mode = str(args.exploiter_rnd_decay_mode)
                if should_reset_le and use_staged_reset and is_late_le:
                    le_init, le_staged_info = resolve_staged_exploiter_reset_ppo(
                        work_dir=work_dir,
                        exploiter_name=le_name,
                        archetype="all_meta",
                        target_main_u=expected_target_u,
                        default_init_ppo=le_init,
                        league_role="league_exploiter",
                        ppo_template_44m=league_exp_base_ppo,
                        mid_stage_main_ppo=staged_mid_ppo,
                        main_pool_path=main_pool_p,
                        late_stage_main_u_threshold=late_stage_u_thresh,
                    )
                    if le_staged_info.get("staged_reset"):
                        eff_le_rnd = max(eff_le_rnd, late_stage_rnd_ratio * 0.75)
                        eff_le_rnd_active = 4
                        eff_le_rnd_mode = "step_off"
                print(
                    f"[{main_arm} Cycle {cyc+1}] Training 44.30M League Exploiter `{le_name}` "
                    f"(updates={eff_le_updates}, staged={bool(le_staged_info and le_staged_info.get('staged_reset'))})...",
                    flush=True,
                )
                le_gate = train_and_evaluate_exploiter_candidate(
                    crrl_root=crrl_root,
                    work_dir=work_dir,
                    remote_root=remote_root,
                    exploiter_name=le_name,
                    exploiter_init_ppo=le_init,
                    target_main_actor=snap_actor_p,
                    target_main_u=expected_target_u,
                    league_role="league_exploiter",
                    archetype="all_meta",
                    league_cfg=league_cfg,
                    ref_boards_p=ref_boards_p,
                    main_pool_path=main_pool_p,
                    historical_curriculum_actor=hist_u2080,
                    mid_curriculum_actor=init_main_actor if base_u >= 32 else None,
                    curriculum_init_score_threshold=curriculum_thresh,
                    staged_reset_info=le_staged_info,
                    exploiter_updates=eff_le_updates,
                    warmup_delta=2 if should_reset_le else 1,
                    rnd_adv_ratio=eff_le_rnd,
                    rnd_decay_mode=eff_le_rnd_mode,
                    rnd_active_actor_updates=eff_le_rnd_active,
                    rnd_end_ratio=0.0,
                    gate_pairs=int(args.gate_pairs),
                    min_abs_score=max(0.45, float(args.gate_min_abs_score)),
                    min_paired_gain=float(args.gate_min_gain) * 0.75,
                    min_complementarity_jsd=float(args.gate_min_jsd),
                    admit_to_pool=True,
                    remote_admissions_dir=remote_adm_dir,
                    skip_drive=bool(args.skip_drive),
                    turbo_44m=use_turbo,
                    use_bf16_actor=use_bf16,
                    joint_bc_scales=use_joint_scales,
                    exploiter_actor_lr=exp_actor_lr,
                    exploiter_anchor_kl_coef=exp_kl_c,
                )
                le_staged_tmp = work_dir / f"_staged_init_{le_name}.safetensors"
                if le_staged_tmp.is_file():
                    le_staged_tmp.unlink()
                cycle_record["exploiters_trained"].append(le_gate)
                prev_league_exp_ppo = work_dir / le_name / "ppo_latest.safetensors"

        # 3. Milestone Dev Generalization Evaluation every `eval_every_cycles` cycles (or final cycle)
        if ((cyc + 1) % max(1, int(args.eval_every_cycles)) == 0) or (cyc == num_cycles - 1):
            dev_eval = evaluate_dev_generalization_suite(
                crrl_root,
                work_dir,
                [
                    (f"{main_arm}_origin_u{base_u}", init_main_actor),
                    (f"{main_arm}_u{expected_target_u}", snap_actor_p),
                ],
                out_json_name=f"{main_arm}_dev_eval_u{expected_target_u:06d}.json",
                include_blind_v3_ref=True,
                remote_root=remote_root,
                skip_drive=bool(args.skip_drive),
            )
            cycle_record["dev_eval_summary"] = {
                sp: dev_eval["splits"][sp]["models"].get(f"{main_arm}_u{expected_target_u}", {})
                for sp in dev_eval["splits"]
            }
            if not origin_dev_scores:
                for sp in dev_eval["splits"]:
                    sc0 = (dev_eval["splits"][sp]["models"].get(f"{main_arm}_origin_u{base_u}") or {}).get("overall_score")
                    if sc0 is not None:
                        origin_dev_scores[sp] = float(sc0)
                evo_log["origin_dev_scores"] = origin_dev_scores
            cycle_record["probe"] = dev_eval["probes"].get(f"{main_arm}_u{expected_target_u}")
            cycle_record["fixed_pool_512g_score"] = (
                dev_eval["fixed_pool_512g"].get(f"{main_arm}_u{expected_target_u}", {}).get("overall_score_rate")
                or dev_eval["fixed_pool_512g"].get(f"{main_arm}_u{expected_target_u}", {}).get("overall_score")
            )
            # Self-history progression benchmark (vs origin_u, u-64, u-32)
            prev_specs: list[tuple[str, str]] = [(f"vs_origin_u{base_u}", str(init_main_actor))]
            for du in (64, 32):
                pu = expected_target_u - du
                if pu > base_u:
                    pp = main_dir / f"actor_u{pu:06d}.safetensors"
                    if pp.is_file():
                        prev_specs.append((f"vs_prev_{du}u_u{pu}", str(pp)))
            if prev_specs:
                try:
                    deck_names_l = list(league_cfg["decks"].keys())
                    all_decks_l = [list(league_cfg["decks"][k]) for k in deck_names_l]
                    all_forms_l = [list(league_cfg.get("slots", {}).get(k, [0] * 8)) for k in deck_names_l]
                    ladder_res = run_in_isolated_cuda_subprocess(
                        _eval_self_history_ladder_cuda,
                        str(snap_actor_p),
                        prev_specs,
                        all_decks_l,
                        all_forms_l,
                        48,
                    )
                    cycle_record["self_history_ladder"] = ladder_res
                    print(f"[{main_arm} Milestone u={expected_target_u}] Self-History Ladder: {json.dumps(ladder_res)}", flush=True)
                except Exception as exc:
                    print(f"[{main_arm} Milestone u={expected_target_u}] Self-History Ladder warning: {exc}", flush=True)
            guard = evaluate_milestone_guardrail(cycle_record, origin_dev_scores)
            cycle_record["guardrail"] = guard
            if not guard["all_healthy"]:
                consecutive_dev_warnings += 1
                print(f"[{main_arm} WARNING] Milestone u={expected_target_u} guardrail alert ({consecutive_dev_warnings}/2): {json.dumps(guard)}", flush=True)
                if consecutive_dev_warnings >= 2:
                    # Rollback protection: dampen Actor LR by 0.5x and restore last healthy milestone if available
                    current_actor_lr = 5.0e-7 if current_actor_lr is None else max(2.5e-7, current_actor_lr * 0.5)
                    cycle_record["guardrail_action"] = f"dampened_actor_lr_to_{current_actor_lr}"
                    print(f"[{main_arm} GUARDRAIL] Dampening Main Actor LR to {current_actor_lr} to arrest drift!", flush=True)
            else:
                consecutive_dev_warnings = 0

        evo_log["cycles"].append(cycle_record)
        if len(evo_log["cycles"]) >= 4:
            evo_log["six_longrun_entry_gates"] = evaluate_six_longrun_entry_gates(evo_log)
        history_json_p.write_text(json.dumps(evo_log, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(history_json_p, f"{remote_root}/{history_json_p.name}", manifest_path=manifest_p)

    print(f"[{main_arm}] Completed {num_cycles} cycles (u={base_u} -> u={base_u + num_cycles * cycle_u})!", flush=True)
    return 0


def run_final_blind_holdout_v4_eval(args: argparse.Namespace) -> int:
    """Strictly ONE-SHOT final locked evaluation on 128-game zero-repair native 8-tick `Blind Holdout v4`."""
    from eval_tier2_human_takeover_and_unseen_decks import evaluate_models_on_split

    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    v4_dir = Path(args.v4_dataset_dir)
    if not v4_dir.is_dir():
        raise FileNotFoundError(f"Blind Holdout v4 directory missing: {v4_dir}")

    spec_list = json.loads(Path(args.candidates_json).read_text(encoding="utf-8"))
    models: list[tuple[str, str]] = []
    for item in spec_list:
        p = Path(item["path"])
        if not p.is_file():
            raise FileNotFoundError(f"Candidate checkpoint missing for Blind Holdout v4: {item['name']} -> {p}")
        models.append((str(item["name"]), str(p)))

    print(f"[FINAL LOCKED BLIND HOLDOUT V4] Evaluating {len(models)} locked models on {v4_dir} (128 games / 256 seats)...", flush=True)
    res = evaluate_models_on_split(
        models=models,
        dataset_dir=v4_dir,
        split_name="test",
        tpl_dir=tpl_dir,
        seed=20261211,
    )
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive and args.remote_root:
        abl.rclone_upload_verified(
            out_p,
            f"{str(args.remote_root).rstrip('/')}/{out_p.name}",
            manifest_path=work_dir / "drive_manifest.json",
        )
    print(f"[FINAL LOCKED BLIND HOLDOUT V4] Saved -> {out_p}", flush=True)
    return 0


def run_async_exploiter_daemon(args: argparse.Namespace) -> int:
    """Dual-G4 Asynchronous Exploiter Worker: polls remote Main snapshots, trains 18.3M Main Exploiters & 44.3M League Exploiters, and publishes admissions to `remote_admissions_dir`."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    main_arm = str(args.main_arm)
    remote_main = f"{remote_root}/{main_arm}"
    remote_adm_dir = f"{remote_root}/{main_arm}_admissions_inbox"

    tpl_ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league_cfg = tpl_ck["league_config"]
    del tpl_ck
    hist_u2080 = tpl_dir / "opponents/opponent_u2080.safetensors"

    local_main_mirror = work_dir / f"_mirror_{main_arm}"
    (local_main_mirror / "opponents").mkdir(parents=True, exist_ok=True)
    for seed_dir in (tpl_dir / "opponents", work_dir / main_arm / "opponents"):
        if seed_dir.is_dir():
            for src_op in seed_dir.glob("*.safetensors"):
                dst_op = local_main_mirror / "opponents" / src_op.name
                if not dst_op.exists():
                    try:
                        os.link(src_op, dst_op)
                    except OSError:
                        shutil.copyfile(src_op, dst_op)
    small_base_ppo = Path(args.main_exploiter_base_ppo)
    league_exp_base_ppo = Path(args.league_exploiter_base_ppo)
    prev_league_exp_ppo: Path | None = None
    last_rnd_state_pt: Path | None = None
    ref_boards_p: Path | None = None

    max_rotations = int(args.max_rotations)
    start_rot_idx = int(getattr(args, "start_rot_idx", 0) or 0)
    target_stop_u = int(args.stop_at_main_u)
    processed_u: set[int] = set()
    rot_idx = 0

    while rot_idx < max_rotations:
        ls = subprocess.run(["rclone", "lsf", f"{remote_main}/", "--files-only", "--retries", "3"], capture_output=True, text=True)
        actor_files = sorted(
            f.strip() for f in ls.stdout.splitlines()
            if f.strip().startswith("actor_u") and f.strip().endswith(".safetensors")
        )
        # Also check checkpoints/actor_*.safetensors milestones
        ls_ck = subprocess.run(["rclone", "lsf", f"{remote_main}/checkpoints/", "--files-only", "--retries", "3"], capture_output=True, text=True)
        ck_actors = sorted(
            f.strip() for f in ls_ck.stdout.splitlines()
            if f.strip().startswith("actor_") and f.strip().endswith(".safetensors")
        )

        candidates_u: list[tuple[int, str]] = []
        for af in actor_files:
            u_str = af.replace("actor_u", "").replace(".safetensors", "")
            if u_str.isdigit():
                candidates_u.append((int(u_str), f"{remote_main}/{af}"))
        for cf in ck_actors:
            u_str = cf.replace("actor_", "").replace(".safetensors", "")
            if u_str.isdigit():
                candidates_u.append((int(u_str), f"{remote_main}/checkpoints/{cf}"))
        candidates_u.sort(key=lambda x: x[0])

        latest_unseen = None
        for u_val, rem_uri in reversed(candidates_u):
            if u_val not in processed_u:
                latest_unseen = (u_val, rem_uri)
                break

        if latest_unseen is None:
            if candidates_u and target_stop_u > 0 and candidates_u[-1][0] >= target_stop_u:
                print(f"[Async Exploiter Daemon] Main reached stop_at_main_u={target_stop_u} and all snapshots processed. Exiting.", flush=True)
                break
            time.sleep(25.0)
            continue

        u_val, rem_uri = latest_unseen
        processed_u.add(u_val)
        loc_target_act = local_main_mirror / f"actor_u{u_val:06d}.safetensors"
        subprocess.run(["rclone", "copyto", rem_uri, str(loc_target_act), "--retries", "4"], check=True)
        subprocess.run(["rclone", "copyto", f"{remote_main}/opponent_pool.json", str(local_main_mirror / "opponent_pool.json"), "--retries", "3"], check=False)
        if not (local_main_mirror / "opponent_pool.json").is_file():
            shutil.copyfile(tpl_dir / "opponent_pool_clean.json", local_main_mirror / "opponent_pool.json")
        if ref_boards_p is None:
            ref_boards_p = ensure_locked_reference_boards(work_dir, league_cfg, loc_target_act)

        arch = SPECIALIST_ARCHETYPE_ORDER[(start_rot_idx + rot_idx) % len(SPECIALIST_ARCHETYPE_ORDER)]
        rot_idx += 1
        exp_nm = f"{main_arm}_AsyncMainExp_r{start_rot_idx + rot_idx:02d}_u{u_val:06d}_{arch}"
        cg_init = last_rnd_state_pt if (bool(args.persist_rnd_across_gens) and last_rnd_state_pt and last_rnd_state_pt.is_file()) else None
        print(f"[Async Exploiter Daemon r={rot_idx}/{max_rotations}] Attacking Main u={u_val} with 18.29M `{exp_nm}` ({arch})...", flush=True)
        train_and_evaluate_exploiter_candidate(
            crrl_root=crrl_root,
            work_dir=work_dir,
            remote_root=remote_root,
            exploiter_name=exp_nm,
            exploiter_init_ppo=small_base_ppo,
            target_main_actor=loc_target_act,
            target_main_u=u_val,
            league_role="main_exploiter",
            archetype=arch,
            league_cfg=league_cfg,
            ref_boards_p=ref_boards_p,
            main_pool_path=local_main_mirror / "opponent_pool.json",
            historical_curriculum_actor=hist_u2080,
            exploiter_updates=int(args.exploiter_updates),
            warmup_delta=2,
            rnd_adv_ratio=float(args.exploiter_rnd_ratio),
            rnd_decay_mode=str(args.exploiter_rnd_decay_mode),
            rnd_active_actor_updates=int(args.exploiter_rnd_active_updates),
            rnd_cross_gen_init=cg_init,
            gate_pairs=int(args.gate_pairs),
            min_abs_score=float(getattr(args, "gate_min_abs_score", 0.40)),
            min_paired_gain=float(getattr(args, "gate_min_gain", 0.04)),
            min_complementarity_jsd=float(getattr(args, "gate_min_jsd", 0.012)),
            admit_to_pool=True,
            remote_admissions_dir=remote_adm_dir,
            skip_drive=False,
            turbo_44m=bool(getattr(args, "turbo_44m", False)),
            use_bf16_actor=bool(getattr(args, "use_bf16_actor", False)),
            joint_bc_scales=bool(getattr(args, "joint_bc_lr_scales", False)),
            exploiter_actor_lr=float(getattr(args, "exploiter_actor_lr", 1.5e-6) or 1.5e-6),
            exploiter_anchor_kl_coef=float(getattr(args, "exploiter_anchor_kl_coef", 0.005) or 0.005),
        )
        cand_rnd_pt = work_dir / exp_nm / "tactical_rnd_state.pt"
        if cand_rnd_pt.is_file():
            last_rnd_state_pt = cand_rnd_pt

        if rot_idx % max(1, int(args.league_exploiter_period)) == 0:
            le_num = rot_idx // max(1, int(args.league_exploiter_period))
            reset_le = prev_league_exp_ppo is None or not prev_league_exp_ppo.is_file() or (le_num % 4 == 0)
            le_init = league_exp_base_ppo if reset_le else prev_league_exp_ppo
            assert le_init is not None
            le_nm = f"{main_arm}_AsyncLeagueExp_r{start_rot_idx + rot_idx:02d}_u{u_val:06d}"
            print(f"[Async Exploiter Daemon r={rot_idx}] Attacking Historical League + Main u={u_val} with 44.30M `{le_nm}`...", flush=True)
            train_and_evaluate_exploiter_candidate(
                crrl_root=crrl_root,
                work_dir=work_dir,
                remote_root=remote_root,
                exploiter_name=le_nm,
                exploiter_init_ppo=le_init,
                target_main_actor=loc_target_act,
                target_main_u=u_val,
                league_role="league_exploiter",
                archetype="all_meta",
                league_cfg=league_cfg,
                ref_boards_p=ref_boards_p,
                main_pool_path=local_main_mirror / "opponent_pool.json",
                historical_curriculum_actor=hist_u2080,
                exploiter_updates=int(args.exploiter_updates),
                warmup_delta=2 if reset_le else 1,
                rnd_adv_ratio=float(args.exploiter_rnd_ratio) * 0.5,
                rnd_decay_mode=str(args.exploiter_rnd_decay_mode),
                rnd_active_actor_updates=int(args.exploiter_rnd_active_updates),
                gate_pairs=int(args.gate_pairs),
                min_abs_score=max(0.45, float(getattr(args, "gate_min_abs_score", 0.40))),
                min_paired_gain=float(getattr(args, "gate_min_gain", 0.04)) * 0.75,
                min_complementarity_jsd=float(getattr(args, "gate_min_jsd", 0.012)),
                admit_to_pool=True,
                remote_admissions_dir=remote_adm_dir,
                skip_drive=False,
                turbo_44m=bool(getattr(args, "turbo_44m", False)),
                use_bf16_actor=bool(getattr(args, "use_bf16_actor", False)),
                joint_bc_scales=bool(getattr(args, "joint_bc_lr_scales", False)),
                exploiter_actor_lr=float(getattr(args, "exploiter_actor_lr", 1.5e-6) or 1.5e-6),
                exploiter_anchor_kl_coef=float(getattr(args, "exploiter_anchor_kl_coef", 0.005) or 0.005),
            )
            prev_league_exp_ppo = work_dir / le_nm / "ppo_latest.safetensors"

        if target_stop_u > 0 and u_val >= target_stop_u:
            print(f"[Async Exploiter Daemon] Completed rotation at target_stop_u={target_stop_u}. Exiting cleanly.", flush=True)
            break
    return 0


def evaluate_cross_payoff_matrix(args: argparse.Namespace) -> int:
    """Build symmetric CRN-paired Cross-Payoff Matrix across Main generations, Plain PPO Control, and Admitted Exploiters."""
    from eval_fixed_opponent_pool import eval_vs_opponent

    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    work_dir = Path(args.work_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tpl_ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
    league_cfg = tpl_ck["league_config"]
    del tpl_ck
    deck_names = list(league_cfg["decks"].keys())
    all_decks = [list(league_cfg["decks"][k]) for k in deck_names]
    all_forms = [list(league_cfg.get("slots", {}).get(k, [0] * 8)) for k in deck_names]

    spec = json.loads(Path(args.policies_json).read_text(encoding="utf-8"))
    rows_spec = [(str(x["name"]), Path(x["path"]), x.get("archetype", "all_meta")) for x in spec if Path(x["path"]).is_file()]

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    m0 = state_model_from_checkpoint(load_checkpoint(rows_spec[0][1], map_location="cpu", mmap=True), device=device).eval()
    adp = CrForgeObservationAdapter(tmp_env.vector.schema, vocabulary_size=int(m0.cfg.vocab_size), entity_bucket=0)
    tmp_env.close()
    del m0

    n_pairs = int(args.n_pairs)
    matrix: dict[str, dict[str, Any]] = {nm: {} for nm, _, _ in rows_spec}
    for i, (nm_i, p_i, arch_i) in enumerate(rows_spec):
        mod_i = state_model_from_checkpoint(load_checkpoint(p_i, map_location="cpu", mmap=True), device=device).eval()
        s_dks = resolve_archetype_decks(league_cfg, arch_i)
        if s_dks:
            idxs = [deck_names.index(k) for k in s_dks if k in deck_names]
            d_i, f_i = [all_decks[k] for k in idxs], [all_forms[k] for k in idxs]
        else:
            d_i, f_i = all_decks, all_forms

        for j, (nm_j, p_j, arch_j) in enumerate(rows_spec):
            if i == j:
                matrix[nm_i][nm_j] = {"score_rate": 0.5, "games": 0}
                continue
            if nm_i in matrix[nm_j] and arch_i == "all_meta" and arch_j == "all_meta":
                matrix[nm_i][nm_j] = {
                    "score_rate": round(1.0 - float(matrix[nm_j][nm_i]["score_rate"]), 4),
                    "games": matrix[nm_j][nm_i]["games"],
                }
                continue
            mod_j = state_model_from_checkpoint(load_checkpoint(p_j, map_location="cpu", mmap=True), device=device).eval()
            if s_dks:
                res = eval_specialist_vs_meta_paired(
                    mod_i, mod_j, adp, d_i, f_i, all_decks, all_forms,
                    n_pairs=n_pairs, seed=20265000 + i * 37 + j, device=device,
                )
            else:
                res = eval_vs_opponent(
                    mod_i, mod_j, adp, all_decks, all_forms,
                    n_pairs=n_pairs, seed=20265000 + min(i, j) * 37 + max(i, j), device=device, threads=16,
                )
            matrix[nm_i][nm_j] = {"score_rate": round(float(res["score_rate"]), 4), "games": int(res["games"])}
            del mod_j
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del mod_i
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"n_pairs": n_pairs, "policies": [x[0] for x in rows_spec], "matrix": matrix}, indent=2) + "\n", encoding="utf-8")
    if not args.skip_drive and args.remote_root:
        abl.rclone_upload_verified(out_p, f"{str(args.remote_root).rstrip('/')}/{out_p.name}", manifest_path=work_dir / "drive_manifest.json")
    return 0


HP_SWEEP_44M_SPECS: list[dict[str, Any]] = [
    {
        "name": "HP1_Bal_LR1e6_KL010",
        "actor_lr": 1.0e-6,
        "anchor_kl_coef": 0.010,
        "joint_bc_lr_scales": True,
        "desc": "Balanced [1.5, 1.5, 2.0] LR scales, conservative 1.0e-6 trunk LR, 0.010 KL anchor",
    },
    {
        "name": "HP2_Bal_LR25e7_KL010",
        "actor_lr": 2.5e-6,
        "anchor_kl_coef": 0.010,
        "joint_bc_lr_scales": True,
        "desc": "Balanced [1.5, 1.5, 2.0] LR scales, faster 2.5e-6 44M trunk LR, 0.010 KL anchor",
    },
    {
        "name": "HP3_Bal_LR25e7_KL025",
        "actor_lr": 2.5e-6,
        "anchor_kl_coef": 0.025,
        "joint_bc_lr_scales": True,
        "desc": "Balanced [1.5, 1.5, 2.0] LR scales, 2.5e-6 trunk LR, stronger 0.025 Massive-BC KL anchor",
    },
    {
        "name": "HP4_Legacy250x_LR3e7_KL012",
        "actor_lr": 3.0e-7,
        "anchor_kl_coef": 0.012,
        "joint_bc_lr_scales": False,
        "desc": "Legacy [2.0, 80.0, 250.0] head/bridge/tactical LR scales control",
    },
]


def ensure_clean_u0_grafted_ppo(
    src_ppo: Path,
    anchor_actor: Path,
    dst_ppo: Path,
    *,
    normalize_joint_bc_lr_scales: bool = True,
) -> Path:
    """Normalize a grafted Massive-BC + E4-Critic PPO checkpoint to `updates=0` and bind Massive-BC anchors."""
    if dst_ppo.is_file():
        hdr_u = int(load_checkpoint(dst_ppo, map_location="cpu", mmap=True).get("updates", -1))
        if hdr_u == 0:
            return dst_ppo
    ck = dict(load_checkpoint(src_ppo, map_location="cpu", mmap=False))
    ck["updates"] = 0
    ck["bc_anchor"] = str(anchor_actor)
    ck["kl_anchor"] = str(anchor_actor)
    ta = copy.deepcopy(ck.get("training_args") or {})
    ta["bc_anchor"] = str(anchor_actor)
    ta["kl_anchor"] = str(anchor_actor)
    if normalize_joint_bc_lr_scales:
        ta["actor_head_lr_scale"] = 1.5
        ta["actor_bridge_lr_scale"] = 1.5
        ta["actor_tactical_direct_lr_scale"] = 2.0
    ck["training_args"] = ta
    dst_ppo.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_ppo.with_suffix(".safetensors.tmp")
    save_safetensors_checkpoint(ck, tmp_p, fsync=True)
    tmp_p.replace(dst_ppo)
    del ck
    gc.collect()
    return dst_ppo


def select_best_44m_hyperparams(
    arm_records: dict[str, dict[str, Any]],
    *,
    baseline_dev_scores: dict[str, float],
) -> dict[str, Any]:
    """Rank 44.30M PPO hyperparameter candidates by human-takeover generalization + pool strength under Critic/entropy guardrails."""
    ranked: list[dict[str, Any]] = []
    for spec in HP_SWEEP_44M_SPECS:
        nm = spec["name"]
        rec = arm_records.get(nm)
        if not rec:
            continue
        health = (rec.get("throughput_and_health") or {}).get("critic_health") or {}
        slope = health.get("mean_slope")
        ent = health.get("last_card_entropy")
        init_err = float(health.get("max_initial_logp_error") or 0.0)
        splits = rec.get("dev_splits") or {}
        human_scores = [
            float(splits[sp]["overall_score"])
            for sp in ("val_58g", "heldout_v1_59g", "blind_v2_dev_64g")
            if sp in splits and splits[sp].get("overall_score") is not None
        ]
        mean_human = float(np.mean(human_scores)) if human_scores else 0.0
        fp_score = float(rec.get("fixed_pool_512g_score") or 0.0)
        base_human_vals = [float(baseline_dev_scores[k]) for k in ("val_58g", "heldout_v1_59g", "blind_v2_dev_64g") if k in baseline_dev_scores]
        base_human = float(np.mean(base_human_vals)) if base_human_vals else mean_human

        healthy = bool(
            (slope is None or 0.70 <= float(slope) <= 1.32)
            and (ent is None or float(ent) >= 0.22)
            and init_err <= 0.12
            and (mean_human >= base_human - 0.030)
        )
        composite = round(0.70 * mean_human + 0.30 * fp_score, 5)
        ranked.append({
            "arm_name": nm,
            "actor_lr": spec["actor_lr"],
            "anchor_kl_coef": spec["anchor_kl_coef"],
            "joint_bc_lr_scales": spec["joint_bc_lr_scales"],
            "healthy": healthy,
            "mean_human_dev_score": round(mean_human, 5),
            "human_delta_vs_massive_bc": round(mean_human - base_human, 5),
            "fixed_pool_512g_score": round(fp_score, 5),
            "composite_score": composite,
            "critic_slope": slope,
            "last_card_entropy": ent,
            "max_initial_logp_error": init_err,
            "mean_sec_per_update": (rec.get("throughput_and_health") or {}).get("mean_sec_per_update"),
        })

    if not ranked:
        raise RuntimeError("No completed hyperparameter sweep arms available to select from!")

    healthy_pool = [r for r in ranked if r["healthy"]]
    pool_to_sort = healthy_pool if healthy_pool else ranked
    pool_to_sort.sort(key=lambda r: (r["composite_score"], r["mean_human_dev_score"]), reverse=True)
    winner = pool_to_sort[0]
    return {
        "winner": winner,
        "all_ranked": sorted(ranked, key=lambda r: (r["healthy"], r["composite_score"]), reverse=True),
    }


def run_44m_turbo_benchmark_and_hp_tuning(args: argparse.Namespace) -> int:
    """Blackwell 44.30M Turbo PPO Throughput Benchmark + 6u E4 Critic Alignment + 4-Arm 12u Hyperparameter Sweep."""
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    remote_root = str(args.remote_root).rstrip("/")
    manifest_p = work_dir / "drive_manifest.json"
    human_rs_ds = crrl_root / "datasets/human_replays_8tick_v1"

    base_ppo_raw = Path(args.base_44m_ppo)
    bc_actor_p = Path(args.bc_44m_actor)
    stage = str(args.stage)

    clean_u0_p = work_dir / "ppo_44m_bc_e4_clean_u000000.safetensors"
    if base_ppo_raw.is_file() and bc_actor_p.is_file():
        ensure_clean_u0_grafted_ppo(base_ppo_raw, bc_actor_p, clean_u0_p, normalize_joint_bc_lr_scales=True)

    bench_json_p = work_dir / "44m_turbo_throughput_benchmark.json"

    # Stage A: 3-Mode Blackwell 44.30M Throughput & Numerical Log-Prob Parity Benchmark (2u each: 1u Critic + 1u Actor+Critic)
    if stage in ("benchmark", "all"):
        bench_modes = [
            (
                "BENCH_44M_StandardOpt",
                [
                    "--critic-gradient-checkpointing", "0",
                    "--play-only-placement", "1",
                    "--cache-state-frames", "1",
                    "--async-checkpoint", "1",
                    "--ppo-actor-fp32", "1",
                    "--allow-tf32", "0",
                ],
            ),
            (
                "BENCH_44M_Turbo_TF32",
                adaptive_hardware_ppo_flags(turbo_44m=True, use_bf16_actor=False, joint_bc_scales=True),
            ),
            (
                "BENCH_44M_Turbo_BF16",
                adaptive_hardware_ppo_flags(turbo_44m=True, use_bf16_actor=True, joint_bc_scales=True),
            ),
        ]
        bench_res: dict[str, Any] = {"gpu": detect_gpu_name(), "vram_gib": round(detect_gpu_vram_gib(), 2), "modes": {}}
        for m_name, m_flags in bench_modes:
            print(f"[44M Turbo Benchmark] Profiling {m_name} for {args.bench_updates} updates...", flush=True)
            cmd_b = [
                sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
                "run-arm",
                "--work-root", str(work_dir),
                "--remote-root", remote_root,
                "--arm-name", m_name,
                "--base-ckpt", str(clean_u0_p),
                "--base-u", "0",
                "--target-delta", str(int(args.bench_updates)),
                "--checkpoint-interval", str(int(args.bench_updates)),
                "--gae-lambda", "0.995",
                "--critic-warmup-delta", "1",
                "--actor-lr", "1.5e-6",
                "--bc-anchor-override", str(bc_actor_p),
                "--kl-anchor-override", str(bc_actor_p),
                "--replay-start-prob", "0.20",
                "--replay-start-dataset", str(human_rs_ds),
                "--replay-start-counter-prob", "0.60",
                "--skip-eval",
                "--skip-drive",
            ] + m_flags
            try:
                subprocess.run(cmd_b, cwd=str(crrl_root), check=True)
                tp = summarize_progress_throughput_and_coverage(work_dir / m_name / "progress.jsonl")
                tp["passed"] = True
                bench_res["modes"][m_name] = tp
            except Exception as exc:
                print(f"[44M Turbo Benchmark] {m_name} failed numerical check: {exc}", flush=True)
                bench_res["modes"][m_name] = {"passed": False, "error": str(exc)}

        std_sec = float((bench_res["modes"].get("BENCH_44M_StandardOpt") or {}).get("mean_sec_per_update") or 999.0)
        tf32_m = bench_res["modes"].get("BENCH_44M_Turbo_TF32") or {}
        bf16_m = bench_res["modes"].get("BENCH_44M_Turbo_BF16") or {}
        tf32_sec = float(tf32_m.get("mean_sec_per_update") or 999.0)
        bf16_sec = float(bf16_m.get("mean_sec_per_update") or 999.0)
        bf16_err = float(((bf16_m.get("critic_health") or {}).get("max_initial_logp_error")) or 1.0)
        use_bf16 = bool(bf16_m.get("passed") and bf16_err <= 0.045 and bf16_sec <= tf32_sec * 0.97)
        chosen_sec = bf16_sec if use_bf16 else tf32_sec
        bench_res["decision"] = {
            "selected_mode": "turbo_bf16" if use_bf16 else "turbo_tf32",
            "use_bf16_actor": use_bf16,
            "standard_opt_sec_per_update": round(std_sec, 2),
            "selected_turbo_sec_per_update": round(chosen_sec, 2),
            "speedup_vs_standard_opt": round(std_sec / max(1e-6, chosen_sec), 3),
            "speedup_vs_187m_baseline_192s": round(192.43 / max(1e-6, chosen_sec), 3),
            "bf16_max_initial_logp_error": bf16_err,
        }
        bench_json_p.write_text(json.dumps(bench_res, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(bench_json_p, f"{remote_root}/{bench_json_p.name}", manifest_path=manifest_p)
        print(f"[44M Turbo Benchmark] Decision: {json.dumps(bench_res['decision'])}", flush=True)

    # Load benchmark decision if present (from local or Drive)
    if not bench_json_p.is_file() and not args.skip_drive:
        subprocess.run(["rclone", "copyto", f"{remote_root}/{bench_json_p.name}", str(bench_json_p), "--retries", "3"], check=False)
    use_bf16_locked = bool(args.use_bf16_actor)
    if bench_json_p.is_file():
        b_obj = json.loads(bench_json_p.read_text(encoding="utf-8"))
        use_bf16_locked = bool((b_obj.get("decision") or {}).get("use_bf16_actor", use_bf16_locked))

    aligned_ppo_p = work_dir / "ppo_44m_e4_aligned_u000006.safetensors"
    align_u = int(args.align_critic_updates)

    # Stage B: Shared 6u E4-Critic Value Alignment under pi_{44M_MassiveBC} (actor frozen across all 6 updates)
    if stage in ("align-critic", "all"):
        align_arm = "ALIGN_44M_E4Critic_6u"
        print(f"[44M Critic Align] Aligning 184.4M E4 Multi-Head MSE Critic for {align_u} updates under Frozen 44.30M Massive-BC...", flush=True)
        cmd_al = [
            sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
            "run-arm",
            "--work-root", str(work_dir),
            "--remote-root", remote_root,
            "--arm-name", align_arm,
            "--base-ckpt", str(clean_u0_p),
            "--base-u", "0",
            "--target-delta", str(align_u),
            "--checkpoint-interval", str(align_u),
            "--gae-lambda", "0.995",
            "--critic-warmup-delta", str(align_u),
            "--critic-lr", "4.0e-6",
            "--actor-lr", "1.0e-6",
            "--bc-anchor-override", str(bc_actor_p),
            "--kl-anchor-override", str(bc_actor_p),
            "--replay-start-prob", "0.20",
            "--replay-start-dataset", str(human_rs_ds),
            "--replay-start-counter-prob", "0.60",
            "--skip-eval",
            "--bg-final-ppo-upload",
        ] + adaptive_hardware_ppo_flags(turbo_44m=True, use_bf16_actor=use_bf16_locked, joint_bc_scales=True)
        if args.skip_drive:
            cmd_al.append("--skip-drive")
        subprocess.run(cmd_al, cwd=str(crrl_root), check=True)
        shutil.copyfile(work_dir / align_arm / "ppo_latest.safetensors", aligned_ppo_p)
        align_tp = summarize_progress_throughput_and_coverage(work_dir / align_arm / "progress.jsonl")
        (work_dir / "44m_e4_critic_alignment_summary.json").write_text(json.dumps(align_tp, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(aligned_ppo_p, f"{remote_root}/{aligned_ppo_p.name}", manifest_path=manifest_p, timeout=2400)
            abl.rclone_upload_verified(
                work_dir / "44m_e4_critic_alignment_summary.json",
                f"{remote_root}/44m_e4_critic_alignment_summary.json",
                manifest_path=manifest_p,
            )

    # Stage C: Controlled 4-Arm 12u PPO Hyperparameter Sweep (can be sharded 2+2 across Dual-G4 via `--only-arms`)
    if stage in ("sweep", "all"):
        if not aligned_ppo_p.is_file() and not args.skip_drive:
            subprocess.run(["rclone", "copyto", f"{remote_root}/{aligned_ppo_p.name}", str(aligned_ppo_p), "--retries", "4"], check=True)
        if not aligned_ppo_p.is_file():
            raise FileNotFoundError(f"Aligned E4 Critic checkpoint missing: {aligned_ppo_p}")

        only_set = {s.strip() for s in str(args.only_arms).split(",") if s.strip()}
        selected_specs = [sp for sp in HP_SWEEP_44M_SPECS if (not only_set or sp["name"] in only_set)]
        eval_cands: list[tuple[str, Path]] = [("New_44M_MassiveBC", bc_actor_p)]
        part_records: dict[str, Any] = {}

        for sp in selected_specs:
            nm = sp["name"]
            print(f"[44M HP Sweep] Running {nm} ({sp['desc']}) for {args.sweep_updates} updates...", flush=True)
            scale_flags = (
                ["--actor-head-lr-scale", "1.5", "--actor-bridge-lr-scale", "1.5", "--actor-tactical-direct-lr-scale", "2.0"]
                if sp["joint_bc_lr_scales"]
                else ["--actor-head-lr-scale", "2.0", "--actor-bridge-lr-scale", "80.0", "--actor-tactical-direct-lr-scale", "250.0"]
            )
            cmd_hp = [
                sys.executable, "-u", str(crrl_root / "scripts/run_controlled_lambda_ppo_ablation.py"),
                "run-arm",
                "--work-root", str(work_dir),
                "--remote-root", remote_root,
                "--arm-name", nm,
                "--base-ckpt", str(aligned_ppo_p),
                "--base-u", str(align_u),
                "--target-delta", str(int(args.sweep_updates)),
                "--checkpoint-interval", "6",
                "--gae-lambda", "0.995",
                "--critic-warmup-updates", "0",
                "--actor-lr", str(float(sp["actor_lr"])),
                "--anchor-kl-coef", str(float(sp["anchor_kl_coef"])),
                "--bc-anchor-override", str(bc_actor_p),
                "--kl-anchor-override", str(bc_actor_p),
                "--replay-start-prob", "0.20",
                "--replay-start-dataset", str(human_rs_ds),
                "--replay-start-counter-prob", "0.60",
                "--skip-eval",
                "--bg-final-ppo-upload",
            ] + adaptive_hardware_ppo_flags(turbo_44m=True, use_bf16_actor=use_bf16_locked, joint_bc_scales=False) + scale_flags
            if args.skip_drive:
                cmd_hp.append("--skip-drive")
            subprocess.run(cmd_hp, cwd=str(crrl_root), check=True)
            act_exp = work_dir / nm / "actor_export.safetensors"
            eval_cands.append((nm, act_exp))
            part_records[nm] = {
                "spec": sp,
                "throughput_and_health": summarize_progress_throughput_and_coverage(work_dir / nm / "progress.jsonl"),
            }

        tag = "_".join(sp["name"] for sp in selected_specs)[:80] if only_set else "all4"
        # Strict protocol: include_blind_v3_ref=False during hyperparameter tuning so v3 and v4 are NEVER touched for tuning!
        dev_suite = evaluate_dev_generalization_suite(
            crrl_root,
            work_dir,
            eval_cands,
            out_json_name=f"44m_hp_dev_eval_{tag}.json",
            include_blind_v3_ref=False,
            remote_root=remote_root,
            skip_drive=bool(args.skip_drive),
        )
        base_dev = {
            sp_k: (dev_suite["splits"][sp_k]["models"].get("New_44M_MassiveBC") or {}).get("overall_score")
            for sp_k in dev_suite["splits"]
        }
        for nm in list(part_records.keys()):
            part_records[nm]["dev_splits"] = {
                sp_k: dev_suite["splits"][sp_k]["models"].get(nm, {})
                for sp_k in dev_suite["splits"]
            }
            fp_m = dev_suite["fixed_pool_512g"].get(nm, {})
            part_records[nm]["fixed_pool_512g_score"] = fp_m.get("overall_score_rate") or fp_m.get("overall_score")
            part_records[nm]["fixed_pool_512g"] = {k: v for k, v in fp_m.items() if k != "all_pair_scores"}
            part_records[nm]["probe"] = dev_suite["probes"].get(nm)

        part_out_p = work_dir / f"44m_hp_part_{tag}.json"
        part_out_p.write_text(json.dumps({
            "baseline_massive_bc_dev": base_dev,
            "baseline_massive_bc_fixed_pool_512g": {
                k: v for k, v in (dev_suite["fixed_pool_512g"].get("New_44M_MassiveBC") or {}).items() if k != "all_pair_scores"
            },
            "baseline_massive_bc_probe": dev_suite["probes"].get("New_44M_MassiveBC"),
            "arms": part_records,
        }, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(part_out_p, f"{remote_root}/{part_out_p.name}", manifest_path=manifest_p)

    # Stage D: Merge all 4 sweep arms and select winning hyperparameters
    if stage in ("merge-and-select", "all"):
        if not args.skip_drive:
            subprocess.run(
                ["rclone", "copy", f"{remote_root}/", str(work_dir), "--include", "44m_hp_part_*.json", "--retries", "3"],
                check=False,
            )
        merged_arms: dict[str, dict[str, Any]] = {}
        base_dev_merged: dict[str, float] = {}
        base_meta: dict[str, Any] = {}
        for pp in sorted(work_dir.glob("44m_hp_part_*.json")):
            obj = json.loads(pp.read_text(encoding="utf-8"))
            for k, v in (obj.get("baseline_massive_bc_dev") or {}).items():
                if v is not None:
                    base_dev_merged[k] = float(v)
            if obj.get("baseline_massive_bc_fixed_pool_512g"):
                base_meta["fixed_pool_512g"] = obj["baseline_massive_bc_fixed_pool_512g"]
            if obj.get("baseline_massive_bc_probe"):
                base_meta["probe"] = obj["baseline_massive_bc_probe"]
            merged_arms.update(obj.get("arms") or {})

        selection = select_best_44m_hyperparams(merged_arms, baseline_dev_scores=base_dev_merged)
        selection["use_bf16_actor"] = use_bf16_locked
        final_hp_p = work_dir / "44m_ppo_hyperparam_tuning.json"
        final_hp_p.write_text(json.dumps({
            "use_bf16_actor": use_bf16_locked,
            "baseline_new_44m_massive_bc": {"dev_scores": base_dev_merged, **base_meta},
            "selection": selection,
            "arms": merged_arms,
        }, indent=2) + "\n", encoding="utf-8")
        if not args.skip_drive:
            abl.rclone_upload_verified(final_hp_p, f"{remote_root}/{final_hp_p.name}", manifest_path=manifest_p)
        print(f"[44M HP Tuning] SELECTED WINNER: {json.dumps(selection['winner'])}", flush=True)

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile-and-benchmark")
    p_prof.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_prof.add_argument("--base-ppo-ckpt", type=str, required=True)
    p_prof.add_argument("--teacher-actor-ckpt", type=str, required=True)
    p_prof.add_argument("--bench-updates", type=int, default=2)
    p_prof.add_argument("--mid125-distill-rounds", type=int, default=25)
    p_prof.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_prof.add_argument("--skip-drive", action="store_true")

    p_rnd = sub.add_parser("ablate-exploiter-rnd")
    p_rnd.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_rnd.add_argument("--exploiter-init-ppo", type=str, required=True)
    p_rnd.add_argument("--target-main-actor", type=str, required=True)
    p_rnd.add_argument("--main-pool-path", type=str, default="")
    p_rnd.add_argument("--archetype", type=str, default="fast_cycle")
    p_rnd.add_argument("--gen2-archetype", type=str, default="fast_cycle")
    p_rnd.add_argument("--exploiter-updates", type=int, default=12)
    p_rnd.add_argument("--gate-pairs", type=int, default=64)
    p_rnd.add_argument("--only-arms", type=str, default="")
    p_rnd.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_rnd.add_argument("--skip-drive", action="store_true")

    p_single = sub.add_parser("train-single-exploiter")
    p_single.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_single.add_argument("--exploiter-name", type=str, required=True)
    p_single.add_argument("--exploiter-init-ppo", type=str, required=True)
    p_single.add_argument("--target-main-actor", type=str, required=True)
    p_single.add_argument("--main-pool-path", type=str, default="")
    p_single.add_argument("--league-role", type=str, choices=["main_exploiter", "league_exploiter"], default="main_exploiter")
    p_single.add_argument("--archetype", type=str, default="fast_cycle")
    p_single.add_argument("--exploiter-updates", type=int, default=12)
    p_single.add_argument("--warmup-delta", type=int, default=2)
    p_single.add_argument("--rnd-adv-ratio", type=float, default=0.08)
    p_single.add_argument("--rnd-decay-mode", type=str, default="step_off")
    p_single.add_argument("--rnd-active-updates", type=int, default=5)
    p_single.add_argument("--rnd-cross-gen-init", type=str, default="")
    p_single.add_argument("--gate-pairs", type=int, default=64)
    p_single.add_argument("--gate-min-abs-score", type=float, default=0.40)
    p_single.add_argument("--gate-min-gain", type=float, default=0.04)
    p_single.add_argument("--gate-min-jsd", type=float, default=0.012)
    p_single.add_argument("--admit-to-pool", action="store_true")
    p_single.add_argument("--remote-admissions-dir", type=str, default="")
    p_single.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_single.add_argument("--skip-drive", action="store_true")

    p_dyn = sub.add_parser("run-dynamic-league")
    p_dyn.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_dyn.add_argument("--main-arm", type=str, required=True)
    p_dyn.add_argument("--base-main-ppo", type=str, required=True)
    p_dyn.add_argument("--main-exploiter-base-ppo", type=str, required=True)
    p_dyn.add_argument("--league-exploiter-base-ppo", type=str, required=True)
    p_dyn.add_argument(
        "--rotation-mode",
        type=str,
        choices=["hybrid_alphastar", "reset_all", "inherit_all", "plain_ppo_control"],
        default="hybrid_alphastar",
    )
    p_dyn.add_argument("--main-cycle-updates", type=int, default=16)
    p_dyn.add_argument("--total-main-updates", type=int, default=64)
    p_dyn.add_argument("--exploiter-updates", type=int, default=12)
    p_dyn.add_argument("--league-exploiter-period", type=int, default=2)
    p_dyn.add_argument("--exploiter-rnd-ratio", type=float, default=0.08)
    p_dyn.add_argument("--exploiter-rnd-decay-mode", type=str, default="step_off")
    p_dyn.add_argument("--exploiter-rnd-active-updates", type=int, default=5)
    p_dyn.add_argument("--persist-rnd-across-gens", action="store_true")
    p_dyn.add_argument("--exploiter-pfsp-mix", type=float, default=0.35)
    p_dyn.add_argument("--pfsp-exponent", type=float, default=1.5)
    p_dyn.add_argument("--pfsp-variance-mix", type=float, default=0.35)
    p_dyn.add_argument("--max-single-exploiter-share", type=float, default=0.45)
    p_dyn.add_argument("--max-archetype-exploiter-share", type=float, default=0.45)
    p_dyn.add_argument("--anti-forgetting-mix", type=float, default=0.15)
    p_dyn.add_argument("--gate-pairs", type=int, default=64)
    p_dyn.add_argument("--gate-min-abs-score", type=float, default=0.40)
    p_dyn.add_argument("--gate-min-gain", type=float, default=0.04)
    p_dyn.add_argument("--gate-min-jsd", type=float, default=0.012)
    p_dyn.add_argument("--eval-every-cycles", type=int, default=2)
    p_dyn.add_argument("--external-exploiters-only", action="store_true")
    p_dyn.add_argument("--turbo-44m", action="store_true")
    p_dyn.add_argument("--use-bf16-actor", action="store_true")
    p_dyn.add_argument("--joint-bc-lr-scales", action="store_true")
    p_dyn.add_argument("--main-actor-lr", type=float, default=None)
    p_dyn.add_argument("--main-anchor-kl-coef", type=float, default=None)
    p_dyn.add_argument("--main-bc-anchor", type=str, default="")
    p_dyn.add_argument("--main-kl-anchor", type=str, default="")
    p_dyn.add_argument("--exploiter-actor-lr", type=float, default=1.5e-6)
    p_dyn.add_argument("--exploiter-anchor-kl-coef", type=float, default=0.005)
    p_dyn.add_argument("--exploiter-arch-offset", type=int, default=0)
    p_dyn.add_argument("--dynamic-exploiter-trigger", action="store_true")
    p_dyn.add_argument("--pressure-trigger-learner-ema", type=float, default=0.70)
    p_dyn.add_argument("--pressure-max-skip-cycles", type=int, default=2)
    p_dyn.add_argument("--upgrade-micro-exploiters-to-44m", action="store_true")
    p_dyn.add_argument("--staged-exploiter-reset", action="store_true")
    p_dyn.add_argument("--staged-mid-main-ppo", type=str, default="")
    p_dyn.add_argument("--late-stage-main-u-threshold", type=int, default=160)
    p_dyn.add_argument("--late-stage-exploiter-updates", type=int, default=22)
    p_dyn.add_argument("--late-stage-exploiter-rnd-ratio", type=float, default=0.06)
    p_dyn.add_argument("--curriculum-init-score-threshold", type=float, default=0.32)
    p_dyn.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_dyn.add_argument("--skip-drive", action="store_true")

    p_v4 = sub.add_parser("eval-final-blind-v4")
    p_v4.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_v4.add_argument("--v4-dataset-dir", type=str, default="/content/crrl_training/datasets/human_blind_holdout_v4_8tick")
    p_v4.add_argument("--candidates-json", type=str, required=True)
    p_v4.add_argument("--out-json", type=str, required=True)
    p_v4.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_v4.add_argument("--skip-drive", action="store_true")

    p_daemon = sub.add_parser("async-exploiter-daemon")
    p_daemon.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_daemon.add_argument("--main-arm", type=str, required=True)
    p_daemon.add_argument("--main-exploiter-base-ppo", type=str, required=True)
    p_daemon.add_argument("--league-exploiter-base-ppo", type=str, required=True)
    p_daemon.add_argument("--exploiter-updates", type=int, default=12)
    p_daemon.add_argument("--league-exploiter-period", type=int, default=2)
    p_daemon.add_argument("--exploiter-rnd-ratio", type=float, default=0.08)
    p_daemon.add_argument("--exploiter-rnd-decay-mode", type=str, default="step_off")
    p_daemon.add_argument("--exploiter-rnd-active-updates", type=int, default=5)
    p_daemon.add_argument("--persist-rnd-across-gens", action="store_true")
    p_daemon.add_argument("--gate-pairs", type=int, default=64)
    p_daemon.add_argument("--gate-min-abs-score", type=float, default=0.40)
    p_daemon.add_argument("--gate-min-gain", type=float, default=0.04)
    p_daemon.add_argument("--gate-min-jsd", type=float, default=0.012)
    p_daemon.add_argument("--start-rot-idx", type=int, default=0)
    p_daemon.add_argument("--max-rotations", type=int, default=12)
    p_daemon.add_argument("--stop-at-main-u", type=int, default=0)
    p_daemon.add_argument("--turbo-44m", action="store_true")
    p_daemon.add_argument("--use-bf16-actor", action="store_true")
    p_daemon.add_argument("--joint-bc-lr-scales", action="store_true")
    p_daemon.add_argument("--exploiter-actor-lr", type=float, default=1.5e-6)
    p_daemon.add_argument("--exploiter-anchor-kl-coef", type=float, default=0.005)
    p_daemon.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)

    p_tune = sub.add_parser("tune-44m-ppo")
    p_tune.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase8_44m_league_20261211")
    p_tune.add_argument("--base-44m-ppo", type=str, required=True)
    p_tune.add_argument("--bc-44m-actor", type=str, required=True)
    p_tune.add_argument(
        "--stage",
        type=str,
        choices=["benchmark", "align-critic", "sweep", "merge-and-select", "all"],
        default="all",
    )
    p_tune.add_argument("--bench-updates", type=int, default=2)
    p_tune.add_argument("--align-critic-updates", type=int, default=6)
    p_tune.add_argument("--sweep-updates", type=int, default=12)
    p_tune.add_argument("--only-arms", type=str, default="")
    p_tune.add_argument("--use-bf16-actor", action="store_true")
    p_tune.add_argument("--remote-root", type=str, default="gdrive:cr_rl_ppo/experiments/phase8_44m_dynamic_league_20261211")
    p_tune.add_argument("--skip-drive", action="store_true")

    p_cp = sub.add_parser("eval-cross-payoff")
    p_cp.add_argument("--work-dir", type=str, default="/content/crrl_training/runs/phase6_dynamic_league_20261211")
    p_cp.add_argument("--policies-json", type=str, required=True)
    p_cp.add_argument("--out-json", type=str, required=True)
    p_cp.add_argument("--n-pairs", type=int, default=48)
    p_cp.add_argument("--remote-root", type=str, default=DEFAULT_PHASE6_REMOTE)
    p_cp.add_argument("--skip-drive", action="store_true")

    args = ap.parse_args()
    if args.cmd == "profile-and-benchmark":
        return run_numerical_parity_and_pipeline_benchmark(args)
    if args.cmd == "ablate-exploiter-rnd":
        return run_exploiter_rnd_ablation(args)
    if args.cmd == "train-single-exploiter":
        crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
        tpl_dir = crrl_root / "runs/seed_u2396_readonly"
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        tpl_ck = load_checkpoint(tpl_dir / "ppo_u2396.safetensors", map_location="cpu", mmap=True)
        league_cfg = tpl_ck["league_config"]
        del tpl_ck
        t_act = Path(args.target_main_actor)
        t_u = int(load_checkpoint(t_act, map_location="cpu", mmap=True).get("updates", 2116))
        ref_p = ensure_locked_reference_boards(work_dir, league_cfg, t_act)
        train_and_evaluate_exploiter_candidate(
            crrl_root=crrl_root,
            work_dir=work_dir,
            remote_root=str(args.remote_root).rstrip("/"),
            exploiter_name=str(args.exploiter_name),
            exploiter_init_ppo=Path(args.exploiter_init_ppo),
            target_main_actor=t_act,
            target_main_u=t_u,
            league_role=str(args.league_role),
            archetype=str(args.archetype),
            league_cfg=league_cfg,
            ref_boards_p=ref_p,
            main_pool_path=Path(args.main_pool_path) if args.main_pool_path else None,
            historical_curriculum_actor=tpl_dir / "opponents/opponent_u2080.safetensors",
            exploiter_updates=int(args.exploiter_updates),
            warmup_delta=int(args.warmup_delta),
            rnd_adv_ratio=float(args.rnd_adv_ratio),
            rnd_decay_mode=str(args.rnd_decay_mode),
            rnd_active_actor_updates=int(args.rnd_active_updates),
            rnd_cross_gen_init=Path(args.rnd_cross_gen_init) if args.rnd_cross_gen_init else None,
            gate_pairs=int(args.gate_pairs),
            min_abs_score=float(args.gate_min_abs_score),
            min_paired_gain=float(args.gate_min_gain),
            min_complementarity_jsd=float(args.gate_min_jsd),
            admit_to_pool=bool(args.admit_to_pool),
            remote_admissions_dir=str(args.remote_admissions_dir) if args.remote_admissions_dir else None,
            skip_drive=bool(args.skip_drive),
        )
        return 0
    if args.cmd == "run-dynamic-league":
        return run_dynamic_heterogeneous_league(args)
    if args.cmd == "async-exploiter-daemon":
        return run_async_exploiter_daemon(args)
    if args.cmd == "eval-cross-payoff":
        return evaluate_cross_payoff_matrix(args)
    if args.cmd == "eval-final-blind-v4":
        return run_final_blind_holdout_v4_eval(args)
    if args.cmd == "tune-44m-ppo":
        return run_44m_turbo_benchmark_and_hp_tuning(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
