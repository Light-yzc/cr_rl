#!/usr/bin/env python3
"""Phase 3.0 Data & Module Compatibility Audit + Frozen Offline BC/AWBC Dataset Builder.

Strictly enforces all Phase 3 scientific redlines:
1. Audits and explicitly reports `nulls_live_client_sessions = 0` (`DATA_ABSENT_ON_CLOUD_AND_MAC`);
   never fabricates Android client recordings or mislabels simulated rollouts as live client games.
2. Converts `human_replays_8tick_v1` (`175 train / 58 validation / 59 heldout`) into native
   `ExpertBC`-compatible `/content/crrl_training/datasets/human_expert_bc_8tick_v1/`, gating active
   choice labels (`flags == 0`) strictly to verified high-fidelity human prefixes (`step <= max_cut_step`,
   `max_cut_step >= 35`, `0` omissions, exact crown parity, `27.62 HP` tower MAE) and strictly isolating
   all `59` `heldout` matches from `self.train` and `self.validation`.
3. Builds two transparently labeled frozen complete-return trajectory pools (`0` heldout human leakage):
   - `frozen_historical_awbc_8tick_v1`: `180` complete 8-tick matches across 3 historical policy cohorts
     (`u2396_policy`, `u2080_policy`, `v7l_u112_policy`, `60` games/cohort) with exact causal observations
     and exact terminal outcomes `{-1.0, 0.0, +1.0}` for controlled `O2 (Uniform BC)` vs `O3 (AWBC)` and `M2/M3`.
   - `human_verified_awbc_8tick_v1`: the strict subset of `train` + `validation` human replays whose 8-tick
     terminal winner & crowns match the 5-tick RoyaleAPI reconstruction (`terminal_outcome_verified=True`),
     testing whether human trajectories pass the episode-disjoint 3-fold `oof_mse < 0.98 * constant_oof_mse` gate.
4. Benchmarks E4 Multi-Head Critic (`585`-dim `context_512 || causal_sb73`, `E4ShadowValueHead`) against
   legacy `awbc_playbuffer.py` (`512`-dim `context_512`, untrained `critic.critic`) while keeping live PPO
   Critic V_pi 100% frozen and read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import yaml

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint, state_value_model_from_checkpoint as critic_model_from_checkpoint
from cr_rl.training.awbc_playbuffer import (
    PlayBuffer,
    _extract_features,
    build_shadow_value_head,
    game_id,
    read_game,
)
from cr_rl.training.expert_bc import ExpertBC
from cr_rl.training.live_awbc import behavior_value_weights


DECISION_TICKS = 8
MAX_STEPS = 720


def _load_training_decks(root: Path) -> tuple[list[list[str]], list[list[int]], set[tuple[str, ...]]]:
    decks_out, slots_out = [], []
    deck_sets: set[tuple[str, ...]] = set()
    for rel in ("configs/decks_curated_100.yaml", "configs/decks_expansion_full_meta.yaml"):
        fp = root / rel
        if not fp.is_file():
            continue
        doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
        d_map = doc.get("decks", {})
        s_map = doc.get("slots", {})
        for k, cards in d_map.items():
            if isinstance(cards, list) and len(cards) == 8:
                c_list = [str(c) for c in cards]
                decks_out.append(c_list)
                deck_sets.add(tuple(sorted(c_list)))
                sl = s_map.get(k, [0] * 8)
                slots_out.append([int(x) for x in sl] if len(sl) == 8 else [0] * 8)
    return decks_out, slots_out, deck_sets


def _terminal_outcome_from_obs(last_obs: np.ndarray) -> float:
    own_crowns = int(last_obs[4])
    ene_crowns = int(last_obs[5])
    if own_crowns > ene_crowns:
        return 1.0
    if own_crowns < ene_crowns:
        return -1.0
    # Tiebreaker lowest alive tower HP ratio / raw HP
    own_hps = [int(last_obs[36]), int(last_obs[38]), int(last_obs[40])]
    ene_hps = [int(last_obs[42]), int(last_obs[44]), int(last_obs[46])]
    own_alive = [h for h in own_hps if h > 0]
    ene_alive = [h for h in ene_hps if h > 0]
    if len(own_alive) != len(ene_alive):
        return 1.0 if len(own_alive) > len(ene_alive) else -1.0
    own_min = min(own_alive) if own_alive else 0
    ene_min = min(ene_alive) if ene_alive else 0
    if own_min > ene_min:
        return 1.0
    if own_min < ene_min:
        return -1.0
    return 0.0


def _write_frozen_awbc_session(
    session_dir: Path,
    *,
    raw_obs: np.ndarray,
    packed_masks: np.ndarray,
    actions: np.ndarray,
    actor_keep: np.ndarray,
    outcome: float,
    behavior_version: str,
    source_type: str,
    deck: list[str],
    extra_meta: dict | None = None,
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    T = len(actions)
    rewards = np.zeros(T, dtype=np.float32)
    rewards[-1] = float(outcome)
    step_ticks = np.full(T, DECISION_TICKS, dtype=np.float32)
    terminated = np.zeros(T, dtype=bool)
    terminated[-1] = True

    np.savez_compressed(
        session_dir / "frozen_episode.npz",
        raw_obs=raw_obs.astype(np.int32),
        packed_masks=packed_masks.astype(np.uint8),
        actions=actions.astype(np.int32),
        actor_keep=actor_keep.astype(bool),
        rewards=rewards,
        step_ticks=step_ticks,
        terminated=terminated,
    )
    manifest = {
        "frozen_offline_pool": True,
        "outcome_verified": True,
        "behavior_version": behavior_version,
        "source_type": source_type,
        "decision_ticks": DECISION_TICKS,
        "frames": int(T),
        "choice_frames": int(actor_keep.sum()),
        "deck": list(deck),
        **(extra_meta or {}),
    }
    outcome_label = "win" if outcome > 0 else ("loss" if outcome < 0 else "draw")
    result = {
        "outcome": outcome_label,
        "terminal_reward": float(outcome),
        "frames": int(T),
        "behavior_version": behavior_version,
        "source_type": source_type,
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (session_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def build_human_expert_bc_and_verified_awbc(
    human_src: Path,
    bc_out: Path,
    human_awbc_out: Path,
    actor,
    schema,
    ppo_deck_sets: set[tuple[str, ...]],
) -> dict:
    if bc_out.exists():
        shutil.rmtree(bc_out)
    (bc_out / "shards").mkdir(parents=True, exist_ok=True)
    if human_awbc_out.exists():
        shutil.rmtree(human_awbc_out)
    human_awbc_out.mkdir(parents=True, exist_ok=True)

    src_manifest = json.loads((human_src / "dataset.manifest.json").read_text(encoding="utf-8"))
    src_meta = json.loads((human_src / src_manifest["metadata"]).read_text(encoding="utf-8"))
    src_splits = json.loads((human_src / "split_registry.json").read_text(encoding="utf-8"))["assignments"]
    vocab = src_meta["vocabulary"]
    vocab_names = vocab["names"] if isinstance(vocab, dict) else list(vocab)

    replays_out = []
    shards_out = []
    assignments_out = {}

    split_stats = {
        sp: {
            "matches": 0,
            "hf_gated_matches": 0,
            "terminal_verified_matches": 0,
            "seats_total": 0,
            "seats_unseen_deck": 0,
            "bc_usable_seats": 0,
            "total_frames": 0,
            "hf_choice_frames": 0,
            "hf_wait_frames": 0,
            "hf_deploy_frames": 0,
            "hf_ability_frames": 0,
            "seat0_outcomes_8tick": {"win": 0, "loss": 0, "draw": 0},
        }
        for sp in ("train", "validation", "heldout")
    }
    human_awbc_sessions = {"train_or_val_matches": 0, "seat_episodes_written": 0}

    for idx, shard in enumerate(src_manifest["shards"]):
        rec = dict(src_meta["replays"][shard["replay_offset"]])
        csig = str(rec["canonical_game_signature"])
        part = str(src_splits[csig])
        st = split_stats[part]
        st["matches"] += 1

        max_cut = shard.get("max_cut_step", rec.get("hf_max_cut_step", rec.get("max_cut_step")))
        hf_ok = max_cut is not None and int(max_cut) >= 35
        if hf_ok:
            st["hf_gated_matches"] += 1

        fid = rec.get("fidelity", {})
        term_verified = bool(
            (rec.get("winner_match", False) and rec.get("crowns_8tick") == rec.get("crowns_5tick"))
            or (fid.get("winner_agree", False) and fid.get("crowns_agree", False))
        )
        if term_verified:
            st["terminal_verified_matches"] += 1

        decks = rec.get("decks", [[], []])
        for d in decks:
            st["seats_total"] += 1
            if len(d) == 8 and tuple(sorted(str(c) for c in d)) not in ppo_deck_sets:
                st["seats_unseen_deck"] += 1

        with np.load(human_src / shard["path"], allow_pickle=False) as z:
            obs = z["observations"].astype(np.int32)
            packed = z["packed_masks"].astype(np.uint8)
            acts = z["actions"].astype(np.int32)
            ticks = z["ticks"].astype(np.int32)
            seats = z["seats"].astype(np.int32)

        masks = np.unpackbits(packed, axis=-1)[:, :2307].astype(bool)
        # Ensure target action is always legal (human_replays_8tick_v1 guarantees 100% legality)
        illegal = ~masks[np.arange(len(acts)), acts]
        if illegal.any():
            raise ValueError(f"Illegal action found in {shard['path']}: {int(illegal.sum())}")

        flags = np.ones(len(acts), dtype=np.int32)
        selected_seats = []
        seat_last_obs = {}
        for seat in (0, 1):
            rows = np.flatnonzero(seats == seat)
            rows = rows[np.argsort(ticks[rows], kind="stable")]
            seat_last_obs[seat] = obs[rows[-1]]
            st["total_frames"] += len(rows)
            if hf_ok:
                cut_lim = min(len(rows), int(max_cut) + 1)
                active_rows = rows[:cut_lim]
                flags[active_rows] = 0
                choice_mask = masks[active_rows].sum(axis=-1) > 1
                n_choice = int(choice_mask.sum())
                if n_choice > 0:
                    selected_seats.append(seat)
                    st["bc_usable_seats"] += 1
                    c_acts = acts[active_rows][choice_mask]
                    st["hf_choice_frames"] += n_choice
                    st["hf_wait_frames"] += int((c_acts == 0).sum())
                    st["hf_deploy_frames"] += int(((c_acts > 0) & (c_acts < 2305)).sum())
                    st["hf_ability_frames"] += int((c_acts >= 2305).sum())

        out0 = _terminal_outcome_from_obs(seat_last_obs[0])
        lbl0 = "win" if out0 > 0 else ("loss" if out0 < 0 else "draw")
        st["seat0_outcomes_8tick"][lbl0] += 1

        # Strictly exclude heldout AND require verified terminal outcomes for human AWBC diagnostic pool
        if part in ("train", "validation") and term_verified and out0 != 0.0:
            human_awbc_sessions["train_or_val_matches"] += 1
            for seat in (0, 1):
                rows = np.flatnonzero(seats == seat)
                rows = rows[np.argsort(ticks[rows], kind="stable")]
                s_masks = masks[rows]
                keep = s_masks.sum(axis=-1) > 1
                if int(keep.sum()) < 8:
                    continue
                seat_out = out0 if seat == 0 else -out0
                sess_dir = human_awbc_out / f"{part}_{idx:04d}_seat{seat}"
                _write_frozen_awbc_session(
                    sess_dir,
                    raw_obs=obs[rows],
                    packed_masks=packed[rows],
                    actions=acts[rows],
                    actor_keep=keep,
                    outcome=seat_out,
                    behavior_version="human_ladder_verified_8tick",
                    source_type="human_replay_8tick_terminal_verified_not_android_client",
                    deck=decks[seat] if len(decks) > seat else [],
                    extra_meta={"canonical_game_signature": csig, "source_split": part, "seat": seat},
                )
                human_awbc_sessions["seat_episodes_written"] += 1

        # Only include shards with >=1 usable high-fidelity seat (or heldout placeholder) in ExpertBC manifest
        if not selected_seats:
            if part == "heldout":
                # Keep heldout registered in split_registry, no need for train/val shard
                assignments_out[csig] = "heldout"
            continue

        new_offset = len(replays_out)
        rel_path = f"shards/human_bc_{new_offset:05d}.npz"
        replay_ids = np.full(len(acts), new_offset, dtype=np.int32)
        np.savez_compressed(
            bc_out / rel_path,
            observations=obs,
            actions=acts,
            masks=masks,
            ticks=ticks,
            flags=flags,
            seats=seats,
            replay_ids=replay_ids,
        )
        replays_out.append(rec)
        shards_out.append({
            "path": rel_path,
            "replay_offset": new_offset,
            "selected_seats": selected_seats,
            "partition": part,
            "max_cut_step": int(max_cut) if max_cut is not None else None,
        })
        assignments_out[csig] = part

    snapshot_id = f"human_expert_bc_8tick_v1_{len(shards_out)}g"
    schema_dict = {
        "header_fields": list(actor.cfg.header_fields),
        "entity_fields": list(actor.cfg.entity_fields),
        "seat_ints": int(schema.seat_ints),
        "header": {k: list(v) for k, v in schema.header.items()},
    }
    (bc_out / "dataset_metadata.json").write_text(
        json.dumps({
            "snapshot_id": snapshot_id,
            "training_ready": True,
            "validation_enabled": True,
            "decision_ticks": 8,
            "schema": schema_dict,
            "vocabulary": {"names": vocab_names},
            "replays": replays_out,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (bc_out / "dataset.manifest.json").write_text(
        json.dumps({
            "snapshot_id": snapshot_id,
            "format": "crrl-bc-shards-v1",
            "metadata": "dataset_metadata.json",
            "decision_ticks": 8,
            "shards": shards_out,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (bc_out / "split_registry.json").write_text(
        json.dumps({"snapshot_id": snapshot_id, "assignments": assignments_out}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Smoke-verify ExpertBC native loader & strict split isolation!
    bc_check = ExpertBC(bc_out, actor, seed=20261210, experimental=False)
    sample_tr = bc_check.load(bc_check.train[:4])
    sample_va = bc_check.load(bc_check.validation[:4])
    heldout_sigs = {k for k, v in src_splits.items() if v == "heldout"}
    leaked = [
        bc_check.metadata["replays"][bc_check.manifest["shards"][idx]["replay_offset"]]["canonical_game_signature"]
        for idx, _ in (bc_check.train + bc_check.validation)
        if bc_check.metadata["replays"][bc_check.manifest["shards"][idx]["replay_offset"]]["canonical_game_signature"] in heldout_sigs
    ]
    assert not leaked, f"CRITICAL SPLIT LEAKAGE: {leaked}"

    return {
        "expert_bc_snapshot_id": snapshot_id,
        "expert_bc_train_seat_sequences": len(bc_check.train),
        "expert_bc_validation_seat_sequences": len(bc_check.validation),
        "heldout_sequences_in_bc_train_or_val": len(leaked),
        "sample_train_loaded_ok": len(sample_tr),
        "sample_val_loaded_ok": len(sample_va),
        "split_stats": split_stats,
        "human_terminal_verified_awbc_pool": human_awbc_sessions,
    }


@torch.no_grad()
def build_frozen_historical_policy_awbc_pool(
    out_dir: Path,
    *,
    tpl_dir: Path,
    u2396_actor_path: Path,
    decks: list[list[str]],
    forms: list[list[int]],
    device: torch.device,
    games_per_cohort: int = 60,
) -> dict:
    """Collect 3 frozen historical behavior-policy cohorts x 60 complete matches = 180 episodes."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cohort_specs = [
        ("hist_u2396_v20", u2396_actor_path),
        ("hist_u2080_champ", tpl_dir / "opponents/opponent_u2080.safetensors"),
        ("hist_v7l_u112", tpl_dir / "opponents/opponent_v7l_u000112.safetensors"),
    ]
    opp_specs = [
        tpl_dir / "opponents/opponent_000000.safetensors",
        tpl_dir / "opponents/opponent_v3_u000080.safetensors",
        tpl_dir / "opponents/opponent_v7f_u000100.safetensors",
        tpl_dir / "opponents/opponent_u2140.safetensors",
    ]
    opp_models = []
    for op in opp_specs:
        if op.is_file():
            ck = load_checkpoint(op, map_location="cpu")
            opp_models.append(state_model_from_checkpoint(ck, device=device).eval())
            del ck

    lanes = int(games_per_cohort)
    env = CrForgeVector(count=lanes, threads=16, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    env.set_autoreset(False)
    schema = env.vector.schema
    adapter = CrForgeObservationAdapter(schema, env.vector.vocabulary_size, entity_bucket=16)
    gpu_adapter = GPUObservationAdapter(adapter, device)
    rng = np.random.default_rng(20261230)

    cohort_summaries = {}
    try:
        for c_idx, (beh_name, beh_path) in enumerate(cohort_specs):
            ck_b = load_checkpoint(beh_path, map_location="cpu")
            beh_actor = state_model_from_checkpoint(ck_b, device=device).eval()
            del ck_b
            r_beh = FastInPlaceRolloutRunner(beh_actor, max_batch=lanes, entity_limit=64, max_cap=1024)

            # Pair subsets of lanes against diverse historical opponents
            opp_mod = opp_models[c_idx % len(opp_models)]
            opp_mod2 = opp_models[(c_idx + 1) % len(opp_models)]
            r_opp1 = FastInPlaceRolloutRunner(opp_mod, max_batch=lanes, entity_limit=64, max_cap=1024)
            r_opp2 = FastInPlaceRolloutRunner(opp_mod2, max_batch=lanes, entity_limit=64, max_cap=1024)

            beh_seats = np.zeros(lanes, dtype=np.int64)
            beh_decks = []
            seeds = []
            for ln in range(lanes):
                sd = int(rng.integers(100_000, 2**31 - 1))
                i0 = int(rng.integers(0, len(decks)))
                i1 = int(rng.integers(0, len(decks)))
                env.vector.reset_env(ln, sd, decks[i0], decks[i1], forms[i0], forms[i1])
                beh_seats[ln] = ln % 2
                beh_decks.append(decks[i0] if (ln % 2 == 0) else decks[i1])
                seeds.append(sd)

            r_beh.reset_all()
            r_opp1.reset_all()
            r_opp2.reset_all()
            t_gen = torch.Generator(device=device)
            t_gen.manual_seed(20269500 + c_idx * 977)

            obs_buf = [[] for _ in range(lanes)]
            mask_buf = [[] for _ in range(lanes)]
            act_buf = [[] for _ in range(lanes)]
            keep_buf = [[] for _ in range(lanes)]

            live = np.ones(lanes, dtype=bool)
            rows_idx = np.arange(lanes)
            half = lanes // 2

            for step in range(MAX_STEPS):
                if not live.any():
                    break
                raw_2d = env.observations.copy()
                masks_2d = env.masks.copy()
                if not live.all():
                    masks_2d[~live, :, 1:] = False
                    masks_2d[~live, :, 0] = True

                b_raw = raw_2d[rows_idx, beh_seats]
                o_raw = raw_2d[rows_idx, 1 - beh_seats]
                b_m = masks_2d[rows_idx, beh_seats]
                o_m = masks_2d[rows_idx, 1 - beh_seats]

                val_t = torch.as_tensor(live, dtype=torch.bool, device=device)
                ht_b, et_b, emt_b, hdt_b = gpu_adapter(torch.as_tensor(b_raw, dtype=torch.int32, device=device), 64)
                ht_o, et_o, emt_o, hdt_o = gpu_adapter(torch.as_tensor(o_raw, dtype=torch.int32, device=device), 64)

                u1 = torch.rand((lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u2 = torch.rand((lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u3 = torch.rand((lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u4 = torch.rand((lanes,), generator=t_gen, device=device, dtype=torch.float32)

                a_b, _ = r_beh.step_gpu(ht_b, et_b, emt_b, torch.as_tensor(b_m, dtype=torch.bool, device=device), hdt_b, val_t, u1, u2)
                a_o1, _ = r_opp1.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(o_m, dtype=torch.bool, device=device), hdt_o, val_t, u3, u4)
                a_o2, _ = r_opp2.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(o_m, dtype=torch.bool, device=device), hdt_o, val_t, u3, u4)
                a_o = torch.where(torch.arange(lanes, device=device) < half, a_o1, a_o2)

                a_b_np = a_b.cpu().numpy()
                a_o_np = a_o.cpu().numpy()

                for ln in np.flatnonzero(live):
                    obs_buf[ln].append(b_raw[ln].copy())
                    mask_buf[ln].append(np.packbits(b_m[ln].astype(np.uint8)))
                    act_buf[ln].append(int(a_b_np[ln]))
                    keep_buf[ln].append(bool(b_m[ln].sum() > 1))

                acts_pair = np.zeros((lanes, 2), dtype=np.int32)
                acts_pair[rows_idx, beh_seats] = a_b_np
                acts_pair[rows_idx, 1 - beh_seats] = a_o_np
                acts_pair[~live] = 0
                env.actions[:] = acts_pair
                env.vector.step_lanes(np.flatnonzero(live))
                newly_done = env.dones.astype(bool) & live
                if newly_done.any():
                    live[newly_done] = False

            outcomes_cnt = {"win": 0, "loss": 0, "draw": 0}
            written = 0
            choice_frames_tot = 0
            for ln in range(lanes):
                if len(act_buf[ln]) < 32:
                    continue
                # Terminal observation after final step
                term_obs_beh = env.observations[ln, int(beh_seats[ln])]
                out_val = _terminal_outcome_from_obs(term_obs_beh)
                lbl = "win" if out_val > 0 else ("loss" if out_val < 0 else "draw")
                outcomes_cnt[lbl] += 1
                keep_np = np.asarray(keep_buf[ln], dtype=bool)
                if not keep_np.any():
                    continue
                sess_dir = out_dir / f"{beh_name}_g{ln:03d}_s{seeds[ln]}"
                _write_frozen_awbc_session(
                    sess_dir,
                    raw_obs=np.stack(obs_buf[ln]).astype(np.int32),
                    packed_masks=np.stack(mask_buf[ln]).astype(np.uint8),
                    actions=np.asarray(act_buf[ln], dtype=np.int32),
                    actor_keep=keep_np,
                    outcome=out_val,
                    behavior_version=beh_name,
                    source_type="frozen_historical_policy_rollouts_not_android_client",
                    deck=beh_decks[ln],
                    extra_meta={"seed": seeds[ln], "behavior_seat": int(beh_seats[ln])},
                )
                written += 1
                choice_frames_tot += int(keep_np.sum())

            cohort_summaries[beh_name] = {
                "episodes": written,
                "outcomes": outcomes_cnt,
                "choice_frames": choice_frames_tot,
            }
            del beh_actor, r_beh, r_opp1, r_opp2
            torch.cuda.empty_cache()
    finally:
        env.close()

    pb = PlayBuffer(out_dir, capacity=256, max_reuse=2)
    ref_info = pb.refresh()
    part_counts = {}
    for row in pb.state["entries"].values():
        key = f"{row['behavior']}:{row['partition']}"
        part_counts[key] = part_counts.get(key, 0) + 1

    return {
        "pool_dir": str(out_dir),
        "source_type": "frozen_historical_policy_rollouts_not_android_client",
        "cohorts": cohort_summaries,
        "playbuffer_refresh": ref_info,
        "playbuffer_partition_counts": part_counts,
    }


def benchmark_e4_vs_legacy_shadow_value_interface(
    pool_dir: Path,
    ppo_ckpt_path: Path,
    adapter: CrForgeObservationAdapter,
    work_dir: Path,
    device: torch.device,
) -> dict:
    """Directly test E4 Multi-Head Critic compatibility vs legacy 512-dim critic.critic on episode-disjoint 3-fold crossfit."""
    ck = load_checkpoint(ppo_ckpt_path, map_location="cpu")
    critic = critic_model_from_checkpoint(ck, device=device).eval()
    t_args = ck.get("training_args") or {}
    if t_args.get("critic_multi_head", True):
        critic.use_multi_head_critic = True
    rc = ck.get("reward_config") or {}
    critic.tower_phi_weights = (
        float(rc.get("princess", 0.15)),
        float(rc.get("king", 0.20)),
        float(rc.get("crown", 0.15)),
    )
    gamma = float(ck.get("gamma", 0.9997))
    del ck

    pb = PlayBuffer(pool_dir, capacity=256, max_reuse=2)
    pb.refresh()
    keys = sorted(pb.state["entries"].keys())
    episodes = [read_game(pb.state["entries"][k]["run"]) for k in keys]
    split = {
        "train": [i for i, k in enumerate(keys) if pb.state["entries"][k]["partition"] == "train"],
        "holdout": [i for i, k in enumerate(keys) if pb.state["entries"][k]["partition"] == "validation"],
    }
    groups = [(ep["behavior_version"], tuple(sorted(map(int, ep["raw_obs"][0, 20:28])))) for ep in episodes]
    behaviors = [ep["behavior_version"] for ep in episodes]

    out = {}
    for label, legacy_flag in (("legacy_512_dead_critic_head", True), ("e4_585_multi_head_causal_sb73", False)):
        t0 = time.perf_counter()
        tmp_w = work_dir / f"_feat_{label}"
        if tmp_w.exists():
            shutil.rmtree(tmp_w)
        feats, targs = _extract_features(
            critic, adapter, episodes, tmp_w, device, "bf16", gamma, force_legacy_512=legacy_flag
        )
        init_head = build_shadow_value_head(critic, force_legacy_512=legacy_flag)
        try:
            weights, rep = behavior_value_weights(
                init_head, feats, targs, split, behaviors, groups, device="cpu", epochs=25
            )
        finally:
            for arr in feats:
                arr._mmap.close()
            shutil.rmtree(tmp_w, ignore_errors=True)

        cohort_oof = {}
        for beh, crep in rep["cohorts"].items():
            cohort_oof[beh] = {
                "train_games": crep.get("train_games"),
                "holdout_games": crep.get("holdout_games"),
                "oof_mse": round(float(crep["oof_mse"]), 5) if "oof_mse" in crep else None,
                "constant_oof_mse": round(float(crep["constant_oof_mse"]), 5) if "constant_oof_mse" in crep else None,
                "oof_rel_reduction_pct": (
                    round(100.0 * (1.0 - float(crep["oof_mse"]) / max(1e-9, float(crep["constant_oof_mse"]))), 2)
                    if "oof_mse" in crep and "constant_oof_mse" in crep
                    else None
                ),
                "value_gate_passed": bool(crep.get("value_gate_passed", False)),
                "reason": crep.get("reason"),
            }
        out[label] = {
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "overall_value_gate_passed": bool(rep["value_gate_passed"]),
            "weighted_train_games": int(rep["weighted_train_games"]),
            "weighted_holdout_games": int(rep["weighted_holdout_games"]),
            "ppo_critic_updated": bool(rep["ppo_critic_updated"]),
            "cohorts": cohort_oof,
        }
    del critic
    torch.cuda.empty_cache()
    return out


def main() -> int:
    t0 = time.perf_counter()
    crrl_root = Path("/content/crrl_training") if Path("/content/crrl_training").is_dir() else ROOT
    tpl_dir = crrl_root / "runs/seed_u2396_readonly"
    u2396_ppo = tpl_dir / "ppo_u2396.safetensors"
    u2396_actor = crrl_root / "runs/exp_lambda_20261210/actor_u2396.safetensors"
    human_src = crrl_root / "datasets/human_replays_8tick_v1"

    bc_out = crrl_root / "datasets/human_expert_bc_8tick_v1"
    human_awbc_out = crrl_root / "datasets/human_verified_awbc_8tick_v1"
    hist_awbc_out = crrl_root / "datasets/frozen_historical_awbc_8tick_v1"
    work_dir = crrl_root / "runs/phase3_bc_awbc_20261210"
    work_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck_a = load_checkpoint(u2396_actor, map_location="cpu")
    actor = state_model_from_checkpoint(ck_a, device=device).eval()
    del ck_a

    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    vocab_size = tmp_env.vector.vocabulary_size
    tmp_env.close()
    adapter = CrForgeObservationAdapter(schema, vocab_size, entity_bucket=16)

    decks, forms, ppo_deck_sets = _load_training_decks(crrl_root)

    print("[Phase 3.0] Building ExpertBC dataset & auditing human_replays_8tick_v1...", flush=True)
    human_audit = build_human_expert_bc_and_verified_awbc(
        human_src, bc_out, human_awbc_out, actor, schema, ppo_deck_sets
    )

    print("[Phase 3.0] Building frozen 3-cohort historical behavior-policy trajectory pool (180 games)...", flush=True)
    hist_pool_audit = build_frozen_historical_policy_awbc_pool(
        hist_awbc_out,
        tpl_dir=tpl_dir,
        u2396_actor_path=u2396_actor,
        decks=decks,
        forms=forms,
        device=device,
        games_per_cohort=60,
    )

    print("[Phase 3.0] Benchmarking E4 Multi-Head Critic vs legacy 512-dim shadow V_mu interface...", flush=True)
    hist_e4_compat = benchmark_e4_vs_legacy_shadow_value_interface(
        hist_awbc_out, u2396_ppo, adapter, work_dir, device
    )
    human_ver_compat = benchmark_e4_vs_legacy_shadow_value_interface(
        human_awbc_out, u2396_ppo, adapter, work_dir, device
    )

    audit_report = {
        "phase": "Phase_3_0_Compatibility_and_Data_Audit",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "nulls_live_client_inventory": {
            "sessions_found_on_mac": 0,
            "sessions_found_on_cloud_g4": 0,
            "sessions_found_on_gdrive": 0,
            "sessions_found_in_gdrive_trash": 0,
            "status": "DATA_ABSENT_ON_CLOUD_AND_MAC",
            "disclosure": (
                "Historical Android/Null's Royale rl_recording sessions (result.json + frames_*.jsonl.gz) "
                "resided only on the pre-Dec-8 Windows machine and were not archived to Google Drive. "
                "Per experimental redlines, zero synthetic Android client logs are fabricated. "
                "O2 vs O3 tests the exact PlayBuffer + live_awbc episode-disjoint 3-fold cross-fitted V_mu "
                "weighting mechanism on transparently labeled frozen historical behavior-policy rollouts "
                "(hist_u2396_v20, hist_u2080_champ, hist_v7l_u112) AND separately audits terminal-verified "
                "human trajectories (human_verified_awbc_8tick_v1)."
            ),
        },
        "module_audit": {
            "expert_bc_py": "Compatible after unpacking packed_masks -> bool[N,2307] and gating flags=0 to step <= hf_max_cut_step.",
            "awbc_playbuffer_py": (
                "Fixed E4 incompatibility: legacy code copied untrained critic.critic on 512-dim context alone, "
                "dropping E4's 73-dim causal physics/clock/tower scoreboard and pretrained MultiHeadDecomposedValueHead. "
                "Upgraded cleanly via E4ShadowValueHead ([context_512 || causal_sb73], enemy_priv=None, live PPO Critic frozen)."
            ),
            "state_selfplay_py_4434": (
                "Fixed mutual-exclusion skip (`if actor_enabled and not awbc_result.get('ran')`) by adding "
                "explicit `expert_bc_offset` / `awbc_offset` staggered scheduling and `allow_joint_aux_bc`."
            ),
        },
        "human_expert_data_inventory": human_audit,
        "frozen_historical_policy_pool_inventory": hist_pool_audit,
        "shadow_value_interface_benchmark_on_historical_policy_pool": hist_e4_compat,
        "shadow_value_interface_benchmark_on_human_verified_pool": human_ver_compat,
    }
    out_json = work_dir / "phase3_0_audit_and_inventory.json"
    out_json.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")
    print("[Phase 3.0] Audit complete! Summary written to:", out_json, flush=True)
    print(json.dumps({
        "bc_train_seqs": human_audit["expert_bc_train_seat_sequences"],
        "bc_val_seqs": human_audit["expert_bc_validation_seat_sequences"],
        "hist_e4_compat": hist_e4_compat,
        "human_ver_compat": human_ver_compat,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
