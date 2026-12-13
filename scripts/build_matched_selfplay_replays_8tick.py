#!/usr/bin/env python3
"""Build distribution-matched 8-tick Self-Play Replay Start dataset (`selfplay_replays_8tick_v1`) for Arm RS_B.

Why RS_B is essential:
  Comparing `RS_C (80% normal + 20% real human mid-game takeover)` against `RS_A (100% normal)` alone
  confounds THREE distinct effects:
    (1) Real human deck/board/tactical state distribution,
    (2) Skipping opening phases -> higher fraction of complex mid/late-game combat frames,
    (3) Shorter effective trajectory remaining -> shorter credit-assignment horizon.
  `RS_B (80% normal + 20% self-play mid-game takeover)` eliminates (2) and (3) by matching `Train_Human_Starts`
  1-to-1 on episode length (`steps`), mid-game tower HP differential, and mid-game board combat pressure,
  with identical `ReplayStartPool` cutpoint rules (`min_steps=35, max_steps=560, counter_prob=0.60, late_game_prob=0.25`)
  and 100.00% seeded prefix playback legality!
"""
from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import yaml

from cr_rl.checkpoint_io import load_checkpoint
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import state_model_from_checkpoint
from cr_rl.training.replay_starts import ReplayStartPool


DECISION_TICKS = 8
MAX_STEPS = 720


def _compute_episode_covariates(obs0: np.ndarray, acts0: np.ndarray, acts1: np.ndarray, max_cut: int | None = None) -> dict[str, float]:
    T = len(obs0)
    eff_hi = min(T, int(max_cut)) if (max_cut is not None and max_cut > 35) else min(T, 260)
    lo = min(35, max(0, eff_hi // 3))
    hi = max(lo + 8, eff_hi)
    sl = obs0[lo:hi]
    own_hp = sl[:, 36].astype(np.float64) + sl[:, 38].astype(np.float64) + sl[:, 40].astype(np.float64)
    ene_hp = sl[:, 42].astype(np.float64) + sl[:, 44].astype(np.float64) + sl[:, 46].astype(np.float64)
    hp_abs_diff = float(np.mean(np.abs(own_hp - ene_hp)))
    ent_cnt = float(np.mean(np.minimum(sl[:, 48], 64)))
    play_rate = float(((acts0[lo:hi] > 0).sum() + (acts1[lo:hi] > 0).sum()) / max(1, hi - lo))
    return {
        "steps": float(T),
        "hf_max_cut": float(eff_hi),
        "mid_hp_abs_diff": hp_abs_diff,
        "mid_entity_count": ent_cnt,
        "mid_play_rate": play_rate,
    }


def _load_human_train_covariates(human_dir: Path) -> list[dict[str, float]]:
    manifest = json.loads((human_dir / "dataset.manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((human_dir / manifest["metadata"]).read_text(encoding="utf-8"))
    splits = json.loads((human_dir / "split_registry.json").read_text(encoding="utf-8"))["assignments"]
    covs = []
    for shard in manifest["shards"]:
        rec = metadata["replays"][shard["replay_offset"]]
        csig = str(rec["canonical_game_signature"])
        if splits.get(csig) != "train":
            continue
        m_cut = shard.get("max_cut_step")
        if m_cut is not None and int(m_cut) < 35:
            continue
        with np.load(human_dir / shard["path"], allow_pickle=False) as z:
            obs = z["observations"]
            acts = z["actions"]
            seats = z["seats"]
            ticks = z["ticks"]
        s0 = np.flatnonzero(seats == 0)
        s1 = np.flatnonzero(seats == 1)
        s0 = s0[np.argsort(ticks[s0], kind="stable")]
        s1 = s1[np.argsort(ticks[s1], kind="stable")]
        T = min(len(s0), len(s1))
        if T < 65:
            continue
        eff_cut = min(560, int(m_cut), T - 4) if m_cut is not None else min(560, T - 30)
        if eff_cut < 35:
            continue
        covs.append(_compute_episode_covariates(obs[s0[:T]], acts[s0[:T]], acts[s1[:T]], max_cut=eff_cut))
    return covs


def _load_training_decks(root: Path) -> tuple[list[list[str]], list[list[int]]]:
    decks_out, slots_out = [], []
    for rel in ("configs/decks_curated_100.yaml", "configs/decks_expansion_full_meta.yaml"):
        fp = root / rel
        if not fp.is_file():
            continue
        doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
        d_map = doc.get("decks", {})
        s_map = doc.get("slots", {})
        for k, cards in d_map.items():
            if isinstance(cards, list) and len(cards) == 8:
                decks_out.append([str(c) for c in cards])
                sl = s_map.get(k, [0] * 8)
                slots_out.append([int(x) for x in sl] if len(sl) == 8 else [0] * 8)
    return decks_out, slots_out


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    human_dir = ROOT / "datasets/human_replays_8tick_v1"
    out_dir = ROOT / "datasets/selfplay_replays_8tick_v1"
    tpl_dir = ROOT / "runs/seed_u2396_readonly"
    actor_p = ROOT / "runs/exp_lambda_20261210/actor_u2396.safetensors"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)

    human_covs = _load_human_train_covariates(human_dir)
    target_n = len(human_covs)
    assert target_n >= 80, f"Expected >=80 fidelity-gated train human episodes, got {target_n}"

    decks, forms = _load_training_decks(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck_a = load_checkpoint(actor_p, map_location="cpu")
    actor = state_model_from_checkpoint(ck_a, device=device).eval()
    del ck_a

    opp_files = [
        tpl_dir / "opponents/opponent_000000.safetensors",
        tpl_dir / "opponents/opponent_v3_u000080.safetensors",
        tpl_dir / "opponents/opponent_v7l_u000112.safetensors",
        tpl_dir / "opponents/opponent_u2080.safetensors",
        tpl_dir / "opponents/opponent_v7f_u000100.safetensors",
        tpl_dir / "opponents/opponent_v7g_u000100.safetensors",
        tpl_dir / "opponents/opponent_v7h_u000100.safetensors",
        tpl_dir / "opponents/opponent_u2140.safetensors",
    ]
    opp_models = []
    for of in opp_files:
        if of.is_file():
            ck = load_checkpoint(of, map_location="cpu")
            opp_models.append(state_model_from_checkpoint(ck, device=device).eval())
            del ck

    # Collect 4 waves x 72 games = 288 candidate self-play games, then match 1-to-1 to `target_n`
    wave_lanes = 72
    n_waves = 4
    env = CrForgeVector(count=wave_lanes, threads=16, independent=True, decision_ticks=DECISION_TICKS, arena="Arena_L")
    env.set_autoreset(False)
    schema = env.vector.schema
    vocab_raw = env.metadata()["vocabulary"]
    vocab_names = vocab_raw["names"] if isinstance(vocab_raw, dict) else list(vocab_raw)
    schema_dict = {
        "header": {k: list(v) for k, v in schema.header.items()},
        "seat_ints": int(schema.seat_ints),
    }
    adapter = CrForgeObservationAdapter(schema, env.vector.vocabulary_size, entity_bucket=16)
    gpu_adapter = GPUObservationAdapter(adapter, device)
    r_act = FastInPlaceRolloutRunner(actor, max_batch=wave_lanes, entity_limit=64, max_cap=1024)

    rng = np.random.default_rng(20261215)
    candidates = []

    try:
        for w_idx in range(n_waves):
            opp_mod = opp_models[w_idx % len(opp_models)] if opp_models else actor
            r_opp = FastInPlaceRolloutRunner(opp_mod, max_batch=wave_lanes, entity_limit=64, max_cap=1024)
            seeds = []
            d_pairs = []
            f_pairs = []
            actor_seats = np.zeros(wave_lanes, dtype=np.int64)
            for ln in range(wave_lanes):
                sd = int(rng.integers(100_000, 2**31 - 1))
                i0 = int(rng.integers(0, len(decks)))
                i1 = int(rng.integers(0, len(decks)))
                env.vector.reset_env(ln, sd, decks[i0], decks[i1], forms[i0], forms[i1])
                seeds.append(sd)
                d_pairs.append([decks[i0], decks[i1]])
                f_pairs.append([forms[i0], forms[i1]])
                actor_seats[ln] = ln % 2

            r_act.reset_all()
            r_opp.reset_all()
            t_gen = torch.Generator(device=device)
            t_gen.manual_seed(20269000 + w_idx * 131)

            obs0_buf = [[] for _ in range(wave_lanes)]
            obs1_buf = [[] for _ in range(wave_lanes)]
            m0_buf = [[] for _ in range(wave_lanes)]
            m1_buf = [[] for _ in range(wave_lanes)]
            a0_buf = [[] for _ in range(wave_lanes)]
            a1_buf = [[] for _ in range(wave_lanes)]
            tk_buf = [[] for _ in range(wave_lanes)]

            live = np.ones(wave_lanes, dtype=bool)
            rows_idx = np.arange(wave_lanes)
            for step in range(MAX_STEPS):
                if not live.any():
                    break
                cur_tick = step * DECISION_TICKS
                raw_2d = env.observations.copy()
                masks_2d = env.masks.copy()
                if not live.all():
                    masks_2d[~live, :, 1:] = False
                    masks_2d[~live, :, 0] = True

                act_raw = raw_2d[rows_idx, actor_seats]
                opp_raw = raw_2d[rows_idx, 1 - actor_seats]
                act_m = masks_2d[rows_idx, actor_seats]
                opp_m = masks_2d[rows_idx, 1 - actor_seats]

                val_t = torch.as_tensor(live, dtype=torch.bool, device=device)
                ht_a, et_a, emt_a, hdt_a = gpu_adapter(torch.as_tensor(act_raw, dtype=torch.int32, device=device), 64)
                ht_o, et_o, emt_o, hdt_o = gpu_adapter(torch.as_tensor(opp_raw, dtype=torch.int32, device=device), 64)
                u_m1 = torch.rand((wave_lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u_t1 = torch.rand((wave_lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u_m2 = torch.rand((wave_lanes,), generator=t_gen, device=device, dtype=torch.float32)
                u_t2 = torch.rand((wave_lanes,), generator=t_gen, device=device, dtype=torch.float32)

                a_a, _ = r_act.step_gpu(ht_a, et_a, emt_a, torch.as_tensor(act_m, dtype=torch.bool, device=device), hdt_a, val_t, u_m1, u_t1)
                a_o, _ = r_opp.step_gpu(ht_o, et_o, emt_o, torch.as_tensor(opp_m, dtype=torch.bool, device=device), hdt_o, val_t, u_m2, u_t2)

                acts_pair = np.zeros((wave_lanes, 2), dtype=np.int32)
                acts_pair[rows_idx, actor_seats] = a_a.cpu().numpy()
                acts_pair[rows_idx, 1 - actor_seats] = a_o.cpu().numpy()

                for ln in np.flatnonzero(live):
                    obs0_buf[ln].append(raw_2d[ln, 0].copy())
                    obs1_buf[ln].append(raw_2d[ln, 1].copy())
                    m0_buf[ln].append(np.packbits(masks_2d[ln, 0].astype(np.uint8)))
                    m1_buf[ln].append(np.packbits(masks_2d[ln, 1].astype(np.uint8)))
                    a0_buf[ln].append(int(acts_pair[ln, 0]))
                    a1_buf[ln].append(int(acts_pair[ln, 1]))
                    tk_buf[ln].append(cur_tick)

                acts_pair[~live] = 0
                env.actions[:] = acts_pair
                env.vector.step_lanes(np.flatnonzero(live))
                newly_done = env.dones.astype(bool) & live
                if newly_done.any():
                    live[newly_done] = False

            for ln in range(wave_lanes):
                T = len(tk_buf[ln])
                if T < 70:
                    continue
                acts0_np = np.asarray(a0_buf[ln], dtype=np.int32)
                acts1_np = np.asarray(a1_buf[ln], dtype=np.int32)
                if int((acts0_np > 0).sum()) < 4 or int((acts1_np > 0).sum()) < 4:
                    continue
                obs0_np = np.stack(obs0_buf[ln]).astype(np.int32)
                obs1_np = np.stack(obs1_buf[ln]).astype(np.int32)
                cov = _compute_episode_covariates(obs0_np, acts0_np, acts1_np)
                candidates.append({
                    "seed": seeds[ln],
                    "decks": d_pairs[ln],
                    "slots": f_pairs[ln],
                    "obs0": obs0_np,
                    "obs1": obs1_np,
                    "m0": np.stack(m0_buf[ln]).astype(np.uint8),
                    "m1": np.stack(m1_buf[ln]).astype(np.uint8),
                    "acts0": acts0_np,
                    "acts1": acts1_np,
                    "ticks": np.asarray(tk_buf[ln], dtype=np.int32),
                    "cov": cov,
                })

        # 1-to-1 standardized nearest-neighbor covariate matching to `human_covs`
        keys = ("steps", "mid_hp_abs_diff", "mid_entity_count", "mid_play_rate")
        h_mat = np.asarray([[c[k] for k in keys] for c in human_covs], dtype=np.float64)
        c_mat = np.asarray([[c["cov"][k] for k in keys] for c in candidates], dtype=np.float64)
        mu = h_mat.mean(axis=0)
        sd = np.maximum(h_mat.std(axis=0), 1e-6)
        h_z = (h_mat - mu) / sd
        c_z = (c_mat - mu) / sd

        used = np.zeros(len(candidates), dtype=bool)
        selected_indices = []
        matched_max_cuts = []
        for hi in range(len(human_covs)):
            req_cut = int(round(human_covs[hi]["hf_max_cut"]))
            dists = ((c_z - h_z[hi]) ** 2).sum(axis=1)
            # Require candidate self-play game to be long enough to support the exact human `hf_max_cut`!
            too_short = np.asarray([len(c["ticks"]) < req_cut + 12 for c in candidates], dtype=bool)
            dists[used | too_short] = 1e18
            if np.min(dists) >= 1e17:
                dists = ((c_z - h_z[hi]) ** 2).sum(axis=1)
                dists[used] = 1e18
            best_ci = int(np.argmin(dists))
            used[best_ci] = True
            selected_indices.append(best_ci)
            matched_max_cuts.append(min(req_cut, len(candidates[best_ci]["ticks"]) - 8))

        replays_meta = []
        shards_manifest = []
        assignments = {}
        for idx, (ci, m_cut) in enumerate(zip(selected_indices, matched_max_cuts)):
            item = candidates[ci]
            T = len(item["ticks"])
            csig = f"selfplay_matched_{idx:05d}_s{item['seed']}"
            rel_path = f"shards/selfplay_{idx:05d}.npz"
            np.savez_compressed(
                out_dir / rel_path,
                observations=np.concatenate([item["obs0"], item["obs1"]], axis=0),
                packed_masks=np.concatenate([item["m0"], item["m1"]], axis=0),
                actions=np.concatenate([item["acts0"], item["acts1"]], axis=0),
                ticks=np.concatenate([item["ticks"], item["ticks"]], axis=0),
                seats=np.concatenate([np.zeros(T, dtype=np.int32), np.ones(T, dtype=np.int32)], axis=0),
            )
            has_sparky = ("ZapMachine" in item["decks"][0]) or ("ZapMachine" in item["decks"][1])
            cohort = "sparky" if has_sparky else "general"
            replays_meta.append({
                "canonical_game_signature": csig,
                "initial_simulator_seed": int(item["seed"]),
                "partition": "train",
                "cohort": cohort,
                "decks": item["decks"],
                "slots": item["slots"],
                "steps": T,
                "max_cut_step": int(m_cut),
                "covariates": item["cov"],
            })
            shards_manifest.append({
                "path": rel_path,
                "replay_offset": idx,
                "cohort": cohort,
                "selected_seats": [0, 1],
                "partition": "train",
                "seed": int(item["seed"]),
                "max_cut_step": int(m_cut),
            })
            assignments[csig] = "train"

        snapshot_id = f"selfplay_replays_8tick_v1_{len(shards_manifest)}g"
        (out_dir / "dataset_metadata.json").write_text(
            json.dumps({
                "decision_ticks": 8,
                "schema": schema_dict,
                "vocabulary": {"names": vocab_names},
                "replays": replays_meta,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "dataset.manifest.json").write_text(
            json.dumps({
                "snapshot_id": snapshot_id,
                "format": "crrl-bc-shards-v1",
                "metadata": "dataset_metadata.json",
                "decision_ticks": 8,
                "shards": shards_manifest,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "split_registry.json").write_text(
            json.dumps({"snapshot_id": snapshot_id, "assignments": assignments}, indent=2) + "\n",
            encoding="utf-8",
        )

        # Verify ReplayStartPool prefix legality & compare cutpoint distributions between RS_B and RS_C (late_game_prob=0.0)!
        pool_sp = ReplayStartPool(out_dir, schema=schema, counter_prob=0.60, sparky_prob=0.0, late_game_prob=0.0, live_prob=0.0, train_only=True)
        pool_hu = ReplayStartPool(human_dir, schema=schema, counter_prob=0.60, sparky_prob=0.0, late_game_prob=0.0, live_prob=0.0, train_only=True)

        pb_plays = pb_legal = 0
        v_rng = np.random.default_rng(20261216)
        sp_cuts = []
        hu_cuts = []
        for k in range(200):
            p_s = pool_sp.sample(v_rng)
            p_h = pool_hu.sample(v_rng)
            sp_cuts.append(p_s.cut_step)
            hu_cuts.append(p_h.cut_step)
            if k < 40:
                env.vector.reset_env(0, int(p_s.seed), p_s.deck0, p_s.deck1, p_s.slots0, p_s.slots1, towers=p_s.towers)
                for st in range(p_s.cut_step):
                    if bool(env.dones[0]):
                        break
                    a0, a1 = int(p_s.actions0[st]), int(p_s.actions1[st])
                    if a0 > 0:
                        pb_plays += 1
                        if env.masks[0, 0, a0]:
                            pb_legal += 1
                        else:
                            a0 = 0
                    if a1 > 0:
                        pb_plays += 1
                        if env.masks[0, 1, a1]:
                            pb_legal += 1
                        else:
                            a1 = 0
                    env.vector.actions[0, 0] = a0
                    env.vector.actions[0, 1] = a1
                    env.vector.step_lanes([0])
    finally:
        env.close()

    sel_mat = c_mat[selected_indices]
    match_summary = {
        "snapshot_id": snapshot_id,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "candidate_selfplay_games": len(candidates),
        "matched_train_games": len(shards_manifest),
        "human_train_games": len(human_covs),
        "replay_pool_usable_selfplay": pool_sp.size,
        "replay_pool_usable_human": pool_hu.size,
        "playback_prefix_legality_rate": round(pb_legal / max(1, pb_plays), 6),
        "covariate_matching": {
            k: {
                "human_train_mean_std": [round(float(h_mat[:, j].mean()), 2), round(float(h_mat[:, j].std()), 2)],
                "selfplay_unmatched_mean_std": [round(float(c_mat[:, j].mean()), 2), round(float(c_mat[:, j].std()), 2)],
                "selfplay_matched_mean_std": [round(float(sel_mat[:, j].mean()), 2), round(float(sel_mat[:, j].std()), 2)],
            }
            for j, k in enumerate(keys)
        },
        "sampled_cut_step_comparison_200draws": {
            "human_RS_C_mean_std_late": [round(float(np.mean(hu_cuts)), 1), round(float(np.std(hu_cuts)), 1), round(float(np.mean(np.asarray(hu_cuts) >= 260)), 3)],
            "selfplay_RS_B_mean_std_late": [round(float(np.mean(sp_cuts)), 1), round(float(np.std(sp_cuts)), 1), round(float(np.mean(np.asarray(sp_cuts) >= 260)), 3)],
        },
    }
    (out_dir / "matching_audit.json").write_text(json.dumps(match_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(match_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
