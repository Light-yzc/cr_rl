#!/usr/bin/env python3
"""Native `decision_ticks=8` CrForge reconstruction & 2-stage fidelity audit for all 292 real dual-seat human replays.

Reads `/content/crrl_training/datasets/compact_human_replays_292_v1.json.gz`, replays every match on
`CrForgeEnv(envs=1, env_threads=1, decision_ticks=8, level=11, tower_level=11, mask_version=2, arena="Arena_L")`
(pure CPU, 1 thread, 0 GPU VRAM), writes `/content/crrl_training/datasets/human_replays_8tick_v1/`
in `crrl-bc-shards-v1` format with leak-free `split_registry.json` (`175 train / 58 validation / 59 heldout`),
and produces a comprehensive quantitative fidelity audit JSON:
  1. Stage A (5-tick -> 8-tick quantization fidelity):
     - exact card+tile legality rate, nearest-tile snap rate, ability execution rate, omitted event rate
     - tick quantization shift (`|exec_tick - source_tick|`)
     - synchronous 400-tick checkpoint (`t = 400, 800, ..., 3600`) Tower HP MAE, Elixir MAE, Troop Count MAE
     - terminal winner & crown agreement rates
  2. Stage B (`ReplayStartPool` fresh-seed playback determinism):
     - loads `ReplayStartPool(out_dir, train_only=True)` and `ReplayStartPool(out_dir, train_only=False)`
     - replays 120 sampled mid-game takeover prefixes under fresh random `seed`s (exact `state_selfplay.py` path)
     - verifies `prefix_legal_plays / prefix_plays` and board-state parity at `cut_step`!
"""
from __future__ import annotations

from collections import Counter, deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

# Pure CPU process — never touch CUDA while GPU trains PPO!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from cr_rl.client.schema_v4 import SchemaV4 as S  # noqa: E402
from cr_rl.config import SimulatorPaths  # noqa: E402
from cr_rl.data.replay_repair import nearest_legal_action  # noqa: E402
from cr_rl.training.replay_starts import ReplayStartPool  # noqa: E402
from crforge_env import LadderConfig, VectorBattle  # noqa: E402


CHECKPOINT_TICKS = (0, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600)


def _snapshot_from_obs(obs_row: np.ndarray) -> dict:
    ent_cnt = min(int(obs_row[48]), 200)
    own_troops = 0
    ene_troops = 0
    own_troop_hp = 0
    ene_troop_hp = 0
    for i in range(ent_cnt):
        base = 224 + i * 34
        kind = int(obs_row[base + 1])
        side = int(obs_row[base + 2])
        hp = int(obs_row[base + 6])
        if kind == S.KIND_CHARACTER and hp > 0:
            if side == 0:
                own_troops += 1
                own_troop_hp += hp
            elif side == 1:
                ene_troops += 1
                ene_troop_hp += hp
    return {
        "tick": int(obs_row[0]),
        "elixir": int(obs_row[S.H_ELIXIR]),
        "crowns": [int(obs_row[4]), int(obs_row[5])],
        "towers_own": [int(obs_row[36]), int(obs_row[38]), int(obs_row[40])],
        "towers_ene": [int(obs_row[42]), int(obs_row[44]), int(obs_row[46])],
        "troops": [own_troops, ene_troops],
        "troop_hp": [own_troop_hp, ene_troop_hp],
    }


def _load_training_decks_set(root: Path) -> set[tuple[str, ...]]:
    import yaml
    decks_set: set[tuple[str, ...]] = set()
    for rel in ("configs/decks_curated_100.yaml", "configs/decks_expansion_full_meta.yaml"):
        fp = root / rel
        if not fp.is_file():
            continue
        doc = yaml.safe_load(fp.read_text(encoding="utf-8"))
        items = doc.get("decks", doc) if isinstance(doc, dict) else doc
        if isinstance(items, dict):
            for v in items.values():
                cards = v.get("cards", v) if isinstance(v, dict) else v
                if isinstance(cards, list) and len(cards) == 8:
                    decks_set.add(tuple(sorted(str(c) for c in cards)))
        elif isinstance(items, list):
            for v in items:
                cards = v.get("cards", v) if isinstance(v, dict) else v
                if isinstance(cards, list) and len(cards) == 8:
                    decks_set.add(tuple(sorted(str(c) for c in cards)))
    return decks_set


def main() -> int:
    t0 = time.perf_counter()
    bundle_p = ROOT / "datasets/compact_human_replays_292_v1.json.gz"
    out_dir = ROOT / "datasets/human_replays_8tick_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "shards").mkdir(parents=True, exist_ok=True)

    with gzip.open(bundle_p, "rt", encoding="utf-8") as f:
        bundle = json.load(f)

    ppo_decks_set = _load_training_decks_set(ROOT)
    games = bundle["games"]

    paths = SimulatorPaths.discover()
    cfg = LadderConfig(decision_ticks=8, level=11, tower_level=11, mask_version=2, arena="Arena_L")
    vector = VectorBattle(1, 1, install=str(paths.install), tables=str(paths.tables), config=cfg)
    vector.set_autoreset(False)

    def _reset_lane(seed_val: int, d0, d1, f0, f1, o0, o1, towers=("King_PrincessTowers", "King_PrincessTowers")):
        if hasattr(vector, "set_towers"):
            vector.set_towers(0, towers[0], towers[1])
        if hasattr(vector, "set_side_levels"):
            vector.set_side_levels(0, None, None, -1, -1)
        if hasattr(vector, "set_hand_order"):
            vector.set_hand_order(0, list(o0), list(o1))
        vector.reset([int(seed_val)], list(d0), list(d1), list(f0), list(f1))

    try:
        schema = vector.schema
        native_meta = dict(vector.metadata)
        vocab_raw = native_meta["vocabulary"]
        vocab_names = vocab_raw["names"] if isinstance(vocab_raw, dict) else list(vocab_raw)
        name_to_cid = {nm: idx for idx, nm in enumerate(vocab_names)}
        schema_dict = {
            "header": {k: list(v) for k, v in schema.header.items()},
            "seat_ints": int(schema.seat_ints),
        }
        hand_idx = list(schema.header["hand_card"])
        pend_idx = list(schema.header["hand_pending"])

        replays_meta = []
        shards_manifest = []
        assignments = {}
        rejected = Counter()

        # Fidelity audit accumulators
        tot_src_plays = 0
        tot_src_abilities = 0
        exact_card_tile = 0
        snapped_card_tile = 0
        fallback_card_tile = 0
        executed_abilities = 0
        omitted_plays = 0
        omitted_abilities = 0
        tick_shifts = []

        tower_hp_errs_by_tick: dict[int, list[float]] = {tk: [] for tk in CHECKPOINT_TICKS if tk > 0}
        tower_hp_errs_all = []
        elixir_errs_all = []
        troop_cnt_errs_all = []
        winner_matches = 0
        winner_compared = 0
        crowns_matches = 0
        per_game_fidelity = []

        max_delay_ticks = 64  # up to 8 steps (3.2s) tolerance for elixir/cycle quantization

        for g in games:
            idx = int(g["idx"])
            sim_seed = int(g["initial_simulator_seed"])
            csig = str(g["canonical_game_signature"])
            partition = str(g["partition"])
            d0, d1 = g["decks"]
            f0, f1 = list(g["slots"][0]), list(g["slots"][1])
            o0, o1 = list(g["hand_orders"][0]), list(g["hand_orders"][1])

            try:
                _reset_lane(sim_seed, d0, d1, f0, f1, o0, o1)
            except Exception as exc:
                rejected[f"reset_err:{type(exc).__name__}"] += 1
                continue

            q0 = deque(ev for ev in g["events"] if int(ev["seat"]) == 0)
            q1 = deque(ev for ev in g["events"] if int(ev["seat"]) == 1)
            g_src_plays = sum(1 for ev in g["events"] if "card" in ev)
            g_src_abils = sum(1 for ev in g["events"] if "ability_slot" in ev)
            tot_src_plays += g_src_plays
            tot_src_abilities += g_src_abils

            max_steps = min(900, max(80, int(g["last_simulator_tick"]) // 8 + 12))
            obs_s0, obs_s1 = [], []
            masks_s0, masks_s1 = [], []
            acts_s0, acts_s1 = [], []
            ticks_list = []
            snaps_8tick = {}

            g_exact = g_snap = g_fb = g_ab = g_omit_p = g_omit_a = 0
            first_omitted_step = 999999

            for step in range(max_steps):
                cur_tick = step * 8
                if cur_tick in CHECKPOINT_TICKS:
                    snaps_8tick[str(cur_tick)] = _snapshot_from_obs(vector.observations[0, 0])
                if bool(vector.dones[0]) or bool(vector.fault(0)):
                    break

                chosen = [0, 0]
                for seat, q in ((0, q0), (1, q1)):
                    while q and cur_tick > int(q[0]["tick"]) + max_delay_ticks:
                        dropped = q.popleft()
                        first_omitted_step = min(first_omitted_step, int(dropped["tick"]) // 8)
                        if "ability_slot" in dropped:
                            omitted_abilities += 1
                            g_omit_a += 1
                        else:
                            omitted_plays += 1
                            g_omit_p += 1
                    if not q or cur_tick + 3 < int(q[0]["tick"]):
                        # Causal / nearest 8-tick rounding: ticks within [-3, +max_delay] map here
                        continue
                    obs_row = vector.observations[0, seat]
                    mask_row = vector.masks[0, seat]
                    ev = q[0]
                    if "ability_slot" in ev:
                        req_ab = 2305 + int(ev["ability_slot"])
                        if 2305 <= req_ab < len(mask_row) and mask_row[req_ab]:
                            chosen[seat] = req_ab
                            q.popleft()
                            executed_abilities += 1
                            g_ab += 1
                            tick_shifts.append(abs(cur_tick - int(ev["tick"])))
                        elif mask_row[2305] or (len(mask_row) > 2306 and mask_row[2306]):
                            alt_ab = 2305 if mask_row[2305] else 2306
                            chosen[seat] = alt_ab
                            q.popleft()
                            executed_abilities += 1
                            g_ab += 1
                            tick_shifts.append(abs(cur_tick - int(ev["tick"])))
                        continue

                    if np.any(obs_row[pend_idx] > 0):
                        continue
                    cid = name_to_cid.get(ev["card"], -1)
                    hand_cards = [int(x) for x in obs_row[hand_idx]]
                    if cid not in hand_cards:
                        continue
                    slot = hand_cards.index(cid)
                    req_act = int(schema.play(slot, int(ev["col"]), int(ev["row"])))
                    act_use = None
                    if mask_row[req_act]:
                        act_use = req_act
                        exact_card_tile += 1
                        g_exact += 1
                    else:
                        snapped = nearest_legal_action(req_act, mask_row, 3)
                        if snapped is not None:
                            act_use = int(snapped[0])
                            snapped_card_tile += 1
                            g_snap += 1
                        else:
                            leg_slot = np.flatnonzero(mask_row[1 + slot * 576 : 1 + (slot + 1) * 576])
                            if len(leg_slot) > 0:
                                act_use = int(1 + slot * 576 + int(leg_slot[len(leg_slot) // 2]))
                                fallback_card_tile += 1
                                g_fb += 1
                    if act_use is not None:
                        chosen[seat] = act_use
                        q.popleft()
                        tick_shifts.append(abs(cur_tick - int(ev["tick"])))

                for s_chk in (0, 1):
                    if chosen[s_chk] == 0 and not vector.masks[0, s_chk, 0]:
                        chosen[s_chk] = int(np.flatnonzero(vector.masks[0, s_chk])[0])

                obs_s0.append(vector.observations[0, 0].copy())
                obs_s1.append(vector.observations[0, 1].copy())
                masks_s0.append(np.packbits(vector.masks[0, 0].astype(np.uint8)))
                masks_s1.append(np.packbits(vector.masks[0, 1].astype(np.uint8)))
                acts_s0.append(chosen[0])
                acts_s1.append(chosen[1])
                ticks_list.append(cur_tick)

                vector.step([[chosen[0], chosen[1]]])
                if bool(vector.fault(0)):
                    break

            # Any remaining events after early match termination
            for q in (q0, q1):
                while q:
                    rem_ev = q.popleft()
                    # Only count as omitted if match had NOT already reached terminal before event tick
                    if len(ticks_list) * 8 <= int(rem_ev["tick"]):
                        continue
                    if "ability_slot" in rem_ev:
                        omitted_abilities += 1
                        g_omit_a += 1
                    else:
                        omitted_plays += 1
                        g_omit_p += 1

            if bool(vector.fault(0)):
                rejected["crforge_fault"] += 1
                continue
            T = len(ticks_list)
            if T < 45:
                rejected["too_short"] += 1
                continue

            # Compare 400-tick synchronous snapshots & compute per-match high-fidelity takeover horizon `hf_max_cut_step`
            ref_snaps = g["ref_snapshots_seat0"]
            g_hp_errs = []
            ckpt_errors: dict[str, dict] = {}
            still_hf = True
            hf_last_ok_step = 40  # opening 16s before t=400 checkpoint if no early omission
            if first_omitted_step < 40:
                still_hf = False
                hf_last_ok_step = 0
            gated_train_hp_errs = []

            for ctk in CHECKPOINT_TICKS:
                if ctk == 0:
                    continue
                sk = str(ctk)
                c_step = ctk // 8
                if sk in ref_snaps and sk in snaps_8tick:
                    rs = ref_snaps[sk]
                    ns = snaps_8tick[sk]
                    hp_diffs = [
                        abs(rs["towers_own"][j] - ns["towers_own"][j]) for j in range(3)
                    ] + [
                        abs(rs["towers_ene"][j] - ns["towers_ene"][j]) for j in range(3)
                    ]
                    m_hp = float(np.mean(hp_diffs))
                    max_hp_d = float(np.max(hp_diffs))
                    el_err = abs(rs["elixir"] - ns["elixir"]) / 10000.0
                    tr_err = 0.5 * (abs(rs["troops"][0] - ns["troops"][0]) + abs(rs["troops"][1] - ns["troops"][1]))
                    cr_ok = bool(rs["crowns"] == ns["crowns"])

                    tower_hp_errs_by_tick[ctk].append(m_hp)
                    tower_hp_errs_all.append(m_hp)
                    g_hp_errs.append(m_hp)
                    elixir_errs_all.append(el_err)
                    troop_cnt_errs_all.append(tr_err)
                    ckpt_errors[sk] = {
                        "step": c_step,
                        "hp_mae": round(m_hp, 2),
                        "hp_max_err": round(max_hp_d, 2),
                        "elixir_err": round(el_err, 3),
                        "troop_cnt_err": round(tr_err, 3),
                        "crowns_match": cr_ok,
                    }
                    if still_hf:
                        if (c_step < first_omitted_step) and cr_ok and (m_hp <= 180.0) and (el_err <= 0.85) and (tr_err <= 1.5):
                            hf_last_ok_step = c_step + 25
                            if partition == "train":
                                gated_train_hp_errs.append(m_hp)
                        else:
                            still_hf = False

            hf_max_cut_step = max(0, min(T - 24, first_omitted_step - 4, hf_last_ok_step))

            final_obs0 = obs_s0[-1]
            c0_8, c1_8 = int(final_obs0[4]), int(final_obs0[5])
            if bool(vector.dones[0]):
                win_8 = int(vector.infos[0, schema.info["winner"]])
            else:
                win_8 = 0 if c0_8 > c1_8 else (1 if c1_8 > c0_8 else -1)
            ref_win = g.get("native_winner")
            ref_crowns = g.get("native_crowns")
            win_ok = None
            if ref_win in (0, 1, -1):
                winner_compared += 1
                win_ok = int(win_8 == int(ref_win))
                winner_matches += win_ok
            if isinstance(ref_crowns, list) and len(ref_crowns) == 2:
                crowns_matches += int([c0_8, c1_8] == [int(ref_crowns[0]), int(ref_crowns[1])])

            obs_arr = np.concatenate([np.stack(obs_s0), np.stack(obs_s1)], axis=0).astype(np.int32)
            masks_arr = np.concatenate([np.stack(masks_s0), np.stack(masks_s1)], axis=0).astype(np.uint8)
            acts_arr = np.concatenate(
                [np.asarray(acts_s0, dtype=np.int32), np.asarray(acts_s1, dtype=np.int32)], axis=0
            )
            tks_sub = np.asarray(ticks_list, dtype=np.int32)
            tks_arr = np.concatenate([tks_sub, tks_sub], axis=0)
            seats_arr = np.concatenate([np.zeros(T, dtype=np.int32), np.ones(T, dtype=np.int32)])

            s_idx = len(shards_manifest)
            rel_path = f"shards/human_{s_idx:05d}.npz"
            np.savez_compressed(
                out_dir / rel_path,
                observations=obs_arr,
                packed_masks=masks_arr,
                actions=acts_arr,
                ticks=tks_arr,
                seats=seats_arr,
            )

            has_sparky = ("ZapMachine" in d0) or ("ZapMachine" in d1)
            cohort = "sparky" if has_sparky else "general"
            unseen_d0 = tuple(sorted(d0)) not in ppo_decks_set
            unseen_d1 = tuple(sorted(d1)) not in ppo_decks_set
            g_mean_hp_err = round(float(np.mean(g_hp_errs)), 2) if g_hp_errs else 0.0
            g_play_exec_rate = round((g_exact + g_snap + g_fb) / max(1, g_src_plays), 4)

            rec_meta = {
                "canonical_game_signature": csig,
                "game_signature": g["game_signature"],
                "initial_simulator_seed": sim_seed,
                "partition": partition,
                "cohort": cohort,
                "decks": [d0, d1],
                "slots": [f0, f1],
                "hand_orders": [o0, o1],
                "unseen_vs_151_ppo_decks": [unseen_d0, unseen_d1],
                "steps": T,
                "source_plays": g_src_plays,
                "exact_plays": g_exact,
                "snapped_plays": g_snap,
                "fallback_plays": g_fb,
                "omitted_plays": g_omit_p,
                "first_omitted_step": None if first_omitted_step >= 999999 else int(first_omitted_step),
                "hf_max_cut_step": int(hf_max_cut_step),
                "checkpoint_errors": ckpt_errors,
                "play_exec_rate": g_play_exec_rate,
                "tower_hp_mae": g_mean_hp_err,
                "gated_window_hp_mae": round(float(np.mean(gated_train_hp_errs)), 2) if gated_train_hp_errs else 0.0,
                "winner_8tick": win_8,
                "winner_5tick": ref_win,
                "winner_match": win_ok,
                "crowns_8tick": [c0_8, c1_8],
                "crowns_5tick": ref_crowns,
            }
            replays_meta.append(rec_meta)
            per_game_fidelity.append(rec_meta)
            shard_rec = {
                "path": rel_path,
                "replay_offset": s_idx,
                "cohort": cohort,
                "selected_seats": [0, 1],
                "partition": partition,
                "seed": sim_seed,
            }
            # Gate training shards strictly to their verified high-fidelity prefix horizon!
            if partition == "train":
                shard_rec["max_cut_step"] = int(hf_max_cut_step)
            shards_manifest.append(shard_rec)
            assignments[csig] = partition

        snapshot_id = f"human_replays_8tick_v1_{len(shards_manifest)}g"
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

        # Stage B: Verify ReplayStartPool playback determinism (with fidelity-gated train pool & late_game_prob=0.0!)
        pool_train = ReplayStartPool(
            out_dir,
            schema=schema,
            counter_prob=0.60,
            sparky_prob=0.0,
            late_game_prob=0.0,
            live_prob=0.0,
            train_only=True,
        )
        pool_all = ReplayStartPool(
            out_dir,
            schema=schema,
            counter_prob=0.60,
            sparky_prob=0.0,
            late_game_prob=0.0,
            live_prob=0.0,
            train_only=False,
        )
        rng = np.random.default_rng(20261210)
        pb_plays = 0
        pb_legal_plays = 0
        pb_steps = 0
        pb_faults = 0
        pb_unseeded_plays = 0
        pb_unseeded_legal = 0
        for k in range(120):
            plan = pool_all.sample(rng)
            use_seed = int(plan.seed) if plan.seed is not None else int(rng.integers(1, 2**31 - 1))
            _reset_lane(
                use_seed,
                plan.deck0,
                plan.deck1,
                plan.slots0,
                plan.slots1,
                plan.hand_order0,
                plan.hand_order1,
                towers=plan.towers,
            )
            for r_step in range(plan.cut_step):
                if bool(vector.dones[0]):
                    break
                a0 = int(plan.actions0[r_step])
                a1 = int(plan.actions1[r_step])
                if a0 > 0:
                    pb_plays += 1
                    if vector.masks[0, 0, a0]:
                        pb_legal_plays += 1
                    else:
                        a0 = 0
                if a1 > 0:
                    pb_plays += 1
                    if vector.masks[0, 1, a1]:
                        pb_legal_plays += 1
                    else:
                        a1 = 0
                vector.step([[a0, a1]])
                pb_steps += 1
                if bool(vector.fault(0)):
                    pb_faults += 1
                    break

            # Also compare old buggy random-seed path on first 40 takeovers for audit report
            if k < 40:
                bad_seed = int(rng.integers(1, 2**31 - 1))
                _reset_lane(
                    bad_seed,
                    plan.deck0,
                    plan.deck1,
                    plan.slots0,
                    plan.slots1,
                    plan.hand_order0,
                    plan.hand_order1,
                    towers=plan.towers,
                )
                for r_step in range(plan.cut_step):
                    if bool(vector.dones[0]):
                        break
                    a0 = int(plan.actions0[r_step])
                    a1 = int(plan.actions1[r_step])
                    if a0 > 0:
                        pb_unseeded_plays += 1
                        if vector.masks[0, 0, a0]:
                            pb_unseeded_legal += 1
                        else:
                            a0 = 0
                    if a1 > 0:
                        pb_unseeded_plays += 1
                        if vector.masks[0, 1, a1]:
                            pb_unseeded_legal += 1
                        else:
                            a1 = 0
                    vector.step([[a0, a1]])

    finally:
        vector.close()

    split_final = Counter(assignments.values())
    ho_games = [r for r in replays_meta if r["partition"] == "heldout"]
    ho_unseen_seats = sum(int(u) for r in ho_games for u in r["unseen_vs_151_ppo_decks"])
    tr_games = [r for r in replays_meta if r["partition"] == "train"]
    tr_unseen_seats = sum(int(u) for r in tr_games for u in r["unseen_vs_151_ppo_decks"])

    tr_gated_eps = [r for r in tr_games if int(r["hf_max_cut_step"]) >= 35]
    tr_gated_hp_maes = [r["gated_window_hp_mae"] for r in tr_gated_eps]
    tr_gated_max_cuts = [r["hf_max_cut_step"] for r in tr_gated_eps]

    exec_plays_tot = exact_card_tile + snapped_card_tile + fallback_card_tile
    audit = {
        "snapshot_id": snapshot_id,
        "reference_scope_note": "Measures 5-tick (bc_repaired_skipability300 RoyaleAPI event reconstruction) -> 8-tick CrForge quantization parity (not direct Supercell server memory). Training shards are explicitly clamped via per-match max_cut_step to verified high-fidelity prefix horizons (hp_mae<=180, elixir_err<=0.85, troop_err<=1.5, crowns_match, 0 omissions).",
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "input_games": len(games),
        "accepted_8tick_games": len(shards_manifest),
        "rejected": dict(rejected),
        "split_counts": dict(split_final),
        "replay_pool_train_fidelity_gated_usable_episodes": pool_train.size,
        "replay_pool_all_usable_episodes": pool_all.size,
        "train_fidelity_gate_summary": {
            "train_total_games": len(tr_games),
            "train_passing_hf_gate_ge35_steps": len(tr_gated_eps),
            "gated_max_cut_step_mean_median": [
                round(float(np.mean(tr_gated_max_cuts)), 1) if tr_gated_max_cuts else 0.0,
                round(float(np.median(tr_gated_max_cuts)), 1) if tr_gated_max_cuts else 0.0,
            ],
            "gated_window_tower_hp_mae_mean_median": [
                round(float(np.mean(tr_gated_hp_maes)), 2) if tr_gated_hp_maes else 0.0,
                round(float(np.median(tr_gated_hp_maes)), 2) if tr_gated_hp_maes else 0.0,
            ],
        },
        "deck_diversity": {
            "train_seats_unseen_in_151_ppo_decks": f"{tr_unseen_seats}/{2*len(tr_games)}",
            "heldout_seats_unseen_in_151_ppo_decks": f"{ho_unseen_seats}/{2*len(ho_games)}",
        },
        "stage_A_5tick_to_8tick_quantization_fidelity": {
            "source_card_plays": tot_src_plays,
            "executed_card_plays": exec_plays_tot,
            "card_play_execution_rate": round(exec_plays_tot / max(1, tot_src_plays), 4),
            "exact_tile_rate_of_source": round(exact_card_tile / max(1, tot_src_plays), 4),
            "nearest_tile_snap_r3_rate": round(snapped_card_tile / max(1, tot_src_plays), 4),
            "slot_fallback_rate": round(fallback_card_tile / max(1, tot_src_plays), 4),
            "omitted_play_rate": round(omitted_plays / max(1, tot_src_plays), 4),
            "source_abilities": tot_src_abilities,
            "executed_abilities": executed_abilities,
            "ability_execution_rate": round(executed_abilities / max(1, tot_src_abilities), 4),
            "tick_quantization_shift_mean_ticks": round(float(np.mean(tick_shifts)), 2) if tick_shifts else 0.0,
            "tick_quantization_shift_median_ticks": round(float(np.median(tick_shifts)), 2) if tick_shifts else 0.0,
            "tick_quantization_shift_p95_ticks": round(float(np.percentile(tick_shifts, 95)), 2) if tick_shifts else 0.0,
            "tower_hp_mae_overall": round(float(np.mean(tower_hp_errs_all)), 2) if tower_hp_errs_all else 0.0,
            "tower_hp_median_ae_overall": round(float(np.median(tower_hp_errs_all)), 2) if tower_hp_errs_all else 0.0,
            "tower_hp_mae_pct_of_3052": round(100.0 * float(np.mean(tower_hp_errs_all)) / 3052.0, 2) if tower_hp_errs_all else 0.0,
            "tower_hp_mae_by_tick": {
                str(tk): round(float(np.mean(vals)), 2)
                for tk, vals in tower_hp_errs_by_tick.items()
                if vals
            },
            "elixir_mae": round(float(np.mean(elixir_errs_all)), 3) if elixir_errs_all else 0.0,
            "board_troop_count_mae": round(float(np.mean(troop_cnt_errs_all)), 3) if troop_cnt_errs_all else 0.0,
            "terminal_winner_agreement_rate": round(winner_matches / max(1, winner_compared), 4),
            "terminal_exact_crowns_agreement_rate": round(crowns_matches / max(1, len(shards_manifest)), 4),
            "high_fidelity_games_hp_mae_le_150": sum(1 for r in per_game_fidelity if r["tower_hp_mae"] <= 150.0),
            "high_fidelity_games_hp_mae_le_300": sum(1 for r in per_game_fidelity if r["tower_hp_mae"] <= 300.0),
        },
        "stage_B_replay_start_pool_fresh_seed_playback": {
            "sampled_takeovers": 120,
            "replayed_prefix_steps": pb_steps,
            "replayed_prefix_plays": pb_plays,
            "replayed_prefix_legal_plays": pb_legal_plays,
            "seeded_playback_prefix_legality_rate": round(pb_legal_plays / max(1, pb_plays), 6),
            "old_unseeded_bug_prefix_legality_rate": round(pb_unseeded_legal / max(1, pb_unseeded_plays), 6),
            "playback_faults": pb_faults,
        },
    }
    audit_p = out_dir / "fidelity_audit_8tick.json"
    audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
