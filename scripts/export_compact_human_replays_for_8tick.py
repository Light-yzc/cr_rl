#!/usr/bin/env python3
"""Extract a compact (<2 MB) deterministic bundle of all 292 real dual-seat human replays
from `artifacts/bc_repaired_skipability300` for native `decision_ticks=8` CrForge reconstruction
and fidelity auditing on Cloud G4.

Guarantees:
1. Both seats of every match share one `canonical_game_signature` and receive the exact same
   deterministic SHA256 split (`train` 60% / `validation` 20% / `heldout` 20%) -> ZERO match leakage.
2. Extracts exact opening `decks`, `slots` (plain/evo/hero), and `hand_orders` ([hand0..3, queue0..3])
   cross-verified between `opening_cycle_inference` and `tick=0` `observations` header.
3. Extracts every play / ability event `(tick, seat, act_5, slot, col, row, card_name, is_ability)`.
4. Extracts reference 5-tick physical state snapshots at `tick in {0, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600}`
   (exact multiples of `lcm(5, 8) = 40` ticks!) plus terminal state so 8-tick CrForge reconstruction
   can measure exact tower HP MAE, crown/winner match rate, elixir MAE, and board unit count/HP MAE.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cr_rl.client.schema_v4 import SchemaV4 as S  # noqa: E402


CHECKPOINT_TICKS = (0, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200, 3600)


def _snapshot_from_obs(obs_row: np.ndarray) -> dict:
    # Header towers at H_TOWERS=36:
    # own_king_hp(36), own_king_max(37), own_left_hp(38), own_left_max(39), own_right_hp(40), own_right_max(41)
    # ene_king_hp(42), ene_king_max(43), ene_left_hp(44), ene_left_max(45), ene_right_hp(46), ene_right_max(47)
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


def main() -> int:
    src_dir = ROOT / "artifacts/bc_repaired_skipability300"
    meta = json.loads((src_dir / "human_bc_reconstructed.json").read_text(encoding="utf-8"))
    vocab_raw = meta["vocabulary"]
    vocab = vocab_raw["names"] if isinstance(vocab_raw, dict) else list(vocab_raw)

    replays_meta = meta["replays"]
    live_files = sorted((src_dir / "reconstructed_replays").glob("*.live.npz"))
    assert len(replays_meta) == 292 and len(live_files) == 292, (len(replays_meta), len(live_files))

    # Index live files by game_signature prefix (`<game_signature>_<row7d>.live.npz`)
    live_by_gsig: dict[str, Path] = {}
    for lf in live_files:
        stem = lf.name[:-len(".live.npz")]
        gsig = stem.rsplit("_", 1)[0]
        live_by_gsig[gsig] = lf

    # Deterministic 60% train (175) / 20% validation (58) / 20% heldout (59) split by SHA256(canonical_game_signature)
    scored = []
    for idx, r in enumerate(replays_meta):
        csig = str(r["canonical_game_signature"])
        h = hashlib.sha256(f"sim2real_v1:{csig}".encode("utf-8")).hexdigest()
        scored.append((h, idx, csig))
    scored.sort(key=lambda x: x[0])
    split_by_idx: dict[int, str] = {}
    for rank, (_, idx, _) in enumerate(scored):
        if rank < 175:
            split_by_idx[idx] = "train"
        elif rank < 175 + 58:
            split_by_idx[idx] = "validation"
        else:
            split_by_idx[idx] = "heldout"

    bundle_games = []
    total_plays = 0
    total_abilities = 0
    hand_order_verified = 0
    train_decks_set: set[tuple[str, ...]] = set()

    for idx, r in enumerate(replays_meta):
        gsig = str(r["game_signature"])
        csig = str(r["canonical_game_signature"])
        lf = live_by_gsig[gsig]
        with np.load(lf, allow_pickle=False) as z:
            obs = z["observations"]
            acts = z["actions"]
            ticks = z["ticks"]
            seats = z["seats"]

        decks_out = []
        slots_out = []
        orders_out = []
        seat_rows = {}
        for s in (0, 1):
            rows_s = np.flatnonzero(seats == s)
            rows_s = rows_s[np.argsort(ticks[rows_s], kind="stable")]
            seat_rows[s] = rows_s
            obs0 = obs[rows_s[0]]
            d_ids = [int(x) for x in obs0[S.H_DECK : S.H_DECK + 8]]
            d_names = [str(vocab[cid]) for cid in d_ids]
            sl_flags = [int(x) for x in obs0[S.H_DECK_SLOTS : S.H_DECK_SLOTS + 8]]
            hq_ids = [int(x) for x in obs0[S.H_HAND_CARD : S.H_HAND_CARD + 4]] + [
                int(x) for x in obs0[S.H_QUEUE : S.H_QUEUE + 4]
            ]
            id2pos = {cid: pos for pos, cid in enumerate(d_ids)}
            order = [id2pos[cid] for cid in hq_ids]
            assert sorted(order) == list(range(8)), f"Bad opening order in {csig} seat {s}: {order}"
            oci = r.get("opening_cycle_inference")
            meta_decks = r.get("decks")
            if (
                oci and s < len(oci) and isinstance(oci[s], dict) and oci[s].get("order")
                and meta_decks and s < len(meta_decks)
            ):
                if [d_names[p] for p in order] == [meta_decks[s][p] for p in oci[s]["order"]]:
                    hand_order_verified += 1
            decks_out.append(d_names)
            slots_out.append(sl_flags)
            orders_out.append(order)

        partition = split_by_idx[idx]
        if partition == "train":
            for dn in decks_out:
                train_decks_set.add(tuple(sorted(dn)))

        # Extract all non-WAIT events
        events = []
        for s in (0, 1):
            for r_i in seat_rows[s]:
                a = int(acts[r_i])
                if a <= 0:
                    continue
                tk = int(ticks[r_i])
                obs_r = obs[r_i]
                if a >= 2305:
                    total_abilities += 1
                    ab_slot = a - 2305
                    events.append({
                        "tick": tk,
                        "seat": s,
                        "act": a,
                        "ability_slot": ab_slot,
                    })
                else:
                    total_plays += 1
                    slot = (a - 1) // 576
                    rem = (a - 1) % 576
                    row = rem // 18
                    col = rem % 18
                    cid = int(obs_r[S.H_HAND_CARD + slot])
                    card_name = str(vocab[cid])
                    events.append({
                        "tick": tk,
                        "seat": s,
                        "act": a,
                        "slot": slot,
                        "col": col,
                        "row": row,
                        "card": card_name,
                    })
        events.sort(key=lambda e: (e["tick"], e["seat"]))

        # Reference snapshots from seat 0 perspective at multiples of 400 ticks + final
        r0_rows = seat_rows[0]
        tk_to_row0 = {int(ticks[ri]): ri for ri in r0_rows}
        snaps = {}
        for ctk in CHECKPOINT_TICKS:
            if ctk in tk_to_row0:
                snaps[str(ctk)] = _snapshot_from_obs(obs[tk_to_row0[ctk]])
        last_ri0 = int(r0_rows[-1])
        snaps["final"] = _snapshot_from_obs(obs[last_ri0])

        bundle_games.append({
            "idx": idx,
            "canonical_game_signature": csig,
            "game_signature": gsig,
            "replay_tag": r.get("replay_tag"),
            "partition": partition,
            "initial_simulator_seed": int(r["initial_simulator_seed"]),
            "decks": decks_out,
            "slots": slots_out,
            "hand_orders": orders_out,
            "coverage": float(r.get("coverage", 1.0)),
            "omitted_commands": int(r.get("omitted_commands", 0)),
            "last_simulator_tick": int(ticks[last_ri0]),
            "native_winner": r.get("native_winner"),
            "native_crowns": r.get("native_crowns"),
            "events": events,
            "ref_snapshots_seat0": snaps,
        })

    # Compute unseen-deck rate in heldout vs train_decks_set
    ho_seats = 0
    ho_unseen_seats = 0
    for g in bundle_games:
        if g["partition"] == "heldout":
            for dn in g["decks"]:
                ho_seats += 1
                if tuple(sorted(dn)) not in train_decks_set:
                    ho_unseen_seats += 1

    split_counts = Counter(g["partition"] for g in bundle_games)
    payload = {
        "version": "compact_human_replays_292_v1",
        "source": "artifacts/bc_repaired_skipability300",
        "source_decision_ticks": 5,
        "target_decision_ticks": 8,
        "games_count": len(bundle_games),
        "split_counts": dict(split_counts),
        "total_card_plays": total_plays,
        "total_abilities": total_abilities,
        "hand_order_cross_verified_seats": hand_order_verified,
        "heldout_seat_decks_unseen_in_train_human": f"{ho_unseen_seats}/{ho_seats}",
        "games": bundle_games,
    }

    out_gz = src_dir / "compact_human_replays_292_v1.json.gz"
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_gz, "wb", compresslevel=9) as f:
        f.write(raw_bytes)
    sha = hashlib.sha256(out_gz.read_bytes()).hexdigest()
    print(json.dumps({
        "out_gz": str(out_gz),
        "gz_bytes": out_gz.stat().st_size,
        "raw_bytes": len(raw_bytes),
        "sha256": sha,
        "split_counts": dict(split_counts),
        "total_card_plays": total_plays,
        "total_abilities": total_abilities,
        "hand_order_cross_verified_seats": f"{hand_order_verified}/{2*len(bundle_games)}",
        "heldout_seat_decks_unseen_in_train_human": f"{ho_unseen_seats}/{ho_seats}",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
