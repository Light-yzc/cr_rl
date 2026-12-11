#!/usr/bin/env python3
"""Multi-Source Human Replay Completion, Tiered Quality Filtering & Model-Direct 8-Tick Shard Builder.

Ingests, globally deduplicates, strictly anti-leakage filters (`0` overlap with all `612` matches across
`human_replays_8tick_v1` + `Blind Holdout v2/v3/v4`), reconstructs on `CrForge` (`decision_ticks=8`,
`level=11`, `tower_level=11`, `mask_version=2`, `Arena_L`) with tower-troop completion, opening-hand
cycle inference, bounded time/spatial completion, and 3-tier clean prefix salvaging, and packs directly
into lossless sparse model-direct macro-shards (`crrl-model-direct-bc-v2`, ~180x compression).

Sources combined (in priority order):
  1. `A1A2CV3/IL_Replay_1115` (`32` shards, `156,160` 1v1 matches — `119,539` Ultimate Champion!)
  2. `VanguardX101/IL_Replay` (`52` shards, `252,238` 1v1 matches)
  3. `Cochon123/clash-royale-replays` (`cleaned-legacy`, `1,592` unique 1v1 matches)
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request

# Pure CPU orchestration & workers — reserve GPU 100% for concurrent 44.30M BC training!
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cr_rl.config import SimulatorPaths
from cr_rl.data.direct_bc_format import (
    DENSE_FRAME_EQUIVALENT_BYTES,
    DIRECT_BC_FORMAT,
    DirectEpisodeRecord,
    encode_dense_seat_to_direct_episode,
    write_direct_bc_shard,
)
from cr_rl.data.opening_cycle import infer_opening_cycle, native_opening_deals, reorder_for_deal
from cr_rl.data.replay_repair import nearest_legal_action
from cr_rl.training.persistence import atomic_json, file_sha256
from import_il_replay import ALIASES, normalise, slot_flag
from prepare_cochon_replays import convert_match as convert_cochon_match

TOWER_MAP: dict[str | None, str] = {
    "tower-princess": "King_PrincessTowers",
    "cannoneer": "King_CannonTowers",
    "dagger-duchess": "King_KnifeTowers",
    "royal-chef": "King_ChefTowers",
    None: "King_PrincessTowers",
    "": "King_PrincessTowers",
}

SOURCE_IDS = {
    "A1A2CV3/IL_Replay_1115": 1,
    "VanguardX101/IL_Replay": 2,
    "Cochon123/clash-royale-replays": 3,
}


def _download_url(url: str, dest: Path, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_name(dest.name + f".part.{os.getpid()}.{threading.get_ident()}")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cr-rl-bc-builder/2.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            if tmp.stat().st_size <= 0:
                raise IOError(f"Downloaded empty file from {url}")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url} -> {dest}: {last_err}")


def acquire_all_raw_parquets(raw_cache_dir: Path, download_threads: int = 8) -> list[dict[str, Any]]:
    """Download/cache all 85 source parquet files across IL_Replay_1115, IL_Replay, and Cochon123."""
    raw_cache_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, int, str, Path]] = []

    # 1. A1A2CV3/IL_Replay_1115 (32 shards)
    for i in range(32):
        rel = f"part-{i:06d}.parquet"
        url = f"https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/replays/{rel}"
        tasks.append(("A1A2CV3/IL_Replay_1115", 1, url, raw_cache_dir / "il_replay_1115" / rel))

    # 2. VanguardX101/IL_Replay (52 shards)
    for i in range(52):
        rel = f"part-{i:06d}.parquet"
        url = f"https://huggingface.co/datasets/VanguardX101/IL_Replay/resolve/main/replays/{rel}"
        tasks.append(("VanguardX101/IL_Replay", 2, url, raw_cache_dir / "il_replay_v1" / rel))

    t0 = time.perf_counter()
    print(f"[Acquire] Ensuring {len(tasks)} HuggingFace parquet shards + Cochon123 in {raw_cache_dir}...", flush=True)
    with ThreadPoolExecutor(max_workers=download_threads) as pool:
        futs = {pool.submit(_download_url, u, d): (src, sid, d) for src, sid, u, d in tasks}
        done_cnt = 0
        for fut in as_completed(futs):
            fut.result()
            done_cnt += 1
            if done_cnt % 16 == 0 or done_cnt == len(tasks):
                print(f"  [Acquire] {done_cnt}/{len(tasks)} parquet shards ready ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Cochon123 cleaned-legacy -> convert once to parquet
    cochon_dir = raw_cache_dir / "cochon123_cleaned"
    cochon_pq = cochon_dir / "cochon_cleaned_legacy.parquet"
    if not cochon_pq.is_file():
        m_p = _download_url(
            "https://huggingface.co/datasets/Cochon123/clash-royale-replays/resolve/main/cleaned-legacy/matches.jsonl",
            cochon_dir / "matches.jsonl",
        )
        e_p = _download_url(
            "https://huggingface.co/datasets/Cochon123/clash-royale-replays/resolve/main/cleaned-legacy/events.jsonl",
            cochon_dir / "events.jsonl",
        )
        evs_by_bid: dict[str, list[dict]] = {}
        for line in e_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ev = json.loads(line)
                evs_by_bid.setdefault(ev["battle_id"], []).append(ev)
        rows = []
        for line in m_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            try:
                payload = convert_cochon_match(m, evs_by_bid.get(m["battle_id"], []))
            except Exception:
                continue
            rows.append({
                "replay_tag": payload["source"]["replay_tag"],
                "battle_type": "unknown_1v1",
                "game_mode": "Ranked",
                "result": str(m.get("winner") or ""),
                "team_crowns": int((m.get("crowns") or {}).get("team", 0) or 0),
                "opponent_crowns": int((m.get("crowns") or {}).get("opponent", 0) or 0),
                "payload_json": json.dumps(payload, separators=(",", ":")),
            })
        tmp_pq = cochon_pq.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(rows), tmp_pq)
        tmp_pq.replace(cochon_pq)
        print(f"  [Acquire] Converted Cochon123 cleaned-legacy -> {len(rows)} rows", flush=True)

    catalog: list[dict[str, Any]] = []
    for src, sid, _, dest in sorted(tasks, key=lambda x: (x[1], str(x[3]))):
        catalog.append({"source": src, "source_id": sid, "parquet_path": str(dest)})
    catalog.append({
        "source": "Cochon123/clash-royale-replays",
        "source_id": 3,
        "parquet_path": str(cochon_pq),
    })
    return catalog


def _load_card_vocabulary(tables_dir: Path) -> tuple[set[str], dict[str, str]]:
    cards: set[str] = set()
    for name in ("spells_characters", "spells_buildings", "spells_other"):
        cards.update(json.loads((tables_dir / f"{name}.json").read_text(encoding="utf-8"))["rows"])
    vocab = {normalise(name): name for name in cards}
    return cards, vocab


def map_card_entry(card: dict[str, Any], vocab: dict[str, str], cards: set[str]) -> str | None:
    raw = card.get("name") or re.sub(r"-(ev\d+|hero)$", "", str(card.get("card_key", "")))
    key = normalise(str(raw))
    res = ALIASES.get(key, vocab.get(key))
    return res if res in cards else None


def parse_and_canonicalize_row(
    row: dict[str, Any],
    vocab: dict[str, str],
    cards: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a raw parquet row into canonical decks, forms, towers, events, and seat-invariant signature."""
    try:
        payload = json.loads(row["payload_json"])
    except Exception:
        return None, "bad_json"

    sv = payload.get("schema_version")
    if sv not in ("royaleapi-battle-actions.v1", "royaleapi-battle-replay.v1"):
        return None, "unsupported_schema"
    is_1115 = sv == "royaleapi-battle-replay.v1"

    battle = payload.get("battle") or {}
    decks: list[list[str]] = []
    forms: list[list[int]] = []
    towers: list[str] = []
    for side in ("team", "opponent"):
        players = (battle.get(side) or {}).get("players") or []
        if len(players) != 1:
            return None, "not_1v1"
        pl = players[0]
        tc_key = (pl.get("tower_card") or {}).get("card_key")
        if tc_key not in TOWER_MAP:
            return None, "unsupported_tower"
        towers.append(TOWER_MAP[tc_key])
        raw_deck = pl.get("deck") or []
        if len(raw_deck) != 8:
            return None, "deck_len_ne_8"
        names = [map_card_entry(c, vocab, cards) for c in raw_deck]
        if any(n is None for n in names) or len(set(names)) != 8:
            return None, "unmapped_or_dup_deck_card"
        decks.append([str(n) for n in names])
        forms.append([0 if n == "Mirror" else int(slot_flag(c)) for n, c in zip(names, raw_deck)])

    raw_events = payload.get("events") or []
    canon_events: list[tuple[int, int, str, str, tuple[int, int] | None]] = []
    play_count = 0
    for idx_e, ev in enumerate(raw_events):
        kd = ev.get("kind")
        if kd not in ("play_card", "ability", "activate_ability", "ability_activation"):
            continue
        side_str = ev.get("side")
        if side_str == "team":
            sd = 0
        elif side_str == "opponent":
            sd = 1
        else:
            return None, "invalid_side"
        tick_20hz = int(ev.get("replay_tick_20hz", -1))
        if tick_20hz < 0:
            return None, "negative_tick"

        if kd == "play_card":
            cands = ev.get("deck_card_key_candidates") or ([ev["card_key"]] if ev.get("card_key") else [])
            mapped_card = None
            for ck in cands:
                base = re.sub(r"-(ev\d+|hero)$", "", str(ck))
                cand_nm = map_card_entry({"name": base}, vocab, cards)
                if cand_nm in decks[sd]:
                    mapped_card = cand_nm
                    break
            if mapped_card is None:
                return None, "unmapped_play_event"
            coords = ev.get("coordinates") or {}
            nwu = coords.get("native_world_units")
            if not nwu or "x" not in nwu or "y" not in nwu:
                return None, "missing_coords"
            nx, ny = int(nwu["x"]), int(nwu["y"])
            # Normalize IL_Replay_1115 (inversion_applied absent) into Vanguard's canonical X convention!
            if is_1115 and not coords.get("inversion_applied", False):
                nx_canon = 18000 - nx
            else:
                nx_canon = nx
            sx, sy = (18000 - nx_canon, ny) if sd == 0 else (nx_canon, 32000 - ny)
            col = max(0, min(17, sx // 1000))
            row_i = max(0, min(31, sy // 1000))
            canon_events.append((tick_20hz, sd, "play_card", mapped_card, (col, row_i)))
            play_count += 1
        else:
            cands = ev.get("deck_card_key_candidates") or ev.get("ability_source_candidates") or (
                [ev["card_key"]] if ev.get("card_key") else []
            )
            mapped_ab = ""
            for ck in cands:
                base = re.sub(r"-(ev\d+|hero)$", "", str(ck))
                cand_nm = map_card_entry({"name": base}, vocab, cards)
                if cand_nm in decks[sd]:
                    mapped_ab = str(cand_nm)
                    break
            canon_events.append((tick_20hz, sd, "ability", mapped_ab, None))

    if play_count < 12:
        return None, "too_few_plays"

    # Canonical seat-flip-invariant signature matching build_blind_human_holdout_v2.py!
    d_sets = [sorted(zip(d, s, strict=True)) for d, s in zip(decks, forms, strict=True)]
    ev_sig_0 = [(t, s, k, c if k == "play_card" else c, list(xy) if xy else None) for t, s, k, c, xy in canon_events]
    ev_sig_1 = [(t, 1 - s, k, c if k == "play_card" else c, list(xy) if xy else None) for t, s, k, c, xy in canon_events]
    n_str = json.dumps([d_sets, sorted(ev_sig_0, key=lambda x: (x[0], x[1], x[2], x[3]))], sort_keys=True)
    f_str = json.dumps([d_sets[::-1], sorted(ev_sig_1, key=lambda x: (x[0], x[1], x[2], x[3]))], sort_keys=True)
    signature = hashlib.sha256(min(n_str, f_str).encode("utf-8")).hexdigest()

    tag = str((payload.get("source") or {}).get("replay_tag") or row.get("replay_tag") or signature)
    res_str = str(row.get("result") or battle.get("result") or "").lower()
    tc0 = row.get("team_crowns")
    tc1 = row.get("opponent_crowns")
    if tc0 is None:
        tc0 = (battle.get("team") or {}).get("crowns", 0)
    if tc1 is None:
        tc1 = (battle.get("opponent") or {}).get("crowns", 0)

    return {
        "signature": signature,
        "replay_tag": tag,
        "decks": decks,
        "forms": forms,
        "towers": towers,
        "events": canon_events,
        "play_count": play_count,
        "result_str": res_str,
        "team_crowns": int(tc0 or 0),
        "opponent_crowns": int(tc1 or 0),
    }, None


def _prescan_one_parquet(args_tup: tuple[int, dict[str, Any], str]) -> dict[str, Any]:
    file_idx, entry, tables_dir_str = args_tup
    cards, vocab = _load_card_vocabulary(Path(tables_dir_str))
    p_path = Path(entry["parquet_path"])
    pf = pq.ParquetFile(p_path)
    cols = [c for c in ("replay_tag", "game_mode", "result", "team_crowns", "opponent_crowns", "payload_json") if c in pf.schema_arrow.names]
    valid_rows: list[tuple[int, str]] = []
    rejects: Counter[str] = Counter()
    raw_count = 0
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        for row in batch.to_pylist():
            r_idx = raw_count
            raw_count += 1
            parsed, err = parse_and_canonicalize_row(row, vocab, cards)
            if parsed is None:
                rejects[str(err)] += 1
            else:
                valid_rows.append((r_idx, parsed["signature"], parsed["replay_tag"]))
    return {
        "file_idx": file_idx,
        "source": entry["source"],
        "source_id": entry["source_id"],
        "parquet_path": str(p_path),
        "raw_rows": raw_count,
        "valid_rows": valid_rows,
        "rejects": dict(rejects),
    }


def _reconstruct_macro_shard_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Pure-CPU worker process: runs CrForge 8-tick completion & writes 1 atomic `.npz` macro-shard."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx950m -Xms192m -XX:+UseSerialGC")
    brew_java = Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")
    if brew_java.joinpath("lib/server/libjvm.dylib").exists():
        os.environ["JAVA_HOME"] = str(brew_java)

    from crforge_env import LadderConfig, VectorBattle

    shard_name = str(task["shard_name"])
    partition = str(task["partition"])
    out_dir = Path(task["out_dir"])
    shard_out = out_dir / "shards" / shard_name
    receipt_out = out_dir / "receipts" / (Path(shard_name).stem + ".json")
    if shard_out.is_file() and receipt_out.is_file():
        try:
            rec_cached = json.loads(receipt_out.read_text(encoding="utf-8"))
            if rec_cached.get("empty", False) or int(shard_out.stat().st_size) == int(rec_cached.get("compressed_bytes", -1)):
                return rec_cached
        except Exception:
            pass

    t0 = time.perf_counter()
    paths = SimulatorPaths.discover()
    cards, vocab = _load_card_vocabulary(paths.tables)

    # Group assigned items by parquet file so each parquet is read sequentially once!
    by_file: dict[str, dict[int, tuple[int, str]]] = {}
    for src_id, pq_path, row_idx, expected_sig in task["items"]:
        by_file.setdefault(pq_path, {})[int(row_idx)] = (int(src_id), str(expected_sig))

    loaded_matches: list[tuple[int, dict[str, Any]]] = []
    for pq_path, wanted_map in by_file.items():
        pf = pq.ParquetFile(pq_path)
        max_wanted = max(wanted_map.keys())
        cols = [c for c in ("replay_tag", "game_mode", "result", "team_crowns", "opponent_crowns", "payload_json") if c in pf.schema_arrow.names]
        cur = 0
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            b_len = batch.num_rows
            if cur + b_len <= min(wanted_map.keys()):
                cur += b_len
                continue
            for row in batch.to_pylist():
                if cur in wanted_map:
                    src_id, exp_sig = wanted_map[cur]
                    parsed, _ = parse_and_canonicalize_row(row, vocab, cards)
                    if parsed is not None and parsed["signature"] == exp_sig:
                        loaded_matches.append((src_id, parsed))
                cur += 1
            if cur > max_wanted:
                break

    cfg = LadderConfig(decision_ticks=8, level=11, tower_level=11, mask_version=2, arena="Arena_L")
    episodes_out: list[DirectEpisodeRecord] = []
    stats_counter: Counter[str] = Counter()
    form_cache: dict[tuple[str, int], int] = {}

    with VectorBattle(1, 1, install=str(paths.install), tables=str(paths.tables), config=cfg) as vec:
        vec.set_autoreset(False)
        schema = vec.schema
        hand_idx = list(schema.header["hand_card"])
        pend_idx = list(schema.header["hand_pending"])
        ent_cnt_col = int(schema.header["entity_count"][0])
        vocab_raw = vec.metadata["vocabulary"]
        vocab_names = vocab_raw["names"] if isinstance(vocab_raw, dict) else list(vocab_raw)
        name_to_cid = {nm: idx for idx, nm in enumerate(vocab_names)}

        for src_id, m in loaded_matches:
            decks = m["decks"]
            forms = [list(f) for f in m["forms"]]
            towers = m["towers"]
            sig = m["signature"]
            seed = int.from_bytes(hashlib.sha256(m["replay_tag"].encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
            if seed == 0:
                seed = 1

            # Apply cached form sanitization first
            for s_i in (0, 1):
                for c_i in range(8):
                    fl = forms[s_i][c_i]
                    if fl != 0 and form_cache.get((decks[s_i][c_i], fl)) == 0:
                        forms[s_i][c_i] = 0

            vec.set_towers(0, towers[0], towers[1])
            vec.reset([seed], decks[0], decks[1], forms[0], forms[1])
            if vec.fault(0):
                forms_clean = [[0] * 8, [0] * 8]
                for s_i in (0, 1):
                    for c_i in range(8):
                        fl = forms[s_i][c_i]
                        if fl != 0:
                            tf = list(forms_clean[s_i])
                            tf[c_i] = fl
                            fa = tf if s_i == 0 else forms_clean[0]
                            fb = forms_clean[1] if s_i == 0 else tf
                            vec.set_towers(0, towers[0], towers[1])
                            vec.reset([seed], decks[0], decks[1], fa, fb)
                            if not vec.fault(0):
                                forms_clean[s_i][c_i] = fl
                                form_cache[(decks[s_i][c_i], fl)] = fl
                            else:
                                form_cache[(decks[s_i][c_i], fl)] = 0
                forms = forms_clean
                vec.set_towers(0, towers[0], towers[1])
                vec.reset([seed], decks[0], decks[1], forms[0], forms[1])
                if vec.fault(0):
                    stats_counter["reject_reset_fault"] += 1
                    continue

            # Opening hand-cycle completion
            try:
                native = native_opening_deals(vec)
            except Exception:
                stats_counter["reject_native_deal"] += 1
                continue
            rt_decks = [list(d) for d in decks]
            rt_forms = [list(f) for f in forms]
            for seat in (0, 1):
                seq = [decks[seat].index(c_nm) for _, sd, kd, c_nm, _ in m["events"] if sd == seat and kd == "play_card"]
                if native[seat]["ordinary"] and seq:
                    inf = infer_opening_cycle(seq, minimum_prefix=min(4, max(1, len(seq))))
                    if inf is not None:
                        rt_decks[seat], rt_forms[seat] = reorder_for_deal(
                            decks[seat], forms[seat], native[seat]["order"], inf["order"]
                        )

            vec.set_towers(0, towers[0], towers[1])
            vec.reset([seed], rt_decks[0], rt_decks[1], rt_forms[0], rt_forms[1])
            if vec.fault(0):
                stats_counter["reject_post_deal_fault"] += 1
                continue

            qs = [deque(), deque()]
            last_tick = 0
            for t_20, sd, kd, c_nm, xy in m["events"]:
                last_tick = max(last_tick, t_20)
                if kd == "play_card" and xy is not None:
                    qs[sd].append(("play", t_20, name_to_cid[c_nm], xy[0], xy[1]))
                else:
                    qs[sd].append(("ability", t_20, name_to_cid.get(c_nm, -1), 0, 0))

            max_steps = min(900, max(90, last_tick // 8 + 16))
            obs_buf: list[np.ndarray] = []
            mask_buf: list[np.ndarray] = []
            act_buf: list[tuple[int, int]] = []

            exec_plays = 0
            plays_before_first_omit = 0
            first_omit_step: int | None = None
            omitted_steps: list[int] = []
            last_exec_step = 0

            for step in range(max_steps):
                if bool(vec.dones[0]) or bool(vec.fault(0)):
                    break
                ct = step * 8
                acts = [0, 0]
                for seat in (0, 1):
                    q = qs[seat]
                    while q and ct > q[0][1] + 56:
                        dropped = q.popleft()
                        if dropped[0] == "play":
                            omitted_steps.append(step)
                            if first_omit_step is None:
                                first_omit_step = max(0, dropped[1] // 8)
                    if not q or ct + 3 < q[0][1]:
                        continue
                    obs_row = vec.observations[0, seat]
                    mask_row = vec.masks[0, seat]
                    kd, ev_t, cid, col, row_i = q[0]
                    if kd == "ability":
                        if mask_row[2305] and not mask_row[2306]:
                            acts[seat] = 2305
                            q.popleft()
                            last_exec_step = step
                        elif mask_row[2306] and not mask_row[2305]:
                            acts[seat] = 2306
                            q.popleft()
                            last_exec_step = step
                        elif mask_row[2305]:
                            acts[seat] = 2305
                            q.popleft()
                            last_exec_step = step
                        continue
                    if np.any(obs_row[pend_idx] > 0):
                        continue
                    hcards = [int(x) for x in obs_row[hand_idx]]
                    if cid not in hcards:
                        continue
                    slot = hcards.index(cid)
                    req = int(schema.play(slot, col, row_i))
                    if mask_row[req]:
                        acts[seat] = req
                        q.popleft()
                        exec_plays += 1
                        last_exec_step = step
                        if first_omit_step is None:
                            plays_before_first_omit += 1
                    else:
                        snap = nearest_legal_action(req, mask_row, 3)
                        if snap is not None:
                            acts[seat] = int(snap[0])
                            q.popleft()
                            exec_plays += 1
                            last_exec_step = step
                            if first_omit_step is None:
                                plays_before_first_omit += 1

                obs_buf.append(vec.observations[0].copy())
                mask_buf.append(vec.masks[0].copy())
                act_buf.append((acts[0], acts[1]))
                vec.step([acts])

            if bool(vec.fault(0)) or len(obs_buf) < 40:
                stats_counter["reject_sim_fault_or_short"] += 1
                continue

            rem_plays = sum(1 for seat in (0, 1) for it in qs[seat] if it[0] == "play")
            if rem_plays > 0 and first_omit_step is None:
                first_omit_step = len(obs_buf)
            total_omits = len(omitted_steps) + rem_plays
            rate = exec_plays / max(1, m["play_count"])

            tier = 0
            keep_T = len(obs_buf)
            if total_omits == 0 and exec_plays >= 12:
                tier = 1
                stats_counter["tier1_gold"] += 1
            elif rate >= 0.88 and total_omits <= 3 and exec_plays >= 14:
                tier = 2
                stats_counter["tier2_silver"] += 1
            elif (first_omit_step or 0) >= 75 and plays_before_first_omit >= 10:
                tier = 3
                keep_T = min(len(obs_buf), int(first_omit_step) - 2)
                stats_counter["tier3_bronze"] += 1
            else:
                stats_counter["reject_low_coverage"] += 1
                continue

            if keep_T < 40:
                stats_counter["reject_short_prefix"] += 1
                continue

            obs_arr = np.stack(obs_buf[:keep_T], axis=0)  # [T, 2, 7024]
            mask_arr = np.stack(mask_buf[:keep_T], axis=0).astype(bool)  # [T, 2, 2307]
            acts_arr = np.asarray(act_buf[:keep_T], dtype=np.int16)  # [T, 2]

            sup_horizon = min(keep_T, last_exec_step + 4) if tier in (1, 2) else keep_T
            base_sup = np.zeros(keep_T, dtype=bool)
            base_sup[:sup_horizon] = True
            if tier == 2:
                for om_st in omitted_steps:
                    lo = max(0, om_st - 2)
                    hi = min(keep_T, om_st + 3)
                    base_sup[lo:hi] = False

            # Outcome from source metadata (or crown comparison)
            tc0, tc1 = m["team_crowns"], m["opponent_crowns"]
            rs = m["result_str"]
            if "victory" in rs or rs == "team" or tc0 > tc1:
                out0 = 1.0
            elif "defeat" in rs or rs == "opponent" or tc0 < tc1:
                out0 = -1.0
            else:
                out0 = 0.0

            for seat in (0, 1):
                seat_sup = base_sup.copy()
                # Ensure every non-WAIT action outside masked omission window remains supervised & legal
                seat_acts = acts_arr[:, seat]
                seat_masks = mask_arr[:, seat]
                illegal_rows = ~seat_masks[np.arange(keep_T), seat_acts.astype(np.int64)]
                if illegal_rows.any():
                    seat_sup[illegal_rows] = False
                if int((seat_acts[seat_sup] > 0).sum()) < 3:
                    continue
                episodes_out.append(
                    encode_dense_seat_to_direct_episode(
                        obs_seat=obs_arr[:, seat],
                        masks_seat=seat_masks,
                        actions_seat=seat_acts,
                        sup_mask_seat=seat_sup,
                        entity_count_col=ent_cnt_col,
                        signature=sig,
                        seat=seat,
                        tier=tier,
                        outcome=(out0 if seat == 0 else -out0),
                        source_id=src_id,
                    )
                )

    if not episodes_out:
        receipt = {
            "shard_name": shard_name,
            "partition": partition,
            "empty": True,
            "stats": dict(stats_counter),
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        atomic_json(receipt_out, receipt)
        return receipt

    meta = write_direct_bc_shard(episodes_out, shard_out)
    meta.update({
        "shard_name": shard_name,
        "partition": partition,
        "empty": False,
        "candidate_matches": len(loaded_matches),
        "stats": dict(stats_counter),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    })
    atomic_json(receipt_out, meta)
    return meta


def _rclone_upload_verified(local_path: Path, remote_dir: str) -> bool:
    remote_file = f"{remote_dir.rstrip('/')}/{local_path.name}"
    res = subprocess.run(
        ["rclone", "copyto", str(local_path), remote_file, "--retries", "3"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return False
    chk = subprocess.run(
        ["rclone", "lsjson", remote_file],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        return False
    try:
        items = json.loads(chk.stdout)
        return len(items) == 1 and int(items[0]["Size"]) == int(local_path.stat().st_size)
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-cache-dir", type=Path, default=ROOT / "datasets/raw_human_corpora")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "datasets/massive_human_bc_8tick_v2")
    ap.add_argument("--locked-eval-json", type=Path, default=ROOT / "configs/locked_eval_signatures_v1_v4.json")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--games-per-shard", type=int, default=512)
    ap.add_argument("--max-matches", type=int, default=0, help="0 = process all ~410k unique matches")
    ap.add_argument("--drive-remote", type=str, default="gdrive:cr_rl_ppo/datasets/massive_human_bc_8tick_v2")
    ap.add_argument("--upload-threads", type=int, default=6, help="Concurrent rclone upload threads")
    ap.add_argument("--skip-reupload-existing", action="store_true", help="Trust pre-synced shards already on Drive")
    ap.add_argument("--task-start", type=int, default=0, help="Inclusive start index in work_plan tasks")
    ap.add_argument("--task-end", type=int, default=0, help="Exclusive end index in work_plan tasks (0 = all)")
    ap.add_argument("--reverse-order", action="store_true", help="Process pending shards in reverse order")
    ap.add_argument("--rolling-local-max-shards", type=int, default=0, help="0 = keep all shards on local SSD too")
    args = ap.parse_args()

    t_start = time.perf_counter()
    assert args.locked_eval_json.is_file(), f"Missing anti-leakage blocklist: {args.locked_eval_json}"
    block_doc = json.loads(args.locked_eval_json.read_text(encoding="utf-8"))
    blocked_sigs = set(str(s) for s in block_doc["all_signatures"])
    blocked_tags = set(str(t) for t in block_doc.get("all_replay_tags", []))
    assert len(blocked_sigs) >= 612, f"Expected >=612 blocked eval signatures, got {len(blocked_sigs)}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shards").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "receipts").mkdir(parents=True, exist_ok=True)

    paths = SimulatorPaths.discover()
    # Save backend schema metadata once so the trainer has exact SchemaV4 & vocabulary without starting JVM!
    schema_meta_path = args.out_dir / "backend_schema_metadata.json"
    if not schema_meta_path.is_file():
        brew_java = Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")
        if brew_java.joinpath("lib/server/libjvm.dylib").exists():
            os.environ["JAVA_HOME"] = str(brew_java)
        from crforge_env import LadderConfig, VectorBattle
        cfg = LadderConfig(decision_ticks=8, level=11, tower_level=11, mask_version=2, arena="Arena_L")
        with VectorBattle(1, 1, install=str(paths.install), tables=str(paths.tables), config=cfg) as vec:
            atomic_json(schema_meta_path, dict(vec.metadata))

    raw_catalog = acquire_all_raw_parquets(args.raw_cache_dir)

    plan_path = args.out_dir / "work_plan_v2.json"
    prescan_path = args.out_dir / "prescan_audit.json"
    if plan_path.is_file() and prescan_path.is_file():
        print(f"[Plan] Resuming existing global deduplicated work plan from {plan_path}...", flush=True)
        work_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        prescan_audit = json.loads(prescan_path.read_text(encoding="utf-8"))
    else:
        print(f"[Prescan] Running parallel global deduplication & anti-leakage scan across {len(raw_catalog)} parquet shards...", flush=True)
        tp0 = time.perf_counter()
        scan_results: list[dict[str, Any]] = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, 10), mp_context=ctx) as pool:
            futs = [
                pool.submit(_prescan_one_parquet, (idx, entry, str(paths.tables)))
                for idx, entry in enumerate(raw_catalog)
            ]
            for fut in as_completed(futs):
                scan_results.append(fut.result())
        scan_results.sort(key=lambda r: (int(r["source_id"]), int(r["file_idx"])))

        seen_sigs: set[str] = set()
        blocked_hits = 0
        cross_dups = 0
        raw_total = 0
        reject_totals: Counter[str] = Counter()
        per_source_accepted: Counter[str] = Counter()
        train_items: list[list[Any]] = []
        val_items: list[list[Any]] = []

        for res in scan_results:
            raw_total += int(res["raw_rows"])
            reject_totals.update(res["rejects"])
            src_name = res["source"]
            src_id = int(res["source_id"])
            pq_p = res["parquet_path"]
            for item_tup in res["valid_rows"]:
                r_idx, sig = int(item_tup[0]), str(item_tup[1])
                r_tag = str(item_tup[2]) if len(item_tup) > 2 else ""
                if sig in blocked_sigs or (r_tag and r_tag in blocked_tags):
                    blocked_hits += 1
                    continue
                if sig in seen_sigs:
                    cross_dups += 1
                    continue
                seen_sigs.add(sig)
                per_source_accepted[src_name] += 1
                item = [src_id, pq_p, int(r_idx), sig]
                # Deterministic 2.0% validation split by canonical_game_signature
                if int(sig[:8], 16) % 50 == 0:
                    val_items.append(item)
                else:
                    train_items.append(item)

        # Interleave sources deterministically across train shards so early shards immediately cover
        # Ultimate Champion (IL_Replay_1115) + broad Ranked (IL_Replay) + Cochon123!
        rng = np.random.default_rng(20261211)
        train_perm = rng.permutation(len(train_items)).tolist()
        train_items = [train_items[i] for i in train_perm]
        val_perm = rng.permutation(len(val_items)).tolist()
        val_items = [val_items[i] for i in val_perm]

        if args.max_matches > 0:
            max_val = max(64, int(args.max_matches * 0.04))
            val_items = val_items[:max_val]
            train_items = train_items[: max(1, args.max_matches - len(val_items))]

        gps = int(args.games_per_shard)
        tasks_list: list[dict[str, Any]] = []
        # Build initial 2 validation blocks FIRST so live BC trainer immediately has a fixed validation set!
        val_blocks = [
            {
                "shard_name": f"val_block_{b_idx:05d}.npz",
                "partition": "validation",
                "items": val_items[s : s + gps],
            }
            for b_idx, s in enumerate(range(0, len(val_items), gps))
        ]
        train_blocks = [
            {
                "shard_name": f"train_block_{b_idx:05d}.npz",
                "partition": "train",
                "items": train_items[s : s + gps],
            }
            for b_idx, s in enumerate(range(0, len(train_items), gps))
        ]
        tasks_list.extend(val_blocks[:2])
        tasks_list.extend(train_blocks[:16])
        tasks_list.extend(val_blocks[2:])
        tasks_list.extend(train_blocks[16:])

        prescan_audit = {
            "prescan_seconds": round(time.perf_counter() - tp0, 2),
            "raw_rows_scanned": raw_total,
            "locked_eval_signatures_in_blocklist": len(blocked_sigs),
            "locked_eval_matches_found_and_blocked": blocked_hits,
            "zero_eval_leakage_verified": True,
            "cross_or_within_dataset_duplicates_removed": cross_dups,
            "unique_valid_1v1_candidates": len(seen_sigs),
            "selected_train_candidates": len(train_items),
            "selected_val_candidates": len(val_items),
            "per_source_unique_candidates": dict(per_source_accepted),
            "pre_filter_rejections": dict(reject_totals),
            "total_macro_shards_planned": len(tasks_list),
            "train_macro_shards_planned": len(train_blocks),
            "val_macro_shards_planned": len(val_blocks),
        }
        work_plan = {"games_per_shard": gps, "tasks": tasks_list}
        atomic_json(prescan_path, prescan_audit)
        atomic_json(plan_path, work_plan)
        print("[Prescan Complete]", json.dumps(prescan_audit, indent=2), flush=True)

    # Multi-threaded background Drive upload pool (uploads both .npz shard and .json receipt!)
    upload_q: queue.Queue[tuple[Path, Path] | None] = queue.Queue()
    uploaded_shards: set[str] = set()
    upload_lock = threading.Lock()
    n_up_threads = max(1, int(args.upload_threads))

    if args.drive_remote:
        _rclone_upload_verified(schema_meta_path, args.drive_remote)
        if prescan_path.is_file():
            _rclone_upload_verified(prescan_path, args.drive_remote)
        if plan_path.is_file():
            _rclone_upload_verified(plan_path, args.drive_remote)

    def _uploader_loop() -> None:
        if not args.drive_remote:
            return
        rem_base = args.drive_remote.rstrip("/")
        while True:
            item = upload_q.get()
            if item is None:
                upload_q.task_done()
                break
            sh_file, rc_file = item
            ok_sh = _rclone_upload_verified(sh_file, f"{rem_base}/shards")
            if rc_file.is_file():
                _rclone_upload_verified(rc_file, f"{rem_base}/receipts")
            if ok_sh:
                with upload_lock:
                    uploaded_shards.add(sh_file.name)
            upload_q.task_done()

    uploader_threads = [threading.Thread(target=_uploader_loop, daemon=True) for _ in range(n_up_threads)]
    for ut in uploader_threads:
        ut.start()

    all_tasks = work_plan["tasks"]
    t_start_idx = max(0, int(args.task_start))
    t_end_idx = len(all_tasks) if int(args.task_end) <= 0 else min(len(all_tasks), int(args.task_end))
    selected_tasks = all_tasks[t_start_idx:t_end_idx]
    completed_receipts: dict[str, dict[str, Any]] = {}

    def _publish_live_manifest(finished: bool = False) -> dict[str, Any]:
        train_shards = [
            r for r in sorted(completed_receipts.values(), key=lambda x: x["shard_name"])
            if r.get("partition") == "train" and not r.get("empty", False)
        ]
        val_shards = [
            r for r in sorted(completed_receipts.values(), key=lambda x: x["shard_name"])
            if r.get("partition") == "validation" and not r.get("empty", False)
        ]
        all_nonempty = train_shards + val_shards
        tot_games = sum(int(r["unique_games"]) for r in all_nonempty)
        tot_eps = sum(int(r["episodes"]) for r in all_nonempty)
        tot_frames = sum(int(r["total_frames"]) for r in all_nonempty)
        tot_sup = sum(int(r["supervised_frames"]) for r in all_nonempty)
        tot_plays = sum(int(r["play_rows"]) for r in all_nonempty)
        tot_comp = sum(int(r["compressed_bytes"]) for r in all_nonempty)
        tot_dense = sum(int(r["dense_model_equivalent_bytes"]) for r in all_nonempty)
        with upload_lock:
            up_cnt = len(uploaded_shards)
        manifest = {
            "format": DIRECT_BC_FORMAT,
            "completed": bool(finished),
            "updated_at_epoch_s": round(time.time(), 2),
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            "backend_schema_metadata": "backend_schema_metadata.json",
            "locked_eval_blocklist_sha256": block_doc["signatures_sha256"],
            "zero_eval_leakage_verified": True,
            "shards_completed": len(completed_receipts),
            "shards_total_planned": len(all_tasks),
            "shards_uploaded_to_drive": up_cnt,
            "totals": {
                "unique_games": tot_games,
                "train_games": sum(int(r["unique_games"]) for r in train_shards),
                "val_games": sum(int(r["unique_games"]) for r in val_shards),
                "episodes": tot_eps,
                "total_frames": tot_frames,
                "supervised_frames": tot_sup,
                "play_rows": tot_plays,
                "ability_rows": sum(int(r["ability_rows"]) for r in all_nonempty),
                "compressed_bytes": tot_comp,
                "compressed_gib": round(tot_comp / (1024**3), 3),
                "dense_model_equivalent_bytes": tot_dense,
                "dense_model_equivalent_tib": round(tot_dense / (1024**4), 3),
                "dense_model_equivalent_tb_decimal": round(tot_dense / (1000**4), 3),
            },
            "train_shards": train_shards,
            "val_shards": val_shards,
        }
        atomic_json(args.out_dir / "dataset_live_manifest.json", manifest)
        return manifest

    def _reconstruct_receipt_from_npz(sh_p: Path, shard_name: str, partition: str, n_cands: int) -> dict[str, Any]:
        digest = hashlib.sha256()
        with sh_p.open("rb") as fh:
            for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                digest.update(blk)
        with np.load(sh_p, allow_pickle=False) as z:
            acts_all = z["actions_i16"]
            sup_all = z["sup_mask_u8"] != 0
            ep_tier = z["ep_tier_u8"]
            ep_sigs = z["ep_sigs"]
            n_ents = int(len(z["flat_ents_i32"]))
        sup_acts = acts_all[sup_all]
        comp_bytes = int(sh_p.stat().st_size)
        total_frames = int(len(acts_all))
        dense_equiv = int(total_frames * DENSE_FRAME_EQUIVALENT_BYTES)
        return {
            "format": DIRECT_BC_FORMAT,
            "path": sh_p.name,
            "shard_name": shard_name,
            "partition": partition,
            "empty": False,
            "candidate_matches": n_cands,
            "sha256": digest.hexdigest(),
            "compressed_bytes": comp_bytes,
            "dense_model_equivalent_bytes": dense_equiv,
            "compression_ratio": round(dense_equiv / max(1, comp_bytes), 2),
            "unique_games": int(len(set(str(s) for s in ep_sigs.tolist()))),
            "episodes": int(len(ep_tier)),
            "total_frames": total_frames,
            "supervised_frames": int(sup_all.sum()),
            "play_rows": int(((sup_acts > 0) & (sup_acts < 2305)).sum()),
            "ability_rows": int((sup_acts >= 2305).sum()),
            "wait_rows": int((sup_acts == 0).sum()),
            "total_live_entities": n_ents,
            "tier_episode_counts": {
                "tier1_gold": int((ep_tier == 1).sum()),
                "tier2_silver": int((ep_tier == 2).sum()),
                "tier3_bronze": int((ep_tier == 3).sum()),
            },
            "reconstructed_from_shard": True,
        }

    # Load all already-completed receipts (or auto-reconstruct from valid .npz shards synced from Drive!)
    for t in all_tasks:
        sh_p = args.out_dir / "shards" / t["shard_name"]
        rc_p = args.out_dir / "receipts" / (Path(t["shard_name"]).stem + ".json")
        reconstructed_rc = False
        if sh_p.is_file() and sh_p.stat().st_size > 0 and not rc_p.is_file():
            try:
                rec_auto = _reconstruct_receipt_from_npz(sh_p, t["shard_name"], t["partition"], len(t.get("items", [])))
                atomic_json(rc_p, rec_auto)
                reconstructed_rc = True
            except Exception as exc:
                print(f"[Warn] Corrupt pre-existing shard {sh_p.name} ({exc}); removing for clean rebuild.", flush=True)
                sh_p.unlink(missing_ok=True)
        if sh_p.is_file() and rc_p.is_file():
            rec = json.loads(rc_p.read_text(encoding="utf-8"))
            completed_receipts[t["shard_name"]] = rec
            if args.drive_remote and not rec.get("empty", False):
                if args.skip_reupload_existing:
                    with upload_lock:
                        uploaded_shards.add(sh_p.name)
                else:
                    upload_q.put((sh_p, rc_p))

    pending_tasks: list[dict[str, Any]] = []
    for t in selected_tasks:
        if t["shard_name"] not in completed_receipts:
            pending_tasks.append(dict(t, out_dir=str(args.out_dir)))
    if args.reverse_order:
        pending_tasks.reverse()

    _publish_live_manifest(finished=(len(pending_tasks) == 0 and len(completed_receipts) == len(all_tasks)))
    print(f"[Execute] {len(completed_receipts)}/{len(all_tasks)} shards already complete; launching {args.workers} CrForge workers for {len(pending_tasks)} remaining shards...", flush=True)

    if pending_tasks:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            fut_map = {pool.submit(_reconstruct_macro_shard_worker, t): t["shard_name"] for t in pending_tasks}
            for fut in as_completed(fut_map):
                rec = fut.result()
                sname = rec["shard_name"]
                completed_receipts[sname] = rec
                if args.drive_remote and not rec.get("empty", False):
                    rc_file = args.out_dir / "receipts" / (Path(sname).stem + ".json")
                    upload_q.put((args.out_dir / "shards" / sname, rc_file))
                manifest = _publish_live_manifest(finished=False)
                tots = manifest["totals"]
                print(
                    f"  [Shard {manifest['shards_completed']}/{manifest['shards_total_planned']}] "
                    f"{sname} ({rec['partition']}) games={rec.get('unique_games',0)} "
                    f"cum_games={tots['unique_games']:,} cum_frames={tots['total_frames']:,} "
                    f"cum_plays={tots['play_rows']:,} disk={tots['compressed_gib']:.2f}GiB "
                    f"dense_equiv={tots['dense_model_equivalent_tb_decimal']:.3f}TB "
                    f"drive_up={manifest['shards_uploaded_to_drive']}",
                    flush=True,
                )

    for _ in uploader_threads:
        upload_q.put(None)
    upload_q.join()
    for ut in uploader_threads:
        ut.join(timeout=30)
    final_manifest = _publish_live_manifest(finished=(len(completed_receipts) == len(all_tasks)))
    if args.drive_remote:
        _rclone_upload_verified(args.out_dir / "dataset_live_manifest.json", args.drive_remote)
    print("[ALL SHARDS COMPLETE]", json.dumps(final_manifest["totals"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
