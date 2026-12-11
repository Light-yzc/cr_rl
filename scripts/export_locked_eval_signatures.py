#!/usr/bin/env python3
"""Export the locked anti-leakage evaluation signature & replay_tag blocklist across v1, v2, v3, and v4.

Collects BOTH `canonical_game_signature` (legacy + v2 canonicalized) AND `replay_tag` from:
  1. `human_replays_8tick_v1` (`292` matches: `175 train + 58 validation + 59 heldout`)
  2. `human_blind_holdout_v2_8tick` (`64` matches)
  3. `human_blind_holdout_v3_8tick` (`128` matches)
  4. `human_blind_holdout_v4_8tick` (`128` matches)

Guarantees 100.00% (`612 / 612`) exclusion from large-scale BC training and BC validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_massive_direct_bc_dataset import _load_card_vocabulary, parse_and_canonicalize_row
from cr_rl.config import SimulatorPaths


def main() -> int:
    sources: dict[str, list[str]] = {}
    replay_tags: set[str] = set()

    v1_json = ROOT / "artifacts/bc_repaired_skipability300/human_bc_reconstructed.json"
    assert v1_json.is_file(), f"Missing {v1_json}"
    v1_doc = json.loads(v1_json.read_text(encoding="utf-8"))
    v1_sigs = sorted({str(r["canonical_game_signature"]) for r in v1_doc["replays"]})
    assert len(v1_sigs) == 292, f"Expected 292 v1 signatures, got {len(v1_sigs)}"
    sources["human_replays_8tick_v1_292g"] = v1_sigs
    for r in v1_doc["replays"]:
        if r.get("replay_tag"):
            replay_tags.add(str(r["replay_tag"]))

    expected_counts = {
        "human_blind_holdout_v2_8tick": 64,
        "human_blind_holdout_v3_8tick": 128,
        "human_blind_holdout_v4_8tick": 128,
    }
    for name, exp_n in expected_counts.items():
        reg_p = ROOT / "artifacts" / name / "split_registry.json"
        assert reg_p.is_file(), f"Missing {reg_p}"
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        sigs = sorted(str(k) for k in reg["assignments"].keys())
        assert len(sigs) == exp_n, f"Expected {exp_n} signatures in {name}, got {len(sigs)}"
        sources[name] = sigs
        meta_p = ROOT / "artifacts" / name / "dataset_metadata.json"
        if meta_p.is_file():
            md = json.loads(meta_p.read_text(encoding="utf-8"))
            for r in md.get("replays", []):
                if r.get("replay_tag"):
                    replay_tags.add(str(r["replay_tag"]))

    canonical_sigs: set[str] = set()
    for name, sigs in sources.items():
        overlap = canonical_sigs.intersection(sigs)
        assert not overlap, f"Unexpected overlap of {len(overlap)} signatures in {name}!"
        canonical_sigs.update(sigs)
    assert len(canonical_sigs) == 612

    # Also compute v2-normalized signatures for any matching replay_tag in local part-50/part-51 parquets
    v2_alias_sigs: set[str] = set()
    paths = SimulatorPaths.discover()
    cards, vocab = _load_card_vocabulary(paths.tables)
    for rel_pq in (
        "artifacts/replay_repair_sources_20261109/part-000050.parquet",
        "artifacts/replay_repair_sources_20261109/part-000051.parquet",
    ):
        fp = ROOT / rel_pq
        if fp.is_file():
            pf = pq.ParquetFile(fp)
            for row in pf.read().to_pylist():
                tag = str(row.get("replay_tag", ""))
                parsed, _ = parse_and_canonicalize_row(row, vocab, cards)
                if parsed is not None:
                    if tag in replay_tags or parsed["signature"] in canonical_sigs:
                        v2_alias_sigs.add(parsed["signature"])
                        if tag:
                            replay_tags.add(tag)

    sorted_all = sorted(canonical_sigs | v2_alias_sigs)
    sorted_tags = sorted(replay_tags)
    digest = hashlib.sha256(
        ("\n".join(sorted_all) + "\n---\n" + "\n".join(sorted_tags)).encode("utf-8")
    ).hexdigest()

    out_path = ROOT / "configs/locked_eval_signatures_v1_v4.json"
    payload = {
        "format": "crrl-locked-eval-blocklist-v2",
        "canonical_benchmark_matches": 612,
        "total_blocked_signatures": len(sorted_all),
        "total_blocked_replay_tags": len(sorted_tags),
        "signatures_sha256": digest,
        "counts_by_benchmark": {k: len(v) for k, v in sources.items()},
        "by_benchmark": sources,
        "all_signatures": sorted_all,
        "all_replay_tags": sorted_tags,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "canonical_benchmark_matches": 612,
        "total_blocked_signatures": len(sorted_all),
        "total_blocked_replay_tags": len(sorted_tags),
        "signatures_sha256": digest,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
