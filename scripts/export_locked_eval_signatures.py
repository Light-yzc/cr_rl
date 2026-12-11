#!/usr/bin/env python3
"""Export the locked anti-leakage evaluation signature blocklist across v1, v2, v3, and v4.

Collects every `canonical_game_signature` from:
  1. `human_replays_8tick_v1` (`292` matches: `175 train + 58 validation + 59 heldout`)
  2. `human_blind_holdout_v2_8tick` (`64` matches)
  3. `human_blind_holdout_v3_8tick` (`128` matches)
  4. `human_blind_holdout_v4_8tick` (`128` matches)

Total: `612` unique human matches strictly excluded from large-scale BC training and BC validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    sources: dict[str, list[str]] = {}

    v1_json = ROOT / "artifacts/bc_repaired_skipability300/human_bc_reconstructed.json"
    assert v1_json.is_file(), f"Missing {v1_json}"
    v1_doc = json.loads(v1_json.read_text(encoding="utf-8"))
    v1_sigs = sorted({str(r["canonical_game_signature"]) for r in v1_doc["replays"]})
    assert len(v1_sigs) == 292, f"Expected 292 v1 signatures, got {len(v1_sigs)}"
    sources["human_replays_8tick_v1_292g"] = v1_sigs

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

    all_sigs: set[str] = set()
    for name, sigs in sources.items():
        overlap = all_sigs.intersection(sigs)
        assert not overlap, f"Unexpected overlap of {len(overlap)} signatures in {name}!"
        all_sigs.update(sigs)

    sorted_all = sorted(all_sigs)
    assert len(sorted_all) == 612, f"Expected 612 total unique signatures, got {len(sorted_all)}"
    digest = hashlib.sha256("\n".join(sorted_all).encode("utf-8")).hexdigest()

    out_path = ROOT / "configs/locked_eval_signatures_v1_v4.json"
    payload = {
        "format": "crrl-locked-eval-blocklist-v1",
        "total_blocked_signatures": len(sorted_all),
        "signatures_sha256": digest,
        "counts_by_benchmark": {k: len(v) for k, v in sources.items()},
        "by_benchmark": sources,
        "all_signatures": sorted_all,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "total_blocked_signatures": len(sorted_all),
        "counts_by_benchmark": payload["counts_by_benchmark"],
        "signatures_sha256": digest,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
