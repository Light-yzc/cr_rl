"""Unit tests for pickle-free .safetensors checkpoint serialization, sidecar/legacy fallback, and publication."""

from collections import OrderedDict
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from cr_rl.checkpoint_io import (
    checkpoint_exists,
    is_legacy_torch_archive,
    load_checkpoint,
    load_checkpoint_header,
    resolve_checkpoint_path,
    save_safetensors_checkpoint,
)
from cr_rl.training.fast_publication import publish_snapshot, restore_latest
from cr_rl.training.persistence import prune_local_opponents


def test_safetensors_roundtrip_complex_ppo_payload_has_zero_pickle(tmp_path: Path):
    shared_w = torch.tensor([[1.25, -2.5], [3.0, 0.5]], dtype=torch.bfloat16)
    od = OrderedDict([("trunk.weight", shared_w), ("empty_buf", torch.empty((0,), dtype=torch.float32))])
    od._metadata = {"": {"version": 1}}  # type: ignore[attr-defined]

    payload = {
        "format": "crrl-state-ppo-v1",
        "model_architecture_version": 3,
        "updates": 112,
        "model": od,
        "actor": od,  # shared storage alias!
        "actor_optimizer": {
            "state": {
                0: {
                    "step": torch.tensor(112.0),
                    "exp_avg": torch.tensor([0.1, -0.2], dtype=torch.float32),
                },
                1: {
                    "step": torch.tensor(112.0),
                    "exp_avg": torch.tensor([0.3, 0.4], dtype=torch.float32),
                },
            },
            "param_groups": [{"lr": 8e-7, "betas": (0.9, 0.999), "params": [0, 1]}],
        },
        "rng": {
            "cpu": torch.get_rng_state(),
            "numpy_arr": np.array([10, 20, 30], dtype=np.int32),
            "special_floats": [float("inf"), float("-inf"), float("nan")],
            "tags": {"alpha", "beta"},
            "raw_bytes": b"\x00\x01\xfe\xff",
        },
    }

    st_path = tmp_path / "ppo_latest.safetensors"
    save_safetensors_checkpoint(payload, st_path, fsync=True)

    assert st_path.is_file()
    assert not is_legacy_torch_archive(st_path)
    raw = st_path.read_bytes()
    assert not raw.startswith(b"PK\x03\x04")
    assert b"data.pkl" not in raw

    # Header-only read returns metadata without materializing tensors
    hdr = load_checkpoint_header(st_path)
    assert hdr["updates"] == 112
    assert hdr["actor_optimizer"]["param_groups"][0]["betas"] == (0.9, 0.999)

    # Full load via both .safetensors path and legacy .pt alias path
    loaded = load_checkpoint(tmp_path / "ppo_latest.pt")
    assert isinstance(loaded["model"], OrderedDict)
    assert getattr(loaded["model"], "_metadata", None) == {"": {"version": 1}}
    assert loaded["model"]["trunk.weight"].dtype == torch.bfloat16
    assert torch.equal(loaded["model"]["trunk.weight"], shared_w)
    assert torch.equal(loaded["actor"]["trunk.weight"], shared_w)
    assert loaded["model"]["empty_buf"].numel() == 0
    # Optimizer integer keys preserved!
    assert 0 in loaded["actor_optimizer"]["state"]
    assert 1 in loaded["actor_optimizer"]["state"]
    assert loaded["actor_optimizer"]["state"][0]["step"].item() == 112.0
    assert loaded["actor_optimizer"]["param_groups"][0]["betas"] == (0.9, 0.999)
    assert np.array_equal(loaded["rng"]["numpy_arr"], np.array([10, 20, 30], dtype=np.int32))
    sf = loaded["rng"]["special_floats"]
    assert math.isinf(sf[0]) and sf[0] > 0
    assert math.isinf(sf[1]) and sf[1] < 0
    assert math.isnan(sf[2])
    assert loaded["rng"]["tags"] == {"alpha", "beta"}
    assert loaded["rng"]["raw_bytes"] == b"\x00\x01\xfe\xff"


def test_sidecar_meta_json_and_legacy_pt_fallback(tmp_path: Path):
    # 1. Sidecar .safetensors + .meta.json (used by cloud Drive migration)
    t_dict = {"t_000000": torch.tensor([4.0, 5.0])}
    st_side = tmp_path / "migrated.safetensors"
    save_file(t_dict, str(st_side), metadata={"format": "crrl_safetensors_v1"})
    (tmp_path / "migrated.meta.json").write_text(
        json.dumps({"format": "crrl_safetensors_v1", "payload": {"updates": 100, "w": {"__tensor__": "t_000000"}}}),
        encoding="utf-8",
    )
    out_side = load_checkpoint(tmp_path / "migrated.pt")
    assert out_side["updates"] == 100
    assert out_side["w"].tolist() == [4.0, 5.0]

    # 2. Legacy torch.save .pt fallback
    leg_pt = tmp_path / "legacy_only.pt"
    torch.save({"updates": 80, "w": torch.tensor([7.0])}, leg_pt)
    assert is_legacy_torch_archive(leg_pt)
    assert checkpoint_exists(tmp_path / "legacy_only.safetensors")
    assert resolve_checkpoint_path(tmp_path / "legacy_only.safetensors") == leg_pt
    out_leg = load_checkpoint(tmp_path / "legacy_only.safetensors")
    assert out_leg["updates"] == 80
    assert out_leg["w"].tolist() == [7.0]


def test_fast_publication_and_pruning_with_safetensors(tmp_path: Path):
    drive = tmp_path / "drive"
    for upd in (1, 2, 3):
        snap = tmp_path / f"run_{upd}"
        (snap / "opponents").mkdir(parents=True)
        opp = snap / "opponents" / f"opponent_{upd:06d}.safetensors"
        save_safetensors_checkpoint({"u": upd, "w": torch.tensor([float(upd)])}, opp)
        save_safetensors_checkpoint({"updates": upd, "w": torch.tensor([float(upd)])}, snap / "ppo_latest.safetensors")
        save_safetensors_checkpoint({"updates": upd, "w": torch.tensor([float(upd)])}, snap / "actor_export.safetensors")
        (snap / "opponent_pool.json").write_text(json.dumps({"entries": [{"checkpoint": f"opponents/{opp.name}"}]}))
        publish_snapshot(snap, drive, upd, keep_generations=2)

    assert {p.name for p in (drive / "opponents").iterdir()} == {
        "opponent_000002.safetensors",
        "opponent_000003.safetensors",
    }
    restored = tmp_path / "restored"
    ckpt = restore_latest(drive, restored)
    assert ckpt == restored / "ppo_latest.safetensors"
    assert load_checkpoint(ckpt)["updates"] == 3
    assert (restored / "actor_export.safetensors").is_file()

    # Prune unreferenced .safetensors opponent locally while protecting active pool opponent
    orphan = restored / "opponents" / "opponent_999999.safetensors"
    save_safetensors_checkpoint({"orphan": True}, orphan)
    pruned = prune_local_opponents(restored)
    assert pruned["removed_opponents"] == 1
    assert not orphan.exists()
    assert (restored / "opponents" / "opponent_000003.safetensors").is_file()
