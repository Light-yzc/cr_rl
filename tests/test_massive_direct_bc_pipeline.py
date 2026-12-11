"""Unit tests for the anti-leakage multi-source direct BC pipeline & fresh 44.30M BC trainer."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_massive_direct_bc_dataset import _load_card_vocabulary, parse_and_canonicalize_row
from cr_rl.checkpoint_io import load_checkpoint, save_safetensors_checkpoint
from cr_rl.config import SimulatorPaths
from cr_rl.data.direct_bc_format import (
    DirectSparseGPUAdapter,
    LoadedDirectShard,
    encode_dense_seat_to_direct_episode,
    write_direct_bc_shard,
)
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.models.actor_downsizing import export_actor_checkpoint
from cr_rl.models.state_policy import state_model_from_checkpoint
from cr_rl.training.state_bc import make_state_schema
from train_massive_44m_bc import (
    build_fresh_medium_44m_actor,
    fit_empirical_card_location_prior_from_shards,
    run_direct_episode_group,
)


def _synthetic_schema_metadata(vocab_size: int = 1466) -> dict:
    header_fields = ["tick", "time_ms", "elixir", "elixir_reserved", "crowns", "crowns_enemy"]
    while len(header_fields) < 36:
        header_fields.append("reserved")
    header_fields.extend([
        "own_king_hp", "own_king_max_hp", "own_left_hp", "own_left_max_hp", "own_right_hp", "own_right_max_hp",
        "enemy_king_hp", "enemy_king_max_hp", "enemy_left_hp", "enemy_left_max_hp", "enemy_right_hp", "enemy_right_max_hp",
        "entity_count",
    ])  # index 48 == entity_count
    header_fields.extend(["hand_card"] * 4)
    header_fields.extend(["hand_cost"] * 4)
    header_fields.extend(["hand_pending"] * 4)
    header_fields.extend(["next_card"])
    header_fields.extend(["deck"] * 8)
    header_fields.extend(["deck_slot"] * 8)
    header_fields.extend(["deck_level"] * 8)
    header_fields.extend(["enemy_seen"] * 8)
    header_fields.extend(["ability_champion"] * 2)
    header_fields.extend(["ability_unit"] * 2)
    header_fields.extend(["ability_command_ticks"] * 2)
    while len(header_fields) < 224:
        header_fields.append("reserved")

    entity_fields = [
        "id", "kind", "side", "row", "x", "y", "hp", "max_hp", "shield", "state", "flags", "level",
        "dx", "dy", "target", "target_x", "target_y", "aim_x", "aim_y", "deploy_ms", "attack_ms", "load_ms",
        "speed_percent", "hit_speed_percent", "buff_count", "buff_0", "buff_1", "buff_2",
        "buff_ms_0", "buff_ms_1", "buff_ms_2", "time_left_ms", "radius", "ability_ticks",
    ]
    assert len(header_fields) == 224 and len(entity_fields) == 34
    return {
        "schema": {
            "seat_ints": 7024,
            "header_ints": 224,
            "entity_ints": 34,
            "max_entities": 200,
            "header_fields": header_fields,
            "entity_fields": entity_fields,
        },
        "vocabulary": {"names": [f"Card_{i}" for i in range(vocab_size)]},
    }


def test_locked_eval_blocklist_integrity():
    block_p = ROOT / "configs/locked_eval_signatures_v1_v4.json"
    assert block_p.is_file(), "configs/locked_eval_signatures_v1_v4.json must be committed"
    doc = json.loads(block_p.read_text(encoding="utf-8"))
    sigs = doc["all_signatures"]
    assert doc.get("canonical_benchmark_matches", 612) == 612
    assert doc["total_blocked_signatures"] >= 612
    assert len(sigs) == doc["total_blocked_signatures"] and len(set(sigs)) == len(sigs)
    assert doc["counts_by_benchmark"] == {
        "human_replays_8tick_v1_292g": 292,
        "human_blind_holdout_v2_8tick": 64,
        "human_blind_holdout_v3_8tick": 128,
        "human_blind_holdout_v4_8tick": 128,
    }


def test_cross_source_coordinate_and_signature_parity():
    paths = SimulatorPaths.discover()
    cards, vocab = _load_card_vocabulary(paths.tables)

    deck_a = [
        {"card_key": "knight", "name": "Knight", "level": 16},
        {"card_key": "archers-ev1", "name": "Archers", "level": 16},
        {"card_key": "fireball", "name": "Fireball", "level": 16},
        {"card_key": "the-log", "name": "The Log", "level": 16},
        {"card_key": "hog-rider", "name": "Hog Rider", "level": 16},
        {"card_key": "cannon", "name": "Cannon", "level": 16},
        {"card_key": "ice-spirit", "name": "Ice Spirit", "level": 16},
        {"card_key": "skeletons", "name": "Skeletons", "level": 16},
    ]
    deck_b = [
        {"card_key": "mirror-ev1", "name": "Mirror", "level": 16},
        {"card_key": "giant", "name": "Giant", "level": 16},
        {"card_key": "zap", "name": "Zap", "level": 16},
        {"card_key": "musketeer", "name": "Musketeer", "level": 16},
        {"card_key": "mini-pekka", "name": "Mini P.E.K.K.A", "level": 16},
        {"card_key": "arrows", "name": "Arrows", "level": 16},
        {"card_key": "minions", "name": "Minions", "level": 16},
        {"card_key": "goblin-drill", "name": "Goblin Drill", "level": 16},
    ]

    evs_vanguard = []
    evs_1115 = []
    evs_1115_seat_flipped = []
    for i in range(14):
        side = "team" if i % 2 == 0 else "opponent"
        flipped_side = "opponent" if side == "team" else "team"
        ck = "hog-rider" if side == "team" else "goblin-drill"
        # Suppose true Blue-screen X=3500 (left lane col 3), bottom-up Y=14500
        blue_x, blue_y = 3500, 14500
        evs_vanguard.append({
            "kind": "play_card",
            "side": side,
            "replay_tick_20hz": 120 + i * 60,
            "card_key": ck,
            "coordinates": {
                "inversion_applied": True,
                "native_world_units": {"x": 18000 - blue_x, "y": blue_y},
            },
        })
        evs_1115.append({
            "kind": "play_card",
            "side": side,
            "replay_tick_20hz": 120 + i * 60,
            "card_key": ck,
            "coordinates": {
                "native_world_units": {"x": blue_x, "y": 32000 - (32000 - blue_y)},
            },
        })
        # 180-degree flipped replay capture from opponent's view
        evs_1115_seat_flipped.append({
            "kind": "play_card",
            "side": flipped_side,
            "replay_tick_20hz": 120 + i * 60,
            "card_key": ck,
            "coordinates": {
                "native_world_units": {"x": 18000 - blue_x, "y": 32000 - blue_y},
            },
        })

    row_v = {
        "result": "victory",
        "team_crowns": 2,
        "opponent_crowns": 1,
        "payload_json": json.dumps({
            "schema_version": "royaleapi-battle-actions.v1",
            "battle": {
                "team": {"players": [{"deck": deck_a, "tower_card": {"card_key": "tower-princess"}}]},
                "opponent": {"players": [{"deck": deck_b, "tower_card": {"card_key": "dagger-duchess"}}]},
            },
            "events": evs_vanguard,
        }),
    }
    # IL_Replay_1115 omits `"name"` on deck cards
    deck_a_no_name = [{k: v for k, v in c.items() if k != "name"} for c in deck_a]
    deck_b_no_name = [{k: v for k, v in c.items() if k != "name"} for c in deck_b]
    row_1115 = {
        "result": "victory",
        "team_crowns": 2,
        "opponent_crowns": 1,
        "payload_json": json.dumps({
            "schema_version": "royaleapi-battle-replay.v1",
            "battle": {
                "team": {"players": [{"deck": deck_a_no_name, "tower_card": {"card_key": "tower-princess"}}]},
                "opponent": {"players": [{"deck": deck_b_no_name, "tower_card": {"card_key": "dagger-duchess"}}]},
            },
            "events": evs_1115,
        }),
    }
    row_1115_flip = {
        "result": "defeat",
        "team_crowns": 1,
        "opponent_crowns": 2,
        "payload_json": json.dumps({
            "schema_version": "royaleapi-battle-replay.v1",
            "battle": {
                "team": {"players": [{"deck": deck_b_no_name, "tower_card": {"card_key": "dagger-duchess"}}]},
                "opponent": {"players": [{"deck": deck_a_no_name, "tower_card": {"card_key": "tower-princess"}}]},
            },
            "events": evs_1115_seat_flipped,
        }),
    }

    p_v, err_v = parse_and_canonicalize_row(row_v, vocab, cards)
    p_1115, err_1115 = parse_and_canonicalize_row(row_1115, vocab, cards)
    p_flip, err_flip = parse_and_canonicalize_row(row_1115_flip, vocab, cards)

    assert err_v is None and err_1115 is None and err_flip is None
    assert p_v["events"] == p_1115["events"]
    assert p_v["signature"] == p_1115["signature"]
    assert p_v["signature"] == p_flip["signature"], "Seat-flipped duplicate must share exact canonical signature"
    assert p_1115["towers"] == ["King_PrincessTowers", "King_KnifeTowers"]
    assert p_1115["forms"][1][0] == 0, "Mirror evo slot must be sanitized to 0"


def test_direct_sparse_gpu_adapter_exact_parity_and_44m_bc_step(tmp_path: Path):
    meta = _synthetic_schema_metadata(vocab_size=1466)
    schema = make_state_schema(meta)
    cpu_adapter = CrForgeObservationAdapter(schema, 1466, entity_bucket=16)
    gpu_adapter = DirectSparseGPUAdapter(cpu_adapter, "cpu")

    rng = np.random.default_rng(77)
    episodes = []
    raw_obs_list = []
    raw_masks_list = []

    for ep_i, T in enumerate((18, 25, 14, 22)):
        obs = np.zeros((T, 7024), dtype=np.int32)
        obs[:, 0] = np.arange(T) * 8
        obs[:, 2] = 50000
        cnts = rng.integers(0, 19, size=T, dtype=np.int32)
        obs[:, 48] = cnts
        # Populate hand_card, deck, enemy_seen, ability_unit
        hand_cols = list(schema.header["hand_card"])
        obs[:, hand_cols] = rng.integers(0, 120, size=(T, 4))
        ab_u_cols = list(schema.header["ability_unit"])
        obs[:, ab_u_cols[0]] = 555

        ents = obs[:, 224:].reshape(T, 200, 34)
        for t in range(T):
            c = int(cnts[t])
            if c > 0:
                ents[t, :c] = rng.integers(1, 5000, size=(c, 34))
                ents[t, 0, 0] = 555  # matches ability_unit[0]

        masks = rng.random((T, 2307)) < 0.15
        masks[:, 0] = True
        acts = np.zeros(T, dtype=np.int16)
        for t in range(2, T, 4):
            leg_play = np.flatnonzero(masks[t, 1:2305]) + 1
            if len(leg_play) > 0:
                acts[t] = int(leg_play[0])
        sup = np.ones(T, dtype=bool)
        sup[-1] = False

        # Verify illegal action rejection
        bad_acts = acts.copy()
        illegal_cands = np.flatnonzero(~masks[0])
        if len(illegal_cands) > 0:
            bad_acts[0] = int(illegal_cands[0])
            with pytest.raises(ValueError, match="Illegal supervised action"):
                encode_dense_seat_to_direct_episode(
                    obs_seat=obs,
                    masks_seat=masks,
                    actions_seat=bad_acts,
                    sup_mask_seat=np.ones(T, dtype=bool),
                    signature=f"sig_{ep_i}",
                    seat=ep_i % 2,
                    tier=1 + (ep_i % 3),
                    outcome=1.0 if ep_i % 2 == 0 else -1.0,
                    source_id=1,
                )

        rec = encode_dense_seat_to_direct_episode(
            obs_seat=obs,
            masks_seat=masks,
            actions_seat=acts,
            sup_mask_seat=sup,
            signature=f"sig_{ep_i // 2}",
            seat=ep_i % 2,
            tier=1 + (ep_i % 3),
            outcome=1.0 if ep_i % 2 == 0 else -1.0,
            source_id=1,
        )
        episodes.append(rec)
        raw_obs_list.append(obs)
        raw_masks_list.append(masks)

    shard_p = tmp_path / "train_block_00000.npz"
    receipt = write_direct_bc_shard(episodes, shard_p)
    assert receipt["episodes"] == 4 and receipt["unique_games"] == 2
    assert receipt["compression_ratio"] > 10.0

    loaded = LoadedDirectShard(shard_p)
    chunk = loaded.gather_chunk([0, 1, 2, 3], start_step=0, chunk_size=32, entity_bucket=16)
    adapted = gpu_adapter(
        torch.as_tensor(chunk["hdr_i32"]),
        torch.as_tensor(chunk["ents_i32"]),
        torch.as_tensor(chunk["cnts_i32"]),
        torch.as_tensor(chunk["legal_packed_u8"]),
        time_mask_bool=torch.as_tensor(chunk["time_mask_bool"]),
    )

    for b_i in range(4):
        T_b = len(raw_obs_list[b_i])
        ref_h, ref_e, ref_m = cpu_adapter(raw_obs_list[b_i])
        M_chunk = adapted["entities"].shape[2]
        assert np.allclose(adapted["header"][b_i, :T_b].numpy(), ref_h, atol=1e-6)
        assert np.allclose(adapted["entities"][b_i, :T_b, :M_chunk].numpy(), ref_e[:, :M_chunk], atol=1e-6)
        assert np.array_equal(adapted["entity_mask"][b_i, :T_b, :M_chunk].numpy(), ref_m[:, :M_chunk])
        assert np.array_equal(adapted["legal_action_mask"][b_i, :T_b].numpy(), raw_masks_list[b_i])

    # Build fresh Medium-44.30M and run 1 full end-to-end training step + checkpoint roundtrip!
    model, stats = build_fresh_medium_44m_actor(meta, frame_microbatch=64, device="cpu")
    assert 40_000_000 <= stats["total_params"] <= 46_000_000
    prior_info = fit_empirical_card_location_prior_from_shards(model, [shard_p], schema, sigma=1.0)
    assert prior_info["initialized"] and prior_info["play_rows"] > 0
    model.mark_weights_updated()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    step_rec = run_direct_episode_group(
        model,
        gpu_adapter,
        loaded,
        [0, 1, 2, 3],
        chunk_size=12,
        device=torch.device("cpu"),
        precision="fp32",
        optimizer=opt,
        sampled_action_prior=0.15,
    )
    assert step_rec["stepped"] is True
    assert np.isfinite(step_rec["loss_sum"]) and step_rec["grad_norm"] > 0.0

    # Export standalone Architecture-v3 .safetensors and reload strictly!
    ckpt_p = tmp_path / "medium_44m_bc.safetensors"
    save_safetensors_checkpoint(export_actor_checkpoint(model, updates=1), ckpt_p)
    reloaded = state_model_from_checkpoint(load_checkpoint(ckpt_p, map_location="cpu"), "cpu")
    reloaded.eval()
    model.eval()
    with torch.no_grad():
        lp1, _, _ = model.forward_state(**adapted, state=model.initial_state(4, "cpu"), compute_value=False)
        lp2, _, _ = reloaded.forward_state(**adapted, state=reloaded.initial_state(4, "cpu"), compute_value=False)
        assert torch.allclose(lp1, lp2, atol=1e-6)
        illegal_mass = lp1.exp().masked_fill(adapted["legal_action_mask"], 0.0).max().item()
        assert illegal_mass < 1e-6


def test_vectorized_compact_bc_loss_and_gradient_parity(tmp_path: Path):
    import copy
    from cr_rl.training.bc import BCBatchNormalization, hierarchical_bc_loss
    from train_massive_44m_bc import TIER_WEIGHTS

    meta = _synthetic_schema_metadata(vocab_size=1466)
    schema = make_state_schema(meta)
    cpu_adapter = CrForgeObservationAdapter(schema, 1466, entity_bucket=16)
    gpu_adapter = DirectSparseGPUAdapter(cpu_adapter, "cpu")
    rng = np.random.default_rng(1234)
    episodes = []
    for ep_i, T in enumerate((15, 22, 11)):
        obs = np.zeros((T, 7024), dtype=np.int32)
        obs[:, 0] = np.arange(T) * 8
        obs[:, 2] = 60000
        cnts = rng.integers(0, 8, size=T, dtype=np.int32)
        obs[:, 48] = cnts
        obs[:, list(schema.header["hand_card"])] = rng.integers(0, 60, size=(T, 4))
        ents = obs[:, 224:].reshape(T, 200, 34)
        for t in range(T):
            c = int(cnts[t])
            if c > 0:
                ents[t, :c] = rng.integers(1, 2000, size=(c, 34))
        masks = rng.random((T, 2307)) < 0.12
        masks[:, 0] = True
        acts = np.zeros(T, dtype=np.int16)
        for t in range(1, T, 3):
            leg_play = np.flatnonzero(masks[t, 1:2305]) + 1
            if len(leg_play) > 0:
                acts[t] = int(leg_play[0])
        sup = np.ones(T, dtype=bool)
        sup[-2:] = False
        episodes.append(encode_dense_seat_to_direct_episode(
            obs_seat=obs, masks_seat=masks, actions_seat=acts, sup_mask_seat=sup,
            signature=f"sig_p_{ep_i}", seat=ep_i % 2, tier=1 + (ep_i % 3),
            outcome=1.0 if ep_i == 0 else (-1.0 if ep_i == 1 else 0.0), source_id=0,
        ))
    shard_p = tmp_path / "parity.npz"
    write_direct_bc_shard(episodes, shard_p)
    loaded = LoadedDirectShard(shard_p)

    mod_fast, _ = build_fresh_medium_44m_actor(meta, frame_microbatch=64, device="cpu")
    mod_ref = copy.deepcopy(mod_fast)

    opt_fast = torch.optim.AdamW([p for p in mod_fast.parameters() if p.requires_grad], lr=1e-4)
    rec_fast = run_direct_episode_group(
        mod_fast, gpu_adapter, loaded, [0, 1, 2],
        chunk_size=8, device=torch.device("cpu"), precision="fp32",
        optimizer=opt_fast, sampled_action_prior=0.12,
    )

    # Reference slow loop using `forward_state` + per-episode `hierarchical_bc_loss`
    opt_ref = torch.optim.AdamW([p for p in mod_ref.parameters() if p.requires_grad], lr=1e-4)
    opt_ref.zero_grad(set_to_none=True)
    mod_ref.train(True)
    ep_indices = [0, 1, 2]
    norms, ep_w = [], []
    max_len = 0
    for idx in ep_indices:
        r, a, p = int(loaded.ep_sup_rows[idx]), int(loaded.ep_act_rows[idx]), int(loaded.ep_play_rows[idx])
        norms.append(BCBatchNormalization(rows=r, wait=r - a, act=a, play=p))
        max_len = max(max_len, int(loaded.ep_lengths[idx]))
        tw = TIER_WEIGHTS[int(loaded.ep_tier_u8[idx])]
        ov = float(loaded.ep_outcome_f32[idx])
        ow = 1.08 if ov > 0.5 else (0.92 if ov < -0.5 else 1.0)
        ep_w.append(tw * ow)
    w_sum = sum(ep_w)
    mem = mod_ref.initial_state(3, device=torch.device("cpu"))
    ref_loss_sum = 0.0
    ref_pos_sum = 0.0
    for start in range(0, max_len, 8):
        b_np = loaded.gather_chunk(ep_indices, start, 8, entity_bucket=16)
        inp = gpu_adapter(
            torch.as_tensor(b_np["hdr_i32"]), torch.as_tensor(b_np["ents_i32"]),
            torch.as_tensor(b_np["cnts_i32"]), torch.as_tensor(b_np["legal_packed_u8"]),
            time_mask_bool=torch.as_tensor(b_np["time_mask_bool"]),
        )
        acts_t = torch.as_tensor(b_np["actions_i64"])
        sup_t = torch.as_tensor(b_np["supervised_bool"]) & torch.as_tensor(b_np["time_mask_bool"])
        inp["placement_mask"] = sup_t & (acts_t > 0) & (acts_t < 2305)
        inp["placement_slots"] = ((acts_t - 1) // 576).clamp(0, 3)
        out, _, mem = mod_ref.forward_state(**inp, state=mem, compute_value=False)
        c_losses = []
        for b_i in range(3):
            if not sup_t[b_i].any():
                continue
            lb, comps = hierarchical_bc_loss(
                out[b_i][sup_t[b_i]], acts_t[b_i][sup_t[b_i]], inp["legal_action_mask"][b_i][sup_t[b_i]],
                position_coef=0.5, tile_label_sigma=1.0, conditional_card_loss=True,
                normalization=norms[b_i], timing_prior=0.20, sampled_action_prior=0.12,
            )
            c_losses.append(lb * (ep_w[b_i] / w_sum))
            ref_loss_sum += float(lb.item()) * norms[b_i].rows
            ref_pos_sum += float(comps["position_loss"].item()) * max(norms[b_i].play, 1)
        if c_losses:
            torch.stack(c_losses).sum().backward()
        mem = mod_ref.detach_state(mem)
    gn_ref = float(torch.nn.utils.clip_grad_norm_(mod_ref.parameters(), 1.0))
    opt_ref.step()

    assert abs(rec_fast["loss_sum"] - ref_loss_sum) < 1e-3
    assert abs(rec_fast["pos_loss_play_sum"] - ref_pos_sum) < 1e-3
    assert abs(rec_fast["grad_norm"] - gn_ref) < 1e-3
    for (n1, p1), (n2, p2) in zip(mod_fast.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=2.5e-5), f"Param mismatch on {n1}: max_diff={(p1-p2).abs().max().item()}"


def test_bc_warm_restart_and_plateau_saturation_tracker():
    from train_massive_44m_bc import compute_scheduled_bc_lr, update_bc_plateau_tracker

    # 1. Warm restart at step=8000 ramps from 2e-5 to 2.0e-4 over 250 steps, then cosine decays to 1e-5 at 32000
    lr_8000 = compute_scheduled_bc_lr(
        8000, total_steps=32000, peak_lr=2.0e-4, min_lr=1.0e-5, warmup_steps=200,
        restart_origin_step=8000, restart_start_lr=2.0e-5, restart_warmup_steps=250, lr_scale=1.0,
    )
    lr_8249 = compute_scheduled_bc_lr(
        8249, total_steps=32000, peak_lr=2.0e-4, min_lr=1.0e-5, warmup_steps=200,
        restart_origin_step=8000, restart_start_lr=2.0e-5, restart_warmup_steps=250, lr_scale=1.0,
    )
    lr_8249_halved = compute_scheduled_bc_lr(
        8249, total_steps=32000, peak_lr=2.0e-4, min_lr=1.0e-5, warmup_steps=200,
        restart_origin_step=8000, restart_start_lr=2.0e-5, restart_warmup_steps=250, lr_scale=0.5,
    )
    assert 2.0e-5 < lr_8000 < 3.0e-5
    assert abs(lr_8249 - 2.0e-4) < 1e-7
    assert abs(lr_8249_halved - 1.0e-4) < 1e-7

    # 2. Plateau tracker: meaningful gains reset patience; 2 flat vals halve LR; 5 flat vals declare BC saturation!
    st = {"patience_ref_loss": 2.9186, "no_improve_vals": 0, "lr_scale": 1.0}
    r1 = update_bc_plateau_tracker(2.9050, best_val_loss=2.9050, patience_vals=5, min_val_delta=0.0015, **st)
    assert r1["meaningful_gain"] is True and r1["no_improve_vals"] == 0 and r1["saturated"] is False
    st = {k: r1[k] for k in ("patience_ref_loss", "no_improve_vals", "lr_scale")}

    for step_idx in range(1, 5):
        r = update_bc_plateau_tracker(2.9042, best_val_loss=2.9042, patience_vals=5, min_val_delta=0.0015, **st)
        assert r["saturated"] is False
        assert r["no_improve_vals"] == step_idx
        if step_idx in (2, 4):
            assert r["lr_reduced"] is True
        st = {k: r[k] for k in ("patience_ref_loss", "no_improve_vals", "lr_scale")}
    assert abs(st["lr_scale"] - 0.25) < 1e-6

    r5 = update_bc_plateau_tracker(2.9040, best_val_loss=2.9040, patience_vals=5, min_val_delta=0.0015, **st)
    assert r5["saturated"] is True and "val_plateau_saturated" in r5["reason"]

    # 3. Overfitting onset triggers immediate protection stop
    ov = update_bc_plateau_tracker(
        2.9200, patience_ref_loss=2.9040, best_val_loss=2.9040, no_improve_vals=1,
        lr_scale=0.5, patience_vals=5, overfit_val_tolerance=0.0080,
    )
    assert ov["saturated"] is True and "val_overfit_onset" in ov["reason"]

