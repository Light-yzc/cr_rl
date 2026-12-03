"""Regression tests for BF16 card-ID/flag precision in frozen opponents and live client guards."""
from __future__ import annotations

import copy
import torch

from cr_rl.client.schema_adapter import _entity_level
from cr_rl.client.schema_v4 import SchemaV4
from cr_rl.models.policy import ModelConfig
from cr_rl.models.state_policy import StateActorCritic, state_model_from_checkpoint
from cr_rl.models.state_temporal import StateTemporalConfig
from cr_rl.training.ppo import factorized_anchor_kl
from cr_rl.training.state_selfplay import _prepare_frozen_opponent, restore_actor_optimizer


def _make_v2_schema_fields() -> tuple[tuple[str, ...], tuple[str, ...]]:
    h = ["reserved"] * 224
    h[0], h[2], h[3], h[6] = "tick", "elixir", "elixir_reserved", "hand_refill_ms"
    for i in range(4):
        h[7 + i] = "hand_card"
        h[11 + i] = "hand_cost"
        h[15 + i] = "hand_pending"
    h[19] = "next_card"
    for i in range(8):
        h[20 + i] = "deck"
        h[28 + i] = "enemy_seen"
    for r in range(4):
        h[65 + 4 * r] = "pending_card"
    for k in range(2):
        h[101 + 6 * k] = "ability_champion"
    h[115] = "enemy_elixir"
    for r in range(8):
        h[116 + 9 * r] = "enemy_play_card"

    e = (
        "id", "kind", "side", "row", "x", "y", "hp", "max_hp", "shield", "state",
        "flags", "level", "dx", "dy", "target", "target_x", "target_y", "deploy_ms",
        "attack_ms", "load_ms", "speed_percent", "hit_speed_percent", "buff_count",
        "buff_0", "buff_ms_0", "buff_1", "buff_ms_1", "buff_2", "buff_ms_2",
        "aim_x", "aim_y", "time_left_ms", "radius", "ability_ticks",
    )
    return tuple(h), e


def _tiny_v3_cfg() -> tuple[ModelConfig, StateTemporalConfig]:
    h_fields, e_fields = _make_v2_schema_fields()
    cfg = ModelConfig(
        entity_layers=1,
        entity_dim=32,
        entity_heads=4,
        temporal_layers=2,
        temporal_dim=64,
        temporal_heads=4,
        context_len=16,
        max_entities=32,
        header_dim=224,
        entity_feature_dim=34,
        action_count=2307,
        vocab_size=1466,
        tile_query_residual=True,
        tile_head_fp32=True,
        spatial_fourier=True,
        representation_version=2,
        entity_pooling="dynamic4",
        entity_fields=e_fields,
        header_fields=h_fields,
        readout_version=2,
        frame_encoder_fp32=True,
    )
    tcfg = StateTemporalConfig(width=64, heads=4, kv_heads=2, head_dim=16, pattern=("kda", "gqa"))
    return cfg, tcfg


def test_pure_checkpoint_roundtrip_and_wait_hand_gate_migration():
    torch.manual_seed(7)
    cfg, tcfg = _tiny_v3_cfg()
    model = StateActorCritic(cfg, tcfg, decision_ticks=8).eval()
    assert not hasattr(model, "tactical_gate")

    legacy_sd = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("wait_hand_gate.")}
    ckpt = {
        "model_architecture_version": 3,
        "decision_ticks": 8,
        "config": cfg.__dict__,
        "temporal_config": tcfg.__dict__,
        "model": legacy_sd,
    }
    restored = state_model_from_checkpoint(ckpt, device="cpu").eval()

    header = torch.zeros(2, 3, 224)
    entities = torch.zeros(2, 3, 4, 34)
    mask = torch.ones(2, 3, 4, dtype=torch.bool)
    hands = torch.tensor([[[917, 527, 1393, 1416]] * 3] * 2, dtype=torch.long)
    legal = torch.ones(2, 3, 2307, dtype=torch.bool)

    with torch.no_grad():
        lp_orig, _, _ = model.forward_state(header, entities, mask, legal, hand_card_ids=hands, compute_value=False)
        lp_rest, _, _ = restored.forward_state(header, entities, mask, legal, hand_card_ids=hands, compute_value=False)
    assert torch.allclose(lp_orig, lp_rest, atol=1e-6)

    legacy_params = [p for n, p in model.named_parameters() if not n.startswith("wait_hand_gate.")]
    legacy_opt = torch.optim.AdamW(legacy_params, lr=1.2e-6)
    for p in legacy_params:
        p.grad = torch.ones_like(p) * 0.01
    legacy_opt.step()
    new_opt = torch.optim.AdamW(restored.parameters(), lr=1.2e-6)
    restore_actor_optimizer(new_opt, copy.deepcopy(legacy_opt.state_dict()), restored)
    assert len(new_opt.param_groups[0]["params"]) == len(list(restored.parameters()))


def test_bf16_frozen_opponent_preserves_fp32_card_ids_and_unit_flags():
    cfg, tcfg = _tiny_v3_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StateActorCritic(cfg, tcfg, decision_ticks=8).to(device).eval()
    orig_emb = model.card_embedding.weight.detach().clone()
    frozen = _prepare_frozen_opponent(copy.deepcopy(model), device=device, precision="bf16")

    if device.type == "cuda":
        assert frozen.frame.entity_in.weight.dtype == torch.float32
        assert frozen.card_embedding.weight.dtype == torch.float32
        assert torch.equal(frozen.card_embedding.weight, orig_emb)

    header = torch.zeros(2, 2, 224, device=device)
    header[:, :, 7] = 917.0 / 1466.0
    header[:, :, 28] = 452.0 / 1466.0
    header[:, :, 116] = 1416.0 / 1466.0
    entities = torch.zeros(2, 2, 4, 34, device=device)
    entities[:, :, 0, 1] = 1.0 / 8.0
    entities[:, :, 0, 3] = 917.0 / 1466.0
    entities[:, :, 0, 6:8] = 0.2
    entities[:, :, 0, 10] = float(SchemaV4.F_ALIVE | SchemaV4.F_AIR) / 65535.0
    mask = torch.ones(2, 2, 4, dtype=torch.bool, device=device)
    hands = torch.tensor([[[917, 527, 1393, 1416]] * 2] * 2, dtype=torch.long, device=device)
    legal = torch.ones(2, 2, 2307, dtype=torch.bool, device=device)

    with torch.no_grad():
        lp_fp32, _, _ = model.forward_state(header, entities, mask, legal, hand_card_ids=hands, compute_value=False)
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp_bf16, _, _ = frozen.forward_state(header, entities, mask, legal, hand_card_ids=hands, compute_value=False)
        else:
            lp_bf16, _, _ = frozen.forward_state(header, entities, mask, legal, hand_card_ids=hands, compute_value=False)

    ckl, tkl = factorized_anchor_kl(lp_fp32.reshape(-1, 2307), lp_bf16.reshape(-1, 2307))
    assert float(ckl.mean()) < 1e-3
    assert float(tkl.mean()) < 1e-3


def test_entity_level_rejects_torn_memory_reads():
    assert _entity_level(14) == 15
    assert _entity_level(None) == SchemaV4.UNKNOWN
    assert _entity_level(-1) == SchemaV4.UNKNOWN
    assert _entity_level(1097227830) == SchemaV4.UNKNOWN


def test_opponent_pool_load_recovers_missing_ema_decay(tmp_path):
    import json
    from cr_rl.opponents.league import OpponentPool

    pool_file = tmp_path / "opponent_pool.json"
    pool_file.write_text(
        json.dumps(
            {
                "uniform_mix": 0.1,
                "entries": [
                    {
                        "policy_id": 0,
                        "checkpoint": str(tmp_path / "anc.pt"),
                        "generation": 0,
                        "role": "anchor",
                        "ema_score": 0.58,
                    },
                    {
                        "policy_id": 1,
                        "checkpoint": str(tmp_path / "h1.pt"),
                        "generation": 80,
                        "role": "historical",
                        "ema_score": 0.48,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    pool = OpponentPool.load(pool_file)
    assert pool.ema_decay == 0.95
    pool.record(1, 1.0, learner_version=161)
    assert pool.entries[1].ema_score != 0.48


def test_merge_expansion_decks_populates_explicit_weights(tmp_path):
    import yaml
    from cr_rl.training.deck_augmentation import deck_probabilities
    from cr_rl.training.state_selfplay import _merge_expansion_decks

    base = {
        "version": 2,
        "decks": {"d0": ["Giant", "Wizard", "Rage", "Zap", "MiniPekka", "DarkPrince", "Minions", "Skeletons"]},
        "slots": {"d0": [0] * 8},
        "deck_sampling": {"mode": "explicit_weights", "weights": {"d0": 10.0}},
    }
    exp_file = tmp_path / "expand.yaml"
    exp_file.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "decks": {"m1": ["MegaKnight", "Firecracker", "Valkyrie", "Tesla", "Skeletons", "Log", "Zap", "Bats"]},
                "slots": {"m1": [1, 1, 0, 0, 0, 0, 0, 0]},
            }
        ),
        encoding="utf-8",
    )
    merged = _merge_expansion_decks(base, exp_file, tmp_path)
    probs = deck_probabilities(merged, list(merged["decks"]))
    assert probs is not None and len(probs) == 2 and abs(sum(probs) - 1.0) < 1e-6


def test_anchor_kl_deadzone_zero_gradient_inside_deadzone():
    from cr_rl.training.state_ppo import StatePPOConfig

    cfg = StatePPOConfig(anchor_kl_coef=0.015, anchor_kl_deadzone=0.138)
    assert cfg.anchor_kl_deadzone == 0.138

    inside = torch.tensor(0.125, requires_grad=True)
    loss_inside = cfg.anchor_kl_coef * torch.clamp_min(inside - cfg.anchor_kl_deadzone, 0.0)
    loss_inside.backward()
    assert float(loss_inside.detach()) == 0.0
    assert float(inside.grad) == 0.0

    outside = torch.tensor(0.160, requires_grad=True)
    loss_outside = cfg.anchor_kl_coef * torch.clamp_min(outside - cfg.anchor_kl_deadzone, 0.0)
    loss_outside.backward()
    assert abs(float(loss_outside.detach()) - 0.015 * (0.160 - 0.138)) < 1e-7
    assert abs(float(outside.grad) - 0.015) < 1e-7


def test_crforge_domain_calibration_scales_level16_and_timeline_headers():
    from cr_rl.client.schema_adapter import _default_timeline_full_bar_ms, _power_level_mult

    assert _power_level_mult(1) == 100
    assert _power_level_mult(11) == 256
    assert _power_level_mult(16) == 409
    scale = _power_level_mult(11) / float(_power_level_mult(16))
    assert abs(round(7728 * scale) - 4824) <= 16
    assert abs(round(4858 * scale) - 3052) <= 16
    assert _default_timeline_full_bar_ms(15_000) == 28_000
    assert _default_timeline_full_bar_ms(125_000) == 14_000
    assert _default_timeline_full_bar_ms(250_000) == 9_300


