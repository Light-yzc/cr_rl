"""Unit tests for v8.2 upgrades (cloud-verified)."""
from __future__ import annotations

import numpy as np
import torch

from cr_rl.models.learned_placement import OriginalPlacementHead
from cr_rl.models.policy import ModelConfig
from cr_rl.models.state_policy import StateActorCritic, StateTemporalConfig, StateValueNetwork
from cr_rl.training.advantages import compute_actor_critic_targets, compute_upgo_positive
from cr_rl.training.state_ppo import prepare_state_rollout_targets


def _tiny_cfg() -> tuple[ModelConfig, StateTemporalConfig]:
    fields = ("elixir", "elixir_reserved", "hand_cost", "hand_cost", "hand_cost", "hand_cost")
    cfg = ModelConfig(
        header_dim=len(fields),
        entity_feature_dim=8,
        action_count=2307,
        vocab_size=64,
        header_fields=fields,
        entity_fields=("f0",) * 8,
        entity_dim=32,
        entity_heads=2,
        entity_layers=1,
        temporal_dim=32,
        temporal_heads=2,
        temporal_layers=1,
        context_len=8,
    )
    tcfg = StateTemporalConfig(width=32, heads=2, kv_heads=1, head_dim=16, pattern=("kda",))
    return cfg, tcfg


def test_opp_context_encoder_zero_init_and_legacy_load():
    cfg, tcfg = _tiny_cfg()
    critic = StateValueNetwork(cfg, tcfg, decision_ticks=8)
    # Remove opp_context_encoder keys to simulate loading a v8.0/v8.1 checkpoint
    legacy_sd = {k: v for k, v in critic.state_dict().items() if not k.startswith("opp_context_encoder.")}
    critic.load_state_dict(legacy_sd, strict=True)

    header = torch.zeros((2, 3, cfg.header_dim), dtype=torch.float32)
    entities = torch.zeros((2, 3, 4, cfg.entity_feature_dim), dtype=torch.float32)
    mask = torch.ones((2, 3, 4), dtype=torch.bool)
    opp_ctx = torch.tensor([[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, -0.15]], dtype=torch.float32)

    v_no_ctx, _ = critic.forward_state(header, entities, mask)
    v_with_ctx, _ = critic.forward_state(header, entities, mask, opp_context=opp_ctx)
    assert torch.allclose(v_no_ctx, v_with_ctx, atol=0.0)


def test_upgo_coef_and_ev_mc():
    rewards = torch.tensor([[0.0], [0.5], [1.0]], dtype=torch.float32)
    values = torch.tensor([[0.2], [0.3], [0.4]], dtype=torch.float32)
    dones = torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float32)
    last_val = torch.tensor([0.0], dtype=torch.float32)

    adv0, ret0 = compute_actor_critic_targets(
        rewards, values, dones, last_val, gamma=0.99, gae_lambda=0.95, critic_gae_lambda=0.99, upgo_coef=0.0
    )
    adv_u, ret_u = compute_actor_critic_targets(
        rewards, values, dones, last_val, gamma=0.99, gae_lambda=0.95, critic_gae_lambda=0.99, upgo_coef=0.35
    )
    upgo_pos = compute_upgo_positive(rewards, values, dones, last_val, gamma=0.99)
    assert (upgo_pos >= 0).all()
    assert torch.allclose(ret0, ret_u, atol=1e-7)
    assert torch.allclose(adv_u, adv0 + 0.35 * upgo_pos, atol=1e-7)

    # Check ev_mc in prepare_state_rollout_targets
    legal = np.zeros((4, 2307), dtype=bool)
    legal[:, :3] = True
    seg = {
        "raw_obs": np.zeros((4, 6), dtype=np.int32),
        "rewards": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "old_values": np.array([0.97, 0.98, 0.99, 1.0], dtype=np.float32),
        "terminated": np.array([False, False, False, True], dtype=bool),
        "truncated": np.zeros(4, dtype=bool),
        "valid": np.ones(4, dtype=bool),
        "legal_masks": legal,
        "has_complete_prefix": True,
        "opponent_role": "anchor",
    }
    info = prepare_state_rollout_targets(
        [seg], gamma=0.99, gae_lambda=0.95, critic_gae_lambda=0.99, choice_only=True, upgo_coef=0.35
    )
    assert info["ev_mc_games"] == 1
    assert np.isfinite(info["ev_mc"])
    assert info["ev_mc"] > 0.5


def test_placement_legal_forward_chunking_parity():
    cfg, tcfg = _tiny_cfg()
    actor = StateActorCritic(cfg, tcfg, decision_ticks=8)
    dec = OriginalPlacementHead(actor)
    frames = 300  # > 256 chunk size
    context = torch.randn(frames, cfg.temporal_dim, requires_grad=True)
    entities = torch.randn(frames, 4, cfg.entity_dim, requires_grad=True)
    emask = torch.ones(frames, 4, dtype=torch.bool)
    card_feat = torch.randn(frames, 4, cfg.entity_dim, requires_grad=True)
    legal_slots = torch.zeros(frames, 4, dtype=torch.bool)
    legal_slots[:, 0] = True
    legal_slots[::2, 1] = True

    out_chunked = dec.legal_forward(context, entities, emask, card_feat, legal_slots)
    # Reference unchunked: call dec.forward on all nonzero pairs at once
    slots, rows = legal_slots.transpose(0, 1).nonzero(as_tuple=True)
    ref_logits = context.new_zeros(frames * 4, 576, dtype=torch.float32)
    ref_vals = dec.forward(context[rows], entities[rows], emask[rows], card_feat[rows], slots)
    ref_logits = ref_logits.index_copy(0, rows * 4 + slots, ref_vals).reshape(frames, 4, 576)

    assert torch.allclose(out_chunked, ref_logits, atol=1e-6)
    out_chunked.sum().backward()
    g_ctx = context.grad.clone()
    context.grad = None
    ref_logits.sum().backward()
    assert torch.allclose(g_ctx, context.grad, atol=1e-5)


def test_wait_hand_residual_slice_cache():
    cfg, tcfg = _tiny_cfg()
    actor = StateActorCritic(cfg, tcfg, decision_ticks=8)
    assert isinstance(actor._hand_cost_sel, slice)
    header = torch.rand(3, cfg.header_dim)
    slots = torch.randn(3, 4)
    hands = torch.tensor([[1, 2, 3, 4], [1, -1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
    out = actor.wait_hand_residual(header, slots, hands)
    assert out.shape == (3, 1)
    assert torch.isfinite(out).all()
