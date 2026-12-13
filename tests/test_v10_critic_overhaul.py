"""Unit & CUDA integration tests for v10 Principled Critic Overhaul (PhiRes + HL-Gauss + Dual-Timescale + Replay)."""
from __future__ import annotations

import os
import numpy as np
import torch

os.environ["CRRL_ALLOW_TF32"] = "0"

from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.models.critic_value_head import CriticDualDistributionalHead
from cr_rl.models.policy import ModelConfig
from cr_rl.models.state_policy import StateActorCritic, StateValueNetwork, state_value_model_from_checkpoint
from cr_rl.models.state_temporal import StateTemporalConfig
from cr_rl.training.resume_options import override_resume_rates
from cr_rl.training.rewards import RewardConfig, tower_potentials
from cr_rl.training.state_ppo import StatePPOConfig, optimize_state_separate, prepare_state_rollout_targets
from cr_rl.training.state_selfplay import _build_critic_param_groups, restore_critic_optimizer


class _MockSchema:
    header_ints = S.HEADER_INTS
    entity_ints = S.ENTITY_INTS
    max_entities = 16
    seat_ints = S.HEADER_INTS + 16 * S.ENTITY_INTS
    scales = {"elixir_scale": 10000.0}

    def __init__(self) -> None:
        names = [f"f_{i}" for i in range(S.HEADER_INTS)]
        names[S.H_TICK] = "tick"
        names[S.H_ELIXIR] = "elixir"
        names[S.H_ELIXIR_RESERVED] = "elixir_reserved"
        names[S.H_CROWNS] = "crowns"
        names[S.H_CROWNS_ENEMY] = "crowns_enemy"
        for k in range(4):
            names[S.H_HAND_CARD + k] = "hand_card"
            names[S.H_HAND_COST + k] = "hand_cost"
        names[S.H_NEXT_CARD] = "next_card"
        for k in range(8):
            names[S.H_DECK + k] = "deck"
        tower_names = (
            "own_king_hp",
            "own_king_max_hp",
            "own_left_hp",
            "own_left_max_hp",
            "own_right_hp",
            "own_right_max_hp",
            "enemy_king_hp",
            "enemy_king_max_hp",
            "enemy_left_hp",
            "enemy_left_max_hp",
            "enemy_right_hp",
            "enemy_right_max_hp",
        )
        for k, tn in enumerate(tower_names):
            names[S.H_TOWERS + k] = tn
        names[S.H_ENTITY_COUNT] = "entity_count"
        names[S.H_EPISODE_STEP] = "episode_step"
        names[S.H_TIME_MS] = "time_ms"
        names[S.H_SECTION_LEFT_MS] = "section_left_ms"
        names[S.H_FULL_BAR_MS] = "full_bar_ms"
        names[S.H_OVERTIME] = "overtime"
        self.header_fields = tuple(names)
        self.header: dict[str, list[int]] = {}
        for idx, nm in enumerate(self.header_fields):
            self.header.setdefault(nm, []).append(idx)

        enames = [f"e_{i}" for i in range(S.ENTITY_INTS)]
        enames[S.E_ID] = "id"
        enames[S.E_KIND] = "kind"
        enames[S.E_SIDE] = "side"
        enames[S.E_ROW] = "row"
        enames[S.E_X] = "x"
        enames[S.E_Y] = "y"
        enames[S.E_HP] = "hp"
        enames[S.E_MAX_HP] = "max_hp"
        enames[7] = "max_hp"
        enames[8] = "shield"
        enames[9] = "state"
        enames[10] = "flags"
        enames[11] = "level"
        enames[20] = "buff_0"
        enames[21] = "buff_1"
        enames[22] = "buff_2"
        self.entity_fields = tuple(enames)


def test_exact_analytic_tower_potential_and_hl_gauss_convergence():
    from cr_rl.data.observations import CrForgeObservationAdapter

    schema = _MockSchema()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=1466, entity_bucket=0)
    cfg = ModelConfig(
        entity_layers=1,
        entity_dim=32,
        entity_heads=4,
        temporal_layers=2,
        temporal_dim=64,
        temporal_heads=4,
        header_dim=S.HEADER_INTS,
        entity_feature_dim=S.ENTITY_INTS,
        representation_version=2,
        entity_fields=schema.entity_fields,
        header_fields=schema.header_fields,
    )
    head = CriticDualDistributionalHead(cfg, bottleneck_dim=32, hidden_dim=64, dropout=0.0, trunk_dropout=0.0)

    rng = np.random.default_rng(42)
    raw = np.zeros((12, schema.seat_ints), dtype=np.int32)
    raw[:, S.H_ELIXIR] = rng.integers(0, 100000, size=12)
    raw[:, S.H_CROWNS] = rng.integers(0, 3, size=12)
    raw[:, S.H_CROWNS_ENEMY] = rng.integers(0, 3, size=12)
    for k in range(0, 12, 2):
        mhp = 4837 if k in (0, 6) else 3041
        raw[:, S.H_TOWERS + k + 1] = mhp
        raw[:, S.H_TOWERS + k] = rng.integers(0, mhp + 1, size=12)
    raw[:, S.H_HAND_CARD : S.H_HAND_CARD + 4] = rng.integers(1, 200, size=(12, 4))
    raw[:, S.H_HAND_COST : S.H_HAND_COST + 4] = rng.integers(2, 8, size=(12, 4))

    rcfg = RewardConfig(princess=0.15, king=0.20, crown=0.15, enabled=True)
    hp_pot, cr_pot = tower_potentials(raw, schema, rcfg)
    expected_phi = (hp_pot + cr_pot).astype(np.float32)

    h_norm, e_norm, m_norm = adapter(raw)
    sb, phi_t = head.extract_scoreboard_and_phi(
        torch.as_tensor(h_norm),
        None,
        None,
        None,
        tower_phi_weights=(0.15, 0.20, 0.15),
        flat_entities=torch.as_tensor(e_norm),
        flat_entity_mask=torch.as_tensor(m_norm),
    )
    assert sb.shape == (12, head.SCOREBOARD_DIM) == (12, 53)
    assert np.allclose(phi_t.numpy(), expected_phi, atol=1e-5)

    # Verify V18 1-1 crown dead-tower tiebreaker fix: when left princess towers are both dead (0 HP)
    # and own remaining right tower is 100 HP vs enemy 3041 HP, alive_wk_diff (col 36) & tb_diff (col 37) are strongly negative!
    raw_11 = np.zeros((2, schema.seat_ints), dtype=np.int32)
    raw_11[:, S.H_CROWNS] = 1
    raw_11[:, S.H_CROWNS_ENEMY] = 1
    raw_11[:, S.H_OVERTIME] = 1
    raw_11[:, S.H_TIME_MS] = 299000
    raw_11[:, S.H_SECTION_LEFT_MS] = 1000
    # Own: King 4837/4837, Left 0/3041, Right 100/3041; Enemy: King 4837/4837, Left 0/3041, Right 3041/3041
    raw_11[0, S.H_TOWERS : S.H_TOWERS + 12] = [4837, 4837, 0, 3041, 100, 3041, 4837, 4837, 0, 3041, 3041, 3041]
    raw_11[1, S.H_TOWERS : S.H_TOWERS + 12] = [4837, 4837, 0, 3041, 3041, 3041, 4837, 4837, 0, 3041, 100, 3041]
    h_11, e_11, m_11 = adapter(raw_11)
    sb_11, _ = head.extract_scoreboard_and_phi(
        torch.as_tensor(h_11), flat_entities=torch.as_tensor(e_11), flat_entity_mask=torch.as_tensor(m_11)
    )
    assert np.isclose(float(sb_11[0, 9].item()), 0.0)  # legacy princess min(ol, or_) was blind (0.0)!
    assert float(sb_11[0, 36].item()) < -0.90  # V18 alive_wk_diff catches imminent sudden-death loss!
    assert float(sb_11[1, 36].item()) > 0.90
    assert float(sb_11[0, 44].item()) < -0.80  # V18 tb_cliff_10s fires strongly in final 5s of overtime!

    # HL-Gauss bin targets sum to 1 and preserve expectation
    targets = torch.linspace(-1.4, 1.4, 12)
    dist = head.hl_gauss_targets(targets)
    assert torch.allclose(dist.sum(dim=-1), torch.ones(12), atol=1e-5)
    exp_targets = (dist * head.bin_centers[None, :]).sum(dim=-1)
    assert torch.allclose(exp_targets, targets, atol=2.0e-3)

    # Gradient descent fits both V_long (Orthogonalized Two-Stage) and V_short cleanly
    ctx = torch.randn(12, 64)
    short_t = targets * 0.4
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    loss0 = None
    for _ in range(90):
        opt.zero_grad()
        vl, logits, phi, vs = head(
            ctx,
            torch.as_tensor(h_norm),
            flat_entities=torch.as_tensor(e_norm),
            flat_entity_mask=torch.as_tensor(m_norm),
            tower_phi_weights=(0.15, 0.20, 0.15),
        )
        assert logits.shape == (12, 3 * head.NUM_BINS)
        loss, mse = head.compute_loss(vl, logits, phi, vs, targets, short_t)
        if loss0 is None:
            loss0 = float(mse.item())
        loss.backward()
        opt.step()
    assert float(mse.item()) < 0.02 * loss0


def test_legacy_critic_migration_layered_optimizer_and_replay_ppo():
    from cr_rl.data.observations import CrForgeObservationAdapter

    schema = _MockSchema()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=1466, entity_bucket=0)
    cfg = ModelConfig(
        entity_layers=1,
        entity_dim=32,
        entity_heads=4,
        temporal_layers=2,
        temporal_dim=64,
        temporal_heads=4,
        header_dim=S.HEADER_INTS,
        entity_feature_dim=S.ENTITY_INTS,
        representation_version=2,
        entity_fields=schema.entity_fields,
        header_fields=schema.header_fields,
    )
    tcfg = StateTemporalConfig(width=64, heads=4, kv_heads=2, head_dim=16, pattern=("kda", "gqa"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor = StateActorCritic(cfg, tcfg, decision_ticks=8).to(dev)
    critic_src = StateValueNetwork(cfg, tcfg, decision_ticks=8).to(dev)
    critic_src.initialize_encoder(actor)

    # Simulate legacy piton checkpoint lacking `critic_dual_head.` + 1-group AdamW state
    legacy_sd = {k: v.cpu() for k, v in critic_src.state_dict().items() if not k.startswith("critic_dual_head.")}
    legacy_params = [p for n, p in critic_src.named_parameters() if not n.startswith("critic_dual_head.")]
    leg_opt = torch.optim.AdamW(legacy_params, lr=2e-5)
    for p in legacy_params[:3]:
        p.grad = torch.zeros_like(p)
    leg_opt.step()
    leg_opt_sd = leg_opt.state_dict()

    ckpt = {
        "model_architecture_version": 3,
        "decision_ticks": 8,
        "critic_config": cfg.__dict__,
        "temporal_config": tcfg.__dict__,
        "critic": legacy_sd,
    }
    critic = state_value_model_from_checkpoint(ckpt, device=dev)
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    critic.privileged_dropout = 0.25

    groups = _build_critic_param_groups(
        critic, base_lr=6e-6, head_lr_scale=7.0, trunk_weight_decay=0.01, head_weight_decay=1e-4
    )
    assert len(groups) == 4
    c_opt = torch.optim.AdamW(groups, lr=6e-6, fused=(dev.type == "cuda"))
    restore_critic_optimizer(c_opt, leg_opt_sd, critic)
    rep = override_resume_rates(c_opt, c_opt, critic_lr=6e-6)
    assert np.isclose(rep["critic"]["after"][0], 6e-6)
    assert np.isclose(rep["critic"]["after"][-1], 4.2e-5)

    # Also test 4-group (pre-scoreboard_skip) -> 6-group (with dual_head_lr_scale=40.0) migration!
    pre_skip_groups = [
        {"params": [p for n, p in critic.named_parameters() if not n.startswith("critic_dual_head.scoreboard_logits.")][:10], "lr": 3e-6, "lr_scale": 1.0},
        {"params": [p for n, p in critic.named_parameters() if not n.startswith("critic_dual_head.scoreboard_logits.")][10:], "lr": 1.5e-5, "lr_scale": 5.0},
    ]
    pre_skip_opt_sd = torch.optim.AdamW(pre_skip_groups, lr=3e-6).state_dict()
    groups_6 = _build_critic_param_groups(
        critic, base_lr=3e-6, head_lr_scale=4.0, trunk_weight_decay=0.02, head_weight_decay=0.01, dual_head_lr_scale=40.0
    )
    assert len(groups_6) == 6
    c_opt6 = torch.optim.AdamW(groups_6, lr=3e-6, fused=(dev.type == "cuda"))
    restore_critic_optimizer(c_opt6, pre_skip_opt_sd, critic)
    rep6 = override_resume_rates(c_opt6, c_opt6, critic_lr=3e-6)
    assert np.isclose(rep6["critic"]["after"][-1], 1.2e-4)

    # Also test same-layout head tensor shape change (e.g. resized scoreboard skip): unchanged tensors keep moments!
    for p in c_opt6.param_groups[0]["params"][:1] + c_opt6.param_groups[-1]["params"][:1]:
        p.grad = torch.ones_like(p)
    c_opt6.step()
    mutated_sd = c_opt6.state_dict()
    last_key = mutated_sd["param_groups"][-1]["params"][0]
    mutated_sd["state"][last_key]["exp_avg"] = torch.zeros((3, 5), device=dev)
    mutated_sd["state"][last_key]["exp_avg_sq"] = torch.zeros((3, 5), device=dev)
    c_opt6_reloaded = torch.optim.AdamW(
        _build_critic_param_groups(critic, base_lr=3e-6, head_lr_scale=4.0, dual_head_lr_scale=40.0),
        lr=3e-6,
        fused=(dev.type == "cuda"),
    )
    restore_critic_optimizer(c_opt6_reloaded, mutated_sd, critic)
    first_key = c_opt6_reloaded.state_dict()["param_groups"][0]["params"][0]
    assert first_key in c_opt6_reloaded.state_dict()["state"]
    assert last_key not in c_opt6_reloaded.state_dict()["state"]

    # Build 3 complete segments + 2 replay segments and run optimize_state_separate
    def _seg(role: str, outcome: float, seed: int):
        rng = np.random.default_rng(seed)
        T = 16
        raw = np.zeros((T, schema.seat_ints), dtype=np.int32)
        raw[:, S.H_ELIXIR] = 50000
        raw[:, S.H_HAND_CARD : S.H_HAND_CARD + 4] = [10, 20, 30, 40]
        raw[:, S.H_HAND_COST : S.H_HAND_COST + 4] = [3, 4, 5, 6]
        for k in range(0, 12, 2):
            raw[:, S.H_TOWERS + k + 1] = 3041
            raw[:, S.H_TOWERS + k] = 3041
        legal = np.zeros((T, 2307), dtype=bool)
        legal[:, 0] = True
        legal[:, 1:8] = True
        rew = np.zeros(T, dtype=np.float32)
        rew[-1] = outcome
        term = np.zeros(T, dtype=bool)
        term[-1] = True
        return {
            "raw_obs": raw,
            "enemy_priv": np.zeros((T, 24), dtype=np.int32),
            "legal_masks": legal,
            "actions": np.zeros(T, dtype=np.int64),
            "old_log_probs": np.zeros(T, dtype=np.float32),
            "old_values": rng.normal(0.0, 0.05, size=T).astype(np.float32),
            "rewards": rew,
            "terminated": term,
            "truncated": np.zeros(T, dtype=bool),
            "dones": term.copy(),
            "valid": np.ones(T, dtype=bool),
            "full_episode": True,
            "has_complete_prefix": True,
            "behavior_version": 1,
            "opponent_role": role,
            "opponent_ema": 0.5,
        }

    segs = [_seg("current", 1.0, 1), _seg("historical", -1.0, 2), _seg("anchor", 1.0, 3)]
    t_info = prepare_state_rollout_targets(
        segs,
        gamma=0.9997,
        gae_lambda=0.96,
        critic_gae_lambda=0.995,
        choice_only=True,
        critic_warmup=False,
        per_role_advantage_norm=True,
        critic_mc_mix=0.50,
    )
    assert "role_ev_mc" in t_info and "role_mc_bias" in t_info and "phase_ev_mc" in t_info
    assert set(t_info["role_ev_mc"].keys()) == {"current", "historical", "anchor"}

    replay_seg = {
        "raw_obs": segs[0]["raw_obs"],
        "enemy_priv": segs[0]["enemy_priv"],
        "returns": segs[0]["mc_returns"].copy(),
        "short_returns": segs[0]["short_returns"].copy(),
        "critic_mask": np.ones(16, dtype=bool),
        "opponent_role": "current",
        "opponent_ema": 0.5,
        "h0_critic": None,
    }
    a_opt = torch.optim.AdamW(actor.parameters(), lr=8e-7)
    ppo_cfg = StatePPOConfig(
        precision="fp16" if dev.type == "cuda" else "fp32",
        full_episode_bptt=True,
        critic_epochs=2,
        critic_batch_size=2,
        critic_effective_batch_size=32,
        critic_mc_mix=0.50,
        critic_hl_gauss=True,
    )
    out = optimize_state_separate(
        actor,
        critic,
        actor,
        a_opt,
        c_opt,
        adapter,
        segs,
        ppo_cfg,
        rng=np.random.default_rng(0),
        actor_device=dev,
        critic_device=dev,
        actor_enabled=False,
        critic_extra_segments=[replay_seg],
    )
    assert out["actor_steps"] == 0
    assert out["critic_steps"] > 0
    assert np.isfinite(out["metrics"]["value_loss"])
    assert np.isfinite(out["metrics"]["critic_dist_loss"])
    assert out["metrics"]["critic_replay_segments"] == 1

    # Verify `set_freeze_encoder_for_dual_head(True)`: encoder & matchup head stay 100% bit-identical while dual head updates!
    critic.set_freeze_encoder_for_dual_head(True)
    critic.train(True)
    assert critic.training is True
    assert critic.critic_dual_head.training is True
    assert critic.frame.training is False
    enc_before = {
        k: v.detach().clone()
        for k, v in critic.state_dict().items()
        if not k.startswith("critic_dual_head.")
    }
    dual_before = {
        k: v.detach().clone()
        for k, v in critic.state_dict().items()
        if k.startswith("critic_dual_head.")
    }
    out_frozen = optimize_state_separate(
        actor,
        critic,
        actor,
        a_opt,
        c_opt6_reloaded,
        adapter,
        segs,
        ppo_cfg,
        rng=np.random.default_rng(1),
        actor_device=dev,
        critic_device=dev,
        actor_enabled=False,
        critic_extra_segments=[replay_seg],
    )
    assert out_frozen["critic_steps"] > 0
    # Verify `_frozen_dual_cache` was populated on complete-MC segments and survives in-place slab overwrites!
    assert segs[0].get("_frozen_dual_cache") is not None
    cached_replay_entry = {
        "raw_obs": np.empty((0, schema.seat_ints), dtype=np.int32),
        "critic_mask": np.ones((int(segs[0]["_frozen_dual_cache"][0].shape[0]),), dtype=bool),
        "_frozen_dual_cache": segs[0].pop("_frozen_dual_cache"),
    }
    # Simulate `self._wave_slab` overwriting `segs[0]["raw_obs"]` in-place on the next wave
    segs[0]["raw_obs"][:] = 0
    out_frozen_rep = optimize_state_separate(
        actor,
        critic,
        actor,
        a_opt,
        c_opt6_reloaded,
        adapter,
        segs[1:],
        ppo_cfg,
        rng=np.random.default_rng(2),
        actor_device=dev,
        critic_device=dev,
        actor_enabled=False,
        critic_extra_segments=[cached_replay_entry],
    )
    assert out_frozen_rep["critic_steps"] > 0
    assert out_frozen_rep["critic_samples"] == (16 * 2 + 16) * ppo_cfg.critic_epochs
    for k, prev in enc_before.items():
        assert torch.equal(critic.state_dict()[k], prev), f"Frozen encoder tensor mutated: {k}"
    assert any(
        not torch.equal(critic.state_dict()[k], prev)
        for k, prev in dual_before.items()
    ), "Dual head parameters did not update under frozen encoder mode"

    # Verify exact-layout resume updates dual_head_lr_scale (e.g. cold-init 200x -> steady-state 45x)
    saved_opt_200 = c_opt6_reloaded.state_dict()
    c_groups_45 = _build_critic_param_groups(
        critic,
        1.0e-6,
        head_lr_scale=15.0,
        trunk_weight_decay=0.03,
        head_weight_decay=0.04,
        dual_head_lr_scale=45.0,
    )
    c_opt_45 = torch.optim.AdamW(c_groups_45, lr=1.0e-6)
    restore_critic_optimizer(c_opt_45, saved_opt_200, critic)
    override_resume_rates(a_opt, c_opt_45, None, 1.0e-6)
    assert [round(g["lr"], 10) for g in c_opt_45.param_groups] == [
        1.0e-6,
        1.0e-6,
        1.5e-5,
        1.5e-5,
        4.5e-5,
        4.5e-5,
    ]


def test_v19_zero_residual_migration_mid20_conservation_and_calib_metrics():
    from cr_rl.data.observations import CrForgeObservationAdapter

    schema = _MockSchema()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=1466, entity_bucket=0)
    cfg = ModelConfig(
        entity_layers=1,
        entity_dim=32,
        entity_heads=4,
        temporal_layers=2,
        temporal_dim=64,
        temporal_heads=4,
        header_dim=S.HEADER_INTS,
        entity_feature_dim=S.ENTITY_INTS,
        representation_version=2,
        entity_fields=schema.entity_fields,
        header_fields=schema.header_fields,
    )
    tcfg = StateTemporalConfig(width=64, heads=4, kv_heads=2, head_dim=16, pattern=("kda", "gqa"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    critic_ref = StateValueNetwork(cfg, tcfg, decision_ticks=8).to(dev)
    critic_ref.tower_phi_weights = (0.15, 0.20, 0.15)
    # Give V18 layers non-trivial trained weights while keeping V19 mid20 zero-output
    with torch.no_grad():
        critic_ref.critic_dual_head.scoreboard_logits.weight.normal_(0.0, 0.05)
        critic_ref.critic_dual_head.logits_long.weight.normal_(0.0, 0.05)
        critic_ref.critic_dual_head.reset_v19_mid_parameters()
    critic_ref.eval()

    # Strip `mid20_*` keys to simulate resuming a live V18 checkpoint + V18 6-group optimizer
    v18_prefixes = ("critic_dual_head.mid20_skip.", "critic_dual_head.mid20_mlp.")
    v18_sd = {k: v.detach().cpu().clone() for k, v in critic_ref.state_dict().items() if not k.startswith(v18_prefixes)}
    v18_params = [p for n, p in critic_ref.named_parameters() if not n.startswith(v18_prefixes)]
    v18_opt = torch.optim.AdamW(v18_params, lr=1e-5)
    for p in v18_params[:4]:
        p.grad = torch.ones_like(p) * 0.01
    v18_opt.step()
    v18_opt_sd = v18_opt.state_dict()

    ckpt_v18 = {
        "model_architecture_version": 3,
        "decision_ticks": 8,
        "critic_config": cfg.__dict__,
        "temporal_config": tcfg.__dict__,
        "critic": v18_sd,
    }
    critic_v19 = state_value_model_from_checkpoint(ckpt_v18, device=dev)
    critic_v19.tower_phi_weights = (0.15, 0.20, 0.15)
    critic_v19.eval()

    # Hidden projection of mid20_mlp must be symmetry-broken (!= 0), while output projections are exact 0
    assert float(critic_v19.critic_dual_head.mid20_mlp[1].weight.abs().max().item()) > 1e-4
    assert float(critic_v19.critic_dual_head.mid20_mlp[4].weight.abs().max().item()) == 0.0
    assert float(critic_v19.critic_dual_head.mid20_skip.weight.abs().max().item()) == 0.0

    # Calm opening states (t=4s, 4e vs 6e): mid_20 is 100% invariant to bar elixir, and V19 == V18 bit-for-bit!
    raw2 = np.zeros((2, 1, schema.seat_ints), dtype=np.int32)
    raw2[0, 0, S.H_ELIXIR] = 40000
    raw2[1, 0, S.H_ELIXIR] = 60000
    raw2[:, 0, S.H_TIME_MS] = 4000
    raw2[:, 0, S.H_HAND_CARD : S.H_HAND_CARD + 4] = [12, 34, 56, 78]
    raw2[:, 0, S.H_DECK : S.H_DECK + 8] = [12, 34, 56, 78, 90, 102, 114, 126]
    for k in range(0, 12, 2):
        mhp = 4837 if k in (0, 6) else 3041
        raw2[:, 0, S.H_TOWERS + k : S.H_TOWERS + k + 2] = [mhp, mhp]
    h_np, e_np, m_np = adapter(raw2)
    ht = torch.as_tensor(h_np, device=dev)
    et = torch.as_tensor(e_np, device=dev)
    mt = torch.as_tensor(m_np, device=dev)
    ep = torch.zeros((2, 1, 24), dtype=torch.int32, device=dev)
    ep[:, :, 0] = 50000
    ep[:, :, 3:7] = torch.tensor([15, 25, 35, 45], dtype=torch.int32, device=dev)
    ep[:, :, 8:16] = torch.tensor([15, 25, 35, 45, 55, 65, 75, 85], dtype=torch.int32, device=dev)

    with torch.no_grad():
        v_ref, _ = critic_ref.forward_state(ht, et, mt, enemy_priv=ep)
        v_new, _ = critic_v19.forward_state(ht, et, mt, enemy_priv=ep)
        assert torch.equal(v_ref, v_new)
        sb2, mid2, _, _ = critic_v19.critic_dual_head.extract_all_features(
            ht.reshape(2, -1), ep.reshape(2, -1), flat_entities=et.reshape(2, 16, -1), flat_entity_mask=mt.reshape(2, 16)
        )
        assert mid2.shape == (2, 20)
        assert torch.equal(mid2[0], mid2[1])

    # Optimizer migration preserves V18 moments and inserts empty moments for V19 mid20_*
    groups_v19 = _build_critic_param_groups(
        critic_v19, base_lr=1e-6, head_lr_scale=15.0, trunk_weight_decay=0.03, head_weight_decay=0.04, dual_head_lr_scale=30.0
    )
    opt_v19 = torch.optim.AdamW(groups_v19, lr=1e-6, fused=(dev.type == "cuda"))
    restore_critic_optimizer(opt_v19, v18_opt_sd, critic_v19)
    assert len(opt_v19.state_dict()["state"]) >= 4


def test_smooth_tac_gate_and_2d_splash_cone_head():
    """Verify Critic smooth tac_gate bridge continuity & Actor 2D spatial splash cone + unconfounded f0."""
    from cr_rl.data.observations import CrForgeObservationAdapter
    from cr_rl.models.closed_loop_head import ClosedLoopMacroHead
    from cr_rl.models.state_policy import state_model_from_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schema = _MockSchema()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=1466, entity_bucket=0)
    cfg = ModelConfig(
        entity_layers=1,
        entity_dim=32,
        entity_heads=4,
        temporal_layers=2,
        temporal_dim=64,
        temporal_heads=4,
        header_dim=S.HEADER_INTS,
        entity_feature_dim=S.ENTITY_INTS,
        representation_version=2,
        entity_fields=schema.entity_fields,
        header_fields=schema.header_fields,
    )
    tcfg = StateTemporalConfig(width=64, heads=4, kv_heads=2, head_dim=16, pattern=("kda", "gqa"))
    actor = StateActorCritic(cfg, tcfg).to(dev).eval()
    critic = StateValueNetwork(cfg, tcfg).to(dev).eval()

    # 1. Legacy checkpoint without splash_tile_scale loads strictly with splash_tile_scale == 0.0
    leg_sd = {k: v.clone() for k, v in actor.state_dict().items() if k != "closed_loop_head.splash_tile_scale"}
    ckpt_actor = {
        "model_architecture_version": 3,
        "decision_ticks": 8,
        "config": cfg.__dict__,
        "temporal_config": tcfg.__dict__,
        "model": leg_sd,
    }
    actor_loaded = state_model_from_checkpoint(ckpt_actor, device=dev).eval()
    assert float(actor_loaded.closed_loop_head.splash_tile_scale.item()) == 0.0

    # 2. Critic tac_gate: 0.0 on t=4s calm opening banking, 1.0 continuously when enemy Wizard is at bridge y=0.453 OR y=0.391 OR killed!
    raw3 = np.zeros((3, 1, schema.seat_ints), dtype=np.int32)
    raw3[0, 0, S.H_ELIXIR] = 50000
    raw3[0, 0, S.H_TIME_MS] = 4000
    raw3[1, 0, S.H_ELIXIR] = 85000
    raw3[1, 0, S.H_TIME_MS] = 10000  # even at t=10s (<12s), live enemy troop turns tac_gate ON continuously!
    raw3[2, 0, S.H_ELIXIR] = 45000
    raw3[2, 0, S.H_TIME_MS] = 28000  # post-counter after Wizard killed at t=28s: tac_gate stays 1.0!
    for k in range(0, 12, 2):
        mhp = 4837 if k in (0, 6) else 3041
        raw3[:, 0, S.H_TOWERS + k : S.H_TOWERS + k + 2] = [mhp, mhp]
    h_np, e_np, m_np = adapter(raw3)
    ht = torch.as_tensor(h_np, device=dev)
    et = torch.as_tensor(e_np, device=dev).clone()
    mt = torch.as_tensor(m_np, device=dev).clone()

    # Inject live enemy Wizard (1-based idx 1396 -> 0-based row_id 1395) at left bridge (x=0.20, y=0.453) on row 1
    clh = actor_loaded.closed_loop_head
    wiz_1idx = int(((clh.unit_physics[:, 6] >= 0.9) & (clh.unit_physics[:, 7] >= 0.9) & (clh.unit_physics[:, 1] == 0) & (clh.unit_worth == 5.0)).nonzero()[0].item())
    wiz_row0 = wiz_1idx - 1
    et[1, 0, 0, clh.kind_idx] = 1.0 / 8.0   # char
    et[1, 0, 0, clh.side_idx] = 1.0 / 2.0   # enemy
    et[1, 0, 0, clh.row_idx] = float(wiz_row0) / float(cfg.vocab_size)
    et[1, 0, 0, clh.x_idx] = 0.20
    et[1, 0, 0, clh.y_idx] = 0.453
    et[1, 0, 0, clh.hp_idx] = 0.75
    et[1, 0, 0, clh.max_hp_idx] = 0.75
    mt[1, 0, 0] = True

    ep3 = torch.zeros((3, 1, 24), dtype=torch.int32, device=dev)
    ep3[0, 0, 0] = 50000
    ep3[1, 0, 0] = 40000
    ep3[2, 0, 0] = 40000
    sb3, mid3, tac_gate3, _ = critic.critic_dual_head.extract_all_features(
        ht.reshape(3, -1), ep3.reshape(3, -1), flat_entities=et.reshape(3, 16, -1), flat_entity_mask=mt.reshape(3, 16)
    )
    # tac_gate is 0.0 on t=4s calm opening banking, and 1.0 continuously once live enemy troop enters or time >= 24s!
    assert float(tac_gate3[0].item()) == 0.0 and float(sb3[0, 22].item()) == 0.0
    assert float(tac_gate3[1].item()) == 1.0 and float(sb3[1, 21].item()) > 0.80
    assert float(tac_gate3[2].item()) == 1.0 and float(sb3[2, 22].item()) > 0.03

    # 3. ClosedLoopMacroHead 2D spatial splash cone & unconfounded f0_splash_danger
    horde_row0 = 918 - 1     # 5e MinionHorde
    skel_row0 = 1209 - 1     # 1e Skeletons
    rage_row0 = 1058 - 1     # 2e Rage
    single_melee_1idx = int(((clh.unit_physics[:, 12] < 0.30) & (clh.unit_physics[:, 1] == 0) & (clh.unit_physics[:, 0] == 0) & (clh.unit_worth == 4.0)).nonzero()[0].item())
    mpekka_row0 = single_melee_1idx - 1

    hands = torch.tensor([[horde_row0, mpekka_row0, skel_row0, rage_row0]], dtype=torch.long, device=dev)
    tok = torch.zeros((1, 16, cfg.entity_dim), dtype=torch.float32, device=dev)
    st, bsp = clh.eager_board_features(et[1, 0:1], mt[1, 0:1], tok, hands, actor_loaded.row_embedding_module())
    assert bsp.shape == (1, ClosedLoopMacroHead.BOARD_SP_DIM, 576)
    matchup = st[0, :, clh.ATTN_DIM : clh.ATTN_DIM + clh.MATCHUP_DIM]
    f0 = matchup[:, 0]
    assert float(f0[0].item()) > 0.85   # MinionHorde vs bridge Wizard!
    assert float(f0[1].item()) == 0.0   # 4e single melee unit -> 0!
    assert float(f0[2].item()) == 0.0   # 1e Skeletons cycle -> 0!
    assert float(f0[3].item()) == 0.0   # 2e Rage spell -> 0!

    ctx = torch.zeros((1, cfg.temporal_dim), dtype=torch.float32, device=dev)
    cf = torch.zeros((1, 4, cfg.entity_dim), dtype=torch.float32, device=dev)
    t_leg = torch.ones((1, 4, 576), dtype=torch.bool, device=dev)
    with torch.no_grad():
        ds0, dw0, zc0 = clh.macro_and_coarse_tiles(ctx, cf, st, bsp, hands, t_leg)
        assert float(ds0.abs().max().item()) == 0.0
        assert float(dw0.abs().max().item()) == 0.0
        assert float(zc0.abs().max().item()) == 0.0

        clh.splash_tile_scale.fill_(-2.0)
        _, _, zc1 = clh.macro_and_coarse_tiles(ctx, cf, st, bsp, hands, t_leg)
        left_bridge_tile = 13 * 18 + 3    # (r=13, c=3) right in front of left-bridge Wizard (x=0.20, y=0.453)
        right_bridge_tile = 13 * 18 + 14  # (r=13, c=14) opposite lane
        assert float(zc1[0, 0, left_bridge_tile].item()) < -1.4
        assert abs(float(zc1[0, 0, right_bridge_tile].item())) < 1e-4
        assert float(zc1[0, 1].abs().max().item()) == 0.0
        assert float(zc1[0, 2].abs().max().item()) == 0.0
        assert float(zc1[0, 3].abs().max().item()) == 0.0

