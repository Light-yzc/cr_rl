from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.training.state_ppo import prepare_state_rollout_targets
from cr_rl.training.tactical_rnd import (
    TACTICAL_RND_DIM,
    TacticalRNDModule,
    blend_extrinsic_and_rnd_advantages,
    extract_tactical_rnd_features,
)


def _make_base_obs(batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.zeros((batch, S.SEAT_INTS), dtype=torch.int32)
    raw[:, S.H_ELIXIR] = 50000
    raw[:, S.H_ENTITY_COUNT] = 2
    # Entity 0: Own Tower (KIND_TOWER = 2, should be strictly ignored)
    e0 = S.HEADER_INTS
    raw[:, e0 + S.E_KIND] = S.KIND_TOWER
    raw[:, e0 + S.E_SIDE] = 0
    raw[:, e0 + S.E_HP] = 3052
    raw[:, e0 + S.E_MAX_HP] = 3052
    # Entity 1: Own Giant troop (KIND_CHARACTER = 1, left bridge zone: x=3000, y=10000)
    e1 = S.HEADER_INTS + S.ENTITY_INTS
    raw[:, e1 + S.E_KIND] = S.KIND_CHARACTER
    raw[:, e1 + S.E_SIDE] = 0
    raw[:, e1 + S.E_ROW] = 42
    raw[:, e1 + S.E_X] = 3000
    raw[:, e1 + S.E_Y] = 10000
    raw[:, e1 + S.E_HP] = 3500
    raw[:, e1 + S.E_MAX_HP] = 4091
    raw[:, e1 + S.E_SPEED_PERCENT] = 100
    raw[:, e1 + S.E_HIT_SPEED_PERCENT] = 100
    ep = torch.full((batch, 24), 50000, dtype=torch.int32)
    return raw, ep


def test_tactical_features_strict_invariances() -> None:
    """Clock, own/enemy tower HP loss, static deck/hand card IDs, and sub-zone jitter must yield 0.0 feature diff."""
    raw0, ep0 = _make_base_obs(1)
    z0 = extract_tactical_rnd_features(raw0, ep0)
    assert z0.shape == (1, TACTICAL_RND_DIM)

    # 1. Clock / stalling invariance
    raw_clock = raw0.clone()
    raw_clock[:, S.H_TICK] = 5999
    raw_clock[:, S.H_EPISODE_STEP] = 740
    raw_clock[:, S.H_TIME_MS] = 295000
    raw_clock[:, S.H_SECTION_LEFT_MS] = 5000
    raw_clock[:, S.H_OVERTIME] = 1
    assert torch.max(torch.abs(extract_tactical_rnd_features(raw_clock, ep0) - z0)).item() == 0.0

    # 2. Own tower HP loss / enemy crowns invariance (cannot farm novelty by losing towers!)
    raw_hp = raw0.clone()
    raw_hp[:, S.H_CROWNS_ENEMY] = 2
    raw_hp[:, S.H_TOWERS : S.H_TOWERS + 12] = 123
    raw_hp[:, S.HEADER_INTS + S.E_HP] = 100  # tower entity HP dropped 3052 -> 100
    assert torch.max(torch.abs(extract_tactical_rnd_features(raw_hp, ep0) - z0)).item() == 0.0

    # 3. Random deck / hand / seen card ID invariance
    raw_deck = raw0.clone()
    raw_deck[:, S.H_HAND_CARD : S.H_HAND_CARD + 4] = torch.tensor([11, 77, 203, 999], dtype=torch.int32)
    raw_deck[:, S.H_DECK : S.H_DECK + 8] = torch.tensor([5, 19, 88, 144, 301, 512, 777, 1024], dtype=torch.int32)
    raw_deck[:, S.H_ENEMY_SEEN : S.H_ENEMY_SEEN + 8] = 654
    raw_deck[:, S.H_DECK_LEVEL : S.H_DECK_LEVEL + 8] = 13
    assert torch.max(torch.abs(extract_tactical_rnd_features(raw_deck, ep0) - z0)).item() == 0.0

    # 4. Sub-zone coordinate jitter invariance (x: 3000 -> 4500 in [0,6000), y: 10000 -> 13500 in [8000,16000))
    raw_jitter = raw0.clone()
    e1 = S.HEADER_INTS + S.ENTITY_INTS
    raw_jitter[:, e1 + S.E_X] = 4500
    raw_jitter[:, e1 + S.E_Y] = 13500
    assert torch.max(torch.abs(extract_tactical_rnd_features(raw_jitter, ep0) - z0)).item() == 0.0


def test_collector_and_rage_synergy_sensitivity_and_decay() -> None:
    """Collector + elixir lead and Raged troop push must be distinguishable from plain push & wasted empty Rage."""
    raw_plain, ep_plain = _make_base_obs(1)

    # State B: Elixir Collector deployed in own_back + +3 elixir advantage
    raw_pump, ep_pump = _make_base_obs(1)
    raw_pump[:, S.H_ELIXIR] = 80000
    raw_pump[:, S.H_ENTITY_COUNT] = 3
    e2 = S.HEADER_INTS + 2 * S.ENTITY_INTS
    raw_pump[:, e2 + S.E_KIND] = S.KIND_CHARACTER
    raw_pump[:, e2 + S.E_SIDE] = 0
    raw_pump[:, e2 + S.E_FLAGS] = S.F_ALIVE | S.F_BUILDING
    raw_pump[:, e2 + S.E_ROW] = 109
    raw_pump[:, e2 + S.E_X] = 9000
    raw_pump[:, e2 + S.E_Y] = 2000
    raw_pump[:, e2 + S.E_HP] = 1070
    raw_pump[:, e2 + S.E_MAX_HP] = 1070

    # State C1: Wasted Rage on empty corner (Giant NOT buffed) vs State C2: Rage actually buffing Giant push
    raw_wasted_rage, _ = _make_base_obs(1)
    raw_wasted_rage[:, S.H_ENTITY_COUNT] = 3
    raw_wasted_rage[:, e2 + S.E_KIND] = S.KIND_AREA
    raw_wasted_rage[:, e2 + S.E_SIDE] = 0
    raw_wasted_rage[:, e2 + S.E_ROW] = 311
    raw_wasted_rage[:, e2 + S.E_X] = 16000
    raw_wasted_rage[:, e2 + S.E_Y] = 2000

    raw_syn_rage = raw_wasted_rage.clone()
    e1 = S.HEADER_INTS + S.ENTITY_INTS
    raw_syn_rage[:, e1 + S.E_BUFF_COUNT] = 1
    raw_syn_rage[:, e1 + S.E_SPEED_PERCENT] = 135
    raw_syn_rage[:, e1 + S.E_HIT_SPEED_PERCENT] = 135

    z_plain = extract_tactical_rnd_features(raw_plain, ep_plain)
    z_pump = extract_tactical_rnd_features(raw_pump, ep_pump)
    z_wasted = extract_tactical_rnd_features(raw_wasted_rage, ep_plain)
    z_syn = extract_tactical_rnd_features(raw_syn_rage, ep_plain)

    # Synergy idx 131 (own_buff_hp_syn) is 0 on wasted Rage and strictly positive on Raged Giant!
    assert z_wasted[0, 131].item() == 0.0
    assert z_syn[0, 131].item() > 0.8
    assert z_pump[0, 128].item() > 0.5 and z_pump[0, 129].item() > 0.2

    # Repeatedly visiting plain Giant push must decay its RND error relative to unvisited Collector & Raged push!
    rnd = TacticalRNDModule(minibatch_size=32, opt_epochs=6, predictor_lr=1e-3, update_proportion=1.0, seed=123)
    seg_plain = {
        "raw_obs": raw_plain.repeat(64, 1).numpy(),
        "enemy_priv": ep_plain.repeat(64, 1).numpy(),
        "terminated": np.zeros(64, dtype=bool),
        "dones": np.zeros(64, dtype=bool),
        "valid": np.ones(64, dtype=bool),
    }
    for _ in range(8):
        rnd.process_segments_and_update([seg_plain], train_networks=True)

    err_plain = float(rnd.intrinsic_error(rnd.obs_rms.normalize(z_plain)).item())
    err_pump = float(rnd.intrinsic_error(rnd.obs_rms.normalize(z_pump)).item())
    err_syn = float(rnd.intrinsic_error(rnd.obs_rms.normalize(z_syn)).item())
    assert err_pump > 3.0 * err_plain
    assert err_syn > 3.0 * err_plain


def test_exact_advantage_ratio_and_zero_critic_mutation(tmp_path: Path) -> None:
    """RND advantage blending must achieve exact 2%/5%/10% std ratio and leave Critic returns 100% untouched."""
    rng = np.random.default_rng(42)
    raw_a, ep_a = _make_base_obs(40)
    # Add diverse elixir/HP across steps so RND advantages have non-zero variance
    raw_a[:, S.H_ELIXIR] = torch.linspace(10000, 95000, 40).to(torch.int32)
    raw_a[:, S.HEADER_INTS + S.ENTITY_INTS + S.E_Y] = torch.linspace(2000, 28000, 40).to(torch.int32)

    def _make_seg() -> dict:
        term = np.zeros(40, dtype=bool)
        term[-1] = True
        legal = np.ones((40, 16), dtype=bool)
        return {
            "raw_obs": raw_a.numpy().copy(),
            "enemy_priv": ep_a.numpy().copy(),
            "rewards": rng.normal(0.0, 0.15, size=40).astype(np.float32),
            "old_values": rng.normal(0.0, 0.25, size=40).astype(np.float32),
            "terminated": term,
            "dones": term.copy(),
            "truncated": np.zeros(40, dtype=bool),
            "valid": np.ones(40, dtype=bool),
            "legal_masks": legal,
            "actions": (np.arange(40) % 5).astype(np.int32),
            "has_complete_prefix": True,
        }

    seg_ctrl = _make_seg()
    seg_rnd = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in seg_ctrl.items()}

    rnd = TacticalRNDModule(seed=999)
    stats = rnd.process_segments_and_update([seg_rnd], rng=rng, train_networks=True)
    assert stats["rnd_active"] == 1.0

    # Verify save / load_file bit-exact round-trip
    ckpt_p = tmp_path / "tactical_rnd_state.pt"
    rnd.save(ckpt_p)
    rnd2 = TacticalRNDModule(seed=1)
    rnd2.load_file(ckpt_p)
    z_probe = rnd.obs_rms.normalize(extract_tactical_rnd_features(raw_a[:8], ep_a[:8]))
    assert torch.max(torch.abs(rnd.intrinsic_error(z_probe) - rnd2.intrinsic_error(z_probe))).item() == 0.0
    assert torch.max(torch.abs(rnd.intrinsic_value(z_probe) - rnd2.intrinsic_value(z_probe))).item() == 0.0

    info_ctrl = prepare_state_rollout_targets([seg_ctrl], gamma=0.9997, gae_lambda=0.995, choice_only=True, rnd_adv_ratio=0.0)
    for rho in (0.02, 0.05, 0.10):
        seg_test = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in seg_rnd.items()}
        info_r = prepare_state_rollout_targets([seg_test], gamma=0.9997, gae_lambda=0.995, choice_only=True, rnd_adv_ratio=rho)
        # Extrinsic Critic targets seg["returns"] MUST be bit-identical!
        assert np.max(np.abs(seg_test["returns"] - seg_ctrl["returns"])) == 0.0
        assert abs(info_r["rnd_adv_ratio_achieved"] - rho) < 1e-4
        assert not np.allclose(seg_test["advantages"], seg_ctrl["advantages"])
        assert info_r["explained_variance"] == info_ctrl["explained_variance"]
