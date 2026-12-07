from __future__ import annotations

import numpy as np
import torch

from cr_rl.client.live_control import PendingAbility, reconcile_ability
from cr_rl.opponents.league import OpponentEntry, OpponentPool
from cr_rl.opponents.role_sampling import RoleMixture, pfsp_probabilities
from cr_rl.training.adaptive_kl import AdaptiveActorLRConfig, AdaptiveActorLearningRate
from cr_rl.training.ppo import factorized_anchor_kl, factorized_entropy, factorized_reverse_kl
from cr_rl.training.resume_options import override_resume_rates
from cr_rl.training.state_ppo import (
    _build_microbatch_groups,
    _dual_asymmetric_surrogate,
    _macro_logp_from_joint,
    prepare_state_rollout_targets,
)
from cr_rl.training.state_selfplay import _build_actor_param_groups, restore_actor_optimizer


def _masked_logits(batch: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.full((batch, 2307), -1e9, dtype=torch.float32)
    logits[:, 0] = 1.5  # WAIT legal
    logits[:, 1:25] = torch.linspace(-0.5, 0.5, 24)  # slot 0 has 24 legal tiles; slots 1..3 all illegal (-1e9)!
    anc = logits.clone()
    anc[:, 0] = 1.2
    anc[:, 1:25] = 0.0
    return logits, anc


def test_h3_mask_threshold_and_pure_reverse_anchor_kl():
    logits, anc = _masked_logits(3)
    logits.requires_grad_(True)

    # 1) factorized_entropy must not NaN when slots 1..3 are all -1e9
    ch, th = factorized_entropy(logits)
    loss_h = (ch + th).sum()
    loss_h.backward()
    assert torch.isfinite(ch).all() and torch.isfinite(th).all()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # 2) factorized_reverse_kl & factorized_anchor_kl ignore -1e9 illegal slots cleanly
    logits.grad = None
    rk_c, rk_t = factorized_reverse_kl(logits, anc)
    ak_c_pure, ak_t_pure = factorized_anchor_kl(logits, anc, card_forward_weight=0.0)
    assert torch.allclose(rk_c, ak_c_pure, atol=1e-6)
    assert torch.allclose(rk_t, ak_t_pure, atol=1e-6)
    (ak_c_pure + ak_t_pure).sum().backward()
    assert torch.isfinite(logits.grad).all()

    # 3) Pure Reverse KL allows pruning a small anchor tail without Forward-KL blow-up
    new_lp = torch.full((1, 2307), -1e9)
    anc_lp = torch.full((1, 2307), -1e9)
    new_lp[0, 0] = 0.0
    new_lp[0, 1] = -12.0  # pruned suboptimal card play ~ 6e-6
    anc_lp[0, 0] = 0.0
    anc_lp[0, 1] = -3.7   # ~2.4% BC mistake
    rev_only, _ = factorized_anchor_kl(new_lp, anc_lp, card_forward_weight=0.0)
    mixed_kl, _ = factorized_anchor_kl(new_lp, anc_lp, card_forward_weight=0.5)
    assert float(rev_only.item()) < 0.03
    assert float(mixed_kl.item()) > 3.0 * float(rev_only.item())


def test_decoupled_dual_clip_exact_first_order_gradient_and_negative_bound():
    # Dual-Clip bounds negative advantage when ratio >> 1
    adv_neg = torch.tensor([-2.0, -2.0], dtype=torch.float32)
    log_r = torch.tensor([float(np.log(6.0)), float(np.log(0.9))], dtype=torch.float32)
    surr = _dual_asymmetric_surrogate(log_r, adv_neg, clip_low=0.16, clip_high=0.24, dual_c=3.0)
    # Without dual-clip, 6.0 * (-2.0) = -12.0; with dual_c=3.0 it is bounded at -6.0!
    assert torch.isclose(surr[0], torch.tensor(-6.0, dtype=torch.float32))

    # At ratio == 1.0 (step 0), decoupled (macro + tile) gradient matches joint policy gradient identically
    raw_a = torch.randn(5, 2307, requires_grad=True)
    raw_b = raw_a.detach().clone().requires_grad_(True)
    legal = torch.zeros(5, 2307, dtype=torch.bool)
    legal[:, 0] = True
    legal[:, 1:40] = True
    legal[:, 577:610] = True
    lp_a = torch.log_softmax(raw_a.masked_fill(~legal, -1e9), dim=-1)
    lp_b = torch.log_softmax(raw_b.masked_fill(~legal, -1e9), dim=-1)
    ref_lp = lp_a.detach().clone()
    actions = torch.tensor([0, 5, 580, 0, 12], dtype=torch.long)
    adv = torch.tensor([0.8, 1.5, -1.1, -0.4, 2.0], dtype=torch.float32)

    # Joint loss
    joint_lr = lp_a.gather(-1, actions[:, None]).squeeze(-1) - ref_lp.gather(-1, actions[:, None]).squeeze(-1)
    loss_joint = -_dual_asymmetric_surrogate(joint_lr, adv, 0.16, 0.24, 3.0).mean()
    loss_joint.backward()

    # Decoupled macro + tile loss
    norm_b, macro_b = _macro_logp_from_joint(lp_b)
    norm_ref, macro_ref = _macro_logp_from_joint(ref_lp)
    macro_idx = torch.tensor([0, 1, 2, 0, 1], dtype=torch.long)
    m_lr = macro_b.gather(-1, macro_idx[:, None]).squeeze(-1) - macro_ref.gather(-1, macro_idx[:, None]).squeeze(-1)
    s_m = _dual_asymmetric_surrogate(m_lr, adv, 0.16, 0.24, 3.0)
    play_idx = torch.tensor([1, 2, 4], dtype=torch.long)
    t_lr = (
        norm_b[play_idx].gather(-1, actions[play_idx, None]).squeeze(-1)
        - macro_b[play_idx].gather(-1, macro_idx[play_idx, None]).squeeze(-1)
        - (
            norm_ref[play_idx].gather(-1, actions[play_idx, None]).squeeze(-1)
            - macro_ref[play_idx].gather(-1, macro_idx[play_idx, None]).squeeze(-1)
        )
    )
    s_t = _dual_asymmetric_surrogate(t_lr, adv[play_idx], 0.16, 0.24, 3.0)
    loss_dec = -(s_m.sum() + s_t.sum()) / 5.0
    loss_dec.backward()

    assert torch.allclose(raw_a.grad, raw_b.grad, atol=1e-6)


def test_per_role_advantage_normalization_and_tail_group_merge():
    def _make_seg(role: str, reward_bias: float, length: int = 80):
        legal = np.zeros((length, 2307), dtype=bool)
        legal[:, :4] = True
        return {
            "raw_obs": np.zeros((length, 16), dtype=np.int32),
            "rewards": np.full(length, reward_bias, dtype=np.float32),
            "old_values": np.zeros(length, dtype=np.float32),
            "terminated": np.array([i == length - 1 for i in range(length)], dtype=bool),
            "truncated": np.zeros(length, dtype=bool),
            "valid": np.ones(length, dtype=bool),
            "legal_masks": legal,
            "opponent_role": role,
        }

    segs = [_make_seg("anchor", 0.05, 80), _make_seg("historical", -0.02, 80)]
    # Add small within-role variance so std > 0
    segs[0]["rewards"][::2] += 0.02
    segs[1]["rewards"][::2] -= 0.02

    info = prepare_state_rollout_targets(
        segs,
        gamma=0.99,
        gae_lambda=0.95,
        critic_gae_lambda=0.99,
        choice_only=True,
        per_role_advantage_norm=True,
    )
    assert abs(float(segs[0]["advantages"].mean())) < 1e-5
    assert abs(float(segs[1]["advantages"].mean())) < 1e-5
    assert "anchor" in info["role_explained_variance"]

    # Tail merge under full_episode_bptt (tbptt_chunk=0): 3x80 = 240 samples with BS=160 -> 160 + 80(<80? BS=180: 160->240? BS=140: 160 + 80? Let's use 3x70=210 with BS=140: 140 + 70 -> BS=160? 3x70=210, BS=150: items 0+1+2=210. Use 4x60=240 with BS=180: 180 + 60 (<90) -> merges into 1 group of 240!)
    segs4 = [_make_seg("anchor", 0.05, 60) for _ in range(4)]
    for s in segs4:
        s["actor_mask"] = np.ones(60, dtype=bool)
    groups_unmerged = _build_microbatch_groups(
        segs4, mask_key="actor_mask", batch_segments=1, tbptt_chunk=0,
        effective_batch_samples=180, rng=np.random.default_rng(42), merge_small_tail_group=False,
    )
    groups_merged = _build_microbatch_groups(
        segs4, mask_key="actor_mask", batch_segments=1, tbptt_chunk=0,
        effective_batch_samples=180, rng=np.random.default_rng(42), merge_small_tail_group=True,
    )
    assert len(groups_unmerged) == 2
    assert len(groups_merged) == 1
    assert sum(item[4] for item in groups_merged[0]) == 240


def test_pfsp_bayesian_shrinkage_nemesis_prune_and_variance_mix():
    pool = OpponentPool(max_entries=5, ema_decay=0.95, uniform_mix=0.10)
    pool.add(OpponentEntry(0, "anc.safetensors", 0, role="anchor", origin="seed", ema_score=0.80))
    for i, sc in enumerate([0.75, 0.32, 0.70, 0.68, 0.65, 0.60], start=1):
        pool.add(
            OpponentEntry(
                i, f"h{i}.safetensors", i * 10, games=100, role="historical", origin="run",
                ema_score=sc, last_learner_version=70, admitted_update=i * 10,
            )
        )
    # 1 single lucky win on a specific deck pair against tough opponent #2 (global ema=0.32)
    pool.record(2, 1.0, own_deck="dA", enemy_deck="dB", learner_version=70)
    shrunk = pool.score_for(next(e for e in pool.entries if e.policy_id == 2), "dA", "dB", 70)
    # Must stay close to ~0.35, NOT jump to >0.50!
    assert shrunk < 0.40

    # Prune to max_entries=5: must protect anchor (0), recent entries, AND nemesis #2 (lowest score)!
    pool.prune(learner_version=70)
    kept_ids = {e.policy_id for e in pool.entries}
    assert 0 in kept_ids and 2 in kept_ids

    hist = [e for e in pool.entries if e.role == "historical"]
    p_mix = pfsp_probabilities(pool, hist, "dA", "dB", 70, exponent=2.5, variance_mix=0.4)
    assert np.isclose(p_mix.sum(), 1.0) and (p_mix > 0).all()
    rm = RoleMixture(current=0.25, historical=0.50, anchor=0.25, pfsp_variance_mix=0.35)
    assert rm.pfsp_variance_mix == 0.35


def test_layered_lr_adaptive_controller_and_optimizer_group_migration():
    class DummyActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frame = torch.nn.Linear(4, 4)
            self.slot_actor = torch.nn.Linear(4, 2)
            self.learned_placement = torch.nn.Linear(4, 2)

    actor = DummyActor()
    opt_1g = torch.optim.AdamW(actor.parameters(), lr=1.0e-6)
    x = torch.randn(2, 4)
    (actor.slot_actor(actor.frame(x)).sum() + actor.learned_placement(x).sum()).backward()
    opt_1g.step()
    saved_1g = opt_1g.state_dict()

    # Migrate 1-group saved state into 2-group layered LR optimizer (trunk 1x, head 2.5x)
    groups = _build_actor_param_groups(actor, base_lr=1.0e-6, head_lr_scale=2.5)
    opt_2g = torch.optim.AdamW(groups, lr=1.0e-6, betas=(0.9, 0.99))
    restore_actor_optimizer(opt_2g, saved_1g, actor)
    override_resume_rates(opt_2g, opt_2g, actor_lr=1.2e-6, critic_lr=None)

    assert np.isclose(opt_2g.param_groups[0]["lr"], 1.2e-6)
    assert np.isclose(opt_2g.param_groups[1]["lr"], 3.0e-6)
    assert opt_2g.param_groups[0]["betas"] == (0.9, 0.99)

    ctrl = AdaptiveActorLearningRate(AdaptiveActorLRConfig(min_lr=5e-7, max_lr=2e-6, min_groups=1, min_samples=10))
    ctrl.begin_update(opt_2g)
    ctrl.observe(card_kl=0.03, tile_kl=0.01, target_card_kl=0.015, target_tile_kl=0.025, samples=100, rejected=True)
    ev = ctrl.finish_update(opt_2g, actor_enabled=True, committed_steps=0, overflow_steps=1)
    assert ev["reason"] == "kl_rejected"
    assert np.isclose(opt_2g.param_groups[1]["lr"] / opt_2g.param_groups[0]["lr"], 2.5)


def test_reconcile_ability_confirms_on_hero_death_or_transform():
    pend = PendingAbility(
        match_id="m1", slot=0, deck_idx=2, unit_eid=101, charges=1, cooldown_ms=0, sent_at=10.0
    )
    # Case 1: Hero died right after casting -> disappears from abilities list -> immediately confirmed!
    assert reconcile_ability(pend, match_id="m1", abilities=[], now=10.4, hold_on_late=True) == "confirmed"

    # Case 2: Hero transformed to new unit_eid -> immediately confirmed!
    class _Abil:
        slot = 0
        deck_idx = 2
        unit_eid = 202
        charges = 1
        cooldown_ms = 0
        state = 2

    assert reconcile_ability(pend, match_id="m1", abilities=[_Abil()], now=10.4, hold_on_late=True) == "confirmed"
