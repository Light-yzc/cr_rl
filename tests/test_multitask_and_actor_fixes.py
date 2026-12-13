"""Unit tests for Multi-Task 8s Aux Targets, Decomposed Rewards, Unclipped Metrics, and Actor Anti-Collapse Fixes."""
from __future__ import annotations

import numpy as np
import torch

from cr_rl.eval.critic_benchmark_metrics import eval_cfq_metrics, eval_value_metrics
from cr_rl.models.critic_multitask import (
    MultiHeadDecomposedValueHead,
    MultiTask8sAuxHead,
    mask_static_deck_ids_in_tensors,
)
from cr_rl.models.policy import ActorCritic
from cr_rl.training.ppo import factorized_metrics_compact, factorized_metrics_single_pass


def test_detach_reserved_in_wait_zero_forward_diff_and_zero_grad_leak():
    torch.manual_seed(0)
    B = 8
    legal = torch.zeros(B, 2307, dtype=torch.bool)
    legal[:, 0] = True  # WAIT legal
    # Slot 0 & 1 affordable (have legal tiles), Slot 2 & 3 unaffordable (no legal tiles, but present in hand!)
    legal[:, 1 + 0 * 576 : 1 + 0 * 576 + 10] = True
    legal[:, 1 + 1 * 576 : 1 + 1 * 576 + 10] = True
    hand_present = torch.ones(B, 4, dtype=torch.bool)

    c0 = torch.randn(B, 7, requires_grad=True)
    t0 = torch.randn(B, 4, 576, requires_grad=True)
    lp_base = ActorCritic._joint_log_probs(c0, t0, legal, hand_present_mask=hand_present, detach_reserved=False)

    c1 = c0.detach().clone().requires_grad_(True)
    t1 = t0.detach().clone().requires_grad_(True)
    lp_fix = ActorCritic._joint_log_probs(c1, t1, legal, hand_present_mask=hand_present, detach_reserved=True)

    # 1. Forward probabilities MUST be bit-for-bit identical!
    assert torch.allclose(lp_base, lp_fix, atol=0.0, rtol=0.0)

    # 2. Backward on WAIT action (`index 0`): baseline leaks positive grad into unaffordable slots 2 & 3!
    lp_base[:, 0].sum().backward()
    lp_fix[:, 0].sum().backward()
    assert float(c0.grad[:, 3:5].min().item()) > 0.0, "Baseline reserve_to_wait must show positive grad leak on unaffordable slots"
    assert float(c1.grad[:, 3:5].abs().max().item()) == 0.0, "detach_reserved=True must produce exact 0.0 grad on unaffordable slots"
    # Affordable slots (1, 2) and WAIT (0) retain non-zero exact policy gradient
    assert float(c1.grad[:, 0].min().item()) > 0.0
    assert float(c1.grad[:, 1:3].max().item()) < 0.0


def test_anc_cond_play_kl_deattenuated_under_99pct_wait():
    # Even when P(WAIT) = 0.99, conditional slot KL between [0.9, 0.1] and [0.5, 0.5] must stay O(0.36), NOT 0.0036!
    B = 4
    card_legal = torch.tensor([[True, True, True, False, False, False, False]] * B, dtype=torch.bool)
    # New policy: P(WAIT)=0.99, P(slot0)=0.009, P(slot1)=0.001 -> P(slot0|PLAY)=0.9, P(slot1|PLAY)=0.1
    p_new = torch.tensor([[0.99, 0.009, 0.001, 0.0, 0.0, 0.0, 0.0]] * B)
    # Anchor policy: P(WAIT)=0.99, P(slot0)=0.005, P(slot1)=0.005 -> P(slot0|PLAY)=0.5, P(slot1|PLAY)=0.5
    p_anc = torch.tensor([[0.99, 0.005, 0.005, 0.0, 0.0, 0.0, 0.0]] * B)
    lp_new = torch.where(card_legal, p_new.clamp_min(1e-12).log(), torch.full_like(p_new, -1e9))
    lp_anc = torch.where(card_legal, p_anc.clamp_min(1e-12).log(), torch.full_like(p_anc, -1e9))

    actions = torch.zeros(B, dtype=torch.long)  # All WAIT frames
    out = factorized_metrics_compact(
        lp_new, card_legal, torch.zeros(0, 576), torch.zeros(0, 576, dtype=torch.bool),
        actions, anchor_compact=(lp_anc, torch.zeros(0, 576)), anchor_card_forward_weight=0.0,
    )
    expected_cond_kl = 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5)
    assert float(out["anc_card_kl"].mean().item()) < 0.01  # Washed out 100x by WAIT!
    assert abs(float(out["anc_cond_play_kl"].mean().item()) - expected_cond_kl) < 1e-4

    # Also verify single_pass matches compact identically!
    full_new = torch.full((B, 2307), -1e9)
    full_anc = torch.full((B, 2307), -1e9)
    full_new[:, 0] = lp_new[:, 0]
    full_anc[:, 0] = lp_anc[:, 0]
    full_new[:, 1] = lp_new[:, 1]
    full_anc[:, 1] = lp_anc[:, 1]
    full_new[:, 1 + 576] = lp_new[:, 2]
    full_anc[:, 1 + 576] = lp_anc[:, 2]
    out_sp = factorized_metrics_single_pass(full_new, anc_log_probs=full_anc, anchor_card_forward_weight=0.0)
    assert abs(float(out_sp["anc_cond_play_kl"].mean().item()) - expected_cond_kl) < 1e-4


def test_eval_value_metrics_unclipped_ev_star_and_train_guard():
    rng = np.random.default_rng(7)
    yt = rng.normal(0.0, 0.5, size=128)
    wv = np.full(128, 0.64)  # rem_noise = 0.64 / 32 = 0.02
    # Memorized prediction with err_var < rem_noise -> unclipped EV* > 1.0 if computed on independent eval,
    # and MUST be None when is_independent_eval=False!
    yp_mem = yt + rng.normal(0.0, 0.05, size=128)
    tr_res = eval_value_metrics(yp_mem, yt, wv, k_ro=32, is_independent_eval=False, n_boot=0)
    assert tr_res["ev_star"] is None, "Denoised EV* must NEVER be reported on training set!"
    assert tr_res["ev_raw"] < 1.0

    indep_res = eval_value_metrics(yp_mem, yt, wv, k_ro=32, is_independent_eval=True, n_boot=50)
    assert indep_res["ev_star"] > 1.0, "EV* must NOT be artificially clamped to 1.0!"


def test_multitask_heads_and_deck_masking():
    B, E, De, Dt = 4, 16, 64, 128
    h = torch.ones(B, 2, 64)
    ep = torch.ones(B, 2, 24, dtype=torch.int32) * 5
    hm, epm = mask_static_deck_ids_in_tensors(h, ep, (20, 21, 22, 23, 24, 25, 26, 27))
    assert float(hm[..., 20:28].max().item()) == -1.0
    assert float(hm[..., 7:11].min().item()) == 1.0  # live hand untouched
    assert int(epm[..., 8:16].max().item()) == -1
    assert int(epm[..., 3:7].min().item()) == 5      # enemy hand untouched

    aux = MultiTask8sAuxHead(De, Dt, hidden_dim=64)
    preds = aux(torch.randn(B, Dt), torch.randn(B, E, De))
    losses = aux.compute_aux_losses(
        preds,
        aux_valid=torch.ones(B, dtype=torch.bool),
        unit_mask=torch.ones(B, E, dtype=torch.bool),
        unit_alive_8s=torch.randint(0, 2, (B, E)).float(),
        unit_hp_8s=torch.rand(B, E),
        tower_dmg_8s=torch.rand(B, 6) * 0.2,
        elixir_trade_8s=torch.randn(B, 4) * 0.3,
    )
    assert all(torch.isfinite(v) for v in losses.values())

    mh = MultiHeadDecomposedValueHead(Dt, scoreboard_dim=73, hidden_dim=64)
    out = mh(torch.randn(B, Dt), torch.randn(B, 73))
    assert set(out.keys()) == {"win", "tower", "combat", "elixir"}
    assert all(v.shape == (B,) for v in out.values())
