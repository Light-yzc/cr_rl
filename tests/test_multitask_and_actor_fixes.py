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


def test_play_only_placement_mc_expectation_and_zero_card_grad_leak():
    """Verify play-only tile_h, ref_tile_kl, and anc_tile_kl have exact MC expectation sum_k pi(k|s) D_k(s)
    (no p^2 double-weighting by slot_mass) and zero spurious gradient leak into card log-probs."""
    from cr_rl.training.ppo import factorized_anchor_kl, factorized_entropy, factorized_reverse_kl

    torch.manual_seed(42)
    legal = torch.zeros(1, 2307, dtype=torch.bool)
    legal[:, 0] = True
    legal[:, 1:41] = True          # slot 0 (e.g., low-prob 8% opening Giant!)
    legal[:, 577:637] = True       # slot 1
    legal[:, 1153:1193] = True     # slot 2
    legal[:, 2305] = True

    def _make_one(c_probs_vec, seed):
        g = torch.Generator().manual_seed(seed)
        c_leg = torch.tensor([[True, True, True, True, False, True, False]])
        c_lp = torch.where(c_leg, torch.tensor([c_probs_vec]).clamp_min(1e-12).log(), torch.full((1, 7), -1e9))
        t_leg = legal[:, 1:2305].reshape(1, 4, 576)
        t_raw = torch.randn(1, 4, 576, generator=g)
        t_lp = torch.log_softmax(t_raw.masked_fill(~t_leg, -1e9), dim=-1).masked_fill(~t_leg, -1e9)
        joint = torch.cat((c_lp[:, :1], (c_lp[:, 1:5, None] + t_lp).flatten(-2), c_lp[:, 5:7]), dim=-1).masked_fill(~legal, -1e9)
        return c_lp, c_leg, t_lp, t_leg, joint

    # Slot 0 has only 8% probability (like opening Giant), WAIT has 55%!
    nc, c_leg, nt, t_leg, nj = _make_one([0.55, 0.08, 0.20, 0.12, 0.0, 0.05, 0.0], 11)
    rc, _, rt, _, rj = _make_one([0.55, 0.08, 0.20, 0.12, 0.0, 0.05, 0.0], 22)
    ac, _, at, _, aj = _make_one([0.60, 0.04, 0.22, 0.10, 0.0, 0.04, 0.0], 33)

    # Exact dense chain-rule targets: sum_k pi(k|s) * D_k(s)
    _, dense_th = factorized_entropy(nj)
    _, dense_rtk = factorized_reverse_kl(nj, rj)
    _, dense_atk = factorized_anchor_kl(nj, aj, card_forward_weight=0.0)

    # Analytical expectation over all 2307 actions sampled from `nj.exp()`
    N = 20000
    probs = torch.where(legal[0], nj[0].exp(), torch.zeros(2307))
    probs = probs / probs.sum()
    acts = torch.multinomial(probs, N, replacement=True)

    nc_N = nc.expand(N, -1)
    c_leg_N = c_leg.expand(N, -1)
    rc_N = rc.expand(N, -1)
    ac_N = ac.expand(N, -1)
    p_idx = torch.nonzero((acts >= 1) & (acts < 2305), as_tuple=False).squeeze(-1)
    p_slots = torch.div(acts[p_idx] - 1, 576, rounding_mode="floor")

    fm_cmp = factorized_metrics_compact(
        nc_N, c_leg_N, nt[0, p_slots], t_leg[0, p_slots], acts,
        ref_compact=(rc_N, rt[0, p_slots]),
        anchor_compact=(ac_N, at[0, p_slots]),
        anchor_card_forward_weight=0.0,
    )
    fm_sp = factorized_metrics_single_pass(
        nj.expand(N, -1), rj.expand(N, -1), aj.expand(N, -1),
        anchor_card_forward_weight=0.0, play_only_actions=acts,
    )
    for k in ("tile_h", "ref_tile_kl", "anc_tile_kl"):
        assert float((fm_cmp[k] - fm_sp[k]).abs().max()) < 1e-5, f"compact vs single_pass mismatch on {k}"

    assert abs(float(fm_cmp["tile_h"].mean()) - float(dense_th[0])) < 0.015
    assert abs(float(fm_cmp["ref_tile_kl"].mean()) - float(dense_rtk[0])) < 0.015
    assert abs(float(fm_cmp["anc_tile_kl"].mean()) - float(dense_atk[0])) < 0.015

    # Verify zero gradient leak from anc_tile_kl / ref_tile_kl into card log-probs
    nc_g = nc.clone().detach().requires_grad_(True)
    nt_g = nt[0, :1].clone().detach().requires_grad_(True)
    act_1 = torch.tensor([5], dtype=torch.long)  # slot 0 tile 4 played
    fm_g = factorized_metrics_compact(
        nc_g, c_leg, nt_g, t_leg[0, :1], act_1,
        ref_compact=(rc, rt[0, :1]),
        anchor_compact=(ac, at[0, :1]),
    )
    (fm_g["anc_tile_kl"].sum() + fm_g["ref_tile_kl"].sum() + fm_g["tile_h"].sum()).backward()
    assert nc_g.grad is None or float(nc_g.grad.abs().max()) == 0.0
    assert nt_g.grad is not None and float(nt_g.grad.abs().max()) > 0.0


def test_restore_actor_optimizer_three_group_td_vs_bridge_exact_moments():
    """Verify restore_actor_optimizer preserves exact AdamW exp_avg/exp_avg_sq across [1.5, 1.5, 2.0] 3-group checkpoints."""
    import copy
    from cr_rl.models.policy import ModelConfig
    from cr_rl.models.state_policy import StateActorCritic, StateTemporalConfig
    from cr_rl.training.state_selfplay import _build_actor_param_groups, restore_actor_optimizer

    cfg = ModelConfig(vocab_size=64, entity_dim=32, temporal_dim=64, temporal_layers=2, temporal_heads=4, entity_layers=1, entity_heads=4)
    tcfg = StateTemporalConfig(width=64, heads=4, kv_heads=2, head_dim=16, pattern=("kda", "gqa"))
    actor = StateActorCritic(cfg, tcfg)

    # Build 3-group optimizer matching `--joint-bc-lr-scales` ([1.5, 1.5, 2.0]: trunk, head+bridge, tactical_direct)
    opt_src = torch.optim.AdamW(
        _build_actor_param_groups(actor, 2.5e-6, head_lr_scale=1.5, bridge_lr_scale=1.5, tactical_direct_lr_scale=2.0),
        lr=2.5e-6,
    )
    # Seed unique deterministic moments on every parameter so any swap is caught immediately!
    expected_moments = {}
    for idx, (name, p) in enumerate(actor.named_parameters()):
        p.grad = torch.full_like(p, float(idx + 1) * 1e-3)
    opt_src.step()
    for name, p in actor.named_parameters():
        st = opt_src.state[p]
        expected_moments[name] = (st["exp_avg"].clone(), st["exp_avg_sq"].clone())
    saved_state = copy.deepcopy(opt_src.state_dict())
    assert len(saved_state["param_groups"]) == 3

    for h_s, b_s, td_s, expected_ng in (
        (1.5, 1.5, 2.0, 3),  # exact same 3-group resume (Stage 1)
        (1.0, 1.5, 2.0, 4),  # 3-group -> 4-group migration (head lowered to 1.0, bridge=1.5, td=2.0)
        (1.0, 1.0, 1.5, 3),  # 3-group -> 3-group lowered head+bridge
        (1.0, 1.0, 1.0, 1),  # 3-group -> 1-group migration
    ):
        actor_dst = copy.deepcopy(actor)
        opt_dst = torch.optim.AdamW(
            _build_actor_param_groups(actor_dst, 2.5e-6, head_lr_scale=h_s, bridge_lr_scale=b_s, tactical_direct_lr_scale=td_s),
            lr=2.5e-6,
        )
        assert len(opt_dst.param_groups) == expected_ng
        restore_actor_optimizer(opt_dst, copy.deepcopy(saved_state), actor_dst)
        for name, p in actor_dst.named_parameters():
            exp_m, exp_v = expected_moments[name]
            got_m = opt_dst.state[p]["exp_avg"]
            got_v = opt_dst.state[p]["exp_avg_sq"]
            assert torch.allclose(got_m, exp_m), f"exp_avg mismatch on {name} for scales={(h_s, b_s, td_s)}"
            assert torch.allclose(got_v, exp_v), f"exp_avg_sq mismatch on {name} for scales={(h_s, b_s, td_s)}"


def test_replay_starts_seat1_hand_order_atomic_reload_and_live_separation(tmp_path):
    """Verify hand_order1 uses seat 1's opening deal, maybe_reload preserves old pool on failure, and live_prob=0 never draws live."""
    import json
    from cr_rl.training.replay_starts import ReplayStartPool

    header = {
        "deck": list(range(0, 8)),
        "deck_slot": list(range(8, 16)),
        "hand_card": list(range(16, 20)),
        "queue": list(range(20, 24)),
    }
    vocab = [f"Card{i}" for i in range(16)]
    T = 80
    shards = []
    replays = []
    for idx, cohort in enumerate(("sparky", "live_loss")):
        obs = np.zeros((2 * T, 24), dtype=np.int32)
        acts = np.zeros(2 * T, dtype=np.int32)
        ticks = np.repeat(np.arange(T, dtype=np.int32) * 8, 2)
        seats = np.tile(np.array([0, 1], dtype=np.int32), T)
        # Seat 0 deck 0..7 with order (3,1,0,2,7,5,4,6); Seat 1 deck 8..15 with order (7,6,5,4,3,2,1,0)
        order0 = [3, 1, 0, 2, 7, 5, 4, 6]
        order1 = [7, 6, 5, 4, 3, 2, 1, 0]
        obs[0::2, 0:8] = np.arange(0, 8)
        obs[0::2, 16:24] = np.array([order0[k] for k in range(8)])
        obs[1::2, 0:8] = np.arange(8, 16)
        obs[1::2, 16:24] = np.array([8 + order1[k] for k in range(8)])
        acts[20] = 10
        acts[21] = 12
        rel = f"shard_{idx}.npz"
        np.savez(tmp_path / rel, observations=obs, actions=acts, ticks=ticks, seats=seats)
        shards.append({"path": rel, "replay_offset": idx})
        replays.append({"canonical_game_signature": f"sig_{idx}", "cohort": cohort})

    (tmp_path / "meta.json").write_text(
        json.dumps({"decision_ticks": 8, "schema": {"header": header}, "vocabulary": {"names": vocab}, "replays": replays}),
        encoding="utf-8",
    )
    (tmp_path / "dataset.manifest.json").write_text(
        json.dumps({"snapshot_id": "unit", "metadata": "meta.json", "shards": shards}),
        encoding="utf-8",
    )

    pool = ReplayStartPool(tmp_path, live_prob=0.0, train_only=False)
    assert pool.size == 2
    assert pool.episodes[0].hand_order0 == (3, 1, 0, 2, 7, 5, 4, 6)
    assert pool.episodes[0].hand_order1 == (7, 6, 5, 4, 3, 2, 1, 0)

    # Even without a `general` cohort, `live_prob=0.0` must NEVER sample `live_loss` via fallback!
    rng = np.random.default_rng(123)
    sampled_cohorts = {pool.sample(rng).cohort for _ in range(200)}
    assert sampled_cohorts == {"sparky"}

    # Corrupt manifest on disk -> maybe_reload must return False AND preserve the existing 2-episode pool!
    (tmp_path / "dataset.manifest.json").write_text("{corrupt json", encoding="utf-8")
    assert pool.maybe_reload(check_interval_sec=0.0) is False
    assert pool.size == 2
    assert pool.sample(rng).cohort == "sparky"


def test_pre_surrender_salvage_and_tactical_standoff_preservation():
    """Verify early surrenders (>=18s, >=3 plays) are truncated right after last active opponent play and salvaged,
    while mid-game 8s tactical 10-elixir standoffs followed by continued combat are NOT falsely truncated."""
    import sys
    from pathlib import Path
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from build_live_replay_starts import truncate_crforge_afk_steps

    # Case 1: Early surrender at step 85 (34s) after 5 opponent plays, followed by 75 steps of 10-elixir AFK leak
    T = 160
    obs0 = np.zeros((T, 8), dtype=np.int32)
    obs1 = np.zeros((T, 8), dtype=np.int32)
    acts0 = np.zeros(T, dtype=np.int32)
    acts1 = np.zeros(T, dtype=np.int32)
    for st in (12, 30, 48, 66, 85, 110, 135):
        acts0[st] = 10
    for st in (15, 33, 52, 70, 85):
        acts1[st] = 12
    obs1[92:, 0] = 99000  # opponent surrenders after step 85 and leaks >=9.5 elixir
    t_clean, trunc, err = truncate_crforge_afk_steps(obs0, obs1, acts0, acts1, own_seat=0, elix_idx=0)
    assert err is None
    assert trunc is True
    assert t_clean == 89  # exact `last_opp (85) + 4` salvage, zero post-surrender tail!

    # Case 2: Mid-game 8s (20-step) 9.8-elixir tactical standoff at steps 55..75, then opponent plays 6 more cards!
    obs1_b = np.zeros((220, 8), dtype=np.int32)
    obs0_b = np.zeros((220, 8), dtype=np.int32)
    a0_b = np.zeros(220, dtype=np.int32)
    a1_b = np.zeros(220, dtype=np.int32)
    for st in (14, 32, 80, 105, 130, 155, 180, 205):
        a0_b[st] = 10
        a1_b[st] = 12
    obs1_b[55:75, 0] = 98000  # 20 steps (8.0s) waiting at full elixir before dropping heavy tank at step 80
    t_clean_b, trunc_b, err_b = truncate_crforge_afk_steps(obs0_b, obs1_b, a0_b, a1_b, own_seat=0, elix_idx=0)
    assert err_b is None
    assert trunc_b is False
    assert t_clean_b == 220
