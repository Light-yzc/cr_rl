"""Unit & CUDA numerical parity tests for PRO 6000 Blackwell Turbo kernels (`v8.3`)."""
from __future__ import annotations

import os
import pytest
import torch

os.environ["CRRL_ALLOW_TF32"] = "0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kda_triton_v2_and_inv_tril32_parity():
    from cr_rl.models.kda_triton import TRITON_AVAILABLE, _KDAChunkStateFn, triton_inv_unit_lower_tri, triton_kda_chunk_state
    from cr_rl.models.state_temporal import _inv_unit_lower_tri

    if not TRITON_AVAILABLE:
        pytest.skip("Triton unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    torch.manual_seed(0)

    # 1) triton_inv_unit_lower_tri vs _inv_unit_lower_tri (Fwd + Bwd on strictly lower-triangular domain)
    base = torch.randn(2, 4, 3, 32, 32, device=dev, dtype=torch.float32) * 0.08
    l_ref = base.clone().requires_grad_(True)
    l_tri = base.clone().requires_grad_(True)
    g = torch.randn_like(base)

    inv_ref = _inv_unit_lower_tri(l_ref.tril(diagonal=-1))
    inv_tri = triton_inv_unit_lower_tri(l_tri.tril(diagonal=-1))
    assert float((inv_ref.detach() - inv_tri.detach()).abs().max()) < 1e-5
    (inv_ref * g).sum().backward()
    (inv_tri * g).sum().backward()
    assert float((l_ref.grad - l_tri.grad).abs().max()) < 1e-5

    # 2) triton_kda_chunk_state v2 (BLOCK_V=16) vs v1 (Fwd + Bwd)
    B, H, N, L, K, V = 2, 4, 6, 32, 64, 64
    U = torch.randn(B, H, N, L, V, device=dev, dtype=torch.float32) * 0.2
    P = torch.randn(B, H, N, L, K, device=dev, dtype=torch.float32) * 0.1
    DKt = torch.randn(B, H, N, K, L, device=dev, dtype=torch.float32) * 0.1
    FD = torch.rand(B, H, N, K, device=dev, dtype=torch.float32) * 0.5 + 0.4
    S0 = torch.randn(B, H, K, V, device=dev, dtype=torch.float32) * 0.2

    t_v1 = [x.clone().requires_grad_(True) for x in (U, P, DKt, FD, S0)]
    t_v2 = [x.clone().requires_grad_(True) for x in (U, P, DKt, FD, S0)]
    s1, w1, sf1 = _KDAChunkStateFn.apply(*t_v1, False)
    s2, w2, sf2 = triton_kda_chunk_state(*t_v2, block_v=16)
    assert float((s1 - s2).abs().max()) < 1e-5
    assert float((w1 - w2).abs().max()) < 1e-5
    assert float((sf1 - sf2).abs().max()) < 1e-5

    gs, gw, gsf = torch.randn_like(s1), torch.randn_like(w1), torch.randn_like(sf1)
    ((s1 * gs).sum() + (w1 * gw).sum() + (sf1 * gsf).sum()).backward()
    ((s2 * gs).sum() + (w2 * gw).sum() + (sf2 * gsf).sum()).backward()
    for a, b in zip(t_v1, t_v2):
        assert float((a.grad - b.grad).abs().max()) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factorized_metrics_single_pass_parity():
    from cr_rl.training.ppo import (
        factorized_anchor_kl,
        factorized_entropy,
        factorized_metrics_single_pass,
        factorized_reverse_kl,
    )

    dev = torch.device("cuda")
    torch.manual_seed(1)
    N = 32
    legal = torch.zeros(N, 2307, dtype=torch.bool, device=dev)
    legal[:, 0] = True
    legal[:, 1:120] = True
    legal[:, 577:700] = True
    legal[:, 2305] = True

    def make_lp():
        logits = torch.randn(N, 2307, device=dev)
        return torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)

    new_lp = make_lp().requires_grad_(True)
    ref_lp = make_lp()
    anc_lp = make_lp()

    ch_ref, th_ref = factorized_entropy(new_lp)
    rck_ref, rtk_ref = factorized_reverse_kl(new_lp, ref_lp)
    ack_ref, atk_ref = factorized_anchor_kl(new_lp, anc_lp, card_forward_weight=0.0)

    fm = factorized_metrics_single_pass(
        new_lp, ref_lp, anc_lp, anchor_card_forward_weight=0.0, detach_entropy=False
    )
    assert float((fm["card_h"] - ch_ref).abs().max()) < 1e-5
    assert float((fm["tile_h"] - th_ref).abs().max()) < 1e-5
    assert float((fm["ref_card_kl"] - rck_ref).abs().max()) < 1e-5
    assert float((fm["ref_tile_kl"] - rtk_ref).abs().max()) < 1e-5
    assert float((fm["anc_card_kl"] - ack_ref).abs().max()) < 1e-5
    assert float((fm["anc_tile_kl"] - atk_ref).abs().max()) < 1e-5

    # Also test play_only_actions path: non-play rows have 0 tile_kl, play rows match chosen slot!
    actions = torch.zeros(N, dtype=torch.long, device=dev)
    actions[:8] = 1 + torch.arange(8, device=dev)  # slot 0 plays
    fm_po = factorized_metrics_single_pass(
        new_lp, ref_lp, anc_lp, anchor_card_forward_weight=0.0, play_only_actions=actions
    )
    assert float((fm_po["ref_card_kl"] - rck_ref).abs().max()) < 1e-5
    assert float(fm_po["ref_tile_kl"][8:].abs().max()) == 0.0
    assert float(fm_po["anc_tile_kl"][8:].abs().max()) == 0.0
    assert (fm_po["ref_tile_kl"][:8] >= -1e-6).all()


def test_factorized_metrics_compact_parity():
    from cr_rl.training.ppo import factorized_metrics_compact, factorized_metrics_single_pass

    torch.manual_seed(7)
    N = 24
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    legal = torch.zeros(N, 2307, dtype=torch.bool, device=device)
    legal[:, 0] = True
    legal[:, 1:60] = True
    legal[:, 577:620] = True
    legal[:, 2305:2307] = True

    def make_dist(seed):
        g = torch.Generator(device=device).manual_seed(seed)
        c_log = torch.randn(N, 7, device=device, generator=g)
        t_log = torch.randn(N, 4, 576, device=device, generator=g)
        t_leg = legal[:, 1:2305].reshape(N, 4, 576)
        c_leg = torch.cat((legal[:, :1], t_leg.any(-1), legal[:, 2305:2307]), -1)
        c_lp = torch.log_softmax(c_log.masked_fill(~c_leg, -1e9), -1)
        t_lp = torch.log_softmax(t_log.masked_fill(~t_leg, -1e9), -1).masked_fill(~t_leg, -1e9)
        joint = torch.cat((c_lp[:, :1], (c_lp[:, 1:5, None] + t_lp).flatten(-2), c_lp[:, 5:7]), -1).masked_fill(~legal, -1e9)
        return c_lp, c_leg, t_lp, t_leg, joint

    nc, c_leg, nt, t_leg, nj = make_dist(1)
    rc, _, rt, _, rj = make_dist(2)
    ac, _, at, _, aj = make_dist(3)

    actions = torch.zeros(N, dtype=torch.long, device=device)
    actions[:6] = 1 + torch.arange(6, device=device)
    actions[6:10] = 577 + torch.arange(4, device=device)
    actions[10:12] = 2305
    p_idx = torch.nonzero((actions >= 1) & (actions < 2305), as_tuple=False).squeeze(-1)
    p_slots = (actions[p_idx] - 1) // 576

    fm_full = factorized_metrics_single_pass(nj, rj, aj, anchor_card_forward_weight=0.0, play_only_actions=actions)
    fm_cmp = factorized_metrics_compact(
        nc, c_leg, nt[p_idx, p_slots], t_leg[p_idx, p_slots], actions,
        (rc, rt[p_idx, p_slots]), (ac, at[p_idx, p_slots]),
        anchor_card_forward_weight=0.0,
    )
    assert float((fm_cmp["new_chosen_lp"] - nj.gather(-1, actions[:, None]).squeeze(-1)).abs().max()) < 1e-5
    for k in ("card_h", "tile_h", "ref_card_kl", "ref_tile_kl", "anc_card_kl", "anc_tile_kl"):
        assert float((fm_cmp[k] - fm_full[k]).abs().max()) < 1e-5, f"mismatch on {k}"
