from __future__ import annotations

import math

import torch


def factorized_entropy(log_probs):
    """Card entropy and conditional tile entropy without a play-mass bias.

    Both conditional mixture weights are detached while preserving the exact
    joint entropy sum `card_entropy + tile_entropy`:
    - Conditional card-choice entropy H(card | PLAY) is weighted by
      p(PLAY).detach() so having 4 legal cards vs 1 WAIT slot does not bias
      p(WAIT) down toward 20%.
    - Conditional tile entropy H(tile | slot) is weighted by p(slot).detach()
      so spreading placements does not directly reward playing.
    """
    if log_probs.shape[-1] != 2307:
        raise ValueError("Factorized entropy requires the 2307-action codec")
    joint = torch.log_softmax(log_probs.float(), dim=-1)
    tiles = joint[..., 1:2305].reshape(*joint.shape[:-1], 4, 576)
    slot_legal = (tiles > -1e5).any(dim=-1, keepdim=True)
    safe_tiles_for_lse = torch.where(slot_legal, tiles, torch.zeros_like(tiles))
    slot = torch.where(
        slot_legal.squeeze(-1),
        safe_tiles_for_lse.logsumexp(-1),
        torch.full_like(joint[..., 1:5], float("-inf")),
    )

    wait_lp = joint[..., :1]
    play_lps = torch.cat((slot, joint[..., 2305:2307]), -1)
    play_any = (play_lps > -1e5).any(dim=-1, keepdim=True)
    safe_play_lps = torch.where(play_any, play_lps, torch.zeros_like(play_lps))
    play_lp = torch.where(
        play_any,
        safe_play_lps.logsumexp(-1, keepdim=True),
        torch.full_like(wait_lp, float("-inf")),
    )
    binary = torch.cat((wait_lp, play_lp), -1)
    binary_valid = binary > -1e5
    safe_binary = torch.where(binary_valid, binary, torch.zeros_like(binary))
    binary_p = torch.where(binary_valid, safe_binary.exp(), torch.zeros_like(safe_binary))
    wait_entropy = -(binary_p * safe_binary).sum(-1)

    play_p = torch.where(play_any.squeeze(-1), safe_play_lps.logsumexp(-1).exp(), torch.zeros_like(wait_entropy))
    safe_play_lp = torch.where(play_lp > -1e5, play_lp, torch.zeros_like(play_lp))
    play_valid = play_lps > -1e5
    cond_play_lp = torch.where(play_valid, play_lps - safe_play_lp, torch.zeros_like(play_lps))
    cond_play_p = torch.where(play_valid, cond_play_lp.exp(), torch.zeros_like(play_lps))
    cond_play_entropy = -(cond_play_p * cond_play_lp).sum(-1)
    card_entropy = wait_entropy + play_p.detach() * cond_play_entropy

    slot_valid = slot > -1e5
    safe_slot = torch.where(slot_valid, slot, torch.zeros_like(slot))
    tile_valid = tiles > -1e5
    conditional = torch.where(tile_valid, tiles - safe_slot[..., None], torch.zeros_like(tiles))
    cond_tile_p = torch.where(tile_valid, conditional.exp(), torch.zeros_like(tiles))
    tile_entropy = -(cond_tile_p * conditional).sum(-1)
    slot_p = torch.where(slot_valid, safe_slot.exp(), torch.zeros_like(safe_slot))
    return card_entropy, (slot_p.detach() * tile_entropy).sum(-1)


def factorized_reverse_kl(new_log_probs, reference_log_probs):
    """Per-state reverse KL split by WAIT/card/ability and conditional tile.

    Placement KL is weighted by the new policy's card probability, as required
    by the chain rule. Cardinality alone does not determine either component.
    """
    if new_log_probs.shape != reference_log_probs.shape or new_log_probs.shape[-1] != 2307:
        raise ValueError("Factorized KL requires matching 2307-action distributions")
    new = torch.log_softmax(new_log_probs.float(), dim=-1)
    reference = torch.log_softmax(reference_log_probs.float(), dim=-1)

    def card_logp(joint):
        tiles_j = joint[..., 1:2305].reshape(*joint.shape[:-1], 4, 576)
        slot_legal = (tiles_j > -1e5).any(dim=-1, keepdim=True)
        # Prevent all-(-inf) logsumexp backward from producing (-inf) - (-inf) = NaN
        safe_tiles_j = torch.where(slot_legal, tiles_j, torch.zeros_like(tiles_j))
        slot_lp = torch.where(
            slot_legal.squeeze(-1),
            safe_tiles_j.logsumexp(-1),
            torch.full_like(joint[..., 1:5], float("-inf")),
        )
        return torch.cat((joint[..., :1], slot_lp, joint[..., 2305:2307]), dim=-1)

    card, reference_card = card_logp(new), card_logp(reference)
    valid_card = (card > -1e5) & (reference_card > -1e5)
    safe_card = torch.where(valid_card, card, torch.zeros_like(card))
    safe_ref_card = torch.where(valid_card, reference_card, torch.zeros_like(reference_card))
    card_p = torch.where(valid_card, safe_card.exp(), torch.zeros_like(safe_card))
    card_kl = (card_p * (safe_card - safe_ref_card)).sum(-1)

    tiles = new[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    reference_tiles = reference[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    valid_tile = (tiles > -1e5) & (reference_tiles > -1e5)
    safe_tiles = torch.where(valid_tile, tiles, torch.zeros_like(tiles))
    safe_ref_tiles = torch.where(valid_tile, reference_tiles, torch.zeros_like(reference_tiles))
    safe_slot = safe_card[..., 1:5, None]
    safe_ref_slot = safe_ref_card[..., 1:5, None]
    tile_p = torch.where(valid_tile, safe_tiles.exp(), torch.zeros_like(safe_tiles))
    tile_kl = (tile_p * (safe_tiles - safe_slot - safe_ref_tiles + safe_ref_slot)).sum((-1, -2))
    return card_kl, tile_kl


def factorized_anchor_kl(new_log_probs, anchor_log_probs, *, card_forward_weight: float = 0.5):
    """Factorized KL to a magnet/BC anchor: configurable Rev/Fwd on 7-way card/WAIT, Reverse on 576 tiles.

    - When `card_forward_weight == 0.0` (NashPG / MMD / R-NaD default for v8), both heads use
      100% Pure Reverse KL `KL(pi || anchor)`: blocks OOD garbage plays while allowing PPO to
      cleanly prune suboptimal human tail errors (`pi(a) -> 0`) without Forward-KL cross-entropy pull.
    - Conditional 576-tile head always uses 100% Reverse KL.
    """
    if new_log_probs.shape != anchor_log_probs.shape or new_log_probs.shape[-1] != 2307:
        raise ValueError("Factorized anchor KL requires matching 2307-action distributions")
    new = torch.log_softmax(new_log_probs.float(), dim=-1)
    anchor = torch.log_softmax(anchor_log_probs.float(), dim=-1)

    def card_logp(joint):
        tiles_j = joint[..., 1:2305].reshape(*joint.shape[:-1], 4, 576)
        slot_legal = (tiles_j > -1e5).any(dim=-1, keepdim=True)
        # Prevent all-(-inf) logsumexp backward from producing (-inf) - (-inf) = NaN
        safe_tiles_j = torch.where(slot_legal, tiles_j, torch.zeros_like(tiles_j))
        slot_lp = torch.where(
            slot_legal.squeeze(-1),
            safe_tiles_j.logsumexp(-1),
            torch.full_like(joint[..., 1:5], float("-inf")),
        )
        return torch.cat((joint[..., :1], slot_lp, joint[..., 2305:2307]), dim=-1)

    card, anc_card = card_logp(new), card_logp(anchor)
    valid_card = (card > -1e5) & (anc_card > -1e5)
    safe_card = torch.where(valid_card, card, torch.zeros_like(card))
    safe_anc = torch.where(valid_card, anc_card, torch.zeros_like(anc_card))
    card_p = torch.where(valid_card, safe_card.exp(), torch.zeros_like(safe_card))
    rev_card_kl = (card_p * (safe_card - safe_anc)).sum(-1)
    w = float(card_forward_weight)
    if w == 0.0:
        card_kl = rev_card_kl
    else:
        anc_p = torch.where(valid_card, safe_anc.exp(), torch.zeros_like(safe_anc))
        fwd_card_kl = (anc_p * (safe_anc - safe_card)).sum(-1)
        card_kl = (1.0 - w) * rev_card_kl + w * fwd_card_kl

    tiles = new[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    anc_tiles = anchor[..., 1:2305].reshape(*anchor.shape[:-1], 4, 576)
    valid_tile = (tiles > -1e5) & (anc_tiles > -1e5)
    safe_tiles = torch.where(valid_tile, tiles, torch.zeros_like(tiles))
    safe_anc_tiles = torch.where(valid_tile, anc_tiles, torch.zeros_like(anc_tiles))
    safe_slot = safe_card[..., 1:5, None]
    safe_anc_slot = safe_anc[..., 1:5, None]
    tile_p = torch.where(valid_tile, safe_tiles.exp(), torch.zeros_like(safe_tiles))
    tile_kl = (tile_p * (safe_tiles - safe_slot - safe_anc_tiles + safe_anc_slot)).sum((-1, -2))
    return card_kl, tile_kl


def stop_for_factorized_kl(optimizer, card_kl, tile_kl, target_card_kl, target_tile_kl):
    if not all(math.isfinite(x) and x > 0 for x in (target_card_kl, target_tile_kl)):
        raise ValueError("Both factorized KL limits must be finite and positive")
    if card_kl <= target_card_kl and tile_kl <= target_tile_kl:
        return False
    optimizer.zero_grad(set_to_none=True)
    return True


def _extract_card_and_norm(log_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize [N, 2307] joint log-probs ONCE and extract 7-way macro log-probs."""
    norm = torch.log_softmax(log_probs.float(), dim=-1)
    tiles = norm[..., 1:2305].reshape(*norm.shape[:-1], 4, 576)
    slot_legal = (tiles > -1e5).any(dim=-1, keepdim=True)
    safe_tiles = torch.where(slot_legal, tiles, torch.zeros_like(tiles))
    slot_lp = torch.where(
        slot_legal.squeeze(-1),
        safe_tiles.logsumexp(-1),
        torch.full_like(norm[..., 1:5], float("-inf")),
    )
    card_lp = torch.cat((norm[..., :1], slot_lp, norm[..., 2305:2307]), dim=-1)
    return norm, card_lp


def factorized_metrics_single_pass(
    new_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None = None,
    anc_log_probs: torch.Tensor | None = None,
    *,
    anchor_card_forward_weight: float = 0.0,
    detach_entropy: bool = False,
    play_only_actions: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Single-pass factorized macro logp, entropy, reference KL, and anchor KL.

    Eliminates 7x redundant `[N, 2307]` `log_softmax` + `logsumexp` passes in `state_ppo`.
    When `play_only_actions` is provided (`play_only_placement=True`), tile entropy and tile KL
    are computed strictly on the `[n_play, 576]` chosen-slot slices (0.0 exact on card & played tiles).
    """
    new_norm, new_card = _extract_card_and_norm(new_log_probs)
    ref_norm, ref_card = (
        _extract_card_and_norm(ref_log_probs) if ref_log_probs is not None else (None, None)
    )
    anc_norm, anc_card = (
        _extract_card_and_norm(anc_log_probs) if anc_log_probs is not None else (None, None)
    )

    # 1) Card entropy (exact match to factorized_entropy)
    ent_card = new_card.detach() if detach_entropy else new_card
    ent_norm = new_norm.detach() if detach_entropy else new_norm
    wait_lp = ent_card[..., :1]
    play_lps = ent_card[..., 1:7]
    play_any = (play_lps > -1e5).any(dim=-1, keepdim=True)
    safe_play_lps = torch.where(play_any, play_lps, torch.zeros_like(play_lps))
    play_lp = torch.where(
        play_any,
        safe_play_lps.logsumexp(-1, keepdim=True),
        torch.full_like(wait_lp, float("-inf")),
    )
    binary = torch.cat((wait_lp, play_lp), -1)
    binary_valid = binary > -1e5
    safe_binary = torch.where(binary_valid, binary, torch.zeros_like(binary))
    binary_p = torch.where(binary_valid, safe_binary.exp(), torch.zeros_like(safe_binary))
    wait_entropy = -(binary_p * safe_binary).sum(-1)

    play_p = torch.where(play_any.squeeze(-1), safe_play_lps.logsumexp(-1).exp(), torch.zeros_like(wait_entropy))
    safe_play_lp = torch.where(play_lp > -1e5, play_lp, torch.zeros_like(play_lp))
    play_valid = play_lps > -1e5
    cond_play_lp = torch.where(play_valid, play_lps - safe_play_lp, torch.zeros_like(play_lps))
    cond_play_p = torch.where(play_valid, cond_play_lp.exp(), torch.zeros_like(play_lps))
    card_h = wait_entropy + play_p.detach() * (-(cond_play_p * cond_play_lp).sum(-1))

    # 2) Card KLs (exact match to factorized_reverse_kl & factorized_anchor_kl)
    zero_vec = new_card.new_zeros(new_card.shape[:-1])
    if ref_card is not None:
        v_rc = (new_card > -1e5) & (ref_card > -1e5)
        sc = torch.where(v_rc, new_card, torch.zeros_like(new_card))
        sr = torch.where(v_rc, ref_card, torch.zeros_like(ref_card))
        cp = torch.where(v_rc, sc.exp(), torch.zeros_like(sc))
        ref_card_kl = (cp * (sc - sr)).sum(-1)
    else:
        ref_card_kl = zero_vec

    if anc_card is not None:
        v_ac = (new_card > -1e5) & (anc_card > -1e5)
        sc = torch.where(v_ac, new_card, torch.zeros_like(new_card))
        sa = torch.where(v_ac, anc_card, torch.zeros_like(anc_card))
        cp = torch.where(v_ac, sc.exp(), torch.zeros_like(sc))
        rev_ac = (cp * (sc - sa)).sum(-1)
        w_fwd = float(anchor_card_forward_weight)
        if w_fwd == 0.0:
            anc_card_kl = rev_ac
        else:
            ap = torch.where(v_ac, sa.exp(), torch.zeros_like(sa))
            anc_card_kl = (1.0 - w_fwd) * rev_ac + w_fwd * (ap * (sa - sc)).sum(-1)
        play_both = v_ac[..., 1:5]
        multi_play = play_both.sum(dim=-1) >= 2
        if bool(multi_play.any()):
            n_pl = torch.where(play_both, new_card[..., 1:5], torch.full_like(new_card[..., 1:5], -1e9))
            a_pl = torch.where(play_both, anc_card[..., 1:5], torch.full_like(anc_card[..., 1:5], -1e9))
            n_cond = torch.log_softmax(n_pl, dim=-1)
            a_cond = torch.log_softmax(a_pl, dim=-1)
            n_cs = torch.where(play_both, n_cond, torch.zeros_like(n_cond))
            a_cs = torch.where(play_both, a_cond, torch.zeros_like(a_cond))
            n_cp = torch.where(play_both, n_cs.exp(), torch.zeros_like(n_cs))
            anc_cond_play_kl = torch.where(multi_play, (n_cp * (n_cs - a_cs)).sum(dim=-1), zero_vec)
        else:
            anc_cond_play_kl = zero_vec
    else:
        anc_card_kl = zero_vec
        anc_cond_play_kl = zero_vec

    # 3) Tile entropy & tile KLs: play-only compact [n_play, 576] vs full [N, 4, 576]
    if play_only_actions is not None:
        play_idx = torch.nonzero((play_only_actions >= 1) & (play_only_actions < 2305), as_tuple=False).squeeze(-1)
        tile_h = new_card.new_zeros(new_card.shape[:-1])
        ref_tile_kl = new_card.new_zeros(new_card.shape[:-1])
        anc_tile_kl = new_card.new_zeros(new_card.shape[:-1])
        if play_idx.numel() > 0:
            chosen_slots = torch.div(play_only_actions[play_idx] - 1, 576, rounding_mode="floor")
            # Gather [n_play, 576] chosen slot tile slice directly
            new_t4 = new_norm[play_idx, 1:2305].reshape(-1, 4, 576)
            slot_idx_exp = chosen_slots[:, None, None].expand(-1, 1, 576)
            nt = new_t4.gather(1, slot_idx_exp).squeeze(1)
            ns = new_card[play_idx, 1:5].gather(1, chosen_slots[:, None])  # [n_play, 1]
            # Tile entropy on played slot
            ent_nt = nt.detach() if detach_entropy else nt
            ent_ns = ns.detach() if detach_entropy else ns
            tv = ent_nt > -1e5
            cond_t = torch.where(tv, ent_nt - ent_ns, torch.zeros_like(ent_nt))
            cond_tp = torch.where(tv, cond_t.exp(), torch.zeros_like(ent_nt))
            th_play = ent_ns.squeeze(1).exp().detach() * (-(cond_tp * cond_t).sum(-1))
            tile_h = tile_h.index_copy(0, play_idx, th_play)
            if ref_norm is not None:
                rt = ref_norm[play_idx, 1:2305].reshape(-1, 4, 576).gather(1, slot_idx_exp).squeeze(1)
                rs = ref_card[play_idx, 1:5].gather(1, chosen_slots[:, None])
                vt = (nt > -1e5) & (rt > -1e5)
                snt = torch.where(vt, nt, torch.zeros_like(nt))
                srt = torch.where(vt, rt, torch.zeros_like(rt))
                tp = torch.where(vt, snt.exp(), torch.zeros_like(snt))
                rtk = (tp * (snt - ns - srt + rs)).sum(-1)
                ref_tile_kl = ref_tile_kl.index_copy(0, play_idx, rtk)
            if anc_norm is not None:
                at = anc_norm[play_idx, 1:2305].reshape(-1, 4, 576).gather(1, slot_idx_exp).squeeze(1)
                as_ = anc_card[play_idx, 1:5].gather(1, chosen_slots[:, None])
                vt = (nt > -1e5) & (at > -1e5)
                snt = torch.where(vt, nt, torch.zeros_like(nt))
                sat = torch.where(vt, at, torch.zeros_like(at))
                tp = torch.where(vt, snt.exp(), torch.zeros_like(snt))
                atk = (tp * (snt - ns - sat + as_)).sum(-1)
                anc_tile_kl = anc_tile_kl.index_copy(0, play_idx, atk)
    else:
        ent_tiles = ent_norm[..., 1:2305].reshape(*ent_norm.shape[:-1], 4, 576)
        ent_slot = ent_card[..., 1:5]
        slot_valid = ent_slot > -1e5
        safe_slot = torch.where(slot_valid, ent_slot, torch.zeros_like(ent_slot))
        tile_valid = ent_tiles > -1e5
        cond = torch.where(tile_valid, ent_tiles - safe_slot[..., None], torch.zeros_like(ent_tiles))
        cond_p = torch.where(tile_valid, cond.exp(), torch.zeros_like(ent_tiles))
        slot_p = torch.where(slot_valid, safe_slot.exp(), torch.zeros_like(safe_slot))
        tile_h = (slot_p.detach() * (-(cond_p * cond).sum(-1))).sum(-1)

        tiles = new_norm[..., 1:2305].reshape(*new_norm.shape[:-1], 4, 576)
        slot_new = new_card[..., 1:5]
        safe_slot_n = torch.where(slot_new > -1e5, slot_new, torch.zeros_like(slot_new))[..., None]
        if ref_norm is not None:
            rtiles = ref_norm[..., 1:2305].reshape(*new_norm.shape[:-1], 4, 576)
            rslot = ref_card[..., 1:5]
            safe_rslot = torch.where(rslot > -1e5, rslot, torch.zeros_like(rslot))[..., None]
            vt = (tiles > -1e5) & (rtiles > -1e5)
            st = torch.where(vt, tiles, torch.zeros_like(tiles))
            srt = torch.where(vt, rtiles, torch.zeros_like(rtiles))
            tp = torch.where(vt, st.exp(), torch.zeros_like(st))
            ref_tile_kl = (tp * (st - safe_slot_n - srt + safe_rslot)).sum((-1, -2))
        else:
            ref_tile_kl = zero_vec
        if anc_norm is not None:
            atiles = anc_norm[..., 1:2305].reshape(*new_norm.shape[:-1], 4, 576)
            aslot = anc_card[..., 1:5]
            safe_aslot = torch.where(aslot > -1e5, aslot, torch.zeros_like(aslot))[..., None]
            vt = (tiles > -1e5) & (atiles > -1e5)
            st = torch.where(vt, tiles, torch.zeros_like(tiles))
            sat = torch.where(vt, atiles, torch.zeros_like(atiles))
            tp = torch.where(vt, st.exp(), torch.zeros_like(st))
            anc_tile_kl = (tp * (st - safe_slot_n - sat + safe_aslot)).sum((-1, -2))
        else:
            anc_tile_kl = zero_vec

    return {
        "new_norm": new_norm,
        "new_card": new_card,
        "ref_norm": ref_norm,
        "ref_card": ref_card,
        "card_h": card_h,
        "tile_h": tile_h,
        "ref_card_kl": ref_card_kl,
        "ref_tile_kl": ref_tile_kl,
        "anc_card_kl": anc_card_kl,
        "anc_cond_play_kl": anc_cond_play_kl,
        "anc_tile_kl": anc_tile_kl,
    }


def stop_for_kl(optimizer: torch.optim.Optimizer, approx_kl: float, target_kl: float) -> bool:
    """Reject an over-limit microbatch and discard any pending accumulated gradients.

    Call before backward/step: applying one last update after detecting drift defeats
    the early-stop guard. Previously completed optimizer steps are retained.
    """
    if approx_kl <= target_kl:
        return False
    optimizer.zero_grad(set_to_none=True)
    return True


def ppo_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    new_value: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    clip_coef: float = 0.15,
    value_coef: float = 0.5,
    entropy_coef: float = 0.003,
):
    """Clipped PPO objective for already-recomputed sequence-window log probabilities."""
    ratio = (new_log_prob - old_log_prob).exp()
    unclipped = -advantages * ratio
    clipped = -advantages * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    policy = torch.maximum(unclipped, clipped).mean()
    value = 0.5 * (new_value - returns).square().mean()
    entropy_mean = entropy.mean()
    total = policy + value_coef * value - entropy_coef * entropy_mean
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - (new_log_prob - old_log_prob)).mean()
        clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean()
    return total, {
        "policy_loss": policy.detach(),
        "value_loss": value.detach(),
        "entropy": entropy_mean.detach(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
    }


def ppo_loss_with_reference(
    new_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    new_action_log_prob: torch.Tensor,
    old_action_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    new_value: torch.Tensor,
    returns: torch.Tensor,
    entropy: torch.Tensor,
    clip_coef: float = 0.15,
    value_coef: float = 0.5,
    entropy_coef: float = 0.003,
    reference_kl_coef: float = 0.01,
):
    """PPO with an explicit reverse-KL trust region to the rollout policy."""
    loss, metrics = ppo_loss(
        new_action_log_prob,
        old_action_log_prob,
        advantages,
        new_value,
        returns,
        entropy,
        clip_coef,
        value_coef,
        entropy_coef,
    )
    if new_log_probs.shape != reference_log_probs.shape:
        raise ValueError("new and reference action distributions must have identical shapes")
    new_log_probs = new_log_probs.float()
    reference_log_probs = reference_log_probs.float()
    valid = (new_log_probs > -1e5) & (reference_log_probs > -1e5)
    safe_new = torch.where(valid, new_log_probs, torch.zeros_like(new_log_probs))
    safe_ref = torch.where(valid, reference_log_probs, torch.zeros_like(reference_log_probs))
    new_probabilities = torch.where(valid, safe_new.exp(), torch.zeros_like(safe_new))
    reference_kl = (new_probabilities * (safe_new - safe_ref)).sum(dim=-1).mean()
    loss = loss + reference_kl_coef * reference_kl
    metrics["reference_kl"] = reference_kl.detach()
    return loss, metrics


def factorized_metrics_compact(
    new_card_logp: torch.Tensor,
    card_legal: torch.Tensor,
    new_play_tile_logp: torch.Tensor,
    play_tile_legal: torch.Tensor,
    actions: torch.Tensor,
    ref_compact: tuple[torch.Tensor, torch.Tensor] | None = None,
    anchor_compact: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    anchor_card_forward_weight: float = 0.5,
    detach_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact factorized entropy + reverse/hybrid KL on compact `([N, 7], [n_play, 576])` tensors.

    Zero `[N, 2307]` tensors allocated or read; mathematically identical to
    `factorized_metrics_single_pass(..., play_only_actions=actions)`.
    """
    new_card_logp = new_card_logp.float()
    card_legal_b = card_legal.bool()
    safe_c = torch.where(card_legal_b, new_card_logp, torch.zeros_like(new_card_logp))
    c_probs = torch.where(card_legal_b, safe_c.exp(), torch.zeros_like(safe_c))

    # Chosen macro & joint log-prob
    macro_idx = torch.where(
        actions == 0,
        torch.zeros_like(actions),
        torch.where(
            actions < 2305,
            1 + torch.div(actions - 1, 576, rounding_mode="floor"),
            5 + (actions - 2305),
        ),
    )
    new_macro_chosen = new_card_logp.gather(-1, macro_idx[:, None]).squeeze(-1)
    play_mask = (actions >= 1) & (actions < 2305)
    play_idx = torch.nonzero(play_mask, as_tuple=False).squeeze(-1)
    has_play = play_idx.numel() > 0

    if has_play:
        chosen_slots = torch.div(actions[play_idx] - 1, 576, rounding_mode="floor")
        chosen_tiles = (actions[play_idx] - 1) % 576
        new_play_tile_lp = new_play_tile_logp.float()
        new_tile_chosen = new_play_tile_lp.gather(-1, chosen_tiles[:, None]).squeeze(-1)
        new_chosen_lp = new_macro_chosen.index_add(0, play_idx, new_tile_chosen)
        slot_mass = c_probs[play_idx, 1 + chosen_slots]
        t_valid = play_tile_legal.bool()
        safe_t = torch.where(t_valid, new_play_tile_lp, torch.zeros_like(new_play_tile_lp))
        t_probs = torch.where(t_valid, safe_t.exp(), torch.zeros_like(safe_t))
    else:
        new_chosen_lp = new_macro_chosen

    with torch.no_grad() if detach_entropy else torch.enable_grad():
        card_h = -(c_probs * safe_c).sum(dim=-1)
        tile_h = new_card_logp.new_zeros(new_card_logp.shape[0])
        if has_play:
            t_ent = -(t_probs * safe_t).sum(dim=-1)
            tile_h = tile_h.index_copy(0, play_idx, slot_mass * t_ent)

    out: dict[str, torch.Tensor] = {
        "new_card": new_card_logp,
        "new_chosen_lp": new_chosen_lp,
        "new_macro_chosen": new_macro_chosen,
        "macro_idx": macro_idx,
        "play_idx": play_idx,
        "card_h": card_h,
        "tile_h": tile_h,
    }
    if has_play:
        out["new_tile_chosen"] = new_tile_chosen

    if ref_compact is not None:
        ref_card_lp, ref_tile_lp = ref_compact
        ref_card_lp = ref_card_lp.float()
        c_both = card_legal_b & (ref_card_lp > -1e5)
        ref_c_safe = torch.where(c_both, ref_card_lp, torch.zeros_like(ref_card_lp))
        out["ref_card"] = ref_card_lp
        out["ref_macro_chosen"] = ref_card_lp.gather(-1, macro_idx[:, None]).squeeze(-1)
        out["ref_card_kl"] = (
            torch.where(c_both, c_probs, torch.zeros_like(c_probs)) * (safe_c - ref_c_safe)
        ).sum(dim=-1)
        ref_tile_kl = new_card_logp.new_zeros(new_card_logp.shape[0])
        if has_play:
            ref_t_lp = ref_tile_lp.float()
            out["ref_tile_chosen"] = ref_t_lp.gather(-1, chosen_tiles[:, None]).squeeze(-1)
            t_both = t_valid & (ref_t_lp > -1e5)
            ref_t_safe = torch.where(t_both, ref_t_lp, torch.zeros_like(ref_t_lp))
            t_kl_cond = (
                torch.where(t_both, t_probs, torch.zeros_like(t_probs)) * (safe_t - ref_t_safe)
            ).sum(dim=-1)
            ref_tile_kl = ref_tile_kl.index_copy(0, play_idx, slot_mass * t_kl_cond)
        out["ref_tile_kl"] = ref_tile_kl

    if anchor_compact is not None:
        anc_card_lp, anc_tile_lp = anchor_compact
        anc_card_lp = anc_card_lp.float()
        c_both_a = card_legal_b & (anc_card_lp > -1e5)
        anc_c_safe = torch.where(c_both_a, anc_card_lp, torch.zeros_like(anc_card_lp))
        rev_card = (
            torch.where(c_both_a, c_probs, torch.zeros_like(c_probs)) * (safe_c - anc_c_safe)
        ).sum(dim=-1)
        fw = float(anchor_card_forward_weight)
        if fw > 0.0:
            anc_c_probs = torch.where(c_both_a, anc_c_safe.exp(), torch.zeros_like(anc_c_safe))
            fwd_card = (anc_c_probs * (anc_c_safe - safe_c)).sum(dim=-1)
            anc_card_kl = (1.0 - fw) * rev_card + fw * fwd_card
        else:
            anc_card_kl = rev_card
        out["anc_card_kl"] = anc_card_kl
        play_both_c = c_both_a[..., 1:5]
        multi_play_c = play_both_c.sum(dim=-1) >= 2
        if bool(multi_play_c.any()):
            n_pl = torch.where(play_both_c, new_card_logp[..., 1:5], torch.full_like(new_card_logp[..., 1:5], -1e9))
            a_pl = torch.where(play_both_c, anc_card_lp[..., 1:5], torch.full_like(anc_card_lp[..., 1:5], -1e9))
            n_cond = torch.log_softmax(n_pl, dim=-1)
            a_cond = torch.log_softmax(a_pl, dim=-1)
            n_cs = torch.where(play_both_c, n_cond, torch.zeros_like(n_cond))
            a_cs = torch.where(play_both_c, a_cond, torch.zeros_like(a_cond))
            n_cp = torch.where(play_both_c, n_cs.exp(), torch.zeros_like(n_cs))
            cond_kl_c = (n_cp * (n_cs - a_cs)).sum(dim=-1)
            out["anc_cond_play_kl"] = torch.where(multi_play_c, cond_kl_c, torch.zeros_like(cond_kl_c))
        else:
            out["anc_cond_play_kl"] = new_card_logp.new_zeros(new_card_logp.shape[0])
        anc_tile_kl = new_card_logp.new_zeros(new_card_logp.shape[0])
        if has_play:
            anc_t_lp = anc_tile_lp.float()
            t_both_a = t_valid & (anc_t_lp > -1e5)
            anc_t_safe = torch.where(t_both_a, anc_t_lp, torch.zeros_like(anc_t_lp))
            t_kl_a = (
                torch.where(t_both_a, t_probs, torch.zeros_like(t_probs)) * (safe_t - anc_t_safe)
            ).sum(dim=-1)
            anc_tile_kl = anc_tile_kl.index_copy(0, play_idx, slot_mass * t_kl_a)
        out["anc_tile_kl"] = anc_tile_kl

    return out
