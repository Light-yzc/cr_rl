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
    slot = tiles.logsumexp(-1)

    wait_lp = joint[..., :1]
    play_lps = torch.cat((slot, joint[..., 2305:2307]), -1)
    play_lp = play_lps.logsumexp(-1, keepdim=True)
    binary = torch.cat((wait_lp, play_lp), -1)
    binary_p = binary.exp()
    safe_binary = torch.where(binary > -1e30, binary, torch.zeros_like(binary))
    wait_entropy = -(binary_p * safe_binary).sum(-1)

    play_p = play_lp.exp().squeeze(-1)
    safe_play_lp = torch.where(play_lp > -1e30, play_lp, torch.zeros_like(play_lp))
    cond_play_lp = torch.where(play_lps > -1e30, play_lps - safe_play_lp, torch.zeros_like(play_lps))
    cond_play_p = torch.where(play_lps > -1e30, cond_play_lp.exp(), torch.zeros_like(play_lps))
    cond_play_entropy = -(cond_play_p * cond_play_lp).sum(-1)
    card_entropy = wait_entropy + play_p.detach() * cond_play_entropy

    safe_slot = torch.where(slot > -1e30, slot, torch.zeros_like(slot))
    conditional = torch.where(tiles > -1e30, tiles - safe_slot[..., None], torch.zeros_like(tiles))
    cond_tile_p = torch.where(tiles > -1e30, conditional.exp(), torch.zeros_like(tiles))
    tile_entropy = -(cond_tile_p * conditional).sum(-1)
    return card_entropy, (slot.exp().detach() * tile_entropy).sum(-1)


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
        slot_legal = (tiles_j > -1e20).any(dim=-1, keepdim=True)
        # Prevent all-(-inf) logsumexp backward from producing (-inf) - (-inf) = NaN
        safe_tiles_j = torch.where(slot_legal, tiles_j, torch.zeros_like(tiles_j))
        slot_lp = torch.where(
            slot_legal.squeeze(-1),
            safe_tiles_j.logsumexp(-1),
            torch.full_like(joint[..., 1:5], float("-inf")),
        )
        return torch.cat((joint[..., :1], slot_lp, joint[..., 2305:2307]), dim=-1)

    card, reference_card = card_logp(new), card_logp(reference)
    card_difference = torch.where(card.exp() > 0, card - reference_card, 0)
    card_kl = (card.exp() * card_difference).sum(-1)
    tiles = new[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    reference_tiles = reference[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    conditional_difference = (
        tiles - card[..., 1:5, None] - reference_tiles + reference_card[..., 1:5, None]
    )
    conditional_difference = torch.where(tiles.exp() > 0, conditional_difference, 0)
    tile_kl = (tiles.exp() * conditional_difference).sum((-1, -2))
    return card_kl, tile_kl


def factorized_anchor_kl(new_log_probs, anchor_log_probs, *, card_forward_weight: float = 0.5):
    """Factorized KL to a fixed BC anchor: mixed Rev+Fwd on 7-way card/WAIT, Reverse on 576 tiles.

    - Card/WAIT head uses `(1-w)*KL(pi||anchor) + w*KL(anchor||pi)` (default 50/50 Jeffreys):
      blocks OOD garbage plays while guaranteeing non-vanishing restoring gradients so WAIT
      and heavy cards (Sparky/Collector) cannot collapse to zero.
    - Conditional 576-tile head keeps 100% Reverse KL so PPO can sharpen optimal placements
      within the human spatial support instead of smearing mass across blurry tiles.
    """
    if new_log_probs.shape != anchor_log_probs.shape or new_log_probs.shape[-1] != 2307:
        raise ValueError("Factorized anchor KL requires matching 2307-action distributions")
    new = torch.log_softmax(new_log_probs.float(), dim=-1)
    anchor = torch.log_softmax(anchor_log_probs.float(), dim=-1)

    def card_logp(joint):
        tiles_j = joint[..., 1:2305].reshape(*joint.shape[:-1], 4, 576)
        slot_legal = (tiles_j > -1e20).any(dim=-1, keepdim=True)
        # Prevent all-(-inf) logsumexp backward from producing (-inf) - (-inf) = NaN
        safe_tiles_j = torch.where(slot_legal, tiles_j, torch.zeros_like(tiles_j))
        slot_lp = torch.where(
            slot_legal.squeeze(-1),
            safe_tiles_j.logsumexp(-1),
            torch.full_like(joint[..., 1:5], float("-inf")),
        )
        return torch.cat((joint[..., :1], slot_lp, joint[..., 2305:2307]), dim=-1)

    card, anc_card = card_logp(new), card_logp(anchor)
    valid_card = (card > -1e20) & (anc_card > -1e20)
    safe_card = torch.where(valid_card, card, torch.zeros_like(card))
    safe_anc = torch.where(valid_card, anc_card, torch.zeros_like(anc_card))
    card_p = torch.where(valid_card, safe_card.exp(), torch.zeros_like(safe_card))
    anc_p = torch.where(valid_card, safe_anc.exp(), torch.zeros_like(safe_anc))
    rev_card_kl = (card_p * (safe_card - safe_anc)).sum(-1)
    fwd_card_kl = (anc_p * (safe_anc - safe_card)).sum(-1)
    w = float(card_forward_weight)
    card_kl = (1.0 - w) * rev_card_kl + w * fwd_card_kl

    tiles = new[..., 1:2305].reshape(*new.shape[:-1], 4, 576)
    anc_tiles = anchor[..., 1:2305].reshape(*anchor.shape[:-1], 4, 576)
    valid_tile = (tiles > -1e20) & (anc_tiles > -1e20)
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
    new_probabilities = new_log_probs.exp()
    reference_kl = (new_probabilities * (new_log_probs - reference_log_probs)).sum(dim=-1).mean()
    loss = loss + reference_kl_coef * reference_kl
    metrics["reference_kl"] = reference_kl.detach()
    return loss, metrics
