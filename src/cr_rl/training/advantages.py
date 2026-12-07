from __future__ import annotations

import math

import torch


@torch.no_grad()
def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = 0.999,
    gae_lambda: float = 0.95,
    next_values: torch.Tensor | None = None,
    episode_ends: torch.Tensor | None = None,
    step_ticks: torch.Tensor | None = None,
    reference_ticks: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over [time, env] with separate bootstrap and trace-boundary masks.

    ``dones`` means true terminal states and suppresses value bootstrapping.
    ``episode_ends`` also includes time-limit truncations and prevents a trace from
    crossing into the next autoreset episode. ``next_values`` may carry the value of
    the final pre-reset observation for a truncated transition.
    """
    if next_values is None:
        next_values = torch.cat((values[1:], last_value.unsqueeze(0)), dim=0)
    if episode_ends is None:
        episode_ends = dones
    if next_values.shape != rewards.shape or episode_ends.shape != rewards.shape:
        raise ValueError("next_values and episode_ends must match rewards shape [time, env]")
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    discounts = traces = None
    if step_ticks is not None:
        if reference_ticks <= 0 or step_ticks.shape != rewards.shape:
            raise ValueError('Step durations must match rewards and have positive reference_ticks')
        if not torch.isfinite(step_ticks).all() or (step_ticks<0).any():
            raise ValueError('Step durations must be finite and nonnegative')
        if ((step_ticks==0) & ~dones.bool()).any():
            raise ValueError('Only true terminal transitions may have zero duration')
        fractions = step_ticks.to(device=rewards.device,dtype=torch.float32) / reference_ticks
        discounts = torch.pow(torch.full_like(fractions, gamma), fractions)
        traces = discounts * torch.pow(torch.full_like(fractions, gae_lambda), fractions)
    for t in reversed(range(rewards.shape[0])):
        bootstrap = 1.0 - dones[t].float()
        continuation = 1.0 - episode_ends[t].float()
        discount = gamma if discounts is None else discounts[t]
        trace = gamma * gae_lambda if traces is None else traces[t]
        delta = rewards[t] + discount * next_values[t] * bootstrap - values[t]
        gae = delta + trace * continuation * gae
        advantages[t] = gae
    return advantages, advantages + values


@torch.no_grad()
def compute_upgo_positive(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: torch.Tensor,
    gamma: float = 0.999,
    next_values: torch.Tensor | None = None,
    episode_ends: torch.Tensor | None = None,
    step_ticks: torch.Tensor | None = None,
    reference_ticks: int = 8,
) -> torch.Tensor:
    """Compute positive-only UPGO_+ advantage trace over [time, env]."""
    if next_values is None:
        next_values = torch.cat((values[1:], last_value.unsqueeze(0)), dim=0)
    if episode_ends is None:
        episode_ends = dones
    if next_values.shape != rewards.shape or episode_ends.shape != rewards.shape:
        raise ValueError("next_values and episode_ends must match rewards shape [time, env]")
    discounts = None
    if step_ticks is not None:
        if reference_ticks <= 0 or step_ticks.shape != rewards.shape:
            raise ValueError("Step durations must match rewards and have positive reference_ticks")
        fractions = step_ticks.to(device=rewards.device, dtype=torch.float32) / reference_ticks
        discounts = torch.pow(torch.full_like(fractions, gamma), fractions)
    upgo_adv = torch.zeros_like(rewards)
    u_next_diff = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        bootstrap = 1.0 - dones[t].float()
        continuation = 1.0 - episode_ends[t].float()
        discount = gamma if discounts is None else discounts[t]
        u_t = rewards[t] + discount * bootstrap * (next_values[t] + continuation * u_next_diff.clamp_min(0.0))
        diff_t = u_t - values[t]
        upgo_adv[t] = diff_t.clamp_min(0.0)
        u_next_diff = diff_t
    return upgo_adv


@torch.no_grad()
def compute_actor_critic_targets(
    rewards,
    values,
    dones,
    last_value,
    *,
    gamma,
    gae_lambda,
    critic_gae_lambda=None,
    upgo_coef: float = 0.0,
    next_values=None,
    episode_ends=None,
    step_ticks=None,
    reference_ticks=8,
):
    """Freeze Actor advantages and optional independent Critic TD(lambda) targets.

    The default exactly preserves the shared GAE target. Critic lambda=1 uses
    realized discounted rewards up to terminals, with the stored bootstrap for
    unfinished rollout tails or time limits. It does not invent terminal zeros.
    Both targets use collection-time values, before either optimizer runs.
    """
    if critic_gae_lambda is not None and (
        not math.isfinite(critic_gae_lambda) or not 0 <= critic_gae_lambda <= 1
    ):
        raise ValueError("Critic GAE lambda must be finite and in [0, 1]")
    if not math.isfinite(upgo_coef) or upgo_coef < 0:
        raise ValueError("UPGO coefficient must be finite and nonnegative")
    arguments = dict(
        gamma=gamma, next_values=next_values, episode_ends=episode_ends,
        step_ticks=step_ticks, reference_ticks=reference_ticks,
    )
    advantages, targets = compute_gae(
        rewards, values, dones, last_value, gae_lambda=gae_lambda, **arguments
    )
    if upgo_coef > 0.0:
        upgo_pos = compute_upgo_positive(rewards, values, dones, last_value, **arguments)
        advantages = advantages + float(upgo_coef) * upgo_pos
    if critic_gae_lambda is not None and critic_gae_lambda != gae_lambda:
        _, targets = compute_gae(
            rewards, values, dones, last_value, gae_lambda=critic_gae_lambda, **arguments
        )
    return advantages, targets
