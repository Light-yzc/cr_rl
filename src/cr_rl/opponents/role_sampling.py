"""Explicit current / frozen PPO history / BC anchor opponent buckets."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

FROZEN_VERSION_BASE = 1 << 30


def pfsp_probabilities(
    pool,
    candidates,
    own_deck,
    enemy_deck,
    learner_version,
    *,
    exponent=2.5,
    variance_mix: float = 0.0,
):
    scores = np.asarray(
        [pool.score_for(e, own_deck, enemy_deck, learner_version) for e in candidates],
        dtype=np.float64,
    )
    hard_w = np.maximum(1.0 - scores, 1e-3) ** exponent
    hard_w = hard_w / max(float(hard_w.sum()), 1e-12)
    vmix = float(np.clip(variance_mix, 0.0, 1.0))
    if vmix > 0.0:
        clipped_p = np.clip(scores, 0.02, 0.98)
        var_w = clipped_p * (1.0 - clipped_p)
        var_w = var_w / max(float(var_w.sum()), 1e-12)
        weights = (1.0 - vmix) * hard_w + vmix * var_w
    else:
        weights = hard_w
    return (1 - pool.uniform_mix) * weights / max(float(weights.sum()), 1e-12) + pool.uniform_mix / len(weights)


def historical_policy_id(generation):
    if not 0 <= generation < FROZEN_VERSION_BASE:
        raise ValueError("Generation is outside the reserved version namespace")
    return FROZEN_VERSION_BASE + int(generation)


def frozen_policy_version(entry):
    """Use retained identity; restarted branches may share a generation number."""
    if entry.policy_id >= FROZEN_VERSION_BASE:
        if entry.policy_id >= 2 * FROZEN_VERSION_BASE:
            raise ValueError("Frozen policy identity does not fit signed trajectory versions")
        return entry.policy_id
    return historical_policy_id(entry.generation)


def next_history_snapshot_id(entries, generation):
    """Keep legacy generation IDs when free, avoid overwriting seeded snapshots."""
    proposed = historical_policy_id(generation)
    used = {frozen_policy_version(entry) for entry in entries}
    if proposed in used:
        proposed = max(used, default=FROZEN_VERSION_BASE) + 1
    if proposed >= 2 * FROZEN_VERSION_BASE:
        raise ValueError("Frozen policy identity namespace exhausted")
    return proposed


def _cap_max_probability(probabilities: np.ndarray, max_share: float) -> np.ndarray:
    """Cap each entry's sampling share at `max(max_share, 1/n)` and redistribute excess proportionally."""
    p = np.asarray(probabilities, dtype=np.float64).copy()
    n = len(p)
    if n <= 1 or max_share >= 1.0:
        return p
    cap = max(float(max_share), 1.0 / float(n))
    if cap >= 1.0 - 1e-12 or float(p.max()) <= cap + 1e-12:
        return p
    fixed = np.zeros(n, dtype=bool)
    rem_mass = 1.0
    for _ in range(n):
        over = (~fixed) & (p > cap + 1e-12)
        if not np.any(over):
            break
        fixed |= over
        p[over] = cap
        rem_mass = max(0.0, 1.0 - float(np.sum(p[fixed])))
        free = ~fixed
        if not np.any(free):
            break
        free_sum = float(np.sum(p[free]))
        if free_sum > 1e-12:
            p[free] = p[free] * (rem_mass / free_sum)
        else:
            p[free] = rem_mass / float(np.sum(free))
    total = float(np.sum(p))
    return p / total if total > 0 else np.full(n, 1.0 / float(n), dtype=np.float64)


def _cap_archetype_probabilities(
    probabilities: np.ndarray,
    candidates: list,
    max_archetype_share: float,
) -> np.ndarray:
    """Cap combined probability mass of all Exploiters sharing the same non-empty `archetype`."""
    p = np.asarray(probabilities, dtype=np.float64).copy()
    n = len(p)
    if n <= 1 or max_archetype_share >= 1.0:
        return p
    arch_labels = []
    for idx, ent in enumerate(candidates):
        arch = getattr(ent, "archetype", None)
        if not arch:
            spec = getattr(ent, "specialist_decks", None)
            arch = f"spec_{hash(tuple(sorted(spec)))}" if spec else f"general_{idx}"
        arch_labels.append(str(arch))
    unique_archs = sorted(set(arch_labels))
    if len(unique_archs) <= 1:
        return p
    arch_probs = np.array(
        [sum(p[i] for i in range(n) if arch_labels[i] == a) for a in unique_archs],
        dtype=np.float64,
    )
    capped_arch_probs = _cap_max_probability(arch_probs, float(max_archetype_share))
    for a, old_m, new_m in zip(unique_archs, arch_probs, capped_arch_probs):
        idxs = [i for i in range(n) if arch_labels[i] == a]
        if old_m > 1e-12:
            for i in idxs:
                p[i] *= new_m / old_m
        else:
            for i in idxs:
                p[i] = new_m / float(len(idxs))
    tot = float(p.sum())
    return p / tot if tot > 0 else np.full(n, 1.0 / float(n), dtype=np.float64)


@dataclass(frozen=True)
class RoleMixture:
    current: float = 0.30
    historical: float = 0.50
    anchor: float = 0.20
    pfsp_variance_mix: float = 0.0
    exploiter_mix: float = 0.0
    max_single_exploiter_share: float = 0.50
    max_archetype_exploiter_share: float = 1.0
    pfsp_exponent: float = 2.5
    anti_forgetting_mix: float = 0.0

    def __post_init__(self):
        values = (self.current, self.historical, self.anchor)
        if not all(np.isfinite(v) and v >= 0 for v in values) or not np.isclose(sum(values), 1):
            raise ValueError("Role fractions must be finite, nonnegative and sum to one")
        if not (np.isfinite(self.pfsp_variance_mix) and 0.0 <= self.pfsp_variance_mix <= 1.0):
            raise ValueError("pfsp_variance_mix must be finite and in [0, 1]")
        if not (np.isfinite(self.exploiter_mix) and 0.0 <= self.exploiter_mix <= 1.0):
            raise ValueError("exploiter_mix must be finite and in [0, 1]")
        if not (np.isfinite(self.max_single_exploiter_share) and 0.0 < self.max_single_exploiter_share <= 1.0):
            raise ValueError("max_single_exploiter_share must be finite and in (0, 1]")
        if not (np.isfinite(self.max_archetype_exploiter_share) and 0.0 < self.max_archetype_exploiter_share <= 1.0):
            raise ValueError("max_archetype_exploiter_share must be finite and in (0, 1]")
        if not (np.isfinite(self.pfsp_exponent) and self.pfsp_exponent > 0.0):
            raise ValueError("pfsp_exponent must be finite and positive")
        if not (np.isfinite(self.anti_forgetting_mix) and 0.0 <= self.anti_forgetting_mix <= 1.0):
            raise ValueError("anti_forgetting_mix must be finite and in [0, 1]")

    def state_dict(self):
        return asdict(self)

    def sample(
        self,
        pool,
        rng,
        own_deck,
        enemy_deck,
        learner_version,
        *,
        allowed_historical=None,
        replay_fixed_opp_deck: str | None = None,
    ):
        """Return opponent and requested/actual bucket; missing history falls back to BC."""
        draw = rng.random()
        requested = (
            "current"
            if draw < self.current
            else "historical"
            if draw < self.current + self.historical
            else "anchor"
        )
        if requested == "current":
            return None, requested, requested
        candidates = [e for e in pool.entries if e.role == requested]
        actual = requested
        if candidates and requested == "historical":
            if replay_fixed_opp_deck is not None:
                deck_ok = [
                    e for e in candidates
                    if not getattr(e, "specialist_decks", None) or replay_fixed_opp_deck in e.specialist_decks
                ]
                if deck_ok:
                    candidates = deck_ok
            if allowed_historical is not None:
                restricted = [
                    e for e in candidates if str(Path(e.checkpoint).resolve()) in allowed_historical
                ]
                if restricted:
                    candidates = restricted
            if self.exploiter_mix > 0.0:
                exp_cands = [e for e in candidates if getattr(e, "is_exploiter", False)]
                non_exp_cands = [e for e in candidates if not getattr(e, "is_exploiter", False)]
                if exp_cands and (not non_exp_cands or float(rng.random()) < self.exploiter_mix):
                    candidates = exp_cands
                    actual = "exploiter"
                elif non_exp_cands:
                    candidates = non_exp_cands
        if not candidates:
            actual = "anchor"
            candidates = [e for e in pool.entries if e.role == actual]
        if not candidates:
            raise ValueError("Role league requires a frozen BC anchor")
        is_pfsp_bucket = actual in ("historical", "exploiter")
        probabilities = pfsp_probabilities(
            pool,
            candidates,
            own_deck,
            enemy_deck,
            learner_version,
            exponent=float(self.pfsp_exponent) if is_pfsp_bucket else 1.0,
            variance_mix=self.pfsp_variance_mix if is_pfsp_bucket else 0.0,
        )
        if is_pfsp_bucket and len(candidates) >= 2 and self.anti_forgetting_mix > 0.0:
            scores_now = np.asarray(
                [pool.score_for(e, own_deck, enemy_deck, learner_version) for e in candidates],
                dtype=np.float64,
            )
            solved_mask = scores_now >= 0.65
            if np.any(solved_mask):
                af_w = solved_mask.astype(np.float64) / float(np.sum(solved_mask))
            else:
                af_w = np.full(len(candidates), 1.0 / float(len(candidates)), dtype=np.float64)
            probabilities = (1.0 - self.anti_forgetting_mix) * probabilities + self.anti_forgetting_mix * af_w
            probabilities /= float(probabilities.sum())
        if actual == "exploiter" and len(candidates) >= 2:
            if self.max_archetype_exploiter_share < 1.0:
                probabilities = _cap_archetype_probabilities(
                    probabilities, candidates, self.max_archetype_exploiter_share
                )
            if self.max_single_exploiter_share < 1.0:
                probabilities = _cap_max_probability(probabilities, self.max_single_exploiter_share)
        return candidates[int(rng.choice(len(candidates), p=probabilities))], requested, actual
