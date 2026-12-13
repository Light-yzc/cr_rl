from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
import fcntl
import json
import os
from pathlib import Path

from cr_rl.opponents.diversity import DiversityRetention

import numpy as np


@contextmanager
def _pool_file_lock(pool_path: Path):
    lock_p = pool_path.parent / f".{pool_path.name}.lock"
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    with lock_p.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


@dataclass
class OpponentEntry:
    policy_id: int
    checkpoint: str
    generation: int
    games: int = 0
    score_sum: float = 0.0
    deck_id: str = "default"
    role: str = "main"
    ema_score: float | None = None
    last_learner_version: int = 0
    matchup_scores: dict = field(default_factory=dict)
    origin: str = "run"
    admitted_update: int | None = None
    specialist_decks: list[str] | None = None
    is_exploiter: bool = False
    league_role: str = "historical"
    archetype: str | None = None
    behavior_signature: list[float] | None = None

    @property
    def order_key(self) -> tuple[int, int]:
        step = self.generation if self.admitted_update is None else int(self.admitted_update)
        return (step, int(self.policy_id))

    @property
    def score(self) -> float:
        if self.ema_score is not None:
            return self.ema_score
        return (self.score_sum + 1.0) / (self.games + 2.0)


class OpponentPool:
    """Small frozen-policy league with prioritized fictitious self-play sampling."""

    def __init__(
        self,
        entries: list[OpponentEntry] | None = None,
        uniform_mix: float = 0.1,
        max_entries: int | None = None,
        ema_decay: float | None = None,
        version_decay: float = 0.99,
        diversity_retention: DiversityRetention | None = None,
    ):
        if not 0.0 <= uniform_mix <= 1.0:
            raise ValueError("uniform_mix must be in [0, 1]")
        self.entries = list(entries or [])
        self.uniform_mix = float(uniform_mix)
        if max_entries is not None and max_entries < 2:
            raise ValueError("A bounded pool needs at least two slots")
        if ema_decay is not None and not 0 <= ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        if not 0 < version_decay <= 1:
            raise ValueError("version_decay must be in (0, 1]")
        self.max_entries, self.ema_decay, self.version_decay = max_entries, ema_decay, version_decay
        self.diversity_retention = diversity_retention
        self._known_policy_ids: set[int] = {int(e.policy_id) for e in self.entries}

    def configure_diverse_retention(self, manifest, *, learner_version, verify_files=True):
        """Enable bounded expert retention only after validating independent results."""
        retention = DiversityRetention.from_manifest(
            manifest, self.entries, learner_version=learner_version, verify_files=verify_files
        )
        self.diversity_retention = retention
        return retention.state_dict()

    def diversity_metadata(self, learner_version):
        retention = self.diversity_retention
        if retention is None:
            return {"enabled": False}
        experts = retention.active_experts(self.entries, learner_version)
        return dict(
            enabled=True,
            evaluated_against_version=retention.evaluated_against_version,
            confirmed_expert_ids=[expert.policy_id for expert in experts],
            specialties=[expert.specialty for expert in experts],
            max_age_versions=retention.max_age_versions,
        )

    def add(self, entry: OpponentEntry) -> None:
        if any(item.policy_id == entry.policy_id for item in self.entries):
            raise ValueError(f"duplicate policy_id {entry.policy_id}")
        self.entries.append(entry)
        self._known_policy_ids.add(int(entry.policy_id))

    def record(
        self, policy_id: int, score: float, own_deck=None, enemy_deck=None, learner_version=0
    ) -> None:
        if score not in (-1.0, 0.0, 1.0):
            raise ValueError("score is from the learner perspective and must be -1, 0, or 1")
        for entry in self.entries:
            if entry.policy_id == policy_id:
                entry.games += 1
                entry.score_sum += (score + 1.0) / 2.0
                if self.ema_decay is not None:
                    value = (score + 1.0) / 2.0
                    previous = self.score_for(entry, learner_version=learner_version)
                    entry.ema_score = self.ema_decay * previous + (1 - self.ema_decay) * value
                    entry.last_learner_version = learner_version
                    if own_deck is not None and enemy_deck is not None:
                        key = json.dumps([own_deck, enemy_deck], separators=(",", ":"))
                        row = entry.matchup_scores.setdefault(
                            key, {"score": 0.5, "games": 0, "version": learner_version}
                        )
                        previous = 0.5 + (row["score"] - 0.5) * self.version_decay ** max(
                            0, learner_version - row["version"]
                        )
                        row.update(
                            score=self.ema_decay * previous + (1 - self.ema_decay) * value,
                            games=row["games"] + 1,
                            version=learner_version,
                        )
                return
        raise KeyError(policy_id)

    def score_for(self, entry, own_deck=None, enemy_deck=None, learner_version=None, *, shrink_k: float = 10.0):
        global_score = entry.score
        if learner_version is not None and self.ema_decay is not None:
            global_score = 0.5 + (global_score - 0.5) * self.version_decay ** max(
                0, learner_version - entry.last_learner_version
            )
        if own_deck is not None and enemy_deck is not None:
            key = json.dumps([own_deck, enemy_deck], separators=(",", ":"))
            if key in entry.matchup_scores:
                row = entry.matchup_scores[key]
                pair_score = row["score"]
                if learner_version is not None and self.ema_decay is not None:
                    pair_score = 0.5 + (pair_score - 0.5) * self.version_decay ** max(
                        0, learner_version - row["version"]
                    )
                if shrink_k <= 0.0:
                    return pair_score
                n_games = max(0.0, float(row.get("games", 1)))
                weight = n_games / (n_games + float(shrink_k))
                return weight * pair_score + (1.0 - weight) * global_score
        return global_score

    def prune(self, protected_ids=(), *, learner_version=None):
        """Return evicted records; checkpoint deletion requires the caller's live-match check."""
        evicted = []
        if self.max_entries is None:
            return evicted
        if self.diversity_retention is not None:
            if learner_version is None:
                learner_version = max((entry.generation for entry in self.entries), default=0)
            selected = self.diversity_retention.select(
                self.entries, self.max_entries, protected_ids, learner_version
            )
            evicted = [entry for entry in self.entries if entry.policy_id not in selected]
            self.entries = [entry for entry in self.entries if entry.policy_id in selected]
            return evicted
        protected = set(protected_ids)
        has_seeds = any(entry.origin == "seed" or entry.is_exploiter for entry in self.entries)
        run_entries = [
            entry for entry in self.entries if entry.origin != "seed" and not entry.is_exploiter and entry.role != "anchor"
        ]
        if has_seeds and run_entries:
            protected.add(max(run_entries, key=lambda entry: entry.order_key).policy_id)
        elif self.entries:
            protected.add(max(self.entries, key=lambda entry: entry.order_key).policy_id)
        if len(self.entries) <= self.max_entries:
            return evicted
        protected.update(entry.policy_id for entry in self.entries if entry.role == "anchor")
        if has_seeds:
            seed_entries = sorted(
                (entry for entry in self.entries if entry.origin == "seed" or entry.is_exploiter),
                key=lambda entry: (0 if entry.is_exploiter else 1, entry.order_key),
            )
            for entry in seed_entries:
                if len(protected) < self.max_entries:
                    protected.add(entry.policy_id)
        if len(protected) > self.max_entries:
            raise RuntimeError("Pool capacity is smaller than its protected live opponents")
        if has_seeds:
            ordered = sorted(run_entries, key=lambda entry: entry.order_key)
            all_ordered = sorted(self.entries, key=lambda entry: entry.order_key)
        else:
            ordered = sorted(self.entries, key=lambda entry: entry.order_key)
            all_ordered = ordered
        # Default capacity 8: four recent versions plus four temporally spaced
        # archives. Live-match references, anchors, and cross-run seeds take precedence.
        recent_cap = min(4, max(1, (self.max_entries - len(protected)) // 2 + 1)) if has_seeds else min(4, self.max_entries // 2)
        for entry in reversed(ordered[-recent_cap:]):
            if len(protected) < self.max_entries:
                protected.add(entry.policy_id)
        archives = [entry for entry in ordered if entry.policy_id not in protected]
        slots = self.max_entries - len(protected)
        if slots and archives:
            # Protect the toughest nemesis snapshots (lowest learner winrate) before temporal spacing.
            scored_archives = sorted(
                (e for e in archives if e.games > 0 or e.ema_score is not None),
                key=lambda e: (e.score, e.order_key),
            )
            nemesis_cap = min(3, max(0, slots // 2), len(scored_archives))
            for nem in scored_archives[:nemesis_cap]:
                if len(protected) < self.max_entries:
                    protected.add(nem.policy_id)
            archives = [entry for entry in ordered if entry.policy_id not in protected]
            slots = self.max_entries - len(protected)
            if slots and archives:
                for index in np.linspace(0, len(archives) - 1, min(slots, len(archives)), dtype=int):
                    protected.add(archives[index].policy_id)
        evicted = [entry for entry in all_ordered if entry.policy_id not in protected]
        self.entries = [entry for entry in all_ordered if entry.policy_id in protected]
        return evicted

    def probabilities(self, alpha: float = 1.0) -> np.ndarray:
        if not self.entries:
            return np.zeros(0, dtype=np.float64)
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        # PFSP: focus on opponents the learner does not reliably beat. The small uniform
        # component prevents the league from forgetting old strategic niches.
        scores = np.asarray([entry.score for entry in self.entries], dtype=np.float64)
        priority = np.maximum(1.0 - scores, 1e-3) ** alpha
        priority /= priority.sum()
        return (1.0 - self.uniform_mix) * priority + self.uniform_mix / len(priority)

    def sample(self, rng: np.random.Generator, alpha: float = 1.0) -> OpponentEntry:
        if not self.entries:
            raise RuntimeError("cannot sample from an empty opponent pool")
        index = int(rng.choice(len(self.entries), p=self.probabilities(alpha)))
        return self.entries[index]

    def sample_league(
        self,
        rng: np.random.Generator,
        current_policy_id: int,
        current_fraction: float = 0.35,
        historical_pfsp_fraction: float = 0.50,
        forgotten_fraction: float = 0.15,
        alpha: float = 1.0,
        own_deck=None,
        enemy_deck=None,
        learner_version=None,
    ) -> OpponentEntry:
        """AlphaStar-inspired mix of current self-play, historical PFSP and forgotten foes."""
        fractions = (current_fraction, historical_pfsp_fraction, forgotten_fraction)
        if any(value < 0.0 for value in fractions) or not np.isclose(sum(fractions), 1.0):
            raise ValueError("league sampling fractions must be non-negative and sum to one")
        current = next((x for x in self.entries if x.policy_id == current_policy_id), None)
        if current is None:
            raise KeyError(f"current policy {current_policy_id} is missing from the league")
        historical = [x for x in self.entries if x.policy_id != current_policy_id]
        if not historical:
            return current
        draw = float(rng.random())
        if draw < current_fraction:
            return current
        if draw < current_fraction + historical_pfsp_fraction:
            scores = np.asarray(
                [
                    self.score_for(entry, own_deck, enemy_deck, learner_version)
                    for entry in historical
                ],
                dtype=np.float64,
            )
            weights = np.maximum(1.0 - scores, 1e-3) ** alpha
            weights /= weights.sum()
            weights = (1 - self.uniform_mix) * weights + self.uniform_mix / len(weights)
            return historical[int(rng.choice(len(historical), p=weights))]
        return historical[int(rng.integers(0, len(historical)))]

    def _import_unseen_disk_entries_unlocked(self, target: Path) -> list[OpponentEntry]:
        """Import newly added external entries from `target` without resurrecting locally pruned IDs."""
        if not target.is_file():
            return []
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return []
        valid_keys = {f.name for f in fields(OpponentEntry)}
        cur_ids = {int(e.policy_id) for e in self.entries}
        added: list[OpponentEntry] = []
        for row in raw.get("entries", []):
            pid = int(row.get("policy_id", -1))
            if pid in cur_ids or pid in self._known_policy_ids:
                continue
            ckpt_p = Path(row["checkpoint"])
            if not ckpt_p.is_absolute():
                ckpt_p = (target.resolve().parent / ckpt_p).resolve()
            row_clean = {k: v for k, v in row.items() if k in valid_keys}
            row_clean["checkpoint"] = str(ckpt_p)
            ent = OpponentEntry(**row_clean)
            self.entries.append(ent)
            self._known_policy_ids.add(pid)
            cur_ids.add(pid)
            added.append(ent)
        if added and self.max_entries is not None:
            self.max_entries = max(int(self.max_entries), len(self.entries) + 2)
        return added

    def sync_external_entries(self, path: str | Path) -> list[OpponentEntry]:
        """Atomically pull any newly admitted external Exploiter/League entries from `path`."""
        target = Path(path)
        if not target.is_file():
            return []
        with _pool_file_lock(target):
            return self._import_unseen_disk_entries_unlocked(target)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with _pool_file_lock(target):
            self._import_unseen_disk_entries_unlocked(target)
            entries = []
            for entry in self.entries:
                row = asdict(entry)
                checkpoint = Path(entry.checkpoint).resolve()
                if checkpoint.is_relative_to(target.parent.resolve()):
                    row["checkpoint"] = checkpoint.relative_to(target.parent.resolve()).as_posix()
                entries.append(row)
            payload_txt = json.dumps(
                {
                    "uniform_mix": self.uniform_mix,
                    "entries": entries,
                    "max_entries": self.max_entries,
                    "ema_decay": self.ema_decay,
                    "version_decay": self.version_decay,
                    **({"diversity_retention": self.diversity_retention.state_dict()}
                       if self.diversity_retention is not None else {}),
                },
                indent=2,
            ) + "\n"
            tmp_p = target.parent / f".{target.name}.{os.getpid()}.tmp"
            tmp_p.write_text(payload_txt, encoding="utf-8")
            os.replace(tmp_p, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> OpponentPool:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_keys = {f.name for f in fields(OpponentEntry)}
        for row in raw["entries"]:
            checkpoint = Path(row["checkpoint"])
            if not checkpoint.is_absolute():
                row["checkpoint"] = str((Path(path).resolve().parent / checkpoint).resolve())
        entries = [OpponentEntry(**{k: v for k, v in row.items() if k in valid_keys}) for row in raw["entries"]]
        ema_decay = raw["ema_decay"] if "ema_decay" in raw else (
            0.95 if any(e.ema_score is not None for e in entries) else None
        )
        return cls(
            entries,
            raw["uniform_mix"],
            max_entries=raw.get("max_entries"),
            ema_decay=ema_decay,
            version_decay=raw.get("version_decay", 0.99),
            diversity_retention=DiversityRetention.from_state(raw["diversity_retention"])
            if raw.get("diversity_retention") is not None else None,
        )


def solve_zero_sum_meta(
    payoff: np.ndarray, iterations: int = 20_000, epsilon: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, float]:
    """Approximate Nash strategies for a finite two-player zero-sum payoff matrix.

    Rows are player 0 policies, columns player 1 policies, and entries are player 0
    expected scores. Regret matching returns average strategies, not the last iterate.
    """
    matrix = np.asarray(payoff, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("payoff must be a non-empty finite matrix")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    rows, cols = matrix.shape
    row_regret = np.zeros(rows, dtype=np.float64)
    col_regret = np.zeros(cols, dtype=np.float64)
    row_sum = np.zeros(rows, dtype=np.float64)
    col_sum = np.zeros(cols, dtype=np.float64)
    uniform_row = np.full(rows, 1.0 / rows)
    uniform_col = np.full(cols, 1.0 / cols)
    for _ in range(iterations):
        row_positive = np.maximum(row_regret, 0.0)
        col_positive = np.maximum(col_regret, 0.0)
        row = row_positive / row_positive.sum() if row_positive.sum() > epsilon else uniform_row
        col = col_positive / col_positive.sum() if col_positive.sum() > epsilon else uniform_col
        row_sum += row
        col_sum += col
        row_regret += matrix @ col - float(row @ matrix @ col)
        col_regret += -(row @ matrix) + float(row @ matrix @ col)
    row_strategy = row_sum / iterations
    col_strategy = col_sum / iterations
    row_value = float(row_strategy @ matrix @ col_strategy)
    row_exploit = float(np.max(matrix @ col_strategy) - row_value)
    col_exploit = float(row_value - np.min(row_strategy @ matrix))
    return row_strategy, col_strategy, 0.5 * (row_exploit + col_exploit)
