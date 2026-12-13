"""Human-replay prefix warmup + live mid-game RL takeover pool.

Loads dual-seat human match trajectories from a frozen ``crrl-bc-shards-v1``
snapshot (such as ``sparky_plan_b`` or future live-play recordings), extracts
exact opening deck/slot/hand-cycle configurations from ``tick=0``, and samples
mid-game takeover plans (mixing counter-attack trigger points right after an
opponent card deployment with uniform mid-game cutpoints).

During rollout, a lane assigned a ``ReplayStartPlan`` replays the exact human
actions for both seats from ``step=0 .. cut_step-1`` while advancing both the
learner and opponent recurrent KDA/GQA memories. Prefix frames are excluded
from PPO actor and critic losses (``policy_loss_mask=False``,
``critic_loss_mask=False``), and at ``cut_step`` both seats hand over cleanly
to live policies (learner vs league opponent pool) through match termination.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np


PRINCESS_TOWER_GROUP = "King_PrincessTowers"


@dataclass(frozen=True)
class ReplayEpisode:
    """Compact in-memory representation of one dual-seat human replay."""

    shard_index: int
    identity: str
    cohort: str
    deck0: tuple[str, ...]
    deck1: tuple[str, ...]
    slots0: tuple[int, ...]
    slots1: tuple[int, ...]
    hand_order0: tuple[int, ...]
    hand_order1: tuple[int, ...]
    towers: tuple[str, str]
    actions0: np.ndarray  # int32 [T]
    actions1: np.ndarray  # int32 [T]
    preferred_seats: tuple[int, ...]
    counter_cutpoints_seat0: np.ndarray  # int32 sorted valid cut steps for seat 0
    counter_cutpoints_seat1: np.ndarray  # int32 sorted valid cut steps for seat 1
    max_cut_step: int = 0
    seed: int | None = None


@dataclass(frozen=True)
class ReplayStartPlan:
    """Per-lane concrete mid-game takeover schedule for one episode."""

    shard_index: int
    identity: str
    cohort: str
    learner_seat: int
    cut_step: int
    is_counter_cut: bool
    deck0: list[str]
    deck1: list[str]
    slots0: list[int]
    slots1: list[int]
    hand_order0: list[int]
    hand_order1: list[int]
    towers: tuple[str, str]
    actions0: np.ndarray  # int32 [cut_step]
    actions1: np.ndarray  # int32 [cut_step]
    is_late_cut: bool = False
    seed: int | None = None


def _extract_opening_order(
    obs0: np.ndarray,
    header: dict[str, Sequence[int]],
    vocab: Sequence[str],
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...]] | None:
    """Decode deck names, evo/hero slot flags, and exact [hand0..3, queue0..3] deck indices."""
    deck_idx = list(header["deck"])
    slot_idx = list(header["deck_slot"])
    hand_idx = list(header["hand_card"])
    queue_idx = list(header["queue"])
    d_ids = [int(x) for x in obs0[deck_idx]]
    if len(d_ids) != 8 or any(cid < 0 or cid >= len(vocab) for cid in d_ids):
        return None
    if len(set(d_ids)) != 8:
        return None
    hq_ids = [int(x) for x in obs0[hand_idx]] + [int(x) for x in obs0[queue_idx]]
    id_to_pos = {cid: pos for pos, cid in enumerate(d_ids)}
    if len(hq_ids) != 8 or any(cid not in id_to_pos for cid in hq_ids):
        return None
    order = tuple(id_to_pos[cid] for cid in hq_ids)
    if len(set(order)) != 8:
        return None
    deck_names = tuple(str(vocab[cid]) for cid in d_ids)
    slot_flags = tuple(int(x) for x in obs0[slot_idx])
    return deck_names, slot_flags, order


def _find_counter_cutpoints(
    opp_actions: np.ndarray,
    *,
    min_step: int,
    max_step: int,
    reaction_lags: tuple[int, ...] = (1, 2, 3),
) -> np.ndarray:
    """Steps right after the opponent deploys a card, ideal for counter-play training."""
    if max_step < min_step or len(opp_actions) == 0:
        return np.zeros(0, dtype=np.int32)
    plays = np.flatnonzero(opp_actions > 0)
    if len(plays) == 0:
        return np.zeros(0, dtype=np.int32)
    cuts: set[int] = set()
    for p in plays:
        for lag in reaction_lags:
            t = int(p) + int(lag)
            if min_step <= t <= max_step:
                cuts.add(t)
    if not cuts:
        return np.zeros(0, dtype=np.int32)
    return np.asarray(sorted(cuts), dtype=np.int32)


class ReplayStartPool:
    """In-memory index of dual-seat human replays for mid-game RL takeover."""

    def __init__(
        self,
        dataset: str | Path | Sequence[str | Path],
        *,
        schema=None,
        min_steps: int = 35,
        max_steps: int = 560,
        min_tail_steps: int = 30,
        counter_prob: float = 0.60,
        sparky_prob: float = 0.60,
        late_game_prob: float = 0.0,
        late_min_steps: int = 260,
        live_prob: float = 0.35,
        train_only: bool = True,
    ) -> None:
        if isinstance(dataset, (str, Path)):
            raw_parts = [p.strip() for p in str(dataset).split(",") if p.strip()]
            raw_roots = [Path(p) for p in raw_parts]
        else:
            raw_roots = [Path(p) for p in dataset]
        self.roots: list[Path] = []
        for r in raw_roots:
            rp = r.resolve()
            if rp.is_file():
                rp = rp.parent
            self.roots.append(rp)
        if not self.roots:
            raise ValueError("ReplayStartPool requires at least one dataset path")
        self.root = self.roots[0]
        self.min_steps = max(4, int(min_steps))
        self.max_steps = max(self.min_steps, int(max_steps))
        self.min_tail_steps = max(8, int(min_tail_steps))
        self.counter_prob = float(np.clip(counter_prob, 0.0, 1.0))
        self.sparky_prob = float(np.clip(sparky_prob, 0.0, 1.0))
        self.late_game_prob = float(np.clip(late_game_prob, 0.0, 1.0))
        self.late_min_steps = max(self.min_steps, int(late_min_steps))
        self.live_prob = float(np.clip(live_prob, 0.0, 1.0))

        self._schema_ref = schema
        self._train_only = bool(train_only)
        self._last_reload_check = time.monotonic()
        self._manifest_mtimes: dict[Path, int] = {}
        self._load_all_roots()

    def _current_manifest_mtimes(self) -> dict[Path, int]:
        out: dict[Path, int] = {}
        for root_dir in self.roots:
            mp = root_dir / "dataset.manifest.json"
            if mp.is_file():
                try:
                    out[root_dir] = int(mp.stat().st_mtime_ns)
                except OSError:
                    pass
        return out

    def maybe_reload(self, *, check_interval_sec: float = 45.0) -> bool:
        """Hot-reload datasets atomically without restarting training when manifest mtime updates."""
        now = time.monotonic()
        if (now - self._last_reload_check) < check_interval_sec:
            return False
        self._last_reload_check = now
        cur = self._current_manifest_mtimes()
        if cur and cur != self._manifest_mtimes:
            try:
                self._load_all_roots()
                return True
            except Exception:
                return False
        return False

    def _load_all_roots(self) -> None:
        schema = self._schema_ref
        train_only = self._train_only
        new_snapshot_ids: list[str] = []
        new_episodes: list[ReplayEpisode] = []
        new_by_cohort: dict[str, list[ReplayEpisode]] = {}
        new_late_episodes: list[ReplayEpisode] = []
        new_late_by_cohort: dict[str, list[ReplayEpisode]] = {}
        new_live_episodes: list[ReplayEpisode] = []
        new_late_live_episodes: list[ReplayEpisode] = []
        new_non_live_episodes: list[ReplayEpisode] = []
        new_late_non_live_episodes: list[ReplayEpisode] = []
        skipped = 0
        global_shard_idx = 0
        candidate_mtimes = self._current_manifest_mtimes()

        for root_dir in self.roots:
            manifest = json.loads((root_dir / "dataset.manifest.json").read_text(encoding="utf-8"))
            metadata = json.loads((root_dir / manifest["metadata"]).read_text(encoding="utf-8"))
            splits_path = root_dir / "split_registry.json"
            assignments = (
                json.loads(splits_path.read_text(encoding="utf-8")).get("assignments", {})
                if splits_path.is_file()
                else {}
            )
            if metadata.get("decision_ticks") != 8:
                raise ValueError(f"ReplayStartPool requires native 8-tick replay history in {root_dir}")
            header = getattr(schema, "header", None) if schema is not None else None
            if header is None:
                schema_dict = metadata["schema"]
                header = schema_dict.get("header")
            if header is None:
                raise ValueError("ReplayStartPool requires schema.header field mapping (pass schema=env.schema)")
            vocab_raw = metadata["vocabulary"]
            vocab = vocab_raw["names"] if isinstance(vocab_raw, dict) else vocab_raw
            new_snapshot_ids.append(str(manifest.get("snapshot_id", root_dir.name)))

            for shard in manifest["shards"]:
                shard_idx = global_shard_idx
                global_shard_idx += 1
                record = metadata["replays"][shard["replay_offset"]]
                identity = str(record.get("canonical_game_signature", f"shard_{shard_idx}"))
                if train_only and assignments:
                    if assignments.get(identity) != "train":
                        continue
                path = (root_dir / shard["path"]).resolve()
                if not path.is_file():
                    skipped += 1
                    continue
                with np.load(path, allow_pickle=False) as arrays:
                    obs_all = arrays["observations"]
                    acts_all = arrays["actions"]
                    ticks_all = arrays["ticks"]
                    seats_all = arrays["seats"]
                seat_rows = {}
                valid_game = True
                for s in (0, 1):
                    rows = np.flatnonzero(seats_all == s)
                    if len(rows) == 0:
                        valid_game = False
                        break
                    rows = rows[np.argsort(ticks_all[rows], kind="stable")]
                    t_arr = ticks_all[rows]
                    if t_arr[0] != 0 or (len(t_arr) > 1 and not np.all(np.diff(t_arr) == 8)):
                        valid_game = False
                        break
                    seat_rows[s] = rows
                if not valid_game:
                    skipped += 1
                    continue
                t_len = min(len(seat_rows[0]), len(seat_rows[1]))
                acts0 = acts_all[seat_rows[0][:t_len]].astype(np.int32, copy=True)
                acts1 = acts_all[seat_rows[1][:t_len]].astype(np.int32, copy=True)

                # Guard against opponent AFK / give-up tails: if shard carries an explicit
                # pre-giveup `max_cut_step`, honor it; and if `elixir` is in header, clamp
                # before any post-combat >=9.8-elixir AFK tail where a seat stopped playing.
                shard_max_cut = shard.get("max_cut_step")
                if shard_max_cut is not None:
                    max_cut = min(self.max_steps, int(shard_max_cut), t_len - 4)
                else:
                    max_cut = min(self.max_steps, t_len - self.min_tail_steps)

                elix_hdr = header.get("elixir")
                if elix_hdr:
                    e_col = int(elix_hdr[0])
                    for s_chk, a_chk in ((0, acts0), (1, acts1)):
                        p_steps = np.flatnonzero(a_chk > 0)
                        if len(p_steps) == 0:
                            max_cut = -1
                            break
                        last_p = int(p_steps[-1])
                        if (t_len - 1 - last_p) >= 26:
                            el_tail = obs_all[seat_rows[s_chk][last_p + 1 : t_len], e_col]
                            if int((el_tail >= 98000).sum()) >= 10 or (t_len - 1 - last_p) >= 45:
                                max_cut = min(max_cut, last_p + 3)

                if max_cut < self.min_steps:
                    skipped += 1
                    continue

                open0 = _extract_opening_order(obs_all[seat_rows[0][0]], header, vocab)
                open1 = _extract_opening_order(obs_all[seat_rows[1][0]], header, vocab)
                if open0 is None or open1 is None:
                    skipped += 1
                    continue

                # Require at least some real card plays from BOTH seats so AFK games never enter.
                if int((acts0[:max_cut] > 0).sum()) < 1 or int((acts1[:max_cut] > 0).sum()) < 1:
                    skipped += 1
                    continue
                if int((acts0[:max_cut] > 0).sum() + (acts1[:max_cut] > 0).sum()) < 2:
                    skipped += 1
                    continue

                cohort = str(shard.get("cohort") or record.get("cohort") or "general")
                pref_raw = shard.get("selected_seats", [0, 1])
                pref = tuple(int(s) for s in pref_raw if int(s) in (0, 1)) or (0, 1)
                c0 = _find_counter_cutpoints(acts1, min_step=self.min_steps, max_step=max_cut)
                c1 = _find_counter_cutpoints(acts0, min_step=self.min_steps, max_step=max_cut)
                raw_seed = shard.get("seed") if shard.get("seed") is not None else record.get("initial_simulator_seed")
                ep_seed = int(raw_seed) if raw_seed is not None else None
                ep = ReplayEpisode(
                    shard_index=shard_idx,
                    identity=identity,
                    cohort=cohort,
                    deck0=open0[0],
                    deck1=open1[0],
                    slots0=open0[1],
                    slots1=open1[1],
                    hand_order0=open0[2],
                    hand_order1=open1[2],
                    towers=(PRINCESS_TOWER_GROUP, PRINCESS_TOWER_GROUP),
                    actions0=acts0[: max_cut + 4],
                    actions1=acts1[: max_cut + 4],
                    preferred_seats=pref,
                    counter_cutpoints_seat0=c0,
                    counter_cutpoints_seat1=c1,
                    max_cut_step=int(max_cut),
                    seed=ep_seed,
                )
                new_episodes.append(ep)
                new_by_cohort.setdefault(cohort, []).append(ep)
                is_live = cohort.startswith("live")
                if is_live:
                    new_live_episodes.append(ep)
                else:
                    new_non_live_episodes.append(ep)
                if max_cut >= self.late_min_steps:
                    new_late_episodes.append(ep)
                    new_late_by_cohort.setdefault(cohort, []).append(ep)
                    if is_live:
                        new_late_live_episodes.append(ep)
                    else:
                        new_late_non_live_episodes.append(ep)

        if not new_episodes:
            raise ValueError(f"ReplayStartPool found no usable dual-seat replays in {self.roots}")
        self.snapshot_ids = new_snapshot_ids
        self.episodes = new_episodes
        self.by_cohort = new_by_cohort
        self.late_episodes = new_late_episodes
        self.late_by_cohort = new_late_by_cohort
        self.live_episodes = new_live_episodes
        self.late_live_episodes = new_late_live_episodes
        self.non_live_episodes = new_non_live_episodes
        self.late_non_live_episodes = new_late_non_live_episodes
        self.snapshot_id = "+".join(self.snapshot_ids)
        self.skipped_shards = skipped
        self._manifest_mtimes = candidate_mtimes

    @property
    def size(self) -> int:
        return len(self.episodes)

    def summary(self) -> dict[str, object]:
        return {
            "snapshot_id": self.snapshot_id,
            "episodes": len(self.episodes),
            "late_episodes": len(self.late_episodes),
            "live_episodes": len(self.live_episodes),
            "cohorts": {k: len(v) for k, v in sorted(self.by_cohort.items())},
            "skipped_shards": self.skipped_shards,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "counter_prob": self.counter_prob,
            "sparky_prob": self.sparky_prob,
            "late_game_prob": self.late_game_prob,
            "late_min_steps": self.late_min_steps,
            "live_prob": self.live_prob,
        }

    def sample(self, rng: np.random.Generator) -> ReplayStartPlan:
        """Sample a human/live replay episode, seat, and mid/late-game takeover cutpoint."""
        self.maybe_reload()
        want_late = bool(self.late_episodes and float(rng.random()) < self.late_game_prob)
        has_live = bool(self.live_episodes)
        has_non_live = bool(getattr(self, "non_live_episodes", None))
        want_live = bool(has_live and (not has_non_live or float(rng.random()) < self.live_prob))
        cohort_map = self.late_by_cohort if want_late else self.by_cohort

        if want_live:
            loss_pool = cohort_map.get("live_loss")
            win_pool = cohort_map.get("live_win")
            live_fb = self.late_live_episodes if (want_late and self.late_live_episodes) else self.live_episodes
            if loss_pool and win_pool:
                pool = loss_pool if float(rng.random()) < 0.75 else win_pool
            elif loss_pool:
                pool = loss_pool
            elif win_pool:
                pool = win_pool
            else:
                pool = live_fb
        else:
            sparky_pool = cohort_map.get("sparky")
            general_pool = cohort_map.get("general")
            non_live_all = getattr(self, "non_live_episodes", None) or self.episodes
            late_non_live = getattr(self, "late_non_live_episodes", None)
            non_live_fb = late_non_live if (want_late and late_non_live) else non_live_all
            if sparky_pool and general_pool:
                pool = sparky_pool if float(rng.random()) < self.sparky_prob else general_pool
            elif sparky_pool:
                pool = sparky_pool
            elif general_pool:
                pool = general_pool
            else:
                pool = non_live_fb
        ep = pool[int(rng.integers(len(pool)))]

        # On live_loss ("真机错题本"), put learner on our losing seat 90% of the time;
        # on specialist/Sparky replays, 75% on specialist seat and 25% on opposing seat.
        if len(ep.preferred_seats) == 1:
            pref_seat = ep.preferred_seats[0]
            pref_w = 0.90 if ep.cohort == "live_loss" else 0.75
            learner_seat = pref_seat if float(rng.random()) < pref_w else (1 - pref_seat)
        else:
            learner_seat = int(rng.integers(0, 2))

        max_cut = (
            ep.max_cut_step
            if ep.max_cut_step > 0
            else min(self.max_steps, len(ep.actions0) - self.min_tail_steps)
        )
        eff_min = self.late_min_steps if (want_late and max_cut >= self.late_min_steps) else self.min_steps
        counter_cuts = (
            ep.counter_cutpoints_seat0 if learner_seat == 0 else ep.counter_cutpoints_seat1
        )
        if eff_min > self.min_steps and len(counter_cuts) > 0:
            counter_cuts = counter_cuts[counter_cuts >= eff_min]
        is_counter = False
        if len(counter_cuts) > 0 and float(rng.random()) < self.counter_prob:
            cut_step = int(counter_cuts[int(rng.integers(len(counter_cuts)))])
            is_counter = True
        else:
            cut_step = int(rng.integers(eff_min, max_cut + 1))

        return ReplayStartPlan(
            shard_index=ep.shard_index,
            identity=ep.identity,
            cohort=ep.cohort,
            learner_seat=learner_seat,
            cut_step=cut_step,
            is_counter_cut=is_counter,
            is_late_cut=bool(cut_step >= self.late_min_steps),
            deck0=list(ep.deck0),
            deck1=list(ep.deck1),
            slots0=list(ep.slots0),
            slots1=list(ep.slots1),
            hand_order0=list(ep.hand_order0),
            hand_order1=list(ep.hand_order1),
            towers=ep.towers,
            actions0=ep.actions0[:cut_step],
            actions1=ep.actions1[:cut_step],
            seed=ep.seed,
        )
