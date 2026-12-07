"""Pending action reconciliation using the existing reader/adapter/action APIs."""
from dataclasses import dataclass


class BattleClockGate:
    """Use observed tick AND time advancement when the raw flag is unreliable.

    Live trace 20261115: the raw running byte becomes false mid-match even
    while both counters continue advancing. It cannot independently gate play.
    End-of-match evidence always takes precedence; first unflagged frame waits
    for a second observation rather than assuming the battle has started.
    """
    def __init__(self):
        self.previous = None

    def allow(self, *, tick, time_ms, running_flag, ended):
        progressed = (self.previous is not None and tick > self.previous[0]
                      and time_ms > self.previous[1])
        self.previous = (tick, time_ms)
        return not ended and tick >= 8 and (running_flag or progressed)


@dataclass
class PendingPlay:
    match_id: str
    played_count: int
    hand: tuple[int, ...]
    slot: int
    sent_at: float
    decision_id: int | None = None
    battle_target: tuple[int, int] | None = None
    expected_scid: int | None = None
    bound_seq: int | None = None
    bound_timeout_tick: int | None = None
    late_logged: bool = False
    queue_disappeared_at: float | None = None


@dataclass
class PendingAbility:
    match_id: str
    slot: int
    deck_idx: int
    unit_eid: int
    charges: int
    cooldown_ms: int
    sent_at: float
    decision_id: int | None = None
    late_logged: bool = False


def reconcile_ability(
    pending,
    *,
    match_id,
    abilities,
    now,
    timeout=2.,
    hold_on_late: bool = False,
    watchdog_timeout: float = 15.,
):
    if pending is None:
        return None
    if match_id!=pending.match_id:return 'timed_out'
    current=next((a for a in abilities or () if a.slot==pending.slot and a.deck_idx==pending.deck_idx),None)
    if current is None:
        # Hero died or lost ability button immediately after casting ability: do not lock mask for 15s!
        if not any(a.deck_idx == pending.deck_idx for a in abilities or ()):
            return 'confirmed_late' if getattr(pending, 'late_logged', False) else 'confirmed'
    else:
        eid_changed = current.unit_eid != pending.unit_eid
        consumed = pending.charges >= 0 and 0 <= current.charges < pending.charges
        cooldown = current.cooldown_ms > pending.cooldown_ms
        if current.state in (7, 10) or consumed or cooldown or eid_changed:
            return 'confirmed_late' if getattr(pending, 'late_logged', False) else 'confirmed'
    elapsed = now - pending.sent_at
    if hold_on_late:
        if elapsed >= watchdog_timeout:
            return 'watchdog_unresolved'
        if elapsed >= timeout and not pending.late_logged:
            pending.late_logged = True
            return 'late'
        return None
    if elapsed>=timeout:return 'timed_out'
    return None


def pending_targets_for(pending, current_hand):
    """Recover the requested battle point only for the same deck card.

    This is command context from the local sender, not a newly read server
    position. The adapter only applies it to a matching server pending command.
    """
    targets = [None] * 4
    if not isinstance(pending,PendingPlay) or pending.battle_target is None:
        return tuple(targets)
    deck_index = pending.hand[pending.slot]
    if deck_index in current_hand:
        targets[list(current_hand).index(deck_index)] = pending.battle_target
    return tuple(targets)


def reconcile_play(
    pending,
    *,
    match_id,
    played_count,
    hand,
    now,
    timeout=2.,
    pending_commands=None,
    hold_on_late: bool = False,
    watchdog_timeout: float = 15.,
):
    if pending is None:
        return None
    if match_id != pending.match_id:
        return 'timed_out'
    # Bind native game command sequence when the card enters the server queue.
    # Neither queue disappearance nor timeout_tick alone proves rejection because
    # hand rotation & played_count can commit several frames later under lag.
    if pending_commands is not None:
        expected_deck_idx = pending.hand[pending.slot]
        if pending.bound_seq is None:
            for cmd in pending_commands:
                if getattr(cmd, 'is_ability', False):
                    continue
                if getattr(cmd, 'deck_idx', None) != expected_deck_idx:
                    continue
                if pending.expected_scid is not None and getattr(cmd, 'card_scid', None) != pending.expected_scid:
                    continue
                pending.bound_seq = int(cmd.seq)
                pending.bound_timeout_tick = int(cmd.timeout_tick)
                pending.queue_disappeared_at = None
                break
        else:
            matched = next((c for c in pending_commands if int(getattr(c, 'seq', -1)) == pending.bound_seq), None)
            if matched is not None:
                pending.bound_timeout_tick = int(matched.timeout_tick)
                pending.queue_disappeared_at = None
            elif pending.queue_disappeared_at is None:
                pending.queue_disappeared_at = float(now)

    # Count alone does not identify this command. Require the expected slot
    # to rotate too; external manual play must be absent during model control.
    if played_count == pending.played_count+1 and hand[pending.slot] != pending.hand[pending.slot]:
        return 'confirmed_late' if getattr(pending, 'late_logged', False) else 'confirmed'
    elapsed = now - pending.sent_at
    if hold_on_late:
        if elapsed >= watchdog_timeout:
            return 'watchdog_unresolved'
        if elapsed >= timeout and not pending.late_logged:
            pending.late_logged = True
            return 'late'
        return None
    if elapsed >= timeout:
        return 'timed_out'
    return None
