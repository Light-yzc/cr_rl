"""8-Second Physical Auxiliary Targets (Scheme 1) and Decomposed Multi-Head Rewards (Scheme 2).

Pure NumPy/PyTorch utilities operating directly on raw SchemaV4 simulator trajectories:
  1) `compute_8s_aux_targets(...)` (Scheme 1 — Multi-Task Auxiliary Critic Supervision, Reward Unchanged):
     Extracts exact `H = 20` step (`8.0s`) ground-truth physical outcomes directly from simulator
     trajectories via persistent entity `E_ID` tracking:
       - `unit_alive_8s [T, E_cap]`, `unit_hp_8s [T, E_cap]`, `unit_mask [T, E_cap]`
       - `tower_dmg_8s [T, 6]` (6-tower HP ratio drop over `[t, t+H]`)
       - `elixir_trade_8s [T, 4]` (`own_worth_lost`, `ene_worth_lost`, `net_board_trade`, `net_wealth_delta`)
       - `aux_valid [T]` (True when `t+H < T` or episode terminated before `t+H`, False on truncated tail)
  2) `compute_decomposed_rewards(...)` (Scheme 2 — Multi-Head Value + Multi-Lambda GAE):
     Computes 4 strictly zero-sum reward channels per step:
       - `r_win`: terminal outcome `{-1, 0, +1}`
       - `r_tower`: exact tower/crown potential delta matching `rewards.py` `(0.15, 0.20, 0.15)`
       - `r_combat`: E_ID-matched troop HP/kill elixir exchange `(ene_lost - own_lost) / 10.0`
       - `r_elixir`: conserved total wealth potential delta `gamma * Phi_wealth(s') - Phi_wealth(s)`
"""
from __future__ import annotations

import numpy as np

from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.training.rewards import RewardConfig, tower_potentials


def _extract_live_troops(
    raw_row: np.ndarray,
    schema,
    unit_worth_np: np.ndarray,
    e_cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[int, float, float]]]:
    """Return `(mask, eids, side, worth, hp_frac, id_to_info)` for live `KIND_CHARACTER` entities."""
    h_ints = int(schema.header_ints)
    e_ints = int(schema.entity_ints)
    e_id_c = int(schema.entity["id"])
    e_kind_c = int(schema.entity["kind"])
    e_side_c = int(schema.entity["side"])
    e_row_c = int(schema.entity["row"])
    e_hp_c = int(schema.entity["hp"])
    e_mhp_c = int(schema.entity["max_hp"])
    e_sh_c = int(schema.entity.get("shield", -1))
    e_flg_c = int(schema.entity["flags"])

    n_ent = min(int(raw_row[S.H_ENTITY_COUNT]), e_cap, (len(raw_row) - h_ints) // e_ints)
    mask = np.zeros(e_cap, dtype=bool)
    eids = np.zeros(e_cap, dtype=np.int64)
    sides = np.zeros(e_cap, dtype=np.int8)
    worths = np.zeros(e_cap, dtype=np.float32)
    hp_fracs = np.zeros(e_cap, dtype=np.float32)
    id_map: dict[int, tuple[int, float, float]] = {}

    w_len = len(unit_worth_np)
    for i in range(n_ent):
        at = h_ints + i * e_ints
        if int(raw_row[at + e_kind_c]) != S.KIND_CHARACTER:
            continue
        hp = int(raw_row[at + e_hp_c])
        flg = int(raw_row[at + e_flg_c])
        if hp <= 0 or (flg & S.F_ALIVE) == 0:
            continue
        sh = max(0, int(raw_row[at + e_sh_c])) if e_sh_c >= 0 else 0
        mhp = max(1, int(raw_row[at + e_mhp_c]))
        hpf = float(min(1.5, (hp + sh) / float(mhp)))
        side = int(raw_row[at + e_side_c])
        rid = int(raw_row[at + e_row_c])
        w_idx = rid + 1 if 0 <= rid + 1 < w_len else 0
        ew = float(unit_worth_np[w_idx])
        eid = int(raw_row[at + e_id_c])

        mask[i] = True
        eids[i] = eid
        sides[i] = side
        worths[i] = ew
        hp_fracs[i] = min(1.0, hpf)
        id_map[eid] = (side, ew, min(1.0, hpf))
    return mask, eids, sides, worths, hp_fracs, id_map


def _tower_ratios_6(raw_obs: np.ndarray) -> np.ndarray:
    """Return `[T, 6]` tower HP ratios `(own_L, own_R, own_K, ene_L, ene_R, ene_K)` in `[0, 1]`."""
    cols = (
        (38, 39),  # own_left
        (40, 41),  # own_right
        (36, 37),  # own_king
        (44, 45),  # enemy_left
        (46, 47),  # enemy_right
        (42, 43),  # enemy_king
    )
    out = np.zeros((len(raw_obs), 6), dtype=np.float32)
    for j, (hc, mc) in enumerate(cols):
        hp = np.maximum(raw_obs[:, hc].astype(np.float32), 0.0)
        mhp = raw_obs[:, mc].astype(np.float32)
        out[:, j] = np.where(mhp > 1e-6, np.clip(hp / np.maximum(mhp, 1e-6), 0.0, 1.0), 0.0)
    return out


def compute_8s_aux_targets(
    raw_obs: np.ndarray,
    valid: np.ndarray,
    terminated: np.ndarray,
    schema,
    unit_worth_np: np.ndarray,
    *,
    enemy_priv: np.ndarray | None = None,
    horizon: int = 20,
    e_cap: int = 64,
) -> dict[str, np.ndarray]:
    """Compute exact `H`-step (`8.0s` at `H=20`) multi-task physical labels for one chronological episode."""
    T = len(raw_obs)
    unit_mask = np.zeros((T, e_cap), dtype=bool)
    unit_alive_8s = np.zeros((T, e_cap), dtype=np.float32)
    unit_hp_8s = np.zeros((T, e_cap), dtype=np.float32)
    tower_dmg_8s = np.zeros((T, 6), dtype=np.float32)
    elixir_trade_8s = np.zeros((T, 4), dtype=np.float32)
    aux_valid = np.zeros(T, dtype=bool)

    if T == 0:
        return {
            "unit_mask": unit_mask,
            "unit_alive_8s": unit_alive_8s,
            "unit_hp_8s": unit_hp_8s,
            "tower_dmg_8s": tower_dmg_8s,
            "elixir_trade_8s": elixir_trade_8s,
            "aux_valid": aux_valid,
        }

    is_ep_term = bool(terminated[-1])
    t_ratios = _tower_ratios_6(raw_obs)

    # Pre-extract per-frame troop maps and board wealth
    per_frame_info = []
    own_board_w = np.zeros(T, dtype=np.float32)
    ene_board_w = np.zeros(T, dtype=np.float32)
    for t in range(T):
        m, eids, sides, worths, hpfs, id_map = _extract_live_troops(raw_obs[t], schema, unit_worth_np, e_cap)
        per_frame_info.append((m, eids, sides, worths, hpfs, id_map))
        unit_mask[t] = m
        if m.any():
            eff = worths * (0.35 + 0.65 * hpfs)
            own_board_w[t] = float(eff[m & (sides == 0)].sum())
            ene_board_w[t] = float(eff[m & (sides == 1)].sum())

    own_avail = np.maximum(
        raw_obs[:, S.H_ELIXIR].astype(np.float32) - np.maximum(raw_obs[:, S.H_ELIXIR_RESERVED].astype(np.float32), 0.0),
        0.0,
    ) / float(S.ELIXIR_SCALE)
    if enemy_priv is not None and len(enemy_priv) == T:
        ene_avail = np.maximum(
            enemy_priv[:, 0].astype(np.float32) - np.maximum(enemy_priv[:, 1].astype(np.float32), 0.0),
            0.0,
        ) / float(S.ELIXIR_SCALE)
    else:
        ene_avail = np.maximum(raw_obs[:, S.H_ENEMY_ELIXIR].astype(np.float32), 0.0) / float(S.ELIXIR_SCALE)

    net_wealth = (own_avail + own_board_w) - (ene_avail + ene_board_w)

    for t in range(T):
        if not bool(valid[t]):
            continue
        tf = t + horizon
        if tf < T:
            aux_valid[t] = True
        elif is_ep_term:
            tf = T - 1
            aux_valid[t] = True
        else:
            # Truncated tail within horizon: exclude from 8s supervision
            continue

        tower_dmg_8s[t] = np.clip(t_ratios[t] - t_ratios[tf], 0.0, 1.0)

        m, eids, sides, worths, hpfs, _ = per_frame_info[t]
        fut_map = per_frame_info[tf][5]
        own_lost = 0.0
        ene_lost = 0.0
        idx_live = np.flatnonzero(m)
        for i in idx_live:
            eid = int(eids[i])
            ew = float(worths[i])
            h0 = float(hpfs[i])
            if eid in fut_map:
                unit_alive_8s[t, i] = 1.0
                h1 = float(fut_map[eid][2])
                unit_hp_8s[t, i] = h1
                dh = max(0.0, h0 - h1)
            else:
                unit_alive_8s[t, i] = 0.0
                unit_hp_8s[t, i] = 0.0
                dh = h0
            if int(sides[i]) == 0:
                own_lost += ew * dh
            elif int(sides[i]) == 1:
                ene_lost += ew * dh

        elixir_trade_8s[t, 0] = min(2.5, own_lost / 10.0)
        elixir_trade_8s[t, 1] = min(2.5, ene_lost / 10.0)
        elixir_trade_8s[t, 2] = float(np.clip((ene_lost - own_lost) / 10.0, -2.5, 2.5))
        elixir_trade_8s[t, 3] = float(np.clip((net_wealth[tf] - net_wealth[t]) / 10.0, -2.5, 2.5))

    return {
        "unit_mask": unit_mask,
        "unit_alive_8s": unit_alive_8s,
        "unit_hp_8s": unit_hp_8s,
        "tower_dmg_8s": tower_dmg_8s,
        "elixir_trade_8s": elixir_trade_8s,
        "aux_valid": aux_valid,
    }


def compute_decomposed_rewards(
    raw_obs: np.ndarray,
    terminal_rewards: np.ndarray,
    terminated: np.ndarray,
    schema,
    unit_worth_np: np.ndarray,
    *,
    enemy_priv: np.ndarray | None = None,
    gamma: float = 0.9997,
    reward_cfg: RewardConfig | None = None,
    e_cap: int = 64,
) -> dict[str, np.ndarray]:
    """Compute 4 strictly zero-sum reward channels `(r_win, r_tower, r_combat, r_elixir)` for one episode."""
    T = len(raw_obs)
    if T == 0:
        z = np.zeros(0, dtype=np.float32)
        return {"r_win": z, "r_tower": z, "r_combat": z, "r_elixir": z}

    cfg = reward_cfg or RewardConfig(
        enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0
    )
    r_win = np.asarray(terminal_rewards, dtype=np.float32).copy()
    term_b = np.asarray(terminated, dtype=bool)

    # 1. Exact tower + crown potential delta (zero-sum, matches rewards.py)
    hp_pot, cr_pot = tower_potentials(raw_obs, schema, cfg)
    phi_tower = (hp_pot + cr_pot).astype(np.float64)
    phi_next = np.zeros_like(phi_tower)
    if T > 1:
        phi_next[:-1] = phi_tower[1:]
    r_tower = (float(gamma) * np.where(term_b, 0.0, phi_next) - phi_tower).astype(np.float32)

    # 2. E_ID-matched per-step troop HP/kill elixir trade & conserved wealth potential delta
    maps: list[dict[int, tuple[int, float, float]]] = []
    own_board = np.zeros(T, dtype=np.float64)
    ene_board = np.zeros(T, dtype=np.float64)
    for t in range(T):
        m, _, sides, worths, hpfs, id_map = _extract_live_troops(raw_obs[t], schema, unit_worth_np, e_cap)
        maps.append(id_map)
        if m.any():
            eff = worths * (0.35 + 0.65 * hpfs)
            own_board[t] = float(eff[m & (sides == 0)].sum())
            ene_board[t] = float(eff[m & (sides == 1)].sum())

    r_combat = np.zeros(T, dtype=np.float32)
    for t in range(T - 1):
        if term_b[t]:
            continue
        cur_m = maps[t]
        nxt_m = maps[t + 1]
        own_lost = 0.0
        ene_lost = 0.0
        for eid, (side, ew, h0) in cur_m.items():
            h1 = nxt_m[eid][2] if eid in nxt_m else 0.0
            dh = max(0.0, h0 - h1)
            if dh > 0.0:
                if side == 0:
                    own_lost += ew * dh
                elif side == 1:
                    ene_lost += ew * dh
        r_combat[t] = float(np.clip((ene_lost - own_lost) / 10.0, -1.5, 1.5))

    own_avail = np.maximum(
        raw_obs[:, S.H_ELIXIR].astype(np.float64) - np.maximum(raw_obs[:, S.H_ELIXIR_RESERVED].astype(np.float64), 0.0),
        0.0,
    ) / float(S.ELIXIR_SCALE)
    if enemy_priv is not None and len(enemy_priv) == T:
        ene_avail = np.maximum(
            enemy_priv[:, 0].astype(np.float64) - np.maximum(enemy_priv[:, 1].astype(np.float64), 0.0),
            0.0,
        ) / float(S.ELIXIR_SCALE)
    else:
        ene_avail = np.maximum(raw_obs[:, S.H_ENEMY_ELIXIR].astype(np.float64), 0.0) / float(S.ELIXIR_SCALE)

    phi_wealth = ((own_avail + own_board) - (ene_avail + ene_board)) / 10.0
    phi_w_next = np.zeros_like(phi_wealth)
    if T > 1:
        phi_w_next[:-1] = phi_wealth[1:]
    r_elixir = (float(gamma) * np.where(term_b, 0.0, phi_w_next) - phi_wealth).astype(np.float32)

    return {
        "r_win": r_win,
        "r_tower": r_tower,
        "r_combat": r_combat,
        "r_elixir": r_elixir,
    }
