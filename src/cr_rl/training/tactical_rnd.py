"""Tactical-Feature Random Network Distillation (RND) for Clash Royale PPO Exploration.

Implements Burda et al. (2019) *Exploration by Random Network Distillation* with four domain-specific
safeguards tailored to real-time strategy / card-game self-play:

1. **Frozen Tactical Feature Projection** ``z_t = h_frozen(s_t)`` (184 dims, zero trainable weights):
   - **Strictly invariant** to game clock / ticks (anti-stalling), own/enemy tower HP loss (anti-throwing),
     static deck / hand / seen-card IDs (anti-deck-lottery novelty), projectiles, and sub-zone coordinate
     jitter within coarse ``3 x 4`` arena zones (``6 x 8 = 48`` tiles per zone).
   - **Explicitly sensitive** to elixir economy & banking differentials, active non-tower buildings
     (e.g. Elixir Collector & center defensive structures), buffed / Raged multi-unit pushes
     (distinguishing troop-synergy buffs from empty-board wasted spells), coarse ``3 x 4`` multi-lane /
     center-kite spatial formations, and hashed co-occurrences of active on-board unit archetypes.
2. **Zero Interference with E4 Multi-Head Critic Backbone**:
   - Uses a permanently frozen small MLP Target ``f(z_{t+1})``, a trained Predictor ``g_psi(z_{t+1})``
     (with ``update_proportion = 0.25`` random frame subsampling), and an **independent small RND Value
     Network** ``V_int(z_t)`` trained strictly on intrinsic GAE returns (``gamma_int = 0.99``,
     ``lambda_int = 0.95``). Extrinsic Critic targets ``seg["returns"]`` are 100% untouched.
3. **Scale-Invariant Advantage-Std Ratio Calibration** (``rho in {0.02, 0.05, 0.10}``):
   - Standardizes ``A_RND`` over ``actor_mask`` eligible frames and scales by ``rho * Std(A_ext)`` before
     PPO advantage normalization so ``Std(beta * A_RND) / Std(A_ext) == rho`` holds exactly at every update.
4. **Atomic Checkpoint Persistence** (``tactical_rnd_state.pt``):
   - Persists frozen Target ``f``, Predictor ``g_psi``, Value ``V_int``, optimizers, and running observation /
     intrinsic-return normalizers across checkpoint resumes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.training.advantages import compute_gae

TACTICAL_RND_DIM = 184
_N_ZONES_X = 3
_N_ZONES_Y = 4
_N_ZONES = _N_ZONES_X * _N_ZONES_Y  # 12 coarse zones (6x8 = 48 tiles each)
_ZONE_CHANNELS = 5
_SKETCH_BUCKETS = 24


class RunningMeanStd:
    """Welford parallel running mean and variance tracker."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4, device: torch.device | str = "cpu"):
        self.mean = torch.zeros(shape, dtype=torch.float64, device=device)
        self.var = torch.ones(shape, dtype=torch.float64, device=device)
        self.count = float(epsilon)

    def to(self, device: torch.device | str) -> RunningMeanStd:
        self.mean = self.mean.to(device=device)
        self.var = self.var.to(device=device)
        return self

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x64 = x.detach().to(dtype=torch.float64, device=self.mean.device)
        if x64.ndim == 1 and self.mean.ndim == 0:
            batch_mean = x64.mean()
            batch_var = x64.var(unbiased=False)
            batch_count = float(x64.shape[0])
        else:
            batch_mean = x64.mean(dim=0)
            batch_var = x64.var(dim=0, unbiased=False)
            batch_count = float(x64.shape[0])
        if batch_count <= 0:
            return
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = (m2 / tot_count).clamp_min(1e-8)
        self.count = tot_count

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        mean = self.mean.to(dtype=torch.float32, device=x.device)
        std = torch.sqrt(self.var.to(dtype=torch.float32, device=x.device) + 1e-5)
        out = (x - mean) / std
        return out.clamp(-float(clip), float(clip)) if clip > 0 else out

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.detach().cpu(),
            "var": self.var.detach().cpu(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        dev = self.mean.device
        self.mean = state["mean"].to(dtype=torch.float64, device=dev)
        self.var = state["var"].to(dtype=torch.float64, device=dev)
        self.count = float(state["count"])


@torch.no_grad()
def extract_tactical_rnd_features(
    raw_obs: torch.Tensor,
    enemy_priv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic frozen projection ``z_t = h_frozen(s_t)`` -> ``[N, 184]`` float32.

    ``raw_obs`` has shape ``[N, 7024]`` (SchemaV4 int32 flat observation).
    ``enemy_priv`` optionally has shape ``[N, >=1]`` where column 0 is opponent ``H_ELIXIR``.
    """
    if raw_obs.ndim != 2 or raw_obs.shape[1] < S.HEADER_INTS:
        raise ValueError(f"Expected raw_obs shape [N, >={S.HEADER_INTS}], got {tuple(raw_obs.shape)}")
    n = raw_obs.shape[0]
    device = raw_obs.device
    if n == 0:
        return torch.zeros((0, TACTICAL_RND_DIM), dtype=torch.float32, device=device)

    hdr = raw_obs[:, : S.HEADER_INTS]
    # 1. Elixir & Macro-Economy Block (8 dims) — zero clock, zero tower HP, zero deck IDs!
    own_elx = (hdr[:, S.H_ELIXIR].float() / 100000.0).clamp(0.0, 1.0)
    own_res = (hdr[:, S.H_ELIXIR_RESERVED].float() / 100000.0).clamp(0.0, 1.0)
    if enemy_priv is not None and enemy_priv.numel() > 0 and enemy_priv.shape[0] == n:
        ene_elx = (enemy_priv[:, 0].to(device=device).float() / 100000.0).clamp(0.0, 1.0)
    else:
        ene_elx = torch.full_like(own_elx, 0.5)
    elx_diff = own_elx - ene_elx
    econ_feats = torch.stack(
        [
            own_elx,
            own_res,
            ene_elx,
            elx_diff,
            (own_elx >= 0.60).float(),
            (own_elx >= 0.85).float(),
            (elx_diff >= 0.20).float(),
            (elx_diff >= 0.40).float(),
        ],
        dim=-1,
    )  # [N, 8]

    ent_bytes = raw_obs.shape[1] - S.HEADER_INTS
    max_ent = min(S.MAX_ENTITIES, ent_bytes // S.ENTITY_INTS)
    if max_ent <= 0:
        return torch.cat([econ_feats, torch.zeros((n, TACTICAL_RND_DIM - 8), dtype=torch.float32, device=device)], dim=-1)

    ents = raw_obs[:, S.HEADER_INTS : S.HEADER_INTS + max_ent * S.ENTITY_INTS].view(n, max_ent, S.ENTITY_INTS)
    ent_cnt = hdr[:, S.H_ENTITY_COUNT].clamp(0, max_ent).unsqueeze(1)  # [N, 1]
    slot_idx = torch.arange(max_ent, device=device).unsqueeze(0)  # [1, M]
    in_range = slot_idx < ent_cnt

    kind = ents[:, :, S.E_KIND]
    # Strictly exclude KIND_TOWER (2) and KIND_PROJECTILE (3): only deployed Characters/Buildings (1) & Area Spells (4)!
    is_char = in_range & (kind == S.KIND_CHARACTER)
    is_area = in_range & (kind == S.KIND_AREA)
    active = is_char | is_area

    side = ents[:, :, S.E_SIDE].clamp(0, 1).long()  # 0 = own, 1 = enemy
    flags = ents[:, :, S.E_FLAGS]
    is_bldg = is_char & ((flags & S.F_BUILDING) != 0)
    is_troop = is_char & (~is_bldg)
    is_air = is_troop & ((flags & S.F_AIR) != 0)

    hp = ents[:, :, S.E_HP].clamp_min(0).float() * is_char.float()
    max_hp = ents[:, :, S.E_MAX_HP].clamp_min(1).float()
    is_heavy = is_troop & (max_hp >= 2200.0)

    buff_cnt = ents[:, :, S.E_BUFF_COUNT]
    spd_pct = ents[:, :, S.E_SPEED_PERCENT]
    hspd_pct = ents[:, :, S.E_HIT_SPEED_PERCENT]
    is_buffed_troop = is_troop & ((buff_cnt > 0) | (spd_pct > 105) | (hspd_pct > 105))
    is_buff_or_spell = is_buffed_troop | is_area

    # 2. Coarse 3x4 Arena Zone Grid x Side (2 * 12 * 5 = 120 dims; 6x8 = 48 tiles per zone -> sub-tile jitter invariant!)
    zx = torch.div(ents[:, :, S.E_X].clamp(0, S.WIDTH_UNITS - 1), S.WIDTH_UNITS // _N_ZONES_X, rounding_mode="floor").clamp(0, _N_ZONES_X - 1)
    zy = torch.div(ents[:, :, S.E_Y].clamp(0, S.HEIGHT_UNITS - 1), S.HEIGHT_UNITS // _N_ZONES_Y, rounding_mode="floor").clamp(0, _N_ZONES_Y - 1)
    cell_idx = (side * _N_ZONES + zy * _N_ZONES_X + zx).long()  # [N, M] in [0, 23]

    n_cells = 2 * _N_ZONES  # 24
    c_troop = torch.zeros((n, n_cells), dtype=torch.float32, device=device)
    c_hp = torch.zeros((n, n_cells), dtype=torch.float32, device=device)
    c_bldg_hp = torch.zeros((n, n_cells), dtype=torch.float32, device=device)
    c_buff = torch.zeros((n, n_cells), dtype=torch.float32, device=device)
    c_heavy_air = torch.zeros((n, n_cells), dtype=torch.float32, device=device)

    c_troop.scatter_add_(1, cell_idx, is_troop.float())
    c_hp.scatter_add_(1, cell_idx, hp * (1.0 / 2000.0) * is_troop.float())
    c_bldg_hp.scatter_add_(1, cell_idx, hp * (1.0 / 1000.0) * is_bldg.float())
    c_buff.scatter_add_(1, cell_idx, is_buff_or_spell.float())
    c_heavy_air.scatter_add_(1, cell_idx, is_heavy.float() + 0.5 * is_air.float())

    zone_feats = torch.stack(
        [
            torch.log1p(c_troop),
            torch.log1p(c_hp),
            torch.log1p(c_bldg_hp),
            torch.log1p(c_buff),
            torch.log1p(c_heavy_air),
        ],
        dim=-1,
    ).reshape(n, n_cells * _ZONE_CHANNELS)  # [N, 120]

    # 3. Macro Synergy & Cross-Term Block (8 dims)
    own_mask_f = (side == 0).float()
    ene_mask_f = (side == 1).float()
    own_bldg_cnt = (is_bldg.float() * own_mask_f).sum(dim=1)
    own_bldg_econ_syn = own_bldg_cnt * elx_diff.clamp(-0.5, 1.0)
    own_buff_troop_cnt = torch.log1p((is_buffed_troop.float() * own_mask_f).sum(dim=1))
    # Wasting Rage on empty ground yields 0 here; Raging a real push scales with buffed troop HP!
    own_buff_hp_syn = torch.log1p((hp * is_buffed_troop.float() * own_mask_f).sum(dim=1) / 1500.0)

    # Center-zone kiting / pull: own entity in center-front (zy in {0,1}, zx==1) while enemy push is on own half
    own_center_def = c_troop[:, 1] + c_troop[:, 4] + c_bldg_hp[:, 1] + c_bldg_hp[:, 4]
    ene_on_own_half_hp = c_hp[:, 12:18].sum(dim=1)
    center_pull_syn = torch.log1p(own_center_def * ene_on_own_half_hp)

    # Split-lane pressure: own HP on left lane (zx==0) AND right lane (zx==2) simultaneously
    own_left_lane_hp = c_hp[:, 0::3][:, :4].sum(dim=1)
    own_right_lane_hp = c_hp[:, 2::3][:, :4].sum(dim=1)
    split_lane_syn = torch.log1p(torch.minimum(own_left_lane_hp, own_right_lane_hp))

    own_tot_hp = (hp * own_mask_f).sum(dim=1) / 2000.0
    ene_tot_hp = (hp * ene_mask_f).sum(dim=1) / 2000.0
    combat_intensity = torch.log1p(own_tot_hp * ene_tot_hp)
    hp_balance = torch.tanh((own_tot_hp - ene_tot_hp) / 3.0)

    synergy_feats = torch.stack(
        [
            torch.log1p(own_bldg_cnt),
            own_bldg_econ_syn,
            own_buff_troop_cnt,
            own_buff_hp_syn,
            center_pull_syn,
            split_lane_syn,
            combat_intensity,
            hp_balance,
        ],
        dim=-1,
    )  # [N, 8]

    # 4. Frozen Signed Count-Sketch of Active Deployed Board Unit Archetypes (2 * 24 = 48 dims)
    row_id = ents[:, :, S.E_ROW].clamp_min(0).long()
    bucket = torch.remainder(row_id * 2654435761, _SKETCH_BUCKETS) + side * _SKETCH_BUCKETS  # [N, M] in [0, 47]
    sign = 1.0 - 2.0 * torch.remainder(row_id * 11400714819323198485 % 2147483647, 2).float()
    weight = (torch.sqrt((hp / 1500.0).clamp(0.0, 9.0)) * is_char.float() + 0.5 * is_area.float()) * active.float()
    sketch = torch.zeros((n, 2 * _SKETCH_BUCKETS), dtype=torch.float32, device=device)
    sketch.scatter_add_(1, bucket, sign * weight)
    sketch_feats = torch.tanh(sketch * 0.5)  # [N, 48]

    out = torch.cat([econ_feats, zone_feats, synergy_feats, sketch_feats], dim=-1)
    assert out.shape == (n, TACTICAL_RND_DIM)
    return out


def _ortho_mlp(sizes: tuple[int, ...], *, final_gain: float = 1.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        is_last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, gain=final_gain if is_last else math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not is_last:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class TacticalRNDModule(nn.Module):
    """Self-contained Tactical-Feature RND + Independent RND Value Network (zero E4 Critic coupling)."""

    def __init__(
        self,
        *,
        in_dim: int = TACTICAL_RND_DIM,
        hidden_dim: int = 384,
        out_dim: int = 128,
        gamma_int: float = 0.99,
        gae_lambda_int: float = 0.95,
        predictor_lr: float = 1e-4,
        value_lr: float = 3e-4,
        update_proportion: float = 0.25,
        opt_epochs: int = 4,
        minibatch_size: int = 2048,
        seed: int = 20261210,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.gamma_int = float(gamma_int)
        self.gae_lambda_int = float(gae_lambda_int)
        self.update_proportion = float(update_proportion)
        self.opt_epochs = max(1, int(opt_epochs))
        self.minibatch_size = max(128, int(minibatch_size))
        self.device_obj = torch.device(device)

        # Seed Target & Predictor deterministically so different RND ratios share identical random Target f!
        cpu_state = torch.random.get_rng_state()
        torch.manual_seed(int(seed))
        self.target_net = _ortho_mlp((self.in_dim, self.hidden_dim, self.hidden_dim, self.out_dim), final_gain=math.sqrt(2.0))
        self.predictor_net = _ortho_mlp((self.in_dim, 512, 512, self.hidden_dim, self.out_dim), final_gain=math.sqrt(2.0))
        self.value_net = _ortho_mlp((self.in_dim, 512, 256, 1), final_gain=0.1)
        torch.random.set_rng_state(cpu_state)

        for p in self.target_net.parameters():
            p.requires_grad_(False)
        self.target_net.eval()

        self.to(self.device_obj)
        self.obs_rms = RunningMeanStd(shape=(self.in_dim,), device=self.device_obj)
        self.ret_rms = RunningMeanStd(shape=(), device=self.device_obj)
        self.predictor_opt = torch.optim.Adam(self.predictor_net.parameters(), lr=float(predictor_lr))
        self.value_opt = torch.optim.Adam(self.value_net.parameters(), lr=float(value_lr))
        self.updates_seen = 0

    @torch.no_grad()
    def intrinsic_error(self, norm_z_next: torch.Tensor) -> torch.Tensor:
        if norm_z_next.numel() == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self.device_obj)
        tgt = self.target_net(norm_z_next)
        pred = self.predictor_net(norm_z_next)
        return (tgt - pred).square().mean(dim=-1)

    @torch.no_grad()
    def intrinsic_value(self, norm_z: torch.Tensor) -> torch.Tensor:
        if norm_z.numel() == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self.device_obj)
        return self.value_net(norm_z).squeeze(-1)

    def process_segments_and_update(
        self,
        segments: list[dict[str, Any]],
        *,
        rng: np.random.Generator | None = None,
        train_networks: bool = True,
    ) -> dict[str, float]:
        """Compute per-segment ``_rnd_raw_adv`` via independent ``V_int`` + ``GAE(gamma_int, lambda_int)``
        and update ``RNDPredictorNet`` + ``RNDValueNet`` without touching extrinsic ``E4`` Critic.
        """
        dev = self.device_obj
        nonempty = [i for i, s in enumerate(segments) if len(s.get("raw_obs", ())) > 0]
        if not nonempty:
            return {"rnd_active": 0.0}

        # 1. Extract z_t and z_{t+1} on GPU for all segments in batched chunks
        flat_cur_raw: list[np.ndarray] = []
        flat_cur_ep: list[np.ndarray] = []
        seg_slices: list[tuple[int, int, int]] = []
        boot_raw_list: list[np.ndarray] = []
        boot_ep_list: list[np.ndarray] = []
        boot_seg_map: dict[int, int] = {}

        cursor = 0
        has_ep = all(segments[i].get("enemy_priv") is not None for i in nonempty)
        ep_dim = int(segments[nonempty[0]]["enemy_priv"].shape[1]) if has_ep else 1
        for i in nonempty:
            seg = segments[i]
            ro = np.asarray(seg["raw_obs"], dtype=np.int32)
            tl = ro.shape[0]
            flat_cur_raw.append(ro)
            if has_ep:
                flat_cur_ep.append(np.asarray(seg["enemy_priv"], dtype=np.int32))
            seg_slices.append((i, cursor, cursor + tl))
            cursor += tl
            if seg.get("bootstrap_raw") is not None:
                boot_seg_map[i] = len(boot_raw_list)
                boot_raw_list.append(np.asarray(seg["bootstrap_raw"], dtype=np.int32)[None, :])
                if has_ep and seg.get("bootstrap_enemy_priv") is not None:
                    boot_ep_list.append(np.asarray(seg["bootstrap_enemy_priv"], dtype=np.int32)[None, :])
                elif has_ep:
                    boot_ep_list.append(np.full((1, ep_dim), 50000, dtype=np.int32))

        all_raw_np = np.concatenate(flat_cur_raw, axis=0)
        all_ep_np = np.concatenate(flat_cur_ep, axis=0) if has_ep else None
        total_n = all_raw_np.shape[0]

        z_chunks: list[torch.Tensor] = []
        chunk_sz = 16384
        for st in range(0, total_n, chunk_sz):
            ed = min(total_n, st + chunk_sz)
            ro_t = torch.as_tensor(all_raw_np[st:ed], dtype=torch.int32, device=dev)
            ep_t = torch.as_tensor(all_ep_np[st:ed], dtype=torch.int32, device=dev) if all_ep_np is not None else None
            z_chunks.append(extract_tactical_rnd_features(ro_t, ep_t))
        z_all = torch.cat(z_chunks, dim=0)  # [total_n, D]

        z_boot: torch.Tensor | None = None
        if boot_raw_list:
            br_t = torch.as_tensor(np.concatenate(boot_raw_list, axis=0), dtype=torch.int32, device=dev)
            be_t = torch.as_tensor(np.concatenate(boot_ep_list, axis=0), dtype=torch.int32, device=dev) if (has_ep and boot_ep_list) else None
            z_boot = extract_tactical_rnd_features(br_t, be_t)

        # Build valid mask for running observation statistics
        valid_flags = np.concatenate(
            [np.asarray(segments[i].get("valid", np.ones(ed - st, dtype=bool)), dtype=bool) for i, st, ed in seg_slices],
            axis=0,
        )
        valid_t = torch.as_tensor(valid_flags, dtype=torch.bool, device=dev)
        if valid_t.any():
            self.obs_rms.update(z_all[valid_t])

        norm_z_all = self.obs_rms.normalize(z_all, clip=5.0)
        norm_z_boot = self.obs_rms.normalize(z_boot, clip=5.0) if z_boot is not None else None

        with torch.no_grad():
            v_int_all = self.intrinsic_value(norm_z_all)
            v_int_boot = self.intrinsic_value(norm_z_boot) if norm_z_boot is not None else None

        # 2. Build next-state tactical features & raw intrinsic errors on valid non-terminal transitions
        pred_train_z_next: list[torch.Tensor] = []
        val_train_z_cur: list[torch.Tensor] = []
        val_train_targets: list[torch.Tensor] = []

        seg_raw_errs: dict[int, torch.Tensor] = {}
        seg_trans_valid: dict[int, torch.Tensor] = {}
        disc_ret_samples: list[torch.Tensor] = []

        pump_board_errs: list[torch.Tensor] = []
        rage_board_errs: list[torch.Tensor] = []

        for i, st, ed in seg_slices:
            seg = segments[i]
            tl = ed - st
            nz_seg = norm_z_all[st:ed]
            raw_z_seg = z_all[st:ed]
            term_np = np.asarray(seg["terminated"], dtype=bool)
            dones_np = (
                np.asarray(seg["dones"], dtype=bool)
                if "dones" in seg
                else np.logical_or(term_np, np.asarray(seg.get("truncated", False), dtype=bool))
            )
            val_np = np.asarray(seg.get("valid", np.ones(tl, dtype=bool)), dtype=bool)

            nz_next = torch.zeros_like(nz_seg)
            raw_z_next = torch.zeros_like(raw_z_seg)
            has_next = np.zeros(tl, dtype=bool)
            if tl > 1:
                nz_next[:-1] = nz_seg[1:]
                raw_z_next[:-1] = raw_z_seg[1:]
                has_next[:-1] = val_np[:-1] & val_np[1:] & (~dones_np[:-1])
            if i in boot_seg_map and norm_z_boot is not None and z_boot is not None and val_np[-1] and (not term_np[-1]):
                b_idx = boot_seg_map[i]
                nz_next[-1] = norm_z_boot[b_idx]
                raw_z_next[-1] = z_boot[b_idx]
                has_next[-1] = True

            has_next_t = torch.as_tensor(has_next, dtype=torch.bool, device=dev)
            err_1d = torch.zeros((tl,), dtype=torch.float32, device=dev)
            if has_next_t.any():
                err_active = self.intrinsic_error(nz_next[has_next_t])
                err_1d[has_next_t] = err_active
                pred_train_z_next.append(nz_next[has_next_t])

                # Track tactical-subspace novelty: active own building (synergy idx 8+120+0 = 128) & buffed own troops (idx 131)
                rz_act = raw_z_next[has_next_t]
                has_own_bldg = rz_act[:, 128] > 0.1
                has_own_buff = rz_act[:, 131] > 0.1
                if has_own_bldg.any():
                    pump_board_errs.append(err_active[has_own_bldg])
                if has_own_buff.any():
                    rage_board_errs.append(err_active[has_own_buff])

            seg_raw_errs[i] = err_1d
            seg_trans_valid[i] = has_next_t

            # Compute discounted intrinsic error stream to update ret_rms (Burda et al. 2019)
            running_r = 0.0
            disc_arr = np.zeros(tl, dtype=np.float32)
            err_cpu = err_1d.detach().cpu().numpy()
            for t in range(tl - 1, -1, -1):
                if dones_np[t]:
                    running_r = 0.0
                running_r = float(err_cpu[t]) + self.gamma_int * running_r
                disc_arr[t] = running_r
            if val_np.any():
                disc_ret_samples.append(torch.as_tensor(disc_arr[val_np], dtype=torch.float32, device=dev))

        if disc_ret_samples:
            self.ret_rms.update(torch.cat(disc_ret_samples, dim=0))

        ret_std = float(torch.sqrt(self.ret_rms.var + 1e-6).item())
        inv_scale = 1.0 / max(ret_std, 1e-4)

        # 3. Normalize & clip intrinsic rewards [0, 5.0] and run separate Intrinsic GAE (gamma_int, gae_lambda_int)
        all_norm_rew: list[torch.Tensor] = []
        all_v_pred: list[np.ndarray] = []
        all_v_targ: list[np.ndarray] = []

        for s_idx, seg in enumerate(segments):
            if len(seg.get("raw_obs", ())) == 0:
                seg["_rnd_raw_adv"] = np.zeros(0, dtype=np.float32)
                continue
        for i, st, ed in seg_slices:
            seg = segments[i]
            tl = ed - st
            r_int = (seg_raw_errs[i] * inv_scale).clamp(0.0, 5.0)
            v_seg = v_int_all[st:ed]
            term_t = torch.as_tensor(np.asarray(seg["terminated"], dtype=np.float32), dtype=torch.float32, device=dev)
            dones_np = (
                np.asarray(seg["dones"], dtype=np.float32)
                if "dones" in seg
                else np.logical_or(seg["terminated"], seg.get("truncated", False)).astype(np.float32)
            )
            dones_t = torch.as_tensor(dones_np, dtype=torch.float32, device=dev)
            if i in boot_seg_map and v_int_boot is not None and (not bool(seg["terminated"][-1])):
                last_v = v_int_boot[boot_seg_map[i]].view(1)
            else:
                last_v = torch.zeros((1,), dtype=torch.float32, device=dev)
            next_v = torch.cat([v_seg[1:], last_v], dim=0)

            step_ticks_t = (
                torch.as_tensor(seg["step_ticks"], dtype=torch.float32, device=dev).unsqueeze(-1)
                if "step_ticks" in seg
                else None
            )
            adv_int, ret_int = compute_gae(
                r_int.unsqueeze(-1),
                v_seg.unsqueeze(-1),
                term_t.unsqueeze(-1),
                last_v,
                gamma=self.gamma_int,
                gae_lambda=self.gae_lambda_int,
                next_values=next_v.unsqueeze(-1),
                episode_ends=dones_t.unsqueeze(-1),
                step_ticks=step_ticks_t,
                reference_ticks=int(seg.get("decision_ticks", 8)),
            )
            seg["_rnd_raw_adv"] = adv_int[:, 0].detach().cpu().numpy().astype(np.float32)

            val_mask_np = np.asarray(seg.get("valid", np.ones(tl, dtype=bool)), dtype=bool)
            learner_np = np.asarray(seg.get("learner_mask", np.ones(tl, dtype=bool)), dtype=bool)
            elig_t = torch.as_tensor(val_mask_np & learner_np, dtype=torch.bool, device=dev)
            if elig_t.any():
                all_norm_rew.append(r_int[elig_t])
                val_train_z_cur.append(norm_z_all[st:ed][elig_t])
                val_train_targets.append(ret_int[:, 0][elig_t].detach())
                all_v_pred.append(v_seg[elig_t].detach().cpu().numpy())
                all_v_targ.append(ret_int[:, 0][elig_t].detach().cpu().numpy())

        # 4. Update RNDPredictorNet (with update_proportion subsampling) & independent RNDValueNet
        pred_loss_val = 0.0
        val_loss_val = 0.0
        if train_networks and pred_train_z_next and val_train_z_cur:
            self.predictor_net.train()
            self.value_net.train()
            z_next_cat = torch.cat(pred_train_z_next, dim=0)
            z_cur_cat = torch.cat(val_train_z_cur, dim=0)
            v_trg_cat = torch.cat(val_train_targets, dim=0)

            n_pred = z_next_cat.shape[0]
            n_val = z_cur_cat.shape[0]
            py_rng = rng if rng is not None else np.random.default_rng(20261210 + self.updates_seen)

            p_losses: list[float] = []
            v_losses: list[float] = []
            for _ in range(self.opt_epochs):
                perm_p = torch.as_tensor(py_rng.permutation(n_pred), dtype=torch.long, device=dev)
                for st_i in range(0, n_pred, self.minibatch_size):
                    mb_idx = perm_p[st_i : st_i + self.minibatch_size]
                    if mb_idx.numel() < 16:
                        continue
                    zb = z_next_cat[mb_idx]
                    with torch.no_grad():
                        tb = self.target_net(zb)
                    pb = self.predictor_net(zb)
                    per_row_mse = (pb - tb).square().mean(dim=-1)
                    if 0.0 < self.update_proportion < 1.0:
                        keep = (torch.rand(per_row_mse.shape, device=dev) < self.update_proportion).float()
                        loss_p = (per_row_mse * keep).sum() / keep.sum().clamp_min(1.0)
                    else:
                        loss_p = per_row_mse.mean()
                    self.predictor_opt.zero_grad(set_to_none=True)
                    loss_p.backward()
                    nn.utils.clip_grad_norm_(self.predictor_net.parameters(), 5.0)
                    self.predictor_opt.step()
                    p_losses.append(float(loss_p.item()))

                perm_v = torch.as_tensor(py_rng.permutation(n_val), dtype=torch.long, device=dev)
                for st_i in range(0, n_val, self.minibatch_size):
                    mb_idx = perm_v[st_i : st_i + self.minibatch_size]
                    if mb_idx.numel() < 16:
                        continue
                    vp = self.value_net(z_cur_cat[mb_idx]).squeeze(-1)
                    loss_v = 0.5 * (vp - v_trg_cat[mb_idx]).square().mean()
                    self.value_opt.zero_grad(set_to_none=True)
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(self.value_net.parameters(), 5.0)
                    self.value_opt.step()
                    v_losses.append(float(loss_v.item()))

            self.predictor_net.eval()
            self.value_net.eval()
            pred_loss_val = float(np.mean(p_losses)) if p_losses else 0.0
            val_loss_val = float(np.mean(v_losses)) if v_losses else 0.0

        self.updates_seen += 1

        all_err_cat = torch.cat([seg_raw_errs[i][seg_trans_valid[i]] for i in seg_raw_errs if seg_trans_valid[i].any()], dim=0) if any(seg_trans_valid[i].any() for i in seg_trans_valid) else torch.zeros((0,), device=dev)
        rnd_val_ev = float("nan")
        if all_v_targ:
            vt = np.concatenate(all_v_targ)
            vp = np.concatenate(all_v_pred)
            v_var = float(np.var(vt))
            if v_var > 1e-8:
                rnd_val_ev = float(1.0 - np.var(vt - vp) / v_var)

        cov_stats = summarize_tactical_state_coverage(z_all[valid_t]) if valid_t.any() else summarize_tactical_state_coverage(z_all[:0])
        return {
            "rnd_active": 1.0,
            "rnd_updates_seen": int(self.updates_seen),
            "rnd_raw_err_mean": round(float(all_err_cat.mean().item()), 6) if all_err_cat.numel() else 0.0,
            "rnd_raw_err_p95": round(float(torch.quantile(all_err_cat, 0.95).item()), 6) if all_err_cat.numel() >= 4 else 0.0,
            "rnd_norm_rew_mean": round(float(torch.cat(all_norm_rew).mean().item()), 5) if all_norm_rew else 0.0,
            "rnd_ret_std": round(ret_std, 6),
            "rnd_pred_loss": round(pred_loss_val, 6),
            "rnd_val_loss": round(val_loss_val, 6),
            "rnd_val_ev": round(rnd_val_ev, 4) if math.isfinite(rnd_val_ev) else 0.0,
            "rnd_pump_board_err": round(float(torch.cat(pump_board_errs).mean().item()), 6) if pump_board_errs else 0.0,
            "rnd_rage_board_err": round(float(torch.cat(rage_board_errs).mean().item()), 6) if rage_board_errs else 0.0,
            **cov_stats,
        }

    def state_payload(self) -> dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "gamma_int": self.gamma_int,
            "gae_lambda_int": self.gae_lambda_int,
            "updates_seen": int(self.updates_seen),
            "target_net": {k: v.detach().cpu() for k, v in self.target_net.state_dict().items()},
            "predictor_net": {k: v.detach().cpu() for k, v in self.predictor_net.state_dict().items()},
            "value_net": {k: v.detach().cpu() for k, v in self.value_net.state_dict().items()},
            "predictor_opt": self.predictor_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "ret_rms": self.ret_rms.state_dict(),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        torch.save(self.state_payload(), tmp)
        tmp.replace(target)
        return target

    def load_file(self, path: str | Path) -> None:
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.updates_seen = int(state.get("updates_seen", 0))
        self.target_net.load_state_dict(state["target_net"])
        self.predictor_net.load_state_dict(state["predictor_net"])
        self.value_net.load_state_dict(state["value_net"])
        self.target_net.to(self.device_obj).eval()
        self.predictor_net.to(self.device_obj).eval()
        self.value_net.to(self.device_obj).eval()
        if "predictor_opt" in state:
            self.predictor_opt.load_state_dict(state["predictor_opt"])
        if "value_opt" in state:
            self.value_opt.load_state_dict(state["value_opt"])
        self.obs_rms.load_state_dict(state["obs_rms"])
        self.ret_rms.load_state_dict(state["ret_rms"])

    def load_cross_generation_memory(
        self,
        path: str | Path,
        *,
        reset_intrinsic_value: bool = True,
        max_obs_rms_count: float = 2_000_000.0,
    ) -> dict[str, Any]:
        """Carry over Target f, Predictor g_psi, and compatible obs_rms across Exploiter generations.

        Preserves exact feature normalization (`obs_rms`) and `target_net` + `predictor_net` so states
        already explored by historical Exploiters have low novelty, while resetting `value_net` & `ret_rms`
        for the newly reset Exploiter's policy distribution.
        """
        state = torch.load(Path(path), map_location="cpu", weights_only=False)
        if int(state.get("in_dim", self.in_dim)) != self.in_dim or int(state.get("out_dim", self.out_dim)) != self.out_dim:
            raise ValueError(
                f"Incompatible RND cross-gen dims: saved ({state.get('in_dim')}, {state.get('out_dim')}) "
                f"vs current ({self.in_dim}, {self.out_dim})"
            )
        self.updates_seen = int(state.get("updates_seen", 0))
        self.target_net.load_state_dict(state["target_net"])
        self.predictor_net.load_state_dict(state["predictor_net"])
        self.target_net.to(self.device_obj).eval()
        self.predictor_net.to(self.device_obj).eval()
        if "predictor_opt" in state:
            self.predictor_opt.load_state_dict(state["predictor_opt"])
        self.obs_rms.load_state_dict(state["obs_rms"])
        if max_obs_rms_count > 0.0 and self.obs_rms.count > max_obs_rms_count:
            self.obs_rms.count = float(max_obs_rms_count)

        if reset_intrinsic_value:
            self.value_net = _ortho_mlp((self.in_dim, 512, 256, 1), final_gain=0.1).to(self.device_obj)
            self.value_net.eval()
            v_lr = float(self.value_opt.param_groups[0]["lr"])
            self.value_opt = torch.optim.Adam(self.value_net.parameters(), lr=v_lr)
            self.ret_rms = RunningMeanStd(shape=(), device=self.device_obj)
        else:
            self.value_net.load_state_dict(state["value_net"])
            self.value_net.to(self.device_obj).eval()
            if "value_opt" in state:
                self.value_opt.load_state_dict(state["value_opt"])
            self.ret_rms.load_state_dict(state["ret_rms"])
        return {
            "loaded_from": str(path),
            "prior_updates_seen": int(self.updates_seen),
            "obs_rms_count": float(self.obs_rms.count),
            "reset_intrinsic_value": bool(reset_intrinsic_value),
        }


def compute_scheduled_rnd_ratio(
    base_ratio: float,
    *,
    update_offset: int,
    total_updates: int,
    warmup_updates: int = 0,
    active_actor_updates: int | None = None,
    decay_mode: str = "constant",
    end_ratio: float = 0.0,
) -> float:
    """Compute effective RND advantage ratio at 0-indexed `update_offset` within an Exploiter cycle.

    Modes:
      - `constant`: always returns `base_ratio`.
      - `step_off`: returns `base_ratio` for the first `active_actor_updates` post-warmup updates
        (and during warmup), then `end_ratio` (typically `0.0` pure extrinsic win/loss sharpening!).
      - `cosine`  : cosine anneals from `base_ratio` to `end_ratio` over `active_actor_updates` post-warmup updates,
        then holds `end_ratio`.
    """
    rho = max(0.0, float(base_ratio))
    rho_end = max(0.0, float(end_ratio))
    if rho <= 0.0 or decay_mode == "constant":
        return rho
    actor_step = int(update_offset) - max(0, int(warmup_updates))
    if actor_step < 0:
        return rho
    post_total = max(1, int(total_updates) - max(0, int(warmup_updates)))
    span = int(active_actor_updates) if (active_actor_updates is not None and int(active_actor_updates) > 0) else max(1, post_total // 2)
    if decay_mode == "step_off":
        return rho if actor_step < span else rho_end
    if decay_mode == "cosine":
        if actor_step >= span:
            return rho_end
        prog = float(actor_step) / float(max(1, span))
        return float(rho_end + 0.5 * (rho - rho_end) * (1.0 + math.cos(math.pi * prog)))
    raise ValueError(f"Unsupported RND decay_mode: {decay_mode!r}")


@torch.no_grad()
def summarize_tactical_state_coverage(z_all: torch.Tensor) -> dict[str, float]:
    """Quantify tactical state coverage and multi-card synergy rates over `[N, 184]` tactical features."""
    if z_all.ndim != 2 or z_all.shape[0] == 0 or z_all.shape[1] < TACTICAL_RND_DIM:
        return {
            "n_frames": 0,
            "unique_zone_formations": 0,
            "zone_formation_entropy": 0.0,
            "active_own_Zones_mean": 0.0,
            "building_present_rate": 0.0,
            "building_econ_synergy_rate": 0.0,
            "buffed_push_synergy_rate": 0.0,
            "center_pull_kite_rate": 0.0,
            "split_lane_pressure_rate": 0.0,
        }
    n = int(z_all.shape[0])
    # Zone troop presence bits across own 12 zones (zone_feats starts at idx 8; stride 5, ch 0 is log1p(c_troop))
    own_zone_troops = z_all[:, 8 : 8 + 12 * _ZONE_CHANNELS : _ZONE_CHANNELS] > 0.10  # [N, 12]
    ene_zone_troops = z_all[:, 8 + 12 * _ZONE_CHANNELS : 8 + 24 * _ZONE_CHANNELS : _ZONE_CHANNELS] > 0.10  # [N, 12]
    bits24 = torch.cat([own_zone_troops, ene_zone_troops], dim=-1).long()  # [N, 24]
    powers = (1 << torch.arange(24, device=z_all.device, dtype=torch.long)).unsqueeze(0)
    hashes = (bits24 * powers).sum(dim=-1)
    _, counts = torch.unique(hashes, return_counts=True)
    probs = counts.float() / float(n)
    ent = float(-(probs * (probs + 1e-12).log()).sum().item())

    # Synergy block starts at idx 128: [own_bldg, bldg_econ_syn, buff_cnt, buff_hp_syn, center_pull, split_lane, combat_int, hp_bal]
    syn = z_all[:, 128:136]
    return {
        "n_frames": n,
        "unique_zone_formations": int(counts.numel()),
        "zone_formation_entropy": round(ent, 4),
        "active_own_zones_mean": round(float(own_zone_troops.float().sum(dim=-1).mean().item()), 4),
        "building_present_rate": round(float((syn[:, 0] > 0.10).float().mean().item()), 5),
        "building_econ_synergy_rate": round(float((syn[:, 1] > 0.05).float().mean().item()), 5),
        "buffed_push_synergy_rate": round(float((syn[:, 3] > 0.15).float().mean().item()), 5),
        "center_pull_kite_rate": round(float((syn[:, 4] > 0.20).float().mean().item()), 5),
        "split_lane_pressure_rate": round(float((syn[:, 5] > 0.20).float().mean().item()), 5),
    }


def blend_extrinsic_and_rnd_advantages(
    flat_ext_adv: torch.Tensor,
    segments: list[dict[str, Any]],
    actor_indices: np.ndarray,
    *,
    rnd_adv_ratio: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine extrinsic GAE advantages and RND intrinsic advantages with exact std ratio ``rho``.

    Over ``actor_indices`` (``actor_mask == True``), computes:
        ``A_total = A_ext + (rho * Std(A_ext)) * ((A_rnd - Mean(A_rnd)) / Std(A_rnd))``
    guaranteeing ``Std(added_rnd_component) / Std(A_ext) == rho`` (e.g. 2%, 5%, 10%) without
    mutating ``seg["returns"]`` (extrinsic Critic targets).
    """
    rho = float(rnd_adv_ratio)
    if rho <= 0.0 or len(actor_indices) < 2 or not any("_rnd_raw_adv" in s for s in segments):
        return flat_ext_adv, {}

    rnd_parts = [
        torch.as_tensor(
            s.get("_rnd_raw_adv", np.zeros(len(s.get("raw_obs", ())), dtype=np.float32)),
            dtype=torch.float32,
            device=flat_ext_adv.device,
        )
        for s in segments
    ]
    flat_rnd = torch.cat(rnd_parts, dim=0)
    if flat_rnd.shape != flat_ext_adv.shape:
        raise ValueError(f"RND advantage shape {tuple(flat_rnd.shape)} != extrinsic {tuple(flat_ext_adv.shape)}")

    idx_t = torch.as_tensor(actor_indices, dtype=torch.long, device=flat_ext_adv.device)
    ext_sub = flat_ext_adv[idx_t]
    rnd_sub = flat_rnd[idx_t]
    ext_std = float(ext_sub.std(unbiased=False).item())
    rnd_mean = float(rnd_sub.mean().item())
    rnd_std = float(rnd_sub.std(unbiased=False).item())
    if ext_std <= 1e-8 or rnd_std <= 1e-8:
        return flat_ext_adv, {
            "rnd_adv_ratio_target": rho,
            "rnd_adv_ratio_achieved": 0.0,
            "rnd_raw_adv_std": rnd_std,
            "rnd_ext_adv_corr": 0.0,
        }

    rnd_unit = (flat_rnd - rnd_mean) / rnd_std
    scale = rho * ext_std
    added = scale * rnd_unit
    combined = flat_ext_adv + added

    achieved_ratio = float(added[idx_t].std(unbiased=False).item() / ext_std)
    ext_centered = ext_sub - ext_sub.mean()
    corr = float((ext_centered * rnd_unit[idx_t]).mean().item() / ext_std)
    return combined, {
        "rnd_adv_ratio_target": round(rho, 5),
        "rnd_adv_ratio_achieved": round(achieved_ratio, 5),
        "rnd_raw_adv_std": round(rnd_std, 6),
        "rnd_scaled_adv_std": round(scale, 6),
        "rnd_ext_adv_corr": round(corr, 5),
    }
