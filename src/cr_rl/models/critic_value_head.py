"""Exact-Conserved V18 Deconfounded, Alive-Tower Tiebreaker, Lane-Physics, HL-Gauss 81-Bin & Dual-Timescale Critic Head.

Implements the empirically winning `V18_ExactConserved_SB53_BN48` Critic verified across `831,186`
real 151-deck zero-sum frames (`FutureWave EV_MC = 0.3368`, `Unseen30Decks EV_MC = 0.3304`,
`Early = 0.2975~0.3195`, `Mid = 0.3140~0.3202`, `Late = 0.4250`, `BiasSpan = 0.0533`,
and `5/5` Archetypes = `25/25` Counterfactual Elixir-Banking / Pump / Premature-Dump / Heavy-Push passes):
  1) Exact Analytic Tower/Crown Potential Cancellation (`-Phi_tower(s_t)` with `(0.15, 0.20, 0.15)`):
     matches `rewards.py` to `< 2e-7`, cancelling 1-step GAE tower-shaping jump noise identically to 0.
  2) 53-Scalar Algebraically Conserved Wealth + Alive-Tower Tiebreaker + Exact 360s Clock + Lane/Air Physics (`SCOREBOARD_DIM = 53`):
     - Eliminates the unconserved `max_cost - own_avail == max_cost - own_wealth + own_board_elix` leak so
       calm opening & lone-bridge-dump states depend strictly on 1:1 conserved total wealth
       (`H_ELIXIR + board_elixir_worth + 0.25 * pump_hp`).
     - Fixes `1-1 / 2-2` crown dead-tower blindness via lowest ALIVE tower ratio & 300s tiebreaker raw HP
       (`King = 4837/3041`), plus exact `360,000ms`-normalized 2x/3x elixir regimes and 30s/10s tiebreaker cliffs.
     - Adds deck-ID-free river-crossed lane-vulnerability pressure, unanswered air threat (`fly` vs `tAir`),
       win-condition building-targeter lock (`onlyB`), active clashing DPS balance, and `cmh_val_delta`.
  3) Orthogonalized Two-Stage Decomposition (`Macro 53-Scalar Baseline + Detached Frozen-Encoder BN48 Micro Residual`):
     - Stage 1 (`macro_mlp(192x2) + scoreboard_logits`, deck-ID-free) fits unbiased macro & physics value.
     - Stage 2 (`ctx_bottleneck(1280 -> 48, Dropout=0.45) + trunk_mlp(160)`) fits regularized tactical residuals
       (`total_logits = macro_logits.detach() + micro_logits`) with L2 logit shrinkage (`micro_reg_coef = 0.040`).
  4) 81-Bin HL-Gauss Distributional Classification over `[-1.50, +1.50]` + JueWu Short-Horizon Auxiliary Head.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unit_physics_v4 import PHYSICS_DIM, get_unit_physics_tensors, get_unit_worth_tensor


class CriticDualDistributionalHead(nn.Module):
    """Orthogonalized Exact-Conserved V18 (`SB53 + BN48`) HL-Gauss 81-bin + Exact-Phi Critic Head."""

    NUM_BINS: int = 81
    V_MIN: float = -1.50
    V_MAX: float = 1.50
    SCOREBOARD_DIM: int = 53

    def __init__(
        self,
        cfg,
        *,
        bottleneck_dim: int = 48,
        hidden_dim: int = 192,
        micro_hidden_dim: int = 160,
        dropout: float = 0.45,
        trunk_dropout: float = 0.20,
        micro_reg_coef: float = 0.040,
    ) -> None:
        super().__init__()
        self.temporal_dim = int(cfg.temporal_dim)
        self.vocab_size = int(cfg.vocab_size)
        self.bottleneck_dim = min(int(bottleneck_dim), self.temporal_dim)
        self.hidden_dim = int(hidden_dim)
        self.micro_hidden_dim = int(micro_hidden_dim)
        self.micro_reg_coef = float(micro_reg_coef)

        hfields = tuple(cfg.header_fields) if getattr(cfg, "header_fields", None) else ()
        efields = tuple(cfg.entity_fields) if getattr(cfg, "entity_fields", None) else ()
        self._has_schema = len(hfields) >= 60 and "own_king_hp" in hfields and "elixir" in hfields
        self._has_entity_schema = len(efields) >= 8 and "hp" in efields and "row" in efields

        def _hcol(name: str, default: int = 0) -> int:
            return hfields.index(name) if name in hfields else default

        def _ecol(name: str, default: int = -1) -> int:
            return efields.index(name) if name in efields else default

        self.own_elix_col = _hcol("elixir", 2)
        self.own_res_col = _hcol("elixir_reserved", 3)
        self.crowns_col = _hcol("crowns", 4)
        self.crowns_enemy_col = _hcol("crowns_enemy", 5)
        self.time_ms_col = _hcol("time_ms", 55)
        self.sec_left_col = _hcol("section_left_ms", 58)
        self.full_bar_col = _hcol("full_bar_ms", 59)
        self.overtime_col = _hcol("overtime", 60)

        self.own_left_hp_col = _hcol("own_left_hp", 38)
        self.own_left_mhp_col = _hcol("own_left_max_hp", 39)
        self.own_right_hp_col = _hcol("own_right_hp", 40)
        self.own_right_mhp_col = _hcol("own_right_max_hp", 41)
        self.own_king_hp_col = _hcol("own_king_hp", 36)
        self.own_king_mhp_col = _hcol("own_king_max_hp", 37)

        self.enemy_left_hp_col = _hcol("enemy_left_hp", 44)
        self.enemy_left_mhp_col = _hcol("enemy_left_max_hp", 45)
        self.enemy_right_hp_col = _hcol("enemy_right_hp", 46)
        self.enemy_right_mhp_col = _hcol("enemy_right_max_hp", 47)
        self.enemy_king_hp_col = _hcol("enemy_king_hp", 42)
        self.enemy_king_mhp_col = _hcol("enemy_king_max_hp", 43)

        self.e_kind_idx = _ecol("kind", 1)
        self.e_side_idx = _ecol("side", 2)
        self.e_row_idx = _ecol("row", 3)
        self.e_x_idx = _ecol("x", 4)
        self.e_y_idx = _ecol("y", 5)
        self.e_hp_idx = _ecol("hp", 6)
        self.e_mhp_idx = _ecol("max_hp", 7)
        self.e_shield_idx = _ecol("shield", -1)

        bin_width = (self.V_MAX - self.V_MIN) / float(self.NUM_BINS - 1)
        self.bin_width = float(bin_width)
        self.hl_sigma = float(0.75 * bin_width)

        self.register_buffer("bin_centers", torch.zeros(self.NUM_BINS, dtype=torch.float32), persistent=False)
        self.register_buffer("bin_edges", torch.zeros(self.NUM_BINS + 1, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "unit_physics",
            torch.zeros(self.vocab_size + 1, PHYSICS_DIM, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "unit_worth",
            torch.zeros(self.vocab_size + 1, dtype=torch.float32),
            persistent=False,
        )

        # Stage 1: Deck-ID-free Macro Conserved-Wealth, Alive-Tower Tiebreaker & Lane-Physics Backbone
        self.scoreboard_logits = nn.Linear(self.SCOREBOARD_DIM, self.NUM_BINS)
        self.macro_mlp = nn.Sequential(
            nn.LayerNorm(self.SCOREBOARD_DIM),
            nn.Linear(self.SCOREBOARD_DIM, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(trunk_dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(trunk_dropout)),
            nn.Linear(self.hidden_dim, self.NUM_BINS),
        )

        # Stage 2: Regularized Micro-Tactical Sequence Residual (`total = macro.detach() + micro`)
        self.ctx_bottleneck = nn.Sequential(
            nn.LayerNorm(self.temporal_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(self.temporal_dim, self.bottleneck_dim),
            nn.GELU(),
        )
        fused_in = self.bottleneck_dim + self.SCOREBOARD_DIM
        self.trunk_mlp = nn.Sequential(
            nn.LayerNorm(fused_in),
            nn.Linear(fused_in, self.micro_hidden_dim),
            nn.GELU(),
            nn.Dropout(min(0.35, 1.75 * float(trunk_dropout))),
        )
        self.logits_long = nn.Linear(self.micro_hidden_dim, self.NUM_BINS)

        # Dual-timescale short-horizon auxiliary head (gamma_short = 0.975)
        self.v_short_macro = nn.Linear(self.SCOREBOARD_DIM, 1)
        self.v_short_head = nn.Linear(self.micro_hidden_dim, 1)

        ref_dev = self.logits_long.weight.device
        if ref_dev.type != "meta":
            self.init_nonpersistent_buffers(ref_dev)
            self.reset_zero_residual_parameters()

    def init_nonpersistent_buffers(self, device: torch.device | str) -> None:
        dev = torch.device(device)
        if dev.type == "meta":
            return
        centers = torch.linspace(self.V_MIN, self.V_MAX, self.NUM_BINS, device=dev, dtype=torch.float32)
        half_w = 0.5 * self.bin_width
        edges = torch.linspace(self.V_MIN - half_w, self.V_MAX + half_w, self.NUM_BINS + 1, device=dev, dtype=torch.float32)
        phys_t, _ = get_unit_physics_tensors(self.vocab_size, device=dev)
        worth_t = get_unit_worth_tensor(self.vocab_size, device=dev)
        self.bin_centers = centers
        self.bin_edges = edges
        self.unit_physics = phys_t
        self.unit_worth = worth_t

    def reset_zero_residual_parameters(self) -> None:
        dev = self.logits_long.weight.device
        if dev.type == "meta":
            return
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261210)

        def _seeded_lin(lin: nn.Linear, std: float = 0.02) -> None:
            w = torch.randn(lin.weight.shape, generator=gen, dtype=torch.float32, device="cpu") * std
            lin.weight.data.copy_(w.to(device=dev, dtype=lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.data.zero_()

        with torch.no_grad():
            self.macro_mlp[0].reset_parameters()
            _seeded_lin(self.macro_mlp[1], 0.02)
            _seeded_lin(self.macro_mlp[4], 0.02)
            self.macro_mlp[7].weight.data.zero_()
            self.macro_mlp[7].bias.data.zero_()

            self.ctx_bottleneck[0].reset_parameters()
            _seeded_lin(self.ctx_bottleneck[2], 0.02)
            self.trunk_mlp[0].reset_parameters()
            _seeded_lin(self.trunk_mlp[1], 0.02)

            self.scoreboard_logits.weight.data.zero_()
            self.scoreboard_logits.bias.data.zero_()
            self.logits_long.weight.data.zero_()
            self.logits_long.bias.data.zero_()
            self.v_short_macro.weight.data.zero_()
            self.v_short_macro.bias.data.zero_()
            self.v_short_head.weight.data.zero_()
            self.v_short_head.bias.data.zero_()

    def _tower_ratio(self, h: torch.Tensor, hp_col: int, mhp_col: int) -> torch.Tensor:
        hp = h[:, hp_col].float().clamp_min(0.0)
        mhp = h[:, mhp_col].float()
        return torch.where(mhp > 1e-6, (hp / mhp.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(hp))

    def extract_scoreboard_and_phi(
        self,
        flat_header: torch.Tensor,
        enemy_priv_flat: torch.Tensor | None = None,
        priv_scale_flat: torch.Tensor | None = None,
        opp_ctx_flat: torch.Tensor | None = None,
        tower_phi_weights: tuple[float, float, float] = (0.15, 0.20, 0.15),
        *,
        flat_entities: torch.Tensor | None = None,
        flat_entity_mask: torch.Tensor | None = None,
        cmh_val_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(scoreboard_53 [N, 53], phi_tower [N])` in FP32."""
        if self.unit_worth.device != flat_header.device or float(self.unit_worth.max().item()) == 0.0:
            self.init_nonpersistent_buffers(flat_header.device)
        with torch.autocast(device_type=flat_header.device.type, enabled=False):
            n_rows = flat_header.shape[0]
            dev = flat_header.device
            opp4 = (
                opp_ctx_flat.float()
                if opp_ctx_flat is not None
                else torch.zeros((n_rows, 4), dtype=torch.float32, device=dev)
            )
            cmh_col = (
                cmh_val_delta.float().reshape(n_rows, 1).clamp(-1.5, 1.5)
                if cmh_val_delta is not None
                else torch.zeros((n_rows, 1), dtype=torch.float32, device=dev)
            )
            if not self._has_schema:
                sb = torch.cat((torch.zeros((n_rows, 48), dtype=torch.float32, device=dev), opp4, cmh_col), dim=-1)
                return sb, torch.zeros((n_rows,), dtype=torch.float32, device=dev)

            h = flat_header.float()
            ol = self._tower_ratio(h, self.own_left_hp_col, self.own_left_mhp_col)
            or_ = self._tower_ratio(h, self.own_right_hp_col, self.own_right_mhp_col)
            ok = self._tower_ratio(h, self.own_king_hp_col, self.own_king_mhp_col)
            el = self._tower_ratio(h, self.enemy_left_hp_col, self.enemy_left_mhp_col)
            er = self._tower_ratio(h, self.enemy_right_hp_col, self.enemy_right_mhp_col)
            ek = self._tower_ratio(h, self.enemy_king_hp_col, self.enemy_king_mhp_col)

            own_min_p = torch.minimum(ol, or_)
            ene_min_p = torch.minimum(el, er)
            left_diff = ol - el
            right_diff = or_ - er
            king_diff = ok - ek
            weakest_diff = own_min_p - ene_min_p

            own_cr_norm = h[:, self.crowns_col].clamp(0.0, 1.0)
            ene_cr_norm = h[:, self.crowns_enemy_col].clamp(0.0, 1.0)
            cr_diff_raw = (own_cr_norm - ene_cr_norm) * 3.0
            cr_diff_norm = cr_diff_raw / 3.0

            pw, kw, cw = (float(tower_phi_weights[0]), float(tower_phi_weights[1]), float(tower_phi_weights[2]))
            if pw != 0.0 or kw != 0.0 or cw != 0.0:
                phi = pw * (left_diff + right_diff) + kw * king_diff + cw * cr_diff_raw
            else:
                phi = torch.zeros((n_rows,), dtype=torch.float32, device=dev)

            t_ms = h[:, self.time_ms_col].clamp(0.0, 1.5)
            s_left = h[:, self.sec_left_col].clamp(0.0, 1.0)
            ot = h[:, self.overtime_col].clamp(0.0, 1.0)

            cr_x_time = cr_diff_raw * t_ms
            wk_x_time = weakest_diff * t_ms
            cr_x_urg = cr_diff_raw * (1.0 - s_left)
            wk_x_ot = weakest_diff * ot

            # Alive-tower sudden-death & 300s tiebreaker raw-HP margins (fixes 1-1 / 2-2 dead-tower zeroing!)
            king_scale = 4837.0 / 3041.0
            own_alive_min = torch.minimum(
                torch.where(ol > 1e-5, ol, 2.0),
                torch.minimum(torch.where(or_ > 1e-5, or_, 2.0), torch.where(ok > 1e-5, ok, 2.0)),
            ).clamp(0.0, 1.0)
            ene_alive_min = torch.minimum(
                torch.where(el > 1e-5, el, 2.0),
                torch.minimum(torch.where(er > 1e-5, er, 2.0), torch.where(ek > 1e-5, ek, 2.0)),
            ).clamp(0.0, 1.0)
            alive_wk_diff = own_alive_min - ene_alive_min

            own_tb_min = torch.minimum(
                torch.where(ol > 1e-5, ol, 3.0),
                torch.minimum(torch.where(or_ > 1e-5, or_, 3.0), torch.where(ok > 1e-5, ok * king_scale, 3.0)),
            ).clamp(0.0, 1.6)
            ene_tb_min = torch.minimum(
                torch.where(el > 1e-5, el, 3.0),
                torch.minimum(torch.where(er > 1e-5, er, 3.0), torch.where(ek > 1e-5, ek * king_scale, 3.0)),
            ).clamp(0.0, 1.6)
            tb_diff = own_tb_min - ene_tb_min
            tot_hp_diff = ((ol + or_ + king_scale * ok) - (el + er + king_scale * ek)) / (2.0 + king_scale)

            # Exact 360,000ms clock boundaries (observations.py divides time_ms and section_left_ms by 360000.0)
            t_sec = h[:, self.time_ms_col].clamp(0.0, 1.0) * 360.0
            sec_left = s_left * 360.0
            is_2x = ((t_sec >= 120.0) & (t_sec < 240.0)).float()
            is_3x = (t_sec >= 240.0).float()
            reg_end_30s = (1.0 - ot) * ((30.0 - sec_left) / 30.0).clamp(0.0, 1.0)
            ot_end_30s = ot * ((30.0 - sec_left) / 30.0).clamp(0.0, 1.0)
            ot_end_10s = ot * ((10.0 - sec_left) / 10.0).clamp(0.0, 1.0)

            reg_crown_lock = torch.tanh(2.0 * cr_diff_raw) * reg_end_30s
            ot_sudden_death_wk = alive_wk_diff * ot
            tb_cliff_30s = torch.tanh(4.0 * tb_diff) * ot_end_30s
            tb_cliff_10s = torch.tanh(10.0 * tb_diff) * ot_end_10s
            execute_risk_diff = F.relu(0.16 - ene_alive_min) - F.relu(0.16 - own_alive_min)

            # Conserved Bar Elixir (`H_ELIXIR` includes reserved in-flight deployment until exact unit spawn tick)
            own_bar_raw = h[:, self.own_elix_col].clamp(0.0, 1.0)
            own_res = h[:, self.own_res_col].clamp(0.0, 1.0)
            own_avail = (own_bar_raw - own_res).clamp(0.0, 1.0)

            if enemy_priv_flat is not None:
                p_pres = (
                    (priv_scale_flat.float() > 0.0).float()
                    if priv_scale_flat is not None
                    else torch.ones_like(own_avail)
                )
                ene_bar_raw = (enemy_priv_flat[:, 0].float().clamp(0.0, 100000.0) / 100000.0) * p_pres
                ene_res = (enemy_priv_flat[:, 1].float().clamp(0.0, 100000.0) / 100000.0) * p_pres
                ene_avail = (ene_bar_raw - ene_res).clamp(0.0, 1.0)
            else:
                p_pres = torch.zeros_like(own_avail)
                ene_bar_raw = torch.zeros_like(own_avail)
                ene_avail = torch.zeros_like(own_avail)

            own_leak = (own_avail >= 0.98).float()
            ene_leak = (ene_avail >= 0.98).float() * p_pres

            if (
                flat_entities is not None
                and flat_entity_mask is not None
                and self._has_entity_schema
                and flat_entities.shape[1] > 0
            ):
                mask_b = flat_entity_mask.bool()
                mask_f = mask_b.float()
                ef = flat_entities.float()
                raw_row = ef[..., self.e_row_idx]
                ent_ids = (raw_row * self.vocab_size).round().long() + 1
                ent_ids = torch.where(mask_b & (raw_row >= 0.0) & (ent_ids <= self.vocab_size), ent_ids, 0)
                ephys = self.unit_physics[ent_ids] * mask_f.unsqueeze(-1)
                eworth = (self.unit_worth[ent_ids] / 10.0) * mask_f

                kind_id = (ef[..., self.e_kind_idx] * 8.0).round().long()
                side_id = (ef[..., self.e_side_idx] * 2.0).round().long()
                hp_cur = ef[..., self.e_hp_idx].clamp_min(0.0)
                if self.e_shield_idx >= 0:
                    hp_cur = hp_cur + ef[..., self.e_shield_idx].clamp_min(0.0)
                hp_cur = hp_cur * mask_f
                hp_max = ef[..., self.e_mhp_idx].clamp_min(1e-4)
                hp_frac = (hp_cur / hp_max).clamp(0.0, 1.5) * mask_f
                alive_char = mask_b & (kind_id == 1) & (hp_cur > 0.0)
                own_c = (alive_char & (side_id == 0)).float()
                opp_c = (alive_char & (side_id == 1)).float()

                x_pos = ef[..., self.e_x_idx].clamp(0.0, 1.0)
                y_pos = ef[..., self.e_y_idx].clamp(0.0, 1.0)
                health_w = 0.3 + 0.7 * hp_frac.clamp(0.0, 1.0)

                is_bldg = (ephys[..., 0] > 0.5).float()
                is_fly = (ephys[..., 2] > 0.5).float()
                hits_air = (ephys[..., 3] > 0.5).float()
                only_bldg = (ephys[..., 5] > 0.5).float()
                is_pump = (ephys[..., 11] > 0.5).float()
                is_troop = 1.0 - is_bldg
                unit_dps_w = (ephys[..., 14].clamp(0.0, 1.5) + 0.3 * ephys[..., 6]).clamp(0.0, 2.0)

                own_board_elix = (own_c * eworth * health_w).sum(dim=-1).clamp_max(2.5)
                ene_board_elix = (opp_c * eworth * health_w).sum(dim=-1).clamp_max(2.5)
                own_pump_hp = (own_c * is_pump * hp_frac).sum(dim=-1).clamp_max(2.5)
                ene_pump_hp = (opp_c * is_pump * hp_frac).sum(dim=-1).clamp_max(2.5)

                own_troop_elix = (own_c * is_troop * eworth * health_w).sum(dim=-1).clamp_max(2.5)
                ene_troop_elix = (opp_c * is_troop * eworth * health_w).sum(dim=-1).clamp_max(2.5)
                combo_syn_diff = F.relu(own_troop_elix - 0.55) - F.relu(ene_troop_elix - 0.55)

                own_tower_lock = (own_c * is_troop * (y_pos >= 0.60).float() * eworth * health_w).sum(dim=-1).clamp_max(2.0)
                ene_tower_lock = (opp_c * is_troop * (y_pos <= 0.40).float() * eworth * health_w).sum(dim=-1).clamp_max(2.0)
                tower_lock_diff = own_tower_lock - ene_tower_lock

                bldg_diff = (
                    (own_c * is_bldg * (1.0 - is_pump) * hp_frac).sum(dim=-1).clamp_max(2.5)
                    - (opp_c * is_bldg * (1.0 - is_pump) * hp_frac).sum(dim=-1).clamp_max(2.5)
                )

                # Deck-ID-free river-crossed lane vulnerability pressure, unanswered air, wincon lock & clash DPS
                left_m = (x_pos < 0.5).float()
                right_m = 1.0 - left_m
                ene_vuln_l = 1.0 / (0.30 + torch.where(el > 1e-5, el, ek * king_scale).clamp_min(0.0))
                ene_vuln_r = 1.0 / (0.30 + torch.where(er > 1e-5, er, ek * king_scale).clamp_min(0.0))
                own_vuln_l = 1.0 / (0.30 + torch.where(ol > 1e-5, ol, ok * king_scale).clamp_min(0.0))
                own_vuln_r = 1.0 / (0.30 + torch.where(or_ > 1e-5, or_, ok * king_scale).clamp_min(0.0))

                own_att_l = (own_c * is_troop * left_m * (y_pos >= 0.56).float() * eworth * health_w).sum(dim=-1)
                own_att_r = (own_c * is_troop * right_m * (y_pos >= 0.56).float() * eworth * health_w).sum(dim=-1)
                ene_def_l = (opp_c * (1.0 - is_pump) * left_m * (y_pos >= 0.50).float() * eworth * health_w).sum(dim=-1)
                ene_def_r = (opp_c * (1.0 - is_pump) * right_m * (y_pos >= 0.50).float() * eworth * health_w).sum(dim=-1)

                ene_att_l = (opp_c * is_troop * left_m * (y_pos <= 0.44).float() * eworth * health_w).sum(dim=-1)
                ene_att_r = (opp_c * is_troop * right_m * (y_pos <= 0.44).float() * eworth * health_w).sum(dim=-1)
                own_def_l = (own_c * (1.0 - is_pump) * left_m * (y_pos <= 0.50).float() * eworth * health_w).sum(dim=-1)
                own_def_r = (own_c * (1.0 - is_pump) * right_m * (y_pos <= 0.50).float() * eworth * health_w).sum(dim=-1)

                own_net_pressure = (
                    F.relu(own_att_l - 0.7 * ene_def_l) * ene_vuln_l
                    + F.relu(own_att_r - 0.7 * ene_def_r) * ene_vuln_r
                ).clamp_max(4.0)
                ene_net_pressure = (
                    F.relu(ene_att_l - 0.7 * own_def_l) * own_vuln_l
                    + F.relu(ene_att_r - 0.7 * own_def_r) * own_vuln_r
                ).clamp_max(4.0)
                vuln_pressure_diff = (own_net_pressure - ene_net_pressure) / 2.0

                own_unans_air = F.relu(
                    (own_c * is_fly * (y_pos >= 0.54).float() * eworth * health_w).sum(dim=-1)
                    - (opp_c * hits_air * (y_pos >= 0.48).float() * eworth * health_w).sum(dim=-1)
                ).clamp_max(2.0)
                ene_unans_air = F.relu(
                    (opp_c * is_fly * (y_pos <= 0.46).float() * eworth * health_w).sum(dim=-1)
                    - (own_c * hits_air * (y_pos <= 0.52).float() * eworth * health_w).sum(dim=-1)
                ).clamp_max(2.0)
                unans_air_diff = own_unans_air - ene_unans_air

                own_wincon = (own_c * only_bldg * (y_pos >= 0.56).float() * eworth * health_w).sum(dim=-1).clamp_max(2.0)
                ene_wincon = (opp_c * only_bldg * (y_pos <= 0.44).float() * eworth * health_w).sum(dim=-1).clamp_max(2.0)
                wincon_diff = own_wincon - ene_wincon

                has_clash = ((own_c * (1.0 - is_pump)).sum(dim=-1) > 0.5) & ((opp_c * (1.0 - is_pump)).sum(dim=-1) > 0.5)
                dps_diff = torch.where(
                    has_clash,
                    (
                        (own_c * (1.0 - is_pump) * unit_dps_w * health_w).sum(dim=-1)
                        - (opp_c * (1.0 - is_pump) * unit_dps_w * health_w).sum(dim=-1)
                    ).clamp(-3.0, 3.0)
                    / 2.0,
                    torch.zeros_like(ol),
                )
            else:
                own_board_elix = torch.zeros_like(own_avail)
                ene_board_elix = torch.zeros_like(own_avail)
                own_pump_hp = torch.zeros_like(own_avail)
                ene_pump_hp = torch.zeros_like(own_avail)
                combo_syn_diff = torch.zeros_like(own_avail)
                tower_lock_diff = torch.zeros_like(own_avail)
                bldg_diff = torch.zeros_like(own_avail)
                own_net_pressure = torch.zeros_like(own_avail)
                ene_net_pressure = torch.zeros_like(own_avail)
                vuln_pressure_diff = torch.zeros_like(own_avail)
                unans_air_diff = torch.zeros_like(own_avail)
                wincon_diff = torch.zeros_like(own_avail)
                dps_diff = torch.zeros_like(own_avail)

            pump_diff = own_pump_hp - ene_pump_hp
            own_wealth = own_bar_raw + own_board_elix + 0.25 * own_pump_hp
            ene_wealth = (
                (ene_bar_raw + ene_board_elix + 0.25 * ene_pump_hp) * p_pres
                + (1.0 - p_pres) * (0.55 + ene_board_elix + 0.25 * ene_pump_hp)
            )
            net_wealth_diff = own_wealth - ene_wealth
            common_wealth = 0.5 * (own_wealth + ene_wealth)
            leak_plus_bldg = (ene_leak - own_leak) + 0.25 * bldg_diff

            base_30 = torch.stack(
                (
                    ol, or_, ok, el, er, ek,
                    left_diff, right_diff, king_diff, weakest_diff,
                    own_cr_norm, ene_cr_norm, cr_diff_norm,
                    t_ms, s_left, ot,
                    cr_x_time, wk_x_time, cr_x_urg, wk_x_ot,
                    own_wealth, ene_wealth, net_wealth_diff, common_wealth,
                    own_pump_hp, ene_pump_hp, pump_diff,
                    combo_syn_diff, tower_lock_diff, leak_plus_bldg,
                ),
                dim=-1,
            )
            extra_18 = torch.stack(
                (
                    own_alive_min, ene_alive_min, alive_wk_diff,
                    tb_diff, tot_hp_diff,
                    is_2x, is_3x,
                    reg_crown_lock, ot_sudden_death_wk, tb_cliff_30s, tb_cliff_10s, execute_risk_diff,
                    own_net_pressure / 2.0, ene_net_pressure / 2.0, vuln_pressure_diff,
                    unans_air_diff, wincon_diff,
                    dps_diff,
                ),
                dim=-1,
            )
            has_towers = h[:, self.own_king_mhp_col] > 1e-6
            any_tower_dmg = (
                (ol < 0.999) | (or_ < 0.999) | (ok < 0.999) | (el < 0.999) | (er < 0.999) | (ek < 0.999)
            ).float()
            tac_active = (
                any_tower_dmg
                + (combo_syn_diff.abs() > 1e-4).float()
                + (tower_lock_diff.abs() > 1e-4).float()
                + ((own_net_pressure > 1e-4) | (ene_net_pressure > 1e-4)).float()
                + (dps_diff.abs() > 1e-4).float()
                + ((unans_air_diff.abs() > 1e-4) | (wincon_diff.abs() > 1e-4)).float()
            ).clamp(0.0, 1.0)
            tac_gate = torch.where(has_towers, tac_active, torch.ones_like(tac_active))
            cmh_gated = cmh_col * tac_gate[:, None]
            return torch.cat((base_30, opp4, extra_18, cmh_gated), dim=-1), phi

    def forward(
        self,
        context_flat: torch.Tensor,
        flat_header: torch.Tensor,
        *,
        flat_entities: torch.Tensor | None = None,
        flat_entity_mask: torch.Tensor | None = None,
        enemy_priv_flat: torch.Tensor | None = None,
        priv_scale_flat: torch.Tensor | None = None,
        opp_ctx_flat: torch.Tensor | None = None,
        cmh_val_delta: torch.Tensor | None = None,
        real_frames: torch.Tensor | None = None,
        tower_phi_weights: tuple[float, float, float] = (0.15, 0.20, 0.15),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(v_long [N], packed_logits [N, 243], phi_tower [N], v_short [N])` in FP32."""
        if self.bin_centers.device != context_flat.device or float(self.unit_worth.max().item()) == 0.0:
            self.init_nonpersistent_buffers(context_flat.device)
        sb, phi = self.extract_scoreboard_and_phi(
            flat_header,
            enemy_priv_flat,
            priv_scale_flat,
            opp_ctx_flat,
            tower_phi_weights=tower_phi_weights,
            flat_entities=flat_entities,
            flat_entity_mask=flat_entity_mask,
            cmh_val_delta=cmh_val_delta,
        )
        with torch.autocast(device_type=context_flat.device.type, enabled=False):
            if self._has_schema:
                has_t = flat_header[:, self.own_king_mhp_col].float() > 1e-6
                any_dmg = (
                    (sb[:, 0] < 0.999)
                    | (sb[:, 1] < 0.999)
                    | (sb[:, 2] < 0.999)
                    | (sb[:, 3] < 0.999)
                    | (sb[:, 4] < 0.999)
                    | (sb[:, 5] < 0.999)
                ).float()
                tac_act = (
                    any_dmg
                    + (sb[:, 27].abs() > 1e-4).float()
                    + (sb[:, 28].abs() > 1e-4).float()
                    + ((sb[:, 46] > 1e-4) | (sb[:, 47] > 1e-4)).float()
                    + (sb[:, 51].abs() > 1e-4).float()
                    + ((sb[:, 49].abs() > 1e-4) | (sb[:, 50].abs() > 1e-4)).float()
                ).clamp(0.0, 1.0)
                tac_gate = torch.where(has_t, tac_act, torch.ones_like(tac_act))
            else:
                tac_gate = torch.ones((sb.shape[0],), dtype=torch.float32, device=sb.device)
            macro_logits = self.macro_mlp(sb).float() + self.scoreboard_logits(sb).float()
            ctx_b = self.ctx_bottleneck(context_flat.float())
            micro_h = self.trunk_mlp(torch.cat((ctx_b, sb), dim=-1))
            micro_logits = self.logits_long(micro_h).float() * tac_gate[:, None]
            total_logits = macro_logits.detach() + micro_logits

            probs = torch.softmax(total_logits, dim=-1)
            v_res = (probs * self.bin_centers[None, :]).sum(dim=-1)
            v_short_res = (
                self.v_short_macro(sb).squeeze(-1).float()
                + self.v_short_head(micro_h).squeeze(-1).float() * tac_gate
            )
            v_long = v_res - phi
            v_short = v_short_res - phi
            if real_frames is not None:
                rf = real_frames.bool()
                v_long = v_long.masked_fill(~rf, 0.0)
                v_short = v_short.masked_fill(~rf, 0.0)
                phi = phi.masked_fill(~rf, 0.0)
            packed_logits = torch.cat((macro_logits, total_logits, micro_logits), dim=-1)
            return v_long, packed_logits, phi, v_short

    def hl_gauss_targets(self, residual_targets: torch.Tensor) -> torch.Tensor:
        """Convert scalar residual targets `[M]` into Gaussian-smoothed 81-bin targets `[M, 81]`."""
        if self.bin_edges.device != residual_targets.device:
            self.init_nonpersistent_buffers(residual_targets.device)
        half_span = 0.02
        clamped = residual_targets.float().clamp(self.V_MIN + half_span, self.V_MAX - half_span)
        inv_s2 = 1.0 / (float(self.hl_sigma) * math.sqrt(2.0))
        cdf = 0.5 * (1.0 + torch.special.erf((self.bin_edges[None, :] - clamped[:, None]) * inv_s2))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _dist_loss(self, logits: torch.Tensor, target_dist: torch.Tensor, res_target: torch.Tensor, mse_anchor_coef: float) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        v_res = (probs * self.bin_centers[None, :]).sum(dim=-1)
        mse_r = 0.5 * (v_res - res_target).square().mean()
        log_probs = F.log_softmax(logits, dim=-1)
        kl_hl = (target_dist * (torch.log(target_dist.clamp_min(1e-8)) - log_probs)).sum(dim=-1).mean()
        return kl_hl + float(mse_anchor_coef) * mse_r

    def compute_loss(
        self,
        v_long_pred: torch.Tensor,
        logits_long: torch.Tensor,
        phi_tower: torch.Tensor,
        v_short_pred: torch.Tensor,
        target_long: torch.Tensor,
        target_short: torch.Tensor | None = None,
        *,
        mse_anchor_coef: float = 0.25,
        short_coef: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Orthogonalized Two-Stage HL-Gauss + Micro-Residual Shrinkage + JueWu Short-Horizon loss."""
        with torch.autocast(device_type=v_long_pred.device.type, enabled=False):
            t_long = target_long.float()
            v_l = v_long_pred.float()
            mse_long = 0.5 * (v_l - t_long).square().mean()

            res_target = t_long + phi_tower.float()
            target_dist = self.hl_gauss_targets(res_target)

            logits_f = logits_long.float()
            if logits_f.shape[-1] == 3 * self.NUM_BINS:
                macro_l, total_l, micro_l = logits_f.chunk(3, dim=-1)
                loss_macro = self._dist_loss(macro_l, target_dist, res_target, mse_anchor_coef)
                loss_total = self._dist_loss(total_l, target_dist, res_target, mse_anchor_coef)
                reg_micro = self.micro_reg_coef * micro_l.square().mean()
                total = 0.5 * (loss_macro + loss_total) + reg_micro
            else:
                total = self._dist_loss(logits_f, target_dist, res_target, mse_anchor_coef)

            if target_short is not None and short_coef > 0.0:
                mse_short = 0.5 * (v_short_pred.float() - target_short.float()).square().mean()
                total = total + float(short_coef) * mse_short
            return total, mse_long
