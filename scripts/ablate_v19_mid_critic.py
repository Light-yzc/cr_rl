#!/usr/bin/env python3
"""Decisive Full-Duration Multi-Wave & Unseen-Holdout A/B Ablation for V19 Mid-Phase & Calibrated Critic.

Reuses cached `w_fut` (278 full games, 114,581 frames) and `w_ho` (254 full unseen-holdout games, 117,688 frames)
from `/tmp/critic_v19_waves_cache.pt`, collects full-duration `steps=512` 151-deck training waves (~500+ full games,
~220,000 frames across Early/Mid/Late), and compares:
  0) `0_Live_V18_Online`: untouched live `u=2106` V18 Critic
  1) `1_V18_SameCompute`: continue training exact V18 (`SB53+BN48`, `drop=0.45/0.20`, `reg=0.04`, `mse=0.25`)
  2) `2_V19a_CalibOnly`: warm-start V18 + unchoked frozen-context Stage 2 (`drop=0.12/0.05`, centered `reg=0.004`, `mse=1.0`, `logit_scale`)
  3) `3_V19b_MidPhys73_Only`: warm-start V18 + zero-init `MidOmniscientResidual(SB73)` keeping V18 loss/reg
  4) `4_V19_Warm_Full`: warm-start V18 + `MidOmniscientResidual(SB73 + ctx64)` + calibrated `logit_scale` + `mse=1.0`
  5) `5_Cold_V18_30ep`: cold-start V18 trained 30 epochs to full convergence
  6) `6_Cold_V19_30ep`: cold-start V19 (`SB73 + BN96 + logit_scale`) trained 30 epochs to full convergence
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CRRL_ALLOW_TF32"] = "0"
os.environ["CRRL_VARLEN_ENTITY"] = "1"
os.environ["CRRL_KDA_FUSED_PROJECTIONS"] = "1"
os.environ["CRRL_KDA_FUSED_STEP"] = "1"
os.environ["CRRL_GQA_FUSED_APPEND"] = "1"
os.environ["CRRL_SPARSE_PLACEMENT"] = "1"
os.environ["CRRL_COMPILE_TEMPORAL_FFN"] = "0"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/content/crrl_training")
RUN = ROOT / "runs/longrun_plan_b_bc1264_v8_largebatch"
PREP = ROOT / "prepared"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".cache/vendor/crforge/python"))

from cr_rl.checkpoint_io import load_checkpoint, load_checkpoint_header, resolve_checkpoint_path
from cr_rl.client.schema_v4 import SchemaV4 as S, Vocabulary
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.models.critic_value_head import CriticDualDistributionalHead
from cr_rl.models.state_policy import state_value_model_from_checkpoint
from cr_rl.models.unit_physics_v4 import PHYSICS_DIM, get_unit_physics_tensors, get_unit_worth_tensor
from cr_rl.training.separate import complete_episode_returns
from cr_rl.training.state_selfplay import PersistentStateSelfplay


class CriticV19DualHead(CriticDualDistributionalHead):
    """Backward-Compatible Zero-Residual V19 Upgrade over `CriticDualDistributionalHead` (`V18`).

    Preserves 100% exact `V18` (`SB53 + BN48`) output at step 0 when loaded from a `V18` checkpoint
    (`|V_v19 - V_v18| == 0.0`), while adding:
      1) +20 Deck-ID-Free Mid-Phase Developing-Push, Pre-2x/3x Regime Ramp, Omniscient Hand/Deck Counter
         & Spell-Execute Physics (`mid_20`, strictly wealth-conserved on calm openings & lone dumps).
      2) Additive `mid_macro_mlp(73 -> 128 -> 81)` & `mid_micro_mlp(64 + 73 -> 128 -> 81)` zero-init branches.
      3) Learnable `logit_scale` temperature + centered logit regularization + `mse_anchor_coef = 1.0`
         eliminating the 35% HL-Gauss amplitude compression (`mc_calib_slope: 1.54 -> ~1.00`).
    """

    MID_EXTRA_DIM: int = 20

    def __init__(
        self,
        cfg,
        *,
        bottleneck_dim: int = 48,
        hidden_dim: int = 192,
        micro_hidden_dim: int = 160,
        dropout: float = 0.12,
        trunk_dropout: float = 0.05,
        micro_reg_coef: float = 0.004,
        centered_micro_reg: bool = True,
        mse_anchor_coef: float = 1.00,
        enable_mid_phys: bool = True,
        enable_logit_scale: bool = True,
        mid_ctx_dim: int = 64,
    ) -> None:
        super().__init__(
            cfg,
            bottleneck_dim=bottleneck_dim,
            hidden_dim=hidden_dim,
            micro_hidden_dim=micro_hidden_dim,
            dropout=dropout,
            trunk_dropout=trunk_dropout,
            micro_reg_coef=micro_reg_coef,
        )
        self.centered_micro_reg = bool(centered_micro_reg)
        self.default_mse_anchor_coef = float(mse_anchor_coef)
        self.enable_mid_phys = bool(enable_mid_phys)
        self.enable_logit_scale = bool(enable_logit_scale)
        self.mid_ctx_dim = int(mid_ctx_dim)

        hfields = tuple(cfg.header_fields) if getattr(cfg, "header_fields", None) else ()
        self.own_hand_cols = tuple(i for i, f in enumerate(hfields) if f == "hand_card")[:4]
        self.own_deck_cols = tuple(i for i, f in enumerate(hfields) if f == "deck")[:8]
        self.register_buffer("summon_row_ids", torch.zeros(self.vocab_size + 1, dtype=torch.long), persistent=False)
        self.register_buffer("own_hand_cols_buf", torch.zeros(len(self.own_hand_cols), dtype=torch.long), persistent=False)
        self.register_buffer("own_deck_cols_buf", torch.zeros(len(self.own_deck_cols), dtype=torch.long), persistent=False)

        full_sb_dim = self.SCOREBOARD_DIM + self.MID_EXTRA_DIM  # 73
        self.mid_macro_mlp = nn.Sequential(
            nn.LayerNorm(full_sb_dim),
            nn.Linear(full_sb_dim, 128),
            nn.GELU(),
            nn.Dropout(float(trunk_dropout)),
            nn.Linear(128, self.NUM_BINS),
        )
        self.mid_ctx_bottleneck = nn.Sequential(
            nn.LayerNorm(self.temporal_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(self.temporal_dim, self.mid_ctx_dim),
            nn.GELU(),
        )
        self.mid_micro_mlp = nn.Sequential(
            nn.LayerNorm(self.mid_ctx_dim + full_sb_dim),
            nn.Linear(self.mid_ctx_dim + full_sb_dim, 128),
            nn.GELU(),
            nn.Dropout(float(trunk_dropout)),
            nn.Linear(128, self.NUM_BINS),
        )
        self.mid_short_head = nn.Linear(full_sb_dim, 1)
        self.logit_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))

        ref_dev = self.logits_long.weight.device
        if ref_dev.type != "meta":
            self.init_nonpersistent_buffers(ref_dev)
            self.reset_v19_residual_parameters()

    def init_nonpersistent_buffers(self, device: torch.device | str) -> None:
        super().init_nonpersistent_buffers(device)
        dev = torch.device(device)
        if dev.type == "meta" or not hasattr(self, "own_hand_cols"):
            return
        _, summ_t = get_unit_physics_tensors(self.vocab_size, device=dev)
        self.summon_row_ids = summ_t
        self.own_hand_cols_buf = torch.tensor(self.own_hand_cols, device=dev, dtype=torch.long)
        self.own_deck_cols_buf = torch.tensor(self.own_deck_cols, device=dev, dtype=torch.long)

    def reset_v19_residual_parameters(self) -> None:
        dev = self.logits_long.weight.device
        if dev.type == "meta":
            return
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261219)

        def _slin(lin: nn.Linear, std: float = 0.02) -> None:
            w = torch.randn(lin.weight.shape, generator=gen, dtype=torch.float32, device="cpu") * std
            lin.weight.data.copy_(w.to(device=dev, dtype=lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.data.zero_()

        with torch.no_grad():
            self.mid_macro_mlp[0].reset_parameters()
            _slin(self.mid_macro_mlp[1], 0.02)
            self.mid_macro_mlp[4].weight.data.zero_()
            self.mid_macro_mlp[4].bias.data.zero_()

            self.mid_ctx_bottleneck[0].reset_parameters()
            _slin(self.mid_ctx_bottleneck[2], 0.02)
            self.mid_micro_mlp[0].reset_parameters()
            _slin(self.mid_micro_mlp[1], 0.02)
            self.mid_micro_mlp[4].weight.data.zero_()
            self.mid_micro_mlp[4].bias.data.zero_()

            self.mid_short_head.weight.data.zero_()
            self.mid_short_head.bias.data.zero_()
            self.logit_scale.data.fill_(1.0)

    def reset_zero_residual_parameters(self) -> None:
        super().reset_zero_residual_parameters()
        if hasattr(self, "mid_macro_mlp"):
            self.reset_v19_residual_parameters()

    def load_from_v18(self, v18_head: CriticDualDistributionalHead) -> None:
        self.load_state_dict(v18_head.state_dict(), strict=False)
        self.init_nonpersistent_buffers(next(self.parameters()).device)
        self.reset_v19_residual_parameters()

    def _card_phys_and_worth(self, idx: torch.Tensor, val_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        vf = val_mask.float()
        s_idx = self.summon_row_ids[idx].clamp(0, self.vocab_size)
        phys = torch.maximum(self.unit_physics[idx], self.unit_physics[s_idx]) * vf.unsqueeze(-1)
        worth = (torch.maximum(self.unit_worth[idx], self.unit_worth[s_idx]) / 10.0) * vf
        return phys, worth

    def extract_mid_20(
        self,
        sb_53: torch.Tensor,
        flat_header: torch.Tensor,
        enemy_priv_flat: torch.Tensor | None,
        priv_scale_flat: torch.Tensor | None,
        flat_entities: torch.Tensor | None,
        flat_entity_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=flat_header.device.type, enabled=False):
            h = flat_header.float()
            n_rows = h.shape[0]
            dev = h.device
            if not self._has_schema:
                return torch.zeros((n_rows, self.MID_EXTRA_DIM), dtype=torch.float32, device=dev), torch.ones((n_rows,), dtype=torch.float32, device=dev)

            ol, or_, ok, el, er, ek = sb_53[:, 0], sb_53[:, 1], sb_53[:, 2], sb_53[:, 3], sb_53[:, 4], sb_53[:, 5]
            net_wealth_diff = sb_53[:, 22]
            own_pump_hp, ene_pump_hp = sb_53[:, 24], sb_53[:, 25]
            own_alive_min, ene_alive_min = sb_53[:, 34], sb_53[:, 35]
            tot_hp_diff = sb_53[:, 38]
            is_2x, is_3x = sb_53[:, 39], sb_53[:, 40]
            t_sec = h[:, self.time_ms_col].clamp(0.0, 1.0) * 360.0

            p_pres = (
                ((priv_scale_flat.float() > 0.0).float() if priv_scale_flat is not None else torch.ones((n_rows,), dtype=torch.float32, device=dev))
                if enemy_priv_flat is not None
                else torch.zeros((n_rows,), dtype=torch.float32, device=dev)
            )

            if self.own_hand_cols_buf.numel() == 4:
                raw_oh = h.index_select(-1, self.own_hand_cols_buf)
                oh_ids = (raw_oh * self.vocab_size).round().long()
                oh_val = (raw_oh >= 0.0) & (oh_ids >= 0) & (oh_ids < self.vocab_size)
                oh_phys, _ = self._card_phys_and_worth(torch.where(oh_val, oh_ids + 1, 0), oh_val)
            else:
                oh_phys = torch.zeros((n_rows, 4, PHYSICS_DIM), dtype=torch.float32, device=dev)

            if self.own_deck_cols_buf.numel() == 8:
                raw_od = h.index_select(-1, self.own_deck_cols_buf)
                od_ids = (raw_od * self.vocab_size).round().long()
                od_val = (raw_od >= 0.0) & (od_ids >= 0) & (od_ids < self.vocab_size)
                od_phys, od_worth = self._card_phys_and_worth(torch.where(od_val, od_ids + 1, 0), od_val)
                own_avg_cost = od_worth.sum(dim=-1) / od_val.float().sum(dim=-1).clamp_min(1.0)
            else:
                od_phys = torch.zeros((n_rows, 8, PHYSICS_DIM), dtype=torch.float32, device=dev)
                own_avg_cost = torch.full((n_rows,), 0.38, dtype=torch.float32, device=dev)

            if enemy_priv_flat is not None:
                eh_raw = enemy_priv_flat[:, 3:7].long()
                eh_val = (eh_raw >= 0) & (eh_raw < self.vocab_size) & (p_pres[:, None] > 0.0)
                eh_phys, _ = self._card_phys_and_worth(torch.where(eh_val, eh_raw + 1, 0), eh_val)

                ed_raw = enemy_priv_flat[:, 8:16].long()
                ed_val = (ed_raw >= 0) & (ed_raw < self.vocab_size) & (p_pres[:, None] > 0.0)
                ed_phys, ed_worth = self._card_phys_and_worth(torch.where(ed_val, ed_raw + 1, 0), ed_val)
                ene_avg_cost = torch.where(p_pres > 0.0, ed_worth.sum(dim=-1) / ed_val.float().sum(dim=-1).clamp_min(1.0), torch.full_like(own_avg_cost, 0.38))
            else:
                eh_phys = torch.zeros((n_rows, 4, PHYSICS_DIM), dtype=torch.float32, device=dev)
                ed_phys = torch.zeros((n_rows, 8, PHYSICS_DIM), dtype=torch.float32, device=dev)
                ene_avg_cost = torch.full((n_rows,), 0.38, dtype=torch.float32, device=dev)

            oh_aa = (oh_phys[..., 3] * (0.5 + 0.5 * oh_phys[..., 14])).sum(dim=-1) / 2.0
            eh_aa = (eh_phys[..., 3] * (0.5 + 0.5 * eh_phys[..., 14])).sum(dim=-1) / 2.0
            oh_sp = ((oh_phys[..., 6] + oh_phys[..., 7] + oh_phys[..., 1]).clamp(0.0, 1.5) * (0.4 + 0.6 * oh_phys[..., 14])).sum(dim=-1) / 2.0
            eh_sp = ((eh_phys[..., 6] + eh_phys[..., 7] + eh_phys[..., 1]).clamp(0.0, 1.5) * (0.4 + 0.6 * eh_phys[..., 14])).sum(dim=-1) / 2.0
            oh_dps = ((1.0 - oh_phys[..., 1]) * (oh_phys[..., 14] + 0.5 * oh_phys[..., 12])).max(dim=-1).values
            eh_dps = ((1.0 - eh_phys[..., 1]) * (eh_phys[..., 14] + 0.5 * eh_phys[..., 12])).max(dim=-1).values

            oh_spell = (oh_phys[..., 1] * (1.0 - oh_phys[..., 10]) * oh_phys[..., 14]).max(dim=-1).values
            eh_spell = (eh_phys[..., 1] * (1.0 - eh_phys[..., 10]) * eh_phys[..., 14]).max(dim=-1).values
            od_spell = (od_phys[..., 1] * (1.0 - od_phys[..., 10]) * od_phys[..., 14]).max(dim=-1).values
            ed_spell = (ed_phys[..., 1] * (1.0 - ed_phys[..., 10]) * ed_phys[..., 14]).max(dim=-1).values
            oh_big_spell = (oh_spell >= 0.64).float() * oh_spell
            eh_big_spell = (eh_spell >= 0.64).float() * eh_spell

            od_fly = (od_phys[..., 2] * (0.4 + 0.6 * od_phys[..., 13])).sum(dim=-1) / 2.0
            ed_fly = (ed_phys[..., 2] * (0.4 + 0.6 * ed_phys[..., 13])).sum(dim=-1) / 2.0
            od_aa = (od_phys[..., 3] * (0.5 + 0.5 * od_phys[..., 14])).sum(dim=-1) / 3.0
            ed_aa = (ed_phys[..., 3] * (0.5 + 0.5 * ed_phys[..., 14])).sum(dim=-1) / 3.0

            king_scale = 4837.0 / 3041.0
            ene_vuln_l = 1.0 / (0.30 + torch.where(el > 1e-5, el, ek * king_scale).clamp_min(0.0))
            ene_vuln_r = 1.0 / (0.30 + torch.where(er > 1e-5, er, ek * king_scale).clamp_min(0.0))
            own_vuln_l = 1.0 / (0.30 + torch.where(ol > 1e-5, ol, ok * king_scale).clamp_min(0.0))
            own_vuln_r = 1.0 / (0.30 + torch.where(or_ > 1e-5, or_, ok * king_scale).clamp_min(0.0))

            if flat_entities is not None and flat_entity_mask is not None and self._has_entity_schema and flat_entities.shape[1] > 0:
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
                hp_frac = (hp_cur / ef[..., self.e_mhp_idx].clamp_min(1e-4)).clamp(0.0, 1.5) * mask_f
                alive_char = mask_b & (kind_id == 1) & (hp_cur > 0.0)
                own_c = (alive_char & (side_id == 0)).float()
                opp_c = (alive_char & (side_id == 1)).float()

                x_pos = ef[..., self.e_x_idx].clamp(0.0, 1.0)
                y_pos = ef[..., self.e_y_idx].clamp(0.0, 1.0)
                health_w = 0.3 + 0.7 * hp_frac.clamp(0.0, 1.0)

                is_bldg = (ephys[..., 0] > 0.5).float()
                is_fly = (ephys[..., 2] > 0.5).float()
                hits_air = (ephys[..., 3] > 0.5).float()
                is_splash = ((ephys[..., 6] + ephys[..., 7]) > 0.5).float()
                is_pump = (ephys[..., 11] > 0.5).float()
                is_swarm = (ephys[..., 12] >= 0.35).float()
                is_tank = (1.0 - is_bldg) * (ephys[..., 13] >= 0.80).float()
                is_troop = 1.0 - is_bldg
                unit_dps_w = (ephys[..., 14].clamp(0.0, 1.5) + 0.3 * ephys[..., 6]).clamp(0.0, 2.0)

                own_troop_w = own_c * is_troop * eworth * health_w
                ene_troop_w = opp_c * is_troop * eworth * health_w
                own_troop_elix = own_troop_w.sum(dim=-1).clamp_max(2.5)
                ene_troop_elix = ene_troop_w.sum(dim=-1).clamp_max(2.5)

                left_m = (x_pos < 0.5).float()
                right_m = 1.0 - left_m
                own_lane_l = (own_troop_w * left_m).sum(dim=-1)
                own_lane_r = (own_troop_w * right_m).sum(dim=-1)
                ene_lane_l = (ene_troop_w * left_m).sum(dim=-1)
                ene_lane_r = (ene_troop_w * right_m).sum(dim=-1)

                own_back_build_vuln = (
                    F.relu(own_lane_l - 0.50 - 0.5 * ene_lane_l) * ene_vuln_l
                    + F.relu(own_lane_r - 0.50 - 0.5 * ene_lane_r) * ene_vuln_r
                ).clamp_max(3.0)
                ene_back_build_vuln = (
                    F.relu(ene_lane_l - 0.50 - 0.5 * own_lane_l) * own_vuln_l
                    + F.relu(ene_lane_r - 0.50 - 0.5 * own_lane_r) * own_vuln_r
                ).clamp_max(3.0)

                own_mean_y = (own_troop_w * y_pos).sum(dim=-1) / own_troop_elix.clamp_min(1e-4)
                ene_mean_y = (ene_troop_w * (1.0 - y_pos)).sum(dim=-1) / ene_troop_elix.clamp_min(1e-4)
                push_advance_diff = F.relu(own_troop_elix - 0.50) * own_mean_y - F.relu(ene_troop_elix - 0.50) * ene_mean_y

                own_heavy_gate = ((own_troop_elix > 0.50).float()[:, None] + (y_pos >= 0.52).float()).clamp(0.0, 1.0)
                ene_heavy_gate = ((ene_troop_elix > 0.50).float()[:, None] + (y_pos <= 0.48).float()).clamp(0.0, 1.0)

                own_air_act = (own_c * is_fly * own_heavy_gate * eworth * health_w).sum(dim=-1)
                ene_air_act = (opp_c * is_fly * ene_heavy_gate * eworth * health_w).sum(dim=-1)
                opp_board_aa = (opp_c * hits_air * eworth * health_w).sum(dim=-1)
                own_board_aa = (own_c * hits_air * eworth * health_w).sum(dim=-1)
                unans_air_hand_diff = (
                    F.relu(own_air_act - opp_board_aa - 0.35 * eh_aa * p_pres)
                    - F.relu(ene_air_act - own_board_aa - 0.35 * oh_aa)
                ).clamp(-2.0, 2.0)

                own_tank_act = (own_c * is_tank * own_heavy_gate * eworth * health_w).sum(dim=-1)
                ene_tank_act = (opp_c * is_tank * ene_heavy_gate * eworth * health_w).sum(dim=-1)
                opp_board_dps = (opp_c * (1.0 - is_pump) * unit_dps_w * eworth * health_w).sum(dim=-1)
                own_board_dps = (own_c * (1.0 - is_pump) * unit_dps_w * eworth * health_w).sum(dim=-1)
                unans_tank_hand_diff = (
                    F.relu(own_tank_act - 0.8 * opp_board_dps - 0.30 * eh_dps * p_pres)
                    - F.relu(ene_tank_act - 0.8 * own_board_dps - 0.30 * oh_dps)
                ).clamp(-2.0, 2.0)

                own_swarm_act = (own_c * is_swarm * own_heavy_gate * eworth * health_w).sum(dim=-1)
                ene_swarm_act = (opp_c * is_swarm * ene_heavy_gate * eworth * health_w).sum(dim=-1)
                opp_board_sp = (opp_c * is_splash * eworth * health_w).sum(dim=-1)
                own_board_sp = (own_c * is_splash * eworth * health_w).sum(dim=-1)
                unans_swarm_hand_diff = (
                    F.relu(own_swarm_act - opp_board_sp - 0.35 * eh_sp * p_pres)
                    - F.relu(ene_swarm_act - own_board_sp - 0.35 * oh_sp)
                ).clamp(-2.0, 2.0)
            else:
                own_back_build_vuln = ene_back_build_vuln = push_advance_diff = torch.zeros((n_rows,), dtype=torch.float32, device=dev)
                unans_air_hand_diff = unans_tank_hand_diff = unans_swarm_hand_diff = torch.zeros((n_rows,), dtype=torch.float32, device=dev)

            has_t = h[:, self.own_king_mhp_col] > 1e-6
            any_dmg = ((ol < 0.999) | (or_ < 0.999) | (ok < 0.999) | (el < 0.999) | (er < 0.999) | (ek < 0.999)).float()
            tac_act = (
                any_dmg
                + (t_sec >= 50.0).float()
                + (sb_53[:, 27].abs() > 1e-4).float()
                + (sb_53[:, 28].abs() > 1e-4).float()
                + ((sb_53[:, 46] > 1e-4) | (sb_53[:, 47] > 1e-4)).float()
                + (sb_53[:, 51].abs() > 1e-4).float()
                + ((sb_53[:, 49].abs() > 1e-4) | (sb_53[:, 50].abs() > 1e-4)).float()
            ).clamp(0.0, 1.0)
            tac_gate_v19 = torch.where(has_t, tac_act, torch.ones_like(tac_act))

            ramp_to_2x = ((t_sec - 60.0) / 60.0).clamp(0.0, 1.0)
            ramp_to_3x = ((t_sec - 180.0) / 60.0).clamp(0.0, 1.0)
            own_cost_c = (own_avg_cost - 0.38) * 2.5
            deck_cost_diff = ((own_avg_cost - ene_avg_cost) * 2.5) * p_pres
            deck_cost_x_regime = deck_cost_diff * (0.6 * ramp_to_2x + 0.6 * is_2x + 1.0 * is_3x - 0.25 * (1.0 - ramp_to_2x))
            bilat_air_deck_diff = ((od_fly - 0.7 * ed_aa) - (ed_fly - 0.7 * od_aa)) * p_pres
            bilat_hand_aa_diff = (oh_aa - eh_aa * p_pres) * tac_gate_v19
            bilat_hand_sp_diff = (oh_sp - eh_sp * p_pres) * tac_gate_v19
            bilat_hand_dps_diff = (oh_dps - eh_dps * p_pres) * tac_gate_v19
            spell_exec_own = F.relu(0.32 - ene_alive_min) * (0.5 * od_spell + 0.5 * oh_spell) * 3.0
            spell_exec_ene = F.relu(0.32 - own_alive_min) * (0.5 * ed_spell + 0.5 * eh_spell) * p_pres * 3.0
            spell_exec_diff = spell_exec_own - spell_exec_ene
            lane_build_vuln_diff = (own_back_build_vuln - ene_back_build_vuln) / 2.0
            pump_safe_diff = own_pump_hp * (1.0 - 0.65 * eh_big_spell * p_pres) - ene_pump_hp * (1.0 - 0.65 * oh_big_spell)
            mid_window = ((t_sec >= 50.0) & (t_sec <= 140.0)).float()
            mid_tempo_lead = mid_window * (net_wealth_diff + 0.5 * tot_hp_diff)

            mid_20 = torch.stack(
                (
                    ramp_to_2x, ramp_to_3x, own_cost_c, deck_cost_diff, deck_cost_x_regime,
                    bilat_air_deck_diff, bilat_hand_aa_diff, bilat_hand_sp_diff, bilat_hand_dps_diff,
                    spell_exec_own, spell_exec_diff,
                    own_back_build_vuln / 2.0, ene_back_build_vuln / 2.0, lane_build_vuln_diff,
                    push_advance_diff, unans_air_hand_diff, unans_tank_hand_diff, unans_swarm_hand_diff,
                    pump_safe_diff, mid_tempo_lead,
                ),
                dim=-1,
            )
            return mid_20, tac_gate_v19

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
        if self.bin_centers.device != context_flat.device or float(self.unit_worth.max().item()) == 0.0:
            self.init_nonpersistent_buffers(context_flat.device)
        sb, phi = self.extract_scoreboard_and_phi(
            flat_header, enemy_priv_flat, priv_scale_flat, opp_ctx_flat,
            tower_phi_weights=tower_phi_weights,
            flat_entities=flat_entities, flat_entity_mask=flat_entity_mask, cmh_val_delta=cmh_val_delta,
        )
        mid_20, tac_gate_v19 = self.extract_mid_20(sb, flat_header, enemy_priv_flat, priv_scale_flat, flat_entities, flat_entity_mask)
        with torch.autocast(device_type=context_flat.device.type, enabled=False):
            if self._has_schema:
                has_t = flat_header[:, self.own_king_mhp_col].float() > 1e-6
                any_dmg = ((sb[:, 0] < 0.999) | (sb[:, 1] < 0.999) | (sb[:, 2] < 0.999) | (sb[:, 3] < 0.999) | (sb[:, 4] < 0.999) | (sb[:, 5] < 0.999)).float()
                tac_act_v18 = (
                    any_dmg
                    + (sb[:, 27].abs() > 1e-4).float()
                    + (sb[:, 28].abs() > 1e-4).float()
                    + ((sb[:, 46] > 1e-4) | (sb[:, 47] > 1e-4)).float()
                    + (sb[:, 51].abs() > 1e-4).float()
                    + ((sb[:, 49].abs() > 1e-4) | (sb[:, 50].abs() > 1e-4)).float()
                ).clamp(0.0, 1.0)
                tac_gate_base = torch.where(has_t, tac_act_v18, torch.ones_like(tac_act_v18))
            else:
                tac_gate_base = torch.ones((sb.shape[0],), dtype=torch.float32, device=sb.device)

            macro_logits = self.macro_mlp(sb).float() + self.scoreboard_logits(sb).float()
            ctx_b = self.ctx_bottleneck(context_flat.float())
            micro_h = self.trunk_mlp(torch.cat((ctx_b, sb), dim=-1))
            micro_logits = self.logits_long(micro_h).float() * tac_gate_base[:, None]
            v_short_res = self.v_short_macro(sb).squeeze(-1).float() + self.v_short_head(micro_h).squeeze(-1).float() * tac_gate_base

            if self.enable_mid_phys:
                sb_73 = torch.cat((sb, mid_20), dim=-1)
                macro_logits = macro_logits + self.mid_macro_mlp(sb_73).float()
                ctx_m = self.mid_ctx_bottleneck(context_flat.float())
                micro_logits = micro_logits + self.mid_micro_mlp(torch.cat((ctx_m, sb_73), dim=-1)).float() * tac_gate_v19[:, None]
                v_short_res = v_short_res + self.mid_short_head(sb_73).squeeze(-1).float()

            scale = self.logit_scale.clamp(0.5, 2.5) if self.enable_logit_scale else 1.0
            scaled_macro = macro_logits * scale
            scaled_micro = micro_logits * scale
            total_logits = scaled_macro.detach() + scaled_micro

            probs = torch.softmax(total_logits, dim=-1)
            v_res = (probs * self.bin_centers[None, :]).sum(dim=-1)
            v_long = v_res - phi
            v_short = v_short_res - phi
            if real_frames is not None:
                rf = real_frames.bool()
                v_long = v_long.masked_fill(~rf, 0.0)
                v_short = v_short.masked_fill(~rf, 0.0)
                phi = phi.masked_fill(~rf, 0.0)
            packed_logits = torch.cat((scaled_macro, total_logits, scaled_micro), dim=-1)
            return v_long, packed_logits, phi, v_short

    def compute_loss(
        self,
        v_long_pred: torch.Tensor,
        logits_long: torch.Tensor,
        phi_tower: torch.Tensor,
        v_short_pred: torch.Tensor,
        target_long: torch.Tensor,
        target_short: torch.Tensor | None = None,
        *,
        mse_anchor_coef: float | None = None,
        short_coef: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mse_c = self.default_mse_anchor_coef if mse_anchor_coef is None else float(mse_anchor_coef)
        with torch.autocast(device_type=v_long_pred.device.type, enabled=False):
            t_long = target_long.float()
            v_l = v_long_pred.float()
            mse_long = 0.5 * (v_l - t_long).square().mean()

            res_target = t_long + phi_tower.float()
            target_dist = self.hl_gauss_targets(res_target)

            macro_l, total_l, micro_l = logits_long.float().chunk(3, dim=-1)
            loss_macro = self._dist_loss(macro_l, target_dist, res_target, mse_c)
            loss_total = self._dist_loss(total_l, target_dist, res_target, mse_c)
            if self.centered_micro_reg:
                mc = micro_l - micro_l.mean(dim=-1, keepdim=True)
                reg_micro = self.micro_reg_coef * mc.square().mean()
            else:
                reg_micro = self.micro_reg_coef * micro_l.square().mean()
            total = 0.5 * (loss_macro + loss_total) + reg_micro
            if target_short is not None and short_coef > 0.0:
                mse_short = 0.5 * (v_short_pred.float() - target_short.float()).square().mean()
                total = total + float(short_coef) * mse_short
            return total, mse_long


def _extract_wave_features(segments: list[dict], critic_enc, adapter: CrForgeObservationAdapter, device: torch.device) -> dict:
    ctx_list, hdr_list, ent_list, msk_list, ep_list, opp_list, cmh_list = [], [], [], [], [], [], []
    mc_list, sh_list, step_list, role_list = [], [], [], []
    role_map = {"current": 0, "historical": 1, "anchor": 2}
    games_total = 0
    max_e = 0
    raw_items = []

    for seg in segments:
        t_len = len(seg["raw_obs"])
        if t_len == 0:
            continue
        valid = np.asarray(seg["valid"], dtype=bool)
        learner = np.asarray(seg.get("learner_mask", np.ones(t_len, dtype=bool)), dtype=bool)
        truncated = np.asarray(seg.get("truncated", np.zeros(t_len, dtype=bool)), dtype=bool)
        eligible = valid & learner
        is_complete = (
            bool(seg.get("has_complete_prefix", len(seg.get("prefix_raw", ())) == 0))
            and bool(seg["terminated"][-1])
            and not bool(truncated.any())
            and bool(valid.all())
        )
        if not is_complete:
            continue
        mc_ret, mc_sel, games = complete_episode_returns(
            seg["rewards"][:, None], seg["terminated"][:, None], truncated[:, None], eligible[:, None], 0.9997
        )
        sh_ret, _, _ = complete_episode_returns(
            seg["rewards"][:, None], seg["terminated"][:, None], truncated[:, None], eligible[:, None], 0.975
        )
        if games <= 0:
            continue
        sel = mc_sel[:, 0] & eligible
        if not sel.any():
            continue
        games_total += games
        raw_items.append((seg, sel, mc_ret[:, 0].astype(np.float32), sh_ret[:, 0].astype(np.float32)))

    critic_enc.eval()
    bs = 12
    for i in range(0, len(raw_items), bs):
        batch = raw_items[i : i + bs]
        max_t = max(len(x[0]["raw_obs"]) for x in batch)
        b_n = len(batch)
        seat_ints = batch[0][0]["raw_obs"].shape[-1]
        obs_pad = np.zeros((b_n, max_t, seat_ints), dtype=np.int32)
        ep_pad = np.zeros((b_n, max_t, 24), dtype=np.int32)
        t_mask = np.zeros((b_n, max_t), dtype=bool)
        opp_c = np.zeros((b_n, 4), dtype=np.float32)

        for j, (seg, _, _, _) in enumerate(batch):
            tl = len(seg["raw_obs"])
            obs_pad[j, :tl] = seg["raw_obs"]
            if seg.get("enemy_priv") is not None:
                ep_pad[j, :tl] = seg["enemy_priv"]
            t_mask[j, :tl] = True
            rname = str(seg.get("opponent_role") or "current").lower()
            opp_c[j, 0] = 1.0 if rname == "anchor" else 0.0
            opp_c[j, 1] = 1.0 if rname == "historical" else 0.0
            opp_c[j, 2] = 1.0 if rname == "current" else 0.0
            raw_ema = seg.get("opponent_ema")
            opp_c[j, 3] = (0.5 if raw_ema is None else float(raw_ema)) - 0.5

        h_np, e_np, m_np = adapter(obs_pad)
        with torch.inference_mode():
            ht = torch.as_tensor(h_np, device=device)
            et = torch.as_tensor(e_np, device=device)
            mt = torch.as_tensor(m_np, device=device)
            tmt = torch.as_tensor(t_mask, device=device)
            ept = torch.as_tensor(ep_pad, device=device)
            oct_t = torch.as_tensor(opp_c, device=device)

            context, token, flat_e, flat_m, _, _, _, _, real_frames = critic_enc._encode_state_sequence(
                ht, et, mt, state=None, time_mask=tmt, need_tokens=True
            )
            ep_flat = ept.reshape(b_n * max_t, -1)
            priv_delta = critic_enc._encode_enemy_priv(ept, context.dtype).reshape(b_n * max_t, -1)
            if real_frames is not None:
                priv_delta = priv_delta.masked_fill(~real_frames[:, None], 0)
            priv_scale_flat = context.new_ones((b_n * max_t,), dtype=torch.float32)
            context = context + priv_delta
            flat_h = ht.reshape(b_n * max_t, -1)
            cat_embs = getattr(critic_enc.frame, "category_embeddings", None)
            row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
            cmh_ctx_delta, cmh_val_delta = critic_enc.critic_matchup_head.forward_microbatched(
                flat_h, flat_e, flat_m, token, row_emb,
                enemy_priv_flat=ep_flat, priv_scale_flat=priv_scale_flat, real_frames=real_frames, chunk_size=4096
            )
            if real_frames is not None:
                rf_b = real_frames.bool()
                cmh_ctx_delta = cmh_ctx_delta.masked_fill(~rf_b[:, None], 0)
                cmh_val_delta = cmh_val_delta.masked_fill(~rf_b, 0)
            context = context + cmh_ctx_delta.to(context.dtype)
            opp_3d = oct_t.unsqueeze(1).expand(b_n, max_t, -1)
            opp_flat = opp_3d.reshape(b_n * max_t, -1).float()
            opp_delta = critic_enc.opp_context_encoder(opp_3d.to(critic_enc.opp_context_encoder[0].weight.dtype)).to(context.dtype).reshape(b_n * max_t, -1)
            if real_frames is not None:
                opp_delta = opp_delta.masked_fill(~real_frames[:, None], 0)
            context = context + opp_delta

            ctx_3d = context.reshape(b_n, max_t, -1).half().cpu()
            hdr_3d = flat_h.reshape(b_n, max_t, -1).float().cpu()
            ent_4d = flat_e.reshape(b_n, max_t, flat_e.shape[1], flat_e.shape[2]).half().cpu()
            msk_3d = flat_m.reshape(b_n, max_t, flat_m.shape[1]).bool().cpu()
            ep_3d = ep_flat.reshape(b_n, max_t, -1).int().cpu()
            opp_3d_cpu = opp_flat.reshape(b_n, max_t, -1).float().cpu()
            cmh_2d = cmh_val_delta.reshape(b_n, max_t).float().cpu()

        for j, (seg, sel, mc_1d, sh_1d) in enumerate(batch):
            tl = len(seg["raw_obs"])
            idx_np = np.flatnonzero(sel[:tl])
            if len(idx_np) == 0:
                continue
            idx_t = torch.as_tensor(idx_np, dtype=torch.long)
            occ_e = max(1, int(msk_3d[j, idx_t].sum(dim=-1).max().item()) if msk_3d.shape[-1] > 0 else 1)
            max_e = max(max_e, occ_e)
            ctx_list.append(ctx_3d[j, idx_t])
            hdr_list.append(hdr_3d[j, idx_t])
            ent_list.append(ent_4d[j, idx_t, :occ_e])
            msk_list.append(msk_3d[j, idx_t, :occ_e])
            ep_list.append(ep_3d[j, idx_t])
            opp_list.append(opp_3d_cpu[j, idx_t])
            cmh_list.append(cmh_2d[j, idx_t])
            mc_list.append(torch.as_tensor(mc_1d[idx_np], dtype=torch.float32))
            sh_list.append(torch.as_tensor(sh_1d[idx_np], dtype=torch.float32))
            step_list.append(torch.as_tensor(idx_np, dtype=torch.int32))
            rid = role_map.get(str(seg.get("opponent_role") or "current").lower(), 0)
            role_list.append(torch.full((len(idx_np),), rid, dtype=torch.int8))

    padded_ent, padded_msk = [], []
    for e_c, m_c in zip(ent_list, msk_list):
        if e_c.shape[1] < max_e:
            pe = torch.zeros((e_c.shape[0], max_e, e_c.shape[2]), dtype=e_c.dtype)
            pm = torch.zeros((m_c.shape[0], max_e), dtype=torch.bool)
            pe[:, : e_c.shape[1]] = e_c
            pm[:, : m_c.shape[1]] = m_c
            padded_ent.append(pe); padded_msk.append(pm)
        else:
            padded_ent.append(e_c); padded_msk.append(m_c)

    return {
        "games": games_total,
        "frames": int(sum(len(x) for x in mc_list)),
        "ctx": torch.cat(ctx_list, dim=0),
        "hdr": torch.cat(hdr_list, dim=0),
        "ent": torch.cat(padded_ent, dim=0),
        "msk": torch.cat(padded_msk, dim=0),
        "ep": torch.cat(ep_list, dim=0),
        "opp": torch.cat(opp_list, dim=0),
        "cmh": torch.cat(cmh_list, dim=0),
        "mc": torch.cat(mc_list, dim=0),
        "short": torch.cat(sh_list, dim=0),
        "step": torch.cat(step_list, dim=0),
        "role": torch.cat(role_list, dim=0),
    }


def _metrics_subset(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) < 16:
        return {"ev": 0.0, "slope": 0.0, "rmse": 0.0, "corr": 0.0, "sign_acc": 0.0}
    err = y_pred - y_true
    vy = float(np.var(y_true))
    vp = float(np.var(y_pred))
    ev = float(1.0 - np.var(y_true - y_pred) / vy) if vy > 1e-8 else 0.0
    rmse = float(np.sqrt(np.mean(np.square(err))))
    if vy > 1e-8 and vp > 1e-8:
        cov = float(np.mean((y_true - np.mean(y_true)) * (y_pred - np.mean(y_pred))))
        corr = float(cov / np.sqrt(vy * vp))
        slope = float(cov / vp)
    else:
        corr, slope = 0.0, 0.0
    dec = (np.abs(y_pred) >= 0.10) & (np.abs(y_true) >= 0.10)
    sacc = float(np.mean(np.sign(y_pred[dec]) == np.sign(y_true[dec]))) if dec.any() else 0.0
    return {
        "ev": round(ev, 4),
        "corr": round(corr, 4),
        "slope": round(slope, 4),
        "rmse": round(rmse, 4),
        "bias": round(float(np.mean(err)), 4),
        "sign_acc": round(sacc, 4),
    }


def _evaluate_head_on_wave(head: nn.Module, wave: dict, device: torch.device) -> dict:
    head.eval()
    n = wave["frames"]
    preds = np.empty(n, dtype=np.float32)
    bs = 16384
    with torch.inference_mode():
        for s in range(0, n, bs):
            e = min(n, s + bs)
            vl, _, _, _ = head(
                wave["ctx"][s:e].to(device, dtype=torch.float32),
                wave["hdr"][s:e].to(device),
                flat_entities=wave["ent"][s:e].to(device, dtype=torch.float32),
                flat_entity_mask=wave["msk"][s:e].to(device),
                enemy_priv_flat=wave["ep"][s:e].to(device),
                opp_ctx_flat=wave["opp"][s:e].to(device),
                cmh_val_delta=wave["cmh"][s:e].to(device),
                tower_phi_weights=(0.15, 0.20, 0.15),
            )
            preds[s:e] = vl.float().cpu().numpy()
    yt = wave["mc"].numpy()
    st = wave["step"].numpy()
    rl = wave["role"].numpy()
    overall = _metrics_subset(yt, preds)
    early = _metrics_subset(yt[st < 150], preds[st < 150])
    mid = _metrics_subset(yt[(st >= 150) & (st < 300)], preds[(st >= 150) & (st < 300)])
    late = _metrics_subset(yt[st >= 300], preds[st >= 300])
    biases = [float(np.mean(preds[rl == r] - yt[rl == r])) for r in (0, 1, 2) if (rl == r).sum() >= 32]
    b_span = round(max(biases) - min(biases), 4) if len(biases) >= 2 else 0.0
    return {"overall": overall, "early_ev": early["ev"], "mid": mid, "late_ev": late["ev"], "bias_span": b_span}


def _evaluate_5arch_banking(head: nn.Module, critic_enc, vocab: Vocabulary, adapter: CrForgeObservationAdapter, device: torch.device) -> dict:
    head.eval()
    critic_enc.eval()
    _, summ_ids = get_unit_physics_tensors(int(critic_enc.cfg.vocab_size))

    def _rid(nm: str) -> int:
        r = vocab.row_id(nm)
        assert r >= 0, f"Unknown vocab row_id for {nm!r}"
        return r

    def _srid(nm: str) -> int:
        c = _rid(nm)
        if 0 <= c + 1 < summ_ids.numel():
            s = int(summ_ids[c + 1].item()) - 1
            if s >= 0:
                return s
        return c

    ARCHETYPES = {
        "GSP": (
            ["Elixir Collector", "ZapMachine", "Giant", "MiniPekka"], [6, 6, 5, 4],
            ["Elixir Collector", "ZapMachine", "Giant", "Rage", "Wizard", "DarkPrince", "MinionHorde", "MiniPekka"],
            ("MiniPekka", 1361), ("Elixir Collector", 1070), ("Giant", 4091, "ZapMachine", 1452)
        ),
        "Golem": (
            ["Elixir Collector", "Golem", "BabyDragon", "RageBarbarian"], [6, 8, 4, 4],
            ["Elixir Collector", "Golem", "BabyDragon", "RageBarbarian", "MegaMinion", "Tornado", "Lightning", "BarbLog"],
            ("RageBarbarian", 1282), ("Elixir Collector", 1070), ("Golem", 5120, "BabyDragon", 1152)
        ),
        "LavaLoon": (
            ["LavaHound", "Balloon", "MegaMinion", "Tombstone"], [7, 5, 3, 3],
            ["LavaHound", "Balloon", "MegaMinion", "Tombstone", "Fireball", "Zap", "SkeletonDragons", "Miner"],
            ("MegaMinion", 837), ("Tombstone", 530), ("LavaHound", 3581, "Balloon", 1680)
        ),
        "PEKKA": (
            ["Pekka", "BattleRam", "Assassin", "ElectroWizard"], [7, 4, 3, 4],
            ["Pekka", "BattleRam", "Assassin", "ElectroWizard", "Ghost", "EliteArcher", "Poison", "Zap"],
            ("ElectroWizard", 713), ("Tombstone", 530), ("Pekka", 3760, "BattleRam", 966)
        ),
        "Hog26": (
            ["HogRider", "Musketeer", "IceGolemite", "Cannon"], [4, 4, 2, 3],
            ["HogRider", "Musketeer", "IceGolemite", "Cannon", "Skeletons", "IceSpirits", "Fireball", "Log"],
            ("Musketeer", 721), ("Cannon", 896), ("HogRider", 1696, "Musketeer", 721)
        ),
    }

    ene_hand = [_rid(n) for n in ("Golem", "Wizard", "Zap", "MiniPekka")]
    ene_deck = [_rid(n) for n in ("Golem", "Wizard", "Zap", "MiniPekka", "BabyDragon", "MegaMinion", "Tornado", "RageBarbarian")]
    priv_row = np.zeros(24, dtype=np.int32)
    priv_row[0] = 60000; priv_row[3:7] = ene_hand; priv_row[7] = _rid("BabyDragon")
    priv_row[8:16] = ene_deck; priv_row[16:20] = [8, 5, 2, 4]
    ep_6 = np.broadcast_to(priv_row[None, None, :], (6, 1, 24)).copy()
    opp_ctx = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 6, dtype=torch.float32, device=device)

    old_head = critic_enc.critic_dual_head
    critic_enc.critic_dual_head = head
    ineq_pass = 0
    arch_pass = 0
    details = {}
    try:
        for aname, (hand_n, costs, deck_n, (du, dhp), (bu, bhp), (t1, hp1, t2, hp2)) in ARCHETYPES.items():
            own_hand = [_rid(n) for n in hand_n]
            own_deck = [_rid(n) for n in deck_n]
            def _mk(elix, extras=()):
                obs = np.zeros(S.SEAT_INTS, dtype=np.int32)
                obs[S.H_TICK] = 80; obs[S.H_ELIXIR] = elix
                obs[S.H_HAND_CARD:S.H_HAND_CARD + 4] = own_hand
                obs[S.H_HAND_COST:S.H_HAND_COST + 4] = costs
                obs[S.H_NEXT_CARD] = own_deck[4]; obs[S.H_DECK:S.H_DECK + 8] = own_deck
                obs[S.H_DECISION_TICKS] = 8; obs[S.H_PLAY_DELAY_TICKS] = 20; obs[S.H_EPISODE_STEP] = 10
                obs[S.H_TIME_MS] = 4000; obs[S.H_SECTION_LEFT_MS] = 176000
                obs[S.H_DECK_LEVEL:S.H_DECK_LEVEL + 8] = 11
                obs[S.H_TOWERS:S.H_TOWERS + 12] = [4837, 4837, 3041, 3041, 3041, 3041, 4837, 4837, 3041, 3041, 3041, 3041]
                towers = [
                    (0, 9000, 3000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
                    (0, 3500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
                    (0, 14500, 6500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
                    (1, 9000, 29000, 4837, 4837, "KingTower", S.F_ALIVE | S.F_BUILDING | S.F_KING),
                    (1, 3500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
                    (1, 14500, 25500, 3041, 3041, "PrincessTower", S.F_ALIVE | S.F_BUILDING | S.F_AWAKE),
                ]
                idx = 0
                for side, x, y, hp, mhp, tname, flg in towers:
                    at = S.HEADER_INTS + idx * S.ENTITY_INTS
                    obs[at + S.E_ID] = idx + 1; obs[at + S.E_KIND] = S.KIND_TOWER; obs[at + S.E_SIDE] = side
                    obs[at + S.E_ROW] = _rid(tname); obs[at + S.E_X] = x; obs[at + S.E_Y] = y
                    obs[at + S.E_HP] = hp; obs[at + S.E_MAX_HP] = mhp; obs[at + S.E_FLAGS] = flg; obs[at + S.E_LEVEL] = 11
                    idx += 1
                for side, unm, x, y, hp, mhp, flg in extras:
                    at = S.HEADER_INTS + idx * S.ENTITY_INTS
                    obs[at + S.E_ID] = idx + 1; obs[at + S.E_KIND] = S.KIND_CHARACTER; obs[at + S.E_SIDE] = side
                    obs[at + S.E_ROW] = _srid(unm); obs[at + S.E_X] = x; obs[at + S.E_Y] = y
                    obs[at + S.E_HP] = hp; obs[at + S.E_MAX_HP] = mhp; obs[at + S.E_FLAGS] = flg; obs[at + S.E_LEVEL] = 11
                    idx += 1
                obs[S.H_ENTITY_COUNT] = idx
                return obs

            push_y1 = 19500 if aname == "Hog26" else 12000
            raw_6 = np.stack([
                _mk(40000),
                _mk(60000),
                _mk(85000),
                _mk(5000, [(0, du, 14500, 15500, dhp, dhp, S.F_ALIVE | S.F_AWAKE)]),
                _mk(35000, [(0, bu, 11500, 2500, bhp, bhp, S.F_ALIVE | S.F_BUILDING | S.F_AWAKE)]),
                _mk(20000, [(0, t1, 3500, push_y1, hp1, hp1, S.F_ALIVE | S.F_AWAKE), (0, t2, 3500, 10500, hp2, hp2, S.F_ALIVE | S.F_AWAKE)]),
            ], axis=0)[:, None, :]
            h_np, e_np, m_np = adapter(raw_6)
            with torch.inference_mode():
                vals, _ = critic_enc.forward_state(
                    torch.as_tensor(h_np, device=device),
                    torch.as_tensor(e_np, device=device),
                    torch.as_tensor(m_np, device=device),
                    enemy_priv=torch.as_tensor(ep_6, device=device),
                    opp_context=opp_ctx,
                )
                v = vals[:, 0].float().cpu().numpy().tolist()
            d = {
                "b6_4": round(v[1] - v[0], 4),
                "b85_6": round(v[2] - v[1], 4),
                "b6_dump": round(v[1] - v[3], 4),
                "bld_4": round(v[4] - v[0], 4),
                "push_6": round(v[5] - v[1], 4),
            }
            p_cnt = sum(int(val > 0.0) for val in d.values())
            ineq_pass += p_cnt
            if p_cnt == 5:
                arch_pass += 1
            details[aname] = d
    finally:
        critic_enc.critic_dual_head = old_head
    return {"arch_pass": f"{arch_pass}/5", "ineq_pass": f"{ineq_pass}/25", "GSP": details["GSP"], "all": details}


def _train_variant(head: nn.Module, train_w: dict, device: torch.device, *, epochs: int, lr: float, wd: float = 0.03, bs: int = 2048, mse_anchor: float | None = None) -> None:
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.15)
    n = train_w["frames"]
    rng = np.random.default_rng(20261208)
    for _ in range(epochs):
        head.train()
        perm = torch.as_tensor(rng.permutation(n), dtype=torch.long)
        for s in range(0, n, bs):
            idx = perm[s : min(n, s + bs)]
            opt.zero_grad(set_to_none=True)
            vl, log_l, phi_t, vs = head(
                train_w["ctx"][idx].to(device, dtype=torch.float32),
                train_w["hdr"][idx].to(device),
                flat_entities=train_w["ent"][idx].to(device, dtype=torch.float32),
                flat_entity_mask=train_w["msk"][idx].to(device),
                enemy_priv_flat=train_w["ep"][idx].to(device),
                opp_ctx_flat=train_w["opp"][idx].to(device),
                cmh_val_delta=train_w["cmh"][idx].to(device),
                tower_phi_weights=(0.15, 0.20, 0.15),
            )
            kw = {"short_coef": 0.25}
            if mse_anchor is not None:
                kw["mse_anchor_coef"] = mse_anchor
            loss, _ = head.compute_loss(
                vl, log_l, phi_t, vs,
                train_w["mc"][idx].to(device),
                train_w["short"][idx].to(device),
                **kw,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda:0")
    tmp_dir = Path("/tmp/critic_v19_ablation")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cache_eval = Path("/tmp/critic_v19_waves_cache.pt")
    cache_train512 = Path("/tmp/critic_v19_train512.pt")
    try:
        ckpt_path = resolve_checkpoint_path(RUN / "ppo_latest.safetensors")
        tables = Path("/root/.crforge/tables/16.635.3")
        if not tables.is_dir():
            tables = next(Path("/root/.crforge/tables").glob("*"))
        vocab = Vocabulary.from_tables(tables)

        ckpt_full = load_checkpoint(ckpt_path, map_location="cpu", mmap=True)
        critic_enc = state_value_model_from_checkpoint(ckpt_full, device=device)
        critic_enc.tower_phi_weights = (0.15, 0.20, 0.15)
        critic_enc.set_freeze_encoder_for_dual_head(True)
        critic_enc.eval()

        class _AdapterSchema:
            header_ints = S.HEADER_INTS
            entity_ints = S.ENTITY_INTS
            max_entities = (S.SEAT_INTS - S.HEADER_INTS) // S.ENTITY_INTS
            seat_ints = S.SEAT_INTS
            scales = {"elixir_scale": 10000.0}
            header_fields = tuple(critic_enc.cfg.header_fields)
            entity_fields = tuple(critic_enc.cfg.entity_fields)
            def __init__(self):
                self.header = {}
                for i, nm in enumerate(self.header_fields):
                    self.header.setdefault(nm, []).append(i)

        adapter = CrForgeObservationAdapter(_AdapterSchema(), vocabulary_size=int(critic_enc.cfg.vocab_size), entity_bucket=0)

        cached = torch.load(cache_eval, map_location="cpu", weights_only=False)
        w_fut, w_ho = cached["w_fut"], cached["w_ho"]
        del cached

        if cache_train512.is_file():
            w_train = torch.load(cache_train512, map_location="cpu", weights_only=False)
        else:
            hdr = load_checkpoint_header(ckpt_path)
            saved = copy.deepcopy(hdr.get("training_args") or {})
            del hdr
            shutil.copyfile(RUN / "opponent_pool.json", tmp_dir / "opponent_pool.json")
            if (RUN / "opponents").is_dir():
                (tmp_dir / "opponents").symlink_to(RUN / "opponents")
            saved.update(
                out=str(tmp_dir),
                resume=str(ckpt_path),
                backup_dir=None,
                async_publication=False,
                bc_anchor=str(resolve_checkpoint_path(PREP / "anchor_actor.safetensors")),
                kl_anchor=str(resolve_checkpoint_path(RUN / "baseline_u0976_actor.safetensors")),
                updates=1,
                envs=192,
                steps=560,  # 560 * 0.4s = 224s per wave -> captures 100% full-duration Early+Mid+Late games!
                full_episode_bptt=True,
                env_threads=min(48, len(os.sched_getaffinity(0))),
                torch_threads=16,
                torch_interop_threads=4,
                turbo_rollout=True,
                decks=str(ROOT / "configs/decks_curated_100.yaml"),
                expand_decks=str(ROOT / "configs/decks_expansion_full_meta.yaml"),
                uniform_decks=True,
                focal_deck_prob=0.0,
                army_reward=0.0,
                overflow_penalty=0.0,
                current_opponent_fraction=0.38,
                historical_opponent_fraction=0.57,
                anchor_opponent_fraction=0.05,
                freeze_critic_encoder=True,
                progress_jsonl=str(tmp_dir / "progress.jsonl"),
                wandb=False,
            )
            print("[ablate_v19] Collecting 2 full-duration (steps=560) 151-deck training waves...", flush=True)
            trainer = PersistentStateSelfplay(SimpleNamespace(**saved))
            try:
                segs_tr = []
                for w in range(2):
                    ro = trainer.collect(save_rollout_buffer=False)
                    segs_tr.extend(ro["segments"])
                    print(f"[ablate_v19] FullTrainWave {w} collected ({len(ro['segments'])} segs, {time.time()-t0:.1f}s)", flush=True)
            finally:
                trainer.close()
            gc.collect(); torch.cuda.empty_cache()
            w_train = _extract_wave_features(segs_tr, critic_enc, adapter, device)
            del segs_tr; gc.collect(); torch.cuda.empty_cache()
            torch.save(w_train, cache_train512)

        print(
            f"[ablate_v19] Dataset Ready: Train={w_train['games']}g/{w_train['frames']}f, "
            f"Future={w_fut['games']}g/{w_fut['frames']}f, Holdout={w_ho['games']}g/{w_ho['frames']}f ({time.time()-t0:.1f}s)",
            flush=True,
        )

        cfg = critic_enc.cfg
        base_v18 = copy.deepcopy(critic_enc.critic_dual_head).to(device)
        results = {}

        # 0) Untouched Live V18
        results["0_Live_V18_Online"] = {
            "future": _evaluate_head_on_wave(base_v18, w_fut, device),
            "holdout": _evaluate_head_on_wave(base_v18, w_ho, device),
            "banking": _evaluate_5arch_banking(base_v18, critic_enc, vocab, adapter, device),
        }

        # 1) Same-Compute V18 Continuation (exact V18 architecture & loss continued 6 epochs at 4.5e-5)
        h1 = copy.deepcopy(base_v18).to(device)
        _train_variant(h1, w_train, device, epochs=6, lr=4.5e-5, wd=0.04, bs=2048, mse_anchor=0.25)
        results["1_V18_SameCompute"] = {
            "future": _evaluate_head_on_wave(h1, w_fut, device),
            "holdout": _evaluate_head_on_wave(h1, w_ho, device),
            "banking": _evaluate_5arch_banking(h1, critic_enc, vocab, adapter, device),
        }
        del h1

        # 2) Warm-start V19a: Calibration + Unchoked Stage 2 ONLY (enable_mid_phys=False, enable_logit_scale=True)
        h2 = CriticV19DualHead(cfg, dropout=0.12, trunk_dropout=0.05, micro_reg_coef=0.004, mse_anchor_coef=1.0, enable_mid_phys=False, enable_logit_scale=True).to(device)
        h2.load_from_v18(base_v18)
        _train_variant(h2, w_train, device, epochs=6, lr=6.0e-5, wd=0.03, bs=2048)
        results["2_V19a_Warm_CalibUnchoke"] = {
            "future": _evaluate_head_on_wave(h2, w_fut, device),
            "holdout": _evaluate_head_on_wave(h2, w_ho, device),
            "banking": _evaluate_5arch_banking(h2, critic_enc, vocab, adapter, device),
            "logit_scale": round(float(h2.logit_scale.item()), 4),
        }
        del h2

        # 3) Warm-start V19b: +20 Mid-Phase & Omniscient Physics ONLY (V18 dropout/reg/mse, enable_logit_scale=False)
        h3 = CriticV19DualHead(cfg, dropout=0.45, trunk_dropout=0.20, micro_reg_coef=0.040, centered_micro_reg=False, mse_anchor_coef=0.25, enable_mid_phys=True, enable_logit_scale=False).to(device)
        h3.load_from_v18(base_v18)
        _train_variant(h3, w_train, device, epochs=6, lr=6.0e-5, wd=0.04, bs=2048)
        results["3_V19b_Warm_MidPhys73"] = {
            "future": _evaluate_head_on_wave(h3, w_fut, device),
            "holdout": _evaluate_head_on_wave(h3, w_ho, device),
            "banking": _evaluate_5arch_banking(h3, critic_enc, vocab, adapter, device),
        }
        del h3

        # 4) Warm-start V19_Full: +20 Mid-Phase & Omniscient Physics + Calibrated logit_scale + Unchoked Stage 2
        h4 = CriticV19DualHead(cfg, dropout=0.15, trunk_dropout=0.08, micro_reg_coef=0.006, mse_anchor_coef=1.0, enable_mid_phys=True, enable_logit_scale=True, mid_ctx_dim=64).to(device)
        h4.load_from_v18(base_v18)
        # Verify step-0 exact preservation!
        ev_step0 = _evaluate_head_on_wave(h4, w_fut, device)["mid"]["ev"]
        _train_variant(h4, w_train, device, epochs=6, lr=6.0e-5, wd=0.03, bs=2048)
        results["4_V19_Warm_Full"] = {
            "step0_fut_mid_ev": ev_step0,
            "future": _evaluate_head_on_wave(h4, w_fut, device),
            "holdout": _evaluate_head_on_wave(h4, w_ho, device),
            "banking": _evaluate_5arch_banking(h4, critic_enc, vocab, adapter, device),
            "logit_scale": round(float(h4.logit_scale.item()), 4),
        }
        del h4

        # 5) Cold-start V18 (25 epochs full scratch convergence)
        torch.manual_seed(20261208)
        h5 = CriticDualDistributionalHead(cfg).to(device)
        _train_variant(h5, w_train, device, epochs=25, lr=4.0e-4, wd=0.04, bs=2048, mse_anchor=0.25)
        results["5_Cold_V18_Scratch"] = {
            "future": _evaluate_head_on_wave(h5, w_fut, device),
            "holdout": _evaluate_head_on_wave(h5, w_ho, device),
            "banking": _evaluate_5arch_banking(h5, critic_enc, vocab, adapter, device),
        }
        del h5

        # 6) Cold-start V19_Full (25 epochs full scratch convergence)
        torch.manual_seed(20261208)
        h6 = CriticV19DualHead(cfg, dropout=0.15, trunk_dropout=0.08, micro_reg_coef=0.006, mse_anchor_coef=1.0, enable_mid_phys=True, enable_logit_scale=True, mid_ctx_dim=64).to(device)
        _train_variant(h6, w_train, device, epochs=25, lr=4.0e-4, wd=0.03, bs=2048)
        results["6_Cold_V19_Scratch"] = {
            "future": _evaluate_head_on_wave(h6, w_fut, device),
            "holdout": _evaluate_head_on_wave(h6, w_ho, device),
            "banking": _evaluate_5arch_banking(h6, critic_enc, vocab, adapter, device),
            "logit_scale": round(float(h6.logit_scale.item()), 4),
        }
        del h6

        summary = {
            "dataset": {
                "train_games": w_train["games"],
                "train_frames": w_train["frames"],
                "future_games": w_fut["games"],
                "future_frames": w_fut["frames"],
                "holdout_games": w_ho["games"],
                "holdout_frames": w_ho["frames"],
            },
            "results": results,
            "total_seconds": round(time.time() - t0, 1),
        }
        (RUN / "v19_mid_critic_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("ABLATE_V19_JSON_DONE", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
