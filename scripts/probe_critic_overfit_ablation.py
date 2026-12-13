#!/usr/bin/env python3
"""1024-State x K=32 Branched Low-Noise Critic Overfit & 6-Way Value-Head / Unfreeze / Target-Noise Ablation.

Directly tests the four root-cause hypotheses for Mid-game dynamic combat valuation (`Mid EV* = 0.0664`):
  - Dataset: `N = 1024` independent root states (`768` Train matches / `256` disjoint Held-out Test matches,
    zero match overlap, max 2 states/match >= 40s apart), stratified 50% Complex/Rare Tactical Combat
    (doomed swarm vs active splasher, air threat clash, heavy tank vs DPS clash, multi-unit bridge clash)
    and 50% General Early/Mid/Late 151-deck self-play. Each root state is rolled out `K = 32` independent
    full games (`32,768` games total) via `fork_from_lane` + CUDA-Graphed `FastInPlaceRolloutRunner`.
  - 6-Way Controlled Ablation on identical `(768 Train, 256 Test)`:
      0. `M0_Live_V19_ZeroShot`: Current live `ppo_latest.safetensors` Critic out-of-the-box.
      1. `A0_V19_Frozen_ProdReg` (`170K` params): Frozen backbone + current `V19` Value Head
         (`SB53 + mid20 + BN48`, `Dropout=0.45`, `macro.detach()`, `micro_reg=0.04`, `token` discarded) on `K=32`.
      2. `A0b_V19_Frozen_Unreg` (`170K` params): Frozen backbone + `V19` Value Head WITHOUT regularization choke
         (`dropout=0.0`, `micro_reg=0.0`, joint macro+micro, still `token` discarded) on `K=32`.
      3. `A1_EntityInteract_Frozen` (`~2.4M` params): Frozen backbone + `EntityInteractionValueHead`
         (retains per-entity `token [B, E, D]` + explicit unit physics/kinematics + 2D pairwise weapon-range /
         splash / domain relative-geometry attention bias + own/enemy playable hand counter physics tokens,
         100% deck-ID-free) trained on `K=32` targets.
      4. `A2_EntityInteract_Unfrozen` (`~95M` trainable): Unfreezes `self.frame` (Entity Set Transformer) +
         `to_temporal` + Top-4 `self.temporal` KDA/GQA blocks + `privileged_encoder` over an 8-step (`3.2s`)
         live combat window + `EntityInteractionValueHead`, trained end-to-end on `K=32` targets.
      5. `A3_EntityInteract_NoisyK1` (`~2.4M` params): Same `A1` `EntityInteractionValueHead`, but trained on
         single-trajectory `K=1` MC targets `G^(1)` (matching online PPO's noisy target), evaluated on `K=32` Test!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("CRRL_ALLOW_TF32", "0")
os.environ.setdefault("CRRL_VARLEN_ENTITY", "1")
os.environ.setdefault("CRRL_KDA_FUSED_PROJECTIONS", "1")
os.environ.setdefault("CRRL_KDA_FUSED_STEP", "1")
os.environ.setdefault("CRRL_GQA_FUSED_APPEND", "1")
os.environ.setdefault("CRRL_SPARSE_PLACEMENT", "1")
os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Xmx16g -Xms4g -XX:+UseG1GC -XX:MaxGCPauseMillis=10")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / ".cache/vendor/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cr_rl.checkpoint_io import load_checkpoint, resolve_checkpoint_path
from cr_rl.client.schema_v4 import SchemaV4 as S
from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.envs.crforge import CrForgeVector
from cr_rl.models.critic_value_head import CriticDualDistributionalHead
from cr_rl.models.rollout_turbo import FastInPlaceRolloutRunner, GPUObservationAdapter
from cr_rl.models.state_policy import (
    GQAState,
    KDAState,
    PolicyMemory,
    TemporalState,
    enemy_priv_indices,
    rebind_memory,
    slice_memory,
    stack_memories,
    state_model_from_checkpoint,
    state_value_model_from_checkpoint,
)
from cr_rl.models.unit_physics_v4 import PHYSICS_DIM, get_unit_physics_tensors, get_unit_worth_tensor
from cr_rl.training.rewards import RewardConfig, shaped_rewards
from cr_rl.training.state_ppo import burn_in_memory


GAMMA = 0.9997
DECISION_TICKS = 8
COMBAT_WIN = 8  # 8 steps = 3.2s live combat trajectory window for A2 unfrozen backbone BPTT


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_a = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    vx = float(np.var(x))
    vy = float(np.var(y))
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / np.sqrt(vx * vy))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _pearson(_rankdata_avg(x), _rankdata_avg(y))


def eval_subset(y_pred: np.ndarray, y_true: np.ndarray, within_var: np.ndarray, mask: np.ndarray, k_ro: int) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    if len(idx) < 4:
        return {"n": int(len(idx))}
    yp = np.asarray(y_pred[idx], dtype=np.float64)
    yt = np.asarray(y_true[idx], dtype=np.float64)
    wv = np.asarray(within_var[idx], dtype=np.float64)
    var_t = float(np.var(yt))
    var_p = float(np.var(yp))
    mse = float(np.mean(np.square(yt - yp)))
    err_var = float(np.var(yt - yp))
    ev = float(1.0 - err_var / var_t) if var_t > 1e-12 else float("nan")
    cov = float(np.mean((yt - np.mean(yt)) * (yp - np.mean(yp))))
    slope = float(cov / var_p) if var_p > 1e-12 else 0.0
    rem_noise = float(np.mean(wv)) / float(max(1, k_ro))
    true_var = max(1e-6, var_t - rem_noise)
    true_err = max(0.0, err_var - rem_noise)
    ev_star = float(1.0 - true_err / true_var)
    return {
        "n": int(len(idx)),
        "ev_raw": round(ev, 4),
        "ev_star": round(ev_star, 4),
        "pearson_r": round(_pearson(yp, yt), 4),
        "spearman_rho": round(_spearman(yp, yt), 4),
        "calib_slope": round(slope, 4),
        "bias": round(float(np.mean(yp - yt)), 4),
        "mae": round(float(np.mean(np.abs(yp - yt))), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
    }


def full_eval_report(y_pred: np.ndarray, meta: dict[str, np.ndarray], k_ro: int) -> dict[str, Any]:
    yt = meta["v_mc"]
    wv = meta["within_var"]
    ph = meta["phase"]
    cx = meta["is_complex"]
    cat = meta["category"]
    N = len(yt)
    out = {
        "overall": eval_subset(y_pred, yt, wv, np.ones(N, dtype=bool), k_ro),
        "early": eval_subset(y_pred, yt, wv, ph == 0, k_ro),
        "mid": eval_subset(y_pred, yt, wv, ph == 1, k_ro),
        "late": eval_subset(y_pred, yt, wv, ph == 2, k_ro),
        "complex_combat": eval_subset(y_pred, yt, wv, cx == 1, k_ro),
        "normal_general": eval_subset(y_pred, yt, wv, cx == 0, k_ro),
        "splash_vs_swarm": eval_subset(y_pred, yt, wv, cat == 1, k_ro),
    }
    return out


def classify_combat_frame(raw_row: np.ndarray, phys_np: np.ndarray, worth_np: np.ndarray) -> tuple[int, str]:
    """Return `(category_id, category_name)` if `raw_row` is a high-interaction dynamic combat state, else `(0, '')`.

    Categories:
      1: `splash_vs_swarm` (active splasher + fragile multi-unit swarm on board nearby OR in hand!)
      2: `air_clash` (active >=3e air threat engaged on board)
      3: `tank_dps_clash` (active >=5e tank engaged on board with defenders)
      4: `multi_unit_clash` (>=4 live combat troops with >=4e worth on BOTH sides actively fighting)
    """
    t_ms = int(raw_row[S.H_TIME_MS])
    if t_ms < 18000 or t_ms > 285000:
        return 0, ""
    if abs(int(raw_row[S.H_CROWNS]) - int(raw_row[S.H_CROWNS_ENEMY])) > 1:
        return 0, ""

    n_ent = min(int(raw_row[S.H_ENTITY_COUNT]), (len(raw_row) - S.HEADER_INTS) // S.ENTITY_INTS)
    own_worth = 0.0
    ene_worth = 0.0
    own_cnt = 0
    ene_cnt = 0
    own_aoe_a = ene_aoe_a = False
    own_aoe_g = ene_aoe_g = False
    own_swm_air = ene_swm_air = False
    own_swm_gnd = ene_swm_gnd = False
    air_threat = False
    tank_clash = False

    for i in range(n_ent):
        at = S.HEADER_INTS + i * S.ENTITY_INTS
        if int(raw_row[at + S.E_KIND]) != S.KIND_CHARACTER:
            continue
        hp = int(raw_row[at + S.E_HP])
        flg = int(raw_row[at + S.E_FLAGS])
        if hp <= 0 or (flg & S.F_ALIVE) == 0:
            continue
        side = int(raw_row[at + S.E_SIDE])
        rid = int(raw_row[at + S.E_ROW])
        p_i = rid + 1 if 0 <= rid + 1 < len(phys_np) else 0
        ep = phys_np[p_i]
        if ep[0] > 0.5:  # skip static buildings in troop counts
            continue
        ew = float(worth_np[p_i])
        y = int(raw_row[at + S.E_Y])
        is_fly = ep[2] > 0.5
        is_frag_swm = (ep[12] >= 0.35) and (ep[13] <= 0.78)
        if side == 0:
            own_cnt += 1
            own_worth += ew
            if ep[6] >= 0.85:
                own_aoe_a = True
            if ep[7] >= 0.85:
                own_aoe_g = True
            if is_frag_swm:
                if is_fly:
                    own_swm_air = True
                else:
                    own_swm_gnd = True
            if is_fly and ew >= 3.0 and y >= 11000:
                air_threat = True
            if (not is_fly) and ep[13] >= 0.80 and ew >= 5.0 and y >= 11500:
                tank_clash = True
        else:
            ene_cnt += 1
            ene_worth += ew
            if ep[6] >= 0.85:
                ene_aoe_a = True
            if ep[7] >= 0.85:
                ene_aoe_g = True
            if is_frag_swm:
                if is_fly:
                    ene_swm_air = True
                else:
                    ene_swm_gnd = True
            if is_fly and ew >= 3.0 and y <= 21000:
                air_threat = True
            if (not is_fly) and ep[13] >= 0.80 and ew >= 5.0 and y <= 20500:
                tank_clash = True

    if own_cnt + ene_cnt < 2:
        return 0, ""

    # 1. Board or imminent Splash vs Fragile Swarm (directly captures "5e MinionHorde safe vs doomed against Wizard"!)
    hands = raw_row[S.H_HAND_CARD : S.H_HAND_CARD + 4].astype(np.int64)
    c_idx = np.clip(hands + 1, 0, len(phys_np) - 1)
    c_phys = phys_np[c_idx]
    hand_swm_a = any((c_phys[s, 12] >= 0.35) and (c_phys[s, 2] > 0.5) and (c_phys[s, 1] < 0.5) for s in range(4) if hands[s] >= 0)
    hand_swm_g = any((c_phys[s, 12] >= 0.35) and (c_phys[s, 2] < 0.5) and (c_phys[s, 1] < 0.5) for s in range(4) if hands[s] >= 0)

    if (
        (own_swm_air and ene_aoe_a)
        or (own_swm_gnd and ene_aoe_g)
        or (ene_swm_air and own_aoe_a)
        or (ene_swm_gnd and own_aoe_g)
        or (ene_aoe_a and hand_swm_a and own_worth + ene_worth >= 4.0)
        or (ene_aoe_g and hand_swm_g and own_worth + ene_worth >= 4.0)
    ):
        return 1, "splash_vs_swarm"

    if air_threat and (own_cnt >= 1 and ene_cnt >= 1):
        return 2, "air_clash"

    if tank_clash and (own_cnt >= 1 and ene_cnt >= 1):
        return 3, "tank_dps_clash"

    if own_cnt >= 2 and ene_cnt >= 2 and own_worth >= 4.0 and ene_worth >= 4.0:
        return 4, "multi_unit_clash"

    return 0, ""


class PairwiseGeometryAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention with 2D Pairwise Weapon-Range / Splash / Domain Relative Attention Bias."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, ffn_dim: int = 512, dropout: float = 0.12) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor, pair_bias: torch.Tensor) -> torch.Tensor:
        """`x`: `[B, M, D]`, `key_valid`: `[B, M]` bool, `pair_bias`: `[B, H, M, M]`."""
        B, M, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).reshape(B, M, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, M, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim) + pair_bias
        scores = scores.masked_fill(~key_valid[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, M, D)
        x = x + self.out_proj(out) * key_valid[:, :, None].float()
        x = x + self.ffn(self.norm2(x)) * key_valid[:, :, None].float()
        return x


class EntityInteractionValueHead(nn.Module):
    """Deck-ID-Free Pairwise 2D Combat-Geometry & Playable-Hand Entity Cross-Attention HL-Gauss Critic Head.

    Replaces the 170K static-scalar `BN48` bottleneck with explicit multi-entity dynamic combat reasoning:
      - Consumes per-entity `token [B, E, entity_dim]` from `self.frame` + 22-dim explicit unit physics/kinematics.
      - Adds 8 virtual hand-counter tokens (`4` own hand cards + `4` omniscient enemy hand cards from `enemy_priv`)
        represented purely by unit physics + elixir cost + immediate affordability (ZERO static deck IDs!).
      - Computes a 10-dim pairwise 2D combat-interaction tensor `(dx, dy, dist, weapon_range_margin,
        splash_kill_zone, air/gnd_domain_can_hit, same_lane, same/opp_side)` biasing 3 layers of 8-head
        Entity-Hand Self-Attention so troops attend directly to their imminent attackers/targets/counters!
      - Outputs 81-bin HL-Gauss residual distribution `v_long = E[bins] - phi_tower`.
    """

    NUM_BINS: int = 81
    V_MIN: float = -1.50
    V_MAX: float = 1.50
    MAX_BOARD_ENT: int = 32

    def __init__(self, cfg, ref_dual_head: CriticDualDistributionalHead, *, d_model: int = 256, n_layers: int = 3, dropout: float = 0.12) -> None:
        super().__init__()
        self.entity_dim = int(cfg.entity_dim)
        self.temporal_dim = int(cfg.temporal_dim)
        self.vocab_size = int(cfg.vocab_size)
        self.d_model = int(d_model)
        self.n_heads = 8

        # Reuse exact non-trainable physics & bin buffers + feature extractor from `ref_dual_head`
        self.register_buffer("bin_centers", ref_dual_head.bin_centers.clone(), persistent=False)
        self.register_buffer("bin_edges", ref_dual_head.bin_edges.clone(), persistent=False)
        self.register_buffer("unit_physics", ref_dual_head.unit_physics.clone(), persistent=False)
        self.register_buffer("unit_worth", ref_dual_head.unit_worth.clone(), persistent=False)
        self.register_buffer("summon_row_ids", ref_dual_head.summon_row_ids.clone(), persistent=False)
        self.hl_sigma = float(ref_dual_head.hl_sigma)

        self.e_kind_idx = ref_dual_head.e_kind_idx
        self.e_side_idx = ref_dual_head.e_side_idx
        self.e_row_idx = ref_dual_head.e_row_idx
        self.e_x_idx = ref_dual_head.e_x_idx
        self.e_y_idx = ref_dual_head.e_y_idx
        self.e_hp_idx = ref_dual_head.e_hp_idx
        self.e_mhp_idx = ref_dual_head.e_mhp_idx
        self.e_shield_idx = ref_dual_head.e_shield_idx
        self.own_elix_col = ref_dual_head.own_elix_col
        self.own_res_col = ref_dual_head.own_res_col
        self.own_hand_cols = ref_dual_head.own_hand_cols

        # Token projections: [CLS] (1) + OwnHand (4) + EneHand (4) + BoardEntities (<=32) = 41 tokens
        self.cls_proj = nn.Sequential(
            nn.LayerNorm(self.temporal_dim + 73),
            nn.Dropout(dropout),
            nn.Linear(self.temporal_dim + 73, d_model),
            nn.GELU(),
        )
        self.ent_tok_norm = nn.LayerNorm(self.entity_dim)
        self.ent_proj = nn.Sequential(
            nn.Linear(self.entity_dim + 23, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.hand_proj = nn.Sequential(
            nn.Linear(PHYSICS_DIM + 6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.role_emb = nn.Embedding(4, d_model)  # 0: CLS, 1: own_hand, 2: ene_hand, 3: board_entity

        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.GELU(),
            nn.Linear(32, self.n_heads),
        )
        self.blocks = nn.ModuleList(
            [PairwiseGeometryAttentionBlock(d_model=d_model, n_heads=self.n_heads, ffn_dim=2 * d_model, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Joint Readout: CLS (256) + OwnBoardPool (256) + EneBoardPool (256) + HandCounterPool (256) + SB53 + Mid20 = 1097
        readout_in = 4 * d_model + 73
        self.readout_mlp = nn.Sequential(
            nn.LayerNorm(readout_in),
            nn.Dropout(dropout),
            nn.Linear(readout_in, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, self.NUM_BINS),
        )
        self.sb_skip = nn.Linear(73, self.NUM_BINS)
        nn.init.zeros_(self.readout_mlp[-1].weight)
        nn.init.zeros_(self.readout_mlp[-1].bias)
        nn.init.zeros_(self.sb_skip.weight)
        nn.init.zeros_(self.sb_skip.bias)

    def hl_gauss_targets(self, residual_targets: torch.Tensor) -> torch.Tensor:
        half_span = 0.02
        clamped = residual_targets.float().clamp(self.V_MIN + half_span, self.V_MAX - half_span)
        inv_s2 = 1.0 / (float(self.hl_sigma) * math.sqrt(2.0))
        cdf = 0.5 * (1.0 + torch.special.erf((self.bin_edges[None, :] - clamped[:, None]) * inv_s2))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def _card_summon_physics(self, card_ids_1based: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_clamped = card_ids_1based.clamp(0, self.vocab_size)
        p_direct = self.unit_physics[c_clamped]
        w_direct = self.unit_worth[c_clamped]
        sum_idx = self.summon_row_ids[c_clamped].clamp(0, self.vocab_size)
        has_sum = (sum_idx > 0) & (p_direct[:, :, 1] < 0.5)
        p_sum = self.unit_physics[sum_idx]
        p_out = torch.where(has_sum.unsqueeze(-1), p_sum, p_direct)
        return p_out, w_direct

    def forward(
        self,
        context_flat: torch.Tensor,
        token_flat: torch.Tensor,
        flat_header: torch.Tensor,
        flat_entities: torch.Tensor,
        flat_entity_mask: torch.Tensor,
        enemy_priv_flat: torch.Tensor,
        sb_53: torch.Tensor,
        mid_20: torch.Tensor,
        phi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=context_flat.device.type, enabled=False):
            B = context_flat.shape[0]
            dev = context_flat.device
            sb73 = torch.cat([sb_53.float(), mid_20.float()], dim=-1)

            # 1. [CLS] global context token `[B, 1, D]`
            cls_tok = self.cls_proj(torch.cat([context_flat.float(), sb73], dim=-1)).unsqueeze(1)
            cls_tok = cls_tok + self.role_emb.weight[0].view(1, 1, -1)

            # 2. Own 4 hand cards + Enemy 4 hand cards (pure physics + affordability, ZERO deck ID memorization!)
            own_avail = (flat_header[:, self.own_elix_col].float() * 10.0 - flat_header[:, self.own_res_col].float().clamp_min(0.0) * 10.0).clamp(0.0, 10.0)
            if len(self.own_hand_cols) == 4:
                own_raw_c = flat_header[:, list(self.own_hand_cols)].float()
                own_cids = torch.where(own_raw_c >= -0.5, (own_raw_c * float(self.vocab_size)).round().long() + 1, torch.zeros_like(own_raw_c, dtype=torch.long))
            else:
                own_cids = torch.zeros((B, 4), dtype=torch.long, device=dev)
            own_p, own_w = self._card_summon_physics(own_cids)
            own_aff = (own_avail[:, None] >= own_w.clamp_min(1.0) - 0.05).float()
            own_def = ((own_w - own_avail[:, None]).clamp(0.0, 10.0)) / 10.0
            own_h_valid = (own_cids > 0)
            own_h_in = torch.cat(
                [
                    own_p,
                    (own_w / 10.0).unsqueeze(-1),
                    own_aff.unsqueeze(-1),
                    own_def.unsqueeze(-1),
                    (own_avail[:, None].expand(-1, 4) / 10.0).unsqueeze(-1),
                    torch.ones((B, 4, 1), device=dev),
                    torch.zeros((B, 4, 1), device=dev),
                ],
                dim=-1,
            )
            own_h_tok = self.hand_proj(own_h_in) + self.role_emb.weight[1].view(1, 1, -1)

            ene_avail = ((enemy_priv_flat[:, 0].float() - enemy_priv_flat[:, 1].float().clamp_min(0.0)).clamp(0.0, 100000.0)) / 10000.0
            ene_cids_raw = enemy_priv_flat[:, 3:7].long()
            ene_cids = torch.where(ene_cids_raw >= 0, (ene_cids_raw + 1).clamp(0, self.vocab_size), torch.zeros_like(ene_cids_raw))
            ene_costs = enemy_priv_flat[:, 16:20].float().clamp(0.0, 10.0)
            ene_p, ene_w = self._card_summon_physics(ene_cids)
            ene_c_eff = torch.where(ene_costs > 0, ene_costs, ene_w)
            ene_aff = ((ene_avail[:, None] >= ene_c_eff - 0.05) & (enemy_priv_flat[:, 20:24] == 0)).float()
            ene_def = ((ene_c_eff - ene_avail[:, None]).clamp(0.0, 10.0)) / 10.0
            ene_h_valid = (ene_cids > 0)
            ene_h_in = torch.cat(
                [
                    ene_p,
                    (ene_c_eff / 10.0).unsqueeze(-1),
                    ene_aff.unsqueeze(-1),
                    ene_def.unsqueeze(-1),
                    (ene_avail[:, None].expand(-1, 4) / 10.0).unsqueeze(-1),
                    torch.zeros((B, 4, 1), device=dev),
                    torch.ones((B, 4, 1), device=dev),
                ],
                dim=-1,
            )
            ene_h_tok = self.hand_proj(ene_h_in) + self.role_emb.weight[2].view(1, 1, -1)

            # 3. Board Entities (`E_cap <= 32` highest-priority live characters/buildings/projectiles)
            E_lim = min(self.MAX_BOARD_ENT, flat_entities.shape[1])
            ent_f = flat_entities[:, :E_lim].float()
            tok_f = token_flat[:, :E_lim].float()
            emask = flat_entity_mask[:, :E_lim].bool()

            kind_id = (ent_f[:, :, self.e_kind_idx] * 8.0).round().long()
            hp_raw = ent_f[:, :, self.e_hp_idx].clamp_min(0.0)
            mhp_raw = ent_f[:, :, self.e_mhp_idx].clamp_min(1e-4)
            sh_raw = ent_f[:, :, self.e_shield_idx].clamp_min(0.0) if self.e_shield_idx >= 0 else torch.zeros_like(hp_raw)
            alive = emask & (((kind_id == 1) & ((hp_raw + sh_raw) > 1e-5)) | (kind_id >= 2))

            side_v = (ent_f[:, :, self.e_side_idx] * 2.0).round().long()
            is_own = (side_v == 0).float()
            is_ene = (side_v == 1).float()
            raw_erow = ent_f[:, :, self.e_row_idx]
            rids = (raw_erow * float(self.vocab_size)).round().long() + 1
            rids = torch.where(alive & (raw_erow >= 0.0) & (rids <= self.vocab_size), rids, torch.zeros_like(rids))
            ep_phys = self.unit_physics[rids]  # [B, E, 16]

            # Arena coordinates in tiles: x in [0, 18] (center=9), y in [0, 32] (river=16)
            x_tiles = ent_f[:, :, self.e_x_idx].clamp(0.0, 1.0) * 18.0
            y_tiles = ent_f[:, :, self.e_y_idx].clamp(0.0, 1.0) * 32.0
            hp_ratio = ((hp_raw + sh_raw) / (mhp_raw + sh_raw).clamp_min(1e-4)).clamp(0.0, 1.5)
            hp_log = torch.log1p((hp_raw + sh_raw) * 10.0) / 3.0

            kin = torch.stack(
                [
                    is_own,
                    is_ene,
                    (x_tiles - 9.0) / 9.0,
                    (y_tiles - 16.0) / 16.0,
                    (y_tiles - 16.0).abs() / 16.0,
                    hp_ratio,
                    hp_log,
                ],
                dim=-1,
            )
            ent_in = torch.cat([self.ent_tok_norm(tok_f), ep_phys, kin], dim=-1)
            ent_tok = self.ent_proj(ent_in) + self.role_emb.weight[3].view(1, 1, -1)

            # Concatenate all tokens: M = 1 + 4 + 4 + E_lim
            x_seq = torch.cat([cls_tok, own_h_tok, ene_h_tok, ent_tok], dim=1)
            cls_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
            seq_valid = torch.cat([cls_valid, own_h_valid, ene_h_valid, alive], dim=1)
            M = x_seq.shape[1]

            # 4. Pairwise 2D Combat-Interaction Relative Geometry Bias `[B, H, M, M]`
            pair_feat = torch.zeros((B, M, M, 10), dtype=torch.float32, device=dev)
            if E_lim > 0:
                dx = (x_tiles[:, :, None] - x_tiles[:, None, :]) / 18.0
                dy = (y_tiles[:, :, None] - y_tiles[:, None, :]) / 32.0
                dist_tiles = torch.sqrt(
                    torch.square(x_tiles[:, :, None] - x_tiles[:, None, :])
                    + torch.square(y_tiles[:, :, None] - y_tiles[:, None, :])
                    + 1e-4
                )
                # Attacker `j` (key) engaging target `i` (query)
                rng_j = ep_phys[:, :, 8] * 12.0  # weapon range in tiles
                in_rng_ji = ((rng_j[:, None, :] + 1.5 - dist_tiles) / 4.0).clamp(-1.5, 1.5)
                i_fly = ep_phys[:, :, 2] > 0.5
                j_t_air = ep_phys[:, :, 3] > 0.5
                j_t_gnd = ep_phys[:, :, 4] > 0.5
                j_only_b = ep_phys[:, :, 5] > 0.5
                i_bldg = ep_phys[:, :, 0] > 0.5
                can_hit_ji = (
                    torch.where(i_fly[:, :, None], j_t_air[:, None, :], j_t_gnd[:, None, :])
                    & (~j_only_b[:, None, :] | i_bldg[:, :, None])
                ).float()
                j_aoe = torch.where(i_fly[:, :, None], ep_phys[:, None, :, 6] >= 0.85, ep_phys[:, None, :, 7] >= 0.85).float()
                i_swm = (ep_phys[:, :, 12] >= 0.35).float()[:, :, None]
                opp_side = (side_v[:, :, None] != side_v[:, None, :]).float()
                same_side = 1.0 - opp_side
                splash_threat_ji = opp_side * can_hit_ji * j_aoe * i_swm * ((9.0 - dist_tiles) / 6.0).clamp(0.0, 1.0)
                same_lane = (((x_tiles[:, :, None] - 9.0) * (x_tiles[:, None, :] - 9.0)) >= 0.0).float()
                both_alive = (alive[:, :, None] & alive[:, None, :]).float()

                ee_feat = torch.stack(
                    [
                        same_side,
                        opp_side,
                        dx,
                        dy,
                        (dist_tiles / 12.0).clamp(0.0, 2.0),
                        opp_side * can_hit_ji,
                        opp_side * can_hit_ji * in_rng_ji,
                        splash_threat_ji,
                        same_lane,
                        torch.ones_like(same_side),
                    ],
                    dim=-1,
                ) * both_alive.unsqueeze(-1)
                pair_feat[:, 9:, 9:, :] = ee_feat

            pair_bias = self.pair_bias_mlp(pair_feat).permute(0, 3, 1, 2).contiguous()  # [B, H, M, M]

            for blk in self.blocks:
                x_seq = blk(x_seq, seq_valid, pair_bias)
            x_seq = self.final_norm(x_seq)

            cls_out = x_seq[:, 0]
            hand_valid_f = torch.cat([own_h_valid, ene_h_valid], dim=1).float().unsqueeze(-1)
            hand_pool = (x_seq[:, 1:9] * hand_valid_f).sum(dim=1) / hand_valid_f.sum(dim=1).clamp_min(1.0)

            ent_out = x_seq[:, 9:]
            own_m = (alive & (side_v == 0)).float().unsqueeze(-1)
            ene_m = (alive & (side_v == 1)).float().unsqueeze(-1)
            own_pool = (ent_out * own_m).sum(dim=1) / own_m.sum(dim=1).clamp_min(1.0)
            ene_pool = (ent_out * ene_m).sum(dim=1) / ene_m.sum(dim=1).clamp_min(1.0)

            readout_vec = torch.cat([cls_out, own_pool, ene_pool, hand_pool, sb73], dim=-1)
            logits = self.readout_mlp(readout_vec) + self.sb_skip(sb73)
            probs = torch.softmax(logits, dim=-1)
            v_res = (probs * self.bin_centers[None, :]).sum(dim=-1)
            v_long = v_res - phi.float()
            return v_long, logits

    def compute_loss(self, v_long: torch.Tensor, logits: torch.Tensor, phi: torch.Tensor, targets: torch.Tensor, mse_coef: float = 0.35) -> torch.Tensor:
        t_f = targets.float()
        res_t = t_f + phi.float()
        tdist = self.hl_gauss_targets(res_t)
        logp = F.log_softmax(logits.float(), dim=-1)
        kl = (tdist * (torch.log(tdist.clamp_min(1e-8)) - logp)).sum(dim=-1).mean()
        mse = 0.5 * (v_long.float() - t_f).square().mean()
        return kl + float(mse_coef) * mse


def _trim_cpu_critic_mem(c_mem: PolicyMemory, row_idx: int) -> dict[str, Any]:
    """Detach and store a single seat's Critic `PolicyMemory` compactly on CPU (GQA trimmed to `:pos`)."""
    pos = int(c_mem.temporal.positions[row_idx].item())
    used = max(1, pos)
    layers = []
    for ly in c_mem.temporal.layers:
        if isinstance(ly, KDAState):
            layers.append(("kda", ly.matrix[row_idx].detach().cpu().to(torch.float16)))
        else:
            layers.append((
                "gqa",
                ly.key[row_idx, :, :used, :].detach().cpu().to(torch.float16),
                ly.value[row_idx, :, :used, :].detach().cpu().to(torch.float16),
            ))
    return {"pos": pos, "layers": layers}


def _stack_compact_critic_mems(items: list[dict[str, Any]], critic: nn.Module, device: torch.device) -> PolicyMemory:
    B = len(items)
    positions = torch.tensor([it["pos"] for it in items], dtype=torch.long, device=device)
    max_used = max(1, max(it["pos"] for it in items))
    n_layers = len(items[0]["layers"])
    out_layers = []
    for l_idx in range(n_layers):
        kind = items[0]["layers"][l_idx][0]
        if kind == "kda":
            mat = torch.stack([it["layers"][l_idx][1] for it in items], dim=0).to(device=device, dtype=torch.float32)
            out_layers.append(KDAState(matrix=mat))
        else:
            H_kv, _, Dh = items[0]["layers"][l_idx][1].shape
            k_pad = torch.zeros((B, H_kv, max_used, Dh), dtype=torch.float16, device=device)
            v_pad = torch.zeros((B, H_kv, max_used, Dh), dtype=torch.float16, device=device)
            for bi, it in enumerate(items):
                u = it["layers"][l_idx][1].shape[1]
                k_pad[bi, :, :u, :] = it["layers"][l_idx][1].to(device=device, dtype=torch.float16)
                v_pad[bi, :, :u, :] = it["layers"][l_idx][2].to(device=device, dtype=torch.float16)
            out_layers.append(GQAState(key=k_pad, value=v_pad))
    t_state = TemporalState(tuple(out_layers), positions, max_used)
    return rebind_memory(PolicyMemory(t_state, id(critic), getattr(critic, "memory_generation", 0)), critic)


def harvest_and_rollout_dataset(
    actor: nn.Module,
    critic: nn.Module,
    adapter: CrForgeObservationAdapter,
    decks: list[list[str]],
    forms: list[list[int]],
    *,
    n_train: int,
    n_test: int,
    k_ro: int,
    threads: int,
    seed: int,
    device: torch.device,
    cache_path: Path,
) -> dict[str, Any]:
    """Harvest `n_train + n_test` disjoint-match states and run `K=k_ro` full-game rollouts per state."""
    if cache_path.is_file():
        print(f"[overfit_ablation] Loading cached {n_train}+{n_test} x K={k_ro} dataset from {cache_path}...", flush=True)
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if int(cached.get("n_total", 0)) == (n_train + n_test) and int(cached.get("k_ro", 0)) == k_ro:
            return cached

    n_total = n_train + n_test
    chunk_sz = 64
    assert n_train % chunk_sz == 0 and n_test % chunk_sz == 0, "n_train and n_test must be multiples of 64"

    scan_lanes = 64
    batch_states = 16
    eval_lanes = batch_states * k_ro  # 512 concurrent lanes!

    scan_env = CrForgeVector(count=scan_lanes, threads=max(4, threads // 2), independent=True, decision_ticks=DECISION_TICKS)
    snap_env = CrForgeVector(count=chunk_sz, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    eval_env = CrForgeVector(count=eval_lanes, threads=threads, independent=True, decision_ticks=DECISION_TICKS)
    scan_env.set_autoreset(False)
    snap_env.set_autoreset(False)
    eval_env.set_autoreset(False)

    schema = scan_env.vector.schema
    gpu_adapter = GPUObservationAdapter(adapter, device)
    priv_idx = np.asarray(enemy_priv_indices(schema), dtype=np.int64)
    phys_t, _ = get_unit_physics_tensors(int(actor.cfg.vocab_size))
    worth_t = get_unit_worth_tensor(int(actor.cfg.vocab_size))
    phys_np = phys_t.numpy()
    worth_np = worth_t.numpy()
    rewards_cfg = RewardConfig(enabled=True, princess=0.15, king=0.20, crown=0.15, overflow=0.0, army_potential_weight=0.0, army_reward_mode="uniform")

    n_decks = len(decks)
    swarm_decks = [
        i for i, d in enumerate(decks)
        if any(c in d for c in ("MinionHorde", "SkeletonArmy", "GoblinGang", "Minions", "Barbarians", "Bats"))
    ] or list(range(n_decks))
    splash_air_tank_decks = [
        i for i, d in enumerate(decks)
        if any(c in d for c in ("Wizard", "Executioner", "Witch", "BabyDragon", "Balloon", "LavaHound", "Giant", "Golem", "MegaKnight", "Valkyrie"))
    ] or list(range(n_decks))

    runner_scan = FastInPlaceRolloutRunner(actor, max_batch=2 * scan_lanes, entity_limit=64, max_cap=1024)
    runner_eval = FastInPlaceRolloutRunner(actor, max_batch=2 * eval_lanes, entity_limit=64, max_cap=1024)
    opp_ctx_64 = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * chunk_sz, dtype=torch.float32, device=device)
    scan_obs_buf = np.empty((560, scan_lanes, 2, schema.seat_ints), dtype=np.int32)
    eval_raw_pin = torch.empty((eval_lanes, 2, schema.seat_ints), dtype=torch.int32, pin_memory=True)
    eval_mask_pin = torch.empty((eval_lanes, 2, 2307), dtype=torch.bool, pin_memory=True)
    eval_raw_gpu = torch.empty((2 * eval_lanes, schema.seat_ints), dtype=torch.int32, device=device)
    eval_mask_gpu = torch.empty((2 * eval_lanes, 2307), dtype=torch.bool, device=device)

    # Storage across all 1,024 harvested states
    all_raw_win = np.zeros((n_total, COMBAT_WIN, schema.seat_ints), dtype=np.int32)
    all_ep_win = np.zeros((n_total, COMBAT_WIN, len(priv_idx)), dtype=np.int32)
    all_win_len = np.zeros(n_total, dtype=np.int32)
    all_c_mems: list[dict[str, Any]] = []
    all_v_live = np.zeros(n_total, dtype=np.float32)
    all_g_mat = np.zeros((n_total, k_ro), dtype=np.float32)
    all_phase = np.zeros(n_total, dtype=np.int32)      # 0: early, 1: mid, 2: late
    all_complex = np.zeros(n_total, dtype=np.int32)    # 0: general, 1: complex tactical combat
    all_cat = np.zeros(n_total, dtype=np.int32)        # 0: general, 1: splash_vs_swarm, 2: air, 3: tank, 4: multi
    all_split = np.zeros(n_total, dtype=np.int32)      # 0: train (0..n_train-1), 1: test (n_train..n_total-1)

    n_chunks = n_total // chunk_sz
    train_chunks = n_train // chunk_sz
    global_cursor = 0
    start_chunk = 0
    partial_path = cache_path.with_name(cache_path.name + ".partial")
    if partial_path.is_file():
        part = torch.load(partial_path, map_location="cpu", weights_only=False)
        if int(part.get("n_total", 0)) == n_total and int(part.get("k_ro", 0)) == k_ro:
            start_chunk = int(part.get("done_chunks", 0))
            global_cursor = start_chunk * chunk_sz
            all_raw_win[:global_cursor] = part["raw_win"][:global_cursor]
            all_ep_win[:global_cursor] = part["ep_win"][:global_cursor]
            all_win_len[:global_cursor] = part["win_len"][:global_cursor]
            all_c_mems = list(part["c_mems"][:global_cursor])
            all_v_live[:global_cursor] = part["v_live"][:global_cursor]
            all_g_mat[:global_cursor] = part["g_mat"][:global_cursor]
            all_phase[:global_cursor] = part["phase"][:global_cursor]
            all_complex[:global_cursor] = part["is_complex"][:global_cursor]
            all_cat[:global_cursor] = part["category"][:global_cursor]
            all_split[:global_cursor] = part["split"][:global_cursor]
            print(f"[overfit_ablation] Resumed from partial checkpoint at chunk {start_chunk}/{n_chunks} ({global_cursor}/{n_total} states)!", flush=True)
    t_start_all = time.perf_counter()

    for ch_idx in range(start_chunk, n_chunks):
        t_ch = time.perf_counter()
        is_test = int(ch_idx >= train_chunks)
        # Strict RNG & match isolation between Train chunks and Test chunks!
        rng = np.random.default_rng(seed + (500_000 if is_test else 100_000) + ch_idx * 9973)

        target_complex = chunk_sz // 2  # 32 complex combat states
        target_gen = chunk_sz - target_complex  # 32 general Early/Mid/Late states
        gen_quotas = {0: 10, 1: 12, 2: 10}  # early: 10, mid: 12, late: 10
        gen_got = {0: 0, 1: 0, 2: 0}
        cx_got = 0
        splash_got = 0

        chunk_items: list[dict[str, Any]] = []
        wave_try = 0

        while len(chunk_items) < chunk_sz and wave_try < 20:
            wave_try += 1
            for l in range(scan_lanes):
                sd = int(rng.integers(1, 2**31 - 1))
                if l < scan_lanes // 2:
                    d0 = int(rng.integers(0, n_decks))
                    d1 = int(rng.integers(0, n_decks))
                else:
                    d0 = int(rng.choice(swarm_decks))
                    d1 = int(rng.choice(splash_air_tank_decks))
                    if l % 2 == 1:
                        d0, d1 = d1, d0
                scan_env.vector.reset_env(l, sd, decks[d0], decks[d1], forms[d0], forms[d1])

            runner_scan.reset_all()
            live_s = np.ones(scan_lanes, dtype=bool)
            last_cap = np.full(scan_lanes, -999, dtype=np.int32)
            cap_cnt = np.zeros(scan_lanes, dtype=np.int32)

            for step in range(560):
                if not live_s.any() or len(chunk_items) >= chunk_sz:
                    break
                raw_2d = scan_env.observations
                scan_obs_buf[step] = raw_2d
                masks_2d = scan_env.masks.copy()
                if not live_s.all():
                    masks_2d[~live_s, :, 1:] = False
                    masks_2d[~live_s, :, 0] = True

                flat_raw_t = torch.as_tensor(raw_2d.reshape(2 * scan_lanes, -1), dtype=torch.int32, device=device)
                flat_m_t = torch.as_tensor(masks_2d.reshape(2 * scan_lanes, -1), dtype=torch.bool, device=device)
                ht, et, emt, hdt = gpu_adapter(flat_raw_t, 64)

                # Opportunistically harvest independent states at `step >= 24` (ZERO per-step Critic / CPU copy!)
                if step >= 24 and (step % 4 == 0):
                    perm_lanes = rng.permutation(np.flatnonzero(live_s))
                    for l in perm_lanes:
                        if len(chunk_items) >= chunk_sz:
                            break
                        li = int(l)
                        if cap_cnt[li] >= 2 or (step - int(last_cap[li])) < 90:
                            continue
                        s_i = int((step + li) % 2)
                        raw_r = raw_2d[li, s_i]
                        t_sec = float(raw_r[S.H_TIME_MS]) / 1000.0
                        ph_id = 0 if t_sec < 60.0 else (1 if t_sec < 150.0 else 2)

                        picked = False
                        is_cx = 0
                        cat_id = 0

                        if cx_got < target_complex:
                            cid, _cname = classify_combat_frame(raw_r, phys_np, worth_np)
                            if (
                                cid == 1
                                or (cid > 1 and ((cx_got - splash_got) < (target_complex - 6) or wave_try >= 2))
                                or (wave_try >= 3 and int(raw_r[S.H_ENTITY_COUNT]) >= 4 and 20.0 <= t_sec <= 270.0)
                            ):
                                picked = True
                                is_cx = 1
                                cat_id = max(1, cid) if cid > 0 else 4
                                cx_got += 1
                                if cid == 1:
                                    splash_got += 1

                        if (not picked) and (li < (scan_lanes // 2) or wave_try >= 2) and (sum(gen_got.values()) < target_gen or wave_try >= 4):
                            if gen_got[ph_id] < gen_quotas[ph_id] and ((step + li * 7) % 8 == 0 or wave_try >= 2):
                                picked = True
                                is_cx = 0
                                cat_id = 0
                                gen_got[ph_id] += 1

                        if picked:
                            snap_slot = len(chunk_items)
                            snap_env.vector.fork_from_lane(scan_env.vector, li, [snap_slot])
                            pos2 = runner_scan.positions[2 * li : 2 * li + 2].detach().cpu().clone()
                            max_p = max(1, int(pos2.max().item()))
                            kda2 = [
                                s[2 * li : 2 * li + 2].detach().cpu().clone() if s is not None else None
                                for s in runner_scan.kda_states
                            ]
                            gk2 = [
                                k[2 * li : 2 * li + 2, :, :max_p, :].detach().cpu().clone() if k is not None else None
                                for k in runner_scan.gqa_k_caches
                            ]
                            gv2 = [
                                v[2 * li : 2 * li + 2, :, :max_p, :].detach().cpu().clone() if v is not None else None
                                for v in runner_scan.gqa_v_caches
                            ]
                            w_start = max(0, step + 1 - COMBAT_WIN)
                            w_len = (step + 1) - w_start
                            rw_arr = np.zeros((COMBAT_WIN, schema.seat_ints), dtype=np.int32)
                            ep_arr = np.zeros((COMBAT_WIN, len(priv_idx)), dtype=np.int32)
                            rw_arr[:w_len] = scan_obs_buf[w_start : step + 1, li, s_i]
                            ep_arr[:w_len] = scan_obs_buf[w_start : step + 1, li, 1 - s_i][:, priv_idx]
                            pre_raw = scan_obs_buf[:w_start, li, s_i].copy()

                            chunk_items.append({
                                "snap_slot": snap_slot,
                                "seat": s_i,
                                "pos2": pos2,
                                "max_p": max_p,
                                "kda2": kda2,
                                "gk2": gk2,
                                "gv2": gv2,
                                "pre_raw": pre_raw,
                                "raw_win": rw_arr,
                                "ep_win": ep_arr,
                                "win_len": w_len,
                                "phase": ph_id,
                                "is_complex": is_cx,
                                "cat": cat_id,
                            })
                            last_cap[li] = step
                            cap_cnt[li] += 1

                # Step scan wave ONLY with CUDA-Graphed FastInPlaceRolloutRunner (~1.5ms/step!)
                val_2s = torch.as_tensor(np.repeat(live_s, 2), dtype=torch.bool, device=device)
                u_mac = torch.rand((2 * scan_lanes,), device=device, dtype=torch.float32)
                u_til = torch.rand((2 * scan_lanes,), device=device, dtype=torch.float32)
                acts_g, _ = runner_scan.step_gpu(ht, et, emt, flat_m_t, hdt, val_2s, u_mac, u_til)
                acts_np = acts_g.cpu().numpy().reshape(scan_lanes, 2)
                acts_np[~live_s] = 0
                scan_env.actions[:] = acts_np
                scan_env.vector.step_lanes(np.flatnonzero(live_s))
                done_s = scan_env.dones.astype(bool) & live_s
                live_s &= ~done_s
                # Early exit wave if only late-game states remain missing or quotas shifted
                if cx_got >= target_complex and gen_got[0] >= gen_quotas[0] and gen_got[1] >= gen_quotas[1] and step < 375:
                    pass

            if len(chunk_items) < chunk_sz and wave_try >= 2:
                gen_quotas = {0: 64, 1: 64, 2: 64}

        assert len(chunk_items) == chunk_sz, f"Expected {chunk_sz} states in chunk {ch_idx}, got {len(chunk_items)}"

        # Single batched Critic burn-in + window pass for all 64 harvested states (< 0.4s total!)
        burned_cmems = burn_in_memory(
            critic, adapter, [it["pre_raw"] for it in chunk_items],
            device=device, precision="fp16", batch_size=32, chunk_size=128,
        )
        rw_64 = np.stack([it["raw_win"] for it in chunk_items], axis=0)
        ep_64 = np.stack([it["ep_win"] for it in chunk_items], axis=0)
        wl_64 = np.array([it["win_len"] for it in chunk_items], dtype=np.int32)
        tmask_64 = torch.as_tensor(np.arange(COMBAT_WIN)[None, :] < wl_64[:, None], dtype=torch.bool, device=device)
        hg64, eg64, mg64, _ = gpu_adapter(torch.as_tensor(rw_64.reshape(chunk_sz * COMBAT_WIN, -1), dtype=torch.int32, device=device), 64)
        cmem_64 = rebind_memory(stack_memories(burned_cmems, device=device), critic)
        c_mems_win0 = [_trim_cpu_critic_mem(cmem_64, ci) for ci in range(chunk_sz)]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            v_seq_64, _ = critic.forward_state(
                hg64.reshape(chunk_sz, COMBAT_WIN, -1),
                eg64.reshape(chunk_sz, COMBAT_WIN, 64, -1),
                mg64.reshape(chunk_sz, COMBAT_WIN, 64),
                state=cmem_64,
                time_mask=tmask_64,
                enemy_priv=torch.as_tensor(ep_64, dtype=torch.int32, device=device),
                opp_context=opp_ctx_64[:, None, :].expand(-1, COMBAT_WIN, -1),
            )
        v_live_64 = v_seq_64[torch.arange(chunk_sz, device=device), torch.as_tensor(wl_64 - 1, dtype=torch.long, device=device)].float().cpu().numpy()
        for ci, it in enumerate(chunk_items):
            it["v_live"] = float(v_live_64[ci])
            it["c_mem_win0"] = c_mems_win0[ci]
            it.pop("pre_raw", None)

        # Roll out `64` states x `K=32` = `2,048` full games in `4` waves of `512` CUDA-Graphed lanes!
        info_cols = eval_env.vector.schema.info
        for w_off in range(0, chunk_sz, batch_states):
            sub_items = chunk_items[w_off : w_off + batch_states]
            b_n = len(sub_items)
            lanes_n = b_n * k_ro
            lane_seats = np.zeros(lanes_n, dtype=np.int64)
            runner_eval.reset_all()

            with torch.inference_mode(False), torch.no_grad():
                for bi, it in enumerate(sub_items):
                    lo, hi = bi * k_ro, (bi + 1) * k_ro
                    eval_env.vector.fork_from_lane(snap_env.vector, int(it["snap_slot"]), list(range(lo, hi)))
                    lane_seats[lo:hi] = int(it["seat"])
                    s_lo, s_hi = 2 * lo, 2 * hi
                    mp = int(it["max_p"])
                    runner_eval.positions[s_lo:s_hi].copy_(it["pos2"].to(device).repeat(k_ro))
                    for l_i in range(len(runner_eval.kda_states)):
                        if runner_eval.kda_states[l_i] is not None:
                            runner_eval.kda_states[l_i][s_lo:s_hi].copy_(it["kda2"][l_i].to(device).repeat(k_ro, 1, 1, 1))
                        else:
                            runner_eval.gqa_k_caches[l_i][s_lo:s_hi, :, :mp, :].copy_(
                                it["gk2"][l_i].to(device=device, dtype=runner_eval.kv_dtype).repeat(k_ro, 1, 1, 1)
                            )
                            runner_eval.gqa_v_caches[l_i][s_lo:s_hi, :, :mp, :].copy_(
                                it["gv2"][l_i].to(device=device, dtype=runner_eval.kv_dtype).repeat(k_ro, 1, 1, 1)
                            )

            ret_acc = np.zeros(lanes_n, dtype=np.float64)
            disc = np.ones(lanes_n, dtype=np.float64)
            live = np.ones(lanes_n, dtype=bool)

            for _ in range(900):
                if not live.any():
                    break
                raw_pre = eval_env.observations[:lanes_n].copy()
                eval_raw_pin[:lanes_n].copy_(torch.from_numpy(raw_pre))
                eval_mask_pin[:lanes_n].copy_(torch.from_numpy(eval_env.masks[:lanes_n]))
                if not live.all():
                    dead_t = torch.from_numpy(~live)
                    eval_mask_pin[:lanes_n][dead_t, :, 1:] = False
                    eval_mask_pin[:lanes_n][dead_t, :, 0] = True
                eval_raw_gpu[: 2 * lanes_n].copy_(eval_raw_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
                eval_mask_gpu[: 2 * lanes_n].copy_(eval_mask_pin[:lanes_n].reshape(2 * lanes_n, -1), non_blocking=True)
                ht_e, et_e, emt_e, hdt_e = gpu_adapter(eval_raw_gpu[: 2 * lanes_n], 64)
                val_e = torch.as_tensor(np.repeat(live, 2), dtype=torch.bool, device=device)
                u_m = torch.rand((2 * lanes_n,), device=device, dtype=torch.float32)
                u_t = torch.rand((2 * lanes_n,), device=device, dtype=torch.float32)
                acts_e, _ = runner_eval.step_gpu(ht_e, et_e, emt_e, eval_mask_gpu[: 2 * lanes_n], hdt_e, val_e, u_m, u_t)
                acts_2 = acts_e.cpu().numpy().reshape(lanes_n, 2)
                acts_2[~live] = 0
                eval_env.actions[:lanes_n] = acts_2
                eval_env.vector.step_lanes(np.flatnonzero(live))

                raw_post = eval_env.observations[:lanes_n]
                raw_rew = eval_env.rewards[:lanes_n].copy().astype(np.float32)
                done_now = eval_env.dones[:lanes_n].astype(bool).copy() & live
                fault_c = eval_env.vector.infos[:lanes_n, info_cols["fault"]].copy() if "fault" in info_cols else np.zeros(lanes_n, np.int32)
                trunc_c = eval_env.vector.infos[:lanes_n, info_cols["truncated"]].copy() if "truncated" in info_cols else np.zeros(lanes_n, np.int32)
                faulted = fault_c != 0
                truncated = done_now & (trunc_c.astype(bool) | faulted)
                terminated = done_now & ~truncated
                shaped, _ = shaped_rewards(raw_pre, raw_post, acts_2, raw_rew, terminated, schema, GAMMA, rewards_cfg, faulted=faulted)
                step_r = shaped[np.arange(lanes_n), lane_seats]
                ret_acc[live] += disc[live] * step_r[live]
                disc[live] *= GAMMA
                live &= ~done_now

            for bi, it in enumerate(sub_items):
                dst = global_cursor + w_off + bi
                all_raw_win[dst] = it["raw_win"]
                all_ep_win[dst] = it["ep_win"]
                all_win_len[dst] = it["win_len"]
                all_c_mems.append(it["c_mem_win0"])
                all_v_live[dst] = it["v_live"]
                all_g_mat[dst] = ret_acc[bi * k_ro : (bi + 1) * k_ro].astype(np.float32)
                all_phase[dst] = it["phase"]
                all_complex[dst] = it["is_complex"]
                all_cat[dst] = it["cat"]
                all_split[dst] = is_test

        global_cursor += chunk_sz
        torch.save(
            {
                "n_total": n_total,
                "k_ro": k_ro,
                "done_chunks": ch_idx + 1,
                "raw_win": all_raw_win[:global_cursor],
                "ep_win": all_ep_win[:global_cursor],
                "win_len": all_win_len[:global_cursor],
                "c_mems": all_c_mems,
                "v_live": all_v_live[:global_cursor],
                "g_mat": all_g_mat[:global_cursor],
                "phase": all_phase[:global_cursor],
                "is_complex": all_complex[:global_cursor],
                "category": all_cat[:global_cursor],
                "split": all_split[:global_cursor],
            },
            partial_path,
        )
        print(
            f"[overfit_ablation] Chunk {ch_idx + 1}/{n_chunks} ({'TEST' if is_test else 'TRAIN'}) done in {time.perf_counter() - t_ch:.1f}s "
            f"| states={global_cursor}/{n_total} ({global_cursor * k_ro:,}/{n_total * k_ro:,} games) | complex={cx_got} (splash={splash_got}) "
            f"| total_elapsed={time.perf_counter() - t_start_all:.1f}s",
            flush=True,
        )

    scan_env.close()
    snap_env.close()
    eval_env.close()

    dataset = {
        "n_total": n_total,
        "n_train": n_train,
        "n_test": n_test,
        "k_ro": k_ro,
        "raw_win": all_raw_win,
        "ep_win": all_ep_win,
        "win_len": all_win_len,
        "c_mems": all_c_mems,
        "v_live": all_v_live,
        "g_mat": all_g_mat,
        "phase": all_phase,
        "is_complex": all_complex,
        "category": all_cat,
        "split": all_split,
    }
    torch.save(dataset, cache_path)
    partial_path.unlink(missing_ok=True)
    print(f"[overfit_ablation] Saved {n_total} x K={k_ro} dataset to {cache_path}.", flush=True)
    return dataset


@torch.no_grad()
def preextract_frozen_backbone_features(
    critic: nn.Module,
    adapter: CrForgeObservationAdapter,
    ds: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Run frozen Critic backbone over the 8-step window from `c_mem_win0` and extract root features `[N, ...]`."""
    critic.eval()
    N = int(ds["n_total"])
    gpu_ad = GPUObservationAdapter(adapter, device)
    opp_ctx_b = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32, device=device)

    ctx_list, tok_list, fh_list, fe_list, fm_list, ep_list = [], [], [], [], [], []
    sb_list, mid_list, tg_list, phi_list = [], [], [], []

    bs = 64
    for lo in range(0, N, bs):
        hi = min(N, lo + bs)
        B = hi - lo
        rw_b = ds["raw_win"][lo:hi]      # [B, W, seat_ints]
        ep_b = ds["ep_win"][lo:hi]       # [B, W, 24]
        wl_b = ds["win_len"][lo:hi]      # [B]
        W = rw_b.shape[1]
        tmask = (np.arange(W)[None, :] < wl_b[:, None])

        raw_g = torch.as_tensor(rw_b.reshape(B * W, -1), dtype=torch.int32, device=device)
        h_g, e_g, m_g, _ = gpu_ad(raw_g, 64)
        ht = h_g.reshape(B, W, -1)
        et = e_g.reshape(B, W, 64, -1)
        mt = m_g.reshape(B, W, 64)
        tmask_t = torch.as_tensor(tmask, dtype=torch.bool, device=device)
        ep_t = torch.as_tensor(ep_b, dtype=torch.int32, device=device)
        c_mem = _stack_compact_critic_mems(ds["c_mems"][lo:hi], critic, device)
        oc = opp_ctx_b.expand(B, W, -1)

        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            context, token, flat_e, flat_m, _, _, _, _, real_frames = critic._encode_state_sequence(
                ht, et, mt, state=c_mem, time_mask=tmask_t, need_tokens=True
            )
            priv_delta = critic._encode_enemy_priv(ep_t, context.dtype).reshape(B * W, -1)
            context = context + priv_delta
            flat_h = ht.reshape(B * W, -1)
            cat_embs = getattr(critic.frame, "category_embeddings", None)
            row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
            ep_flat = ep_t.reshape(B * W, -1)
            ps_flat = context.new_ones((B * W,), dtype=torch.float32)
            cmh_ctx, cmh_val = critic.critic_matchup_head.forward_microbatched(
                flat_h, flat_e, flat_m, token, row_emb, enemy_priv_flat=ep_flat, priv_scale_flat=ps_flat, real_frames=real_frames, chunk_size=2048
            )
            context = context + cmh_ctx.to(context.dtype)
            opp_d = critic.opp_context_encoder(oc.to(critic.opp_context_encoder[0].weight.dtype)).to(context.dtype).reshape(B * W, -1)
            context = context + opp_d

        # Gather the root frame (`wl_b[i] - 1`) for each item in batch
        root_flat_idx = torch.as_tensor(np.arange(B) * W + (wl_b - 1), dtype=torch.long, device=device)
        r_ctx = context[root_flat_idx].float()
        r_tok = token[root_flat_idx].float()
        r_fh = flat_h[root_flat_idx].float()
        r_fe = flat_e[root_flat_idx].float()
        r_fm = flat_m[root_flat_idx].bool()
        r_ep = ep_flat[root_flat_idx]
        r_cmh_v = cmh_val[root_flat_idx].float()
        r_oc = oc[:, 0, :].float()

        sb, mid_20, tac_gate, phi = critic.critic_dual_head.extract_all_features(
            r_fh, r_ep, torch.ones((B,), device=device), r_oc,
            tower_phi_weights=(0.15, 0.20, 0.15),
            flat_entities=r_fe, flat_entity_mask=r_fm, cmh_val_delta=r_cmh_v,
        )
        ctx_list.append(r_ctx.cpu())
        tok_list.append(r_tok[:, :32, :].cpu())
        fh_list.append(r_fh.cpu())
        fe_list.append(r_fe[:, :32, :].cpu())
        fm_list.append(r_fm[:, :32].cpu())
        ep_list.append(r_ep.cpu())
        sb_list.append(sb.float().cpu())
        mid_list.append(mid_20.float().cpu())
        tg_list.append(tac_gate.float().cpu())
        phi_list.append(phi.float().cpu())

    return {
        "context": torch.cat(ctx_list, dim=0),
        "token": torch.cat(tok_list, dim=0),
        "flat_h": torch.cat(fh_list, dim=0),
        "flat_e": torch.cat(fe_list, dim=0),
        "flat_m": torch.cat(fm_list, dim=0),
        "ep_root": torch.cat(ep_list, dim=0),
        "sb": torch.cat(sb_list, dim=0),
        "mid_20": torch.cat(mid_list, dim=0),
        "tac_gate": torch.cat(tg_list, dim=0),
        "phi": torch.cat(phi_list, dim=0),
    }


def train_frozen_head_variant(
    name: str,
    mode: str,
    base_critic: nn.Module,
    feats: dict[str, torch.Tensor],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    train_targets_np: np.ndarray,
    tr_meta: dict[str, np.ndarray],
    te_meta: dict[str, np.ndarray],
    k_ro: int,
    device: torch.device,
    *,
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
) -> dict[str, Any]:
    """Train `A0`, `A0b`, `A1`, or `A3_K1` on pre-extracted frozen-backbone features."""
    t0 = time.perf_counter()
    torch.manual_seed(20261209)
    tr_t = torch.as_tensor(tr_idx, dtype=torch.long)
    te_t = torch.as_tensor(te_idx, dtype=torch.long)

    f_gpu = {k: v.to(device) for k, v in feats.items()}
    y_train_g = torch.as_tensor(train_targets_np, dtype=torch.float32, device=device)

    if mode == "v19_prod":
        head = copy.deepcopy(base_critic.critic_dual_head).to(device)
    elif mode == "v19_unreg":
        head = CriticDualDistributionalHead(
            base_critic.cfg,
            bottleneck_dim=48,
            hidden_dim=192,
            micro_hidden_dim=160,
            dropout=0.0,
            trunk_dropout=0.0,
            micro_reg_coef=0.0,
        ).to(device)
        # Copy initialized weights from live head so it starts from the exact same warm representation
        head.load_state_dict(base_critic.critic_dual_head.state_dict(), strict=True)
    elif mode == "entity_interact":
        head = EntityInteractionValueHead(base_critic.cfg, base_critic.critic_dual_head, d_model=256, n_layers=3, dropout=0.12).to(device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    def _predict(idx_t: torch.Tensor) -> np.ndarray:
        head.eval()
        with torch.no_grad():
            if mode in ("v19_prod", "v19_unreg"):
                vl, _, _, _ = head.forward_from_extracted(
                    f_gpu["context"][idx_t], f_gpu["sb"][idx_t], f_gpu["mid_20"][idx_t], f_gpu["tac_gate"][idx_t], f_gpu["phi"][idx_t]
                )
            else:
                vl, _ = head(
                    f_gpu["context"][idx_t], f_gpu["token"][idx_t], f_gpu["flat_h"][idx_t],
                    f_gpu["flat_e"][idx_t], f_gpu["flat_m"][idx_t], f_gpu["ep_root"][idx_t],
                    f_gpu["sb"][idx_t], f_gpu["mid_20"][idx_t], f_gpu["phi"][idx_t],
                )
        return vl.float().cpu().numpy()

    best_test_ev = -1e9
    best_ep = 0
    best_tr_rep = None
    best_te_rep = None
    curve = []
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        head.train()
        perm = rng.permutation(len(tr_idx))
        for s in range(0, len(perm), batch_size):
            b_local = perm[s : s + batch_size]
            b_g = tr_t[b_local].to(device)
            yb = y_train_g[torch.as_tensor(b_local, dtype=torch.long, device=device)]
            opt.zero_grad(set_to_none=True)
            if mode == "v19_prod":
                vl, logits, phi_o, vs = head.forward_from_extracted(
                    f_gpu["context"][b_g], f_gpu["sb"][b_g], f_gpu["mid_20"][b_g], f_gpu["tac_gate"][b_g], f_gpu["phi"][b_g]
                )
                loss, _ = head.compute_loss(vl, logits, phi_o, vs, yb, target_short=None, short_coef=0.0)
            elif mode == "v19_unreg":
                # Unchoked V19: NO macro_logits.detach(), NO Dropout=0.45, NO micro_reg=0.04 shrinkage!
                sb_f = f_gpu["sb"][b_g].float()
                mid_f = f_gpu["mid_20"][b_g].float()
                tg_f = f_gpu["tac_gate"][b_g].float()
                phi_f = f_gpu["phi"][b_g].float()
                mid_d = head.mid20_skip(mid_f) + head.mid20_mlp(mid_f)
                macro_l = head.macro_mlp(sb_f) + head.scoreboard_logits(sb_f) + mid_d
                ctx_b = head.ctx_bottleneck(f_gpu["context"][b_g].float())
                micro_l = head.logits_long(head.trunk_mlp(torch.cat([ctx_b, sb_f], dim=-1))) * tg_f[:, None]
                tot_l = macro_l + micro_l
                res_t = yb + phi_f
                tdist = head.hl_gauss_targets(res_t)
                loss = head._dist_loss(tot_l, tdist, res_t, 0.35)
            else:
                vl, logits = head(
                    f_gpu["context"][b_g], f_gpu["token"][b_g], f_gpu["flat_h"][b_g],
                    f_gpu["flat_e"][b_g], f_gpu["flat_m"][b_g], f_gpu["ep_root"][b_g],
                    f_gpu["sb"][b_g], f_gpu["mid_20"][b_g], f_gpu["phi"][b_g],
                )
                loss = head.compute_loss(vl, logits, f_gpu["phi"][b_g], yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()

        if ep in (1, 10, 25, 50, 80, epochs) or ep % 5 == 0:
            p_tr = _predict(tr_t.to(device))
            p_te = _predict(te_t.to(device))
            r_tr = full_eval_report(p_tr, tr_meta, k_ro)
            r_te = full_eval_report(p_te, te_meta, k_ro)
            te_ev_s = float(r_te["overall"]["ev_star"])
            if te_ev_s > best_test_ev:
                best_test_ev = te_ev_s
                best_ep = ep
                best_tr_rep = r_tr
                best_te_rep = r_te
            if ep in (10, 25, 50, 80, epochs):
                curve.append({
                    "epoch": ep,
                    "train_ev_star": r_tr["overall"]["ev_star"],
                    "train_mid_ev_star": r_tr["mid"]["ev_star"],
                    "test_ev_star": r_te["overall"]["ev_star"],
                    "test_mid_ev_star": r_te["mid"]["ev_star"],
                    "test_complex_ev_star": r_te["complex_combat"]["ev_star"],
                })

    final_tr = full_eval_report(_predict(tr_t.to(device)), tr_meta, k_ro)
    final_te = full_eval_report(_predict(te_t.to(device)), te_meta, k_ro)
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[overfit_ablation] {name} ({n_params:,} trainable, {elapsed}s): "
        f"Best@ep{best_ep} Test EV*={best_te_rep['overall']['ev_star']:.4f} (Mid={best_te_rep['mid']['ev_star']:.4f}, "
        f"Complex={best_te_rep['complex_combat']['ev_star']:.4f}) | Final@ep{epochs} Train EV*={final_tr['overall']['ev_star']:.4f}",
        flush=True,
    )
    return {
        "name": name,
        "trainable_params": n_params,
        "seconds": elapsed,
        "best_epoch": best_ep,
        "best_train": best_tr_rep,
        "best_test": best_te_rep,
        "final_train": final_tr,
        "final_test": final_te,
        "curve": curve,
    }


def train_unfrozen_backbone_variant(
    name: str,
    base_critic: nn.Module,
    adapter: CrForgeObservationAdapter,
    ds: dict[str, Any],
    feats: dict[str, torch.Tensor],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    tr_meta: dict[str, np.ndarray],
    te_meta: dict[str, np.ndarray],
    k_ro: int,
    device: torch.device,
    *,
    epochs: int = 36,
    batch_size: int = 32,
) -> dict[str, Any]:
    """`A2`: Unfreeze `self.frame` (Entity Set Transformer) + `to_temporal` + Top-4 `temporal` blocks + `EntityInteractionValueHead`."""
    t0 = time.perf_counter()
    torch.manual_seed(20261209)
    critic_u = copy.deepcopy(base_critic).to(device)
    critic_u.set_freeze_encoder_for_dual_head(False)
    head = EntityInteractionValueHead(critic_u.cfg, critic_u.critic_dual_head, d_model=256, n_layers=3, dropout=0.12).to(device)
    gpu_ad = GPUObservationAdapter(adapter, device)
    opp_ctx_b = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32, device=device)

    # Freeze static category/card ID embeddings & lower temporal blocks; unfreeze Entity Transformer + Top-4 Temporal + Priv + Head!
    n_t_blocks = len(critic_u.temporal.blocks)
    top_start = max(0, n_t_blocks - 4)
    for p in critic_u.parameters():
        p.requires_grad_(False)
    for nm, p in critic_u.frame.named_parameters():
        # Keep raw species row-ID embedding frozen so it cannot memorize card IDs on 768 states; unfreeze all spatial & Set-Transformer layers!
        if "category_embeddings.row" not in nm:
            p.requires_grad_(True)
    for p in critic_u.to_temporal.parameters():
        p.requires_grad_(True)
    for b_i in range(top_start, n_t_blocks):
        for p in critic_u.temporal.blocks[b_i].parameters():
            p.requires_grad_(True)
    for p in critic_u.temporal.final_norm.parameters():
        p.requires_grad_(True)
    for p in critic_u.privileged_encoder.parameters():
        p.requires_grad_(True)

    backbone_params = [p for p in critic_u.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in backbone_params) + sum(p.numel() for p in head_params)

    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.5e-5, "weight_decay": 2e-2},
            {"params": head_params, "lr": 3.0e-4, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-6)

    sb_all = feats["sb"].to(device)
    mid_all = feats["mid_20"].to(device)
    phi_all = feats["phi"].to(device)
    y_all = torch.as_tensor(ds["g_mat"].mean(axis=1), dtype=torch.float32, device=device)

    def _forward_batch(g_indices: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(g_indices)
        rw_b = ds["raw_win"][g_indices]
        ep_b = ds["ep_win"][g_indices]
        wl_b = ds["win_len"][g_indices]
        W = rw_b.shape[1]
        tmask = (np.arange(W)[None, :] < wl_b[:, None])

        raw_g = torch.as_tensor(rw_b.reshape(B * W, -1), dtype=torch.int32, device=device)
        h_g, e_g, m_g, _ = gpu_ad(raw_g, 64)
        ht = h_g.reshape(B, W, -1)
        et = e_g.reshape(B, W, 64, -1)
        mt = m_g.reshape(B, W, 64)
        tmask_t = torch.as_tensor(tmask, dtype=torch.bool, device=device)
        ep_t = torch.as_tensor(ep_b, dtype=torch.int32, device=device)
        c_mem = _stack_compact_critic_mems([ds["c_mems"][int(i)] for i in g_indices], critic_u, device)
        oc = opp_ctx_b.expand(B, W, -1)

        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            context, token, flat_e, flat_m, _, _, _, _, real_frames = critic_u._encode_state_sequence(
                ht, et, mt, state=c_mem, time_mask=tmask_t, need_tokens=True
            )
            priv_delta = critic_u._encode_enemy_priv(ep_t, context.dtype).reshape(B * W, -1)
            context = context + priv_delta
            flat_h = ht.reshape(B * W, -1)
            ep_flat = ep_t.reshape(B * W, -1)
            with torch.no_grad():
                cat_embs = getattr(critic_u.frame, "category_embeddings", None)
                row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
                ps_flat = context.new_ones((B * W,), dtype=torch.float32)
                cmh_ctx, _ = critic_u.critic_matchup_head.forward_microbatched(
                    flat_h, flat_e, flat_m, token.detach(), row_emb, enemy_priv_flat=ep_flat, priv_scale_flat=ps_flat, real_frames=real_frames, chunk_size=2048
                )
            context = context + cmh_ctx.to(context.dtype)
            opp_d = critic_u.opp_context_encoder(oc.to(critic_u.opp_context_encoder[0].weight.dtype)).to(context.dtype).reshape(B * W, -1)
            context = context + opp_d

        root_flat_idx = torch.as_tensor(np.arange(B) * W + (wl_b - 1), dtype=torch.long, device=device)
        idx_g = torch.as_tensor(g_indices, dtype=torch.long, device=device)
        vl, logits = head(
            context[root_flat_idx].float(),
            token[root_flat_idx, :32, :].float(),
            flat_h[root_flat_idx].float(),
            flat_e[root_flat_idx, :32, :].float(),
            flat_m[root_flat_idx, :32].bool(),
            ep_flat[root_flat_idx],
            sb_all[idx_g],
            mid_all[idx_g],
            phi_all[idx_g],
        )
        return vl, logits

    @torch.no_grad()
    def _eval_split(indices: np.ndarray) -> np.ndarray:
        critic_u.eval()
        head.eval()
        preds = []
        for s in range(0, len(indices), 64):
            vl, _ = _forward_batch(indices[s : s + 64])
            preds.append(vl.float().cpu().numpy())
        return np.concatenate(preds, axis=0)

    best_test_ev = -1e9
    best_ep = 0
    best_tr_rep = None
    best_te_rep = None
    curve = []
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        critic_u.train()
        head.train()
        perm = rng.permutation(len(tr_idx))
        for s in range(0, len(perm), batch_size):
            g_b = tr_idx[perm[s : s + batch_size]]
            idx_g = torch.as_tensor(g_b, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            vl, logits = _forward_batch(g_b)
            loss = head.compute_loss(vl, logits, phi_all[idx_g], y_all[idx_g])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone_params, 0.5)
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
            opt.step()
        sched.step()

        if ep in (1, 6, 12, 18, 24, 30, epochs) or ep % 4 == 0:
            r_tr = full_eval_report(_eval_split(tr_idx), tr_meta, k_ro)
            r_te = full_eval_report(_eval_split(te_idx), te_meta, k_ro)
            te_ev_s = float(r_te["overall"]["ev_star"])
            if te_ev_s > best_test_ev:
                best_test_ev = te_ev_s
                best_ep = ep
                best_tr_rep = r_tr
                best_te_rep = r_te
            if ep in (6, 12, 24, epochs):
                curve.append({
                    "epoch": ep,
                    "train_ev_star": r_tr["overall"]["ev_star"],
                    "train_mid_ev_star": r_tr["mid"]["ev_star"],
                    "test_ev_star": r_te["overall"]["ev_star"],
                    "test_mid_ev_star": r_te["mid"]["ev_star"],
                    "test_complex_ev_star": r_te["complex_combat"]["ev_star"],
                })

    final_tr = full_eval_report(_eval_split(tr_idx), tr_meta, k_ro)
    final_te = full_eval_report(_eval_split(te_idx), te_meta, k_ro)
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"[overfit_ablation] {name} ({n_params:,} trainable, {elapsed}s): "
        f"Best@ep{best_ep} Test EV*={best_te_rep['overall']['ev_star']:.4f} (Mid={best_te_rep['mid']['ev_star']:.4f}, "
        f"Complex={best_te_rep['complex_combat']['ev_star']:.4f}) | Final@ep{epochs} Train EV*={final_tr['overall']['ev_star']:.4f}",
        flush=True,
    )
    return {
        "name": name,
        "trainable_params": n_params,
        "seconds": elapsed,
        "best_epoch": best_ep,
        "best_train": best_tr_rep,
        "best_test": best_te_rep,
        "final_train": final_tr,
        "final_test": final_te,
        "curve": curve,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/content/crrl_training/runs/longrun_plan_b_bc1264_v8_largebatch/ppo_latest.safetensors"),
    )
    ap.add_argument("--n-train", type=int, default=768)
    ap.add_argument("--n-test", type=int, default=256)
    ap.add_argument("--k-rollouts", type=int, default=32)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--cache-pt", type=Path, default=Path("/tmp/critic_overfit_1024x32.pt"))
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/critic_overfit_ablation_results.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_checkpoint_path(args.checkpoint)
    ckpt = load_checkpoint(ckpt_path, map_location="cpu", mmap=True)
    cur_u = int(ckpt.get("updates", 0) or 0)
    league = ckpt["league_config"]
    deck_names = list(league["decks"].keys())
    decks = [list(league["decks"][k]) for k in deck_names]
    forms = [list(league.get("slots", {}).get(k, [0] * 8)) for k in deck_names]

    actor = state_model_from_checkpoint(ckpt, device=device).eval()
    critic = state_value_model_from_checkpoint(ckpt, device=device).eval()
    critic.tower_phi_weights = (0.15, 0.20, 0.15)
    del ckpt

    # Bootstrap schema via a lightweight 1-lane CrForgeVector so cached runs also work seamlessly
    tmp_env = CrForgeVector(count=1, threads=1, independent=True, decision_ticks=DECISION_TICKS)
    schema = tmp_env.vector.schema
    tmp_env.close()
    adapter = CrForgeObservationAdapter(schema, vocabulary_size=int(actor.cfg.vocab_size), entity_bucket=0)

    # 1. Harvest or load `1024 x K=32` (`32,768` games) low-noise dataset
    ds = harvest_and_rollout_dataset(
        actor,
        critic,
        adapter,
        decks,
        forms,
        n_train=args.n_train,
        n_test=args.n_test,
        k_ro=args.k_rollouts,
        threads=args.threads,
        seed=args.seed,
        device=device,
        cache_path=args.cache_pt,
    )
    del actor
    torch.cuda.empty_cache()

    k_ro = int(ds["k_ro"])
    g_mat = ds["g_mat"].astype(np.float64)
    v_mc32 = g_mat.mean(axis=1)
    within_var = g_mat.var(axis=1, ddof=1)
    g_k1 = g_mat[:, 0]  # Single-trajectory K=1 target matching online PPO!

    # Split-half (`16 vs 16`) empirical MC ceiling diagnostic
    g_half_a = g_mat[:, 0::2].mean(axis=1)
    g_half_b = g_mat[:, 1::2].mean(axis=1)
    split_half_r = _pearson(g_half_a, g_half_b)
    spearman_brown_k32_r2 = ((2.0 * split_half_r) / (1.0 + max(1e-6, split_half_r))) ** 2

    tr_idx = np.flatnonzero(ds["split"] == 0)
    te_idx = np.flatnonzero(ds["split"] == 1)

    def _slice_meta(idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "v_mc": v_mc32[idx],
            "within_var": within_var[idx],
            "phase": ds["phase"][idx],
            "is_complex": ds["is_complex"][idx],
            "category": ds["category"][idx],
        }

    tr_meta = _slice_meta(tr_idx)
    te_meta = _slice_meta(te_idx)

    # 2. Pre-extract frozen 130M backbone features `[1024, ...]`
    print("[overfit_ablation] Extracting frozen backbone features (context + per-entity tokens)...", flush=True)
    feats = preextract_frozen_backbone_features(critic, adapter, ds, device)

    # 3. Evaluate M0 (Zero-Shot Live u=cur_u V19 Critic)
    m0_tr = full_eval_report(ds["v_live"][tr_idx], tr_meta, k_ro)
    m0_te = full_eval_report(ds["v_live"][te_idx], te_meta, k_ro)
    print(
        f"[overfit_ablation] M0_Live_V19_ZeroShot (u={cur_u}): "
        f"Test EV*={m0_te['overall']['ev_star']:.4f} (Mid={m0_te['mid']['ev_star']:.4f}, "
        f"Complex={m0_te['complex_combat']['ev_star']:.4f}, SplashSwarm={m0_te['splash_vs_swarm'].get('ev_star')})",
        flush=True,
    )

    # 4. Run the 5 Controlled Training Ablations (`A0`, `A0b`, `A1`, `A2`, `A3_K1`)
    results_models = [
        {
            "name": f"M0_Live_V19_ZeroShot_u{cur_u}",
            "trainable_params": sum(p.numel() for p in critic.critic_dual_head.parameters()),
            "seconds": 0.0,
            "best_epoch": 0,
            "best_train": m0_tr,
            "best_test": m0_te,
            "final_train": m0_tr,
            "final_test": m0_te,
        },
        train_frozen_head_variant(
            "A0_V19_Frozen_ProdReg_K32", "v19_prod", critic, feats, tr_idx, te_idx,
            v_mc32[tr_idx], tr_meta, te_meta, k_ro, device, epochs=120, lr=3e-4, weight_decay=2e-2,
        ),
        train_frozen_head_variant(
            "A0b_V19_Frozen_Unchoked_K32", "v19_unreg", critic, feats, tr_idx, te_idx,
            v_mc32[tr_idx], tr_meta, te_meta, k_ro, device, epochs=120, lr=3e-4, weight_decay=1e-2,
        ),
        train_frozen_head_variant(
            "A1_EntityInteract_Frozen_K32", "entity_interact", critic, feats, tr_idx, te_idx,
            v_mc32[tr_idx], tr_meta, te_meta, k_ro, device, epochs=120, lr=3e-4, weight_decay=1.5e-2,
        ),
        train_unfrozen_backbone_variant(
            "A2_EntityInteract_Unfrozen_K32", critic, adapter, ds, feats, tr_idx, te_idx,
            tr_meta, te_meta, k_ro, device, epochs=36, batch_size=32,
        ),
        train_frozen_head_variant(
            "A3_EntityInteract_Frozen_NoisyK1", "entity_interact", critic, feats, tr_idx, te_idx,
            g_k1[tr_idx], tr_meta, te_meta, k_ro, device, epochs=120, lr=3e-4, weight_decay=1.5e-2,
        ),
    ]

    summary = {
        "checkpoint_update": cur_u,
        "dataset": {
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "k_rollouts": k_ro,
            "total_games_simulated": int((len(tr_idx) + len(te_idx)) * k_ro),
            "mean_within_state_var": round(float(np.mean(within_var)), 4),
            "residual_k32_noise_var": round(float(np.mean(within_var) / k_ro), 5),
            "target_k32_var_test": round(float(np.var(v_mc32[te_idx])), 4),
            "split_half_16v16_r": round(split_half_r, 4),
            "spearman_brown_k32_ceiling": round(spearman_brown_k32_r2, 4),
            "test_counts": {
                "early": int((ds["phase"][te_idx] == 0).sum()),
                "mid": int((ds["phase"][te_idx] == 1).sum()),
                "late": int((ds["phase"][te_idx] == 2).sum()),
                "complex_combat": int((ds["is_complex"][te_idx] == 1).sum()),
                "normal_general": int((ds["is_complex"][te_idx] == 0).sum()),
                "splash_vs_swarm": int((ds["category"][te_idx] == 1).sum()),
            },
        },
        "models": results_models,
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ABLATION_SUMMARY_JSON:" + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
