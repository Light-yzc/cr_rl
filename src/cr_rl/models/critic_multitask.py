"""Multi-Task 8-Second Physical Auxiliary Head (Scheme 1) & Multi-Head Reward Value Head (Scheme 2).

Clean, modular heads attached to `StateValueNetwork` so every Critic ablation changes ONE variable:
  - `mask_static_deck_ids(...)`: Masks static 8-card deck-list IDs (`H_DECK` & `enemy_priv[8:16]`)
    without altering live hand cards, towers, elixir, or board entities.
  - `MultiTask8sAuxHead`: Predicts per-entity 8s survival & remaining HP (`token + context`),
    6-tower 8s HP damage (`context`), and 4-dim 8s elixir/combat trade (`context`), supervised
    directly by exact simulator trajectories (`multitask_targets.compute_8s_aux_targets`) with
    ZERO modification to Actor Reward (Scheme 1).
  - `MultiHeadDecomposedValueHead`: Predicts 4 decomposed value channels
    `(V_win, V_tower, V_combat, V_elixir)` trained with per-channel multi-lambda GAE targets
    (Scheme 2).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mask_static_deck_ids_in_tensors(
    header: torch.Tensor,
    enemy_priv: torch.Tensor | None,
    deck_cols: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return copies of `(header, enemy_priv)` with static 8-card deck-list IDs masked to `-1` (unknown)."""
    if deck_cols:
        h_out = header.clone()
        h_out[..., list(deck_cols)] = -1.0
    else:
        h_out = header
    if enemy_priv is not None:
        ep_out = enemy_priv.clone()
        ep_out[..., 8:16] = -1
    else:
        ep_out = None
    return h_out, ep_out


class MultiTask8sAuxHead(nn.Module):
    """Scheme 1: 8-second physical combat auxiliary supervision head (Reward unchanged)."""

    AUX_SUMMARY_DIM: int = 14

    def __init__(self, entity_dim: int, temporal_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.entity_dim = int(entity_dim)
        self.temporal_dim = int(temporal_dim)

        # Per-entity 8s survival (binary logit) & remaining HP fraction [0, 1]
        self.ctx_to_ent = nn.Linear(self.temporal_dim, self.entity_dim)
        self.unit_head = nn.Sequential(
            nn.LayerNorm(self.entity_dim),
            nn.Linear(self.entity_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),  # [alive_logit, hp_frac_logit]
        )
        # 6-tower 8s HP ratio drop in [0, 1]
        self.tower_head = nn.Sequential(
            nn.LayerNorm(self.temporal_dim),
            nn.Linear(self.temporal_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),
        )
        # 4-dim 8s elixir/combat trade: [own_lost, ene_lost, net_board_trade, net_wealth_delta]
        self.elixir_head = nn.Sequential(
            nn.LayerNorm(self.temporal_dim),
            nn.Linear(self.temporal_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        context_flat: torch.Tensor,
        token_flat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return raw predictions for per-entity 8s survival/HP, 6-tower 8s dmg, and 4-dim elixir trade."""
        with torch.autocast(device_type=context_flat.device.type, enabled=False):
            ctx_f = context_flat.float()
            tok_f = token_flat.float()
            ctx_e = self.ctx_to_ent(ctx_f).unsqueeze(1)  # [N, 1, D_e]
            u_out = self.unit_head(tok_f + ctx_e)        # [N, E, 2]
            unit_alive_logit = u_out[..., 0]
            unit_hp_pred = torch.sigmoid(u_out[..., 1])
            tower_dmg_pred = torch.sigmoid(self.tower_head(ctx_f))  # [N, 6] in [0, 1]
            elixir_trade_pred = self.elixir_head(ctx_f)             # [N, 4]
            return {
                "unit_alive_logit": unit_alive_logit,
                "unit_hp_pred": unit_hp_pred,
                "tower_dmg_pred": tower_dmg_pred,
                "elixir_trade_pred": elixir_trade_pred,
            }

    def compute_aux_losses(
        self,
        preds: dict[str, torch.Tensor],
        *,
        aux_valid: torch.Tensor,
        unit_mask: torch.Tensor,
        unit_alive_8s: torch.Tensor,
        unit_hp_8s: torch.Tensor,
        tower_dmg_8s: torch.Tensor,
        elixir_trade_8s: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute exact masked auxiliary losses `(loss_unit, loss_tower, loss_elixir)` and survival accuracy."""
        with torch.autocast(device_type=aux_valid.device.type, enabled=False):
            av = aux_valid.bool()
            zero = preds["tower_dmg_pred"].new_zeros(())
            if not bool(av.any()):
                return {
                    "loss_unit": zero,
                    "loss_tower": zero,
                    "loss_elixir": zero,
                    "unit_surv_acc": zero,
                }
            # 1) Unit survival BCE + HP SmoothL1
            u_m = unit_mask.bool() & av[:, None]
            if bool(u_m.any()):
                u_logits = preds["unit_alive_logit"][u_m]
                u_alive_t = unit_alive_8s[u_m].float()
                u_hp_p = preds["unit_hp_pred"][u_m]
                u_hp_t = unit_hp_8s[u_m].float()
                loss_bce = F.binary_cross_entropy_with_logits(u_logits, u_alive_t)
                loss_hp = F.smooth_l1_loss(u_hp_p, u_hp_t, beta=0.10)
                loss_unit = loss_bce + loss_hp
                surv_acc = ((u_logits > 0.0).float() == u_alive_t).float().mean()
            else:
                loss_unit = zero
                surv_acc = zero

            # 2) 6-Tower 8s damage SmoothL1
            loss_tower = F.smooth_l1_loss(preds["tower_dmg_pred"][av], tower_dmg_8s[av].float(), beta=0.05)

            # 3) 4-dim Elixir/Combat trade SmoothL1
            loss_elixir = F.smooth_l1_loss(preds["elixir_trade_pred"][av], elixir_trade_8s[av].float(), beta=0.10)

            return {
                "loss_unit": loss_unit,
                "loss_tower": loss_tower,
                "loss_elixir": loss_elixir,
                "unit_surv_acc": surv_acc,
            }


class MultiHeadDecomposedValueHead(nn.Module):
    """Scheme 2: 4-channel value head predicting `(V_win, V_tower, V_combat, V_elixir)`."""

    CHANNELS: tuple[str, ...] = ("win", "tower", "combat", "elixir")

    def __init__(self, temporal_dim: int, scoreboard_dim: int = 73, hidden_dim: int = 192, dropout: float = 0.25) -> None:
        super().__init__()
        self.ctx_proj = nn.Sequential(
            nn.LayerNorm(temporal_dim),
            nn.Dropout(dropout),
            nn.Linear(temporal_dim, 64),
            nn.GELU(),
        )
        in_dim = 64 + scoreboard_dim
        self.heads = nn.ModuleDict(
            {
                ch: nn.Sequential(
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(hidden_dim, 1),
                )
                for ch in self.CHANNELS
            }
        )

    def forward(self, context_flat: torch.Tensor, sb73: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=context_flat.device.type, enabled=False):
            feat = torch.cat([self.ctx_proj(context_flat.float()), sb73.float()], dim=-1)
            return {ch: self.heads[ch](feat).squeeze(-1) for ch in self.CHANNELS}
