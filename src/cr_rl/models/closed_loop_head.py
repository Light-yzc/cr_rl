"""Closed-loop tactical matchup & spatial feasibility head for Architecture-v3 policies.

Fixes the open-loop representation & normalization disconnect between `slot_actor` and
`learned_placement` while preserving 100% step-0 checkpoint equivalence (`KL == 0.0`):
  1. Shared-vocabulary + 16-dim tournament-standard unit physics (`unit_physics_v4`)
     Cross-Attention from the 4 hand slots directly onto unpooled live board entities
     (de-diluted from the 6 permanent towers), plus explicit analytical counter/synergy
     signals (anti-air splash vs swarm, untargetable air, friendly push presence for Rage,
     safe pump window).
  2. Coarse 16-channel 2D spatial field producing per-slot unnormalized tile energies
     `z_coarse [N, 4, 576]` coupled BOTH upward into `slot_logits` / `wait_logit` via
     action-count-invariant Log-Mean-Exp (`log(1/|L_i| * sum_{j in L_i} exp(z_{i,j}))`)
     AND downward as an additive residual on `learned_placement` tile logits.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .learned_placement import HEIGHT, TILES, WIDTH, bilinear_scatter
from .unit_physics_v4 import PHYSICS_DIM, get_unit_physics_tensors


_FOURIER_BANDS = (0.5 * 2.0 * torch.pi, 1.0 * 2.0 * torch.pi, 2.0 * 2.0 * torch.pi, 4.0 * 2.0 * torch.pi)


def _fourier_xy_32(xy: torch.Tensor, freqs: torch.Tensor | None = None) -> torch.Tensor:
    """Deterministic 32-dim nonperiodic + 4-band sinusoidal encoding on FP32 `xy [..., 2]`."""
    if freqs is None:
        freqs = xy.new_tensor(_FOURIER_BANDS)
    ang = xy[..., :, None] * freqs  # [..., 2, 4]
    raw18 = torch.cat((xy, ang.sin().flatten(-2), ang.cos().flatten(-2)), dim=-1)  # [..., 18]
    return torch.cat((raw18, raw18[..., :14]), dim=-1)  # [..., 32]


class ClosedLoopMacroHead(nn.Module):
    """Zero-init residual closed-loop bridge coupling board entities, tiles, and card choice."""

    ATTN_DIM = 128
    ATTN_HEADS = 4
    MATCHUP_DIM = 8
    TACTICAL_DIM = ATTN_DIM + MATCHUP_DIM + PHYSICS_DIM  # 152
    SPATIAL_CHANNELS = 16
    HIDDEN_DIM = 256

    def __init__(self, cfg) -> None:
        super().__init__()
        self.vocab_size = int(cfg.vocab_size)
        self.entity_dim = int(cfg.entity_dim)
        self.temporal_dim = int(cfg.temporal_dim)

        fields = tuple(cfg.entity_fields) if cfg.entity_fields else ()
        self.kind_idx = fields.index("kind") if "kind" in fields else 1
        self.side_idx = fields.index("side") if "side" in fields else 2
        self.row_idx = fields.index("row") if "row" in fields else 3
        self.x_idx = fields.index("x") if "x" in fields else 4
        self.y_idx = fields.index("y") if "y" in fields else 5
        self.hp_idx = fields.index("hp") if "hp" in fields else 6
        self.max_hp_idx = fields.index("max_hp") if "max_hp" in fields else 7

        self.register_buffer(
            "unit_physics",
            torch.zeros(self.vocab_size + 1, PHYSICS_DIM, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "summon_row_ids",
            torch.zeros(self.vocab_size + 1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "grid_xy_map",
            torch.zeros(1, 2, HEIGHT, WIDTH, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "fourier_freqs",
            torch.zeros(4, dtype=torch.float32),
            persistent=False,
        )

        # 1. Eager Entity-Matchup Cross-Attention modules
        q_in_dim = self.entity_dim + PHYSICS_DIM  # shared board unit row emb + 16d physics
        kv_in_dim = self.entity_dim + PHYSICS_DIM + 8 + 32
        self.hand_q_norm = nn.LayerNorm(q_in_dim)
        self.hand_q_proj = nn.Linear(q_in_dim, self.ATTN_DIM)
        self.ent_kv_norm = nn.LayerNorm(kv_in_dim)
        self.ent_kv_proj = nn.Linear(kv_in_dim, 2 * self.ATTN_DIM)
        self.tower_key_bias = nn.Parameter(torch.zeros(1, 1, self.ATTN_DIM))
        self.attn_out_proj = nn.Linear(self.ATTN_DIM, self.ATTN_DIM)

        # 2. Eager Coarse 2D Spatial Field modules
        sp_in_dim = self.ATTN_DIM + 8
        self.spatial_ent_proj = nn.Linear(sp_in_dim, self.SPATIAL_CHANNELS)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(self.SPATIAL_CHANNELS + 3, self.SPATIAL_CHANNELS, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.SPATIAL_CHANNELS, self.SPATIAL_CHANNELS, kernel_size=3, padding=1),
        )

        # 3. Context-conditioned Macro + Coarse Tile Readout modules
        macro_in_dim = self.temporal_dim + self.entity_dim + self.TACTICAL_DIM
        self.macro_mlp = nn.Sequential(
            nn.LayerNorm(macro_in_dim),
            nn.Linear(macro_in_dim, self.HIDDEN_DIM),
            nn.GELU(),
            nn.Linear(self.HIDDEN_DIM, self.HIDDEN_DIM),
            nn.GELU(),
        )
        self.spatial_query = nn.Linear(self.HIDDEN_DIM, self.SPATIAL_CHANNELS)
        self.spatial_tile_bias = nn.Embedding(self.vocab_size + 1, TILES)

        self.slot_out = nn.Linear(self.HIDDEN_DIM + 2, 1)
        self.wait_out = nn.Sequential(
            nn.LayerNorm(self.temporal_dim + self.HIDDEN_DIM + 8),
            nn.Linear(self.temporal_dim + self.HIDDEN_DIM + 8, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        ref_dev = self.hand_q_proj.weight.device
        if ref_dev.type != "meta":
            self.init_nonpersistent_buffers(ref_dev)
            self.reset_zero_residual_parameters()

    def init_nonpersistent_buffers(self, device: torch.device | str) -> None:
        dev = torch.device(device)
        if dev.type == "meta":
            return
        phys, summ = get_unit_physics_tensors(self.vocab_size, device=dev)
        self.unit_physics = phys
        self.summon_row_ids = summ
        yy, xx = torch.meshgrid(
            (torch.arange(HEIGHT, device=dev, dtype=torch.float32) + 0.5) / HEIGHT,
            (torch.arange(WIDTH, device=dev, dtype=torch.float32) + 0.5) / WIDTH,
            indexing="ij",
        )
        self.grid_xy_map = torch.stack((xx, yy), dim=0).unsqueeze(0)
        self.fourier_freqs = torch.tensor(_FOURIER_BANDS, device=dev, dtype=torch.float32)

    def reset_zero_residual_parameters(self) -> None:
        """Deterministic initialization ensuring strictly zero output delta at step 0 (`KL == 0.0`)
        while keeping first-order gradients alive on step 1 for both card & tile branches.
        """
        dev = self.hand_q_proj.weight.device
        if dev.type == "meta":
            return
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261206)

        def _seeded_linear(lin: nn.Linear, std: float = 0.02) -> None:
            w = torch.randn(lin.weight.shape, generator=gen, dtype=torch.float32, device="cpu") * std
            lin.weight.data.copy_(w.to(device=dev, dtype=lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.data.zero_()

        def _seeded_conv(conv: nn.Conv2d, std: float = 0.02) -> None:
            w = torch.randn(conv.weight.shape, generator=gen, dtype=torch.float32, device="cpu") * std
            conv.weight.data.copy_(w.to(device=dev, dtype=conv.weight.dtype))
            if conv.bias is not None:
                conv.bias.data.zero_()

        with torch.no_grad():
            self.hand_q_norm.reset_parameters()
            self.ent_kv_norm.reset_parameters()
            _seeded_linear(self.hand_q_proj, 0.02)
            _seeded_linear(self.ent_kv_proj, 0.02)
            # Negative tower key bias so live troops dominate attention over static towers initially
            self.tower_key_bias.data.zero_()
            _seeded_linear(self.attn_out_proj, 0.02)

            _seeded_linear(self.spatial_ent_proj, 0.02)
            _seeded_conv(self.spatial_conv[0], 0.02)
            _seeded_conv(self.spatial_conv[2], 0.02)

            self.macro_mlp[0].reset_parameters()
            _seeded_linear(self.macro_mlp[1], 0.02)
            _seeded_linear(self.macro_mlp[3], 0.02)

            # Zero-init coarse tile generators -> z_coarse == 0.0 everywhere at step 0!
            self.spatial_query.weight.data.zero_()
            self.spatial_query.bias.data.zero_()
            self.spatial_tile_bias.weight.data.zero_()

            # Zero-init hidden weights on slot_out, but set 0.25 on [lme_energy, max_energy]
            # (which are 0.0 at step 0, so delta_slots == 0.0 at step 0, yet d(delta_slots)/d(z_coarse) != 0 on step 1!)
            self.slot_out.weight.data.zero_()
            self.slot_out.weight.data[:, -2:] = 0.25
            self.slot_out.bias.data.zero_()

            self.wait_out[0].reset_parameters()
            _seeded_linear(self.wait_out[1], 0.02)
            self.wait_out[3].weight.data.zero_()
            self.wait_out[3].bias.data.zero_()

    def eager_board_features(
        self,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        token: torch.Tensor,
        hands: torch.Tensor,
        row_embedding: nn.Embedding | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute fixed-shape `(slot_tactical [N, 4, 152], board_spatial [N, 16, 576])` in FP32."""
        with torch.autocast(device_type=entities.device.type, enabled=False):
            n_rows, n_ent, _ = entities.shape
            mask_b = entity_mask.bool()
            mask_f = mask_b.float()
            present = hands >= 0
            hand_idx = (hands.long() + 1).clamp(0, self.vocab_size)
            card_phys = self.unit_physics[hand_idx] * present.unsqueeze(-1).float()  # [N, 4, 16]

            if row_embedding is not None:
                summ_idx = self.summon_row_ids[hand_idx]
                shared_u_emb = row_embedding(summ_idx).float() * present.unsqueeze(-1).float()
            else:
                shared_u_emb = card_phys.new_zeros((n_rows, 4, self.entity_dim))

            q = self.hand_q_proj(self.hand_q_norm(torch.cat((shared_u_emb, card_phys), dim=-1)))  # [N, 4, 128]

            if n_ent == 0:
                slot_tac = torch.cat(
                    (q.new_zeros((n_rows, 4, self.ATTN_DIM + self.MATCHUP_DIM)), card_phys), dim=-1
                )
                grid_3 = torch.cat(
                    (q.new_zeros((n_rows, self.SPATIAL_CHANNELS + 1, HEIGHT, WIDTH)), self.grid_xy_map.expand(n_rows, -1, -1, -1)),
                    dim=1,
                )
                board_sp = self.spatial_conv(grid_3).flatten(2)
                return slot_tac * present.unsqueeze(-1).float(), board_sp

            ent_f = entities.float()
            raw_row = ent_f[..., self.row_idx]
            ent_ids = (raw_row * self.vocab_size).round().long() + 1
            ent_ids = torch.where(mask_b & (raw_row >= 0) & (ent_ids <= self.vocab_size), ent_ids, 0)
            ent_phys = self.unit_physics[ent_ids] * mask_f.unsqueeze(-1)  # [N, E, 16]

            kind_id = (ent_f[..., self.kind_idx] * 8.0).round().long()
            side_id = (ent_f[..., self.side_idx] * 2.0).round().long()
            is_own = (mask_b & (side_id == 0)).float()
            is_opp = (mask_b & (side_id == 1)).float()
            is_char = (mask_b & (kind_id == 1)).float()
            is_tower = (mask_b & (kind_id == 2)).float()

            xy = torch.stack((ent_f[..., self.x_idx], ent_f[..., self.y_idx]), dim=-1).clamp(0.0, 1.0)
            hp_cur = (ent_f[..., self.hp_idx].clamp_min(0.0)) * mask_f
            hp_max = ent_f[..., self.max_hp_idx].clamp_min(1e-4)
            hp_frac = (hp_cur / hp_max).clamp(0.0, 1.5) * mask_f
            hp_log = (hp_cur * 10.0).log1p() * mask_f

            ent_meta = torch.stack((is_own, is_opp, is_char, is_tower, xy[..., 0], xy[..., 1], hp_frac, hp_log), dim=-1)
            xy_f32 = _fourier_xy_32(xy, self.fourier_freqs) * mask_f.unsqueeze(-1)

            kv_in = torch.cat((token.float() * mask_f.unsqueeze(-1), ent_phys, ent_meta, xy_f32), dim=-1)
            k, v = self.ent_kv_proj(self.ent_kv_norm(kv_in)).chunk(2, dim=-1)
            k = k + is_tower.unsqueeze(-1) * self.tower_key_bias

            # NaN-safe Multi-Head Hand(4) x Entity(E) Cross-Attention
            hd = self.ATTN_DIM // self.ATTN_HEADS
            qh = q.view(n_rows, 4, self.ATTN_HEADS, hd).transpose(1, 2)  # [N, H, 4, hd]
            kh = k.view(n_rows, n_ent, self.ATTN_HEADS, hd).permute(0, 2, 3, 1)  # [N, H, hd, E]
            vh = v.view(n_rows, n_ent, self.ATTN_HEADS, hd).transpose(1, 2)  # [N, H, E, hd]

            scores = torch.matmul(qh, kh) * (hd ** -0.5)  # [N, H, 4, E]
            scores = scores.masked_fill(~mask_b[:, None, None, :], -1e9)
            w_attn = torch.softmax(scores, dim=-1) * mask_f[:, None, None, :]
            w_attn = w_attn / w_attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            attn_raw = torch.matmul(w_attn, vh).transpose(1, 2).reshape(n_rows, 4, self.ATTN_DIM)
            attn_out = self.attn_out_proj(attn_raw)

            # Explicit Analytical 8-Dim Pairwise Counter & Push-Synergy Signals
            opp_troop = (is_opp * is_char * (hp_cur > 0).float())  # [N, E]
            own_troop = (is_own * is_char * (hp_cur > 0).float())  # [N, E]

            # Physics columns: 1:is_spell, 2:fly, 3:tAir, 5:onlyB, 6:aoeA, 7:aoeG, 9:curse, 10:buffAlly, 11:pump, 12:cnt, 13:hp, 14:dmg
            opp_aoe_air = (opp_troop * (ent_phys[..., 6] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values  # [N]
            opp_aoe_gnd = (opp_troop * (ent_phys[..., 7] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values  # [N]
            opp_air_threat = (opp_troop * ent_phys[..., 2] * hp_log).max(dim=-1).values  # [N]
            opp_air_cnt = (opp_troop * ent_phys[..., 2]).sum(dim=-1).clamp_max(8.0) / 6.0  # [N]
            opp_gnd_cnt = (opp_troop * (1.0 - ent_phys[..., 2])).sum(dim=-1).clamp_max(12.0) / 6.0  # [N]
            opp_tank_hp = (opp_troop * (1.0 - ent_phys[..., 2]) * (ent_phys[..., 13] >= 0.80).float() * hp_log).max(dim=-1).values

            own_push_hp = (own_troop * hp_log).sum(dim=-1).clamp_max(4.0) / 2.0  # [N]
            opp_our_half = (opp_troop * (xy[..., 1] < 0.53).float() * hp_log).sum(dim=-1).clamp_max(4.0) / 2.0  # [N]
            opp_left_hp = (opp_troop * (xy[..., 0] < 0.5).float() * hp_log).sum(dim=-1)
            opp_right_hp = (opp_troop * (xy[..., 0] >= 0.5).float() * hp_log).sum(dim=-1)
            lane_diff = ((opp_left_hp - opp_right_hp) / 2.0).clamp(-1.5, 1.5)  # [N]

            c_fly = card_phys[..., 2]
            c_t_air = card_phys[..., 3]
            c_only_b = card_phys[..., 5]
            c_aoe_a = card_phys[..., 6]
            c_aoe_g = card_phys[..., 7]
            c_buff = card_phys[..., 10]
            c_pump = card_phys[..., 11]
            c_cnt = card_phys[..., 12]
            c_hp = card_phys[..., 13]
            c_dmg = card_phys[..., 14]
            is_fragile_swarm = ((c_cnt >= 0.35) | ((c_hp > 0.0) & (c_hp <= 0.68))).float()

            f0_splash_danger = is_fragile_swarm * (
                c_fly * opp_aoe_air[:, None] + (1.0 - c_fly) * opp_aoe_gnd[:, None]
            )
            f1_untargetable_air = ((1.0 - c_t_air) * (1.0 - c_only_b) * (1.0 - card_phys[..., 0]) * (1.0 - c_buff)) * opp_air_threat[:, None]
            f2_my_splash_val = c_aoe_a * opp_air_cnt[:, None] + c_aoe_g * opp_gnd_cnt[:, None]
            f3_my_dps_vs_tank = (c_dmg + c_cnt) * (1.0 - f0_splash_danger.clamp(0.0, 1.0)) * opp_tank_hp[:, None]
            f4_ally_synergy = own_push_hp[:, None] * (1.0 + 2.0 * c_buff)
            f5_def_urgency = opp_our_half[:, None].expand(-1, 4)
            f6_lane_diff = lane_diff[:, None].expand(-1, 4)
            f7_safe_pump = c_pump * (1.0 - opp_our_half[:, None].clamp(0.0, 1.0))

            matchup = torch.stack(
                (
                    f0_splash_danger,
                    f1_untargetable_air,
                    f2_my_splash_val,
                    f3_my_dps_vs_tank,
                    f4_ally_synergy,
                    f5_def_urgency,
                    f6_lane_diff,
                    f7_safe_pump,
                ),
                dim=-1,
            )
            slot_tac = torch.cat((attn_out, matchup, card_phys), dim=-1) * present.unsqueeze(-1).float()

            # Coarse 2D Spatial Entity Scatter -> [N, 16, 576]
            sp_ent = self.spatial_ent_proj(torch.cat((k, ent_meta), dim=-1))
            sums, occ = bilinear_scatter(sp_ent, xy, mask_b)
            avg_map = sums / occ.clamp_min(1e-6)
            grid_in = torch.cat((avg_map, occ.log1p(), self.grid_xy_map.expand(n_rows, -1, -1, -1)), dim=1)
            board_sp = self.spatial_conv(grid_in).flatten(2)  # [N, 16, 576]
            return slot_tac, board_sp

    def macro_and_coarse_tiles(
        self,
        context: torch.Tensor,
        card_features: torch.Tensor,
        slot_tactical: torch.Tensor,
        board_spatial: torch.Tensor,
        hands: torch.Tensor,
        tile_legal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(delta_slots [N, 4], delta_wait [N, 1], z_coarse [N, 4, 576])` in FP32."""
        with torch.autocast(device_type=context.device.type, enabled=False):
            ctx_f = context.float()
            cf_f = card_features.float()
            present = hands >= 0
            present_f = present.float()
            hand_idx = (hands.long() + 1).clamp(0, self.vocab_size)

            ctx_slots = ctx_f[:, None, :].expand(-1, 4, -1)
            hidden = self.macro_mlp(torch.cat((ctx_slots, cf_f, slot_tactical.float()), dim=-1))  # [N, 4, 256]
            hidden = hidden * present_f.unsqueeze(-1)

            w_sp = self.spatial_query(hidden)  # [N, 4, 16] (zero at step 0)
            b_tile = self.spatial_tile_bias(hand_idx) * present_f.unsqueeze(-1)  # [N, 4, 576] (zero at step 0)
            z_coarse = torch.bmm(w_sp, board_spatial.float()) + b_tile  # [N, 4, 576]

            t_leg = tile_legal.bool()
            slot_any = t_leg.any(dim=-1)
            leg_cnt = t_leg.sum(dim=-1).clamp_min(1).float()
            z_masked = z_coarse.masked_fill(~t_leg, -1e9)
            lse = torch.logsumexp(z_masked, dim=-1)
            # Action-count-invariant Log-Mean-Exp: zero spell 576-vs-270 bias!
            lme_energy = torch.where(slot_any, lse - leg_cnt.log(), torch.zeros_like(lse))
            max_energy = torch.where(slot_any, z_masked.max(dim=-1).values, torch.zeros_like(lse))

            slot_in = torch.cat((hidden, lme_energy.unsqueeze(-1), max_energy.unsqueeze(-1)), dim=-1)
            delta_slots = self.slot_out(slot_in).squeeze(-1) * present_f  # [N, 4]

            denom = present_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            hidden_mean = hidden.sum(dim=1) / denom
            wait_in = torch.cat((ctx_f, hidden_mean, lme_energy * present_f, max_energy * present_f), dim=-1)
            delta_wait = self.wait_out(wait_in)  # [N, 1]
            return delta_slots, delta_wait, z_coarse


class CriticOmniscientMatchupHead(nn.Module):
    """Zero-init bilateral `(Own Hand + Enemy Hand) x Live Board Entities` residual for `StateValueNetwork`.

    Lets the omniscient Critic distinguish before a play occurs whether either player's hand
    holds hard counters (splash vs swarm, anti-air vs Balloon, single-target DPS vs Wizard/Tank)
    against the active units on the board, reducing GAE advantage baseline variance at +0% step latency.
    """

    ATTN_DIM = 128
    ATTN_HEADS = 4
    BILAT_SCALARS = 12

    def __init__(self, cfg) -> None:
        super().__init__()
        self.vocab_size = int(cfg.vocab_size)
        self.entity_dim = int(cfg.entity_dim)
        self.temporal_dim = int(cfg.temporal_dim)

        efields = tuple(cfg.entity_fields) if cfg.entity_fields else ()
        self.kind_idx = efields.index("kind") if "kind" in efields else 1
        self.side_idx = efields.index("side") if "side" in efields else 2
        self.row_idx = efields.index("row") if "row" in efields else 3
        self.x_idx = efields.index("x") if "x" in efields else 4
        self.y_idx = efields.index("y") if "y" in efields else 5
        self.hp_idx = efields.index("hp") if "hp" in efields else 6
        self.max_hp_idx = efields.index("max_hp") if "max_hp" in efields else 7

        hfields = tuple(cfg.header_fields) if cfg.header_fields else ()
        self.own_hand_cols = tuple(i for i, f in enumerate(hfields) if f == "hand_card")[:4]
        self.own_cost_cols = tuple(i for i, f in enumerate(hfields) if f == "hand_cost")[:4]
        self.own_elix_col = hfields.index("elixir") if "elixir" in hfields else 2
        self.own_res_col = hfields.index("elixir_reserved") if "elixir_reserved" in hfields else 3

        self.register_buffer(
            "unit_physics",
            torch.zeros(self.vocab_size + 1, PHYSICS_DIM, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "summon_row_ids",
            torch.zeros(self.vocab_size + 1, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "fourier_freqs",
            torch.zeros(4, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "own_hand_cols_buf",
            torch.zeros(len(self.own_hand_cols), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "own_cost_cols_buf",
            torch.zeros(len(self.own_cost_cols), dtype=torch.long),
            persistent=False,
        )

        q_in_dim = self.entity_dim + PHYSICS_DIM + 4
        kv_in_dim = self.entity_dim + PHYSICS_DIM + 8 + 32
        self.hand_q_norm = nn.LayerNorm(q_in_dim)
        self.hand_q_proj = nn.Linear(q_in_dim, self.ATTN_DIM)
        self.ent_kv_norm = nn.LayerNorm(kv_in_dim)
        self.ent_kv_proj = nn.Linear(kv_in_dim, 2 * self.ATTN_DIM)
        self.tower_key_bias = nn.Parameter(torch.zeros(1, 1, self.ATTN_DIM))

        pair_in_dim = 3 * self.ATTN_DIM + PHYSICS_DIM + 4
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_in_dim),
            nn.Linear(pair_in_dim, self.ATTN_DIM),
            nn.GELU(),
            nn.Linear(self.ATTN_DIM, self.ATTN_DIM),
            nn.GELU(),
        )

        out_in_dim = 4 * self.ATTN_DIM + self.BILAT_SCALARS
        self.out_proj = nn.Sequential(
            nn.LayerNorm(out_in_dim),
            nn.Linear(out_in_dim, 256),
            nn.GELU(),
        )
        self.ctx_head = nn.Linear(256, self.temporal_dim)
        self.val_head = nn.Linear(256, 1)

        ref_dev = self.hand_q_proj.weight.device
        if ref_dev.type != "meta":
            self.init_nonpersistent_buffers(ref_dev)
            self.reset_zero_residual_parameters()

    def init_nonpersistent_buffers(self, device: torch.device | str) -> None:
        dev = torch.device(device)
        if dev.type == "meta":
            return
        phys, summ = get_unit_physics_tensors(self.vocab_size, device=dev)
        self.unit_physics = phys
        self.summon_row_ids = summ
        self.fourier_freqs = torch.tensor(_FOURIER_BANDS, device=dev, dtype=torch.float32)
        self.own_hand_cols_buf = torch.tensor(self.own_hand_cols, device=dev, dtype=torch.long)
        self.own_cost_cols_buf = torch.tensor(self.own_cost_cols, device=dev, dtype=torch.long)

    def reset_zero_residual_parameters(self) -> None:
        dev = self.hand_q_proj.weight.device
        if dev.type == "meta":
            return
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261207)

        def _seeded_lin(lin: nn.Linear, std: float = 0.02) -> None:
            w = torch.randn(lin.weight.shape, generator=gen, dtype=torch.float32, device="cpu") * std
            lin.weight.data.copy_(w.to(device=dev, dtype=lin.weight.dtype))
            if lin.bias is not None:
                lin.bias.data.zero_()

        with torch.no_grad():
            self.hand_q_norm.reset_parameters()
            self.ent_kv_norm.reset_parameters()
            _seeded_lin(self.hand_q_proj, 0.02)
            _seeded_lin(self.ent_kv_proj, 0.02)
            self.tower_key_bias.data.zero_()
            self.pair_mlp[0].reset_parameters()
            _seeded_lin(self.pair_mlp[1], 0.02)
            _seeded_lin(self.pair_mlp[3], 0.02)
            self.out_proj[0].reset_parameters()
            _seeded_lin(self.out_proj[1], 0.02)
            # Zero-init final context & direct value heads -> exact 0.0 delta at step 0!
            self.ctx_head.weight.data.zero_()
            self.ctx_head.bias.data.zero_()
            self.val_head.weight.data.zero_()
            self.val_head.bias.data.zero_()

    def _chunk_forward(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        token: torch.Tensor,
        row_embedding: nn.Embedding | None,
        enemy_priv: torch.Tensor | None,
        priv_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=header.device.type, enabled=False):
            n_rows, n_ent, _ = entities.shape
            dev = header.device

            # 1. Own 4 hand slots from normalized `header`
            if len(self.own_hand_cols) == 4:
                h_cols = self.own_hand_cols_buf
                c_cols = self.own_cost_cols_buf
                raw_own = header.index_select(-1, h_cols).float()
                own_ids = (raw_own * self.vocab_size).round().long()
                own_valid = (raw_own >= 0.0) & (own_ids >= 0) & (own_ids < self.vocab_size)
                own_idx = torch.where(own_valid, own_ids + 1, 0)
                own_avail = (header[:, self.own_elix_col].float() - header[:, self.own_res_col].float().clamp_min(0.0)).clamp_min(0.0) * 10.0
                own_costs = header.index_select(-1, c_cols).float().clamp(0.0, 10.0) * 10.0
                own_afford = (own_valid & (own_costs <= own_avail[:, None] + 1e-4)).float()
                own_def = ((own_costs - own_avail[:, None]).clamp(0.0, 10.0) / 10.0) * own_valid.float()
            else:
                own_valid = torch.zeros((n_rows, 4), dtype=torch.bool, device=dev)
                own_idx = torch.zeros((n_rows, 4), dtype=torch.long, device=dev)
                own_avail = torch.zeros((n_rows,), dtype=torch.float32, device=dev)
                own_afford = torch.zeros((n_rows, 4), dtype=torch.float32, device=dev)
                own_def = torch.zeros((n_rows, 4), dtype=torch.float32, device=dev)

            # 2. Enemy 4 hand slots from privileged `enemy_priv` (masked cleanly when absent/dropped)
            if enemy_priv is not None:
                ep_ids = enemy_priv[:, 3:7].long().clamp(-1, self.vocab_size - 1)
                opp_valid = ep_ids >= 0
                if priv_scale is not None:
                    opp_valid = opp_valid & (priv_scale > 0.0)[:, None]
                opp_idx = torch.where(opp_valid, ep_ids + 1, 0)
                opp_avail = ((enemy_priv[:, 0].float() - enemy_priv[:, 1].float().clamp_min(0.0)).clamp_min(0.0)) / 10000.0
                opp_costs = enemy_priv[:, 16:20].float().clamp(0.0, 10.0)
                opp_afford = (opp_valid & (enemy_priv[:, 20:24] == 0) & (opp_costs <= opp_avail[:, None] + 1e-4)).float()
                opp_def = ((opp_costs - opp_avail[:, None]).clamp(0.0, 10.0) / 10.0) * opp_valid.float()
                p_mult = priv_scale[:, None] if priv_scale is not None else header.new_ones((n_rows, 1), dtype=torch.float32)
            else:
                opp_valid = torch.zeros((n_rows, 4), dtype=torch.bool, device=dev)
                opp_idx = torch.zeros((n_rows, 4), dtype=torch.long, device=dev)
                opp_avail = torch.zeros((n_rows,), dtype=torch.float32, device=dev)
                opp_afford = torch.zeros((n_rows, 4), dtype=torch.float32, device=dev)
                opp_def = torch.zeros((n_rows, 4), dtype=torch.float32, device=dev)
                p_mult = header.new_zeros((n_rows, 1), dtype=torch.float32)

            both_idx = torch.cat((own_idx, opp_idx), dim=1)  # [N, 8]
            both_val_f = torch.cat((own_valid.float(), opp_valid.float()), dim=1)  # [N, 8]
            both_phys = self.unit_physics[both_idx] * both_val_f.unsqueeze(-1)  # [N, 8, 16]

            if row_embedding is not None:
                both_u_emb = row_embedding(self.summon_row_ids[both_idx]).float() * both_val_f.unsqueeze(-1)
            else:
                both_u_emb = both_phys.new_zeros((n_rows, 8, self.entity_dim))

            side_sign = torch.cat(
                (both_phys.new_ones((n_rows, 4, 1)), -both_phys.new_ones((n_rows, 4, 1))), dim=1
            )
            both_aff = torch.cat((own_afford, opp_afford), dim=1).unsqueeze(-1)
            both_def = torch.cat((own_def, opp_def), dim=1).unsqueeze(-1)
            q_meta = torch.cat((side_sign, both_aff, both_def, both_val_f.unsqueeze(-1)), dim=-1)  # [N, 8, 4]
            q = self.hand_q_proj(self.hand_q_norm(torch.cat((both_u_emb, both_phys, q_meta), dim=-1))) * both_val_f.unsqueeze(-1)

            if n_ent == 0:
                attn_out = q.new_zeros((n_rows, 8, self.ATTN_DIM))
                bilat = q.new_zeros((n_rows, self.BILAT_SCALARS))
            else:
                mask_b = entity_mask.bool()
                mask_f = mask_b.float()
                ent_f = entities.float()
                raw_row = ent_f[..., self.row_idx]
                ent_ids = (raw_row * self.vocab_size).round().long() + 1
                ent_ids = torch.where(mask_b & (raw_row >= 0.0) & (ent_ids <= self.vocab_size), ent_ids, 0)
                ent_phys = self.unit_physics[ent_ids] * mask_f.unsqueeze(-1)

                kind_id = (ent_f[..., self.kind_idx] * 8.0).round().long()
                side_id = (ent_f[..., self.side_idx] * 2.0).round().long()
                is_own = (mask_b & (side_id == 0)).float()
                is_opp = (mask_b & (side_id == 1)).float()
                is_char = (mask_b & (kind_id == 1)).float()
                is_tower = (mask_b & (kind_id == 2)).float()

                xy = torch.stack((ent_f[..., self.x_idx], ent_f[..., self.y_idx]), dim=-1).clamp(0.0, 1.0)
                hp_cur = ent_f[..., self.hp_idx].clamp_min(0.0) * mask_f
                hp_max = ent_f[..., self.max_hp_idx].clamp_min(1e-4)
                hp_frac = (hp_cur / hp_max).clamp(0.0, 1.5) * mask_f
                hp_log = (hp_cur * 10.0).log1p() * mask_f

                ent_meta = torch.stack((is_own, is_opp, is_char, is_tower, xy[..., 0], xy[..., 1], hp_frac, hp_log), dim=-1)
                xy_f32 = _fourier_xy_32(xy, self.fourier_freqs) * mask_f.unsqueeze(-1)
                kv_in = torch.cat((token.float() * mask_f.unsqueeze(-1), ent_phys, ent_meta, xy_f32), dim=-1)
                k, v = self.ent_kv_proj(self.ent_kv_norm(kv_in)).chunk(2, dim=-1)
                k = k + is_tower.unsqueeze(-1) * self.tower_key_bias

                hd = self.ATTN_DIM // self.ATTN_HEADS
                qh = q.view(n_rows, 8, self.ATTN_HEADS, hd).transpose(1, 2)  # [N, H, 8, hd]
                kh = k.view(n_rows, n_ent, self.ATTN_HEADS, hd).permute(0, 2, 3, 1)  # [N, H, hd, E]
                vh = v.view(n_rows, n_ent, self.ATTN_HEADS, hd).transpose(1, 2)  # [N, H, E, hd]

                scores = torch.matmul(qh, kh) * (hd ** -0.5)
                scores = scores.masked_fill(~mask_b[:, None, None, :], -1e9)
                w_attn = torch.softmax(scores, dim=-1) * mask_f[:, None, None, :]
                w_attn = w_attn / w_attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                attn_out = torch.matmul(w_attn, vh).transpose(1, 2).reshape(n_rows, 8, self.ATTN_DIM) * both_val_f.unsqueeze(-1)

                # Explicit Bilateral Counter Coverage Summary (12 scalars)
                opp_trp = is_opp * is_char * (hp_cur > 0).float()
                own_trp = is_own * is_char * (hp_cur > 0).float()

                opp_air_hp = (opp_trp * ent_phys[..., 2] * hp_log).sum(dim=-1).clamp_max(4.0) / 2.0
                opp_swm_cnt = (opp_trp).sum(dim=-1).clamp_max(12.0) / 6.0
                opp_spl_air = (opp_trp * (ent_phys[..., 6] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values
                opp_spl_gnd = (opp_trp * (ent_phys[..., 7] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values

                own_air_hp = (own_trp * ent_phys[..., 2] * hp_log).sum(dim=-1).clamp_max(4.0) / 2.0
                own_swm_cnt = (own_trp).sum(dim=-1).clamp_max(12.0) / 6.0
                own_spl_air = (own_trp * (ent_phys[..., 6] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values
                own_spl_gnd = (own_trp * (ent_phys[..., 7] + ent_phys[..., 9]).clamp_max(1.5)).max(dim=-1).values

                own_p = both_phys[:, :4]  # [N, 4, 16]
                opp_p = both_phys[:, 4:]  # [N, 4, 16]
                own_vf = own_valid.float()
                opp_vf = opp_valid.float()

                own_has_t_air = (own_p[..., 3] * own_vf).max(dim=-1).values
                own_has_aoe = ((own_p[..., 6] + own_p[..., 7]).clamp_max(1.0) * own_vf).max(dim=-1).values
                own_aff_dps = ((own_p[..., 14] + own_p[..., 12]) * own_afford).max(dim=-1).values

                opp_has_t_air = (opp_p[..., 3] * opp_vf).max(dim=-1).values * p_mult.squeeze(-1)
                opp_has_aoe = ((opp_p[..., 6] + opp_p[..., 7]).clamp_max(1.0) * opp_vf).max(dim=-1).values * p_mult.squeeze(-1)
                opp_aff_dps = ((opp_p[..., 14] + opp_p[..., 12]) * opp_afford).max(dim=-1).values * p_mult.squeeze(-1)

                bilat = torch.stack(
                    (
                        opp_air_hp * (1.0 - own_has_t_air),     # unanswered enemy air!
                        opp_swm_cnt * own_has_aoe,              # we hold splash vs enemy swarm
                        opp_spl_air,                            # active enemy air-splash on board
                        opp_spl_gnd,                            # active enemy ground-splash on board
                        own_aff_dps,                            # immediate affordable defensive DPS
                        own_air_hp * (1.0 - opp_has_t_air),     # enemy cannot answer our air push!
                        own_swm_cnt * opp_has_aoe,              # enemy holds splash vs our swarm!
                        own_spl_air * p_mult.squeeze(-1),
                        own_spl_gnd * p_mult.squeeze(-1),
                        opp_aff_dps,
                        (own_avail - opp_avail * p_mult.squeeze(-1).clamp_max(1.0)) / 10.0,
                        p_mult.squeeze(-1).clamp_max(1.0),
                    ),
                    dim=-1,
                )

            pair_in = torch.cat((q, attn_out, q * attn_out, both_phys, q_meta), dim=-1)
            pair_feat = self.pair_mlp(pair_in) * both_val_f.unsqueeze(-1)  # [N, 8, 128]

            own_attn = pair_feat[:, :4]
            opp_attn = pair_feat[:, 4:] * p_mult.unsqueeze(-1)
            own_mean = own_attn.sum(dim=1) / own_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            opp_mean = opp_attn.sum(dim=1) / opp_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
            own_max = torch.where(own_valid.any(dim=-1, keepdim=True), own_attn.masked_fill(~own_valid.unsqueeze(-1), -1e4).max(dim=1).values, torch.zeros_like(own_mean))
            opp_max = torch.where(opp_valid.any(dim=-1, keepdim=True), opp_attn.masked_fill(~opp_valid.unsqueeze(-1), -1e4).max(dim=1).values, torch.zeros_like(opp_mean))

            fused = self.out_proj(torch.cat((own_mean, own_max, opp_mean, opp_max, bilat), dim=-1))
            return self.ctx_head(fused), self.val_head(fused).squeeze(-1)

    def forward_microbatched(
        self,
        header_flat: torch.Tensor,
        entities_flat: torch.Tensor,
        entity_mask_flat: torch.Tensor,
        token_flat: torch.Tensor,
        row_embedding: nn.Embedding | None,
        *,
        enemy_priv_flat: torch.Tensor | None = None,
        priv_scale_flat: torch.Tensor | None = None,
        real_frames: torch.Tensor | None = None,
        chunk_size: int = 8192,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        total = header_flat.shape[0]
        cap = 2048 if torch.is_grad_enabled() else 8192
        chunk = max(64, min(int(chunk_size), cap))
        if real_frames is not None:
            valid_idx = real_frames.bool().nonzero().flatten()
            n_val = int(valid_idx.numel())
            if n_val == 0:
                return (
                    header_flat.new_zeros((total, self.temporal_dim), dtype=torch.float32),
                    header_flat.new_zeros((total,), dtype=torch.float32),
                )
            if n_val == total and total <= chunk:
                return self._chunk_forward(
                    header_flat, entities_flat, entity_mask_flat, token_flat,
                    row_embedding, enemy_priv_flat, priv_scale_flat,
                )
            c_parts, v_parts = [], []
            for s in range(0, n_val, chunk):
                r = valid_idx[s : s + chunk]
                ep_sub = None if enemy_priv_flat is None else enemy_priv_flat[r]
                ps_sub = None if priv_scale_flat is None else priv_scale_flat[r]
                dc, dv = self._chunk_forward(
                    header_flat[r], entities_flat[r], entity_mask_flat[r], token_flat[r],
                    row_embedding, ep_sub, ps_sub,
                )
                c_parts.append(dc)
                v_parts.append(dv)
            dc_all = c_parts[0] if len(c_parts) == 1 else torch.cat(c_parts, dim=0)
            dv_all = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
            out_c = header_flat.new_zeros((total, self.temporal_dim), dtype=torch.float32).index_copy(0, valid_idx, dc_all)
            out_v = header_flat.new_zeros((total,), dtype=torch.float32).index_copy(0, valid_idx, dv_all)
            return out_c, out_v
        if total <= chunk:
            return self._chunk_forward(
                header_flat, entities_flat, entity_mask_flat, token_flat,
                row_embedding, enemy_priv_flat, priv_scale_flat,
            )
        c_parts, v_parts = [], []
        for s in range(0, total, chunk):
            e = min(total, s + chunk)
            ep_sub = None if enemy_priv_flat is None else enemy_priv_flat[s:e]
            ps_sub = None if priv_scale_flat is None else priv_scale_flat[s:e]
            dc, dv = self._chunk_forward(
                header_flat[s:e], entities_flat[s:e], entity_mask_flat[s:e], token_flat[s:e],
                row_embedding, ep_sub, ps_sub,
            )
            c_parts.append(dc)
            v_parts.append(dv)
        return torch.cat(c_parts, dim=0), torch.cat(v_parts, dim=0)
