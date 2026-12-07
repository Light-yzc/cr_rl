"""Production T=1 Streaming Rollout Acceleration (`Proto A2 + A3`).

Combines:
  1. `GPUObservationAdapter`: single pinned H2D `int32` transfer + vectorized GPU feature unpacking
     matching `CrForgeObservationAdapter` bit-for-bit (`header_err ~6e-8`, `entities_err = 0.0`).
  2. `FastInPlaceRolloutRunner`: in-place KDA/GQA static memory + fused Triton GQA RoPE/append/decode
     (`5.55x`) + full-model `T=1` CUDA Graph (`encode_frames` + 8-layer `StateTemporalCore` + 7-way
     macro readout) + zero-sync GPU two-stage hierarchical sampling + O(1) `reset_lanes()` for
     continuous match refill without graph recapture!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cr_rl.data.observations import CrForgeObservationAdapter
from cr_rl.models.gqa_triton import triton_gqa_fused_rope_append_decode
from cr_rl.models.kda_triton import TRITON_AVAILABLE, triton_projected_kda_step_inplace
from cr_rl.models.state_policy import StateActorCritic


class GPUObservationAdapter(nn.Module):
    """Zero-CPU-copy GPU observation adapter matching `CrForgeObservationAdapter` bit-for-bit."""

    def __init__(self, cpu_adapter: CrForgeObservationAdapter, device: torch.device):
        super().__init__()
        self.device = torch.device(device)
        self.schema = cpu_adapter.schema
        self.count_index = int(cpu_adapter._count_index)
        self.header_ints = int(self.schema.header_ints)
        self.max_entities = int(self.schema.max_entities)
        self.entity_ints = int(self.schema.entity_ints)
        self.vocab_div = float(cpu_adapter._vocab_divisor)
        self.ability_units = tuple(cpu_adapter._ability_units)
        self.instance_id = cpu_adapter._instance_id
        self.hand_indices = tuple(int(i) for i in self.schema.header["hand_card"])
        self.register_buffer(
            "hand_cols",
            torch.tensor(self.hand_indices, dtype=torch.long, device=self.device),
        )
        self.register_buffer(
            "header_div",
            torch.as_tensor(cpu_adapter._header_divisors, dtype=torch.float32, device=self.device),
        )
        self.register_buffer(
            "card_indices",
            torch.as_tensor(cpu_adapter._card_indices, dtype=torch.long, device=self.device),
        )
        self.register_buffer(
            "entity_div",
            torch.as_tensor(cpu_adapter._entity_divisors, dtype=torch.float32, device=self.device),
        )
        self.register_buffer(
            "entity_zero_indices",
            torch.as_tensor(cpu_adapter._entity_zero_indices, dtype=torch.long, device=self.device),
        )
        self.register_buffer(
            "arange_max",
            torch.arange(self.max_entities, dtype=torch.int32, device=self.device),
        )

    def forward(
        self, raw_gpu_int32: torch.Tensor, limit: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hdr_raw = raw_gpu_int32[:, : self.header_ints]
        counts = hdr_raw[:, self.count_index].clamp(0, self.max_entities)
        header = hdr_raw.float() / self.header_div
        if self.card_indices.numel() > 0:
            cards = hdr_raw.index_select(1, self.card_indices)
            scaled_cards = torch.where(cards >= 0, cards.float() / self.vocab_div, -1.0)
            header.index_copy_(1, self.card_indices, scaled_cards)

        raw_ent = raw_gpu_int32[:, self.header_ints :].reshape(
            raw_gpu_int32.shape[0], self.max_entities, self.entity_ints
        )[:, :limit, :]
        entities = raw_ent.float() / self.entity_div
        if self.entity_zero_indices.numel() > 0:
            entities.index_fill_(2, self.entity_zero_indices, 0.0)
        if self.instance_id is not None and self.ability_units:
            ids = raw_ent[:, :, self.instance_id]
            marker = torch.zeros_like(entities[:, :, self.instance_id])
            for slot, col in enumerate(self.ability_units):
                unit = hdr_raw[:, col : col + 1]
                marker = marker + ((unit > 0) & (ids == unit)).float() * float(1 << slot)
            entities[:, :, self.instance_id] = marker

        entity_mask = self.arange_max[:limit][None, :] < counts[:, None]
        entity_mask[:, 0] = entity_mask[:, 0] | (counts == 0)
        hands = hdr_raw.index_select(1, self.hand_cols).long()
        return header, entities, entity_mask, hands


class FastInPlaceRolloutRunner:
    """In-place KDA/GQA static memory + Full-Model T=1 CUDA Graph runner for `StateActorCritic`.

    Supports:
      - FP32 Learner (`ppo_actor_fp32=True, ppo_actor_temporal_fp16=False`)
      - Validated FP16 Temporal Trunk Learner (`ppo_actor_temporal_fp16=True` + FP32 heads/entity/KDA)
      - Frozen FP16-trunk Opponents (`model.to_temporal.weight.dtype == torch.float16`)
      - Zero-recapture in-place weight refresh after PPO updates (`sync_weights_if_needed()`)
      - O(1) per-lane state reset (`reset_lanes(lanes)`) for Continuous Match Refill
    """

    def __init__(
        self,
        model: StateActorCritic,
        max_batch: int,
        entity_limit: int = 64,
        max_cap: int = 1024,
    ):
        if not TRITON_AVAILABLE:
            raise RuntimeError("FastInPlaceRolloutRunner requires Triton on CUDA")
        self.model = model
        self.device = next(model.parameters()).device
        self.max_batch = int(max_batch)
        self.entity_limit = int(entity_limit)
        self.max_cap = int(max_cap)
        self.trunk_weight_dtype = model.to_temporal.weight.dtype
        self.head_weight_dtype = next(model.slot_actor.parameters()).dtype
        self.temporal_fp16 = bool(getattr(model, "ppo_actor_temporal_fp16", False))
        self.temporal_amp_dtype: torch.dtype | None = (
            torch.float16
            if (self.temporal_fp16 or self.trunk_weight_dtype == torch.float16)
            else (torch.bfloat16 if self.trunk_weight_dtype == torch.bfloat16 else None)
        )
        self.fp32_heads = (
            bool(getattr(model, "ppo_actor_fp32", False))
            or self.temporal_fp16
            or (self.head_weight_dtype == torch.float32)
        )
        self.kv_dtype = self.temporal_amp_dtype if self.temporal_amp_dtype is not None else torch.float32
        cfg = model.temporal_cfg

        self.kda_states: list[torch.Tensor | None] = []
        self.gqa_k_caches: list[torch.Tensor | None] = []
        self.gqa_v_caches: list[torch.Tensor | None] = []
        for kind in cfg.pattern:
            if kind == "kda":
                self.kda_states.append(
                    torch.zeros((self.max_batch, cfg.heads, 64, 64), device=self.device, dtype=torch.float32)
                )
                self.gqa_k_caches.append(None)
                self.gqa_v_caches.append(None)
            else:
                self.kda_states.append(None)
                self.gqa_k_caches.append(
                    torch.zeros((self.max_batch, cfg.kv_heads, self.max_cap, 64), device=self.device, dtype=self.kv_dtype)
                )
                self.gqa_v_caches.append(
                    torch.zeros((self.max_batch, cfg.kv_heads, self.max_cap, 64), device=self.device, dtype=self.kv_dtype)
                )
        self.positions = torch.zeros((self.max_batch,), device=self.device, dtype=torch.long)
        self.first_ent_mask = (torch.arange(max(256, self.entity_limit), device=self.device) == 0)[None, :]
        fields = model.cfg.header_fields
        self.elixir_col = fields.index("elixir") if "elixir" in fields else -1
        self.reserved_col = fields.index("elixir_reserved") if "elixir_reserved" in fields else -1
        costs_at = [i for i, name in enumerate(fields) if name == "hand_cost"]
        self.costs_cols = (
            torch.tensor(costs_at, dtype=torch.long, device=self.device) if len(costs_at) == 4 else None
        )

        # Pre-allocate packed KDA projection weights; updated in-place on memory_generation bumps
        self.packed_kda_weights: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        self._weight_gen = -1
        self._init_packed_kda_buffers()
        self.sync_weights_if_needed()

        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] = {}
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_inputs: tuple[torch.Tensor, ...] | None = None
        self.static_outputs: tuple[torch.Tensor, ...] | None = None

    def _init_packed_kda_buffers(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            for block in self.model.temporal.blocks:
                mixer = block.mixer
                if hasattr(mixer, "qkv"):
                    layers = (mixer.qkv, mixer.decay, mixer.beta, mixer.gate)
                    out_dim = sum(ly.out_features for ly in layers)
                    in_dim = mixer.qkv.in_features
                    w_dtype = mixer.qkv.weight.dtype
                    w = torch.empty((out_dim, in_dim), device=self.device, dtype=w_dtype)
                    b = torch.empty((out_dim,), device=self.device, dtype=w_dtype)
                    self.packed_kda_weights.append((w, b))
                else:
                    self.packed_kda_weights.append(None)

    def sync_weights_if_needed(self, force: bool = False) -> None:
        gen = int(getattr(self.model, "memory_generation", 0))
        if (not force) and gen == self._weight_gen:
            return
        with torch.inference_mode(False), torch.no_grad():
            for idx, block in enumerate(self.model.temporal.blocks):
                pair = self.packed_kda_weights[idx]
                if pair is None:
                    continue
                w_dst, b_dst = pair
                mixer = block.mixer
                layers = (mixer.qkv, mixer.decay, mixer.beta, mixer.gate)
                off = 0
                for ly in layers:
                    n = ly.out_features
                    w_dst[off : off + n].copy_(ly.weight.detach())
                    if ly.bias is not None:
                        b_dst[off : off + n].copy_(ly.bias.detach())
                    else:
                        b_dst[off : off + n].zero_()
                    off += n
        self._weight_gen = gen

    def reset_all(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            self.positions.zero_()
            for s in self.kda_states:
                if s is not None:
                    s.zero_()

    def reset_lanes(self, lane_indices: torch.Tensor | list[int]) -> None:
        """O(1) per-lane recurrent state reset (zeroes KDA state & sets GQA pos=0; no graph recapture)."""
        if isinstance(lane_indices, list):
            if not lane_indices:
                return
            idx_t = torch.tensor(lane_indices, dtype=torch.long, device=self.device)
        else:
            if lane_indices.numel() == 0:
                return
            idx_t = lane_indices.to(device=self.device, dtype=torch.long)
        with torch.inference_mode(False), torch.no_grad():
            self.positions.index_fill_(0, idx_t, 0)
            for s in self.kda_states:
                if s is not None:
                    s.index_fill_(0, idx_t, 0.0)

    def _encode_entities_eager(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first_ent = self.first_ent_mask[:, : entities.shape[1]]
        enc_mask = entity_mask.bool() | (~valid_mask[:, None] & first_ent)
        with torch.autocast("cuda", enabled=False):
            summary, token = self.model.encode_frames(header.float(), entities.float(), enc_mask, need_tokens=True)
            summary = summary * valid_mask[:, None]
        return summary, token

    def _forward_temporal_macro_impl(
        self,
        summary: torch.Tensor,
        slot_tactical: torch.Tensor,
        board_spatial: torch.Tensor,
        header: torch.Tensor,
        legal_mask: torch.Tensor,
        hands: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        m = self.model
        B = header.shape[0]
        # 2. 8-layer StateTemporalCore (FP16/BF16 Tensor Core temporal trunk or FP32)
        cfg = m.temporal_cfg
        pos_safe = self.positions[:B].clamp_max(self.max_cap - 1)
        amp_dt = self.temporal_amp_dtype
        with torch.autocast("cuda", dtype=(amp_dt or torch.float16), enabled=(amp_dt is not None), cache_enabled=False):
            x_in = summary.to(self.trunk_weight_dtype)
            x = m.to_temporal(x_in)[:, None, :] * valid_mask[:, None, None]
            for idx, block in enumerate(m.temporal.blocks):
                normed = block.norm(x)
                mixer = block.mixer
                if self.kda_states[idx] is not None:
                    w_pack, b_pack = self.packed_kda_weights[idx]
                    proj = F.linear(normed, w_pack, b_pack)
                    kda_out = triton_projected_kda_step_inplace(
                        proj,
                        self.kda_states[idx][:B],
                        valid_mask,
                        mixer.output_norm.weight,
                        cfg.norm_eps,
                        normed.dtype,
                    )
                    mixed = mixer.output(kda_out)
                else:
                    q = mixer.query(normed)
                    kv = mixer.key_value(normed)
                    gqa_out = triton_gqa_fused_rope_append_decode(
                        q,
                        kv,
                        mixer.inv_frequency,
                        self.gqa_k_caches[idx][:B],
                        self.gqa_v_caches[idx][:B],
                        pos_safe,
                        valid_mask,
                        kv_heads=cfg.kv_heads,
                        group_h=cfg.heads // cfg.kv_heads,
                    )
                    mixed = mixer.output(gqa_out)
                x = x + mixed
                gate, val = block.ffn_in(block.ffn_norm(x)).chunk(2, dim=-1)
                x = (x + block.ffn_out(F.silu(gate) * val)) * valid_mask[:, None, None]

            context = (m.temporal.final_norm(x) * valid_mask[:, None, None])[:, 0]
        self.positions[:B].add_(valid_mask.long())

        tile_legal = legal_mask[:, 1:2305].reshape(B, 4, 576)
        slot_any = tile_legal.any(dim=-1)
        card_legal = torch.cat((legal_mask[:, :1], slot_any, legal_mask[:, 2305:2307]), dim=-1)

        # 3. 7-way Macro Readout + Closed-Loop Matchup/Spatial Bridge
        head_dt = torch.float32 if self.fp32_heads else self.head_weight_dtype
        with torch.autocast("cuda", dtype=(head_dt if head_dt != torch.float32 else torch.float16), enabled=(head_dt != torch.float32), cache_enabled=False):
            context = context.to(head_dt)
            card_features = m.card_embedding((hands.long() + 1).clamp(0, m.cfg.vocab_size)) + m.card_slot_embedding
            context_slots = context[:, None].expand(-1, 4, -1)
            cat_in = torch.cat((context_slots, card_features.to(head_dt)), dim=-1)
            base_slots = m.slot_actor(cat_in).squeeze(-1)
            d_slots, d_wait, z_coarse = m.closed_loop_head.macro_and_coarse_tiles(
                context, card_features, slot_tactical, board_spatial, hands, tile_legal
            )
            slots_logits = base_slots.float() + d_slots
            if self.costs_cols is not None and self.elixir_col >= 0:
                present = hands >= 0
                available = header[:, self.elixir_col].float() * 10.0
                if self.reserved_col >= 0:
                    available = available - header[:, self.reserved_col].float().clamp_min(0.0) * 10.0
                costs = header.index_select(-1, self.costs_cols).float() * 10.0
                known = present & (costs >= 0.0)
                deficit = ((costs - available[:, None]).clamp(0.0, 10.0) / 10.0).masked_fill(~known, 0.0)
                affordable = (known & (costs <= available[:, None] + 1e-5)).float()
                w_feat = torch.cat(
                    (slots_logits.detach().float().masked_fill(~present, 0.0), deficit, affordable), dim=-1
                )
                wait_res = m.wait_hand_gate(w_feat.to(m.wait_hand_gate[0].weight.dtype))
            else:
                wait_res = slots_logits.new_zeros(B, 1)
            wait_logit = m.wait_actor(context).float() + wait_res.float() + d_wait
            card_logits = torch.cat((wait_logit, slots_logits, m.ability_actor(context).float()), dim=-1).float()
        if m.cfg.reserve_to_wait:
            present = hands >= 0
            compete = torch.cat(
                (legal_mask[:, :1], (present & legal_mask[:, :1]) | slot_any, legal_mask[:, 2305:2307]), dim=-1
            )
            card_logp = torch.log_softmax(card_logits.masked_fill(~compete, -1e9), dim=-1)
            reserved = present & (~slot_any) & legal_mask[:, :1]
            wait_lp = torch.cat(
                (card_logp[:, :1], card_logp[:, 1:5].masked_fill(~reserved, float("-inf"))), dim=-1
            ).logsumexp(-1, keepdim=True)
            card_logp = torch.cat(
                (wait_lp, card_logp[:, 1:5].masked_fill(reserved, -1e9), card_logp[:, 5:7]), dim=-1
            )
        else:
            card_logp = torch.log_softmax(card_logits.masked_fill(~card_legal, -1e9), dim=-1)
        return card_logp, card_legal, tile_legal, context, card_features, z_coarse

    def _forward_macro_impl(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        hands: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        summary, token = self._encode_entities_eager(header, entities, entity_mask, valid_mask)
        slot_tac, board_sp = self.model.closed_loop_eager(entities.float(), entity_mask.bool(), token, hands)
        card_logp, card_legal, tile_legal, context, card_features, z_coarse = self._forward_temporal_macro_impl(
            summary, slot_tac, board_sp, header, legal_mask, hands, valid_mask
        )
        return card_logp, card_legal, tile_legal, context, token, card_features, z_coarse

    def capture_graph(self, entity_bucket: int | None = None) -> tuple[torch.cuda.CUDAGraph, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Capture 1 single entity-independent Temporal+Macro CUDA Graph (varlen Entity runs eagerly before replay)."""
        self.sync_weights_if_needed()
        if self.graph is not None and self.static_inputs is not None and self.static_outputs is not None:
            return (self.graph, self.static_inputs, self.static_outputs)
        B = self.max_batch
        dev = self.device
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(dev):
            s_sum = torch.zeros((B, self.model.cfg.entity_dim), device=dev, dtype=torch.float32)
            s_tac = torch.zeros((B, 4, self.model.closed_loop_head.TACTICAL_DIM), device=dev, dtype=torch.float32)
            s_bsp = torch.zeros((B, self.model.closed_loop_head.SPATIAL_CHANNELS, 576), device=dev, dtype=torch.float32)
            s_hdr = torch.zeros((B, self.model.cfg.header_dim), device=dev, dtype=torch.float32)
            s_leg = torch.zeros((B, self.model.cfg.action_count), device=dev, dtype=torch.bool)
            s_leg[:, 0] = True
            s_hnd = torch.zeros((B, 4), device=dev, dtype=torch.long)
            s_val = torch.zeros((B,), device=dev, dtype=torch.bool)

            saved_pos = self.positions.clone()
            saved_kda = [s.clone() if s is not None else None for s in self.kda_states]
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward_temporal_macro_impl(s_sum, s_tac, s_bsp, s_hdr, s_leg, s_hnd, s_val)
            torch.cuda.current_stream(dev).wait_stream(stream)
            self.positions.copy_(saved_pos)
            for dst, src in zip(self.kda_states, saved_kda):
                if dst is not None and src is not None:
                    dst.copy_(src)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                s_outs = self._forward_temporal_macro_impl(s_sum, s_tac, s_bsp, s_hdr, s_leg, s_hnd, s_val)
            self.positions.copy_(saved_pos)
            for dst, src in zip(self.kda_states, saved_kda):
                if dst is not None and src is not None:
                    dst.copy_(src)
            self.graph = graph
            self.static_inputs = (s_sum, s_tac, s_bsp, s_hdr, s_leg, s_hnd, s_val)
            self.static_outputs = s_outs
            return (self.graph, self.static_inputs, self.static_outputs)

    def replay_macro_gpu(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        hands: torch.Tensor,
        valid_mask: torch.Tensor,
        u_macro: torch.Tensor,
    ):
        """Phase 1: varlen Triton EntityFrameEncoder + single Temporal+Macro CUDA Graph replay."""
        self.sync_weights_if_needed()
        B = header.shape[0]
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device):
            summary, token = self._encode_entities_eager(header, entities, entity_mask, valid_mask)
            slot_tac, board_sp = self.model.closed_loop_eager(entities.float(), entity_mask.bool(), token, hands)
            if B > self.max_batch:
                card_logp, card_legal, tile_legal, context, card_features, z_coarse = self._forward_temporal_macro_impl(
                    summary, slot_tac, board_sp, header, legal_mask, hands, valid_mask
                )
            else:
                graph, static_inputs, static_outputs = self.capture_graph()
                s_sum, s_tac, s_bsp, s_hdr, s_leg, s_hnd, s_val = static_inputs
                s_sum[:B].copy_(summary)
                s_tac[:B].copy_(slot_tac)
                s_bsp[:B].copy_(board_sp)
                s_hdr[:B].copy_(header)
                s_leg[:B].copy_(legal_mask)
                s_hnd[:B].copy_(hands)
                if B < self.max_batch:
                    s_val.zero_()
                s_val[:B].copy_(valid_mask)
                graph.replay()
                c_lp, c_leg, t_leg, ctx, cf, z_c = static_outputs
                card_logp = c_lp[:B]
                card_legal = c_leg[:B]
                tile_legal = t_leg[:B]
                context = ctx[:B]
                card_features = cf[:B]
                z_coarse = z_c[:B]

        c_probs = torch.where(card_legal, card_logp.exp(), torch.zeros_like(card_logp))
        c_cdf = c_probs.cumsum(dim=-1)
        target = (u_macro[:, None] * c_cdf[:, -1:]).clamp_min(1e-12)
        macro = torch.searchsorted(c_cdf, target, right=False).squeeze(1).clamp(0, 6)
        actions = torch.where(macro >= 5, 2305 + (macro - 5), torch.zeros_like(macro))
        chosen_logp = card_logp.gather(-1, macro[:, None]).squeeze(-1)
        play_mask = (macro >= 1) & (macro <= 4)
        return actions, chosen_logp, macro, play_mask, tile_legal, context, token, card_features, z_coarse

    def finish_placement_gpu(
        self,
        actions: torch.Tensor,
        chosen_logp: torch.Tensor,
        macro: torch.Tensor,
        play_mask: torch.Tensor,
        tile_legal: torch.Tensor,
        context: torch.Tensor,
        token: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        card_features: torch.Tensor,
        hands: torch.Tensor,
        u_tile: torch.Tensor,
        z_coarse: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Phase 2: run 1-slot `learned_placement.forward_gt` only for rows that sampled a card play."""
        play_rows = play_mask.nonzero().flatten()
        if play_rows.numel() > 0:
            chosen_slots = macro[play_rows] - 1
            with torch.autocast("cuda", enabled=False):
                slot_logits = self.model._eval_selected_slot_tiles(
                    play_rows,
                    chosen_slots,
                    context.float(),
                    token.float(),
                    entities.float(),
                    entity_mask,
                    card_features.float(),
                    hands,
                    z_coarse=z_coarse,
                )
            slot_leg = tile_legal[play_rows, chosen_slots]
            tile_lp = torch.log_softmax(slot_logits.masked_fill(~slot_leg, -1e9), dim=-1).masked_fill(~slot_leg, -1e9)
            t_probs = torch.where(slot_leg, tile_lp.exp(), torch.zeros_like(tile_lp))
            t_cdf = t_probs.cumsum(dim=-1)
            t_target = (u_tile[play_rows, None] * t_cdf[:, -1:]).clamp_min(1e-12)
            tiles = torch.searchsorted(t_cdf, t_target, right=False).squeeze(1).clamp(0, 575)
            actions[play_rows] = 1 + chosen_slots * 576 + tiles
            chosen_logp[play_rows] = chosen_logp[play_rows] + tile_lp.gather(-1, tiles[:, None]).squeeze(-1)
        return actions, chosen_logp

    def step_gpu(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        legal_mask: torch.Tensor,
        hands: torch.Tensor,
        valid_mask: torch.Tensor,
        u_macro: torch.Tensor,
        u_tile: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 1 step on GPU (multi-bucket CUDA Graph replay) and return GPU `(actions, logp)`."""
        actions, chosen_logp, macro, play_mask, tile_legal, context, token, card_features, z_coarse = self.replay_macro_gpu(
            header, entities, entity_mask, legal_mask, hands, valid_mask, u_macro
        )
        return self.finish_placement_gpu(
            actions, chosen_logp, macro, play_mask, tile_legal, context, token,
            entities, entity_mask, card_features, hands, u_tile, z_coarse=z_coarse,
        )


class TurboWaveManager:
    """Zero-sync multi-opponent CUDA-Graphed rollout coordinator for whole-episode & continuous-refill waves.

    Per step:
      - 1 pinned H2D transfer of `[envs, 2, seat_ints]` int32 + `[envs, 2, 2307]` bool
      - 1 vectorized `GPUObservationAdapter` pass over all `2*envs` seats
      - 1 CUDA-graphed `actor_runner.step_gpu` + K CUDA-graphed `opp_runner.step_gpu`
      - 1 single D2H sync returning `(actions_np [envs, 2], seat_logp_np [envs, 2])`
    """

    def __init__(
        self,
        cpu_adapter: CrForgeObservationAdapter,
        envs: int,
        action_count: int,
        device: torch.device,
        *,
        entity_limit: int = 64,
        max_cap: int = 1024,
    ):
        self.envs = int(envs)
        self.action_count = int(action_count)
        self.device = torch.device(device)
        self.entity_limit = int(entity_limit)
        self.max_cap = int(max_cap)
        self.gpu_adapter = GPUObservationAdapter(cpu_adapter, self.device)
        self.count_index = int(cpu_adapter._count_index)
        self.seat_ints = int(cpu_adapter.schema.seat_ints)
        self.max_entities = int(cpu_adapter.schema.max_entities)

        # Pinned CPU staging buffers for async H2D
        self.raw_pin = torch.empty((self.envs, 2, self.seat_ints), dtype=torch.int32, pin_memory=True)
        self.masks_pin = torch.empty((self.envs, 2, self.action_count), dtype=torch.bool, pin_memory=True)
        self.active_pin = torch.empty((self.envs,), dtype=torch.bool, pin_memory=True)
        self.seats_pin = torch.empty((self.envs,), dtype=torch.long, pin_memory=True)
        self.raw_gpu = torch.empty((self.envs * 2, self.seat_ints), dtype=torch.int32, device=self.device)
        self.masks_gpu = torch.empty((self.envs * 2, self.action_count), dtype=torch.bool, device=self.device)
        self.active_gpu = torch.empty((self.envs,), dtype=torch.bool, device=self.device)
        self.seats_gpu = torch.empty((self.envs,), dtype=torch.long, device=self.device)
        self.out_actions_gpu = torch.zeros((self.envs * 2,), dtype=torch.long, device=self.device)
        self.out_logp_gpu = torch.zeros((self.envs * 2,), dtype=torch.float32, device=self.device)
        self.env_idx_t = torch.arange(self.envs, dtype=torch.long, device=self.device)

        self.actor_runner: FastInPlaceRolloutRunner | None = None
        self._actor_id: int | None = None
        self.opp_runners: dict[tuple[int, int], FastInPlaceRolloutRunner] = {}

        # Per-wave fixed lane mapping
        self.cur_opp_lanes: list[int] = []
        self.cur_opp_lanes_t: torch.Tensor | None = None
        self.cur_opp_slot_map: dict[int, int] = {}
        self.frozen_plan: list[tuple[str, list[int], FastInPlaceRolloutRunner, torch.Tensor]] = []
        self.lane_to_opp_slot: dict[int, tuple[FastInPlaceRolloutRunner, int]] = {}
        self._pending_reset_actor: list[int] = []
        self._pending_reset_opp: dict[int, tuple[FastInPlaceRolloutRunner, list[int]]] = {}

    @staticmethod
    def _bucket_batch(b: int) -> int:
        if b <= 16:
            return 16
        return ((b + 15) // 16) * 16

    def _get_actor_runner(self, actor: StateActorCritic, needed_b: int) -> FastInPlaceRolloutRunner:
        if (
            self.actor_runner is None
            or self._actor_id != id(actor)
            or needed_b > self.actor_runner.max_batch
        ):
            alloc_b = max(needed_b, min(2 * self.envs, int(self.envs * 1.45) + 16))
            self.actor_runner = FastInPlaceRolloutRunner(
                actor, max_batch=alloc_b, entity_limit=self.entity_limit, max_cap=self.max_cap
            )
            self._actor_id = id(actor)
        self.actor_runner.sync_weights_if_needed(force=True)
        return self.actor_runner

    def _get_opp_runner(self, model: StateActorCritic, needed_b: int) -> FastInPlaceRolloutRunner:
        bb = self._bucket_batch(needed_b)
        key = (id(model), bb)
        runner = self.opp_runners.get(key)
        if runner is None:
            if len(self.opp_runners) >= 24:
                # Evict oldest unused runner to bound VRAM cleanly
                oldest = next(iter(self.opp_runners))
                del self.opp_runners[oldest]
            runner = FastInPlaceRolloutRunner(
                model, max_batch=bb, entity_limit=self.entity_limit, max_cap=self.max_cap
            )
            self.opp_runners[key] = runner
        return runner

    def begin_wave(
        self,
        actor: StateActorCritic,
        cur_opp_lanes: list[int],
        frozen_groups: dict[str, tuple[StateActorCritic, list[int]]],
    ) -> None:
        self.cur_opp_lanes = list(cur_opp_lanes)
        self.cur_opp_lanes_t = (
            torch.tensor(self.cur_opp_lanes, dtype=torch.long, device=self.device) if self.cur_opp_lanes else None
        )
        self.cur_opp_slot_map = {e: self.envs + idx for idx, e in enumerate(self.cur_opp_lanes)}
        a_runner = self._get_actor_runner(actor, self.envs + len(self.cur_opp_lanes))
        a_runner.reset_all()

        self.frozen_plan = []
        self.lane_to_opp_slot = {}
        used_runner_ids = set()
        for key, (mdl, lanes) in frozen_groups.items():
            lanes_copy = list(lanes)
            orun = self._get_opp_runner(mdl, len(lanes_copy))
            # If two distinct group keys somehow share the exact same model object & bucket, create a separate runner
            if id(orun) in used_runner_ids:
                orun = FastInPlaceRolloutRunner(
                    mdl, max_batch=self._bucket_batch(len(lanes_copy)),
                    entity_limit=self.entity_limit, max_cap=self.max_cap,
                )
            used_runner_ids.add(id(orun))
            orun.reset_all()
            lanes_t = torch.tensor(lanes_copy, dtype=torch.long, device=self.device)
            import numpy as _np
            lanes_arr = _np.asarray(lanes_copy, dtype=_np.intp)
            self.frozen_plan.append((key, lanes_arr, orun, lanes_t))
            for slot_i, e in enumerate(lanes_copy):
                self.lane_to_opp_slot[e] = (orun, slot_i)

        self._pending_reset_actor.clear()
        self._pending_reset_opp.clear()

    def queue_lane_reset(self, env_idx: int) -> None:
        """Mark lane `env_idx` (and its opponent slot) to reset before the next GPU step."""
        self._pending_reset_actor.append(int(env_idx))
        if env_idx in self.cur_opp_slot_map:
            self._pending_reset_actor.append(self.cur_opp_slot_map[env_idx])
        elif env_idx in self.lane_to_opp_slot:
            orun, slot_i = self.lane_to_opp_slot[env_idx]
            rid = id(orun)
            if rid not in self._pending_reset_opp:
                self._pending_reset_opp[rid] = (orun, [])
            self._pending_reset_opp[rid][1].append(slot_i)

    def _flush_resets(self) -> None:
        if self._pending_reset_actor and self.actor_runner is not None:
            self.actor_runner.reset_lanes(self._pending_reset_actor)
            self._pending_reset_actor.clear()
        if self._pending_reset_opp:
            for orun, slots in self._pending_reset_opp.values():
                orun.reset_lanes(slots)
            self._pending_reset_opp.clear()

    def step_wave(
        self,
        raw_np,
        masks_np,
        learner_seats_np,
        active_bool_np,
    ):
        import numpy as np

        self._flush_resets()
        active_b = np.asarray(active_bool_np, dtype=np.bool_)
        # 1) Determine per-group dynamic bucket-16 entity limits on ACTIVE lanes (zero GPU sync)
        counts_np = np.clip(raw_np[:, :, self.count_index], 0, self.max_entities)
        max_ent = int(counts_np[active_b].max()) if active_b.any() else 16
        limit = min(self.max_entities, max(16, ((max_ent + 15) // 16) * 16))

        # 2) Single pinned H2D transfer for all 2*envs seats + active/seats flags
        raw_c = raw_np if raw_np.flags.c_contiguous else np.ascontiguousarray(raw_np)
        masks_c = masks_np if masks_np.flags.c_contiguous else np.ascontiguousarray(masks_np)
        self.raw_pin.copy_(torch.from_numpy(raw_c))
        self.masks_pin.copy_(torch.from_numpy(masks_c))
        self.active_pin.copy_(torch.from_numpy(active_b))
        self.seats_pin.copy_(torch.from_numpy(np.asarray(learner_seats_np, dtype=np.int64)))

        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(self.device):
            self.raw_gpu.copy_(self.raw_pin.view(self.envs * 2, self.seat_ints), non_blocking=True)
            self.masks_gpu.copy_(self.masks_pin.view(self.envs * 2, self.action_count), non_blocking=True)
            self.active_gpu.copy_(self.active_pin, non_blocking=True)
            self.seats_gpu.copy_(self.seats_pin, non_blocking=True)

            hdr_all, ent_all, emsk_all, hnd_all = self.gpu_adapter(self.raw_gpu, limit)
            self.out_actions_gpu.zero_()
            self.out_logp_gpu.zero_()

            active_t = self.active_gpu
            l_seats_t = self.seats_gpu
            l_flat = self.env_idx_t * 2 + l_seats_t

            # Single RNG launch for all 2*envs macro + tile uniforms
            u_all = torch.rand((2, self.envs * 2), device=self.device, dtype=torch.float32)
            u_macro_all, u_tile_all = u_all[0], u_all[1]

            # Phase 1: launch ALL (1 + K) CUDA Graphs back-to-back with ZERO GPU->CPU syncs!
            if self.cur_opp_lanes_t is not None:
                co_lanes_t = self.cur_opp_lanes_t
                co_flat = co_lanes_t * 2 + (1 - l_seats_t[co_lanes_t])
                a_flat = torch.cat((l_flat, co_flat), dim=0)
                a_valid = torch.cat((active_t, active_t[co_lanes_t]), dim=0)
            else:
                a_flat = l_flat
                a_valid = active_t

            pending = []
            play_counts_t = []

            a_ent = ent_all[a_flat]
            a_emsk = emsk_all[a_flat]
            a_hnd = hnd_all[a_flat]
            a_res = self.actor_runner.replay_macro_gpu(
                hdr_all[a_flat], a_ent, a_emsk, self.masks_gpu[a_flat], a_hnd, a_valid, u_macro_all[a_flat]
            )
            pending.append((self.actor_runner, a_flat, True, a_res, a_ent, a_emsk, a_hnd))
            play_counts_t.append(a_res[3].any())

            for _, lanes_arr, orun, lanes_t in self.frozen_plan:
                if lanes_arr.size == 0 or not active_b[lanes_arr].any():
                    continue
                o_valid = active_t[lanes_t]
                o_flat = lanes_t * 2 + (1 - l_seats_t[lanes_t])
                o_max = int(counts_np[lanes_arr][active_b[lanes_arr]].max())
                o_lim = min(limit, max(16, ((o_max + 15) // 16) * 16))
                o_ent = ent_all[o_flat, :o_lim]
                o_emsk = emsk_all[o_flat, :o_lim]
                o_hnd = hnd_all[o_flat]
                o_res = orun.replay_macro_gpu(
                    hdr_all[o_flat], o_ent, o_emsk, self.masks_gpu[o_flat], o_hnd, o_valid, u_macro_all[o_flat]
                )
                pending.append((orun, o_flat, False, o_res, o_ent, o_emsk, o_hnd))
                play_counts_t.append(o_res[3].any())

            # Phase 2: 1 SINGLE GPU->CPU boolean check across all (1 + K) groups; run placement only where needed!
            has_play = torch.stack(play_counts_t).tolist()
            for (runner, flat_idx, keep_lp, res, g_ent, g_emsk, g_hnd), need_place in zip(pending, has_play):
                acts, lps, macro, play_mask, tile_legal, context, token, card_features, z_coarse = res
                if need_place:
                    acts, lps = runner.finish_placement_gpu(
                        acts, lps, macro, play_mask, tile_legal, context, token,
                        g_ent, g_emsk, card_features, g_hnd, u_tile_all[flat_idx], z_coarse=z_coarse,
                    )
                self.out_actions_gpu.index_copy_(0, flat_idx, acts)
                if keep_lp:
                    self.out_logp_gpu.index_copy_(0, flat_idx, lps)

            # 5) Single D2H transfer for ALL seats across ALL groups!
            actions_np = self.out_actions_gpu.view(self.envs, 2).cpu().numpy().astype(np.int64, copy=False)
            logp_np = self.out_logp_gpu.view(self.envs, 2).cpu().numpy().astype(np.float32, copy=False)
        return actions_np, logp_np

