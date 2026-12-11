"""Versioned, episode-state actor and critic using KDA and full-history grouped attention."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .closed_loop_head import CriticOmniscientMatchupHead
from .critic_multitask import MultiHeadDecomposedValueHead
from .critic_value_head import CriticDualDistributionalHead
from .policy import ActorCritic, HistoryEncoder, ModelConfig, spatial_features
from .rollout_frame_graph import RolloutFrameGraphs
from .state_temporal import GQAState, KDAState, StateTemporalConfig, StateTemporalCore, TemporalState


@dataclass
class PolicyMemory:
    temporal: object
    owner: int
    generation: int


class _RecurrentStateMixin:
    """Shared explicit recurrent memory management and chunked sequence encoding."""

    architecture_version = 3

    def _init_recurrent(self, temporal_cfg: StateTemporalConfig, *, decision_ticks: int, frame_microbatch: int) -> None:
        self.temporal_cfg = temporal_cfg
        self.decision_ticks = int(decision_ticks)
        self.frame_microbatch = int(frame_microbatch)
        self.memory_generation = 0
        self.rollout_graphs = None
        self.compact_training_frames = os.environ.get("CRRL_COMPACT_TRAINING_FRAMES") == "1"

    def checkpoint_config(self):
        definition = {
            "model_architecture_version": self.architecture_version,
            "config": asdict(self.cfg),
            "temporal_config": asdict(self.temporal_cfg),
            "decision_ticks": self.decision_ticks,
        }
        if hasattr(self, "learned_placement"):
            definition["learned_placement_definition"] = self.learned_placement.get_extra_state()
        return definition

    def initial_state(self, batch_size=1, device=None, dtype=None):
        reference = self.to_temporal.weight
        device = torch.device(device or reference.device)
        if dtype is None:
            dtype = (
                torch.get_autocast_dtype(device.type)
                if torch.is_autocast_enabled(device.type)
                else reference.dtype
            )
        temporal = self.temporal.init_state(batch_size, device, dtype)
        return PolicyMemory(temporal, id(self), self.memory_generation)

    def detach_state(self, state):
        if state is None:
            return None
        self._check_memory(state)
        temporal = state.temporal.detach()
        return PolicyMemory(temporal, id(self), self.memory_generation)

    def mark_weights_updated(self):
        """Call after every optimizer update or weight reload; old caches expire."""
        self.memory_generation += 1
        if hasattr(self, "temporal") and hasattr(self.temporal, "invalidate_caches"):
            self.temporal.invalidate_caches()

    def _check_memory(self, state):
        if state.owner != id(self) or state.generation != self.memory_generation:
            raise ValueError("Memory belongs to a different policy or stale weight version")

    def forward(self, *args, **kwargs):
        raise RuntimeError("Architecture-v3 requires forward_state()/step() with explicit episode memory")

    def _activation_forward(self, function, *args, **kwargs):
        if torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False):
            params = function.parameters() if hasattr(function, "parameters") else ()
            if self.training or any(p.requires_grad for p in params):
                return activation_checkpoint(function, *args, use_reentrant=False, **kwargs)
        return function(*args, **kwargs)

    def _encode_state_sequence(self, header, entities, entity_mask, *, state=None, time_mask=None,
                               need_tokens=True):
        single = header.ndim == 2
        if single:
            header = header[None]
            entities = entities[None]
            entity_mask = entity_mask[None]
            time_mask = None if time_mask is None else time_mask[None]
        if header.ndim != 3 or entities.ndim != 4:
            raise ValueError("Expected chronological [T,...] or [B,T,...] frames")
        batch, steps, count, features = entities.shape
        if state is None:
            state = self.initial_state(batch, entities.device)
        self._check_memory(state)
        flat_h = header.reshape(batch * steps, -1)
        flat_e = entities.reshape(batch * steps, count, features)
        flat_m = entity_mask.reshape(batch * steps, count)
        real_frames = None if time_mask is None else time_mask.reshape(-1).bool()
        encoder_mask = flat_m
        frame_rows = None
        if self.compact_training_frames and real_frames is not None and steps > 1:
            valid_rows = real_frames.nonzero().flatten()
            if 0 < len(valid_rows) < len(flat_h):
                frame_rows = valid_rows
        if real_frames is not None and frame_rows is None:
            # Eval attention may emit NaN for a completely masked row. Give
            # only synthetic padding a dummy entity, then zero its outputs.
            # NaN * 0 would otherwise poison a real prefix in the KV cache.
            first_entity = torch.arange(count, device=flat_m.device) == 0
            encoder_mask = flat_m.bool() | (~real_frames[:, None] & first_entity[None])
        summaries, tokens = [], []
        encoded_rows = len(flat_h) if frame_rows is None else len(frame_rows)
        for start in range(0, encoded_rows, self.frame_microbatch):
            rows = slice(start, start + self.frame_microbatch)
            if frame_rows is not None:
                rows = frame_rows[rows]
            if (self.rollout_graphs is not None and steps == 1 and flat_h.is_cuda
                    and not self.training and not torch.is_grad_enabled()):
                summary, token = self.rollout_graphs.encode(self, flat_h[rows], flat_e[rows], encoder_mask[rows])
            elif need_tokens:
                summary, token = self._activation_forward(self.encode_frames,
                    flat_h[rows], flat_e[rows], encoder_mask[rows])
            else:
                def _enc_notok(h_, e_, m_):
                    return self.encode_frames(h_, e_, m_, need_tokens=False)[0]
                summary = self._activation_forward(_enc_notok, flat_h[rows], flat_e[rows], encoder_mask[rows])
                token = None
            if real_frames is not None and frame_rows is None:
                padding = ~real_frames[start : start + self.frame_microbatch]
                summary = summary.masked_fill(padding[:, None], 0)
                if need_tokens:
                    token = token.masked_fill(padding[:, None, None], 0)
            summaries.append(summary)
            if need_tokens:
                tokens.append(token)
        summary = summaries[0] if len(summaries) == 1 else torch.cat(summaries)
        token = (tokens[0] if len(tokens) == 1 else torch.cat(tokens)) if need_tokens else None
        if frame_rows is not None:
            summary = summary.new_zeros((len(flat_h), summary.shape[-1])).index_copy(0, frame_rows, summary)
            if need_tokens:
                token = token.new_zeros((len(flat_h), *token.shape[1:])).index_copy(0, frame_rows, token)
        summary = summary.reshape(batch, steps, -1)
        self.temporal.gradient_checkpointing = bool(getattr(self, "gradient_checkpointing", False))
        self.temporal.checkpoint_kda_chunks = getattr(self, "temporal_checkpoint_mode", "nested") == "nested"
        if getattr(self, "ppo_actor_temporal_fp16", False) and summary.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                temporal, next_temporal = self.temporal.prefill(
                    self.to_temporal(summary), state=state.temporal, time_mask=time_mask
                )
            temporal = temporal.float()
        else:
            temporal, next_temporal = self.temporal.prefill(
                self.to_temporal(summary), state=state.temporal, time_mask=time_mask
            )
        context = temporal.reshape(batch * steps, -1)
        memory = PolicyMemory(next_temporal, id(self), self.memory_generation)
        return context, token, flat_e, flat_m, memory, batch, steps, single, real_frames


class StateActorCritic(_RecurrentStateMixin, ActorCritic):
    """Reuse the entity/placement representation with a new causal temporal core.

    An explicit state belongs to exactly one frozen weight version and stream
    batch. All real frames, including forced WAITs, must advance this state.
    """

    architecture_version = 3

    def __init__(self, cfg: ModelConfig, temporal_cfg: StateTemporalConfig, *,
                 decision_ticks=8, frame_microbatch=8):
        if decision_ticks < 1 or frame_microbatch < 1:
            raise ValueError("Positive decision interval and frame batch required")
        # Both the isolated BC source tree and current production tree are
        # supported; only the latter has tactical-prior config fields.
        if hasattr(cfg,"without_holding_prior"):
            cfg = cfg.without_holding_prior()
        cfg = replace(cfg, temporal_dim=temporal_cfg.width,
                      temporal_heads=temporal_cfg.heads,
                      temporal_layers=len(temporal_cfg.pattern))
        super().__init__(cfg, temporal_factory=lambda: StateTemporalCore(temporal_cfg))
        self._init_recurrent(temporal_cfg, decision_ticks=decision_ticks, frame_microbatch=frame_microbatch)
        self.sparse_placement = os.environ.get("CRRL_SPARSE_PLACEMENT") == "1"
        if os.environ.get("CRRL_ROLLOUT_FRAME_GRAPHS") == "1":
            self.rollout_graphs = RolloutFrameGraphs()

    def forward_state(self, header, entities, entity_mask, legal_action_mask=None, **kwargs):
        # PPO compares streaming and whole-episode forwards. Volta FP16 kernels
        # round these differently as batch/time shapes change; keep the learner
        # distribution consistent without changing critic or opponent precision.
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._forward_state(header, entities, entity_mask, legal_action_mask, **kwargs)
        return self._forward_state(header, entities, entity_mask, legal_action_mask, **kwargs)

    def _forward_state(self, header, entities, entity_mask, legal_action_mask=None, *,
                      state=None, hand_card_ids=None, deck_card_ids=None,
                      enemy_seen_card_ids=None, time_mask=None, compute_value=True,
                      placement_mask=None, placement_slots=None,
                      allow_selective_placement=False):
        context, token, flat_e, flat_m, memory, batch, steps, single, real_frames = (
            self._encode_state_sequence(
                header, entities, entity_mask, state=state, time_mask=time_mask
            )
        )
        if single:
            legal_action_mask = None if legal_action_mask is None else legal_action_mask[None]
            hand_card_ids = None if hand_card_ids is None else hand_card_ids[None]
            placement_mask = None if placement_mask is None else placement_mask[None]
            placement_slots = None if placement_slots is None else placement_slots[None]
        if hand_card_ids is None:
            hand_card_ids = torch.full((batch, steps, 4), -1, dtype=torch.long,
                                       device=header.device)
        hands = hand_card_ids.reshape(batch * steps, 4)
        legal = (torch.ones(batch*steps,self.cfg.action_count,dtype=torch.bool,device=header.device)
                 if legal_action_mask is None else legal_action_mask.reshape(batch*steps,-1).bool())
        tile_leg_all = legal[:, 1:2305].reshape(batch * steps, 4, 576)
        card_features = self.card_embedding((hands.long()+1).clamp(0,self.cfg.vocab_size))
        card_features = card_features + self.card_slot_embedding
        context_slots = context[:, None].expand(-1,4,-1)
        base_slots = self.slot_actor(torch.cat((context_slots,card_features),-1)).squeeze(-1)
        slot_tac, board_sp = self.closed_loop_eager(flat_e, flat_m, token, hands, real_frames=real_frames)
        d_slots, d_wait, z_coarse = self._activation_forward(
            self.closed_loop_head.macro_and_coarse_tiles,
            context, card_features, slot_tac, board_sp, hands, tile_leg_all,
        )
        if real_frames is not None:
            rf = real_frames.bool()
            d_slots = d_slots.masked_fill(~rf[:, None], 0.0)
            d_wait = d_wait.masked_fill(~rf[:, None], 0.0)
            z_coarse = z_coarse.masked_fill(~rf[:, None, None], 0.0)
        slots = base_slots.float() + d_slots
        wait = self.wait_actor(context).float() + self.wait_hand_residual(header.reshape(batch*steps, -1), slots, hands).float() + d_wait
        cards = torch.cat((wait,slots,self.ability_actor(context).float()),-1)
        # A WAIT/ability BC target has no placement loss. Computing its 2304
        # conditional locations wastes most of continuous-trajectory training.
        # The card mass is exactly independent of these normalized tile logits.
        if placement_mask is not None and not self.training and not allow_selective_placement:
            raise ValueError("Selective placement is a supervised-training optimization only")
        if placement_slots is not None and ((not self.training and not allow_selective_placement) or placement_mask is None or not hasattr(self, 'learned_placement')):
            raise ValueError('GT placement slots require learned-placement supervised training')
        if (
            placement_mask is None
            and placement_slots is None
            and len(context) <= self.frame_microbatch
            and context.is_cuda
            and torch.cuda.is_current_stream_capturing()
        ):
            if hasattr(self, "learned_placement"):
                tiles = self._activation_forward(
                    self.learned_placement,
                    context,
                    token,
                    flat_m,
                    card_features,
                    entity_xy=flat_e[:, :, 4:6],
                    card_ids=hands,
                ).float()
            else:
                tiles = self._activation_forward(
                    self.placement_logits, context, token, flat_m, card_features
                ).float()
        else:
            legal_slots = None
            if placement_mask is not None:
                selected = placement_mask.reshape(-1).bool().nonzero().flatten()
                if hasattr(self, "learned_placement") and real_frames is not None:
                    selected = selected[real_frames[selected]]
            elif legal_action_mask is not None:
                # Forced-WAIT / ability-only rows mask out all 2304 tile logits in
                # _joint_log_probs(), so skipping placement preserves exact logits and grads.
                tile_legal = legal[:, 1:2305]
                if self.sparse_placement and hasattr(self, "learned_placement"):
                    legal_slots = tile_legal.reshape(len(legal), 4, 576).any(-1)
                    has_tile = legal_slots.any(-1)
                else:
                    has_tile = tile_legal.any(-1)
                if real_frames is not None:
                    has_tile = has_tile & real_frames
                selected = has_tile.nonzero().flatten()
            else:
                selected = torch.arange(len(context), device=context.device)
                if hasattr(self, "learned_placement") and real_frames is not None:
                    selected = selected[real_frames[selected]]
            tiles = context.new_zeros(len(context),4,576,dtype=torch.float32)
            for start in range(0, len(selected), self.frame_microbatch):
                rows = selected[start:start+self.frame_microbatch]
                if placement_slots is not None:
                    chosen_slots = placement_slots.reshape(-1)[rows].long()
                    logits = self.learned_placement.forward_gt(context[rows], token[rows], flat_m[rows],
                        card_features[rows], chosen_slots, entity_xy=flat_e[rows, :, 4:6], card_ids=hands[rows])
                    partial = logits.new_zeros(len(rows), 4, 576).scatter(1,
                        chosen_slots[:, None, None].expand(-1, 1, 576), logits[:, None])
                    tiles = tiles.index_copy(0, rows, partial)
                    continue
                elif hasattr(self, "learned_placement"):
                    placement_kwargs = {} if legal_slots is None else {"legal_slots": legal_slots[rows]}
                    logits = self._activation_forward(self.learned_placement, context[rows], token[rows], flat_m[rows], card_features[rows],
                        entity_xy=flat_e[rows, :, 4:6], card_ids=hands[rows], **placement_kwargs)
                else:
                    logits = self._activation_forward(self.placement_logits,context[rows],token[rows],flat_m[rows],card_features[rows])
                tiles = tiles.index_copy(0,rows,logits.float())
        tiles = tiles + z_coarse
        logp = self._joint_log_probs(
            cards,
            tiles,
            legal,
            hand_present_mask=(hands >= 0) if self.cfg.reserve_to_wait else None,
            detach_reserved=bool(getattr(self, "detach_reserved_in_wait", False)),
        ).reshape(batch, steps, -1)
        value = (self.critic(context).squeeze(-1).reshape(batch,steps) if compute_value
                 else context.new_zeros(batch,steps))
        return (logp[0],value[0],memory) if single else (logp,value,memory)

    def forward_state_compact(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        *,
        state=None,
        hand_card_ids=None,
        time_mask=None,
        compute_value=False,
        play_mask: torch.Tensor,
        play_slots: torch.Tensor,
    ):
        """Compact exact factorized forward for `play_only_placement` PPO & Ref/Anchor caching.

        Eliminates `[B*T, 4, 576]` and `[B*T, 2307]` allocations and `log_softmax` over ~98.5%
        unplayed slots while returning bit-exact `(card_logp [B, T, 7], card_legal [B, T, 7],
        play_tile_logp [n_play, 576], play_tile_legal [n_play, 576], value [B, T], memory)`.
        """
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._forward_state_compact(
                    header, entities, entity_mask, legal_action_mask,
                    state=state, hand_card_ids=hand_card_ids, time_mask=time_mask,
                    compute_value=compute_value, play_mask=play_mask, play_slots=play_slots,
                )
        return self._forward_state_compact(
            header, entities, entity_mask, legal_action_mask,
            state=state, hand_card_ids=hand_card_ids, time_mask=time_mask,
            compute_value=compute_value, play_mask=play_mask, play_slots=play_slots,
        )

    def _forward_state_compact(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        *,
        state=None,
        hand_card_ids=None,
        time_mask=None,
        compute_value=False,
        play_mask: torch.Tensor,
        play_slots: torch.Tensor,
    ):
        context, token, flat_e, flat_m, memory, batch, steps, single, real_frames = (
            self._encode_state_sequence(
                header, entities, entity_mask, state=state, time_mask=time_mask
            )
        )
        if single:
            legal_action_mask = legal_action_mask[None]
            hand_card_ids = None if hand_card_ids is None else hand_card_ids[None]
            play_mask = play_mask[None]
            play_slots = play_slots[None]
        if hand_card_ids is None:
            hand_card_ids = torch.full((batch, steps, 4), -1, dtype=torch.long, device=header.device)
        hands = hand_card_ids.reshape(batch * steps, 4)
        legal = legal_action_mask.reshape(batch * steps, -1).bool()
        tile_legal = legal[:, 1:2305].reshape(batch * steps, 4, 576)
        card_features = self.card_embedding((hands.long() + 1).clamp(0, self.cfg.vocab_size)) + self.card_slot_embedding
        context_slots = context[:, None].expand(-1, 4, -1)
        base_slots = self.slot_actor(torch.cat((context_slots, card_features), -1)).squeeze(-1)
        slot_tac, board_sp = self.closed_loop_eager(flat_e, flat_m, token, hands, real_frames=real_frames)
        d_slots, d_wait, z_coarse = self._activation_forward(
            self.closed_loop_head.macro_and_coarse_tiles,
            context, card_features, slot_tac, board_sp, hands, tile_legal,
        )
        if real_frames is not None:
            rf = real_frames.bool()
            d_slots = d_slots.masked_fill(~rf[:, None], 0.0)
            d_wait = d_wait.masked_fill(~rf[:, None], 0.0)
            z_coarse = z_coarse.masked_fill(~rf[:, None, None], 0.0)
        slots = base_slots.float() + d_slots
        if torch.is_grad_enabled():
            present_4 = hands >= 0
            self._last_raw_slot_lp = torch.log_softmax(slots.masked_fill(~present_4, -1e9), dim=-1).reshape(batch, steps, 4)
            self._last_hand_present = present_4.reshape(batch, steps, 4)
            self._last_hands = hands.reshape(batch, steps, 4)
        wait = self.wait_actor(context).float() + self.wait_hand_residual(header.reshape(batch * steps, -1), slots, hands).float() + d_wait
        cards = torch.cat((wait, slots, self.ability_actor(context).float()), -1).float()
        slot_any = tile_legal.any(dim=-1)
        card_legal = torch.cat((legal[:, :1], slot_any, legal[:, 2305:2307]), dim=-1)
        if self.cfg.reserve_to_wait:
            present = hands >= 0
            reserved = present & (~slot_any) & legal[:, :1]
            if getattr(self, "detach_reserved_in_wait", False) and torch.is_grad_enabled():
                slots_eff = torch.where(reserved, slots.detach(), slots)
                cards = torch.cat((wait, slots_eff, self.ability_actor(context).float()), -1).float()
            compete = torch.cat((legal[:, :1], (present & legal[:, :1]) | slot_any, legal[:, 2305:2307]), dim=-1)
            card_logp = torch.log_softmax(cards.masked_fill(~compete, -1e9), dim=-1)
            wait_lp = torch.cat(
                (card_logp[:, :1], card_logp[:, 1:5].masked_fill(~reserved, float("-inf"))), dim=-1
            ).logsumexp(-1, keepdim=True)
            card_logp = torch.cat((wait_lp, card_logp[:, 1:5].masked_fill(reserved, -1e9), card_logp[:, 5:7]), dim=-1)
        else:
            card_logp = torch.log_softmax(cards.masked_fill(~card_legal, -1e9), dim=-1)

        pm_flat = play_mask.reshape(-1).bool()
        if real_frames is not None:
            pm_flat = pm_flat & real_frames
        play_rows = pm_flat.nonzero().flatten()
        if play_rows.numel() > 0:
            chosen_slots = play_slots.reshape(-1)[play_rows].long()
            out_logits = []
            with torch.autocast(context.device.type, enabled=False):
                for start in range(0, len(play_rows), self.frame_microbatch):
                    pr = play_rows[start : start + self.frame_microbatch]
                    cs = chosen_slots[start : start + self.frame_microbatch]
                    out_logits.append(
                        self.learned_placement.forward_gt(
                            context[pr].float(), token[pr].float(), flat_m[pr], card_features[pr].float(), cs,
                            entity_xy=flat_e[pr, :, 4:6].float(), card_ids=hands[pr],
                        ).float()
                    )
            play_logits = (out_logits[0] if len(out_logits) == 1 else torch.cat(out_logits, dim=0)) + z_coarse[play_rows, chosen_slots]
            play_tile_legal = tile_legal[play_rows, chosen_slots]
            play_tile_logp = torch.log_softmax(
                play_logits.masked_fill(~play_tile_legal, -1e9), dim=-1
            ).masked_fill(~play_tile_legal, -1e9)
        else:
            play_tile_legal = legal.new_zeros((0, 576), dtype=torch.bool)
            play_tile_logp = cards.new_zeros((0, 576), dtype=torch.float32)

        value = (
            self.critic(context).squeeze(-1).reshape(batch, steps)
            if compute_value
            else context.new_zeros(batch, steps)
        )
        return (
            card_logp.reshape(batch, steps, 7),
            card_legal.reshape(batch, steps, 7),
            play_tile_logp,
            play_tile_legal,
            value,
            memory,
        )

    def step(self, header, entities, entity_mask, legal_action_mask=None, *, state=None,
             hand_card_ids=None, compute_value=False):
        output,value,state = self.forward_state(header[:,None],entities[:,None],
            entity_mask[:,None],None if legal_action_mask is None else legal_action_mask[:,None],
            state=state,hand_card_ids=None if hand_card_ids is None else hand_card_ids[:,None],
            compute_value=compute_value)
        return output[:,0],value[:,0],state

    def step_sample_crn(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        u_draws,
        *,
        state=None,
        hand_card_ids=None,
        force_wait=None,
        force_slot_argmax=None,
    ):
        """Exact two-stage hierarchical CRN sampler for lookahead/macro rollouts.

        Samples the 7-way macro choice (WAIT, slot 0..3, ability 0..1) from `card_logp`
        first, skipping `learned_placement` entirely on WAIT/ability rows (~80-94% of frames)
        and running 1-slot `forward_gt` only on rows that actually sample a card play.
        """
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._step_sample_crn_impl(
                    header,
                    entities,
                    entity_mask,
                    legal_action_mask,
                    u_draws,
                    state=state,
                    hand_card_ids=hand_card_ids,
                    force_wait=force_wait,
                    force_slot_argmax=force_slot_argmax,
                )
        return self._step_sample_crn_impl(
            header,
            entities,
            entity_mask,
            legal_action_mask,
            u_draws,
            state=state,
            hand_card_ids=hand_card_ids,
            force_wait=force_wait,
            force_slot_argmax=force_slot_argmax,
        )

    def _step_sample_crn_impl(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        u_draws,
        *,
        state=None,
        hand_card_ids=None,
        force_wait=None,
        force_slot_argmax=None,
    ):
        import numpy as np

        context, token, flat_e, flat_m, memory, batch, _, _, _ = self._encode_state_sequence(
            header[:, None], entities[:, None], entity_mask[:, None], state=state
        )
        dev = header.device
        if hand_card_ids is None:
            hands = torch.full((batch, 4), -1, dtype=torch.long, device=dev)
        else:
            hands = hand_card_ids.reshape(batch, 4)
        if isinstance(legal_action_mask, torch.Tensor):
            legal_t = legal_action_mask.to(device=dev, dtype=torch.bool).reshape(batch, -1)
            legal_b = legal_t.cpu().numpy()
        else:
            legal_b = np.asarray(legal_action_mask, dtype=bool).reshape(batch, -1)
            legal_t = torch.as_tensor(legal_b, dtype=torch.bool, device=dev)

        tile_legal = legal_t[:, 1:2305].reshape(batch, 4, 576)
        card_features = self.card_embedding((hands.long() + 1).clamp(0, self.cfg.vocab_size)) + self.card_slot_embedding
        context_slots = context[:, None].expand(-1, 4, -1)
        base_slots = self.slot_actor(torch.cat((context_slots, card_features), -1)).squeeze(-1)
        slot_tac, board_sp = self.closed_loop_eager(flat_e, flat_m, token, hands)
        d_slots, d_wait, z_coarse = self.closed_loop_head.macro_and_coarse_tiles(
            context, card_features, slot_tac, board_sp, hands, tile_legal
        )
        slots_logits = base_slots.float() + d_slots
        wait_logit = self.wait_actor(context).float() + self.wait_hand_residual(header, slots_logits, hands).float() + d_wait
        card_logits = torch.cat((wait_logit, slots_logits, self.ability_actor(context).float()), -1).float()
        slot_any = tile_legal.any(dim=-1)
        card_legal = torch.cat((legal_t[:, :1], slot_any, legal_t[:, 2305:2307]), dim=-1)
        hand_present = (hands >= 0) if self.cfg.reserve_to_wait else None
        compete = card_legal
        if hand_present is not None:
            compete = torch.cat(
                (legal_t[:, :1], (hand_present.bool() & legal_t[:, :1]) | slot_any, legal_t[:, 2305:2307]),
                dim=-1,
            )
        card_logp = torch.log_softmax(card_logits.masked_fill(~compete, -1e9), dim=-1)
        if hand_present is not None:
            reserved = hand_present.bool() & ~slot_any & legal_t[:, :1]
            wait_lse = torch.cat(
                (card_logp[:, :1], card_logp[:, 1:5].masked_fill(~reserved, float("-inf"))), dim=-1
            ).logsumexp(-1, keepdim=True)
            card_logp = torch.cat((wait_lse, card_logp[:, 1:5].masked_fill(reserved, -1e9), card_logp[:, 5:7]), dim=-1)

        macro_probs = torch.where(card_legal, card_logp.exp(), torch.zeros_like(card_logp))
        macro_cdf = macro_probs.cumsum(-1)
        if isinstance(u_draws, torch.Tensor):
            u_t = u_draws.to(device=dev, dtype=torch.float32).reshape(batch, 1).clamp(1e-6, 1.0 - 1e-6)
        else:
            u_t = torch.as_tensor(np.clip(u_draws, 1e-6, 1.0 - 1e-6), dtype=torch.float32, device=dev).reshape(batch, 1)
        target = (u_t * macro_cdf[:, -1:]).clamp_min(1e-12)
        macro_choice = torch.searchsorted(macro_cdf, target, right=False).squeeze(1).clamp(0, 6)

        argmax_mode = torch.zeros(batch, dtype=torch.bool, device=dev)
        if force_wait is not None:
            fw_t = torch.as_tensor(force_wait, dtype=torch.bool, device=dev).reshape(batch) & legal_t[:, 0]
            macro_choice = torch.where(fw_t, torch.zeros_like(macro_choice), macro_choice)
        if force_slot_argmax is not None:
            fs_t = torch.as_tensor(force_slot_argmax, dtype=torch.long, device=dev).reshape(batch)
            valid_fs = (fs_t >= 0) & (fs_t < 4)
            if valid_fs.any():
                fs_rows = valid_fs.nonzero().flatten()
                can_fs = slot_any[fs_rows, fs_t[fs_rows]]
                ok_rows = fs_rows[can_fs]
                if len(ok_rows):
                    macro_choice[ok_rows] = fs_t[ok_rows] + 1
                    argmax_mode[ok_rows] = True

        acts = torch.zeros(batch, dtype=torch.int32, device=dev)
        ab_mask = macro_choice >= 5
        if ab_mask.any():
            acts[ab_mask] = (2305 + (macro_choice[ab_mask] - 5)).to(torch.int32)

        play_mask = (macro_choice >= 1) & (macro_choice <= 4)
        if play_mask.any():
            play_rows = play_mask.nonzero().flatten()
            chosen_slots = (macro_choice[play_rows] - 1).long()
            prev_cdf = torch.gather(macro_cdf[play_rows], 1, chosen_slots[:, None])
            slot_mass = torch.gather(macro_probs[play_rows], 1, macro_choice[play_rows][:, None]).clamp_min(1e-12)
            u_cond = ((target[play_rows] - prev_cdf) / slot_mass).clamp(1e-6, 1.0 - 1e-6)

            if hasattr(self, "learned_placement"):
                slot_logits_list = []
                for s_off in range(0, len(play_rows), self.frame_microbatch):
                    pr_sub = play_rows[s_off : s_off + self.frame_microbatch]
                    cs_sub = chosen_slots[s_off : s_off + self.frame_microbatch]
                    slot_logits_list.append(
                        self.learned_placement.forward_gt(
                            context[pr_sub],
                            token[pr_sub],
                            flat_m[pr_sub],
                            card_features[pr_sub],
                            cs_sub,
                            entity_xy=flat_e[pr_sub, :, 4:6],
                            card_ids=hands[pr_sub],
                        ).float()
                    )
                slot_tile_logits = torch.cat(slot_logits_list, dim=0)
            else:
                all_t_list = []
                for s_off in range(0, len(play_rows), self.frame_microbatch):
                    pr_sub = play_rows[s_off : s_off + self.frame_microbatch]
                    cs_sub = chosen_slots[s_off : s_off + self.frame_microbatch]
                    full_tl = self.placement_logits(
                        context[pr_sub], token[pr_sub], flat_m[pr_sub], card_features[pr_sub]
                    ).float()
                    all_t_list.append(full_tl[torch.arange(len(pr_sub), device=dev), cs_sub])
                slot_tile_logits = torch.cat(all_t_list, dim=0)

            slot_tile_leg = tile_legal[play_rows, chosen_slots]
            slot_tile_logits = slot_tile_logits + z_coarse[play_rows, chosen_slots]
            masked_tile_logits = slot_tile_logits.masked_fill(~slot_tile_leg, -1e9)
            slot_tile_lp = torch.log_softmax(masked_tile_logits, dim=-1)
            slot_tile_probs = torch.where(slot_tile_leg, slot_tile_lp.exp(), torch.zeros_like(slot_tile_lp))
            tile_cdf = slot_tile_probs.cumsum(-1)
            tile_target = (u_cond * tile_cdf[:, -1:]).clamp_min(1e-12)
            sampled_tiles = torch.searchsorted(tile_cdf, tile_target, right=False).squeeze(1).clamp(0, 575)
            sub_argmax = argmax_mode[play_rows]
            if sub_argmax.any():
                det_tiles = masked_tile_logits.argmax(dim=-1)
                sampled_tiles = torch.where(sub_argmax, det_tiles, sampled_tiles)
            acts[play_rows] = (1 + chosen_slots * 576 + sampled_tiles).to(torch.int32)

        acts_np = acts.cpu().numpy()
        rows_np = np.arange(batch)
        bad = ~legal_b[rows_np, acts_np]
        if bad.any():
            acts_np = np.where(bad, legal_b.argmax(axis=-1).astype(np.int32), acts_np)
        return acts_np, memory

    def _step_card_logp(self, header, entities, entity_mask, legal_action_mask, *, state=None, hand_card_ids=None):
        """Encode 1 step and compute exact factorized 7-way card/WAIT log-probs without placement."""
        context, token, flat_e, flat_m, memory, batch, _, _, _ = self._encode_state_sequence(
            header[:, None], entities[:, None], entity_mask[:, None], state=state
        )
        dev = header.device
        hands = (
            torch.full((batch, 4), -1, dtype=torch.long, device=dev)
            if hand_card_ids is None
            else hand_card_ids.reshape(batch, 4)
        )
        legal_t = legal_action_mask.to(device=dev, dtype=torch.bool).reshape(batch, -1)
        tile_legal = legal_t[:, 1:2305].reshape(batch, 4, 576)
        card_features = self.card_embedding((hands.long() + 1).clamp(0, self.cfg.vocab_size)) + self.card_slot_embedding
        context_slots = context[:, None].expand(-1, 4, -1)
        base_slots = self.slot_actor(torch.cat((context_slots, card_features), -1)).squeeze(-1)
        slot_tac, board_sp = self.closed_loop_eager(flat_e, flat_m, token, hands)
        d_slots, d_wait, z_coarse = self.closed_loop_head.macro_and_coarse_tiles(
            context, card_features, slot_tac, board_sp, hands, tile_legal
        )
        slots_logits = base_slots.float() + d_slots
        wait_logit = self.wait_actor(context).float() + self.wait_hand_residual(header, slots_logits, hands).float() + d_wait
        card_logits = torch.cat((wait_logit, slots_logits, self.ability_actor(context).float()), -1).float()
        slot_any = tile_legal.any(dim=-1)
        card_legal = torch.cat((legal_t[:, :1], slot_any, legal_t[:, 2305:2307]), dim=-1)
        hand_present = (hands >= 0) if self.cfg.reserve_to_wait else None
        compete = card_legal
        if hand_present is not None:
            compete = torch.cat(
                (legal_t[:, :1], (hand_present.bool() & legal_t[:, :1]) | slot_any, legal_t[:, 2305:2307]),
                dim=-1,
            )
        card_logp = torch.log_softmax(card_logits.masked_fill(~compete, -1e9), dim=-1)
        if hand_present is not None:
            reserved = hand_present.bool() & ~slot_any & legal_t[:, :1]
            wait_lse = torch.cat(
                (card_logp[:, :1], card_logp[:, 1:5].masked_fill(~reserved, float("-inf"))), dim=-1
            ).logsumexp(-1, keepdim=True)
            card_logp = torch.cat((wait_lse, card_logp[:, 1:5].masked_fill(reserved, -1e9), card_logp[:, 5:7]), dim=-1)
        return card_logp, card_legal, tile_legal, legal_t, context, token, flat_e, flat_m, card_features, hands, z_coarse, memory

    def _eval_selected_slot_tiles(self, play_rows, chosen_slots, context, token, flat_e, flat_m, card_features, hands, z_coarse=None):
        if hasattr(self, "learned_placement"):
            out = []
            for s_off in range(0, len(play_rows), self.frame_microbatch):
                pr = play_rows[s_off : s_off + self.frame_microbatch]
                cs = chosen_slots[s_off : s_off + self.frame_microbatch]
                out.append(
                    self.learned_placement.forward_gt(
                        context[pr], token[pr], flat_m[pr], card_features[pr], cs,
                        entity_xy=flat_e[pr, :, 4:6], card_ids=hands[pr],
                    ).float()
                )
            base_out = torch.cat(out, dim=0)
            return base_out + z_coarse[play_rows, chosen_slots] if z_coarse is not None else base_out
        out = []
        dev = context.device
        for s_off in range(0, len(play_rows), self.frame_microbatch):
            pr = play_rows[s_off : s_off + self.frame_microbatch]
            cs = chosen_slots[s_off : s_off + self.frame_microbatch]
            full_tl = self.placement_logits(context[pr], token[pr], flat_m[pr], card_features[pr]).float()
            out.append(full_tl[torch.arange(len(pr), device=dev), cs])
        base_out = torch.cat(out, dim=0)
        return base_out + z_coarse[play_rows, chosen_slots] if z_coarse is not None else base_out

    def step_sample_exact(self, header, entities, entity_mask, legal_action_mask, *, state=None, hand_card_ids=None):
        """Exact two-stage GPU rollout sampler: skips placement on WAIT/ability and runs 1-slot placement on PLAY."""
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._step_sample_exact_impl(
                    header, entities, entity_mask, legal_action_mask, state=state, hand_card_ids=hand_card_ids
                )
        return self._step_sample_exact_impl(
            header, entities, entity_mask, legal_action_mask, state=state, hand_card_ids=hand_card_ids
        )

    def _step_sample_exact_impl(self, header, entities, entity_mask, legal_action_mask, *, state=None, hand_card_ids=None):
        card_logp, card_legal, tile_legal, legal_t, context, token, flat_e, flat_m, card_features, hands, z_coarse, memory = (
            self._step_card_logp(header, entities, entity_mask, legal_action_mask, state=state, hand_card_ids=hand_card_ids)
        )
        batch = card_logp.shape[0]
        dev = card_logp.device
        c_probs = torch.nan_to_num(card_logp.exp(), nan=0.0, posinf=0.0, neginf=0.0) * card_legal.float()
        c_denom = c_probs.sum(-1, keepdim=True)
        c_cnt = card_legal.sum(-1, keepdim=True).clamp_min(1)
        safe_c = torch.where(c_denom > 0, c_probs / c_denom.clamp_min(1e-12), card_legal.float() / c_cnt)
        macro = torch.multinomial(safe_c, 1).squeeze(-1)  # [B] in 0..6

        actions = torch.zeros(batch, dtype=torch.long, device=dev)
        chosen_logp = card_logp.gather(-1, macro[:, None]).squeeze(-1)
        actions = torch.where(macro >= 5, 2305 + (macro - 5), actions)

        play_mask = (macro >= 1) & (macro <= 4)
        if play_mask.any():
            play_rows = play_mask.nonzero().flatten()
            chosen_slots = macro[play_rows] - 1
            slot_logits = self._eval_selected_slot_tiles(
                play_rows, chosen_slots, context, token, flat_e, flat_m, card_features, hands, z_coarse=z_coarse
            )
            slot_leg = tile_legal[play_rows, chosen_slots]
            tile_lp = torch.log_softmax(slot_logits.masked_fill(~slot_leg, -1e9), dim=-1)
            tile_lp = tile_lp.masked_fill(~slot_leg, -1e9)
            t_probs = torch.nan_to_num(tile_lp.exp(), nan=0.0, posinf=0.0, neginf=0.0) * slot_leg.float()
            t_denom = t_probs.sum(-1, keepdim=True)
            t_cnt = slot_leg.sum(-1, keepdim=True).clamp_min(1)
            safe_t = torch.where(t_denom > 0, t_probs / t_denom.clamp_min(1e-12), slot_leg.float() / t_cnt)
            tiles = torch.multinomial(safe_t, 1).squeeze(-1)
            actions[play_rows] = 1 + chosen_slots * 576 + tiles
            chosen_logp[play_rows] = chosen_logp[play_rows] + tile_lp.gather(-1, tiles[:, None]).squeeze(-1)

        return actions, chosen_logp.float(), memory

    def step_argmax_fast(
        self, header, entities, entity_mask, legal_action_mask, *, state=None, hand_card_ids=None, near_full_elixir=None
    ):
        """Exact two-stage greedy/argmax step for fast validation: skips placement on WAIT/ability."""
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._step_argmax_fast_impl(
                    header, entities, entity_mask, legal_action_mask,
                    state=state, hand_card_ids=hand_card_ids, near_full_elixir=near_full_elixir,
                )
        return self._step_argmax_fast_impl(
            header, entities, entity_mask, legal_action_mask,
            state=state, hand_card_ids=hand_card_ids, near_full_elixir=near_full_elixir,
        )

    def _step_argmax_fast_impl(
        self, header, entities, entity_mask, legal_action_mask, *, state=None, hand_card_ids=None, near_full_elixir=None
    ):
        card_logp, card_legal, tile_legal, legal_t, context, token, flat_e, flat_m, card_features, hands, z_coarse, memory = (
            self._step_card_logp(header, entities, entity_mask, legal_action_mask, state=state, hand_card_ids=hand_card_ids)
        )
        if not torch.isfinite(card_logp).all():
            raise FloatingPointError("Nonfinite frozen-policy card log probabilities")
        batch = card_logp.shape[0]
        dev = card_logp.device
        masked_card = card_logp.masked_fill(~card_legal, -torch.inf)
        wait_lp = masked_card[:, 0:1].clone()
        has_non_wait = card_legal[:, 1:].any(dim=-1)
        if near_full_elixir is not None:
            wait_lp = torch.where((near_full_elixir & has_non_wait)[:, None], torch.full_like(wait_lp, -torch.inf), wait_lp)
        non_wait_lp = torch.logsumexp(masked_card[:, 1:], dim=-1, keepdim=True)
        should_play = ((~legal_t[:, 0:1]) | (non_wait_lp > wait_lp)).squeeze(-1)
        play_choice = masked_card[:, 1:].argmax(dim=-1)  # 0..3 slots, 4..5 abilities

        actions = torch.zeros(batch, dtype=torch.long, device=dev)
        is_slot = should_play & (play_choice < 4) & has_non_wait
        if is_slot.any():
            play_rows = is_slot.nonzero().flatten()
            chosen_slots = play_choice[play_rows]
            slot_logits = self._eval_selected_slot_tiles(
                play_rows, chosen_slots, context, token, flat_e, flat_m, card_features, hands, z_coarse=z_coarse
            )
            if not torch.isfinite(slot_logits).all():
                raise FloatingPointError("Nonfinite frozen-policy tile logits")
            slot_leg = tile_legal[play_rows, chosen_slots]
            best_tiles = slot_logits.masked_fill(~slot_leg, -torch.inf).argmax(dim=-1)
            actions[play_rows] = 1 + chosen_slots * 576 + best_tiles
        is_abil = should_play & (play_choice >= 4) & has_non_wait
        if is_abil.any():
            actions[is_abil] = 2305 + (play_choice[is_abil] - 4)
        return actions, memory

    def step_factorized_sample_fast(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        *,
        state=None,
        hand_card_ids=None,
        macro_uniforms=None,
        tile_mode: str = "argmax",
        tile_uniforms=None,
        tile_temperature: float = 1.0,
    ):
        """Exact two-stage factorized sampler (A1 with tile_mode='argmax', full joint with 'sample').

        Draws once from the legal 7-way macro head (WAIT / 4 card slots / 2 abilities)
        using caller-supplied per-lane uniforms so each game's RNG stream stays strictly
        independent under batch compaction. Skips placement on WAIT/ability and computes
        only the selected card slot on PLAY.
        """
        if tile_mode not in ("argmax", "sample"):
            raise ValueError(f"Unsupported tile_mode: {tile_mode!r}")
        if getattr(self, "ppo_actor_fp32", False):
            with torch.autocast(header.device.type, enabled=False):
                return self._step_factorized_sample_fast_impl(
                    header,
                    entities,
                    entity_mask,
                    legal_action_mask,
                    state=state,
                    hand_card_ids=hand_card_ids,
                    macro_uniforms=macro_uniforms,
                    tile_mode=tile_mode,
                    tile_uniforms=tile_uniforms,
                    tile_temperature=tile_temperature,
                )
        return self._step_factorized_sample_fast_impl(
            header,
            entities,
            entity_mask,
            legal_action_mask,
            state=state,
            hand_card_ids=hand_card_ids,
            macro_uniforms=macro_uniforms,
            tile_mode=tile_mode,
            tile_uniforms=tile_uniforms,
            tile_temperature=tile_temperature,
        )

    def _step_factorized_sample_fast_impl(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask,
        *,
        state=None,
        hand_card_ids=None,
        macro_uniforms=None,
        tile_mode: str = "argmax",
        tile_uniforms=None,
        tile_temperature: float = 1.0,
    ):
        card_logp, card_legal, tile_legal, _legal_t, context, token, flat_e, flat_m, card_features, hands, z_coarse, memory = (
            self._step_card_logp(
                header, entities, entity_mask, legal_action_mask, state=state, hand_card_ids=hand_card_ids
            )
        )
        if not torch.isfinite(card_logp).all():
            raise FloatingPointError("Nonfinite frozen-policy card log probabilities")
        batch = card_logp.shape[0]
        dev = card_logp.device

        probs_np = (
            torch.nan_to_num(card_logp.float().exp(), nan=0.0, posinf=0.0, neginf=0.0)
            * card_legal.float()
        ).cpu().numpy().astype(np.float64, copy=False)
        legal_np = card_legal.cpu().numpy()
        if macro_uniforms is None:
            u_macro = np.random.default_rng().random(batch)
        else:
            u_macro = np.asarray(macro_uniforms, dtype=np.float64).reshape(batch)

        macro_np = np.zeros(batch, dtype=np.int64)
        for b in range(batch):
            leg_idx = np.flatnonzero(legal_np[b])
            if len(leg_idx) == 0:
                raise ValueError("Policy step received an all-illegal macro action mask")
            p_leg = probs_np[b, leg_idx]
            denom = float(p_leg.sum())
            if denom > 0.0 and np.isfinite(denom):
                cdf = np.cumsum(p_leg / denom)
            else:
                cdf = np.cumsum(np.full(len(leg_idx), 1.0 / len(leg_idx), dtype=np.float64))
            pos = int(np.searchsorted(cdf, float(u_macro[b]), side="right"))
            if pos >= len(leg_idx):
                pos = len(leg_idx) - 1
            macro_np[b] = int(leg_idx[pos])

        macro = torch.as_tensor(macro_np, dtype=torch.long, device=dev)
        actions = torch.zeros(batch, dtype=torch.long, device=dev)
        chosen_logp = card_logp.float().gather(-1, macro[:, None]).squeeze(-1)
        actions = torch.where(macro >= 5, 2305 + (macro - 5), actions)

        play_mask = (macro >= 1) & (macro <= 4)
        if play_mask.any():
            play_rows = play_mask.nonzero().flatten()
            chosen_slots = macro[play_rows] - 1
            slot_logits = self._eval_selected_slot_tiles(
                play_rows, chosen_slots, context, token, flat_e, flat_m, card_features, hands, z_coarse=z_coarse
            )
            if not torch.isfinite(slot_logits).all():
                raise FloatingPointError("Nonfinite frozen-policy tile logits")
            slot_leg = tile_legal[play_rows, chosen_slots]
            if tile_mode == "argmax" or float(tile_temperature) <= 0.0:
                best_tiles = slot_logits.masked_fill(~slot_leg, -torch.inf).argmax(dim=-1)
                actions[play_rows] = 1 + chosen_slots * 576 + best_tiles
                # Deterministic tile choice has conditional log-probability 0.0 (A1 behavior logp = macro logp).
            else:
                scaled_logits = slot_logits if abs(float(tile_temperature) - 1.0) <= 1e-6 else (slot_logits / float(tile_temperature))
                tile_lp = torch.log_softmax(scaled_logits.masked_fill(~slot_leg, -1e9), dim=-1)
                tile_lp = tile_lp.masked_fill(~slot_leg, -1e9)
                t_probs_np = (
                    torch.nan_to_num(tile_lp.float().exp(), nan=0.0, posinf=0.0, neginf=0.0)
                    * slot_leg.float()
                ).cpu().numpy().astype(np.float64, copy=False)
                t_leg_np = slot_leg.cpu().numpy()
                play_rows_cpu = play_rows.cpu().numpy()
                if tile_uniforms is None:
                    u_tile_all = np.random.default_rng().random(batch)
                else:
                    u_tile_all = np.asarray(tile_uniforms, dtype=np.float64).reshape(batch)
                tiles_np = np.zeros(len(play_rows_cpu), dtype=np.int64)
                for j, row_b in enumerate(play_rows_cpu):
                    t_leg_idx = np.flatnonzero(t_leg_np[j])
                    if len(t_leg_idx) == 0:
                        raise ValueError("Selected card slot has no legal tiles")
                    tp = t_probs_np[j, t_leg_idx]
                    td = float(tp.sum())
                    if td > 0.0 and np.isfinite(td):
                        tcdf = np.cumsum(tp / td)
                    else:
                        tcdf = np.cumsum(np.full(len(t_leg_idx), 1.0 / len(t_leg_idx), dtype=np.float64))
                    tpos = int(np.searchsorted(tcdf, float(u_tile_all[row_b]), side="right"))
                    if tpos >= len(t_leg_idx):
                        tpos = len(t_leg_idx) - 1
                    tiles_np[j] = int(t_leg_idx[tpos])
                tiles = torch.as_tensor(tiles_np, dtype=torch.long, device=dev)
                actions[play_rows] = 1 + chosen_slots * 576 + tiles
                chosen_logp[play_rows] = chosen_logp[play_rows] + tile_lp.float().gather(-1, tiles[:, None]).squeeze(-1)

        return actions, chosen_logp.float(), memory

    def migrate_bc_representation(self, source):
        """Copy matching entity/action tensors, never old temporal weights/moments."""
        target = self.state_dict()
        compatible = {name:value for name,value in source.items()
                      if not name.startswith(("temporal.","position"))
                      and name in target and target[name].shape == value.shape}
        self.load_state_dict(compatible,strict=False)
        self.mark_weights_updated()
        return {"copied_tensors":len(compatible),
                "copied_parameters":sum(value.numel() for value in compatible.values()),
                "new_temporal_core":True,"initial_policy_equivalent":False,
                "optimizer_migrated":False}


ENEMY_PRIV_INTS = 24


def enemy_priv_indices(schema) -> list[int]:
    """Return the 24 flat header indices extracted from the opposing seat for omniscient Critic."""
    h = schema.header
    idx = [
        int(h["elixir"][0]),
        int(h["elixir_reserved"][0]),
        int(h["hand_refill_ms"][0]),
        *[int(i) for i in h["hand_card"][:4]],
        int(h["next_card"][0]),
        *[int(i) for i in h["deck"][:8]],
        *[int(i) for i in h["hand_cost"][:4]],
        *[int(i) for i in h["hand_pending"][:4]],
    ]
    if len(idx) != ENEMY_PRIV_INTS:
        raise ValueError(f"Expected {ENEMY_PRIV_INTS} enemy privileged indices, got {len(idx)}")
    return idx


class StateValueNetwork(_RecurrentStateMixin, HistoryEncoder):
    """Independent architecture-v3 recurrent critic; shares no parameters with Actor.

    Supports optional asymmetric/omniscient opponent features (`enemy_priv`) fused via a
    zero-initialized residual branch after the recurrent encoder: V(h_t, s_enemy).
    """

    architecture_version = 3

    def __init__(self, cfg: ModelConfig, temporal_cfg: StateTemporalConfig, *,
                 decision_ticks=8, frame_microbatch=8):
        if decision_ticks < 1 or frame_microbatch < 1:
            raise ValueError("Positive decision interval and frame batch required")
        if hasattr(cfg, "without_holding_prior"):
            cfg = cfg.without_holding_prior()
        cfg = replace(
            cfg,
            temporal_dim=temporal_cfg.width,
            temporal_heads=temporal_cfg.heads,
            temporal_layers=len(temporal_cfg.pattern),
        )
        super().__init__(cfg, temporal_factory=lambda: StateTemporalCore(temporal_cfg))
        self._init_recurrent(temporal_cfg, decision_ticks=decision_ticks, frame_microbatch=frame_microbatch)
        priv_in_dim = 4 * cfg.entity_dim + 13
        priv_hidden = max(64, cfg.temporal_dim // 2)
        self.privileged_encoder = nn.Sequential(
            nn.LayerNorm(priv_in_dim),
            nn.Linear(priv_in_dim, priv_hidden),
            nn.GELU(),
            nn.Linear(priv_hidden, cfg.temporal_dim),
        )
        nn.init.zeros_(self.privileged_encoder[-1].weight)
        nn.init.zeros_(self.privileged_encoder[-1].bias)
        self.opp_context_encoder = nn.Sequential(
            nn.Linear(4, 64),
            nn.GELU(),
            nn.Linear(64, cfg.temporal_dim),
        )
        nn.init.zeros_(self.opp_context_encoder[-1].weight)
        nn.init.zeros_(self.opp_context_encoder[-1].bias)
        self.critic = nn.Sequential(
            nn.Linear(cfg.temporal_dim, cfg.temporal_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim // 2, 1),
        )
        self.critic_matchup_head = CriticOmniscientMatchupHead(cfg)
        self.critic_dual_head = CriticDualDistributionalHead(cfg)
        self.critic_multi_head = MultiHeadDecomposedValueHead(cfg.temporal_dim, scoreboard_dim=73)
        self.tower_phi_weights: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.use_dual_distributional_head: bool = True
        self.use_multi_head_critic: bool = False
        self.privileged_dropout: float = 0.0
        self.freeze_encoder_for_dual_head: bool = False

    def set_unfreeze_top_backbone_for_multi_head(
        self,
        top_temporal_layers: int = 4,
        *,
        gradient_checkpointing: bool | None = None,
    ) -> None:
        """Enable Scheme-2 Multi-Head Critic with unfrozen frame + top-K temporal + privileged backbone."""
        self.use_multi_head_critic = True
        self.freeze_encoder_for_dual_head = False
        if gradient_checkpointing is None:
            self.gradient_checkpointing = True
        else:
            self.gradient_checkpointing = bool(gradient_checkpointing)
        n_layers = len(self.temporal.blocks) if hasattr(self.temporal, "blocks") else 0
        top_prefixes = tuple(
            f"temporal.blocks.{i}." for i in range(max(0, n_layers - int(top_temporal_layers)), n_layers)
        )
        for name, param in self.named_parameters():
            trainable = (
                name.startswith((
                    "critic_multi_head.",
                    "frame.",
                    "to_temporal.",
                    "privileged_encoder.",
                    "opp_context_encoder.",
                    "critic_matchup_head.",
                    "temporal.final_norm.",
                ))
                or name.startswith(top_prefixes)
            )
            param.requires_grad_(trainable)
        self.train(self.training)

    def set_freeze_encoder_for_dual_head(self, freeze: bool) -> None:
        """Freeze the 183M deck-ID-bearing spatial/temporal encoder & matchup head while keeping dual head trainable."""
        self.freeze_encoder_for_dual_head = bool(freeze)
        for name, param in self.named_parameters():
            if name.startswith("critic_dual_head."):
                param.requires_grad_(True)
            else:
                param.requires_grad_(not self.freeze_encoder_for_dual_head)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "freeze_encoder_for_dual_head", False) and hasattr(self, "critic_dual_head"):
            for name, child in self.named_children():
                if name != "critic_dual_head":
                    child.eval()
            self.critic_dual_head.train(mode)
        return self

    def _reset_privileged_encoder(self) -> None:
        self.privileged_encoder[0].reset_parameters()
        self.privileged_encoder[1].reset_parameters()
        nn.init.zeros_(self.privileged_encoder[-1].weight)
        nn.init.zeros_(self.privileged_encoder[-1].bias)

    def _reset_opp_context_encoder(self) -> None:
        self.opp_context_encoder[0].reset_parameters()
        nn.init.zeros_(self.opp_context_encoder[-1].weight)
        nn.init.zeros_(self.opp_context_encoder[-1].bias)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        own_sd = self.state_dict()
        miss_priv = not any(k.startswith("privileged_encoder.") for k in state_dict)
        miss_opp = not any(k.startswith("opp_context_encoder.") for k in state_dict)
        miss_cmh = not any(k.startswith("critic_matchup_head.") for k in state_dict)
        miss_mh = not any(k.startswith("critic_multi_head.") for k in state_dict)
        dual_own_keys = [k for k in own_sd if k.startswith("critic_dual_head.")]
        dual_shape_mismatch = any(
            k.startswith("critic_dual_head.") and (k not in own_sd or state_dict[k].shape != own_sd[k].shape)
            for k in list(state_dict.keys())
        )
        miss_dual = dual_shape_mismatch or any(k not in state_dict for k in dual_own_keys)
        if miss_priv or miss_opp or miss_cmh or miss_dual or miss_mh:
            state_dict = dict(state_dict)
            if miss_mh:
                state_dict.update(
                    {k: v for k, v in self.state_dict().items() if k.startswith("critic_multi_head.")}
                )
            if miss_priv:
                self._reset_privileged_encoder()
                state_dict.update(
                    {k: v for k, v in self.state_dict().items() if k.startswith("privileged_encoder.")}
                )
            if miss_opp:
                self._reset_opp_context_encoder()
                state_dict.update(
                    {k: v for k, v in self.state_dict().items() if k.startswith("opp_context_encoder.")}
                )
            if miss_cmh:
                self.critic_matchup_head.reset_zero_residual_parameters()
                state_dict.update(
                    {k: v for k, v in self.state_dict().items() if k.startswith("critic_matchup_head.")}
                )
            if miss_dual:
                if dual_shape_mismatch or not any(k.startswith("critic_dual_head.") for k in state_dict):
                    for k in [k for k in state_dict if k.startswith("critic_dual_head.")]:
                        state_dict.pop(k, None)
                    self.critic_dual_head.reset_zero_residual_parameters()
                    state_dict.update(
                        {k: v for k, v in self.state_dict().items() if k.startswith("critic_dual_head.")}
                    )
                else:
                    if hasattr(self.critic_dual_head, "reset_v19_mid_parameters"):
                        self.critic_dual_head.reset_v19_mid_parameters()
                        own_sd = self.state_dict()
                    for k in dual_own_keys:
                        if k not in state_dict:
                            state_dict[k] = (
                                own_sd[k].clone()
                                if k.startswith(("critic_dual_head.mid20_skip.", "critic_dual_head.mid20_mlp."))
                                else torch.zeros_like(own_sd[k])
                            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _encode_enemy_priv(self, enemy_priv: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """Encode [B, T, 24] enemy privileged int32 tensor into a temporal_dim residual."""
        priv = enemy_priv
        if priv.ndim == 2:
            priv = priv.unsqueeze(0)
        elixir = priv[..., 0].float()
        reserved = priv[..., 1].float().clamp_min(0.0)
        avail = (elixir - reserved).clamp_min(0.0)
        refill = (priv[..., 2].float().clamp(0.0, 10000.0)) / 10000.0

        vmax = int(self.cfg.vocab_size) - 1
        hand_ids = priv[..., 3:7].long().clamp(-1, vmax)
        next_id = priv[..., 7].long().clamp(-1, vmax)
        deck_ids = priv[..., 8:16].long().clamp(-1, vmax)
        hand_costs = priv[..., 16:20].float().clamp(0.0, 10.0)
        hand_pending = (priv[..., 20:24] > 0).float()

        hand_emb = self.card_embedding(hand_ids + 1)  # [B, T, 4, D]
        hand_valid = (hand_ids >= 0).float()
        hand_mean = (hand_emb * hand_valid.unsqueeze(-1)).sum(-2) / hand_valid.sum(-1, keepdim=True).clamp_min(1.0)

        afford = ((hand_ids >= 0) & (priv[..., 20:24] == 0) & (hand_costs * 10000.0 <= avail.unsqueeze(-1))).float()
        hand_afford_mean = (hand_emb * afford.unsqueeze(-1)).sum(-2) / afford.sum(-1, keepdim=True).clamp_min(1.0)

        next_emb = self.card_embedding(next_id + 1)  # [B, T, D]
        deck_emb = self.card_embedding(deck_ids + 1)  # [B, T, 8, D]
        deck_valid = (deck_ids >= 0).float()
        deck_mean = (deck_emb * deck_valid.unsqueeze(-1)).sum(-2) / deck_valid.sum(-1, keepdim=True).clamp_min(1.0)

        scalars = torch.cat(
            [
                (elixir / 100000.0).unsqueeze(-1),
                (reserved / 100000.0).unsqueeze(-1),
                (avail / 100000.0).unsqueeze(-1),
                (avail >= 60000.0).float().unsqueeze(-1),
                refill.unsqueeze(-1),
                hand_costs / 10.0,
                hand_pending,
            ],
            dim=-1,
        )
        feat = torch.cat([hand_mean, hand_afford_mean, next_emb, deck_mean, scalars.to(hand_mean.dtype)], dim=-1)
        return self.privileged_encoder(feat).to(target_dtype)

    def initialize_encoder(self, actor: StateActorCritic) -> dict:
        source = actor.state_dict()
        own = self.state_dict()
        copied = {
            k: source[k]
            for k in own
            if not k.startswith(("critic.", "privileged_encoder.", "opp_context_encoder.", "critic_matchup_head.", "critic_dual_head.", "critic_multi_head."))
            and k in source
            and source[k].shape == own[k].shape
        }
        self.load_state_dict(copied, strict=False)
        self._reset_privileged_encoder()
        self._reset_opp_context_encoder()
        self.critic_matchup_head.reset_zero_residual_parameters()
        self.critic_dual_head.reset_zero_residual_parameters()
        self.mark_weights_updated()
        return {
            "encoder_tensors_copied": len(copied),
            "encoder_parameters_copied": sum(v.numel() for v in copied.values()),
            "value_head_initialized_from_bc": False,
        }

    def forward_state(
        self,
        header,
        entities,
        entity_mask,
        *,
        state=None,
        time_mask=None,
        enemy_priv=None,
        opp_context=None,
        return_aux: bool = False,
        return_multi_head: bool = False,
    ):
        use_mh = bool(getattr(self, "use_multi_head_critic", False) and hasattr(self, "critic_multi_head"))
        use_dual = bool((not use_mh) and getattr(self, "use_dual_distributional_head", True) and hasattr(self, "critic_dual_head"))
        freeze_enc = bool(use_dual and getattr(self, "freeze_encoder_for_dual_head", False))
        with torch.no_grad() if freeze_enc else nullcontext():
            context, token, flat_e, flat_m, memory, batch, steps, single, real_frames = self._encode_state_sequence(
                header, entities, entity_mask, state=state, time_mask=time_mask, need_tokens=True
            )
            priv_scale_flat = None
            ep_flat = None
            if enemy_priv is not None:
                ep_3d = enemy_priv.unsqueeze(0) if enemy_priv.ndim == 2 else enemy_priv
                ep_flat = ep_3d.reshape(batch * steps, -1)
                priv_delta = self._encode_enemy_priv(ep_3d, context.dtype).reshape(batch * steps, -1)
                if real_frames is not None:
                    priv_delta = priv_delta.masked_fill(~real_frames[:, None], 0)
                if self.training and not freeze_enc and 0.0 < self.privileged_dropout < 1.0:
                    keep = (
                        torch.rand((batch,), device=context.device) >= self.privileged_dropout
                    ).repeat_interleave(steps, dim=0)
                    scale = 1.0 / (1.0 - float(self.privileged_dropout))
                    priv_scale_flat = keep.float() * scale
                    priv_delta = priv_delta * priv_scale_flat[:, None].to(priv_delta.dtype)
                else:
                    priv_scale_flat = context.new_ones((batch * steps,), dtype=torch.float32)
                context = context + priv_delta
            flat_h = (header[None] if single else header).reshape(batch * steps, -1)
            cat_embs = getattr(self.frame, "category_embeddings", None)
            row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
            cmh_ctx_delta, cmh_val_delta = self._activation_forward(
                self.critic_matchup_head.forward_microbatched,
                flat_h,
                flat_e,
                flat_m,
                token,
                row_emb,
                enemy_priv_flat=ep_flat,
                priv_scale_flat=priv_scale_flat,
                real_frames=real_frames,
                chunk_size=self.frame_microbatch,
            )
            if real_frames is not None:
                rf_b = real_frames.bool()
                cmh_ctx_delta = cmh_ctx_delta.masked_fill(~rf_b[:, None], 0)
                cmh_val_delta = cmh_val_delta.masked_fill(~rf_b, 0)
            context = context + cmh_ctx_delta.to(context.dtype)
            opp_ctx_flat = None
            if opp_context is not None:
                opp_ctx = opp_context.to(device=context.device, dtype=self.opp_context_encoder[0].weight.dtype)
                if opp_ctx.ndim == 1:
                    opp_ctx = opp_ctx.unsqueeze(0)
                if opp_ctx.ndim == 2:
                    opp_ctx = opp_ctx.unsqueeze(1).expand(batch, steps, -1)
                elif opp_ctx.ndim == 3 and opp_ctx.shape[1] == 1:
                    opp_ctx = opp_ctx.expand(batch, steps, -1)
                opp_ctx_flat = opp_ctx.reshape(batch * steps, -1).float()
                opp_delta = self.opp_context_encoder(opp_ctx).to(context.dtype).reshape(batch * steps, -1)
                if real_frames is not None:
                    opp_delta = opp_delta.masked_fill(~real_frames[:, None], 0)
                context = context + opp_delta

        if use_mh:
            with torch.no_grad():
                sb_m, mid_m, _, _ = self.critic_dual_head.extract_all_features(
                    flat_h,
                    ep_flat,
                    priv_scale_flat,
                    opp_ctx_flat,
                    tower_phi_weights=getattr(self, "tower_phi_weights", (0.0, 0.0, 0.0)),
                    flat_entities=flat_e,
                    flat_entity_mask=flat_m,
                    cmh_val_delta=cmh_val_delta.detach(),
                )
                sb73_m = torch.cat((sb_m, mid_m), dim=-1)
            ch_flat = self.critic_multi_head(context, sb73_m)
            if real_frames is not None:
                rf = real_frames.bool()
                ch_flat = {k: v.masked_fill(~rf, 0.0) for k, v in ch_flat.items()}
            ch_bt = {k: v.reshape(batch, steps) for k, v in ch_flat.items()}
            if return_multi_head:
                out_mh = {k: v[0] for k, v in ch_bt.items()} if single else ch_bt
                return out_mh, memory
            value = (ch_bt["win"] + ch_bt["tower"]).float()
            if return_aux:
                v_out = value[0] if single else value
                return (v_out, None, None, None), memory
            return (value[0], memory) if single else (value, memory)

        if use_dual:
            v_long_f, logits_f, phi_f, v_short_f = self.critic_dual_head(
                context.detach() if freeze_enc else context,
                flat_h,
                flat_entities=flat_e,
                flat_entity_mask=flat_m,
                enemy_priv_flat=ep_flat,
                priv_scale_flat=priv_scale_flat,
                opp_ctx_flat=opp_ctx_flat,
                cmh_val_delta=cmh_val_delta.detach() if freeze_enc else cmh_val_delta,
                real_frames=real_frames,
                tower_phi_weights=getattr(self, "tower_phi_weights", (0.0, 0.0, 0.0)),
            )
            value = v_long_f.reshape(batch, steps)
            if return_aux:
                aux = (
                    value[0] if single else value,
                    logits_f.reshape(batch, steps, -1)[0] if single else logits_f.reshape(batch, steps, -1),
                    phi_f.reshape(batch, steps)[0] if single else phi_f.reshape(batch, steps),
                    v_short_f.reshape(batch, steps)[0] if single else v_short_f.reshape(batch, steps),
                )
                return aux, memory
            return (value[0], memory) if single else (value, memory)

        value = (self.critic(context).squeeze(-1).float() + cmh_val_delta.float()).reshape(batch, steps)
        if return_aux:
            v_out = value[0] if single else value
            return (v_out, None, None, None), memory
        return (value[0], memory) if single else (value, memory)

    @torch.no_grad()
    def extract_frozen_dual_head_features(
        self,
        header,
        entities,
        entity_mask,
        *,
        val_mask: torch.Tensor,
        state=None,
        time_mask=None,
        enemy_priv=None,
        opp_context=None,
    ):
        """Extract `(ctx_fp16, sb_53, mid_20, tac_gate, phi, next_memory)` for valid rows under frozen encoder."""
        context, token, flat_e, flat_m, memory, batch, steps, single, real_frames = self._encode_state_sequence(
            header, entities, entity_mask, state=state, time_mask=time_mask, need_tokens=True
        )
        priv_scale_flat = None
        ep_flat = None
        if enemy_priv is not None:
            ep_3d = enemy_priv.unsqueeze(0) if enemy_priv.ndim == 2 else enemy_priv
            ep_flat = ep_3d.reshape(batch * steps, -1)
            priv_delta = self._encode_enemy_priv(ep_3d, context.dtype).reshape(batch * steps, -1)
            if real_frames is not None:
                priv_delta = priv_delta.masked_fill(~real_frames[:, None], 0)
            priv_scale_flat = context.new_ones((batch * steps,), dtype=torch.float32)
            context = context + priv_delta
        flat_h = (header[None] if single else header).reshape(batch * steps, -1)
        cat_embs = getattr(self.frame, "category_embeddings", None)
        row_emb = cat_embs["row"] if cat_embs is not None and "row" in cat_embs else None
        cmh_ctx_delta, cmh_val_delta = self.critic_matchup_head.forward_microbatched(
            flat_h,
            flat_e,
            flat_m,
            token,
            row_emb,
            enemy_priv_flat=ep_flat,
            priv_scale_flat=priv_scale_flat,
            real_frames=real_frames,
            chunk_size=self.frame_microbatch,
        )
        if real_frames is not None:
            rf_b = real_frames.bool()
            cmh_ctx_delta = cmh_ctx_delta.masked_fill(~rf_b[:, None], 0)
            cmh_val_delta = cmh_val_delta.masked_fill(~rf_b, 0)
        context = context + cmh_ctx_delta.to(context.dtype)
        opp_ctx_flat = None
        if opp_context is not None:
            opp_ctx = opp_context.to(device=context.device, dtype=self.opp_context_encoder[0].weight.dtype)
            if opp_ctx.ndim == 1:
                opp_ctx = opp_ctx.unsqueeze(0)
            if opp_ctx.ndim == 2:
                opp_ctx = opp_ctx.unsqueeze(1).expand(batch, steps, -1)
            elif opp_ctx.ndim == 3 and opp_ctx.shape[1] == 1:
                opp_ctx = opp_ctx.expand(batch, steps, -1)
            opp_ctx_flat = opp_ctx.reshape(batch * steps, -1).float()
            opp_delta = self.opp_context_encoder(opp_ctx).to(context.dtype).reshape(batch * steps, -1)
            if real_frames is not None:
                opp_delta = opp_delta.masked_fill(~real_frames[:, None], 0)
            context = context + opp_delta

        sel = val_mask.reshape(-1).bool()
        if real_frames is not None:
            sel = sel & real_frames.bool()
        if not bool(sel.any()):
            return None, None, None, None, None, None, memory

        sb, mid_20, tac_gate, phi = self.critic_dual_head.extract_all_features(
            flat_h[sel],
            ep_flat[sel] if ep_flat is not None else None,
            priv_scale_flat[sel] if priv_scale_flat is not None else None,
            opp_ctx_flat[sel] if opp_ctx_flat is not None else None,
            tower_phi_weights=getattr(self, "tower_phi_weights", (0.0, 0.0, 0.0)),
            flat_entities=flat_e[sel] if flat_e is not None else None,
            flat_entity_mask=flat_m[sel] if flat_m is not None else None,
            cmh_val_delta=cmh_val_delta[sel],
        )
        ctx_dtype = torch.float16 if context.device.type == "cuda" else torch.float32
        sel_out = sel.reshape(batch, steps)[0] if single else sel.reshape(batch, steps)
        return (
            context[sel].detach().to(ctx_dtype),
            sb.detach(),
            mid_20.detach(),
            tac_gate.detach(),
            phi.detach(),
            sel_out,
            memory,
        )

    def step(self, header, entities, entity_mask, *, state=None, enemy_priv=None, opp_context=None):
        ep = enemy_priv[:, None] if enemy_priv is not None else None
        oc = opp_context[:, None] if opp_context is not None and opp_context.ndim == 2 else opp_context
        value, state = self.forward_state(
            header[:, None], entities[:, None], entity_mask[:, None], state=state, enemy_priv=ep, opp_context=oc
        )
        return value[:, 0], state


def state_model_from_checkpoint(checkpoint, device="cpu"):
    if checkpoint.get("model_architecture_version") != 3:
        raise ValueError("Expected architecture-v3 episode-state checkpoint")
    cfg = ModelConfig(**checkpoint["config"])
    temporal_cfg = StateTemporalConfig(**checkpoint["temporal_config"])
    with torch.device("meta"):
        model = StateActorCritic(cfg,temporal_cfg,
                                decision_ticks=checkpoint.get("decision_ticks",8))
    model.to_empty(device=device)
    grid = torch.arange(576,device=device)
    xy = torch.stack(((grid%18+.5)/18,(grid//18+.5)/32),-1)
    model.tile_grid_features = spatial_features(xy,cfg.entity_dim)
    if hasattr(model.frame,"flag_bits"):
        model.frame.flag_bits = torch.arange(16,device=device)
    if hasattr(model, "closed_loop_head"):
        model.closed_loop_head.init_nonpersistent_buffers(device)
    placement_definition = checkpoint.get("learned_placement_definition")
    if placement_definition is not None:
        from .learned_placement import PlacementAdapter
        # Versioned construction happens before strict restoration. Adapter
        # parameters are small; the 183M trunk remains meta -> target-device.
        model.add_module("learned_placement", PlacementAdapter(model, placement_definition).to(device))
        model.learned_placement_definition = dict(placement_definition)
    state_dict = checkpoint.get("actor") if "model" not in checkpoint and "actor" in checkpoint else checkpoint["model"]
    # Migrate only the additive, zero-output gate; all other tensors remain strict.
    state_dict = dict(state_dict)
    if not any(k.startswith("wait_hand_gate.") for k in state_dict):
        model.wait_hand_gate[0].reset_parameters()
        nn.init.zeros_(model.wait_hand_gate[-1].weight)
        nn.init.zeros_(model.wait_hand_gate[-1].bias)
        state_dict.update({k: v for k, v in model.state_dict().items() if k.startswith("wait_hand_gate.")})
    if not any(k.startswith("closed_loop_head.") for k in state_dict):
        model.closed_loop_head.reset_zero_residual_parameters()
        state_dict.update({k: v for k, v in model.state_dict().items() if k.startswith("closed_loop_head.")})
    model.load_state_dict(state_dict, strict=True)
    return model


def state_value_model_from_checkpoint(checkpoint, device="cpu"):
    if checkpoint.get("model_architecture_version") != 3:
        raise ValueError("Expected architecture-v3 episode-state checkpoint")
    cfg = ModelConfig(**checkpoint["critic_config"])
    temporal_cfg = StateTemporalConfig(**checkpoint.get("critic_temporal_config", checkpoint["temporal_config"]))
    with torch.device("meta"):
        critic = StateValueNetwork(
            cfg,
            temporal_cfg,
            decision_ticks=checkpoint.get("decision_ticks", 8),
        )
    critic.to_empty(device=device)
    if hasattr(critic.frame, "flag_bits"):
        critic.frame.flag_bits = torch.arange(16, device=device)
    if hasattr(critic, "critic_matchup_head"):
        critic.critic_matchup_head.init_nonpersistent_buffers(device)
    if hasattr(critic, "critic_dual_head"):
        critic.critic_dual_head.init_nonpersistent_buffers(device)
    state_dict = dict(checkpoint["critic"])
    if not any(k.startswith("privileged_encoder.") for k in state_dict):
        critic._reset_privileged_encoder()
        state_dict.update({k: v for k, v in critic.state_dict().items() if k.startswith("privileged_encoder.")})
    if not any(k.startswith("opp_context_encoder.") for k in state_dict):
        critic._reset_opp_context_encoder()
        state_dict.update({k: v for k, v in critic.state_dict().items() if k.startswith("opp_context_encoder.")})
    if not any(k.startswith("critic_matchup_head.") for k in state_dict):
        critic.critic_matchup_head.reset_zero_residual_parameters()
        state_dict.update({k: v for k, v in critic.state_dict().items() if k.startswith("critic_matchup_head.")})
    if not any(k.startswith("critic_multi_head.") for k in state_dict):
        for m in critic.critic_multi_head.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
        state_dict.update({k: v for k, v in critic.state_dict().items() if k.startswith("critic_multi_head.")})
    own_c_sd = critic.state_dict()
    dual_own_c = [k for k in own_c_sd if k.startswith("critic_dual_head.")]
    dual_c_mismatch = any(
        k.startswith("critic_dual_head.") and (k not in own_c_sd or state_dict[k].shape != own_c_sd[k].shape)
        for k in list(state_dict.keys())
    )
    if dual_c_mismatch or not any(k.startswith("critic_dual_head.") for k in state_dict):
        for k in [k for k in state_dict if k.startswith("critic_dual_head.")]:
            state_dict.pop(k, None)
        critic.critic_dual_head.reset_zero_residual_parameters()
        state_dict.update({k: v for k, v in critic.state_dict().items() if k.startswith("critic_dual_head.")})
    elif any(k not in state_dict for k in dual_own_c):
        if hasattr(critic.critic_dual_head, "reset_v19_mid_parameters"):
            critic.critic_dual_head.reset_v19_mid_parameters()
            own_c_sd = critic.state_dict()
        for k in dual_own_c:
            if k not in state_dict:
                state_dict[k] = (
                    own_c_sd[k].clone()
                    if k.startswith(("critic_dual_head.mid20_skip.", "critic_dual_head.mid20_mlp."))
                    else torch.zeros_like(own_c_sd[k])
                )
    critic.load_state_dict(state_dict, strict=True)
    return critic


def clone_memory(memory: PolicyMemory | None, *, device=None, detach: bool = True, trim_gqa: bool = False) -> PolicyMemory | None:
    """Copy a PolicyMemory (optionally moving device and trimming unused GQA slack)."""
    if memory is None:
        return None
    temporal = memory.temporal
    pos = temporal.positions
    if detach:
        pos = pos.detach()
    pos_out = pos.to(device=device).clone() if device is not None else pos.clone()
    pos_max = int(pos.max().item()) if pos.numel() else 0
    used = max(1, pos_max) if trim_gqa and pos.numel() else None
    layers = []
    for layer in temporal.layers:
        if isinstance(layer, KDAState):
            mat = layer.matrix.detach() if detach else layer.matrix
            mat = mat.to(device=device).clone() if device is not None else mat.clone()
            layers.append(KDAState(matrix=mat))
        else:
            key, val = layer.key, layer.value
            if used is not None and key.shape[2] > used:
                key = key[:, :, :used]
                val = val[:, :, :used]
            if detach:
                key, val = key.detach(), val.detach()
            key = key.to(device=device).clone() if device is not None else key.clone()
            val = val.to(device=device).clone() if device is not None else val.clone()
            layers.append(GQAState(key=key, value=val))
    bound = min(temporal.length_bound, pos_max) if trim_gqa and pos.numel() else max(temporal.length_bound, pos_max if trim_gqa else 0)
    if not trim_gqa:
        bound = temporal.length_bound
    return PolicyMemory(
        TemporalState(tuple(layers), pos_out, bound),
        memory.owner,
        memory.generation,
    )


def slice_memory(memory: PolicyMemory, indices, *, device=None, detach: bool = True, trim_gqa: bool = False, position_bound: int | None = None) -> PolicyMemory:
    """Gather a batch subset from a PolicyMemory along axis 0."""
    temporal = memory.temporal
    idx = torch.as_tensor(indices, dtype=torch.long, device=temporal.positions.device)
    pos = temporal.positions[idx]
    if detach:
        pos = pos.detach()
    # Untrimmed slices already have a safe CPU bound. For trimmed per-lane
    # slices callers can transfer all positions once, rather than synchronizing
    # CUDA once per lane on every physical decision.
    pos_max = (int(position_bound) if position_bound is not None else
               int(pos.max().item()) if pos.numel() else 0) if trim_gqa else 0
    used = max(1, pos_max) if trim_gqa and pos.numel() else None
    pos_out = pos.to(device=device) if device is not None else pos.clone()
    layers = []
    for layer in temporal.layers:
        if isinstance(layer, KDAState):
            mat = layer.matrix[idx]
            if detach:
                mat = mat.detach()
            layers.append(KDAState(matrix=mat.to(device=device) if device is not None else mat.clone()))
        else:
            # Trim before advanced indexing: indexing first materializes the
            # entire allocated KV capacity just to discard its unused suffix.
            key = layer.key[:, :, :used][idx] if used is not None else layer.key[idx]
            val = layer.value[:, :, :used][idx] if used is not None else layer.value[idx]
            if detach:
                key, val = key.detach(), val.detach()
            layers.append(
                GQAState(
                    key=key.to(device=device) if device is not None else key.clone(),
                    value=val.to(device=device) if device is not None else val.clone(),
                )
            )
    bound = pos_max if trim_gqa else temporal.length_bound
    return PolicyMemory(
        TemporalState(tuple(layers), pos_out, bound),
        memory.owner,
        memory.generation,
    )


def reserve_step_memory(memory: PolicyMemory, minimum_capacity: int = 128) -> PolicyMemory:
    """Reserve a geometric KV bucket without synchronizing GPU positions.

    Per-lane storage can remain trimmed. Reserving before the batched step avoids
    reallocating to twice the exact prefix and reading positions back every step.
    All existing matrices/positions remain unchanged.
    """
    capacity = max(1, int(minimum_capacity))
    while capacity < memory.temporal.length_bound + 1:
        capacity *= 2
    layers = []
    changed = False
    for layer in memory.temporal.layers:
        if isinstance(layer, GQAState) and layer.key.shape[2] < capacity:
            pad = capacity - layer.key.shape[2]
            layer = GQAState(F.pad(layer.key, (0, 0, 0, pad)), F.pad(layer.value, (0, 0, 0, pad)))
            changed = True
        layers.append(layer)
    return (PolicyMemory(TemporalState(layers, memory.temporal.positions, memory.temporal.length_bound),
                         memory.owner, memory.generation) if changed else memory)


def stack_memories(memories: list[PolicyMemory], *, device=None) -> PolicyMemory:
    """Concatenate a list of single/batch PolicyMemory objects along axis 0."""
    if not memories:
        raise ValueError("Cannot stack empty memory list")
    first = memories[0]
    pos_list = [m.temporal.positions.to(device=device) if device is not None else m.temporal.positions for m in memories]
    positions = torch.cat(pos_list, dim=0)
    max_bound = max(int(m.temporal.length_bound) for m in memories)
    num_layers = len(first.temporal.layers)
    stacked_layers = []
    for layer_idx in range(num_layers):
        sample_layer = first.temporal.layers[layer_idx]
        if isinstance(sample_layer, KDAState):
            mats = [
                (m.temporal.layers[layer_idx].matrix.to(device=device) if device is not None else m.temporal.layers[layer_idx].matrix)
                for m in memories
            ]
            stacked_layers.append(KDAState(matrix=torch.cat(mats, dim=0)))
        else:
            max_cap = max(m.temporal.layers[layer_idx].key.shape[2] for m in memories)
            keys, vals = [], []
            for m in memories:
                layer = m.temporal.layers[layer_idx]
                k = layer.key.to(device=device) if device is not None else layer.key
                v = layer.value.to(device=device) if device is not None else layer.value
                if k.shape[2] < max_cap:
                    pad = max_cap - k.shape[2]
                    k = F.pad(k, (0, 0, 0, pad))
                    v = F.pad(v, (0, 0, 0, pad))
                keys.append(k)
                vals.append(v)
            stacked_layers.append(GQAState(key=torch.cat(keys, dim=0), value=torch.cat(vals, dim=0)))
    return PolicyMemory(
        TemporalState(tuple(stacked_layers), positions, max_bound),
        first.owner,
        first.generation,
    )


def rebind_memory(memory: PolicyMemory | None, model) -> PolicyMemory | None:
    """Bind a detached memory (e.g., rollout initial state) to `model`'s current identity/gen."""
    if memory is None:
        return None
    return PolicyMemory(memory.temporal.detach(), id(model), model.memory_generation)


def scatter_step_memory(target: PolicyMemory, indices, source: PolicyMemory) -> PolicyMemory:
    """Write stepped `source` subset back into `target` at `indices`, leaving unstepped rows intact."""
    idx = torch.as_tensor(indices, dtype=torch.long, device=target.temporal.positions.device)
    if idx.numel() == 0:
        return target
    pos_out = target.temporal.positions.clone()
    pos_out[idx] = source.temporal.positions
    bound_out = max(int(target.temporal.length_bound), int(source.temporal.length_bound))
    layers = []
    for t_layer, s_layer in zip(target.temporal.layers, source.temporal.layers, strict=True):
        if isinstance(t_layer, KDAState):
            mat = t_layer.matrix.clone()
            mat[idx] = s_layer.matrix
            layers.append(KDAState(matrix=mat))
        else:
            tk, tv = t_layer.key, t_layer.value
            sk, sv = s_layer.key, s_layer.value
            if tk.dtype != sk.dtype:
                tk = tk.to(dtype=sk.dtype)
                tv = tv.to(dtype=sv.dtype)
            s_cap = sk.shape[2]
            if tk.shape[2] < s_cap:
                pad = s_cap - tk.shape[2]
                tk = F.pad(tk, (0, 0, 0, pad))
                tv = F.pad(tv, (0, 0, 0, pad))
            else:
                tk = tk.clone()
                tv = tv.clone()
            tk[idx, :, :s_cap] = sk
            tv[idx, :, :s_cap] = sv
            layers.append(GQAState(key=tk, value=tv))
    return PolicyMemory(
        TemporalState(tuple(layers), pos_out, bound_out),
        target.owner,
        target.generation,
    )
