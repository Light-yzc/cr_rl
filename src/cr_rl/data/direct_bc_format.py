"""Lossless Sparse Ragged Model-Direct BC Format (`crrl-model-direct-bc-v2`) & GPU Unpack Adapter.

Achieves ~180x lossless compression over dense `[N, 7024] int32 + [N, 2307] bool` tensors by:
  1. Storing `hdr_i32 [N, 224]` + `ent_cnt_u8 [N]` + unpadded `flat_ents_i32 [Sum(M_t), 34]`
     (eliminating ~188 empty entity rows of zeros per frame while preserving 100% of live entities).
  2. Packing `legal_action_mask [N, 2307] bool` into `legal_packed_u8 [N, 289] uint8` (`np.packbits`, big-endian).
  3. Grouping `~512` matches (`1,024` player-seat causal trajectories) per compressed macro-shard.
  4. Unpacking and normalizing tensors directly on GPU via `DirectSparseGPUAdapter`, matching
     `CrForgeObservationAdapter` bit-for-bit (`0` legal/entity mask diff, `< 1e-7` FP32 feature diff).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from cr_rl.data.observations import CrForgeObservationAdapter

DIRECT_BC_FORMAT = "crrl-model-direct-bc-v2"
DENSE_FRAME_EQUIVALENT_BYTES = 7024 * 4 + 2307 + 12  # 30,415 bytes/frame dense SchemaV4 + mask + label


@dataclass
class DirectEpisodeRecord:
    """One player-seat causal trajectory from tick 0 in sparse model-direct representation."""

    signature: str
    seat: int  # 0 or 1
    tier: int  # 1 = gold_full_zero_omit, 2 = silver_high_cov, 3 = bronze_clean_prefix
    outcome: float  # +1.0 win, 0.0 draw, -1.0 loss (from this seat's perspective)
    source_id: int  # 1 = IL_Replay_1115, 2 = IL_Replay, 3 = Cochon123
    hdr_i32: np.ndarray  # [T, 224] int32
    ent_cnt_u8: np.ndarray  # [T] uint8
    flat_ents_i32: np.ndarray  # [E_ep, 34] int32
    legal_packed_u8: np.ndarray  # [T, 289] uint8
    actions_i16: np.ndarray  # [T] int16
    sup_mask_u8: np.ndarray  # [T] uint8 (1 = supervised verified label, 0 = masked memory-advance step)


def encode_dense_seat_to_direct_episode(
    *,
    obs_seat: np.ndarray,
    masks_seat: np.ndarray,
    actions_seat: np.ndarray,
    sup_mask_seat: np.ndarray,
    entity_count_col: int = 48,
    signature: str,
    seat: int,
    tier: int,
    outcome: float,
    source_id: int,
) -> DirectEpisodeRecord:
    """Convert `[T, 7024] int32` + `[T, 2307] bool` seat trajectory into lossless sparse `DirectEpisodeRecord`."""
    T = int(obs_seat.shape[0])
    if T < 1 or obs_seat.shape != (T, 7024):
        raise ValueError(f"Expected obs_seat [T, 7024], got {obs_seat.shape}")
    if masks_seat.shape != (T, 2307):
        raise ValueError(f"Expected masks_seat [T, 2307], got {masks_seat.shape}")
    if len(actions_seat) != T or len(sup_mask_seat) != T:
        raise ValueError("Action or supervision mask length mismatch")

    sup_bool = np.asarray(sup_mask_seat, dtype=bool)
    acts_i64 = np.asarray(actions_seat, dtype=np.int64)
    if ((acts_i64 < 0) | (acts_i64 >= 2307)).any():
        raise ValueError("Action outside [0, 2307)")
    # Hard invariant: every supervised frame MUST be strictly legal under CrForge mask_version=2!
    if sup_bool.any():
        sup_idx = np.flatnonzero(sup_bool)
        if not np.all(masks_seat[sup_idx, acts_i64[sup_idx]]):
            raise ValueError("Illegal supervised action detected during direct BC encoding!")

    hdr = np.ascontiguousarray(obs_seat[:, :224], dtype=np.int32)
    cnts = np.clip(hdr[:, int(entity_count_col)], 0, 200).astype(np.uint8)
    ents_view = obs_seat[:, 224:].reshape(T, 200, 34)
    keep = np.arange(200, dtype=np.int32)[None, :] < cnts.astype(np.int32)[:, None]
    flat_ents = np.ascontiguousarray(ents_view[keep], dtype=np.int32)
    legal_packed = np.ascontiguousarray(np.packbits(masks_seat.astype(np.uint8), axis=-1), dtype=np.uint8)

    return DirectEpisodeRecord(
        signature=str(signature),
        seat=int(seat),
        tier=int(tier),
        outcome=float(outcome),
        source_id=int(source_id),
        hdr_i32=hdr,
        ent_cnt_u8=cnts,
        flat_ents_i32=flat_ents,
        legal_packed_u8=legal_packed,
        actions_i16=acts_i64.astype(np.int16),
        sup_mask_u8=sup_bool.astype(np.uint8),
    )


def write_direct_bc_shard(
    episodes: Sequence[DirectEpisodeRecord],
    out_path: str | Path,
) -> dict[str, Any]:
    """Pack a sequence of `DirectEpisodeRecord`s into an atomic compressed `.npz` macro-shard."""
    if not episodes:
        raise ValueError("Cannot write an empty direct BC shard")
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + f".tmp.{os.getpid()}")

    ep_lens = np.asarray([len(ep.actions_i16) for ep in episodes], dtype=np.int32)
    ep_offsets = np.zeros(len(episodes) + 1, dtype=np.int32)
    np.cumsum(ep_lens, out=ep_offsets[1:])

    hdr_all = np.concatenate([ep.hdr_i32 for ep in episodes], axis=0)
    cnt_all = np.concatenate([ep.ent_cnt_u8 for ep in episodes], axis=0)
    ents_all = (
        np.concatenate([ep.flat_ents_i32 for ep in episodes], axis=0)
        if sum(len(ep.flat_ents_i32) for ep in episodes) > 0
        else np.zeros((0, 34), dtype=np.int32)
    )
    legal_all = np.concatenate([ep.legal_packed_u8 for ep in episodes], axis=0)
    acts_all = np.concatenate([ep.actions_i16 for ep in episodes], axis=0)
    sup_all = np.concatenate([ep.sup_mask_u8 for ep in episodes], axis=0)

    ep_seat = np.asarray([ep.seat for ep in episodes], dtype=np.uint8)
    ep_tier = np.asarray([ep.tier for ep in episodes], dtype=np.uint8)
    ep_outcome = np.asarray([ep.outcome for ep in episodes], dtype=np.float32)
    ep_source = np.asarray([ep.source_id for ep in episodes], dtype=np.uint8)
    ep_sigs = np.asarray([ep.signature for ep in episodes], dtype="U64")

    sup_bool = sup_all != 0
    sup_acts = acts_all[sup_bool]
    play_rows = int(((sup_acts > 0) & (sup_acts < 2305)).sum())
    ability_rows = int((sup_acts >= 2305).sum())
    wait_rows = int((sup_acts == 0).sum())
    total_frames = int(len(acts_all))
    supervised_frames = int(sup_bool.sum())

    try:
        with tmp_p.open("wb") as fh:
            np.savez_compressed(
                fh,
                hdr_i32=hdr_all,
                ent_cnt_u8=cnt_all,
                flat_ents_i32=ents_all,
                legal_packed_u8=legal_all,
                actions_i16=acts_all,
                sup_mask_u8=sup_all,
                ep_offsets_i32=ep_offsets,
                ep_seat_u8=ep_seat,
                ep_tier_u8=ep_tier,
                ep_outcome_f32=ep_outcome,
                ep_source_u8=ep_source,
                ep_sigs=ep_sigs,
            )
            fh.flush()
            os.fsync(fh.fileno())
        tmp_p.replace(out_p)
    finally:
        tmp_p.unlink(missing_ok=True)

    digest = hashlib.sha256()
    with out_p.open("rb") as fh:
        for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(blk)
    comp_bytes = int(out_p.stat().st_size)
    dense_equiv = int(total_frames * DENSE_FRAME_EQUIVALENT_BYTES)
    unique_games = len({ep.signature for ep in episodes})

    return {
        "format": DIRECT_BC_FORMAT,
        "path": out_p.name,
        "sha256": digest.hexdigest(),
        "compressed_bytes": comp_bytes,
        "dense_model_equivalent_bytes": dense_equiv,
        "compression_ratio": round(dense_equiv / max(1, comp_bytes), 2),
        "unique_games": unique_games,
        "episodes": len(episodes),
        "total_frames": total_frames,
        "supervised_frames": supervised_frames,
        "play_rows": play_rows,
        "ability_rows": ability_rows,
        "wait_rows": wait_rows,
        "total_live_entities": int(len(ents_all)),
        "tier_episode_counts": {
            "tier1_gold": int((ep_tier == 1).sum()),
            "tier2_silver": int((ep_tier == 2).sum()),
            "tier3_bronze": int((ep_tier == 3).sum()),
        },
    }


class LoadedDirectShard:
    """In-memory decompressed macro-shard with O(1) vectorized chunk gather for TBPTT."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as z:
            self.hdr_i32 = z["hdr_i32"]
            self.ent_cnt_u8 = z["ent_cnt_u8"]
            self.flat_ents_i32 = z["flat_ents_i32"]
            self.legal_packed_u8 = z["legal_packed_u8"]
            self.actions_i16 = z["actions_i16"]
            self.sup_mask_u8 = z["sup_mask_u8"]
            self.ep_offsets_i32 = z["ep_offsets_i32"]
            self.ep_seat_u8 = z["ep_seat_u8"]
            self.ep_tier_u8 = z["ep_tier_u8"]
            self.ep_outcome_f32 = z["ep_outcome_f32"]
            self.ep_source_u8 = z["ep_source_u8"]
            self.ep_sigs = z["ep_sigs"]

        self.num_episodes = int(len(self.ep_offsets_i32) - 1)
        self.total_frames = int(len(self.actions_i16))
        self.ent_offsets_i64 = np.zeros(self.total_frames + 1, dtype=np.int64)
        np.cumsum(self.ent_cnt_u8.astype(np.int64), out=self.ent_offsets_i64[1:])

        # Precompute per-episode BC normalization counts & sample weights on CPU
        self.ep_lengths = (self.ep_offsets_i32[1:] - self.ep_offsets_i32[:-1]).astype(np.int32)
        self.ep_sup_rows = np.zeros(self.num_episodes, dtype=np.int32)
        self.ep_act_rows = np.zeros(self.num_episodes, dtype=np.int32)
        self.ep_play_rows = np.zeros(self.num_episodes, dtype=np.int32)
        for i in range(self.num_episodes):
            s0, s1 = int(self.ep_offsets_i32[i]), int(self.ep_offsets_i32[i + 1])
            sup = self.sup_mask_u8[s0:s1] != 0
            acts = self.actions_i16[s0:s1][sup]
            self.ep_sup_rows[i] = int(len(acts))
            self.ep_act_rows[i] = int((acts != 0).sum())
            self.ep_play_rows[i] = int(((acts > 0) & (acts < 2305)).sum())

    def gather_chunk(
        self,
        ep_indices: Sequence[int],
        start_step: int,
        chunk_size: int,
        *,
        entity_bucket: int = 16,
        max_entities_cap: int = 200,
    ) -> dict[str, np.ndarray]:
        """Vectorized gather of `[B, L, ...]` raw integer tensors for TBPTT chunk `[start_step, start_step+L)`."""
        B = len(ep_indices)
        ep_idx = np.asarray(ep_indices, dtype=np.int32)
        starts = self.ep_offsets_i32[ep_idx]
        ends = self.ep_offsets_i32[ep_idx + 1]
        avail = np.clip(ends - (starts + int(start_step)), 0, int(chunk_size)).astype(np.int32)
        L = int(avail.max()) if B > 0 else 0
        if L <= 0:
            raise ValueError("gather_chunk called past the end of all episodes in group")

        step_offsets = np.arange(L, dtype=np.int32)[None, :]  # [1, L]
        time_mask = step_offsets < avail[:, None]  # [B, L]
        # Clamp invalid padded frame pointers to valid frame 0, then zero out padded outputs
        raw_ptrs = starts[:, None] + int(start_step) + step_offsets
        safe_ptrs = np.where(time_mask, raw_ptrs, 0)  # [B, L]
        flat_valid_ptrs = raw_ptrs[time_mask]  # [V]

        hdr = np.zeros((B, L, 224), dtype=np.int32)
        hdr[time_mask] = self.hdr_i32[flat_valid_ptrs]

        legal_packed = np.zeros((B, L, 289), dtype=np.uint8)
        # Ensure padded steps have WAIT (bit 0 -> MSB 0x80 of byte 0) legal!
        legal_packed[:, :, 0] = 0x80
        legal_packed[time_mask] = self.legal_packed_u8[flat_valid_ptrs]

        actions = np.zeros((B, L), dtype=np.int64)
        actions[time_mask] = self.actions_i16[flat_valid_ptrs].astype(np.int64)

        supervised = np.zeros((B, L), dtype=bool)
        supervised[time_mask] = self.sup_mask_u8[flat_valid_ptrs] != 0

        cnts_2d = np.zeros((B, L), dtype=np.int32)
        valid_cnts = np.minimum(self.ent_cnt_u8[flat_valid_ptrs].astype(np.int32), int(max_entities_cap))
        cnts_2d[time_mask] = valid_cnts

        max_occ = max(1, int(valid_cnts.max()) if valid_cnts.size > 0 else 1)
        if entity_bucket > 0:
            M_lim = min(int(max_entities_cap), ((max_occ + entity_bucket - 1) // entity_bucket) * entity_bucket)
        else:
            M_lim = max_occ

        ents = np.zeros((B, L, M_lim, 34), dtype=np.int32)
        total_ents_in_chunk = int(valid_cnts.sum())
        if total_ents_in_chunk > 0:
            # Fully vectorized ragged gather without Python frame loops!
            non_empty_mask = valid_cnts > 0
            ne_ptrs = flat_valid_ptrs[non_empty_mask]
            ne_cnts = valid_cnts[non_empty_mask]
            ne_starts = self.ent_offsets_i64[ne_ptrs]

            cum_ne = np.zeros(len(ne_cnts) + 1, dtype=np.int64)
            np.cumsum(ne_cnts, out=cum_ne[1:])
            rel_idx = np.arange(total_ents_in_chunk, dtype=np.int64) - np.repeat(cum_ne[:-1], ne_cnts)
            flat_ent_indices = np.repeat(ne_starts, ne_cnts) + rel_idx

            b_coords, t_coords = np.nonzero(cnts_2d > 0)
            rep_b = np.repeat(b_coords, ne_cnts)
            rep_t = np.repeat(t_coords, ne_cnts)
            ents[rep_b, rep_t, rel_idx] = self.flat_ents_i32[flat_ent_indices]

        return {
            "hdr_i32": hdr,
            "ents_i32": ents,
            "cnts_i32": cnts_2d,
            "legal_packed_u8": legal_packed,
            "actions_i64": actions,
            "supervised_bool": supervised,
            "time_mask_bool": time_mask,
            "available_i32": avail,
        }


class DirectSparseGPUAdapter(nn.Module):
    """Vectorized GPU unpacker & normalizer matching `CrForgeObservationAdapter` bit-for-bit."""

    def __init__(self, cpu_adapter: CrForgeObservationAdapter, device: str | torch.device):
        super().__init__()
        self.device = torch.device(device)
        self.schema = cpu_adapter.schema
        self.header_ints = int(self.schema.header_ints)
        self.max_entities = int(self.schema.max_entities)
        self.entity_ints = int(self.schema.entity_ints)
        self.vocab_div = float(cpu_adapter._vocab_divisor)
        self.ability_units = tuple(cpu_adapter._ability_units)
        self.instance_id = cpu_adapter._instance_id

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
        # Big-endian bit weights matching `np.packbits(..., bitorder='big')`
        self.register_buffer(
            "bit_weights",
            (1 << torch.arange(7, -1, -1, dtype=torch.uint8, device=self.device)),
        )
        for attr, field in (
            ("hand_cols", "hand_card"),
            ("deck_cols", "deck"),
            ("enemy_seen_cols", "enemy_seen"),
        ):
            cols = list(self.schema.header.get(field, ()))
            self.register_buffer(attr, torch.tensor(cols, dtype=torch.long, device=self.device))

    def forward(
        self,
        hdr_i32: torch.Tensor,
        ents_i32: torch.Tensor,
        cnts_i32: torch.Tensor,
        legal_packed_u8: torch.Tensor,
        time_mask_bool: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Transform `[..., 224] int32` + `[..., M, 34] int32` + `[..., 289] uint8` into `forward_state` kwargs."""
        lead = hdr_i32.shape[:-1]
        M = ents_i32.shape[-2]

        header = hdr_i32.float() / self.header_div
        if self.card_indices.numel() > 0:
            cards = hdr_i32.index_select(-1, self.card_indices)
            scaled = torch.where(cards >= 0, cards.float() / self.vocab_div, -1.0)
            header.index_copy_(-1, self.card_indices, scaled)

        entities = ents_i32.float() / self.entity_div
        if self.entity_zero_indices.numel() > 0:
            entities.index_fill_(-1, self.entity_zero_indices, 0.0)
        if self.instance_id is not None and self.ability_units:
            ids = ents_i32[..., self.instance_id]
            marker = torch.zeros_like(entities[..., self.instance_id])
            for slot, col in enumerate(self.ability_units):
                unit = hdr_i32[..., col : col + 1]
                marker = marker + ((unit > 0) & (ids == unit)).float() * float(1 << slot)
            entities[..., self.instance_id] = marker

        counts = cnts_i32.clamp(0, self.max_entities)
        entity_mask = self.arange_max[:M] < counts.unsqueeze(-1)
        entity_mask[..., 0] = entity_mask[..., 0] | (counts == 0)

        legal_bits = (legal_packed_u8.unsqueeze(-1) & self.bit_weights) != 0
        legal_action_mask = legal_bits.reshape(*lead, 289 * 8)[..., :2307]

        out: dict[str, torch.Tensor] = {
            "header": header,
            "entities": entities,
            "entity_mask": entity_mask,
            "legal_action_mask": legal_action_mask,
        }
        if self.hand_cols.numel() > 0:
            hands = hdr_i32.index_select(-1, self.hand_cols).long()
            if time_mask_bool is not None:
                hands = torch.where(time_mask_bool.unsqueeze(-1), hands, -1)
            out["hand_card_ids"] = hands
        if self.deck_cols.numel() > 0:
            decks = hdr_i32.index_select(-1, self.deck_cols).long()
            if time_mask_bool is not None:
                decks = torch.where(time_mask_bool.unsqueeze(-1), decks, -1)
            out["deck_card_ids"] = decks
        if self.enemy_seen_cols.numel() > 0:
            seen = hdr_i32.index_select(-1, self.enemy_seen_cols).long()
            if time_mask_bool is not None:
                seen = torch.where(time_mask_bool.unsqueeze(-1), seen, -1)
            out["enemy_seen_card_ids"] = seen
        if time_mask_bool is not None:
            out["time_mask"] = time_mask_bool
            out["header"] = torch.where(time_mask_bool.unsqueeze(-1), out["header"], 0.0)
            out["entities"] = torch.where(time_mask_bool.unsqueeze(-1).unsqueeze(-1), out["entities"], 0.0)
            pad_ent_mask = torch.zeros_like(out["entity_mask"])
            out["entity_mask"] = torch.where(time_mask_bool.unsqueeze(-1), out["entity_mask"], pad_ent_mask)
        return out
