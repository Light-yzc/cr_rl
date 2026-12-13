from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from functools import lru_cache

import torch
from torch import nn

from cr_rl.models.closed_loop_head import ClosedLoopMacroHead
from cr_rl.models.holding_prior import ElixirHoldingPrior


@lru_cache(maxsize=64)
def _field_indices(indices, device):
    with torch.inference_mode(False):
        return torch.tensor(indices, device=device, dtype=torch.long)


@lru_cache(maxsize=16)
def _spatial_frequencies(device, dtype):
    with torch.inference_mode(False):
        return torch.tensor([0.5, 1.0, 2.0, 4.0], device=device, dtype=dtype)


def spatial_features(coordinates, dimensions):
    """Shared nonperiodic coordinates and Fourier basis for units and grid cells."""
    xy = coordinates.float()
    frequencies = _spatial_frequencies(xy.device, torch.get_default_dtype())
    angles = xy[..., :, None] * frequencies * (2 * torch.pi)
    features = torch.cat((xy, angles.sin().flatten(-2), angles.cos().flatten(-2)), -1)
    repeats = (dimensions + features.shape[-1] - 1) // features.shape[-1]
    return features.repeat(*([1] * (features.ndim - 1)), repeats)[..., :dimensions]


@dataclass(frozen=True)
class ModelConfig:
    entity_layers: int = 1
    entity_dim: int = 64
    entity_heads: int = 4
    temporal_layers: int = 2
    temporal_dim: int = 128
    temporal_heads: int = 4
    context_len: int = 32
    max_entities: int = 200
    header_dim: int = 224
    entity_feature_dim: int = 34
    action_count: int = 2307
    vocab_size: int = 1466
    tile_query_residual: bool = False
    tile_head_fp32: bool = False
    spatial_fourier: bool = False
    representation_version: int = 1
    entity_pooling: str = "mean"
    entity_fields: tuple[str, ...] = ()
    header_fields: tuple[str, ...] = ()
    readout_version: int = 1
    frame_encoder_fp32: bool = False
    elixir_wait_bias: float = 0.0
    elixir_hold_min_cost: float = 4.0
    holding_prior_version: int = 1
    core_card_ids: tuple[int, ...] = ()
    tower_card_ids: tuple[int, ...] = ()
    reserve_to_wait: bool = False
    core_slot_bias: float = 0.7

    def without_holding_prior(self):
        """Disable tactical logit changes while retaining checkpoint weight compatibility."""
        return replace(self, holding_prior_version=1, elixir_wait_bias=0.0,
                       core_slot_bias=0.0, core_card_ids=(), tower_card_ids=())

    def __post_init__(self):
        if self.holding_prior_version not in (1, 2):
            raise ValueError("Unsupported holding prior version")
        for name in ("core_card_ids", "tower_card_ids"):
            ids = tuple(getattr(self, name))
            if any(not isinstance(i, int) or not 0 <= i < self.vocab_size for i in ids):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, ids)
        if not math.isfinite(self.core_slot_bias) or not 0 <= self.core_slot_bias <= 2:
            raise ValueError("Core slot exploration must be finite and in [0, 2]")
        if self.holding_prior_version == 2 and (
            not self.core_card_ids or not self.tower_card_ids or not self.elixir_wait_bias
        ):
            raise ValueError("Holding prior v2 requires explicit core/tower IDs and strength")
        if not math.isfinite(self.elixir_wait_bias) or self.elixir_wait_bias < 0:
            raise ValueError("Elixir WAIT bias must be finite and nonnegative")
        if not math.isfinite(self.elixir_hold_min_cost) or not 0 < self.elixir_hold_min_cost <= 10:
            raise ValueError("Elixir hold minimum cost must be in (0, 10]")
        if self.elixir_wait_bias and self.representation_version != 2:
            raise ValueError("Elixir holding prior requires representation v2")
        object.__setattr__(self, "entity_fields", tuple(self.entity_fields))
        object.__setattr__(self, "header_fields", tuple(self.header_fields))
        if self.representation_version not in (1, 2):
            raise ValueError("Unsupported representation version")
        if self.readout_version not in (1, 2):
            raise ValueError("Unsupported readout version")
        if self.readout_version == 2 and self.representation_version != 2:
            raise ValueError("Readout upgrade requires representation v2")
        if self.entity_pooling not in ("mean", "static1", "static4", "dynamic4"):
            raise ValueError("Unknown entity pooling ablation")
        if self.representation_version == 2:
            if len(self.entity_fields) != self.entity_feature_dim:
                raise ValueError("v2 requires the entity schema in its model config")
            if len(self.header_fields) != self.header_dim:
                raise ValueError("v2 requires the header schema in its model config")

    def for_v2(self, schema, pooling="dynamic4"):
        return replace(
            self,
            representation_version=2,
            entity_pooling=pooling,
            entity_fields=tuple(schema.entity_fields),
            header_fields=tuple(schema.header_fields),
            tile_query_residual=True,
            tile_head_fp32=True,
            spatial_fourier=True,
        )

    def inherit_representation(self, source):
        return replace(
            self,
            **{
                name: getattr(source, name)
                for name in (
                    "representation_version",
                    "entity_pooling",
                    "entity_fields",
                    "header_fields",
                    "tile_query_residual",
                    "tile_head_fp32",
                    "spatial_fourier",
                    "readout_version",
                    "frame_encoder_fp32",
                )
            },
        )

    @classmethod
    def preset(cls, name: str) -> ModelConfig:
        import yaml

        from cr_rl.config import ROOT

        raw = yaml.safe_load((ROOT / "configs/model.yaml").read_text())["presets"][name]
        return cls(**raw)


class EntityFrameEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.entity_in = nn.Linear(cfg.entity_feature_dim, cfg.entity_dim)
        layer = nn.TransformerEncoderLayer(
            cfg.entity_dim,
            cfg.entity_heads,
            4 * cfg.entity_dim,
            batch_first=True,
            norm_first=True,
            activation="gelu",
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.entity_layers, enable_nested_tensor=False)
        self.header = nn.Sequential(
            nn.Linear(cfg.header_dim, cfg.entity_dim),
            nn.GELU(),
            nn.Linear(cfg.entity_dim, cfg.entity_dim),
        )
        self.norm = nn.LayerNorm(cfg.entity_dim)
        if cfg.readout_version == 2:
            self.spatial_projection = nn.Linear(cfg.entity_dim, cfg.entity_dim, bias=False)
            # Preserve the pretrained spatial contribution at migration; its
            # scale and mixing can now adapt rather than being hard-coded.
            with torch.no_grad():
                self.spatial_projection.weight.copy_(0.02 * torch.eye(cfg.entity_dim))
        if cfg.representation_version == 2:
            self.category_fields = ("row", "kind", "state", "buff_0", "buff_1", "buff_2")
            self.category_scales = (cfg.vocab_size, 8, 16, 100, 100, 100)
            self.category_embeddings = nn.ModuleDict(
                {
                    "row": nn.Embedding(cfg.vocab_size + 1, cfg.entity_dim),
                    "kind": nn.Embedding(33, cfg.entity_dim),
                    "state": nn.Embedding(257, cfg.entity_dim),
                    "buff": nn.Embedding(1025, cfg.entity_dim),
                }
            )
            self.entity_indices = {
                name: cfg.entity_fields.index(name) for name in (*self.category_fields, "flags")
            }
            self.flag_projection = nn.Linear(16, cfg.entity_dim, bias=False)
            self.register_buffer("flag_bits", torch.arange(16), persistent=False)
            if cfg.entity_pooling != "mean":
                queries = 1 if cfg.entity_pooling == "static1" else 4
                self.pool_queries = nn.Parameter(torch.randn(1, queries, cfg.entity_dim) * 0.02)
                self.pool_attention = nn.MultiheadAttention(
                    cfg.entity_dim, cfg.entity_heads, batch_first=True
                )
                self.pool_projection = nn.Linear(queries * cfg.entity_dim, cfg.entity_dim)
                if cfg.entity_pooling == "dynamic4":
                    self.dynamic_queries = nn.Sequential(
                        nn.Linear(cfg.entity_dim, cfg.entity_dim),
                        nn.GELU(),
                        nn.Linear(cfg.entity_dim, queries * cfg.entity_dim),
                    )

    def forward(
        self,
        header: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        card_context=None,
        *,
        need_tokens: bool = True,
    ):
        if os.environ.get("CRRL_VARLEN_ENTITY", "1") != "0":
            from .entity_triton import can_use_varlen_entity, varlen_entity_frame_forward
            if can_use_varlen_entity(self, entities):
                return varlen_entity_frame_forward(
                    self, header, entities, entity_mask, card_context, need_tokens=need_tokens
                )
        w_dtype = self.entity_in.weight.dtype
        continuous = entities
        if self.cfg.representation_version == 2:
            continuous = entities.clone()
            continuous.index_fill_(-1, _field_indices(tuple(self.entity_indices.values()), entities.device), 0)
        # The adapter reuses the formerly zero instance-ID column for tactical slot
        # membership. Keep that metadata out of pretrained frame/critic projections.
        if self.cfg.entity_feature_dim == 34 or "id" in self.cfg.entity_fields:
            if continuous is entities:
                continuous = entities.clone()
            id_col = self.cfg.entity_fields.index("id") if "id" in self.cfg.entity_fields else 0
            continuous[..., id_col] = 0
        x = self.entity_in(continuous.to(w_dtype))
        if self.cfg.representation_version == 2:
            for name, scale in zip(self.category_fields, self.category_scales, strict=True):
                raw = entities[..., self.entity_indices[name]].float()
                ids = (raw * scale).round().long() + 1
                embedding = self.category_embeddings["buff" if name.startswith("buff_") else name]
                ids = torch.where((raw >= 0) & (ids < embedding.num_embeddings), ids, 0)
                x = x + embedding(ids).to(x.dtype)
            flags = (entities[..., self.entity_indices["flags"]].float() * 65535).round().long()
            bits = ((flags.unsqueeze(-1) >> self.flag_bits) & 1).to(w_dtype)
            x = x + self.flag_projection(bits).to(x.dtype)
        if self.cfg.spatial_fourier:
            if entities.shape[-1] < 6:
                raise ValueError("Spatial encoding requires pinned entity x/y fields 4 and 5")
            spatial = spatial_features(entities[..., 4:6].to(w_dtype), self.cfg.entity_dim).to(x.dtype)
            x = x + (
                self.spatial_projection(spatial)
                if self.cfg.readout_version == 2
                else 0.02 * spatial
            )
        x = self.encoder(x, src_key_padding_mask=~entity_mask.bool())
        header_state = self.header(header.to(w_dtype))
        if card_context is not None:
            header_state = header_state + card_context.to(header_state.dtype)
        if self.cfg.representation_version == 2 and self.cfg.entity_pooling != "mean":
            queries = self.pool_queries.expand(x.shape[0], -1, -1)
            if self.cfg.entity_pooling == "dynamic4":
                queries = queries + self.dynamic_queries(header_state).reshape_as(queries)
            pooled, _ = self.pool_attention(
                queries, x, x, key_padding_mask=~entity_mask.bool(), need_weights=False
            )
            pooled = self.pool_projection((pooled + queries).flatten(1))
        else:
            denom = entity_mask.sum(dim=1, keepdim=True).clamp_min(1)
            pooled = (x * entity_mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.norm(pooled + header_state), x


class HistoryEncoder(nn.Module):
    """History representation; inherited keys preserve architecture-v2 BC weights."""

    def __init__(self, cfg: ModelConfig, *, temporal_factory=None):
        super().__init__()
        self.cfg = cfg
        self.frame = EntityFrameEncoder(cfg)
        self.to_temporal = nn.Linear(cfg.entity_dim, cfg.temporal_dim)
        if temporal_factory is None:
            layer = nn.TransformerEncoderLayer(
                cfg.temporal_dim,
                cfg.temporal_heads,
                4 * cfg.temporal_dim,
                batch_first=True,
                norm_first=True,
                activation="gelu",
                dropout=0.0,
            )
            self.temporal = nn.TransformerEncoder(
                layer, cfg.temporal_layers, enable_nested_tensor=False
            )
            self.position = nn.Parameter(torch.zeros(1, cfg.context_len, cfg.temporal_dim))
        else:
            # Architecture-v3 supplies an episode-state core directly. Do not
            # allocate the legacy 16-layer trunk just to replace it afterwards.
            self.temporal = temporal_factory()
        # Hierarchical policy: select WAIT/card slot/ability, then a legal tile.
        self.card_embedding = nn.Embedding(cfg.vocab_size + 1, cfg.entity_dim)
        if cfg.representation_version == 1:
            self.deck_context = nn.Linear(cfg.entity_dim, cfg.temporal_dim, bias=False)
            self.seen_context = nn.Linear(cfg.entity_dim, cfg.temporal_dim, bias=False)
        if cfg.representation_version == 2:
            self.card_groups = tuple(
                tuple(i for i, field in enumerate(cfg.header_fields) if field == name)
                for name in (
                    "hand_card",
                    "next_card",
                    "deck",
                    "enemy_seen",
                    "pending_card",
                    "ability_champion",
                    "enemy_play_card",
                )
            )
            self.early_card_context = nn.Linear(
                len(self.card_groups) * cfg.entity_dim, cfg.entity_dim, bias=False
            )
            if cfg.readout_version == 2:
                self.ordered_card_context = nn.ModuleDict()
                for name, indices in zip(
                    (
                        "hand_card",
                        "next_card",
                        "deck",
                        "enemy_seen",
                        "pending_card",
                        "ability_champion",
                        "enemy_play_card",
                    ),
                    self.card_groups,
                    strict=True,
                ):
                    if name in {"hand_card", "pending_card", "ability_champion", "enemy_play_card"}:
                        projection = nn.Linear(
                            len(indices) * cfg.entity_dim, cfg.entity_dim, bias=False
                        )
                        nn.init.zeros_(projection.weight)
                        self.ordered_card_context[name] = projection

    def encode_frames(self, header, entities, entity_mask, *, need_tokens: bool = True):
        # A native-FP16 probe intentionally converts the whole module.  Do
        # not feed FP32 activations into FP16 weights just because the config
        # was trained with the optional FP32 encoder path.
        if self.cfg.frame_encoder_fp32 and self.frame.entity_in.weight.dtype == torch.float32:
            with torch.autocast(header.device.type, enabled=False):
                return self._encode_frames(header.float(), entities.float(), entity_mask, need_tokens=need_tokens)
        if self.frame.entity_in.weight.dtype in (torch.bfloat16, torch.float16):
            return self._encode_frames(header.float(), entities.float(), entity_mask, need_tokens=need_tokens)
        return self._encode_frames(
            header.to(self.frame.entity_in.weight.dtype),
            entities.to(self.frame.entity_in.weight.dtype),
            entity_mask,
            need_tokens=need_tokens,
        )

    def _encode_frames(self, header, entities, entity_mask, *, need_tokens: bool = True):
        card_context = None
        if self.cfg.representation_version == 2:
            summaries = []
            indices = _field_indices(tuple(i for group in self.card_groups for i in group), header.device)
            raw = header.index_select(-1, indices).float()
            ids = (raw * self.cfg.vocab_size).round().long() + 1
            valid = (raw >= 0) & (ids <= self.cfg.vocab_size)
            embedded = self.card_embedding(torch.where(valid, ids, 0)) * valid.unsqueeze(-1).to(self.card_embedding.weight.dtype)
            sizes = tuple(map(len, self.card_groups))
            for name, features, present in zip(
                (
                    "hand_card",
                    "next_card",
                    "deck",
                    "enemy_seen",
                    "pending_card",
                    "ability_champion",
                    "enemy_play_card",
                ),
                embedded.split(sizes, dim=-2),
                valid.split(sizes, dim=-1),
                strict=True,
            ):
                denom = present.sum(-1, keepdim=True).clamp_min(1).to(features.dtype)
                pooled = features.sum(-2) / denom
                if self.cfg.readout_version == 2 and name in self.ordered_card_context:
                    ordered = features.flatten(-2)
                    pooled = pooled + self.ordered_card_context[name](ordered.to(self.ordered_card_context[name].weight.dtype))
                summaries.append(pooled)
            cat_sum = torch.cat(summaries, dim=-1).to(self.early_card_context.weight.dtype)
            card_context = self.early_card_context(cat_sum)
            header = header.clone()
            header.index_fill_(-1, indices, 0)
        return self.frame(header, entities, entity_mask, card_context, need_tokens=need_tokens)

    def encode_history(
        self,
        header,
        entities,
        entity_mask,
        time_mask=None,
        target_index=-1,
        deck_card_ids=None,
        enemy_seen_card_ids=None,
        frame_indices=None,
    ):
        batch, steps, count, features = entities.shape
        target_index %= steps
        flat_header = header.reshape(batch * steps, -1)
        flat_entities = entities.reshape(batch * steps, count, features)
        flat_mask = entity_mask.reshape(batch * steps, count)
        if frame_indices is None:
            frame, entity_tokens = self.encode_frames(flat_header, flat_entities, flat_mask)
            current_entities = entity_tokens.reshape(batch, steps, count, -1)[:, target_index]
        else:
            # Reuse only inside this forward graph. Gather backward sums every
            # occurrence's gradient; nothing survives a parameter update.
            first, inverse = frame_indices
            frame, entity_tokens = self.encode_frames(
                flat_header[first], flat_entities[first], flat_mask[first]
            )
            frame = frame[inverse]
            current_entities = entity_tokens[inverse.reshape(batch, steps)[:, target_index]]
        context = self.encode_temporal(
            frame.reshape(batch, steps, -1),
            time_mask,
            target_index,
            deck_card_ids,
            enemy_seen_card_ids,
        )
        target_index %= steps
        return (
            context,
            current_entities,
            entity_mask[:, target_index].bool(),
        )

    def encode_temporal(
        self, frames, time_mask=None, target_index=-1, deck_card_ids=None, enemy_seen_card_ids=None
    ):
        steps = frames.shape[1]
        x = self.to_temporal(frames) + self.position[:, :steps]
        causal = torch.triu(torch.ones(steps, steps, device=x.device, dtype=torch.bool), diagonal=1)
        padding = ~time_mask.bool() if time_mask is not None else None
        if padding is not None:
            # Left-padded queries have no visible key under causal + padding masks.
            # Some inference kernels emit NaNs there, poisoning later layers even
            # though valid queries cannot attend to padding. Give only these dummy
            # queries one dummy key; valid queries retain the exact original mask.
            blocked = causal.unsqueeze(0) | padding.unsqueeze(1)
            blocked = blocked.clone()
            blocked[:, :, 0] &= ~blocked.all(dim=-1)
            causal = blocked.repeat_interleave(self.cfg.temporal_heads, dim=0)
        x = self.temporal(x, mask=causal)
        target_index %= steps
        context = x[:, target_index]
        late_context = (
            ()
            if self.cfg.representation_version == 2
            else (
                (deck_card_ids, self.deck_context),
                (enemy_seen_card_ids, self.seen_context),
            )
        )
        for ids, projection in late_context:
            if ids is not None:
                ids = ids.long()
                valid = ids >= 0
                embeddings = self.card_embedding((ids + 1).clamp(0, self.cfg.vocab_size))
                pooled = (embeddings * valid.unsqueeze(-1)).sum(dim=1)
                pooled = pooled / valid.sum(dim=1, keepdim=True).clamp_min(1)
                context = context + projection(pooled)
        return context


class ActorCritic(HistoryEncoder):
    """Architecture-v2 shared model, retained for BC and legacy PPO checkpoints."""

    def __init__(self, cfg: ModelConfig, *, temporal_factory=None):
        super().__init__(cfg, temporal_factory=temporal_factory)
        self.card_slot_embedding = nn.Parameter(torch.randn(1, 4, cfg.entity_dim) * 0.02)
        self.wait_actor = nn.Linear(cfg.temporal_dim, 1)
        self.slot_actor = nn.Sequential(
            nn.LayerNorm(cfg.temporal_dim + cfg.entity_dim),
            nn.Linear(cfg.temporal_dim + cfg.entity_dim, cfg.temporal_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim // 2, 1),
        )
        self.ability_actor = nn.Linear(cfg.temporal_dim, 2)
        self.tile_queries = nn.Parameter(torch.randn(1, 4, 18 * 32, cfg.entity_dim) * 0.02)
        grid = torch.arange(576)
        centers = torch.stack(((grid % 18 + 0.5) / 18, (grid // 18 + 0.5) / 32), -1)
        self.register_buffer(
            "tile_grid_features", spatial_features(centers, cfg.entity_dim), persistent=False
        )
        self.slot_embedding = nn.Parameter(torch.randn(1, 4, 1, cfg.entity_dim) * 0.02)
        self.tile_context = nn.Linear(cfg.temporal_dim, cfg.entity_dim)
        self.tile_cross_attention = nn.MultiheadAttention(
            cfg.entity_dim, cfg.entity_heads, batch_first=True
        )
        self.tile_actor = nn.Sequential(
            nn.LayerNorm(cfg.entity_dim),
            nn.Linear(cfg.entity_dim, cfg.entity_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.entity_dim // 2, 1),
        )
        if cfg.readout_version == 2:
            self.tile_spatial_projection = nn.Linear(cfg.entity_dim, cfg.entity_dim, bias=False)
            nn.init.eye_(self.tile_spatial_projection.weight)
            self.tile_spatial_norm = nn.LayerNorm(cfg.entity_dim)
            self.tile_film = nn.Linear(cfg.entity_dim, 2 * cfg.entity_dim)
            nn.init.zeros_(self.tile_film.weight)
            nn.init.zeros_(self.tile_film.bias)
            # Start with the exact old decoder, then learn how much normalized
            # spatial readout to use. This is an explicit migrated experiment.
            self.tile_spatial_gate = nn.Parameter(torch.zeros(()))
        self.critic = nn.Sequential(
            nn.Linear(cfg.temporal_dim, cfg.temporal_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim // 2, 1),
        )
        nn.init.normal_(self.wait_actor.weight, std=0.01)
        nn.init.zeros_(self.wait_actor.bias)
        self.holding_prior = ElixirHoldingPrior(cfg) if cfg.elixir_wait_bias else None
        # Keep the base actor order; optimizer migration also handles later decoder modules.
        self.wait_hand_gate = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.wait_hand_gate[-1].weight)
        nn.init.zeros_(self.wait_hand_gate[-1].bias)
        self.closed_loop_head = ClosedLoopMacroHead(cfg)
        fields = cfg.header_fields
        costs_at = tuple(i for i, name in enumerate(fields) if name == "hand_cost")
        if len(costs_at) == 4 and costs_at == tuple(range(costs_at[0], costs_at[0] + 4)):
            self._hand_cost_sel: slice | tuple[int, ...] | None = slice(costs_at[0], costs_at[0] + 4)
        elif len(costs_at) == 4:
            self._hand_cost_sel = costs_at
        else:
            self._hand_cost_sel = None
        self._elixir_idx: int | None = fields.index("elixir") if "elixir" in fields else None
        self._elixir_reserved_idx: int | None = (
            fields.index("elixir_reserved") if "elixir_reserved" in fields else None
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Additive zero-output gate / closed-loop head migrations for legacy checkpoints.
        own_sd = self.state_dict()
        missing_whg = not any(k.startswith("wait_hand_gate.") for k in state_dict)
        missing_clh = not any(k.startswith("closed_loop_head.") for k in state_dict)
        clh_tac_keys = [
            k
            for k in own_sd
            if k.startswith(
                (
                    "closed_loop_head.tactical_direct.",
                    "closed_loop_head.tactical_mlp.",
                    "closed_loop_head.splash_tile_scale",
                )
            )
        ]
        missing_clh_tac = (not missing_clh) and any(k not in state_dict for k in clh_tac_keys)
        if missing_whg or missing_clh or missing_clh_tac:
            state_dict = dict(state_dict)
            if missing_whg:
                self.wait_hand_gate[0].reset_parameters()
                nn.init.zeros_(self.wait_hand_gate[-1].weight)
                nn.init.zeros_(self.wait_hand_gate[-1].bias)
                state_dict.update({k: v for k, v in self.state_dict().items() if k.startswith("wait_hand_gate.")})
            if missing_clh:
                self.closed_loop_head.reset_zero_residual_parameters()
                state_dict.update({k: v for k, v in self.state_dict().items() if k.startswith("closed_loop_head.")})
            elif missing_clh_tac:
                self.closed_loop_head.reset_tactical_skip_parameters()
                cur_sd = self.state_dict()
                for k in clh_tac_keys:
                    if k not in state_dict:
                        state_dict[k] = cur_sd[k]
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def row_embedding_module(self):
        cat_embs = getattr(self.frame, "category_embeddings", None)
        if cat_embs is not None and "row" in cat_embs:
            return cat_embs["row"]
        return None

    def closed_loop_eager(self, entities, entity_mask, token, hands, *, real_frames=None):
        """Microbatched frame-local tactical cross-attention & coarse spatial field."""
        total = entities.shape[0]
        row_emb = self.row_embedding_module()
        cap = 2048 if torch.is_grad_enabled() else 8192
        chunk = max(64, min(int(getattr(self, "frame_microbatch", 512)), cap))
        if real_frames is not None:
            valid_idx = real_frames.bool().nonzero().flatten()
            n_val = int(valid_idx.numel())
            if n_val == 0:
                return (
                    entities.new_zeros((total, 4, self.closed_loop_head.TACTICAL_DIM), dtype=torch.float32),
                    entities.new_zeros((total, self.closed_loop_head.BOARD_SP_DIM, 576), dtype=torch.float32),
                )
            if n_val == total and total <= chunk:
                return self._activation_forward(
                    self.closed_loop_head.eager_board_features, entities, entity_mask, token, hands, row_emb
                )
            st_parts, bs_parts = [], []
            for s in range(0, n_val, chunk):
                r = valid_idx[s : s + chunk]
                st_sub, bs_sub = self._activation_forward(
                    self.closed_loop_head.eager_board_features,
                    entities[r],
                    entity_mask[r],
                    token[r],
                    hands[r],
                    row_emb,
                )
                st_parts.append(st_sub)
                bs_parts.append(bs_sub)
            st_all = st_parts[0] if len(st_parts) == 1 else torch.cat(st_parts, dim=0)
            bs_all = bs_parts[0] if len(bs_parts) == 1 else torch.cat(bs_parts, dim=0)
            slot_tac = entities.new_zeros((total, 4, self.closed_loop_head.TACTICAL_DIM), dtype=torch.float32).index_copy(
                0, valid_idx, st_all
            )
            board_sp = entities.new_zeros(
                (total, self.closed_loop_head.BOARD_SP_DIM, 576), dtype=torch.float32
            ).index_copy(0, valid_idx, bs_all)
            return slot_tac, board_sp
        if total <= chunk:
            return self._activation_forward(
                self.closed_loop_head.eager_board_features, entities, entity_mask, token, hands, row_emb
            )
        st_parts, bs_parts = [], []
        for s in range(0, total, chunk):
            e = min(total, s + chunk)
            st_sub, bs_sub = self._activation_forward(
                self.closed_loop_head.eager_board_features,
                entities[s:e],
                entity_mask[s:e],
                token[s:e],
                hands[s:e],
                row_emb,
            )
            st_parts.append(st_sub)
            bs_parts.append(bs_sub)
        return torch.cat(st_parts, dim=0), torch.cat(bs_parts, dim=0)

    def wait_hand_residual(self, header, slots, hands):
        cost_sel = getattr(self, "_hand_cost_sel", None)
        elixir_idx = getattr(self, "_elixir_idx", None)
        if cost_sel is None or elixir_idx is None:
            return slots.new_zeros(*slots.shape[:-1], 1)
        present = hands >= 0
        available = header[..., elixir_idx].float() * 10
        res_idx = getattr(self, "_elixir_reserved_idx", None)
        if res_idx is not None:
            available = available - header[..., res_idx].float().clamp_min(0) * 10
        costs = header[..., cost_sel].float() * 10
        known = present & (costs >= 0)
        deficit = ((costs - available[..., None]).clamp(0, 10) / 10).masked_fill(~known, 0)
        affordable = (known & (costs <= available[..., None] + 1e-5)).float()
        features = torch.cat((slots.detach().float().masked_fill(~present, 0), deficit, affordable), -1)
        return self.wait_hand_gate(features.to(self.wait_hand_gate[0].weight.dtype))

    def forward(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask=None,
        time_mask=None,
        target_index=-1,
        hand_card_ids=None,
        deck_card_ids=None,
        enemy_seen_card_ids=None,
        compute_value=True,
        encoded_history=None,
        frame_indices=None,
    ):
        """Encode a history window and emit one action distribution for its final frame."""
        batch = entities.shape[0]
        if encoded_history is not None:
            if frame_indices is not None:
                raise ValueError("Frozen history and training frame indices are mutually exclusive")
            if self.training or torch.is_grad_enabled():
                raise ValueError("Cached history is only valid for frozen inference")
            context, current_entities, current_entity_mask = encoded_history
        else:
            context, current_entities, current_entity_mask = self.encode_history(
                header,
                entities,
                entity_mask,
                time_mask,
                target_index,
                deck_card_ids,
                enemy_seen_card_ids,
                frame_indices,
            )
        if hand_card_ids is None:
            hand_card_ids = torch.full((batch, 4), -1, dtype=torch.long, device=context.device)
        card_indices = (hand_card_ids.long() + 1).clamp(0, self.cfg.vocab_size)
        card_features = self.card_embedding(card_indices) + self.card_slot_embedding
        context_slots = context.unsqueeze(1).expand(-1, 4, -1)
        slot_logits = self.slot_actor(torch.cat((context_slots, card_features), dim=-1)).squeeze(-1)
        if legal_action_mask is None:
            legal_action_mask = torch.ones(
                batch, self.cfg.action_count, dtype=torch.bool, device=context.device
            )
        raw_cur_ent = entities if entities.ndim == 3 else entities[:, target_index % entities.shape[1]]
        slot_tac, board_sp = self.closed_loop_eager(
            raw_cur_ent, current_entity_mask, current_entities, hand_card_ids
        )
        tile_leg_cur = legal_action_mask[:, 1:2305].reshape(batch, 4, 576)
        d_slots, d_wait, z_coarse = self.closed_loop_head.macro_and_coarse_tiles(
            context, card_features, slot_tac, board_sp, hand_card_ids, tile_leg_cur
        )
        slot_logits = slot_logits.float() + d_slots
        current_header = header if header.ndim == 2 else header[:, target_index % header.shape[1]]
        wait = self.wait_actor(context).float() + self.wait_hand_residual(current_header, slot_logits, hand_card_ids).float() + d_wait
        card_logits = torch.cat((wait, slot_logits, self.ability_actor(context).float()), dim=-1)
        if self.holding_prior is not None:
            current_header = (
                header if header.ndim == 2 else header[:, target_index % header.shape[1]]
            )
            raw_current_entities = (
                entities if entities.ndim == 3 else entities[:, target_index % entities.shape[1]]
            )
            current_mask = (
                entity_mask
                if entity_mask.ndim == 2
                else entity_mask[:, target_index % entity_mask.shape[1]]
            )
            if self.cfg.holding_prior_version == 2:
                card_logits = card_logits.float() + self.holding_prior.action_bias(
                    current_header, raw_current_entities, current_mask, legal_action_mask
                )
            else:
                bias = self.holding_prior(current_header, raw_current_entities, current_mask)
                card_logits = torch.cat(
                    (card_logits[..., :1].float() + bias[:, None], card_logits[..., 1:].float()), -1
                )
        tile_logits = self.placement_logits(
            context, current_entities, current_entity_mask, card_features
        ).float() + z_coarse
        joint_log_probs = self._joint_log_probs(card_logits, tile_logits, legal_action_mask,
            hand_present_mask=(hand_card_ids >= 0) if self.cfg.reserve_to_wait else None)
        value = self.critic(context).squeeze(-1) if compute_value else context.new_zeros(batch)
        return joint_log_probs, value

    def placement_logits(self, context, entities, entity_mask, card_features):
        # Keep the explicit FP32 tile path for mixed precision, but allow a
        # genuinely converted FP16 module to execute the head in FP16.
        if self.cfg.tile_head_fp32 and self.tile_context.weight.dtype == torch.float32:
            with torch.autocast(device_type=context.device.type, enabled=False):
                return self._placement_logits(
                    context.float(), entities.float(), entity_mask, card_features.float()
                )
        return self._placement_logits(context, entities, entity_mask, card_features)

    def _placement_logits(self, context, entities, entity_mask, card_features):
        batch = context.shape[0]
        queries = self.tile_queries.expand(batch, -1, -1, -1)
        queries = (
            queries
            + self.slot_embedding
            + card_features[:, :, None, :]
            + self.tile_context(context)[:, None, None, :]
        )
        if self.cfg.spatial_fourier:
            queries = queries + 0.02 * self.tile_grid_features[None, None].to(queries.dtype)
        if self.cfg.readout_version == 2:
            spatial = self.tile_queries + 0.02 * self.tile_grid_features[None, None]
            normalized = self.tile_spatial_norm(
                self.tile_queries
                + self.tile_spatial_projection(self.tile_grid_features)[None, None]
            )
            conditioning = card_features + self.tile_context(context)[:, None]
            gamma, beta = self.tile_film(conditioning).chunk(2, dim=-1)
            modulated = normalized * (1 + gamma[:, :, None]) + beta[:, :, None]
            queries = queries + self.tile_spatial_gate.tanh() * (modulated - spatial)
        queries = queries.reshape(batch, 4 * 576, -1)
        tile_features, _ = self.tile_cross_attention(
            queries,
            entities,
            entities,
            key_padding_mask=~entity_mask,
            need_weights=False,
        )
        if self.cfg.tile_query_residual:
            tile_features = tile_features + queries
        return self.tile_actor(tile_features).squeeze(-1).reshape(batch, 4, 576)

    @staticmethod
    def _joint_log_probs(
        card_logits: torch.Tensor, tile_logits: torch.Tensor, legal: torch.Tensor, *,
        hand_present_mask: torch.Tensor | None = None,
        detach_reserved: bool = False,
    ) -> torch.Tensor:
        """Compose log p(slot) + log p(tile|slot) in the simulator's flat action codec."""
        # The policy body may run in native FP16 on Volta.  Keep the
        # probability boundary in FP32: ``-1e9`` is not representable in
        # FP16, and masked log-softmax/ratio/KL calculations are numerically
        # sensitive.  This does not move the model back to FP32; it only
        # protects the action distribution and PPO scalar calculations.
        card_logits = card_logits.float()
        tile_logits = tile_logits.float()
        if legal.shape[-1] < 2307:
            raise ValueError("Action mask is shorter than WAIT + four tile grids + two abilities")
        tile_legal = legal[..., 1:2305].reshape(*legal.shape[:-1], 4, 576)
        card_legal = torch.cat(
            (legal[..., :1], tile_legal.any(dim=-1), legal[..., 2305:2307]), dim=-1
        )
        if not (legal.is_cuda and torch.cuda.is_current_stream_capturing()) and not torch.all(card_legal.any(dim=-1)):
            raise ValueError("Every state must have at least one legal action (WAIT)")
        compete = card_legal
        reserved = None
        if hand_present_mask is not None:
            compete = torch.cat((legal[..., :1], (hand_present_mask.bool() & legal[..., :1]) | card_legal[..., 1:5],
                                 legal[..., 2305:2307]), -1)
            reserved = hand_present_mask.bool() & ~card_legal[..., 1:5] & legal[..., :1]
            if detach_reserved and torch.is_grad_enabled():
                slots_eff = torch.where(reserved, card_logits[..., 1:5].detach(), card_logits[..., 1:5])
                card_logits = torch.cat((card_logits[..., :1], slots_eff, card_logits[..., 5:7]), dim=-1)
        card_logp = torch.log_softmax(card_logits.masked_fill(~compete, -1e9), dim=-1)
        if reserved is not None:
            wait = torch.cat((card_logp[..., :1],
                card_logp[..., 1:5].masked_fill(~reserved, float("-inf"))), -1).logsumexp(-1, keepdim=True)
            card_logp = torch.cat((wait, card_logp[..., 1:5].masked_fill(reserved, -1e9),
                                  card_logp[..., 5:7]), -1)
        tile_logp = torch.log_softmax(tile_logits.masked_fill(~tile_legal, -1e9), dim=-1)
        tile_logp = tile_logp.masked_fill(~tile_legal, -1e9)
        placement_logp = (card_logp[..., 1:5].unsqueeze(-1) + tile_logp).flatten(-2)
        return torch.cat((card_logp[..., :1], placement_logp, card_logp[..., 5:7]), dim=-1).masked_fill(~legal, -1e9)

    @staticmethod
    def masked_categorical(log_probs: torch.Tensor):
        """Build a distribution from already-normalised joint action log probabilities."""
        return torch.distributions.Categorical(logits=log_probs)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ActorPolicy(ActorCritic):
    """Deployable policy with no value parameters or value computation.

    The second tuple item is a zero placeholder for legacy sampling callers;
    training must obtain real values from HistoryValueNetwork.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        del self.critic

    def forward(self, *args, **kwargs):
        kwargs["compute_value"] = False
        return super().forward(*args, **kwargs)

    @classmethod
    def from_shared(cls, model: ActorCritic):
        actor = cls(model.cfg).to(next(model.parameters()).device)
        actor.load_state_dict(
            {k: v for k, v in model.state_dict().items() if not k.startswith("critic.")},
            strict=True,
        )
        return actor


class HistoryValueNetwork(HistoryEncoder):
    """Independent Transformer critic; no parameters are shared with the actor."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.critic = nn.Sequential(
            nn.Linear(cfg.temporal_dim, cfg.temporal_dim // 2),
            nn.GELU(),
            nn.Linear(cfg.temporal_dim // 2, 1),
        )

    def initialize_encoder(self, actor: ActorCritic) -> dict:
        source = actor.state_dict()
        own = self.state_dict()
        copied = {
            k: source[k]
            for k in own
            if not k.startswith("critic.") and k in source and source[k].shape == own[k].shape
        }
        self.load_state_dict(copied, strict=False)
        return {
            "encoder_tensors_copied": len(copied),
            "encoder_parameters_copied": sum(v.numel() for v in copied.values()),
            "value_head_initialized_from_bc": False,
        }

    def forward(
        self,
        header,
        entities,
        entity_mask,
        legal_action_mask=None,
        time_mask=None,
        target_index=-1,
        hand_card_ids=None,
        deck_card_ids=None,
        enemy_seen_card_ids=None,
        frame_indices=None,
    ):
        context, _, _ = self.encode_history(
            header,
            entities,
            entity_mask,
            time_mask,
            target_index,
            deck_card_ids,
            enemy_seen_card_ids,
            frame_indices,
        )
        return self.critic(context).squeeze(-1)
