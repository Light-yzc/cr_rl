"""Causal matrix-delta memory interleaved with full-history grouped attention.

This is an independent temporal core, not a checkpoint-compatible replacement
for the windowed Transformer. KDA matrix arithmetic and normalization accumulate
in FP32 even when projections, activations and the GQA KV cache use FP16. The
implementation uses ordinary PyTorch operations and has no Triton/FLA dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .gqa_triton import append_step

from .kda_triton import (
    TRITON_AVAILABLE,
    triton_inv_unit_lower_tri,
    triton_kda_chunk_state,
    triton_kda_intra_chunk,
    triton_kda_step,
    triton_projected_kda_step,
)


@dataclass(frozen=True)
class StateTemporalConfig:
    width: int = 768
    heads: int = 12
    kv_heads: int = 3
    head_dim: int = 64
    pattern: tuple[str, ...] = ("kda", "kda", "kda", "gqa") * 2
    ffn_multiplier: float = 8 / 3
    chunk_size: int = 32
    cache_initial_capacity: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    def __post_init__(self):
        if min(self.width, self.heads, self.kv_heads, self.head_dim) <= 0:
            raise ValueError("Temporal dimensions must be positive")
        if self.width != self.heads * self.head_dim:
            raise ValueError("width must equal heads * head_dim")
        if self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("GQA requires heads divisible by kv_heads and even head_dim")
        if not self.pattern or any(p not in ("kda", "gqa") for p in self.pattern):
            raise ValueError("pattern must contain kda and/or gqa blocks")
        if self.chunk_size <= 0 or self.cache_initial_capacity <= 0:
            raise ValueError("chunk size and cache initial capacity must be positive")
        if self.ffn_multiplier <= 0 or self.rope_theta <= 0 or self.norm_eps <= 0:
            raise ValueError("FFN multiplier, RoPE theta and norm epsilon must be positive")


@dataclass
class KDAState:
    matrix: torch.Tensor  # [batch, heads, key_dim, value_dim], always FP32

    def detach(self) -> KDAState:
        return KDAState(self.matrix.detach())


@dataclass
class GQAState:
    key: torch.Tensor  # [batch, kv_heads, allocated_capacity, head_dim]
    value: torch.Tensor

    def detach(self) -> GQAState:
        return GQAState(self.key.detach(), self.value.detach())


@dataclass
class TemporalState:
    layers: list[KDAState | GQAState]
    positions: torch.Tensor  # Valid token count per independent stream.
    length_bound: int = 0  # CPU upper bound, avoids a GPU max().item() each step.

    def detach(self) -> TemporalState:
        """Keep all history, but truncate gradients at this chunk boundary."""
        return TemporalState([s.detach() for s in self.layers], self.positions.detach(), self.length_bound)

    def reset(self, mask: torch.Tensor | None = None) -> TemporalState:
        """Clear selected streams; their stale KV storage is never read again.

        A reset does not mutate the supplied state. New state is required for each
        environment, seat and model; this helper only supports batched resets.
        """
        if mask is None:
            mask = torch.ones_like(self.positions, dtype=torch.bool)
            bound = 0
        else:
            mask = mask.to(device=self.positions.device, dtype=torch.bool)
            if mask.shape != self.positions.shape:
                raise ValueError("reset mask must have shape [batch]")
            bound = self.length_bound
        layers = []
        for state in self.layers:
            if isinstance(state, KDAState):
                layers.append(KDAState(state.matrix * (~mask)[:, None, None, None]))
            else:
                # Positions define the only accessible KV prefix. Keeping the
                # allocation also avoids an allocation on each episode reset.
                layers.append(state)
        return TemporalState(layers, self.positions.masked_fill(mask, 0), bound)


def _check_kda_inputs(q, k, v, log_decay, beta, state, time_mask):
    if q.ndim != 4 or k.shape != q.shape or log_decay.shape != q.shape:
        raise ValueError("KDA q, k and log_decay must be [batch, heads, time, key_dim]")
    if v.shape[:3] != q.shape[:3] or beta.shape != q.shape[:3]:
        raise ValueError("KDA value/beta dimensions do not match q")
    expected = (q.shape[0], q.shape[1], q.shape[-1], v.shape[-1])
    if state is not None and state.shape != expected:
        raise ValueError("KDA initial matrix shape does not match q/value dimensions")
    if time_mask is not None and time_mask.shape != (q.shape[0], q.shape[2]):
        raise ValueError("KDA time mask must be [batch, time]")


def _prepare_kda(q, k, v, log_decay, beta, state, time_mask):
    _check_kda_inputs(q, k, v, log_decay, beta, state, time_mask)
    q, k, v, log_decay, beta = (t.float() for t in (q, k, v, log_decay, beta))
    if state is None:
        state = q.new_zeros(q.shape[0], q.shape[1], q.shape[-1], v.shape[-1])
    else:
        state = state.float()
    if time_mask is not None:
        valid = time_mask[:, None, :, None].to(device=q.device, dtype=torch.bool)
        # Padding neither forgets nor writes memory and produces zero output.
        q = q.masked_fill(~valid, 0)
        k = k.masked_fill(~valid, 0)
        v = v.masked_fill(~valid, 0)
        log_decay = log_decay.masked_fill(~valid, 0)
        beta = beta.masked_fill(~valid.squeeze(-1), 0)
    return q, k, v, log_decay, beta, state


def kda_recurrent(q, k, v, log_decay, beta, state=None, time_mask=None):
    """Reference FP32 matrix-delta recurrence; q/k are already normalized.

    S_bar = diag(exp(log_decay)) S
    S = S_bar + beta k (v - S_bar.T k).T; output = S.T q.
    The function is differentiable through every time step and initial matrix.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _kda_recurrent_fp32(q, k, v, log_decay, beta, state, time_mask)


def _kda_recurrent_fp32(q, k, v, log_decay, beta, state, time_mask):
    q, k, v, log_decay, beta, state = _prepare_kda(
        q, k, v, log_decay, beta, state, time_mask
    )
    steps = q.shape[2]
    if steps == 0:
        return v[:, :, :0], state
    if steps == 1:
        if (
            TRITON_AVAILABLE
            and q.is_cuda
            and not torch.is_grad_enabled()
            and q.shape[-1] == 64
            and v.shape[-1] == 64
        ):
            out0, state = triton_kda_step(
                q[:, :, 0], k[:, :, 0], v[:, :, 0], log_decay[:, :, 0], beta[:, :, 0], state
            )
            return out0.unsqueeze(2), state
        decayed = state * log_decay[:, :, 0].exp().unsqueeze(-1)
        k0 = k[:, :, 0]
        predicted = torch.matmul(k0.unsqueeze(-2), decayed).squeeze(-2)
        residual = beta[:, :, 0, None] * (v[:, :, 0] - predicted)
        state = decayed + k0.unsqueeze(-1) * residual.unsqueeze(-2)
        out0 = torch.matmul(q[:, :, 0].unsqueeze(-2), state).squeeze(-2)
        return out0.unsqueeze(2), state
    outputs = []
    for t in range(steps):
        decayed = state * log_decay[:, :, t].exp().unsqueeze(-1)
        kt = k[:, :, t]
        predicted = torch.matmul(kt.unsqueeze(-2), decayed).squeeze(-2)
        residual = beta[:, :, t, None] * (v[:, :, t] - predicted)
        state = decayed + kt.unsqueeze(-1) * residual.unsqueeze(-2)
        outputs.append(torch.matmul(q[:, :, t].unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outputs, dim=2), state


def _inv_unit_lower_tri(lower: torch.Tensor) -> torch.Tensor:
    """Exact inverse of (I + lower) for strictly lower-triangular [..., L, L] via recursive block merge."""
    L = lower.shape[-1]
    if L == 1:
        return torch.ones_like(lower)
    pow2 = 1 << (L - 1).bit_length()
    if pow2 != L:
        pad = pow2 - L
        lower = F.pad(lower, (0, pad, 0, pad))
    lead = lower.shape[:-2]
    n2 = pow2 // 2
    diag2 = lower.reshape(*lead, n2, 2, n2, 2).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    inv = torch.eye(2, dtype=lower.dtype, device=lower.device) - diag2
    b = 2
    while b < pow2:
        nb = pow2 // (2 * b)
        diag_2b = lower.reshape(*lead, nb, 2, b, nb, 2, b).diagonal(dim1=-6, dim2=-3).movedim(-1, -5)
        B = diag_2b[..., 1, :, 0, :]
        inv_pairs = inv.reshape(*lead, nb, 2, b, b)
        D1 = inv_pairs[..., 0, :, :]
        D2 = inv_pairs[..., 1, :, :]
        off = -torch.matmul(torch.matmul(D2, B), D1)
        zeros = torch.zeros_like(D1)
        inv = torch.cat((torch.cat((D1, zeros), dim=-1), torch.cat((off, D2), dim=-1)), dim=-2)
        b *= 2
    inv = inv.squeeze(-3)
    return inv[..., :L, :L] if pow2 != L else inv


def _kda_chunk_wy_fp32(q, k, v, log_decay, beta, state, chunk_size):
    """Exact parallel WY + block-inversion KDA rule (eliminates 5D [B,H,L,L,K] tensor & cuSOLVER)."""
    B, H, T, K = q.shape
    V = v.shape[-1]
    if T == 0:
        return v[:, :, :0], state
    rem = T % chunk_size
    pad = (chunk_size - rem) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
    N = (T + pad) // chunk_size
    L = chunk_size
    dc = log_decay.reshape(B, H, N, L, K)
    # Guard shifted-exponent range: exp(+-20) = 4.85e8 (products <= 2.4e17, zero FP32 overflow).
    if bool(((dc.sum(dim=-2) < -40.0).any() | (dc > 0.0).any()).item()):
        return None
    qc = q.reshape(B, H, N, L, K)
    kc = k.reshape(B, H, N, L, K)
    vc = v.reshape(B, H, N, L, V)
    bc = beta.reshape(B, H, N, L)

    cumulative = dc.cumsum(dim=-2)
    shift = (cumulative[..., -1:, :] * 0.5).detach()
    ep = (cumulative - shift).exp()
    em = (shift - cumulative).exp()
    kc_em_t = (kc * em).transpose(-1, -2)

    causal = torch.ones(L, L, dtype=torch.bool, device=q.device).tril()
    key_interaction = torch.matmul(kc * ep, kc_em_t)
    lower = (bc.unsqueeze(-1) * key_interaction).tril(diagonal=-1)
    A_inv = _inv_unit_lower_tri(lower)

    cum_exp = cumulative.exp()
    k_scaled = kc * cum_exp
    q_scaled = qc * cum_exp
    U = torch.matmul(A_inv, bc.unsqueeze(-1) * vc)
    P = torch.matmul(A_inv, bc.unsqueeze(-1) * k_scaled)

    final_decay = cumulative[..., -1, :]
    final_decay_exp = final_decay.exp().unsqueeze(-1)
    decayed_keys_t = (kc * (final_decay.unsqueeze(-2) - cumulative).clamp_max(0).exp()).transpose(-1, -2)

    states_list = []
    writes_list = []
    cur = state
    for c in range(N):
        states_list.append(cur)
        w_c = U[:, :, c] - torch.matmul(P[:, :, c], cur)
        writes_list.append(w_c)
        cur = cur * final_decay_exp[:, :, c] + torch.matmul(decayed_keys_t[:, :, c], w_c)

    states_all = torch.stack(states_list, dim=2)
    writes_all = torch.stack(writes_list, dim=2)
    read_weights = torch.matmul(qc * ep, kc_em_t).masked_fill(~causal, 0.0)
    output = torch.matmul(q_scaled, states_all) + torch.matmul(read_weights, writes_all)
    return output.reshape(B, H, N * L, V)[:, :, :T], cur


def _kda_chunk_triton_fp32(q, k, v, log_decay, beta, state, chunk_size):
    """Exact fused Triton KDA chunk rule (L=32, K=64, V=64): zero 5D HBM, overflow-proof for any decay <= 0."""
    B, H, T, K = q.shape
    V = v.shape[-1]
    if T == 0:
        return v[:, :, :0], state
    rem = T % chunk_size
    pad = (chunk_size - rem) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
        beta = F.pad(beta, (0, pad))
    N = (T + pad) // chunk_size
    L = chunk_size
    qc = q.reshape(B, H, N, L, K)
    kc = k.reshape(B, H, N, L, K)
    vc = v.reshape(B, H, N, L, V)
    dc = log_decay.reshape(B, H, N, L, K)
    bc = beta.reshape(B, H, N, L)

    cumulative = dc.cumsum(dim=-2)
    kk, qk = triton_kda_intra_chunk(qc, kc, cumulative)
    lower = bc.unsqueeze(-1) * kk
    if L == 32 and lower.is_cuda and TRITON_AVAILABLE:
        A_inv = triton_inv_unit_lower_tri(lower)
    else:
        A_inv = _inv_unit_lower_tri(lower)

    cum_exp = cumulative.exp()
    k_scaled = kc * cum_exp
    q_scaled = qc * cum_exp
    U = torch.matmul(A_inv, bc.unsqueeze(-1) * vc)
    P = torch.matmul(A_inv, bc.unsqueeze(-1) * k_scaled)

    final_decay = cumulative[..., -1, :]
    final_decay_exp = final_decay.exp()
    decayed_keys_t = (kc * (final_decay.unsqueeze(-2) - cumulative).clamp_max(0).exp()).transpose(-1, -2)

    states_all, writes_all, cur = triton_kda_chunk_state(U, P, decayed_keys_t, final_decay_exp, state)
    output = torch.matmul(q_scaled, states_all) + torch.matmul(qk, writes_all)
    return output.reshape(B, H, N * L, V)[:, :, :T], cur


def kda_chunk(
    q,
    k,
    v,
    log_decay,
    beta,
    state=None,
    time_mask=None,
    chunk_size=32,
    checkpoint_chunks=False,
    *,
    nonpositive_decay: bool = False,
):
    """Exact block-parallel delta rule using a lower-triangular solve.

    Within a chunk, residual writes solve (I + C) e = beta (v - k A S0),
    where C[t,j] = beta[t] <k[t], A[t]/A[j] k[j]> for j<t. Decay
    ratios are computed in log space only in the forward direction, avoiding
    division by underflowed products. Chunk boundaries retain the full matrix
    graph; callers can explicitly detach the returned state for truncated BPTT.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _kda_chunk_fp32(
            q,
            k,
            v,
            log_decay,
            beta,
            state,
            time_mask,
            chunk_size,
            checkpoint_chunks,
            nonpositive_decay=nonpositive_decay,
        )


def _kda_chunk_fp32(
    q,
    k,
    v,
    log_decay,
    beta,
    state,
    time_mask,
    chunk_size,
    checkpoint_chunks=False,
    *,
    nonpositive_decay: bool = False,
):
    if chunk_size <= 0:
        raise ValueError("KDA chunk_size must be positive")
    q, k, v, log_decay, beta, state = _prepare_kda(
        q, k, v, log_decay, beta, state, time_mask
    )
    if not (checkpoint_chunks and torch.is_grad_enabled()):
        if (
            TRITON_AVAILABLE
            and q.is_cuda
            and chunk_size == 32
            and q.shape[-1] == 64
            and v.shape[-1] == 64
            and (nonpositive_decay or not bool((log_decay > 0.0).any().item()))
        ):
            return _kda_chunk_triton_fp32(q, k, v, log_decay, beta, state, chunk_size)
        wy = _kda_chunk_wy_fp32(q, k, v, log_decay, beta, state, chunk_size)
        if wy is not None:
            return wy
    outputs = []
    for start in range(0, q.shape[2], chunk_size):
        stop = min(start + chunk_size, q.shape[2])
        qc, kc, vc = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
        bc = beta[:, :, start:stop]
        if checkpoint_chunks and torch.is_grad_enabled():
            output, state = checkpoint(_kda_block, qc, kc, vc,
                log_decay[:, :, start:stop], bc, state, use_reentrant=False)
        else:
            output, state = _kda_block(qc, kc, vc, log_decay[:, :, start:stop], bc, state)
        outputs.append(output)
    return (torch.cat(outputs, dim=2) if outputs else v[:, :, :0]), state


def _kda_block(qc, kc, vc, decay, bc, state):
    cumulative = decay.cumsum(dim=2)
    length = qc.shape[2]
    causal = torch.ones(length, length, dtype=torch.bool, device=qc.device).tril()
    # [batch, heads, query_time, write_time, key_dim]. Upper triangle
    # is explicitly zero; clamp prevents overflow before applying its mask.
    ratio = (cumulative.unsqueeze(-2) - cumulative.unsqueeze(-3)).clamp_max(0).exp()
    ratio = ratio * causal[None, None, :, :, None]
    key_interaction = (kc.unsqueeze(-2) * kc.unsqueeze(-3) * ratio).sum(-1)
    lower = (bc.unsqueeze(-1) * key_interaction).tril(diagonal=-1)
    identity = torch.eye(length, dtype=torch.float32, device=qc.device)
    initial_prediction = torch.matmul(kc * cumulative.exp(), state)
    rhs = bc.unsqueeze(-1) * (vc - initial_prediction)
    writes = torch.linalg.solve_triangular(identity + lower, rhs, upper=False, unitriangular=True)
    read_weights = (qc.unsqueeze(-2) * kc.unsqueeze(-3) * ratio).sum(-1)
    output = torch.matmul(qc * cumulative.exp(), state) + torch.matmul(read_weights, writes)
    final_decay = cumulative[:, :, -1]
    decayed_keys = kc * (final_decay.unsqueeze(-2) - cumulative).clamp_max(0).exp()
    state = state * final_decay.exp().unsqueeze(-1) + torch.matmul(decayed_keys.transpose(-1, -2), writes)
    return output, state


class _RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        result = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (result * self.weight.float()).to(dtype)


class _KDALayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.decay = nn.Linear(cfg.width, cfg.width, bias=True)
        self.beta = nn.Linear(cfg.width, cfg.heads, bias=True)
        self.gate = nn.Linear(cfg.width, cfg.width, bias=False)
        self.output_norm = _RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.output = nn.Linear(cfg.width, cfg.width, bias=False)
        nn.init.constant_(self.decay.bias, -4.0)
        nn.init.zeros_(self.beta.bias)
        self.fuse_rollout_projections = os.environ.get("CRRL_KDA_FUSED_PROJECTIONS") == "1"
        self.fuse_rollout_step = os.environ.get("CRRL_KDA_FUSED_STEP") == "1"
        self._projection_cache = None

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._projection_cache = None

    def _packed_projections(self, x):
        layers = (self.qkv, self.decay, self.beta, self.gate)
        params = (self.qkv.weight, self.decay.weight, self.decay.bias,
                  self.beta.weight, self.beta.bias, self.gate.weight)
        # Frozen opponents and the learner share this inference path. Optimizer
        # steps and checkpoint loads invalidate the learner's cached packing.
        signature = tuple((id(p), p._version, p.device, p.dtype) for p in params)
        if self._projection_cache is None or self._projection_cache[0] != signature:
            weight = torch.cat([layer.weight for layer in layers])
            bias = torch.cat([layer.bias if layer.bias is not None
                              else layer.weight.new_zeros(layer.out_features) for layer in layers])
            self._projection_cache = (signature, weight, bias)
        _, weight, bias = self._projection_cache
        return F.linear(x, weight, bias)

    def forward(self, x, state, positions, time_mask, capacity, reference=False, fresh_prefix=False):
        batch, length, _ = x.shape
        packed = (self.fuse_rollout_projections and length == 1 and not reference
                  and not torch.is_grad_enabled() and not self.qkv.weight.is_inference())
        if packed:
            projected = self._packed_projections(x)
            if self.fuse_rollout_step and TRITON_AVAILABLE and x.is_cuda and self.cfg.head_dim == 64:
                output, matrix = triton_projected_kda_step(
                    projected, state.matrix, time_mask, self.output_norm.weight, self.cfg.norm_eps, x.dtype,
                )
                return self.output(output), KDAState(matrix)
            qkv, decay, beta_logits, gate = projected.split(
                (3*self.cfg.width, self.cfg.width, self.cfg.heads, self.cfg.width), dim=-1,
            )
        else:
            qkv = self.qkv(x)
        q, k, v = qkv.reshape(batch, length, 3, self.cfg.heads, self.cfg.head_dim).unbind(2)
        q = F.normalize(q.float(), dim=-1, eps=self.cfg.norm_eps).transpose(1, 2)
        k = F.normalize(k.float(), dim=-1, eps=self.cfg.norm_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        log_decay = -F.softplus((decay if packed else self.decay(x)).float()).reshape(
            batch, length, self.cfg.heads, self.cfg.head_dim
        ).transpose(1, 2)
        beta = (beta_logits if packed else self.beta(x)).float().sigmoid().transpose(1, 2)
        # Single-token inference is already a constant-size matrix update; a
        # one-by-one triangular solve would add unnecessary kernel launches.
        recurrent = reference or length == 1
        function = kda_recurrent if recurrent else kda_chunk
        kwargs = {} if recurrent else {
            "chunk_size": self.cfg.chunk_size,
            "checkpoint_chunks": bool(getattr(self, "gradient_checkpointing", False)),
            "nonpositive_decay": True,
        }
        output, matrix = function(q, k, v, log_decay, beta, state.matrix, time_mask, **kwargs)
        output = self.output_norm(output.transpose(1, 2)).reshape(batch, length, self.cfg.width)
        output = output * (gate if packed else self.gate(x)).float().sigmoid()
        return self.output(output.to(x.dtype)), KDAState(matrix)


class _GQALayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.query = nn.Linear(cfg.width, cfg.width, bias=False)
        self.fused_append = os.environ.get("CRRL_GQA_FUSED_APPEND") == "1"
        self.key_value = nn.Linear(cfg.width, 2 * cfg.kv_heads * cfg.head_dim, bias=False)
        self.output = nn.Linear(cfg.width, cfg.width, bias=False)
        self.register_buffer("inv_frequency", cfg.rope_theta ** (-torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim), persistent=False)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        # model.half() must not quantize RoPE frequencies before long-position
        # multiplication. Rebuild rather than upcasting an already rounded copy.
        self.inv_frequency = self.cfg.rope_theta ** (
            -torch.arange(0, self.cfg.head_dim, 2, dtype=torch.float32,
                          device=self.inv_frequency.device) / self.cfg.head_dim
        )
        return result

    def _rope(self, x, positions):
        angles = positions[:, None, :, None].float() * self.inv_frequency.float()[None, None, None]
        cosine, sine = angles.cos(), angles.sin()
        even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2).to(x.dtype)

    @staticmethod
    def _append(old, new, positions, mask, capacity):
        if old.dtype != new.dtype:
            old = old.to(dtype=new.dtype)
        if old.shape[2] < capacity:
            old = F.pad(old, (0, 0, 0, capacity - old.shape[2]))
        slots = torch.arange(capacity, device=old.device)
        # Remove storage past the old prefix, including a reset stream's stale
        # entries. scatter_add safely ignores repeated padded indices via zeros.
        old = old * (slots[None, None, :, None] < positions[:, None, None, None])
        indices = positions[:, None] + mask.long().cumsum(-1) - 1
        indices = indices.clamp_min(0)[:, None, :, None].expand_as(new)
        values = new * mask[:, None, :, None]
        return old.scatter_add(2, indices, values)

    def forward(self, x, state, positions, time_mask, capacity, reference=False, fresh_prefix=False):
        batch, length, _ = x.shape
        q = self.query(x).reshape(batch, length, self.cfg.heads, self.cfg.head_dim).transpose(1, 2)
        k, v = self.key_value(x).reshape(batch, length, 2, self.cfg.kv_heads, self.cfg.head_dim).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        token_positions = positions[:, None] + time_mask.long().cumsum(-1) - 1
        q = self._rope(q, token_positions.clamp_min(0))
        k = self._rope(k, token_positions.clamp_min(0))
        if (self.fused_append and length == 1 and x.is_cuda and TRITON_AVAILABLE
                and not torch.is_grad_enabled() and k.stride(-1) == v.stride(-1) == 1):
            key, value = append_step(state.key, state.value, k, v, positions, time_mask, capacity)
        else:
            key = self._append(state.key, k, positions, time_mask, capacity)
            value = self._append(state.value, v, positions, time_mask, capacity)
        slots = torch.arange(capacity, device=x.device)
        allowed = (slots[None, None, :] <= token_positions[:, :, None]) & time_mask[:, :, None]
        attention_key, attention_value = key, value
        if fresh_prefix and length > 1:
            # Whole-game prefill attends to actual tokens, not the power-of-two
            # streaming cache allocation. Keep the cache output for step parity.
            indices = torch.arange(length, device=x.device)
            allowed = ((indices[None, :] <= indices[:, None])[None]
                       & time_mask[:, :, None] & time_mask[:, None, :])
            attention_key, attention_value = k, v
        # Use native grouped-query SDPA (`enable_gqa=True`) to avoid 4x KV memory expansion on PyTorch 2.5+.
        repeats = self.cfg.heads // self.cfg.kv_heads
        if repeats > 1:
            try:
                output = F.scaled_dot_product_attention(
                    q, attention_key, attention_value,
                    attn_mask=allowed[:, None], dropout_p=0.0, enable_gqa=True,
                )
            except TypeError:
                output = F.scaled_dot_product_attention(
                    q, attention_key.repeat_interleave(repeats, dim=1), attention_value.repeat_interleave(repeats, dim=1),
                    attn_mask=allowed[:, None], dropout_p=0.0,
                )
        else:
            output = F.scaled_dot_product_attention(
                q, attention_key, attention_value,
                attn_mask=allowed[:, None], dropout_p=0.0,
            )
        output = output.transpose(1, 2).reshape(batch, length, self.cfg.width)
        return self.output(output), GQAState(key, value)


class _TemporalBlock(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        self.norm = _RMSNorm(cfg.width, cfg.norm_eps)
        self.mixer = _KDALayer(cfg) if kind == "kda" else _GQALayer(cfg)
        self.ffn_norm = _RMSNorm(cfg.width, cfg.norm_eps)
        hidden = math.ceil(cfg.width * cfg.ffn_multiplier / 8) * 8
        self.ffn_in = nn.Linear(cfg.width, 2 * hidden, bias=False)
        self.ffn_out = nn.Linear(hidden, cfg.width, bias=False)
        self._compiled_ffn = None

    def _ffn_residual(self, x: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
        gate, value = self.ffn_in(self.ffn_norm(x)).chunk(2, dim=-1)
        return (x + self.ffn_out(F.silu(gate) * value)) * time_mask[:, :, None]

    def forward(self, x, state, positions, time_mask, capacity, reference=False, fresh_prefix=False):
        mixed, state = self.mixer(self.norm(x), state, positions, time_mask, capacity, reference, fresh_prefix)
        x = x + mixed
        if (
            os.environ.get("CRRL_COMPILE_TEMPORAL_FFN") == "1"
            and x.is_cuda
            and x.shape[1] > 1
            and not torch.cuda.is_current_stream_capturing()
            and hasattr(torch, "compile")
        ):
            if self._compiled_ffn is None:
                self._compiled_ffn = torch.compile(self._ffn_residual, dynamic=True)
            return self._compiled_ffn(x, time_mask), state
        return self._ffn_residual(x, time_mask), state


class StateTemporalCore(nn.Module):
    """KDA/GQA stack with independent, explicit stream memory.

    ``forward`` starts from an empty game. ``prefill`` continues an existing
    state and retains gradients unless detach_state=True. ``step`` is the same
    computation for one new token. No sliding-window truncation occurs. Cached
    state belongs to the weights that created it: after an optimizer update it
    must be rebuilt, or its approximation must be managed by the caller.
    """

    def __init__(self, cfg: StateTemporalConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList([_TemporalBlock(cfg, kind) for kind in cfg.pattern])
        self.final_norm = _RMSNorm(cfg.width, cfg.norm_eps)

    def invalidate_caches(self):
        """Clear cached packed rollout projections (fused AdamW / .data.copy_ do not bump _version)."""
        for block in self.blocks:
            if hasattr(block.mixer, "_projection_cache"):
                block.mixer._projection_cache = None

    def init_state(self, batch, device=None, dtype=None):
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        dtype = parameter.dtype if dtype is None else dtype
        layers = []
        for kind in self.cfg.pattern:
            if kind == "kda":
                layers.append(KDAState(torch.zeros(batch, self.cfg.heads, self.cfg.head_dim,
                                                  self.cfg.head_dim, device=device, dtype=torch.float32)))
            else:
                shape = (batch, self.cfg.kv_heads, self.cfg.cache_initial_capacity, self.cfg.head_dim)
                layers.append(GQAState(torch.zeros(shape, device=device, dtype=dtype),
                                       torch.zeros(shape, device=device, dtype=dtype)))
        return TemporalState(layers, torch.zeros(batch, device=device, dtype=torch.long))

    def forward(self, x, time_mask=None):
        return self.prefill(x, time_mask=time_mask)[0]

    def step(self, x, state, time_mask=None):
        if x.ndim != 2:
            raise ValueError("step expects [batch, width]")
        mask = None if time_mask is None else time_mask[:, None]
        output, state = self.prefill(x[:, None], state, mask)
        return output[:, 0], state

    def prefill(self, x, state=None, time_mask=None, detach_state=False, reference=False):
        if x.ndim != 3 or x.shape[-1] != self.cfg.width:
            raise ValueError("prefill expects [batch, time, width]")
        if state is None:
            state = self.init_state(x.shape[0], x.device, x.dtype)
        if len(state.layers) != len(self.blocks) or state.positions.shape != (x.shape[0],):
            raise ValueError("Temporal state does not match this model/batch")
        if time_mask is None:
            time_mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        else:
            if time_mask.shape != x.shape[:2]:
                raise ValueError("time_mask must have shape [batch, time]")
            time_mask = time_mask.to(device=x.device, dtype=torch.bool)
        if not x.shape[1]:
            return x, state.detach() if detach_state else state
        new_positions = state.positions + time_mask.long().sum(-1)
        bound = state.length_bound + x.shape[1]
        capacity = max((s.key.shape[2] for s in state.layers if isinstance(s, GQAState)), default=0)
        if capacity and bound > capacity:
            # Only synchronize on an allocation boundary. Resets/padding may
            # make the CPU upper bound pessimistic, so first recover its value.
            bound = int(new_positions.max().item())
            while capacity < bound:
                capacity *= 2
        x = x * time_mask[:, :, None]
        layers = []
        for block, memory in zip(self.blocks, state.layers):
            block.mixer.gradient_checkpointing = (bool(getattr(self, "gradient_checkpointing", False))
                and bool(getattr(self, "checkpoint_kda_chunks", True)))
            if self.training and torch.is_grad_enabled() and getattr(self, "gradient_checkpointing", False):
                # Non-reentrant checkpoint supports our explicit dataclass memory outputs.
                x, memory = checkpoint(block, x, memory, state.positions, time_mask,
                                       capacity, reference, state.length_bound == 0, use_reentrant=False)
            else:
                x, memory = block(x, memory, state.positions, time_mask, capacity, reference, state.length_bound == 0)
            layers.append(memory)
        output = self.final_norm(x) * time_mask[:, :, None]
        result = TemporalState(layers, new_positions, bound)
        return output, result.detach() if detach_state else result
