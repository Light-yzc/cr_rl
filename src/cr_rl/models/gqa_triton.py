"""Single-token, out-of-place KV cache update for grouped-query attention."""

import torch

from .kda_triton import TRITON_AVAILABLE, tl, triton


if TRITON_AVAILABLE:
    @triton.jit
    def _append_kernel(OLD_K, OLD_V, K, V, POS, VALID, OUT_K, OUT_V,
                       HEADS: tl.constexpr, DIM: tl.constexpr, CAP: tl.constexpr,
                       OLD_CAP: tl.constexpr, K_BATCH: tl.constexpr, K_HEAD: tl.constexpr,
                       V_BATCH: tl.constexpr, V_HEAD: tl.constexpr, BLOCK: tl.constexpr):
        head = tl.program_id(1)
        row = head // HEADS
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        slot = offsets // DIM
        column = offsets % DIM
        pos = tl.load(POS + row)
        valid = tl.load(VALID + row)
        prefix = (slot < pos) & (slot < OLD_CAP)
        append = (slot == pos) & valid
        old_offset = head * OLD_CAP * DIM + offsets
        head_id = head % HEADS
        k = tl.load(OLD_K + old_offset, mask=prefix, other=0)
        v = tl.load(OLD_V + old_offset, mask=prefix, other=0)
        new_k = tl.load(K + row * K_BATCH + head_id * K_HEAD + column, mask=append, other=0)
        new_v = tl.load(V + row * V_BATCH + head_id * V_HEAD + column, mask=append, other=0)
        dst = head * CAP * DIM + offsets
        tl.store(OUT_K + dst, tl.where(append, new_k, k), mask=slot < CAP)
        tl.store(OUT_V + dst, tl.where(append, new_v, v), mask=slot < CAP)


def append_step(old_key, old_value, key, value, positions, valid, capacity):
    batch, heads, old_capacity, dim = old_key.shape
    shape = (batch, heads, capacity, dim)
    next_key = key.new_empty(shape)
    next_value = value.new_empty(shape)
    _append_kernel[(triton.cdiv(capacity * dim, 256), batch * heads)](
        old_key.contiguous(), old_value.contiguous(), key, value, positions.contiguous(),
        valid.contiguous(), next_key, next_value, heads, dim, capacity, old_capacity,
        key.stride(0), key.stride(1), value.stride(0), value.stride(1), BLOCK=256,
    )
    return next_key, next_value
