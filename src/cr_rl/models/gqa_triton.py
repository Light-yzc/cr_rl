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

    @triton.jit
    def _gqa_fused_rope_append_decode_kernel(
        Q_ptr,
        KV_ptr,
        InvFreq_ptr,
        KCache_ptr,
        VCache_ptr,
        Pos_ptr,
        Mask_ptr,
        Out_ptr,
        KV_HEADS: tl.constexpr,
        GROUP_H: tl.constexpr,
        MAX_CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
        COMPUTE_MODE: tl.constexpr,  # 0=fp32_ieee, 1=fp16, 2=bf16
    ):
        """Fused RoPE + In-Place Single-Slot KV Write + Grouped-Query Online-Softmax Decode.

        Grid: (batch, KV_HEADS). Eliminates out-of-place KV clone, 4x repeat_interleave, and mask alloc.
        """
        b = tl.program_id(0)
        kvh = tl.program_id(1)
        HEADS: tl.constexpr = KV_HEADS * GROUP_H
        offs_g = tl.arange(0, GROUP_H)
        offs_d = tl.arange(0, 64)
        out_base = b * (HEADS * 64) + (kvh * GROUP_H + offs_g[:, None]) * 64 + offs_d[None, :]

        valid = tl.load(Mask_ptr + b)
        if not valid:
            tl.store(Out_ptr + out_base, tl.zeros((GROUP_H, 64), dtype=tl.float32))
            return

        pos = tl.load(Pos_ptr + b)
        half_d = tl.arange(0, 32)
        freq = tl.load(InvFreq_ptr + half_d).to(tl.float32)
        ang = pos.to(tl.float32) * freq
        cos_v = tl.cos(ang)
        sin_v = tl.sin(ang)

        kv_stride_b: tl.constexpr = 2 * KV_HEADS * 64
        k_in_base = KV_ptr + b * kv_stride_b + kvh * 64
        v_in_base = KV_ptr + b * kv_stride_b + (KV_HEADS + kvh) * 64
        k_even = tl.load(k_in_base + 2 * half_d).to(tl.float32)
        k_odd = tl.load(k_in_base + 2 * half_d + 1).to(tl.float32)
        kr_even = k_even * cos_v - k_odd * sin_v
        kr_odd = k_even * sin_v + k_odd * cos_v
        k_rot = tl.reshape(tl.join(kr_even, kr_odd), (64,))
        v_new = tl.load(v_in_base + offs_d)

        cache_head_base = (b * KV_HEADS + kvh) * (MAX_CAP * 64)
        tl.store(KCache_ptr + cache_head_base + pos * 64 + offs_d, k_rot)
        tl.store(VCache_ptr + cache_head_base + pos * 64 + offs_d, v_new)

        offs_m16 = tl.arange(0, 16)
        q16_even = tl.load(
            Q_ptr + b * (HEADS * 64) + (kvh * GROUP_H + tl.minimum(offs_m16, GROUP_H - 1))[:, None] * 64 + 2 * half_d[None, :]
        ).to(tl.float32)
        q16_odd = tl.load(
            Q_ptr + b * (HEADS * 64) + (kvh * GROUP_H + tl.minimum(offs_m16, GROUP_H - 1))[:, None] * 64 + 2 * half_d[None, :] + 1
        ).to(tl.float32)
        q16r_even = q16_even * cos_v[None, :] - q16_odd * sin_v[None, :]
        q16r_odd = q16_even * sin_v[None, :] + q16_odd * cos_v[None, :]
        if COMPUTE_MODE == 1:
            q16_rot = tl.reshape(tl.join(q16r_even.to(tl.float16), q16r_odd.to(tl.float16)), (16, 64))
        elif COMPUTE_MODE == 2:
            q16_rot = tl.reshape(tl.join(q16r_even.to(tl.bfloat16), q16r_odd.to(tl.bfloat16)), (16, 64))
        else:
            q16_rot = tl.reshape(tl.join(q16r_even, q16r_odd), (16, 64))

        scale: tl.constexpr = 0.125
        m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((16,), dtype=tl.float32)
        acc = tl.zeros((16, 64), dtype=tl.float32)

        cur_len = pos + 1
        for start_n in range(0, cur_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n <= pos
            kv_ptrs = cache_head_base + offs_n[:, None] * 64 + offs_d[None, :]
            k_tile = tl.load(KCache_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(VCache_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0)
            if COMPUTE_MODE == 1:
                qk = tl.dot(q16_rot, tl.trans(k_tile.to(tl.float16))) * scale
            elif COMPUTE_MODE == 2:
                qk = tl.dot(q16_rot, tl.trans(k_tile.to(tl.bfloat16))) * scale
            else:
                qk = tl.dot(q16_rot, tl.trans(k_tile.to(tl.float32)), input_precision="ieee") * scale
            qk = tl.where(n_mask[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if COMPUTE_MODE == 1:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v_tile.to(tl.float16))
            elif COMPUTE_MODE == 2:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_tile.to(tl.bfloat16))
            else:
                acc = acc * alpha[:, None] + tl.dot(p, v_tile.to(tl.float32), input_precision="ieee")
            m_i = m_ij

        out16 = acc / l_i[:, None]
        m_valid = offs_m16 < GROUP_H
        out16_ptrs = b * (HEADS * 64) + (kvh * GROUP_H + offs_m16[:, None]) * 64 + offs_d[None, :]
        tl.store(Out_ptr + out16_ptrs, out16, mask=m_valid[:, None])


def triton_gqa_fused_rope_append_decode(
    q_proj: torch.Tensor,
    kv_proj: torch.Tensor,
    inv_frequency: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    time_mask: torch.Tensor,
    *,
    kv_heads: int,
    group_h: int,
) -> torch.Tensor:
    """In-place fused RoPE + KV cache append + 4:1 grouped Flash-Decode for T=1 streaming."""
    batch = q_proj.shape[0]
    max_cap = k_cache.shape[2]
    compute_mode = 1 if q_proj.dtype == torch.float16 else (2 if q_proj.dtype == torch.bfloat16 else 0)
    out = torch.empty((batch, 1, kv_heads * group_h * 64), device=q_proj.device, dtype=q_proj.dtype)
    _gqa_fused_rope_append_decode_kernel[(batch, kv_heads)](
        q_proj,
        kv_proj,
        inv_frequency,
        k_cache,
        v_cache,
        positions,
        time_mask,
        out,
        KV_HEADS=kv_heads,
        GROUP_H=group_h,
        MAX_CAP=max_cap,
        BLOCK_N=64,
        COMPUTE_MODE=compute_mode,
        num_warps=4,
    )
    return out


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
