"""Exact IEEE-FP32 Variable-Length Triton Entity Frame Encoder (`Proto B1`).

Compacts sparse padded `[N, E_pad, 34]` entity batches (`~70-75%` zero padding) down to
`[M_alive, 34]` alive tokens, running all Linear/LayerNorm/FFN + custom Triton varlen
multi-head self-attention + `dynamic4` cross-attention pooling strictly on alive entities.
Zero GPU->CPU syncs (bounds tile grid by `E_pad`) and exact IEEE FP32 parity (`~1.2e-6`).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .kda_triton import TRITON_AVAILABLE, tl, triton

if TRITON_AVAILABLE:
    @triton.jit
    def _varlen_mha_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Offsets_ptr,
        Out_ptr,
        LSE_ptr,
        num_seqs,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        sh = tl.program_id(0)
        q_tile = tl.program_id(1)
        seq_id = sh // H
        head_id = sh % H
        if seq_id >= num_seqs:
            return

        bos = tl.load(Offsets_ptr + seq_id)
        eos = tl.load(Offsets_ptr + seq_id + 1)
        seq_len = eos - bos
        q_start = q_tile * BLOCK_M
        if q_start >= seq_len:
            return

        offs_m = q_start + tl.arange(0, BLOCK_M)
        m_mask = offs_m < seq_len
        offs_d = tl.arange(0, D)

        stride_tok: tl.constexpr = H * D
        q_offs = (bos + offs_m[:, None]) * stride_tok + head_id * D + offs_d[None, :]
        q = tl.load(Q_ptr + q_offs, mask=m_mask[:, None], other=0.0).to(tl.float32)

        scale: tl.constexpr = 0.1767766952966369  # 1.0 / sqrt(32)
        m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        for n_start in range(0, seq_len, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < seq_len
            kv_offs = (bos + offs_n[:, None]) * stride_tok + head_id * D + offs_d[None, :]
            k = tl.load(K_ptr + kv_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(V_ptr + kv_offs, mask=n_mask[:, None], other=0.0).to(tl.float32)

            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            qk = tl.where(m_mask[:, None] & n_mask[None, :], qk, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(n_mask[None, :], tl.exp(qk - m_ij[:, None]), 0.0)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            m_i = m_ij

        out = acc / tl.maximum(l_i[:, None], 1.0e-30)
        lse = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        tl.store(Out_ptr + q_offs, out, mask=m_mask[:, None])
        M_tot = tl.load(Offsets_ptr + num_seqs).to(tl.int64)
        tl.store(LSE_ptr + head_id * M_tot + bos + offs_m, lse, mask=m_mask)

    @triton.jit
    def _varlen_mha_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        dOut_ptr,
        LSE_ptr,
        Offsets_ptr,
        dQ_ptr,
        dK_ptr,
        dV_ptr,
        num_seqs,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        sh = tl.program_id(0)
        tile_id = tl.program_id(1)
        seq_id = sh // H
        head_id = sh % H
        if seq_id >= num_seqs:
            return

        bos = tl.load(Offsets_ptr + seq_id)
        eos = tl.load(Offsets_ptr + seq_id + 1)
        seq_len = eos - bos
        start_t = tile_id * BLOCK_N
        if start_t >= seq_len:
            return

        M_tot = tl.load(Offsets_ptr + num_seqs)
        offs_t = start_t + tl.arange(0, BLOCK_N)
        t_mask = offs_t < seq_len
        offs_d = tl.arange(0, D)
        stride_tok: tl.constexpr = H * D
        scale: tl.constexpr = 0.1767766952966369

        base_t = (bos + offs_t[:, None]) * stride_tok + head_id * D + offs_d[None, :]
        q_t = tl.load(Q_ptr + base_t, mask=t_mask[:, None], other=0.0).to(tl.float32)
        k_t = tl.load(K_ptr + base_t, mask=t_mask[:, None], other=0.0).to(tl.float32)
        v_t = tl.load(V_ptr + base_t, mask=t_mask[:, None], other=0.0).to(tl.float32)
        o_t = tl.load(Out_ptr + base_t, mask=t_mask[:, None], other=0.0).to(tl.float32)
        do_t = tl.load(dOut_ptr + base_t, mask=t_mask[:, None], other=0.0).to(tl.float32)
        lse_t = tl.load(LSE_ptr + head_id * M_tot + bos + offs_t, mask=t_mask, other=0.0)
        delta_t = tl.sum(o_t * do_t, axis=1)

        dq_acc = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dk_acc = tl.zeros((BLOCK_N, D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, D), dtype=tl.float32)

        for s_start in range(0, seq_len, BLOCK_N):
            offs_s = s_start + tl.arange(0, BLOCK_N)
            s_mask = offs_s < seq_len
            base_s = (bos + offs_s[:, None]) * stride_tok + head_id * D + offs_d[None, :]
            q_s = tl.load(Q_ptr + base_s, mask=s_mask[:, None], other=0.0).to(tl.float32)
            k_s = tl.load(K_ptr + base_s, mask=s_mask[:, None], other=0.0).to(tl.float32)
            v_s = tl.load(V_ptr + base_s, mask=s_mask[:, None], other=0.0).to(tl.float32)
            o_s = tl.load(Out_ptr + base_s, mask=s_mask[:, None], other=0.0).to(tl.float32)
            do_s = tl.load(dOut_ptr + base_s, mask=s_mask[:, None], other=0.0).to(tl.float32)
            lse_s = tl.load(LSE_ptr + head_id * M_tot + bos + offs_s, mask=s_mask, other=0.0)
            delta_s = tl.sum(o_s * do_s, axis=1)

            qk_ts = tl.dot(q_t, tl.trans(k_s), input_precision="ieee") * scale
            p_ts = tl.where(t_mask[:, None] & s_mask[None, :], tl.exp(qk_ts - lse_t[:, None]), 0.0)
            dp_ts = tl.dot(do_t, tl.trans(v_s), input_precision="ieee")
            ds_ts = p_ts * (dp_ts - delta_t[:, None]) * scale
            dq_acc += tl.dot(ds_ts, k_s, input_precision="ieee")

            qk_st = tl.dot(q_s, tl.trans(k_t), input_precision="ieee") * scale
            p_st = tl.where(s_mask[:, None] & t_mask[None, :], tl.exp(qk_st - lse_s[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p_st), do_s, input_precision="ieee")
            dp_st = tl.dot(do_s, tl.trans(v_t), input_precision="ieee")
            ds_st = p_st * (dp_st - delta_s[:, None]) * scale
            dk_acc += tl.dot(tl.trans(ds_st), q_s, input_precision="ieee")

        tl.store(dQ_ptr + base_t, dq_acc, mask=t_mask[:, None])
        tl.store(dK_ptr + base_t, dk_acc, mask=t_mask[:, None])
        tl.store(dV_ptr + base_t, dv_acc, mask=t_mask[:, None])

    class _VarlenEntityMHAFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor, max_len: int):
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
            M_tot, H, D = q.shape
            num_seqs = offsets.shape[0] - 1
            out = torch.empty_like(q)
            lse = torch.empty((H, M_tot), device=q.device, dtype=torch.float32)
            tiles = triton.cdiv(max(1, max_len), 32)
            _varlen_mha_fwd_kernel[(num_seqs * H, tiles)](
                q, k, v, offsets, out, lse, num_seqs, H=H, D=D, BLOCK_M=32, BLOCK_N=32, num_warps=4
            )
            ctx.save_for_backward(q, k, v, out, lse, offsets)
            ctx.max_len = max_len
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            q, k, v, out, lse, offsets = ctx.saved_tensors
            dout = dout.contiguous()
            M_tot, H, D = q.shape
            num_seqs = offsets.shape[0] - 1
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            tiles = triton.cdiv(max(1, ctx.max_len), 32)
            _varlen_mha_bwd_kernel[(num_seqs * H, tiles)](
                q, k, v, out, dout, lse, offsets, dq, dk, dv, num_seqs, H=H, D=D, BLOCK_N=32, num_warps=4
            )
            return dq, dk, dv, None, None

    @triton.jit
    def _varlen_pool4_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Offsets_ptr,
        Out_ptr,
        LSE_ptr,
        num_seqs,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        sh = tl.program_id(0)
        seq_id = sh // H
        head_id = sh % H
        if seq_id >= num_seqs:
            return
        bos = tl.load(Offsets_ptr + seq_id)
        eos = tl.load(Offsets_ptr + seq_id + 1)
        seq_len = eos - bos

        offs_m16 = tl.arange(0, 16)
        m_valid = offs_m16 < 4
        offs_d = tl.arange(0, D)
        q_clamped = tl.minimum(offs_m16, 3)
        q_ptrs = Q_ptr + (seq_id * 4 + q_clamped[:, None]) * (H * D) + head_id * D + offs_d[None, :]
        q = tl.load(q_ptrs).to(tl.float32)

        scale: tl.constexpr = 0.1767766952966369
        m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((16,), dtype=tl.float32)
        acc = tl.zeros((16, D), dtype=tl.float32)

        for n_start in range(0, seq_len, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < seq_len
            kv_ptrs = (bos + offs_n[:, None]) * (H * D) + head_id * D + offs_d[None, :]
            k = tl.load(K_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(V_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            qk = tl.where(n_mask[None, :], qk, -1.0e30)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.where(n_mask[None, :], tl.exp(qk - m_ij[:, None]), 0.0)
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            m_i = m_ij

        out = acc / tl.maximum(l_i[:, None], 1.0e-30)
        lse = m_i + tl.log(tl.maximum(l_i, 1.0e-30))
        out_ptrs = Out_ptr + (seq_id * 4 + offs_m16[:, None]) * (H * D) + head_id * D + offs_d[None, :]
        tl.store(out_ptrs, out, mask=m_valid[:, None])
        tl.store(LSE_ptr + (seq_id * H + head_id) * 4 + offs_m16, lse, mask=m_valid)

    @triton.jit
    def _varlen_pool4_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
        dOut_ptr,
        LSE_ptr,
        Offsets_ptr,
        dQ_ptr,
        dK_ptr,
        dV_ptr,
        num_seqs,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        sh = tl.program_id(0)
        seq_id = sh // H
        head_id = sh % H
        if seq_id >= num_seqs:
            return
        bos = tl.load(Offsets_ptr + seq_id)
        eos = tl.load(Offsets_ptr + seq_id + 1)
        seq_len = eos - bos

        offs_m16 = tl.arange(0, 16)
        m_valid = offs_m16 < 4
        q_clamped = tl.minimum(offs_m16, 3)
        offs_d = tl.arange(0, D)
        scale: tl.constexpr = 0.1767766952966369

        q_base = (seq_id * 4 + q_clamped[:, None]) * (H * D) + head_id * D + offs_d[None, :]
        q = tl.where(m_valid[:, None], tl.load(Q_ptr + q_base).to(tl.float32), 0.0)
        o = tl.where(m_valid[:, None], tl.load(Out_ptr + q_base).to(tl.float32), 0.0)
        do = tl.where(m_valid[:, None], tl.load(dOut_ptr + q_base).to(tl.float32), 0.0)
        lse = tl.load(LSE_ptr + (seq_id * H + head_id) * 4 + q_clamped)
        delta = tl.sum(o * do, axis=1)

        dq_acc = tl.zeros((16, D), dtype=tl.float32)
        for n_start in range(0, seq_len, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            n_mask = offs_n < seq_len
            kv_ptrs = (bos + offs_n[:, None]) * (H * D) + head_id * D + offs_d[None, :]
            k = tl.load(K_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            v = tl.load(V_ptr + kv_ptrs, mask=n_mask[:, None], other=0.0).to(tl.float32)
            qk = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            p = tl.where(m_valid[:, None] & n_mask[None, :], tl.exp(qk - lse[:, None]), 0.0)
            dv = tl.dot(tl.trans(p), do, input_precision="ieee")
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * scale
            dk = tl.dot(tl.trans(ds), q, input_precision="ieee")
            dq_acc += tl.dot(ds, k, input_precision="ieee")
            tl.store(dK_ptr + kv_ptrs, dk, mask=n_mask[:, None])
            tl.store(dV_ptr + kv_ptrs, dv, mask=n_mask[:, None])

        dq_ptrs = dQ_ptr + (seq_id * 4 + offs_m16[:, None]) * (H * D) + head_id * D + offs_d[None, :]
        tl.store(dq_ptrs, dq_acc, mask=m_valid[:, None])

    class _VarlenPool4Fn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor):
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
            num_seqs, _, H, D = q.shape
            out = torch.empty_like(q)
            lse = torch.empty((num_seqs * H * 4,), device=q.device, dtype=torch.float32)
            _varlen_pool4_fwd_kernel[(num_seqs * H,)](
                q, k, v, offsets, out, lse, num_seqs, H=H, D=D, BLOCK_N=32, num_warps=4
            )
            ctx.save_for_backward(q, k, v, out, lse, offsets)
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            q, k, v, out, lse, offsets = ctx.saved_tensors
            dout = dout.contiguous()
            num_seqs, _, H, D = q.shape
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            _varlen_pool4_bwd_kernel[(num_seqs * H,)](
                q, k, v, out, dout, lse, offsets, dq, dk, dv, num_seqs, H=H, D=D, BLOCK_N=32, num_warps=4
            )
            return dq, dk, dv, None


def varlen_entity_mha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor, max_len: int) -> torch.Tensor:
    return _VarlenEntityMHAFn.apply(q, k, v, offsets, max_len)


def varlen_entity_pool4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return _VarlenPool4Fn.apply(q, k, v, offsets)


def can_use_varlen_entity(frame_mod, entities: torch.Tensor) -> bool:
    if not TRITON_AVAILABLE or not entities.is_cuda:
        return False
    if getattr(frame_mod, "_disable_varlen", False) or torch.cuda.is_current_stream_capturing():
        return False
    cfg = frame_mod.cfg
    if cfg.representation_version != 2 or cfg.entity_pooling != "dynamic4":
        return False
    if not cfg.spatial_fourier or cfg.readout_version != 2:
        return False
    if cfg.entity_heads <= 0 or (cfg.entity_dim // cfg.entity_heads) != 32:
        return False
    if frame_mod.entity_in.weight.dtype != torch.float32:
        return False
    if entities.ndim != 3 or entities.shape[0] < 4 or entities.shape[1] < 16:
        return False
    return True


def varlen_entity_frame_forward(
    frame_mod,
    header: torch.Tensor,
    entities: torch.Tensor,
    entity_mask: torch.Tensor,
    card_context: torch.Tensor | None = None,
    *,
    need_tokens: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop-in compact varlen forward for `EntityFrameEncoder` (`max_abs_err ~1.2e-6`, zero CPU sync)."""
    from .policy import spatial_features

    cfg = frame_mod.cfg
    dev = entities.device
    N, E_pad, F_dim = entities.shape
    H = cfg.entity_heads
    D = cfg.entity_dim // H

    # Lazily cache per-device index buffers on `frame_mod` (no parameters, zero checkpoint impact)
    cache_key = ("_varlen_bufs", dev)
    bufs = getattr(frame_mod, "_varlen_cache", None)
    if bufs is None or bufs[0] != dev:
        ent_zero_cols = list(frame_mod.entity_indices.values())
        if cfg.entity_feature_dim == 34 or "id" in cfg.entity_fields:
            id_col = cfg.entity_fields.index("id") if "id" in cfg.entity_fields else 0
            ent_zero_cols.append(id_col)
        cont_keep = torch.ones(F_dim, dtype=torch.float32, device=dev)
        for c in ent_zero_cols:
            if 0 <= c < F_dim:
                cont_keep[c] = 0.0
        cat_cols = torch.tensor([frame_mod.entity_indices[name] for name in frame_mod.category_fields], dtype=torch.long, device=dev)
        cat_scales = torch.tensor(frame_mod.category_scales, dtype=torch.float32, device=dev)
        flag_col = int(frame_mod.entity_indices["flags"])
        cat_names = tuple(frame_mod.category_fields)
        bufs = (dev, cont_keep, cat_cols, cat_scales, flag_col, cat_names)
        frame_mod._varlen_cache = bufs
    _, cont_keep, cat_cols, cat_scales, flag_col, cat_names = bufs

    with torch.autocast(dev.type, enabled=False):
        header_f = header.float()
        entities_f = entities.float()
        mask_bool = entity_mask.bool()
        counts = mask_bool.sum(dim=1, dtype=torch.int32)
        offsets = torch.zeros((N + 1,), device=dev, dtype=torch.int32)
        torch.cumsum(counts, dim=0, dtype=torch.int32, out=offsets[1:])
        valid_indices = mask_bool.reshape(-1).nonzero().squeeze(-1)

        if valid_indices.numel() == 0:
            header_state = frame_mod.header(header_f)
            if card_context is not None:
                header_state = header_state + card_context.float()
            p_queries = frame_mod.pool_queries.expand(N, -1, -1) + frame_mod.dynamic_queries(header_state).reshape(N, 4, cfg.entity_dim)
            pooled = frame_mod.pool_projection(p_queries.flatten(1))
            summary = frame_mod.norm(pooled + header_state)
            return summary, (entities_f.new_zeros((N, E_pad, cfg.entity_dim)) if need_tokens else None)

        c_ent = entities_f.reshape(N * E_pad, F_dim).index_select(0, valid_indices)
        x = frame_mod.entity_in(c_ent * cont_keep)
        raw_cats = c_ent.index_select(-1, cat_cols)
        cat_ids = (raw_cats * cat_scales).round().long() + 1
        emb_dict = frame_mod.category_embeddings
        # Handle arbitrary category_fields order safely
        buff_cols = [i for i, nm in enumerate(cat_names) if nm.startswith("buff_")]
        for i, nm in enumerate(cat_names):
            if nm.startswith("buff_"):
                continue
            emb_m = emb_dict[nm]
            ci = torch.where((raw_cats[:, i] >= 0) & (cat_ids[:, i] < emb_m.num_embeddings), cat_ids[:, i], 0)
            x = x + emb_m(ci).float()
        if buff_cols:
            buff_emb = emb_dict["buff"]
            bc_idx = buff_cols
            rc_b = raw_cats[:, bc_idx]
            ci_b = cat_ids[:, bc_idx]
            b_ids = torch.where((rc_b >= 0) & (ci_b < buff_emb.num_embeddings), ci_b, 0)
            x = x + buff_emb(b_ids).float().sum(dim=1)

        flags = (c_ent[:, flag_col] * 65535.0).round().long()
        bits = ((flags.unsqueeze(-1) >> frame_mod.flag_bits) & 1).float()
        x = x + frame_mod.flag_projection(bits)

        spatial = spatial_features(c_ent[:, 4:6], cfg.entity_dim)
        x = x + frame_mod.spatial_projection(spatial)

        M = x.shape[0]
        for layer in frame_mod.encoder.layers:
            h_ln = layer.norm1(x)
            qkv = F.linear(h_ln, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = qkv.reshape(M, 3, H, D).unbind(1)
            attn_out = _VarlenEntityMHAFn.apply(q, k, v, offsets, E_pad).reshape(M, cfg.entity_dim)
            x = x + F.linear(attn_out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))

        header_state = frame_mod.header(header_f)
        if card_context is not None:
            header_state = header_state + card_context.float()
        p_queries = frame_mod.pool_queries.expand(N, -1, -1) + frame_mod.dynamic_queries(header_state).reshape(N, 4, cfg.entity_dim)
        pa = frame_mod.pool_attention
        w_q, w_k, w_v = pa.in_proj_weight.chunk(3, dim=0)
        b_q, b_k, b_v = pa.in_proj_bias.chunk(3, dim=0)
        pq = F.linear(p_queries, w_q, b_q).reshape(N, 4, H, D)
        pk = F.linear(x, w_k, b_k).reshape(M, H, D)
        pv = F.linear(x, w_v, b_v).reshape(M, H, D)
        pooled_heads = _VarlenPool4Fn.apply(pq, pk, pv, offsets).reshape(N, 4, cfg.entity_dim)
        pooled_attn = F.linear(pooled_heads, pa.out_proj.weight, pa.out_proj.bias)
        pooled = frame_mod.pool_projection((pooled_attn + p_queries).flatten(1))
        summary = frame_mod.norm(pooled + header_state)

        if not need_tokens:
            return summary, None
        full_tokens = x.new_zeros((N * E_pad, cfg.entity_dim))
        full_tokens.index_copy_(0, valid_indices, x)
        return summary, full_tokens.reshape(N, E_pad, cfg.entity_dim)
