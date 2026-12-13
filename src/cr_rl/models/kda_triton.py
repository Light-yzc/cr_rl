"""Exact fused Triton kernels for KDA (Key-Decay-Alpha) on CUDA/Blackwell.

Provides three mathematically exact, zero-5D-tensor, overflow-proof kernels for
production v3 KDA geometry (chunk_size=32, head_dim=64):
  1. `triton_kda_intra_chunk`: fused forward + backward for decay-weighted
     strictly-lower KK and causal QK intra-chunk attention in SRAM registers
     (0 bytes of 5D [B, H, N, 32, 32, 64] HBM, overflow-proof for any decay <= 0).
  2. `triton_kda_chunk_state`: fused forward + backward sequential chunk-state
     WY recurrence keeping S [64, 64] on-chip across all N chunks in one launch.
  3. `triton_kda_step`: fused single-step KDA decode (1 HBM read + 1 write of S
     instead of 4 reads + 2 writes).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU/Windows environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _kda_intra_fwd_kernel(
        Q_ptr,
        K_ptr,
        C_ptr,
        KK_ptr,
        QK_ptr,
        total_chunks,
        K_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Compute 16x16 causal tiles of KK (j < t) and QK (j <= t) for L=32.

        Grid: (total_chunks, 3) for the 3 causal 16x16 blocks:
          tile 0 -> (t: 0..15,  j: 0..15)  [diagonal]
          tile 1 -> (t: 16..31, j: 0..15)  [strictly lower]
          tile 2 -> (t: 16..31, j: 16..31) [diagonal]
        """
        cid = tl.program_id(0)
        tid = tl.program_id(1)
        if cid >= total_chunks:
            return

        t0 = tl.where(tid == 0, 0, 16)
        j0 = tl.where(tid == 2, 16, 0)
        offs_t = t0 + tl.arange(0, 16)
        offs_j = j0 + tl.arange(0, 16)
        causal_le = offs_t[:, None] >= offs_j[None, :]
        causal_lt = offs_t[:, None] > offs_j[None, :]

        base_vec = cid * (32 * K_DIM)
        acc_kk = tl.zeros((16, 16), dtype=tl.float32)
        acc_qk = tl.zeros((16, 16), dtype=tl.float32)

        for d_start in tl.static_range(0, K_DIM, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            ptrs_t = base_vec + offs_t[:, None] * K_DIM + offs_d[None, :]
            ptrs_j = base_vec + offs_j[:, None] * K_DIM + offs_d[None, :]

            q_t = tl.load(Q_ptr + ptrs_t)
            k_t = tl.load(K_ptr + ptrs_t)
            c_t = tl.load(C_ptr + ptrs_t)
            k_j = tl.load(K_ptr + ptrs_j)
            c_j = tl.load(C_ptr + ptrs_j)

            diff = tl.minimum(c_t[:, None, :] - c_j[None, :, :], 0.0)
            safe_diff = tl.where(causal_le[:, :, None], diff, -1.0e9)
            r = tl.where(causal_le[:, :, None], tl.exp(safe_diff), 0.0)

            r_kj = r * k_j[None, :, :]
            acc_kk += tl.sum(k_t[:, None, :] * r_kj, axis=2)
            acc_qk += tl.sum(q_t[:, None, :] * r_kj, axis=2)

        acc_kk = tl.where(causal_lt, acc_kk, 0.0)
        acc_qk = tl.where(causal_le, acc_qk, 0.0)

        base_mat = cid * (32 * 32)
        out_ptrs = base_mat + offs_t[:, None] * 32 + offs_j[None, :]
        tl.store(KK_ptr + out_ptrs, acc_kk)
        tl.store(QK_ptr + out_ptrs, acc_qk)

        # Also zero the strictly upper-right (0..15, 16..31) tile once from tile 0
        if tid == 0:
            up_ptrs = base_mat + tl.arange(0, 16)[:, None] * 32 + (16 + tl.arange(0, 16))[None, :]
            zeros = tl.zeros((16, 16), dtype=tl.float32)
            tl.store(KK_ptr + up_ptrs, zeros)
            tl.store(QK_ptr + up_ptrs, zeros)

    @triton.jit
    def _kda_intra_bwd_kernel(
        Q_ptr,
        K_ptr,
        C_ptr,
        dKK_ptr,
        dQK_ptr,
        dQ_ptr,
        dK_ptr,
        dC_ptr,
        total_chunks,
        K_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Exact backward for KK (j < t) and QK (j <= t) with zero atomics & zero 5D HBM.

        Grid: (total_chunks, K_DIM // BLOCK_D). Each program owns one chunk and BLOCK_D dims.
        """
        cid = tl.program_id(0)
        did = tl.program_id(1)
        if cid >= total_chunks:
            return

        offs_d = did * BLOCK_D + tl.arange(0, BLOCK_D)
        base_vec = cid * (32 * K_DIM)
        base_mat = cid * (32 * 32)

        offs_lo = tl.arange(0, 16)
        offs_hi = 16 + tl.arange(0, 16)

        ptrs_lo = base_vec + offs_lo[:, None] * K_DIM + offs_d[None, :]
        ptrs_hi = base_vec + offs_hi[:, None] * K_DIM + offs_d[None, :]

        q_lo = tl.load(Q_ptr + ptrs_lo)
        k_lo = tl.load(K_ptr + ptrs_lo)
        c_lo = tl.load(C_ptr + ptrs_lo)
        q_hi = tl.load(Q_ptr + ptrs_hi)
        k_hi = tl.load(K_ptr + ptrs_hi)
        c_hi = tl.load(C_ptr + ptrs_hi)

        dq_lo = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        dk_lo = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        dc_lo = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        dq_hi = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        dk_hi = tl.zeros((16, BLOCK_D), dtype=tl.float32)
        dc_hi = tl.zeros((16, BLOCK_D), dtype=tl.float32)

        idx16 = tl.arange(0, 16)
        diag_le = idx16[:, None] >= idx16[None, :]
        diag_lt = idx16[:, None] > idx16[None, :]

        # --- Tile (0, 0): t in 0..15, j in 0..15 ---
        m_ptrs_00 = base_mat + offs_lo[:, None] * 32 + offs_lo[None, :]
        w_kk_00 = tl.where(diag_lt, tl.load(dKK_ptr + m_ptrs_00), 0.0)
        w_qk_00 = tl.where(diag_le, tl.load(dQK_ptr + m_ptrs_00), 0.0)
        diff_00 = tl.minimum(c_lo[:, None, :] - c_lo[None, :, :], 0.0)
        r_00 = tl.where(diag_le[:, :, None], tl.exp(tl.where(diag_le[:, :, None], diff_00, -1.0e9)), 0.0)
        # Forward: KK[t,j] = sum_d k[t,d]*k[j,d]*r[t,j,d], QK[t,j] = sum_d q[t,d]*k[j,d]*r[t,j,d]
        wqk_r_00 = w_qk_00[:, :, None] * r_00
        wkk_r_00 = w_kk_00[:, :, None] * r_00
        dq_lo += tl.sum(wqk_r_00 * k_lo[None, :, :], axis=1)
        dk_lo += tl.sum(wkk_r_00 * k_lo[None, :, :], axis=1)
        dk_lo += tl.sum(wkk_r_00 * k_lo[:, None, :], axis=0)
        dk_lo += tl.sum(wqk_r_00 * q_lo[:, None, :], axis=0)
        term_00 = (wkk_r_00 * k_lo[:, None, :] + wqk_r_00 * q_lo[:, None, :]) * k_lo[None, :, :]
        dc_lo += tl.sum(term_00, axis=1) - tl.sum(term_00, axis=0)

        # --- Tile (1, 0): t in 16..31, j in 0..15 (100% strictly lower!) ---
        m_ptrs_10 = base_mat + offs_hi[:, None] * 32 + offs_lo[None, :]
        w_kk_10 = tl.load(dKK_ptr + m_ptrs_10)
        w_qk_10 = tl.load(dQK_ptr + m_ptrs_10)
        diff_10 = tl.minimum(c_hi[:, None, :] - c_lo[None, :, :], 0.0)
        r_10 = tl.exp(diff_10)
        wqk_r_10 = w_qk_10[:, :, None] * r_10
        wkk_r_10 = w_kk_10[:, :, None] * r_10
        dq_hi += tl.sum(wqk_r_10 * k_lo[None, :, :], axis=1)
        dk_hi += tl.sum(wkk_r_10 * k_lo[None, :, :], axis=1)
        dk_lo += tl.sum(wkk_r_10 * k_hi[:, None, :], axis=0)
        dk_lo += tl.sum(wqk_r_10 * q_hi[:, None, :], axis=0)
        term_10 = (wkk_r_10 * k_hi[:, None, :] + wqk_r_10 * q_hi[:, None, :]) * k_lo[None, :, :]
        dc_hi += tl.sum(term_10, axis=1)
        dc_lo -= tl.sum(term_10, axis=0)

        # --- Tile (1, 1): t in 16..31, j in 16..31 ---
        m_ptrs_11 = base_mat + offs_hi[:, None] * 32 + offs_hi[None, :]
        w_kk_11 = tl.where(diag_lt, tl.load(dKK_ptr + m_ptrs_11), 0.0)
        w_qk_11 = tl.where(diag_le, tl.load(dQK_ptr + m_ptrs_11), 0.0)
        diff_11 = tl.minimum(c_hi[:, None, :] - c_hi[None, :, :], 0.0)
        r_11 = tl.where(diag_le[:, :, None], tl.exp(tl.where(diag_le[:, :, None], diff_11, -1.0e9)), 0.0)
        wqk_r_11 = w_qk_11[:, :, None] * r_11
        wkk_r_11 = w_kk_11[:, :, None] * r_11
        dq_hi += tl.sum(wqk_r_11 * k_hi[None, :, :], axis=1)
        dk_hi += tl.sum(wkk_r_11 * k_hi[None, :, :], axis=1)
        dk_hi += tl.sum(wkk_r_11 * k_hi[:, None, :], axis=0)
        dk_hi += tl.sum(wqk_r_11 * q_hi[:, None, :], axis=0)
        term_11 = (wkk_r_11 * k_hi[:, None, :] + wqk_r_11 * q_hi[:, None, :]) * k_hi[None, :, :]
        dc_hi += tl.sum(term_11, axis=1) - tl.sum(term_11, axis=0)

        tl.store(dQ_ptr + ptrs_lo, dq_lo)
        tl.store(dQ_ptr + ptrs_hi, dq_hi)
        tl.store(dK_ptr + ptrs_lo, dk_lo)
        tl.store(dK_ptr + ptrs_hi, dk_hi)
        tl.store(dC_ptr + ptrs_lo, dc_lo)
        tl.store(dC_ptr + ptrs_hi, dc_hi)

    @triton.jit
    def _kda_chunk_state_fwd_kernel(
        U_ptr,
        P_ptr,
        DKt_ptr,
        FD_ptr,
        S0_ptr,
        States_ptr,
        Writes_ptr,
        Sfinal_ptr,
        num_chunks,
        DOT_PREC: tl.constexpr,
    ):
        """Run the entire sequential chunk recurrence on-chip in one kernel (L=32, K=64, V=64)."""
        bh = tl.program_id(0)
        offs_k = tl.arange(0, 64)
        offs_v = tl.arange(0, 64)
        offs_l = tl.arange(0, 32)

        s0_base = bh * (64 * 64)
        s = tl.load(S0_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :])

        chunk_u_stride = 32 * 64
        chunk_p_stride = 32 * 64
        chunk_dk_stride = 64 * 32
        chunk_fd_stride = 64
        chunk_s_stride = 64 * 64

        u_bh = bh * num_chunks * chunk_u_stride
        p_bh = bh * num_chunks * chunk_p_stride
        dk_bh = bh * num_chunks * chunk_dk_stride
        fd_bh = bh * num_chunks * chunk_fd_stride
        st_bh = bh * num_chunks * chunk_s_stride

        for c in range(0, num_chunks):
            tl.store(States_ptr + st_bh + c * chunk_s_stride + offs_k[:, None] * 64 + offs_v[None, :], s)
            u_c = tl.load(U_ptr + u_bh + c * chunk_u_stride + offs_l[:, None] * 64 + offs_v[None, :])
            p_c = tl.load(P_ptr + p_bh + c * chunk_p_stride + offs_l[:, None] * 64 + offs_k[None, :])
            w_c = u_c - tl.dot(p_c, s, input_precision=DOT_PREC)
            tl.store(Writes_ptr + u_bh + c * chunk_u_stride + offs_l[:, None] * 64 + offs_v[None, :], w_c)

            dk_t = tl.load(DKt_ptr + dk_bh + c * chunk_dk_stride + offs_k[:, None] * 32 + offs_l[None, :])
            fd = tl.load(FD_ptr + fd_bh + c * chunk_fd_stride + offs_k)
            s = s * fd[:, None] + tl.dot(dk_t, w_c, input_precision=DOT_PREC)

        tl.store(Sfinal_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :], s)

    @triton.jit
    def _kda_chunk_state_bwd_kernel(
        P_ptr,
        DKt_ptr,
        FD_ptr,
        States_ptr,
        Writes_ptr,
        dStates_ptr,
        dWrites_ptr,
        dSfinal_ptr,
        dU_ptr,
        dP_ptr,
        dDKt_ptr,
        dFD_ptr,
        dS0_ptr,
        num_chunks,
        DOT_PREC: tl.constexpr,
    ):
        """Exact reverse-mode backward for the on-chip chunk state recurrence (L=32, K=64, V=64)."""
        bh = tl.program_id(0)
        offs_k = tl.arange(0, 64)
        offs_v = tl.arange(0, 64)
        offs_l = tl.arange(0, 32)

        s0_base = bh * (64 * 64)
        ds = tl.load(dSfinal_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :])

        chunk_u_stride = 32 * 64
        chunk_p_stride = 32 * 64
        chunk_dk_stride = 64 * 32
        chunk_fd_stride = 64
        chunk_s_stride = 64 * 64

        u_bh = bh * num_chunks * chunk_u_stride
        p_bh = bh * num_chunks * chunk_p_stride
        dk_bh = bh * num_chunks * chunk_dk_stride
        fd_bh = bh * num_chunks * chunk_fd_stride
        st_bh = bh * num_chunks * chunk_s_stride

        for step in range(0, num_chunks):
            c = num_chunks - 1 - step
            s_c = tl.load(States_ptr + st_bh + c * chunk_s_stride + offs_k[:, None] * 64 + offs_v[None, :])
            w_c = tl.load(Writes_ptr + u_bh + c * chunk_u_stride + offs_l[:, None] * 64 + offs_v[None, :])
            p_c = tl.load(P_ptr + p_bh + c * chunk_p_stride + offs_l[:, None] * 64 + offs_k[None, :])
            dk_t = tl.load(DKt_ptr + dk_bh + c * chunk_dk_stride + offs_k[:, None] * 32 + offs_l[None, :])
            fd = tl.load(FD_ptr + fd_bh + c * chunk_fd_stride + offs_k)

            dst_c = tl.load(dStates_ptr + st_bh + c * chunk_s_stride + offs_k[:, None] * 64 + offs_v[None, :])
            dw_in = tl.load(dWrites_ptr + u_bh + c * chunk_u_stride + offs_l[:, None] * 64 + offs_v[None, :])

            # S_{c+1} = S_c * fd[:, None] + dk_t @ w_c
            ddk_t = tl.dot(ds, tl.trans(w_c), input_precision=DOT_PREC)
            dfd = tl.sum(ds * s_c, axis=1)
            dw_tot = dw_in + tl.dot(tl.trans(dk_t), ds, input_precision=DOT_PREC)

            # w_c = u_c - p_c @ s_c
            dp_c = -tl.dot(dw_tot, tl.trans(s_c), input_precision=DOT_PREC)
            ds = dst_c + ds * fd[:, None] - tl.dot(tl.trans(p_c), dw_tot, input_precision=DOT_PREC)

            tl.store(dU_ptr + u_bh + c * chunk_u_stride + offs_l[:, None] * 64 + offs_v[None, :], dw_tot)
            tl.store(dP_ptr + p_bh + c * chunk_p_stride + offs_l[:, None] * 64 + offs_k[None, :], dp_c)
            tl.store(dDKt_ptr + dk_bh + c * chunk_dk_stride + offs_k[:, None] * 32 + offs_l[None, :], ddk_t)
            tl.store(dFD_ptr + fd_bh + c * chunk_fd_stride + offs_k, dfd)

        tl.store(dS0_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :], ds)

    @triton.jit
    def _kda_step_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        LD_ptr,
        B_ptr,
        Sin_ptr,
        Out_ptr,
        Sout_ptr,
    ):
        """Fused single-step KDA decode (K=64, V=64): reads S once, writes S once."""
        bh = tl.program_id(0)
        offs_k = tl.arange(0, 64)
        offs_v = tl.arange(0, 64)

        vec_base = bh * 64
        mat_base = bh * (64 * 64)

        q = tl.load(Q_ptr + vec_base + offs_k)
        k = tl.load(K_ptr + vec_base + offs_k)
        v = tl.load(V_ptr + vec_base + offs_v)
        ld = tl.load(LD_ptr + vec_base + offs_k)
        beta = tl.load(B_ptr + bh)
        s = tl.load(Sin_ptr + mat_base + offs_k[:, None] * 64 + offs_v[None, :])

        decayed = s * tl.exp(ld)[:, None]
        predicted = tl.sum(decayed * k[:, None], axis=0)
        residual = beta * (v - predicted)
        s_new = decayed + k[:, None] * residual[None, :]
        out = tl.sum(s_new * q[:, None], axis=0)

        tl.store(Sout_ptr + mat_base + offs_k[:, None] * 64 + offs_v[None, :], s_new)
        tl.store(Out_ptr + vec_base + offs_v, out)

    @triton.jit
    def _kda_projected_step_kernel(
        Packed, State, Mask, Norm, Output, NextState,
        H: tl.constexpr, EPS: tl.constexpr,
    ):
        """Consume one packed [Q,K,V,decay,beta,gate] row per lane."""
        bh = tl.program_id(0)
        lane = bh // H
        head = bh % H
        dim = tl.arange(0, 64)
        width: tl.constexpr = H * 64
        row = Packed + lane * (5 * width + H)
        col = head * 64 + dim
        q = tl.load(row + col).to(tl.float32)
        k = tl.load(row + width + col).to(tl.float32)
        v = tl.load(row + 2 * width + col).to(tl.float32)
        decay = tl.load(row + 3 * width + col).to(tl.float32)
        beta = tl.sigmoid(tl.load(row + 4 * width + head).to(tl.float32))
        gate = tl.sigmoid(tl.load(row + 4 * width + H + col).to(tl.float32))
        valid = tl.load(Mask + lane)
        q = q / tl.maximum(tl.sqrt(tl.sum(q*q, 0)), EPS)
        k = k / tl.maximum(tl.sqrt(tl.sum(k*k, 0)), EPS)
        offset = bh * 4096 + dim[:, None] * 64 + dim[None, :]
        old = tl.load(State + offset)
        # exp(-softplus(d)) = sigmoid(-d).
        decayed = old * tl.sigmoid(-decay)[:, None]
        residual = beta * (v - tl.sum(decayed * k[:, None], 0))
        new = tl.where(valid, decayed + k[:, None] * residual[None, :], old)
        tl.store(NextState + offset, new)
        out = tl.sum(new * q[:, None], 0)
        out = out * tl.rsqrt(tl.sum(out*out, 0) / 64 + EPS)
        out = out * tl.load(Norm + dim).to(tl.float32) * gate
        tl.store(Output + bh * 64 + dim, tl.where(valid, out, 0.0))

    @triton.jit
    def _kda_projected_step_inplace_kernel(
        Packed,
        State,
        Mask,
        Norm,
        Output,
        H: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """In-place zero-allocation single-step KDA kernel with early exit on masked lanes."""
        bh = tl.program_id(0)
        lane = bh // H
        dim = tl.arange(0, 64)
        valid = tl.load(Mask + lane)
        if not valid:
            tl.store(Output + bh * 64 + dim, tl.zeros((64,), dtype=tl.float32))
            return
        head = bh % H
        width: tl.constexpr = H * 64
        row = Packed + lane * (5 * width + H)
        col = head * 64 + dim
        q = tl.load(row + col).to(tl.float32)
        k = tl.load(row + width + col).to(tl.float32)
        v = tl.load(row + 2 * width + col).to(tl.float32)
        decay = tl.load(row + 3 * width + col).to(tl.float32)
        beta = tl.sigmoid(tl.load(row + 4 * width + head).to(tl.float32))
        gate = tl.sigmoid(tl.load(row + 4 * width + H + col).to(tl.float32))
        q = q / tl.maximum(tl.sqrt(tl.sum(q * q, 0)), EPS)
        k = k / tl.maximum(tl.sqrt(tl.sum(k * k, 0)), EPS)
        offset = bh * 4096 + dim[:, None] * 64 + dim[None, :]
        old = tl.load(State + offset)
        decayed = old * tl.sigmoid(-decay)[:, None]
        residual = beta * (v - tl.sum(decayed * k[:, None], 0))
        new = decayed + k[:, None] * residual[None, :]
        tl.store(State + offset, new)
        out = tl.sum(new * q[:, None], 0)
        out = out * tl.rsqrt(tl.sum(out * out, 0) / 64 + EPS)
        out = out * tl.load(Norm + dim).to(tl.float32) * gate
        tl.store(Output + bh * 64 + dim, out)

    @triton.jit
    def _inv_tril16_in_regs(L16):
        """Exact 15-step row forward substitution for 16x16 `(I + L16)^{-1}` in registers."""
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        inv = (r[:, None] == c[None, :]).to(tl.float32)
        for i in tl.static_range(1, 16):
            row_mask = r == i
            l_row = tl.sum(tl.where(row_mask[:, None], L16, 0.0), axis=0)
            l_row = tl.where(c < i, l_row, 0.0)
            new_row = -tl.sum(l_row[:, None] * inv, axis=0)
            new_row = tl.where(c == i, 1.0, tl.where(c < i, new_row, 0.0))
            inv = tl.where(row_mask[:, None], new_row[None, :], inv)
        return inv

    @triton.jit
    def _kda_inv_tril32_fwd_kernel(Lower_ptr, Inv_ptr, total_chunks):
        """Single-launch exact `(I + Lower)^{-1}` for `[total_chunks, 32, 32]` in IEEE FP32."""
        cid = tl.program_id(0)
        if cid >= total_chunks:
            return
        base = cid * 1024
        lo = tl.arange(0, 16)
        hi = 16 + tl.arange(0, 16)
        strict_lt = lo[:, None] > lo[None, :]

        l00 = tl.where(strict_lt, tl.load(Lower_ptr + base + lo[:, None] * 32 + lo[None, :]), 0.0)
        l10 = tl.load(Lower_ptr + base + hi[:, None] * 32 + lo[None, :])
        l11 = tl.where(strict_lt, tl.load(Lower_ptr + base + hi[:, None] * 32 + hi[None, :]), 0.0)

        inv00 = _inv_tril16_in_regs(l00)
        inv11 = _inv_tril16_in_regs(l11)
        tmp = tl.dot(l10, inv00, input_precision="ieee")
        inv10 = -tl.dot(inv11, tmp, input_precision="ieee")
        zeros = tl.zeros((16, 16), dtype=tl.float32)

        tl.store(Inv_ptr + base + lo[:, None] * 32 + lo[None, :], inv00)
        tl.store(Inv_ptr + base + lo[:, None] * 32 + hi[None, :], zeros)
        tl.store(Inv_ptr + base + hi[:, None] * 32 + lo[None, :], inv10)
        tl.store(Inv_ptr + base + hi[:, None] * 32 + hi[None, :], inv11)

    @triton.jit
    def _kda_inv_tril32_bwd_kernel(Inv_ptr, dInv_ptr, dLower_ptr, total_chunks):
        """Exact block-triangular backward `dLower = tril(- Inv^T @ dInv @ Inv^T, -1)`."""
        cid = tl.program_id(0)
        if cid >= total_chunks:
            return
        base = cid * 1024
        lo = tl.arange(0, 16)
        hi = 16 + tl.arange(0, 16)
        diag_le = lo[:, None] >= lo[None, :]
        strict_lt = lo[:, None] > lo[None, :]

        y00 = tl.load(Inv_ptr + base + lo[:, None] * 32 + lo[None, :])
        y10 = tl.load(Inv_ptr + base + hi[:, None] * 32 + lo[None, :])
        y11 = tl.load(Inv_ptr + base + hi[:, None] * 32 + hi[None, :])

        g00 = tl.where(diag_le, tl.load(dInv_ptr + base + lo[:, None] * 32 + lo[None, :]), 0.0)
        g10 = tl.load(dInv_ptr + base + hi[:, None] * 32 + lo[None, :])
        g11 = tl.where(diag_le, tl.load(dInv_ptr + base + hi[:, None] * 32 + hi[None, :]), 0.0)

        y00_t = tl.trans(y00)
        y10_t = tl.trans(y10)
        y11_t = tl.trans(y11)

        m00 = tl.dot(g00, y00_t, input_precision="ieee")
        m10 = tl.dot(g10, y00_t, input_precision="ieee")
        m11 = tl.dot(g10, y10_t, input_precision="ieee") + tl.dot(g11, y11_t, input_precision="ieee")

        dl00 = -(tl.dot(y00_t, m00, input_precision="ieee") + tl.dot(y10_t, m10, input_precision="ieee"))
        dl10 = -tl.dot(y11_t, m10, input_precision="ieee")
        dl11 = -tl.dot(y11_t, m11, input_precision="ieee")

        dl00 = tl.where(strict_lt, dl00, 0.0)
        dl11 = tl.where(strict_lt, dl11, 0.0)
        zeros = tl.zeros((16, 16), dtype=tl.float32)

        tl.store(dLower_ptr + base + lo[:, None] * 32 + lo[None, :], dl00)
        tl.store(dLower_ptr + base + lo[:, None] * 32 + hi[None, :], zeros)
        tl.store(dLower_ptr + base + hi[:, None] * 32 + lo[None, :], dl10)
        tl.store(dLower_ptr + base + hi[:, None] * 32 + hi[None, :], dl11)

    @triton.jit
    def _kda_chunk_state_v2_fwd_kernel(
        U_ptr,
        P_ptr,
        DKt_ptr,
        FD_ptr,
        S0_ptr,
        Reset_ptr,
        States_ptr,
        Writes_ptr,
        Sfinal_ptr,
        num_chunks,
        H: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_RESET: tl.constexpr,
    ):
        """V-split chunk state forward: Grid=(B*H, 64//BLOCK_V), IEEE FP32, 0.0 parity error."""
        bh = tl.program_id(0)
        vid = tl.program_id(1)
        b_idx = bh // H

        offs_k = tl.arange(0, 64)
        offs_v = vid * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_l = tl.arange(0, 32)

        s0_base = bh * 4096
        s = tl.load(S0_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :])

        u_bh = bh * num_chunks * 2048
        p_bh = bh * num_chunks * 2048
        dk_bh = bh * num_chunks * 2048
        fd_bh = bh * num_chunks * 64
        st_bh = bh * num_chunks * 4096

        for c in range(0, num_chunks):
            if HAS_RESET:
                keep = tl.where(tl.load(Reset_ptr + b_idx * num_chunks + c) != 0, 0.0, 1.0)
                s = s * keep
            tl.store(States_ptr + st_bh + c * 4096 + offs_k[:, None] * 64 + offs_v[None, :], s)
            u_c = tl.load(U_ptr + u_bh + c * 2048 + offs_l[:, None] * 64 + offs_v[None, :])
            p_c = tl.load(P_ptr + p_bh + c * 2048 + offs_l[:, None] * 64 + offs_k[None, :])
            w_c = u_c - tl.dot(p_c, s, input_precision="ieee")
            tl.store(Writes_ptr + u_bh + c * 2048 + offs_l[:, None] * 64 + offs_v[None, :], w_c)

            dk_t = tl.load(DKt_ptr + dk_bh + c * 2048 + offs_k[:, None] * 32 + offs_l[None, :])
            fd = tl.load(FD_ptr + fd_bh + c * 64 + offs_k)
            s = s * fd[:, None] + tl.dot(dk_t, w_c, input_precision="ieee")

        tl.store(Sfinal_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :], s)

    @triton.jit
    def _kda_chunk_state_v2_bwd_scan_kernel(
        P_ptr,
        DKt_ptr,
        FD_ptr,
        Reset_ptr,
        dStates_ptr,
        dWrites_ptr,
        dSfinal_ptr,
        dU_ptr,
        dSnext_all_ptr,
        dS0_ptr,
        num_chunks,
        H: tl.constexpr,
        BLOCK_V: tl.constexpr,
        HAS_RESET: tl.constexpr,
    ):
        """Stage 1 Backward: Lean reverse scan over chunks without loading States/Writes."""
        bh = tl.program_id(0)
        vid = tl.program_id(1)
        b_idx = bh // H

        offs_k = tl.arange(0, 64)
        offs_v = vid * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_l = tl.arange(0, 32)

        s0_base = bh * 4096
        ds = tl.load(dSfinal_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :])

        u_bh = bh * num_chunks * 2048
        p_bh = bh * num_chunks * 2048
        dk_bh = bh * num_chunks * 2048
        fd_bh = bh * num_chunks * 64
        st_bh = bh * num_chunks * 4096

        for step in range(0, num_chunks):
            c = num_chunks - 1 - step
            tl.store(dSnext_all_ptr + st_bh + c * 4096 + offs_k[:, None] * 64 + offs_v[None, :], ds)

            p_c = tl.load(P_ptr + p_bh + c * 2048 + offs_l[:, None] * 64 + offs_k[None, :])
            dk_t = tl.load(DKt_ptr + dk_bh + c * 2048 + offs_k[:, None] * 32 + offs_l[None, :])
            fd = tl.load(FD_ptr + fd_bh + c * 64 + offs_k)
            dst_c = tl.load(dStates_ptr + st_bh + c * 4096 + offs_k[:, None] * 64 + offs_v[None, :])
            dw_in = tl.load(dWrites_ptr + u_bh + c * 2048 + offs_l[:, None] * 64 + offs_v[None, :])

            dw_tot = dw_in + tl.dot(tl.trans(dk_t), ds, input_precision="ieee")
            tl.store(dU_ptr + u_bh + c * 2048 + offs_l[:, None] * 64 + offs_v[None, :], dw_tot)

            ds = dst_c + ds * fd[:, None] - tl.dot(tl.trans(p_c), dw_tot, input_precision="ieee")
            if HAS_RESET:
                keep = tl.where(tl.load(Reset_ptr + b_idx * num_chunks + c) != 0, 0.0, 1.0)
                ds = ds * keep

        tl.store(dS0_ptr + s0_base + offs_k[:, None] * 64 + offs_v[None, :], ds)

    @triton.jit
    def _kda_chunk_state_v2_bwd_params_kernel(
        States_ptr,
        Writes_ptr,
        dSnext_all_ptr,
        dU_ptr,
        dP_ptr,
        dDKt_ptr,
        dFD_ptr,
        total_chunks,
    ):
        """Stage 2 Backward: 100% chunk-parallel parameter gradients (dP, dDKt, dFD)."""
        cid = tl.program_id(0)
        if cid >= total_chunks:
            return
        offs_k = tl.arange(0, 64)
        offs_v = tl.arange(0, 64)
        offs_l = tl.arange(0, 32)

        st_base = cid * 4096
        u_base = cid * 2048

        ds_next = tl.load(dSnext_all_ptr + st_base + offs_k[:, None] * 64 + offs_v[None, :])
        s_c = tl.load(States_ptr + st_base + offs_k[:, None] * 64 + offs_v[None, :])
        w_c = tl.load(Writes_ptr + u_base + offs_l[:, None] * 64 + offs_v[None, :])
        dw_tot = tl.load(dU_ptr + u_base + offs_l[:, None] * 64 + offs_v[None, :])

        ddk_t = tl.dot(ds_next, tl.trans(w_c), input_precision="ieee")
        dp_c = -tl.dot(dw_tot, tl.trans(s_c), input_precision="ieee")
        dfd = tl.sum(ds_next * s_c, axis=1)

        tl.store(dDKt_ptr + u_base + offs_k[:, None] * 32 + offs_l[None, :], ddk_t)
        tl.store(dP_ptr + u_base + offs_l[:, None] * 64 + offs_k[None, :], dp_c)
        tl.store(dFD_ptr + cid * 64 + offs_k, dfd)

    class _TritonInvUnitLowerTriFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, lower: torch.Tensor) -> torch.Tensor:
            lower = lower.contiguous()
            total_chunks = lower.numel() // 1024
            inv = torch.empty_like(lower)
            _kda_inv_tril32_fwd_kernel[(total_chunks,)](lower, inv, total_chunks, num_warps=4)
            ctx.save_for_backward(inv)
            return inv

        @staticmethod
        def backward(ctx, dinv: torch.Tensor):
            (inv,) = ctx.saved_tensors
            dinv = dinv.contiguous()
            total_chunks = inv.numel() // 1024
            dlower = torch.empty_like(inv)
            _kda_inv_tril32_bwd_kernel[(total_chunks,)](inv, dinv, dlower, total_chunks, num_warps=4)
            return dlower

    class _KDAChunkStateV2Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            U: torch.Tensor,
            P: torch.Tensor,
            decayed_keys_t: torch.Tensor,
            final_decay_exp: torch.Tensor,
            state0: torch.Tensor,
            chunk_reset: torch.Tensor | None = None,
            block_v: int = 16,
        ):
            U = U.contiguous()
            P = P.contiguous()
            decayed_keys_t = decayed_keys_t.contiguous()
            final_decay_exp = final_decay_exp.contiguous()
            state0 = state0.contiguous()
            has_reset = chunk_reset is not None
            if has_reset:
                chunk_reset = chunk_reset.to(torch.int32).contiguous()
            B, H, N, L, V = U.shape
            K = P.shape[-1]
            states_all = torch.empty((B, H, N, K, V), device=U.device, dtype=torch.float32)
            writes_all = torch.empty_like(U)
            s_final = torch.empty_like(state0)
            _kda_chunk_state_v2_fwd_kernel[(B * H, V // block_v)](
                U, P, decayed_keys_t, final_decay_exp, state0,
                chunk_reset if has_reset else U,
                states_all, writes_all, s_final, N,
                H=H, BLOCK_V=block_v, HAS_RESET=has_reset, num_warps=4,
            )
            ctx.save_for_backward(
                P, decayed_keys_t, final_decay_exp, states_all, writes_all,
                chunk_reset if has_reset else torch.empty(0, device=U.device),
            )
            ctx.has_reset = has_reset
            ctx.block_v = block_v
            return states_all, writes_all, s_final

        @staticmethod
        def backward(ctx, d_states: torch.Tensor, d_writes: torch.Tensor, d_sfinal: torch.Tensor):
            P, decayed_keys_t, final_decay_exp, states_all, writes_all, chunk_reset = ctx.saved_tensors
            B, H, N, L, K = P.shape
            V = writes_all.shape[-1]
            d_states = d_states.contiguous() if d_states is not None else torch.zeros_like(states_all)
            d_writes = d_writes.contiguous() if d_writes is not None else torch.zeros_like(writes_all)
            d_sfinal = d_sfinal.contiguous() if d_sfinal is not None else torch.zeros((B, H, K, V), device=P.device, dtype=torch.float32)
            dU = torch.empty_like(writes_all)
            dP = torch.empty_like(P)
            dDKt = torch.empty_like(decayed_keys_t)
            dFD = torch.empty_like(final_decay_exp)
            dS0 = torch.empty((B, H, K, V), device=P.device, dtype=torch.float32)
            ds_next_all = torch.empty_like(states_all)
            block_v = ctx.block_v
            _kda_chunk_state_v2_bwd_scan_kernel[(B * H, V // block_v)](
                P, decayed_keys_t, final_decay_exp,
                chunk_reset if ctx.has_reset else P,
                d_states, d_writes, d_sfinal, dU, ds_next_all, dS0, N,
                H=H, BLOCK_V=block_v, HAS_RESET=ctx.has_reset, num_warps=4,
            )
            total_chunks = B * H * N
            _kda_chunk_state_v2_bwd_params_kernel[(total_chunks,)](
                states_all, writes_all, ds_next_all, dU, dP, dDKt, dFD, total_chunks, num_warps=4,
            )
            return dU, dP, dDKt, dFD, dS0, None, None

    class _KDAIntraChunkFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qc: torch.Tensor, kc: torch.Tensor, cumulative: torch.Tensor):
            qc = qc.contiguous()
            kc = kc.contiguous()
            cumulative = cumulative.contiguous()
            B, H, N, L, K = qc.shape
            total_chunks = B * H * N
            kk = torch.empty((B, H, N, L, L), device=qc.device, dtype=torch.float32)
            qk = torch.empty((B, H, N, L, L), device=qc.device, dtype=torch.float32)
            _kda_intra_fwd_kernel[(total_chunks, 3)](
                qc, kc, cumulative, kk, qk, total_chunks, K_DIM=64, BLOCK_D=8, num_warps=4
            )
            ctx.save_for_backward(qc, kc, cumulative)
            return kk, qk

        @staticmethod
        def backward(ctx, dkk: torch.Tensor, dqk: torch.Tensor):
            qc, kc, cumulative = ctx.saved_tensors
            B, H, N, L, K = qc.shape
            total_chunks = B * H * N
            dkk = dkk.contiguous() if dkk is not None else torch.zeros((B, H, N, L, L), device=qc.device, dtype=torch.float32)
            dqk = dqk.contiguous() if dqk is not None else torch.zeros((B, H, N, L, L), device=qc.device, dtype=torch.float32)
            dq = torch.empty_like(qc)
            dk = torch.empty_like(kc)
            dc = torch.empty_like(cumulative)
            _kda_intra_bwd_kernel[(total_chunks, K // 8)](
                qc, kc, cumulative, dkk, dqk, dq, dk, dc, total_chunks, K_DIM=64, BLOCK_D=8, num_warps=4
            )
            return dq, dk, dc

    class _KDAChunkStateFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            U: torch.Tensor,
            P: torch.Tensor,
            decayed_keys_t: torch.Tensor,
            final_decay_exp: torch.Tensor,
            state0: torch.Tensor,
            allow_tf32: bool,
        ):
            U = U.contiguous()
            P = P.contiguous()
            decayed_keys_t = decayed_keys_t.contiguous()
            final_decay_exp = final_decay_exp.contiguous()
            state0 = state0.contiguous()
            B, H, N, L, V = U.shape
            K = P.shape[-1]
            states_all = torch.empty((B, H, N, K, V), device=U.device, dtype=torch.float32)
            writes_all = torch.empty_like(U)
            s_final = torch.empty_like(state0)
            dot_prec = "tf32" if allow_tf32 else "ieee"
            _kda_chunk_state_fwd_kernel[(B * H,)](
                U, P, decayed_keys_t, final_decay_exp, state0,
                states_all, writes_all, s_final, N, DOT_PREC=dot_prec, num_warps=4,
            )
            ctx.save_for_backward(P, decayed_keys_t, final_decay_exp, states_all, writes_all)
            ctx.dot_prec = dot_prec
            return states_all, writes_all, s_final

        @staticmethod
        def backward(ctx, d_states: torch.Tensor, d_writes: torch.Tensor, d_sfinal: torch.Tensor):
            P, decayed_keys_t, final_decay_exp, states_all, writes_all = ctx.saved_tensors
            B, H, N, L, K = P.shape
            V = writes_all.shape[-1]
            d_states = d_states.contiguous() if d_states is not None else torch.zeros_like(states_all)
            d_writes = d_writes.contiguous() if d_writes is not None else torch.zeros_like(writes_all)
            d_sfinal = d_sfinal.contiguous() if d_sfinal is not None else torch.zeros((B, H, K, V), device=P.device, dtype=torch.float32)
            dU = torch.empty_like(writes_all)
            dP = torch.empty_like(P)
            dDKt = torch.empty_like(decayed_keys_t)
            dFD = torch.empty_like(final_decay_exp)
            dS0 = torch.empty((B, H, K, V), device=P.device, dtype=torch.float32)
            _kda_chunk_state_bwd_kernel[(B * H,)](
                P, decayed_keys_t, final_decay_exp, states_all, writes_all,
                d_states, d_writes, d_sfinal,
                dU, dP, dDKt, dFD, dS0,
                N, DOT_PREC=ctx.dot_prec, num_warps=4,
            )
            return dU, dP, dDKt, dFD, dS0, None


def triton_kda_intra_chunk(qc: torch.Tensor, kc: torch.Tensor, cumulative: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _KDAIntraChunkFn.apply(qc, kc, cumulative)


def triton_inv_unit_lower_tri(lower: torch.Tensor) -> torch.Tensor:
    return _TritonInvUnitLowerTriFn.apply(lower)


def triton_kda_chunk_state(
    U: torch.Tensor,
    P: torch.Tensor,
    decayed_keys_t: torch.Tensor,
    final_decay_exp: torch.Tensor,
    state0: torch.Tensor,
    chunk_reset: torch.Tensor | None = None,
    block_v: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact IEEE FP32 V-split 640-CTA scan + 3840-CTA parallel backward (0.0 parity error vs v1).
    if U.shape[-1] == 64 and U.shape[-2] == 32 and P.shape[-1] == 64 and block_v in (16, 32, 64):
        return _KDAChunkStateV2Fn.apply(U, P, decayed_keys_t, final_decay_exp, state0, chunk_reset, block_v)
    allow_tf32 = False
    return _KDAChunkStateFn.apply(U, P, decayed_keys_t, final_decay_exp, state0, allow_tf32)


def triton_projected_kda_step_inplace(packed, state_matrix, time_mask, norm_weight, eps, output_dtype):
    batch, heads = state_matrix.shape[:2]
    output = torch.empty((batch, 1, heads * 64), device=packed.device, dtype=output_dtype)
    _kda_projected_step_inplace_kernel[(batch * heads,)](
        packed, state_matrix, time_mask, norm_weight, output, H=heads, EPS=eps, num_warps=4,
    )
    return output


def triton_kda_step(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    ld0: torch.Tensor,
    b0: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-step KDA forward (inference/no-grad) for K=64, V=64."""
    q0 = q0.contiguous()
    k0 = k0.contiguous()
    v0 = v0.contiguous()
    ld0 = ld0.contiguous()
    b0 = b0.contiguous()
    state = state.contiguous()
    B, H, _ = q0.shape
    out = torch.empty_like(v0)
    s_new = torch.empty_like(state)
    _kda_step_fwd_kernel[(B * H,)](q0, k0, v0, ld0, b0, state, out, s_new, num_warps=4)
    return out, s_new


def triton_projected_kda_step(packed, state, time_mask, norm_weight, eps, output_dtype):
    batch, heads = state.shape[:2]
    state = state.contiguous()
    next_state = torch.empty_like(state)
    output = torch.empty((batch, 1, heads*64), device=packed.device, dtype=output_dtype)
    _kda_projected_step_kernel[(batch*heads,)](
        packed, state, time_mask.contiguous(), norm_weight, output, next_state,
        H=heads, EPS=eps, num_warps=4,
    )
    return output, next_state
