import torch
import triton
import triton.language as tl
from torch import Tensor
from math import ceil

@triton.jit
def rational_fwd_splitk_kernel(
    x_ptr,            # [B, din]
    a_ptr,            # [dout, din, 4]
    b_ptr,            # [dout, din, 3]
    out_ptr,          # [B, dout]
    B: tl.constexpr,
    dout: tl.constexpr,
    din: tl.constexpr,
    M: tl.constexpr,  # 4
    N: tl.constexpr,  # 3
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_K: tl.constexpr,  # per-split K length
    ):
    pid_m = tl.program_id(0)  # tile over batch rows
    pid_n = tl.program_id(1)  # tile over output channels
    pid_s = tl.program_id(2)  # K split id

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < B
    col_mask = cols < dout

    k_start = pid_s * CHUNK_K
    k_end = k_start + CHUNK_K  # exclusive upper bound for this split

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Single loop over this split's K-chunk
    for k in range(0, CHUNK_K):
        kk = k_start + k
        k_valid = (kk < din) & (kk < k_end)

        x_ptrs_k = x_ptr + rows * din + kk
        x = tl.load(x_ptrs_k, mask=row_mask & k_valid, other=0.0).to(tl.float32)
        x2d = x[:, None]
        ax = tl.abs(x2d)

        a_base = cols * (din * M) + kk * M
        b_base = cols * (din * N) + kk * N

        a0 = tl.load(a_ptr + a_base + 0, mask=col_mask & k_valid, other=0.0)[None, :]
        a1 = tl.load(a_ptr + a_base + 1, mask=col_mask & k_valid, other=0.0)[None, :]
        a2 = tl.load(a_ptr + a_base + 2, mask=col_mask & k_valid, other=0.0)[None, :]
        a3 = tl.load(a_ptr + a_base + 3, mask=col_mask & k_valid, other=0.0)[None, :]

        b0 = tl.abs(tl.load(b_ptr + b_base + 0, mask=col_mask & k_valid, other=0.0))[None, :]
        b1 = tl.abs(tl.load(b_ptr + b_base + 1, mask=col_mask & k_valid, other=0.0))[None, :]
        b2 = tl.abs(tl.load(b_ptr + b_base + 2, mask=col_mask & k_valid, other=0.0))[None, :]

        P = a3
        P = tl.fma(P, x2d, a2)
        P = tl.fma(P, x2d, a1)
        P = tl.fma(P, x2d, a0)

        Q = b2
        Q = tl.fma(Q, ax, b1)
        Q = tl.fma(Q, ax, b0)
        Q = tl.fma(Q, ax, 1.0)

        acc += P / Q

    out_ptrs = out_ptr + rows[:, None] * dout + cols[None, :]
    # Atomically accumulate this split’s partials
    tl.atomic_add(out_ptrs, acc, mask=row_mask[:, None] & col_mask[None, :])

def rational_fwd_triton_flash(x, n, d):
    bsz, seq_len, din = x.shape
    B = bsz * seq_len
    dout = n.shape[0]
    M, N = 4, 3

    BLOCK_M = 256
    BLOCK_N = 16
    KS = 4

    CHUNK_K = (din + KS - 1) // KS
    x_flat = x.contiguous().view(B, din)
    out = torch.zeros((B, dout), dtype=x.dtype, device=x.device)


    grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(dout, BLOCK_N), KS)
    rational_fwd_splitk_kernel[grid](
        x_flat, n.contiguous(), d.contiguous(), out,
        B, dout, din, M, N,
        BLOCK_M, BLOCK_N, CHUNK_K
    )
    return out.view(bsz, seq_len, dout)

@triton.jit
def rational_bwd_params_splitk_kernel(
grad_o_ptr,  # [B, dout]
x_ptr,       # [B, din]
a_ptr,       # [dout, din, 4]
b_ptr,       # [dout, din, 3]
d_a_ptr,     # [dout, din, 4]
d_b_ptr,     # [dout, din, 3]
B: tl.constexpr,
dout: tl.constexpr,
din: tl.constexpr,
M: tl.constexpr,  # 4
N: tl.constexpr,  # 3
BLOCK_M: tl.constexpr,
BLOCK_N: tl.constexpr,
BLOCK_K: tl.constexpr,
CHUNK_M: tl.constexpr,  # rows per split across B
):
    pid_n = tl.program_id(0)  # tile over dout
    pid_k = tl.program_id(1)  # tile over din
    pid_s = tl.program_id(2)  # split id over batch
    col_idx = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    col_mask = col_idx < dout

    k_base = pid_k * BLOCK_K

    # batch chunk bounds
    m_start = pid_s * CHUNK_M
    # Loop over each input feature in this din tile
    for kk in tl.static_range(0, BLOCK_K):
        k = k_base + kk
        k_valid = k < din

        # Accumulators over this batch-chunk for (col_idx, k)
        da0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        da1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        da2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        da3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        db0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        db1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        db2 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        # Reduce over batch chunk in BLOCK_M steps
        for m0 in range(0, CHUNK_M, BLOCK_M):
            row_idx = m_start + m0 + tl.arange(0, BLOCK_M)
            row_mask = (row_idx < B) & (row_idx < m_start + CHUNK_M)

            # grad tile [BM, BN]
            go_ptrs = grad_o_ptr + row_idx[:, None] * dout + col_idx[None, :]
            grad_tile = tl.load(go_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)

            # x column [BM]
            x_ptrs_k = x_ptr + row_idx * din + k
            xk = tl.load(x_ptrs_k, mask=row_mask & k_valid, other=0.0).to(tl.float32)
            xk2d = xk[:, None]
            ax = tl.abs(xk2d)
            x2 = xk2d * xk2d
            x3 = x2 * xk2d
            ax2 = ax * ax
            ax3 = ax2 * ax

            # coeffs [BN] for (col_idx, k)
            a_base = col_idx * (din * M) + k * M
            b_base = col_idx * (din * N) + k * N

            a0k = tl.load(a_ptr + a_base + 0, mask=col_mask & k_valid, other=0.0)
            a1k = tl.load(a_ptr + a_base + 1, mask=col_mask & k_valid, other=0.0)
            a2k = tl.load(a_ptr + a_base + 2, mask=col_mask & k_valid, other=0.0)
            a3k = tl.load(a_ptr + a_base + 3, mask=col_mask & k_valid, other=0.0)

            b0k = tl.load(b_ptr + b_base + 0, mask=col_mask & k_valid, other=0.0)
            b1k = tl.load(b_ptr + b_base + 1, mask=col_mask & k_valid, other=0.0)
            b2k = tl.load(b_ptr + b_base + 2, mask=col_mask & k_valid, other=0.0)

            b0_abs = tl.abs(b0k)
            b1_abs = tl.abs(b1k)
            b2_abs = tl.abs(b2k)

            # expand coeffs to [1, BN]
            a0k = a0k[None, :]
            a1k = a1k[None, :]
            a2k = a2k[None, :]
            a3k = a3k[None, :]

            b0_abs = b0_abs[None, :]
            b1_abs = b1_abs[None, :]
            b2_abs = b2_abs[None, :]

            # P, Q
            P = a0k + a1k * xk2d + a2k * x2 + a3k * x3
            Q = 1.0 + b0_abs * ax + b1_abs * ax2 + b2_abs * ax3

            invQ = 1.0 / Q
            mpq2 = -(P * invQ) * invQ  # -P / Q^2

            # d_a partials (reduce over BM -> [BN])
            da0 += tl.sum(grad_tile * invQ, axis=0)
            da1 += tl.sum(grad_tile * invQ * xk2d, axis=0)
            da2 += tl.sum(grad_tile * invQ * x2, axis=0)
            da3 += tl.sum(grad_tile * invQ * x3, axis=0)

            # d_b partials with sign of original b
            sign_b0 = tl.where(b0k[None, :] < 0, -1.0, 1.0)
            sign_b1 = tl.where(b1k[None, :] < 0, -1.0, 1.0)
            sign_b2 = tl.where(b2k[None, :] < 0, -1.0, 1.0)

            db0 += tl.sum(mpq2 * sign_b0 * ax * grad_tile, axis=0)
            db1 += tl.sum(mpq2 * sign_b1 * ax2 * grad_tile, axis=0)
            db2 += tl.sum(mpq2 * sign_b2 * ax3 * grad_tile, axis=0)

        # Atomically accumulate this batch-chunk’s partials
        cmask = col_mask & k_valid
        base_a = col_idx * (din * M) + k * M
        base_b = col_idx * (din * N) + k * N

        tl.atomic_add(d_a_ptr + base_a + 0, da0, mask=cmask)
        tl.atomic_add(d_a_ptr + base_a + 1, da1, mask=cmask)
        tl.atomic_add(d_a_ptr + base_a + 2, da2, mask=cmask)
        tl.atomic_add(d_a_ptr + base_a + 3, da3, mask=cmask)

        tl.atomic_add(d_b_ptr + base_b + 0, db0, mask=cmask)
        tl.atomic_add(d_b_ptr + base_b + 1, db1, mask=cmask)
        tl.atomic_add(d_b_ptr + base_b + 2, db2, mask=cmask)


@triton.jit
def rational_bwd_input_splitk_kernel(
    grad_o_ptr,  # [B, dout]
    x_ptr,       # [B, din]
    a_ptr,       # [dout, din, 4]
    b_ptr,       # [dout, din, 3]
    d_x_ptr,     # [B, din]
    B: tl.constexpr,
    dout: tl.constexpr,
    din: tl.constexpr,
    M: tl.constexpr,  # 4
    N: tl.constexpr,  # 3
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNK_N: tl.constexpr,  # columns per split across dout
    ):
    pid_m = tl.program_id(0)  # tile over B
    pid_k = tl.program_id(1)  # tile over din
    pid_s = tl.program_id(2)  # split id over dout
    row_idx = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_idx < B

    k_base = pid_k * BLOCK_K
    n_start = pid_s * CHUNK_N

    # For each feature column in this K tile
    for kk in tl.static_range(0, BLOCK_K):
        k = k_base + kk
        k_valid = k < din

        # Accumulate one column of d_x over this dout-chunk
        dx_col = tl.zeros((BLOCK_M,), dtype=tl.float32)

        # Load x column once for this row tile
        x_ptrs_k = x_ptr + row_idx * din + k
        xk = tl.load(x_ptrs_k, mask=row_mask & k_valid, other=0.0).to(tl.float32)
        xk2d = xk[:, None]
        ax = tl.abs(xk2d)
        x2 = xk2d * xk2d
        x3 = x2 * xk2d
        ax2 = ax * ax
        ax3 = ax2 * ax

        # Reduce over this dout chunk in BN steps
        for n0 in range(0, CHUNK_N, BLOCK_N):
            col_idx = n_start + n0 + tl.arange(0, BLOCK_N)
            col_mask = (col_idx < dout) & (col_idx < n_start + CHUNK_N)

            # grad tile [BM, BN]
            go_ptrs = grad_o_ptr + row_idx[:, None] * dout + col_idx[None, :]
            grad_tile = tl.load(go_ptrs, mask=row_mask[:, None] & col_mask[None, :], other=0.0).to(tl.float32)

            # coefficients [BN] for (col_idx, k)
            a_base = col_idx * (din * M) + k * M
            b_base = col_idx * (din * N) + k * N

            a0k = tl.load(a_ptr + a_base + 0, mask=col_mask & k_valid, other=0.0)
            a1k = tl.load(a_ptr + a_base + 1, mask=col_mask & k_valid, other=0.0)
            a2k = tl.load(a_ptr + a_base + 2, mask=col_mask & k_valid, other=0.0)
            a3k = tl.load(a_ptr + a_base + 3, mask=col_mask & k_valid, other=0.0)

            b0k = tl.load(b_ptr + b_base + 0, mask=col_mask & k_valid, other=0.0)
            b1k = tl.load(b_ptr + b_base + 1, mask=col_mask & k_valid, other=0.0)
            b2k = tl.load(b_ptr + b_base + 2, mask=col_mask & k_valid, other=0.0)

            b0_abs = tl.abs(b0k)
            b1_abs = tl.abs(b1k)
            b2_abs = tl.abs(b2k)

            # expand coeffs to [1, BN]
            a0k = a0k[None, :]
            a1k = a1k[None, :]
            a2k = a2k[None, :]
            a3k = a3k[None, :]

            b0_abs = b0_abs[None, :]
            b1_abs = b1_abs[None, :]
            b2_abs = b2_abs[None, :]

            # P, Q
            P = a0k + a1k * xk2d + a2k * x2 + a3k * x3
            Q = 1.0 + b0_abs * ax + b1_abs * ax2 + b2_abs * ax3

            invQ = 1.0 / Q
            mpq2 = -(P * invQ) * invQ  # -P / Q^2

            # R and S
            R = a1k + 2.0 * a2k * xk2d + 3.0 * a3k * (x2)
            sign_x = tl.where(xk2d < 0, -1.0, 1.0)
            S = sign_x * (b0_abs + 2.0 * b1_abs * ax + 3.0 * b2_abs * ax2)

            dx_part = (R * invQ + S * mpq2) * grad_tile  # [BM, BN]
            dx_col += tl.sum(dx_part, axis=1)

        # Atomically accumulate this dout-chunk’s partial dx
        dx_ptrs_k = d_x_ptr + row_idx * din + k
        tl.atomic_add(dx_ptrs_k, dx_col, mask=row_mask & k_valid)

def rational_bwd_triton_flash(grad_output, x, n, d):
    B0, L, din = x.shape
    dout = grad_output.shape[-1]
    B = B0 * L
    x_flat = x.contiguous().view(B, din)
    grad_o_flat = grad_output.contiguous().view(B, dout)

    d_x = torch.zeros_like(x_flat, dtype=torch.float32)
    d_n = torch.zeros_like(n, dtype=torch.float32)
    d_d = torch.zeros_like(d, dtype=torch.float32)

    M, N = 4, 3
    BLOCK_M = 256
    BLOCK_N = 32
    BLOCK_K = 1
    KB_B = 4
    CHUNK_M = (B + KB_B - 1) // KB_B

    grid = (triton.cdiv(dout, BLOCK_N), triton.cdiv(din, BLOCK_K), KB_B)
    rational_bwd_params_splitk_kernel[grid](
        grad_o_flat, x_flat, n.contiguous(), d.contiguous(),
        d_n, d_d,
        B, dout, din, M, N,
        BLOCK_M, BLOCK_N, BLOCK_K, CHUNK_M
    )

    BLOCK_M = 256
    BLOCK_N = 16
    BLOCK_K = 4
    KN_N = 4 
    CHUNK_N = (dout + KN_N - 1) // KN_N
    grid = (triton.cdiv(B, BLOCK_M), triton.cdiv(din, BLOCK_K), KN_N)
    rational_bwd_input_splitk_kernel[grid](
        grad_o_flat, x_flat, n.contiguous(), d.contiguous(),
        d_x,
        B, dout, din, M, N,
        BLOCK_M, BLOCK_N, BLOCK_K, CHUNK_N
    )
    return d_x.view(B0, L, din), d_n, d_d


class RationalTriton_m4_n3(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, input, weight_numerator, weight_denominator):
        ctx.save_for_backward(input, weight_numerator, weight_denominator)
        out = rational_fwd_triton_flash(input, weight_numerator, weight_denominator)
        return out
    
    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, grad_output):
        x, n, d = ctx.saved_tensors
        dx, dn, dd = rational_bwd_triton_flash(grad_output, x, n, d)
        return dx, dn, dd