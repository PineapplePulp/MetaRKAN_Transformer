import torch
import triton
import triton.language as tl

# -----------------------------------------------------------------------------
# Triton backward kernel
# -----------------------------------------------------------------------------
@triton.jit
def _batched_matvec_backward_kernel(
    W_ptr, a_ptr, b_ptr, x_ptr, dy_ptr,      # inputs
    dW_ptr, da_ptr, db_ptr, dx_ptr,         # outputs
    M: tl.constexpr, K: tl.constexpr, B: tl.constexpr,
    # strides in elements
    stride_WM, stride_WK,
    stride_aM, stride_aC,
    stride_bM, stride_bC,
    stride_xB, stride_xK,
    stride_dyB, stride_dyM,
    stride_dWM, stride_dWK,
    stride_daM, stride_daC,
    stride_dbM, stride_dbC,
    stride_dxB, stride_dxK,
    # tile‐sizes
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)

    # which rows (m) and batch (b) we're computing
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # [BLOCK_M]
    m_mask = offs_m < M

    x_batch_ptr  = x_ptr  + pid_b * stride_xB
    dy_batch_ptr = dy_ptr + pid_b * stride_dyB

    # -------------------------------------------------------------------------
    # 1) load the a‐coeffs for this tile → [BLOCK_M,1]
    # -------------------------------------------------------------------------
    a0 = tl.load(a_ptr + offs_m*stride_aM + 0*stride_aC, mask=m_mask, other=0.0)[:, None]
    a1 = tl.load(a_ptr + offs_m*stride_aM + 1*stride_aC, mask=m_mask, other=0.0)[:, None]
    a2 = tl.load(a_ptr + offs_m*stride_aM + 2*stride_aC, mask=m_mask, other=0.0)[:, None]
    a3 = tl.load(a_ptr + offs_m*stride_aM + 3*stride_aC, mask=m_mask, other=0.0)[:, None]
    a4 = tl.load(a_ptr + offs_m*stride_aM + 4*stride_aC, mask=m_mask, other=0.0)[:, None]
    a5 = tl.load(a_ptr + offs_m*stride_aM + 5*stride_aC, mask=m_mask, other=0.0)[:, None]

    # -------------------------------------------------------------------------
    # 2) load the *raw* b‐coeffs, compute their abs() for forward and sign()
    # -------------------------------------------------------------------------
    raw_b0 = tl.load(b_ptr + offs_m*stride_bM + 0*stride_bC, mask=m_mask, other=0.0)[:, None]
    raw_b1 = tl.load(b_ptr + offs_m*stride_bM + 1*stride_bC, mask=m_mask, other=0.0)[:, None]
    raw_b2 = tl.load(b_ptr + offs_m*stride_bM + 2*stride_bC, mask=m_mask, other=0.0)[:, None]
    raw_b3 = tl.load(b_ptr + offs_m*stride_bM + 3*stride_bC, mask=m_mask, other=0.0)[:, None]

    b0      = tl.abs(raw_b0);  sign_b0 = tl.where(raw_b0 >= 0.0, 1.0, -1.0)
    b1      = tl.abs(raw_b1);  sign_b1 = tl.where(raw_b1 >= 0.0, 1.0, -1.0)
    b2      = tl.abs(raw_b2);  sign_b2 = tl.where(raw_b2 >= 0.0, 1.0, -1.0)
    b3      = tl.abs(raw_b3);  sign_b3 = tl.where(raw_b3 >= 0.0, 1.0, -1.0)

    dy = tl.load(dy_batch_ptr + offs_m*stride_dyM, mask=m_mask, other=0.0)[:, None]

    # -------------------------------------------------------------------------
    # 3) loop over K in chunks of BLOCK_K
    # -------------------------------------------------------------------------
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)           # [BLOCK_K]
        k_mask = offs_k < K

        m2 = offs_m[:, None]    # [BLOCK_M,1]
        k2 = offs_k[None, :]    # [1,BLOCK_K]
        mask_W = (m2 < M) & (k2 < K)

        # load W_tile [BLOCK_M,BLOCK_K] and x_tile [BLOCK_K]
        W_tile = tl.load(
            W_ptr + m2*stride_WM + k2*stride_WK,
            mask=mask_W, other=0.0
        )
        x_tile = tl.load(
            x_batch_ptr + offs_k*stride_xK,
            mask=k_mask, other=0.0
        )  # [BLOCK_K]
        abs_x = tl.abs(x_tile)  # [BLOCK_K]

        # ---------------------------------------------------------------------
        # 4) Horner for P(x) and its derivative dP/dx
        #    P = a5; dP = 0
        #    then for a4,a3,a2,a1,a0:
        #      dP = dP * x + P
        #      P  = P  * x + ai
        # ---------------------------------------------------------------------
        P  = a5
        dP = tl.zeros_like(P)
        # stage a4
        dP = dP * x_tile + P
        P  = P  * x_tile + a4
        # stage a3
        dP = dP * x_tile + P
        P  = P  * x_tile + a3
        # stage a2
        dP = dP * x_tile + P
        P  = P  * x_tile + a2
        # stage a1
        dP = dP * x_tile + P
        P  = P  * x_tile + a1
        # stage a0
        dP = dP * x_tile + P
        P  = P  * x_tile + a0
        # now P,dP are [BLOCK_M, BLOCK_K]

        # ---------------------------------------------------------------------
        # 5) Horner for Q(s=|x|) and its derivative dQ/ds
        #    Q = b3; dQ = 0
        #    then for b2,b1,b0:
        #      dQ = dQ * abs_x + Q
        #      Q  = Q  * abs_x + bj
        #    then +1 term
        #    finally dQ/dx = dQ/ds * sign(x)
        # ---------------------------------------------------------------------
        Q = b3
        dQ = tl.zeros_like(Q)
        # stage b2
        dQ = dQ * abs_x + Q
        Q  = Q  * abs_x + b2
        # stage b1
        dQ = dQ * abs_x + Q
        Q  = Q  * abs_x + b1
        # stage b0
        dQ = dQ * abs_x + Q
        Q  = Q  * abs_x + b0
        # +1
        dQ = dQ * abs_x + Q
        Q  = Q  * abs_x + 1.0
        # chain‐rule through |x|
        sgn_x = tl.where(x_tile >= 0.0, 1.0, -1.0)
        dQ   = dQ * sgn_x

        # ---------------------------------------------------------------------
        # 6) f = P/Q and df/dx
        # ---------------------------------------------------------------------
        invQ  = 1.0 / Q
        invQ2 = invQ * invQ
        f     = P * invQ
        df_dx = (dP * Q - P * dQ) * invQ2

        # ---------------------------------------------------------------------
        # 7) ∂L/∂W += dy * f
        # ---------------------------------------------------------------------
        tl.atomic_add(
            dW_ptr + m2*stride_dWM + k2*stride_dWK,
            dy * f,
            mask=mask_W
        )

        # ---------------------------------------------------------------------
        # 8) ∂L/∂a₀…a₅ = Σ_k dy * W * (x^i/Q)
        #    fully unrolled
        # ---------------------------------------------------------------------
        xpow0 = tl.full([BLOCK_K], 1.0, dtype=tl.float32)  # x^0
        # a₀
        da0 = tl.sum(dy * (W_tile * (xpow0[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 0*stride_daC, da0, mask=m_mask)
        xpow1 = xpow0 * x_tile
        # a₁
        da1 = tl.sum(dy * (W_tile * (xpow1[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 1*stride_daC, da1, mask=m_mask)
        xpow2 = xpow1 * x_tile
        # a₂
        da2 = tl.sum(dy * (W_tile * (xpow2[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 2*stride_daC, da2, mask=m_mask)
        xpow3 = xpow2 * x_tile
        # a₃
        da3 = tl.sum(dy * (W_tile * (xpow3[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 3*stride_daC, da3, mask=m_mask)
        xpow4 = xpow3 * x_tile
        # a₄
        da4 = tl.sum(dy * (W_tile * (xpow4[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 4*stride_daC, da4, mask=m_mask)
        xpow5 = xpow4 * x_tile
        # a₅
        da5 = tl.sum(dy * (W_tile * (xpow5[None, :] * invQ)), axis=1)
        tl.atomic_add(da_ptr + offs_m*stride_daM + 5*stride_daC, da5, mask=m_mask)

        # ---------------------------------------------------------------------
        # 9) ∂L/∂b₀…b₃ = Σ_k dy * W * [ −P * |x|^{j+1} / Q² ] * sign(raw_bj)
        #    fully unrolled
        # ---------------------------------------------------------------------
        sp0 = abs_x                       # |x|^1
        db0 = tl.sum(dy * (W_tile * ( -P * sp0[None, :] * invQ2 ) * sign_b0), axis=1)
        tl.atomic_add(db_ptr + offs_m*stride_dbM + 0*stride_dbC, db0, mask=m_mask)

        sp1 = sp0 * abs_x                 # |x|^2
        db1 = tl.sum(dy * (W_tile * ( -P * sp1[None, :] * invQ2 ) * sign_b1), axis=1)
        tl.atomic_add(db_ptr + offs_m*stride_dbM + 1*stride_dbC, db1, mask=m_mask)

        sp2 = sp1 * abs_x                 # |x|^3
        db2 = tl.sum(dy * (W_tile * ( -P * sp2[None, :] * invQ2 ) * sign_b2), axis=1)
        tl.atomic_add(db_ptr + offs_m*stride_dbM + 2*stride_dbC, db2, mask=m_mask)

        sp3 = sp2 * abs_x                 # |x|^4
        db3 = tl.sum(dy * (W_tile * ( -P * sp3[None, :] * invQ2 ) * sign_b3), axis=1)
        tl.atomic_add(db_ptr + offs_m*stride_dbM + 3*stride_dbC, db3, mask=m_mask)

        # ---------------------------------------------------------------------
        # 10) ∂L/∂x += Σ_m dy * W * df/dx
        # ---------------------------------------------------------------------
        dx_tile = dy * (W_tile * df_dx)       # [BLOCK_M, BLOCK_K]
        dx_sum  = tl.sum(dx_tile, axis=0)     # [BLOCK_K]
        tl.atomic_add(
            dx_ptr + pid_b*stride_dxB + offs_k*stride_dxK,
            dx_sum,
            mask=k_mask
        )


# -----------------------------------------------------------------------------
# Python wrapper (flatten via reshape(-1,K), no reduce/operator)
# -----------------------------------------------------------------------------
def batched_matvec_backward(W, a, b, x, dy):
    """
    W:[M,K], a:[M,6], b:[M,4]
    x:[...,K], dy:[...,M]
    returns: dW:[M,K], da:[M,6], db:[M,4], dx:[...,K]
    """
    M, K = W.shape
    # flatten all leading dims of x, dy
    x_flat  = x.reshape(-1, K)    # [B,K]
    dy_flat = dy.reshape(-1, M)   # [B,M]
    B       = x_flat.shape[0]

    # allocate grads
    dW      = torch.zeros_like(W)
    da      = torch.zeros_like(a)
    db      = torch.zeros_like(b)
    dx_flat = torch.zeros_like(x_flat)

    # get strides (in elements)
    (sWm, sWk), (sa_m, sa_c), (sb_m, sb_c), \
    (sx_b, sx_k), (sdy_b, sdy_m), \
    (sdWm, sdWk), (sda_m, sda_c), (sdb_m, sdb_c), (sdx_b, sdx_k) = (
        W.stride(), a.stride(), b.stride(),
        x_flat.stride(), dy_flat.stride(),
        dW.stride(), da.stride(), db.stride(), dx_flat.stride()
    )

    # tile sizes—match your forward
    BLOCK_M, BLOCK_K = 16, 32
    grid = ((M + BLOCK_M - 1)//BLOCK_M, B)

    # launch backward kernel
    _batched_matvec_backward_kernel[grid](
        W, a, b, x_flat, dy_flat,
        dW, da, db, dx_flat,
        M, K, B,
        sWm, sWk,
        sa_m, sa_c,
        sb_m, sb_c,
        sx_b, sx_k,
        sdy_b, sdy_m,
        sdWm, sdWk,
        sda_m, sda_c,
        sdb_m, sdb_c,
        sdx_b, sdx_k,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K
    )

    # un‐flatten dx back to [...,K]
    dx = dx_flat.reshape(*x.shape[:-1], K)
    return dW, da, db, dx

@triton.jit
def _batched_matvec_kernel(
    W_ptr,     # [M,K]
    a_ptr,     # [M,6]
    b_ptr,     # [M,4]
    x_ptr,     # [B,K]
    y_ptr,     # [B,M]
    M: tl.constexpr,   # number of rows
    K: tl.constexpr,   # number of columns
    B: tl.constexpr,   # batch size
    stride_AM, stride_AK,
    stride_aM, stride_aC,
    stride_bM, stride_bC,
    stride_xB, stride_xK,
    stride_yB, stride_yM,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr
):
    # tile indices
    pid_m = tl.program_id(0)   # which block of rows
    pid_b = tl.program_id(1)   # which batch

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)    # [BLOCK_M]
    m_mask = offs_m < M

    # pointers to the start of this batch in x & y
    x_batch_ptr = x_ptr + pid_b * stride_xB
    y_batch_ptr = y_ptr + pid_b * stride_yB

    # load the six numerator coeffs for each row → [BLOCK_M]  
    a0 = tl.load(a_ptr + offs_m*stride_aM + 0*stride_aC, mask=m_mask, other=0.0)  
    a1 = tl.load(a_ptr + offs_m*stride_aM + 1*stride_aC, mask=m_mask, other=0.0)  
    a2 = tl.load(a_ptr + offs_m*stride_aM + 2*stride_aC, mask=m_mask, other=0.0)  
    a3 = tl.load(a_ptr + offs_m*stride_aM + 3*stride_aC, mask=m_mask, other=0.0)  
    a4 = tl.load(a_ptr + offs_m*stride_aM + 4*stride_aC, mask=m_mask, other=0.0)  
    a5 = tl.load(a_ptr + offs_m*stride_aM + 5*stride_aC, mask=m_mask, other=0.0)  
    # lift to 2-D: [BLOCK_M]→[BLOCK_M,1]  
    a0 = a0[:, None];  a1 = a1[:, None];  a2 = a2[:, None]  
    a3 = a3[:, None];  a4 = a4[:, None];  a5 = a5[:, None]  

    # load the four denominator coeffs → [BLOCK_M]  
    b0 = tl.abs(tl.load(b_ptr + offs_m*stride_bM + 0*stride_bC, mask=m_mask, other=0.0))  
    b1 = tl.abs(tl.load(b_ptr + offs_m*stride_bM + 1*stride_bC, mask=m_mask, other=0.0))  
    b2 = tl.abs(tl.load(b_ptr + offs_m*stride_bM + 2*stride_bC, mask=m_mask, other=0.0))  
    b3 = tl.abs(tl.load(b_ptr + offs_m*stride_bM + 3*stride_bC, mask=m_mask, other=0.0))  
    # lift to 2-D  
    b0 = b0[:, None];  b1 = b1[:, None]  
    b2 = b2[:, None];  b3 = b3[:, None]  

    # accumulator
    acc = tl.zeros([BLOCK_M], dtype=tl.float32)

    # loop over K in chunks of BLOCK_K
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)           # [BLOCK_K]
        k_mask = offs_k < K

        # build the 2D mask for loading W
        m2     = offs_m[:, None]       # [BLOCK_M,1]
        k2     = offs_k[None, :]       # [1,    BLOCK_K]
        mask_W = (m2 < M) & (k2 < K)   # now [BLOCK_M, BLOCK_K] correctly

        # load the little A‐tile
        A_tile = tl.load(
            W_ptr + m2*stride_AM + k2*stride_AK,
            mask=mask_W, other=0.0
        )  # [BLOCK_M, BLOCK_K]

        # load the corresponding x
        x_tile = tl.load(
            x_batch_ptr + offs_k*stride_xK,
            mask=k_mask, other=0.0
        )  # [BLOCK_K]

        abs_x = tl.abs(x_tile)

        # Horner’s method for Pₘ(x)
        P = a5
        P = tl.fma(P, x_tile, a4)
        P = tl.fma(P, x_tile, a3)
        P = tl.fma(P, x_tile, a2)
        P = tl.fma(P, x_tile, a1)
        P = tl.fma(P, x_tile, a0)        # → [BLOCK_M, BLOCK_K] by broadcasting

        # Horner’s method for Qₘ(|x|)
        Q = b3
        Q = tl.fma(Q, abs_x, b2)
        Q = tl.fma(Q, abs_x, b1)
        Q = tl.fma(Q, abs_x, b0)
        Q = tl.fma(Q, abs_x, 1.0)

        # the transformed x
        x_out = P / Q  # [BLOCK_M, BLOCK_K]

        # accumulate
        acc += tl.sum(A_tile * x_out, axis=1)  # [BLOCK_M]

    # write back
    tl.store(
        y_batch_ptr + offs_m*stride_yM,
        acc,
        mask=m_mask
    )


def batched_matvec(
    W: torch.Tensor,    # [M,K]
    a: torch.Tensor,    # [M,6]
    b: torch.Tensor,    # [M,4]
    x: torch.Tensor     # [..., K]
) -> torch.Tensor:
    # flatten all leading dims of x into a single B
    *batch_shape, K = x.shape
    assert W.shape[1] == K, "W and x must agree on K"
    M = W.shape[0]
    B = int(torch.tensor(batch_shape).prod().item()) if batch_shape else 1

    x_flat = x.reshape(B, K)
    y_flat = torch.empty((B, M), device=W.device, dtype=W.dtype)

    # pick some tiles
    BLOCK_M = 64
    BLOCK_K = 16

    # get strides in *elements*
    stride_AM, stride_AK = W.stride()
    stride_aM, stride_aC = a.stride()
    stride_bM, stride_bC = b.stride()
    stride_xB, stride_xK = x_flat.stride()
    stride_yB, stride_yM = y_flat.stride()

    # grid dims: how many row‐tiles, and how many batches
    grid = ((M + BLOCK_M - 1)//BLOCK_M, B)

    # launch
    _batched_matvec_kernel[grid](
        W, a, b, x_flat, y_flat,
        M, K, B,
        stride_AM, stride_AK,
        stride_aM,  stride_aC,
        stride_bM,  stride_bC,
        stride_xB,  stride_xK,
        stride_yB,  stride_yM,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K
    )

    # restore the original batch shape, but with M in place of K
    return y_flat.reshape(*batch_shape, M)

class ActivationLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, W, a, b, x):
            ctx.save_for_backward(W, a, b, x)
            return batched_matvec(W, a, b, x)
        @staticmethod
        def backward(ctx, grad_y):
            W, a, b, x = ctx.saved_tensors
            return batched_matvec_backward(W, a, b, x, grad_y)