import torch
import triton
import triton.language as tl
from torch import Tensor
from math import ceil

# --------------------
# Forward kernel
# --------------------
# The forward kernel computes for each element:
#   P = a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4 + a5*x^5   (computed by Horner’s method)
#   Q = 1 + |b0|*|x| + |b1|*|x|^2 + |b2|*|x|^3 + |b3|*|x|^4
#   result = P / Q
#
# Each “group” uses 6 coefficients from a and 4 coefficients from b.
#
# We assume the following inputs:
#   x_ptr: pointer to input tensor (flattened, size = B*L*D)
#   a_ptr: pointer to numerator coefficients (per–group, groups = group count)
#   b_ptr: pointer to denominator coefficients (per–group)
#   result_ptr: pointer to output tensor (flattened)
#   x_size: total number of elements
#   D: size of the last dimension
#   D_per_group: D divided by the number of groups
#
# The grid is 1D.
@triton.jit
def rational_fwd_kernel(
    x_ptr,            # pointer to input, assumed shape [B, din]
    alpha_ptr,       # pointer to numerator coefficients, shape [dout, din]
    a_ptr,            # pointer to numerator coefficients, shape [dout, din, M]
    b_ptr,            # pointer to denominator coefficients, shape [dout, din, N]
    result_ptr,       # pointer to output accumulation, shape [B, dout]
    dout: tl.constexpr,  # number of output channels
    din: tl.constexpr,   # number of input channels/features
    M: tl.constexpr,     # number of numerator coefficients (e.g., 4)
    N: tl.constexpr,     # number of denominator coefficients (e.g., 3)
    BLOCK_SIZE: tl.constexpr  # number of din elements processed per kernel instance
):
    # Grid indexing:
    # b_id: index over flattened batch (B)
    # dout_id: output channel index
    # chunk_id: block index along the din dimension.
    b_id    = tl.program_id(0)
    dout_id = tl.program_id(1)
    chunk_id = tl.program_id(2)

    # For this chunk, calculate the starting index in the din dimension
    start = chunk_id * BLOCK_SIZE
    # Create a vector of indices within the block.
    offs = start + tl.arange(0, BLOCK_SIZE)
    # Create a mask in case the last block is not full.
    mask = offs < din

    # Load a block of the input tensor: x has shape [B, din]
    x_val = tl.load(x_ptr + b_id * din + offs, mask=mask, other=0.0)

    # Load numerator coefficients.
    # a_ptr is arranged as [dout, din, M]. For output channel dout_id
    # and input indices offs, the offset is:
    #   offset = dout_id * (din * M) + offs * M.
    alpha_offs = dout_id * din + offs
    s_alpha = tl.load(alpha_ptr + alpha_offs, mask=mask, other=0.0)

    a_offs = dout_id * (din * M) + offs * M
    s_a0 = tl.load(a_ptr + a_offs + 0, mask=mask, other=0.0)
    s_a1 = tl.load(a_ptr + a_offs + 1, mask=mask, other=0.0)
    s_a2 = tl.load(a_ptr + a_offs + 2, mask=mask, other=0.0)

    # Load denominator coefficients.
    # b_ptr is arranged as [dout, din, N] (with N==3).
    b_offs = dout_id * (din * N) + offs * N
    s_b0 = tl.abs(tl.load(b_ptr + b_offs + 0, mask=mask, other=0.0))
    s_b1 = tl.abs(tl.load(b_ptr + b_offs + 1, mask=mask, other=0.0))

    # For the denominator polynomial we use the absolute value of x.
    abs_x = tl.abs(x_val)

    # Calculate the numerator polynomial P(x) with Horner's method:
    #   P = s_a3*x^3 + s_a2*x^2 + s_a1*x + s_a0
    P = s_a2
    P = tl.fma(P, x_val, s_a1)
    P = tl.fma(P, x_val, s_a0)

    # Calculate the denominator polynomial Q(x):
    #   Q = 1 + s_b0*|x| + s_b1*|x|^2 + s_b2*|x|^3
    Q = s_b1
    Q = tl.fma(Q, abs_x, s_b0)
    Q = tl.fma(Q, abs_x, 1.0)

    # Compute the partial sum for this block.
    partial_sum = tl.sum(s_alpha * (P / Q), axis=0)

    # Each kernel instance contributes its partial sum to the output element
    # corresponding to the (b_id, dout_id) position.
    out_index = b_id * dout + dout_id
    tl.atomic_add(result_ptr + out_index, partial_sum)


def rational_fwd_triton(x, alpha, n, d):
    """
    x: Tensor with shape [bsz, seq_len, din]
    n: Numerator coefficients with shape [dout, din, 4]
    d: Denominator coefficients with shape [dout, din, 3]
    BLOCK_SIZE (int): Number of din elements processed per kernel instance.

    Returns:
       output: Tensor of shape [bsz, seq_len, dout]
               (each output element is computed via atomic adds over din chunks)
    """
    bsz, seq_len, din = x.shape
    B = bsz * seq_len  # flatten batch and sequence dimensions
    dout = n.shape[0]
    M = 3  # Number of numerator coefficients
    N = 2  # Number of denominator coefficients
    
    BLOCK_SIZE = 256  # Number of din elements processed per kernel instance
    # Initialize the output accumulation tensor to zeros.
    result_flat = torch.zeros((B, dout), dtype=x.dtype, device=x.device)

    # Compute how many chunks are needed along the din axis.
    n_chunks = ceil(din / BLOCK_SIZE)

    # Set up a 3D grid:
    #   - grid[0] over the flattened batch dimension (B),
    #   - grid[1] over the output channel dimension (dout),
    #   - grid[2] over the number of chunks along din.
    grid = (B, dout, n_chunks)

    rational_fwd_kernel[grid](
        x.contiguous().view(-1),  # x reshaped to [B, din]
        alpha.contiguous(),       # numerator coefficients, shape [dout, din]
        n.contiguous(),           # numerator coefficients, shape [dout, din, M]
        d.contiguous(),           # denominator coefficients, shape [dout, din, N]
        result_flat,
        dout, din, M, N, BLOCK_SIZE
    )

    # Reshape the flat output back into [bsz, seq_len, dout] and return.
    return result_flat.view(bsz, seq_len, dout)


# --------------------
# Backward kernel
# --------------------
# The backward kernel computes gradients with respect to the input x and the coefficients.
# For each element it computes:
#
#   xp = x
#   axp = |x|
#   P = a0 + a1*x + a2*x^2 + ... + a5*x^5
#   Q = 1 + |b0|*axp + |b1|*axp^2 + |b2|*axp^3 + |b3|*axp^4
#   R = a1 + 2*a2*x + 3*a3*x^2 + 4*a4*x^3 + 5*a5*x^4
#   S = sign(x) * (|b0| + 2*|b1|*axp + 3*|b2|*axp^2 + 4*|b3|*axp^3)
#
# and then:
#   d_x = (R/Q + S * (-P/(Q^2))) * grad_o
#
# It also computes per–coefficient gradients:
#
#   d_a[0] = grad_o/Q,  d_a[i] = (x^i * grad_o)/Q, for i = 1,...,5
#   d_b[i] = (-P/(Q^2)) * sign(b[i]) * (axp^(i+1)) * grad_o, for i = 0,...,3
#
# The results for d_a and d_b are accumulated via atomic adds.
@triton.jit
def rational_bwd_kernel(
    grad_output_ptr,  # [B, dout]
    x_ptr,            # [B, din]
    alpha_ptr,        # [dout, din]
    a_ptr,            # [dout, din, 6] (only the first 2 coefficients are used)
    b_ptr,            # [dout, din, 4]
    d_x_ptr,          # [B, din]
    d_alpha_ptr,      # [dout, din]
    d_a_ptr,          # [dout, din, 6]
    d_b_ptr,          # [dout, din, 4]
    B: tl.constexpr,                # total number of batch entries (flattened B*L)
    dout: tl.constexpr,             # number of output channels
    din: tl.constexpr,              # number of input channels
    BLOCK_M: tl.constexpr,  # tile height in batch dimension (e.g. 16)
    BLOCK_N: tl.constexpr   # tile width in dout dimension (e.g. 16)
):
    # Grid indices:
    batch_tile = tl.program_id(0)   # tile index in batch dimension
    dout_tile  = tl.program_id(1)    # tile index in dout dimension
    din_id     = tl.program_id(2)    # fixed din index for this block

    M = 3
    N = 2

    batch_off = batch_tile * BLOCK_M
    dout_off  = dout_tile  * BLOCK_N

    row_idx = batch_off + tl.arange(0, BLOCK_M)   # [BLOCK_M]
    col_idx = dout_off  + tl.arange(0, BLOCK_N)     # [BLOCK_N]
    row_mask = row_idx < B
    col_mask = col_idx < dout
    mask2d = row_mask[:, None] & col_mask[None, :]

    # Load x for each batch row – note: x has shape [B, din] so for a fixed din index
    # we load one value per row and broadcast it along the dout tile.
    x_offsets = row_idx * din + din_id
    x_vals = tl.load(x_ptr + x_offsets, mask=row_mask, other=0.0)  # [BLOCK_M]
    x_tile = x_vals[:, None]  # broadcasted to [BLOCK_M, 1]

    # Load grad_output tile. grad_output is [B, dout], so element (r,c) is at row_idx[r] * dout + col_idx[c].
    grad_offsets = row_idx[:, None] * dout + col_idx[None, :]
    grad_tile = tl.load(grad_output_ptr + grad_offsets, mask=mask2d, other=0.0)  # [BLOCK_M, BLOCK_N]

    # Load alpha coefficients for each dout index in the tile.
    alpha_offsets = col_idx * din + din_id
    alpha = tl.load(alpha_ptr + alpha_offsets, mask=col_mask, other=0.0)  # [BLOCK_N]
    # Load parameter coefficients a (only the first two of 6) for each dout index in the tile.
    # a has shape [dout, din, 6]. For each dout index use: offset = dout_idx * (din*6) + din_id*6.
    a_offsets = col_idx * (din * M) + din_id * M
    a0 = tl.load(a_ptr + a_offsets + 0, mask=col_mask, other=0.0)  # [BLOCK_N]
    a1 = tl.load(a_ptr + a_offsets + 1, mask=col_mask, other=0.0)  # [BLOCK_N]
    a2 = tl.load(a_ptr + a_offsets + 2, mask=col_mask, other=0.0)  # [BLOCK_N]

    # Load denominator coefficients (and take absolute value as in forward).
    b_offsets = col_idx * (din * N) + din_id * N
    b0 = tl.load(b_ptr + b_offsets + 0, mask=col_mask, other=0.0)
    b1 = tl.load(b_ptr + b_offsets + 1, mask=col_mask, other=0.0)

    alpha_tile = alpha[None, :]  # [1, BLOCK_N]

    a0_tile = a0[None, :]  # [1, BLOCK_N]
    a1_tile = a1[None, :]  # [1, BLOCK_N]
    a2_tile = a2[None, :]  # [1, BLOCK_N]

    b0_tile = b0[None, :]  # [1, BLOCK_N]
    b1_tile = b1[None, :]  # [1, BLOCK_N]

    b0_abs = tl.abs(b0_tile)
    b1_abs = tl.abs(b1_tile)
    
    # Compute powers of x (and |x|).
    xp   = x_tile
    xp2  = xp * xp

    axp   = tl.abs(x_tile)
    axp2  = axp * axp

    # Evaluate numerator and denominator.
    P = a0_tile + a1_tile * xp + a2_tile * xp2
    Q = 1.0 + b0_abs * axp + b1_abs * axp2

    # Compute derivative of numerator (R) and the denominator’s derivative factor (S):
    R = a1_tile + 2.0*a2_tile * xp
    sign_x = tl.where(x_tile < 0, -1.0, 1.0)
    S = sign_x * (b0_abs + 2.0*b1_abs*axp)
    
    mpq2 = -P/(Q*Q)
    
    # Compute grad for x.
    dx_tile = alpha_tile*(R/Q + S*mpq2) * grad_tile
    dx_reduce = tl.sum(dx_tile, axis=1)               # sum over dout tile columns -> [BLOCK_M]

    # Atomic add into d_x (d_x shape: [B, din]) – each row gets the sum for the fixed din index.
    d_x_offsets = row_idx * din + din_id
    tl.atomic_add(d_x_ptr + d_x_offsets, dx_reduce, mask=row_mask)

    # Compute gradients for the numerator coefficients.
    da0_tile = alpha_tile*grad_tile / Q
    da1_tile = alpha_tile*xp  * grad_tile / Q
    da2_tile = alpha_tile*xp2 * grad_tile / Q

    # For denominator coefficients, use the original sign.
    sign_b0 = tl.where(b0 < 0, -1.0, 1.0)
    sign_b1 = tl.where(b1 < 0, -1.0, 1.0)
    db0_tile = alpha_tile*mpq2 * sign_b0 * axp  * grad_tile
    db1_tile = alpha_tile*mpq2 * sign_b1 * axp2 * grad_tile

    da0_reduce = tl.sum(da0_tile, axis=0)  # reduce over batch rows -> [BLOCK_N]
    da1_reduce = tl.sum(da1_tile, axis=0)  # [BLOCK_N]
    da2_reduce = tl.sum(da2_tile, axis=0)  # [BLOCK_N]

    # Atomic add into d_a (d_a shape: [dout, din, 6]); update only the first 2 coefficients.
    d_a_offsets = col_idx * (din * M) + din_id * M
    tl.atomic_add(d_a_ptr + d_a_offsets + 0, da0_reduce, mask=col_mask)
    tl.atomic_add(d_a_ptr + d_a_offsets + 1, da1_reduce, mask=col_mask)
    tl.atomic_add(d_a_ptr + d_a_offsets + 2, da2_reduce, mask=col_mask)

    db0_reduce = tl.sum(db0_tile, axis=0)  # [BLOCK_N]
    db1_reduce = tl.sum(db1_tile, axis=0)  # [BLOCK_N]
    d_b_offsets = col_idx * (din * N) + din_id * N
    tl.atomic_add(d_b_ptr + d_b_offsets + 0, db0_reduce, mask=col_mask)
    tl.atomic_add(d_b_ptr + d_b_offsets + 1, db1_reduce, mask=col_mask)

    dalpha_reduce = tl.sum(grad_tile * (P / Q), axis=0)  # [BLOCK_M]
    d_alpha_offsets = col_idx * din + din_id
    tl.atomic_add(d_alpha_ptr + d_alpha_offsets, dalpha_reduce, mask=col_mask)
    

    
def rational_bwd_triton(grad_output, x, alpha, n, d):
    """
    grad_output: gradient of loss w.r.t. output, shape [B, L, dout]
    x: input tensor, shape [B, L, din]
    n: numerator coefficients, shape [dout, din, 6]
    Returns gradients with respect to x and n.
    """
    B_orig, L, din = x.shape
    dout = grad_output.shape[-1]
    # Flatten the batch and sequence dimensions.
    B = B_orig * L
    x_flat = x.view(B, din)
    grad_output_flat = grad_output.reshape(B, dout)

    d_x = torch.zeros_like(x_flat, dtype=torch.float32)
    d_alpha = torch.zeros_like(alpha, dtype=torch.float32)
    d_n = torch.zeros_like(n, dtype=torch.float32)
    d_d = torch.zeros_like(d, dtype=torch.float32)

    BLOCK_M = 128  # tile height along batch dimension
    BLOCK_N = 32  # tile width along dout dimension

    grid_m = ceil(B / BLOCK_M)
    grid_n = ceil(dout / BLOCK_N)
    # Grid is (batch_tiles, dout_tiles, din), each block works on one fixed din index.
    grid = (grid_m, grid_n, din)

    rational_bwd_kernel[grid](
        grad_output_flat.contiguous(),  # [B, dout]
        x_flat.contiguous(),            # [B, din]
        alpha.contiguous(),              # [dout, din]
        n.contiguous(),                 # [dout, din, 6]
        d.contiguous(),                 # [dout, din, 4]
        d_x,
        d_alpha,
        d_n,
        d_d,
        B,
        dout,
        din,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N
    )

    d_x = d_x.view(B_orig, L, din)
    return d_x, d_alpha, d_n, d_d



class RationalTriton_m3_n2_alpha(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx: torch.autograd.Function, 
                input: Tensor, 
                weight_alpha: Tensor,
                weight_numerator: Tensor, 
                weight_denominator: Tensor) -> Tensor:
        """
        Forward pass of the rational function computed with Triton kernels.
        
        Args:
            ctx: The context object for storing information for the backward pass.
            input (Tensor): Input tensor.
            weight_numerator (Tensor): Weights for the numerator polynomial.
            weight_denominator (Tensor): Weights for the denominator polynomial.
            group (int): The group number (non-differentiable).
        
        Returns:
            Tensor: Output tensor resulting from applying the rational function.
        """
        # Save tensors required for backward pass.
        ctx.save_for_backward(input, weight_alpha, weight_numerator, weight_denominator)
        # Compute the forward pass using a Triton kernel.
        output = rational_fwd_triton(input, weight_alpha, weight_numerator, weight_denominator)

        return output

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx: torch.autograd.Function, grad_output: Tensor):
        """
        Backward pass of the rational function computed with Triton kernels.
        
        Args:
            ctx: The context object with saved tensors.
            grad_output (Tensor): Gradient of the loss with respect to the output.
        
        Returns:
            Tuple[Tensor, Tensor, Tensor, None]:
                - Gradient with respect to the input.
                - Gradient with respect to weight_numerator.
                - Gradient with respect to weight_denominator.
                - None for the non-differentiable 'group' parameter.
        """
        # Retrieve saved tensors and the group number.
        input, weight_alpha, weight_numerator, weight_denominator = ctx.saved_tensors
        
        # Compute gradients using a Triton backward kernel.
        d_input, d_weight_alpha, d_weight_numerator, d_weight_denominator = rational_bwd_triton(
            grad_output, input, weight_alpha, weight_numerator, weight_denominator
        )
        d_weight_alpha = torch.zeros_like(weight_alpha)
        return d_input, d_weight_alpha, d_weight_numerator, d_weight_denominator