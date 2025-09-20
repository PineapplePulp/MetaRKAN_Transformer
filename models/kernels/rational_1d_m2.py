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
# @triton.jit
# def rational_fwd_kernel(
#     x_ptr,         # pointer to input x (flattened to [B, D])
#     a_ptr,         # pointer to numerator coefficients (4 values: [a0, a1, a2, a3])
#     b_ptr,         # pointer to denominator coefficients (3 values: [b0, b1, b2])
#     result_ptr,    # pointer to output (flattened to [B, D])
#     B: tl.constexpr,         # total number of rows (batch)
#     D: tl.constexpr,         # total number of columns (features)
#     BLOCK_B: tl.constexpr,   # tile size for the batch (rows) dimension (each grid block covers BLOCK_B rows)
#     BLOCK_D: tl.constexpr,   # tile size for the feature (columns) dimension
#     BATCH_CHUNK: tl.constexpr  # number of rows processed per loop iteration within a tile
# ):
#     # Each kernel processes a tile composed of BLOCK_B rows and BLOCK_D columns.
#     # Grid dimensions: program_id(0) indexes the batch-tile and program_id(1) indexes the column tile.
#     batch_tile_id = tl.program_id(0)
#     col_tile_id   = tl.program_id(1)

#     # Compute starting indices for the tile.
#     batch_base = batch_tile_id * BLOCK_B
#     d_base = col_tile_id * BLOCK_D

#     # Create a vector for column indices within the tile.
#     d_range = tl.arange(0, BLOCK_D)
#     d_indices = d_base + d_range
#     # Mask to guard off-bound columns.
#     d_mask = d_indices < D

#     # Load the coefficients once per kernel tile.
#     # Numerator:  P(x) = a3*x^3 + a2*x^2 + a1*x + a0.
#     s_a0 = tl.load(a_ptr + d_indices * 4 + 0, mask=d_mask)  # shape: [BLOCK_D]
#     s_a1 = tl.load(a_ptr + d_indices * 4 + 1, mask=d_mask)
#     s_a2 = tl.load(a_ptr + d_indices * 4 + 2, mask=d_mask)
#     s_a3 = tl.load(a_ptr + d_indices * 4 + 3, mask=d_mask)
    
#     s_b0 = tl.abs(tl.load(b_ptr + d_indices * 3 + 0, mask=d_mask))
#     s_b1 = tl.abs(tl.load(b_ptr + d_indices * 3 + 1, mask=d_mask))
#     s_b2 = tl.abs(tl.load(b_ptr + d_indices * 3 + 2, mask=d_mask))

#     # Loop over rows within the batch tile in chunks of BATCH_CHUNK.
#     # (This inner loop allows the tile to cover BLOCK_B rows while reusing the coefficients.)
#     for r in range(0, BLOCK_B, BATCH_CHUNK):
#         # Compute the current set of row indices. They must be less than the overall B.
#         current_rows = batch_base + r + tl.arange(0, BATCH_CHUNK)
#         row_mask = current_rows < B  # mask for valid rows

#         # Compute flat offsets for each row and each column in this tile.
#         # current_rows has shape [BATCH_CHUNK] and we reshape to [BATCH_CHUNK, 1] to broadcast with d_indices.
#         row_indices = current_rows[:, None]
#         offsets = row_indices * D + (d_indices)[None, :]

#         # Load the x values for the current chunk (with shape [BATCH_CHUNK, BLOCK_D]).
#         # Both the row_mask and column mask need to be applied.
#         x_vals = tl.load(x_ptr + offsets, mask=(row_mask[:, None] & d_mask[None, :]))

#         # Compute the numerator polynomial P(x) = (((a3 * x) + a2) * x + a1)* x + a0.
#         P = s_a3
#         P = tl.fma(P, x_vals, s_a2)
#         P = tl.fma(P, x_vals, s_a1)
#         P = tl.fma(P, x_vals, s_a0)

#         # Compute the denominator polynomial Q(x) = (((b2 * |x|) + b1) * |x| + b0)* |x| + 1.
#         abs_x = tl.abs(x_vals)
#         Q = s_b2
#         Q = tl.fma(Q, abs_x, s_b1)
#         Q = tl.fma(Q, abs_x, s_b0)
#         Q = tl.fma(Q, abs_x, 1.0)

#         # Store the computed output P/Q.
#         tl.store(result_ptr + offsets, P / Q, mask=(row_mask[:, None] & d_mask[None, :]))

        
# def rational_fwd_triton(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
#     """
#     Computes the rational function:
#          y = P(x) / Q(x)
#     where:
#          P(x) = a3*x^3 + a2*x^2 + a1*x + a0,
#          Q(x) = b2*|x|^3 + b1*|x|^2 + b0*|x| + 1.
    
#     x is assumed to be of shape [B, L, D], which is flattened to [B, D]).  
#     a is a tensor of shape [D, 4] and b is a tensor of shape [D, 3].
    
#     This implementation creates a 2D grid over batch and feature dimensions.
#     Each kernel invocation loads the coefficients once and then loops over rows in its
#     tile (processing them in chunks) to avoid reloading the coefficients too frequently.
#     """
#     # If x has more than two dimensions (e.g. [B, L, D]), flatten to [B, D]:
#     B, L, D = x.shape
#     x = x.view(-1, D) 

#     result = torch.empty_like(x)

#     # Set tiling parameters.
#     # BLOCK_B is the number of rows per tile (each grid block covers BLOCK_B rows).
#     # BLOCK_D is the number of columns (features) per tile.
#     # BATCH_CHUNK is the number of rows processed per loop iteration within a tile.
#     BLOCK_B = 32      # adjust as appropriate
#     BLOCK_D = 128     # adjust as appropriate
#     BATCH_CHUNK = 32  # must divide BLOCK_B ideally

#     # Grid dimensions:
#     grid_B = ceil(B*L / BLOCK_B)
#     grid_D = ceil(D / BLOCK_D)
#     grid = (grid_B, grid_D)

#     # Launch the kernel.
#     rational_fwd_kernel[grid](
#         x,
#         a,              
#         b,
#         result,  
#         B*L, D,
#         BLOCK_B=BLOCK_B,
#         BLOCK_D=BLOCK_D,
#         BATCH_CHUNK=BATCH_CHUNK
#     )
#     result = result.view(B, L, D)
#     return result

@triton.jit
def rational_fwd_kernel(
    x_ptr, a_ptr, result_ptr,
    D, x_size,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < x_size

    # Load input elements.
    x_val = tl.load(x_ptr + offs, mask=mask)

    # Determine d index and group index.
    d_index = offs % D

    # Compute coefficient offsets.
    a_offset = d_index * 2

    # Load numerator coefficients.
    s_a0 = tl.load(a_ptr + a_offset + 0)
    s_a1 = tl.load(a_ptr + a_offset + 1)

    # Compute numerator polynomial P(x) via Horner's method.
    P = tl.fma(s_a1, x_val, s_a0)*x_val

    # Compute denominator polynomial Q(x).
    Q = tl.fma(tl.abs(s_a1)*x_val, x_val, 1.0)

    tl.store(result_ptr + offs, P / Q, mask=mask)

def rational_fwd_triton(x, n):
    D = x.shape[-1]
    x_size = x.numel()

    result = torch.empty_like(x)
    BLOCK_SIZE = 128
    num_blocks = (x_size + BLOCK_SIZE - 1) // BLOCK_SIZE

    rational_fwd_kernel[(num_blocks,)](
        x, n, result,
        D, x_size, 
        BLOCK_SIZE=BLOCK_SIZE
    )

    return result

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
    grad_output_ptr,  # [B, din]
    x_ptr,            # [B, din]
    a_ptr,            # [din, 2]  -- only diagonal entries: a[channel, 0]=a0, a[channel, 1]=a1
    d_x_ptr,          # [B, din]
    d_a_ptr,          # [din, 2]
    B: tl.constexpr,  # total batch length (B)
    din: tl.constexpr,  # number of channels
    BLOCK_M: tl.constexpr  # tile height (e.g. 128)
):
    # Each kernel instance works on one channel for a block of rows.
    batch_tile = tl.program_id(0)
    channel = tl.program_id(1)

    batch_off = batch_tile * BLOCK_M
    row_idx = batch_off + tl.arange(0, BLOCK_M)  # [BLOCK_M]
    row_mask = row_idx < B

    # For the given channel, load a vector of x values and grad_output values.
    # x and grad_output are both [B, din] so element (b,channel) is at offset = b*din + channel.
    offs = row_idx * din + channel
    x_tile = tl.load(x_ptr + offs, mask=row_mask, other=0.0)      # shape: [BLOCK_M]
    grad_tile = tl.load(grad_output_ptr + offs, mask=row_mask, other=0.0)  # shape: [BLOCK_M]

    # Load our two parameters (diagonal entries only)
    diag_a_offset = channel * 2
    a0 = tl.load(a_ptr + diag_a_offset + 0)
    a1 = tl.load(a_ptr + diag_a_offset + 1)

    # Compute |a1| and sgn(a1) (note: we assume a1 != 0; if a1 can be zero, add a safeguard)
    abs_a1 = tl.abs(a1)
    sign_a1 = tl.where(a1 < 0, -1.0, 1.0)

    # Compute powers
    xp = x_tile      # x
    xp2 = xp * xp    # x^2

    # Evaluate numerator and denominator:
    # P = a0*x + a1*x^2, and Q = 1 + |a1|*x^2.
    P = a0 * xp + a1 * xp2
    Q = 1.0 + abs_a1 * xp2
    Q2 = Q * Q

    # ==========================
    # Compute gradients for x:
    # df/dx = [a0 + 2a1*x - a0*abs(a1)*x^2] / Q^2.
    # Multiply by grad_output to “back-propagate.”
    dx_tile = ((a0 + 2.0*a1*xp - a0 * abs_a1 * xp2) / Q2) * grad_tile
    tl.atomic_add(d_x_ptr + offs, dx_tile, mask=row_mask)

    # ==========================
    # Compute gradients for the parameters.
    # For a0:  df/d(a0) = x / Q.
    da0 = (xp / Q) * grad_tile

    # For a1: 
    # df/d(a1) =   [ x^2 * (1+|a1|*x^2) - (a0*x+a1*x^2)*sgn(a1)*x^2 ] / Q^2.
    da1 = ( xp2 * (1.0 + abs_a1 * xp2) - P * sign_a1 * xp2 ) / Q2 * grad_tile

    # Sum over the BLOCK_M rows.
    da0_sum = tl.sum(da0, axis=0)
    da1_sum = tl.sum(da1, axis=0)

    # Update gradients for a parameters.
    tl.atomic_add(d_a_ptr + diag_a_offset + 0, da0_sum)
    tl.atomic_add(d_a_ptr + diag_a_offset + 1, da1_sum)

def rational_bwd_triton(grad_output, x, n):
    """
    grad_output: gradient of loss w.r.t. output, shape [B, L, din]
    x: input tensor, shape [B, L, din]
    n: numerator coefficients, shape [din, din, 6]  (dout==din, so we use the diagonal)
    d: denominator coefficients, shape [din, din, 4]
    
    Returns gradients with respect to x, n and d.
    """
    B_orig, L, din = x.shape
    B = B_orig * L  # flattened batch dimension
    # Reshape x and grad_output to [B, din]
    x_flat = x.view(B, din)
    grad_flat = grad_output.view(B, din)

    # Allocate gradient outputs.
    d_x = torch.zeros_like(x_flat, dtype=torch.float32)
    d_n = torch.zeros_like(n, dtype=torch.float32)

    # We use BLOCK_M tiling only along the batch dimension.
    BLOCK_M = 1024
    grid0 = ceil(B / BLOCK_M)
    grid1 = din  # one kernel instance per channel (which is also the dout channel)

    grid = (grid0, grid1)
    rational_bwd_kernel[grid](
        grad_flat.contiguous(),  # [B, din]
        x_flat.contiguous(),     # [B, din]
        n.contiguous(),          # [din, din, 6]
        d_x,
        d_n,
        B,
        din,
        BLOCK_M=BLOCK_M
    )

    d_x = d_x.view(B_orig, L, din)
    return d_x, d_n



class RationalTriton1D_m2(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx: torch.autograd.Function, 
                input: Tensor, 
                weight_numerator: Tensor) -> Tensor:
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
        ctx.save_for_backward(input, weight_numerator)

        # Compute the forward pass using a Triton kernel.
        output = rational_fwd_triton(input, weight_numerator)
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
        input, weight_numerator = ctx.saved_tensors

        # Compute gradients using a Triton backward kernel.
        d_input, d_weight_numerator = rational_bwd_triton(
            grad_output, input, weight_numerator
        )

        # Return gradients. None is returned for 'group' as it is non-differentiable.
        return d_input, d_weight_numerator