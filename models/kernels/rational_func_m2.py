import torch
import triton
import triton.language as tl
from torch import Tensor
from math import ceil, floor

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
def rational_fwd_kernel_tiled(
    x_ptr,       # pointer to input vector with shape [B, din] (flattened batch)
    a_ptr,       # pointer to numerator coefficients with shape [dout, din, M]
    result_ptr,  # pointer to output vector with shape [B, dout]
    dout: tl.constexpr,  # number of output channels
    din: tl.constexpr,   # din dimension
    M: tl.constexpr,     # number of numerator coefficients (here 2)
    BLOCK_SIZE: tl.constexpr,   # number of din elements processed per kernel instance
    DOUT_TILE: tl.constexpr     # tile size for the output channel dimension
):
    # Grid indexing:
    #   b_id is the “batch” index (flattened batch: bsz*seq_len)
    #   dout_tile_id indexes a tile (of size DOUT_TILE) of the output channel dimension.
    #   chunk_id indexes a block along the din dimension.
    b_id         = tl.program_id(0)
    dout_tile_id = tl.program_id(1)
    chunk_id     = tl.program_id(2)

    # Each “chunk” covers a BLOCK_SIZE subset of din.
    start = chunk_id * BLOCK_SIZE
    offs  = start + tl.arange(0, BLOCK_SIZE)  # [BLOCK_SIZE]
    din_mask = offs < din

    # For the dout dimension, compute the starting index for the tile.
    dout_start = dout_tile_id * DOUT_TILE
    dout_offs  = dout_start + tl.arange(0, DOUT_TILE)  # [DOUT_TILE]
    dout_mask  = dout_offs < dout

    # Load a block of input values for the current batch instance.
    # x is stored as [B, din]
    x_val = tl.load(x_ptr + b_id * din + offs, mask=din_mask, other=0.0)  # shape: [BLOCK_SIZE]

    # In order to compute a tile of outputs, we need to load
    # the coefficients corresponding to each (din, dout) in our tile.
    # a_ptr is laid out as [dout, din, M]. For each output channel in the tile,
    # the starting index is: dout_idx * (din * M)
    # then for each din element, we have an offset of: din_idx * M.
    #
    # Build a 2D offset: one for din (BLOCK_SIZE) and one for dout tile (DOUT_TILE).
    #
    # Since our M dimension is very small (M = 2) we “unroll” and load
    # the two coefficients as follows:
    base = dout_offs * (din * M)  # shape: [DOUT_TILE]
    # Expand to 2D: base[None, :] so that it can be added to each din element.
    base = base[None, :]  # shape: [1, DOUT_TILE]
    offs_2d = offs[:, None]  # shape: [BLOCK_SIZE, 1]
    # Multiply each din index by M (i.e. stride inside the din dimension)
    a_tile_index = base + offs_2d * M  # shape: [BLOCK_SIZE, DOUT_TILE]

    # Load the coefficients; here we assume M == 2.
    s_a0 = tl.load(a_ptr + a_tile_index + 1, mask=(din_mask[:, None] & dout_mask[None, :]), other=0.0)
    s_a1 = tl.load(a_ptr + a_tile_index + 0, mask=(din_mask[:, None] & dout_mask[None, :]), other=0.0)

    # Broadcast the input chunk to align with the 2D coefficient tile:
    x_val_tile = x_val[:, None]  # shape: [BLOCK_SIZE, 1]

    # Compute denominator polynomial Q(x) = ( |s_a1| * x ) * x + 1.0  .
    Q = tl.fma( tl.abs(s_a1) * x_val_tile, x_val_tile, 1.0)   # shape: [BLOCK_SIZE, DOUT_TILE]

    # Compute numerator polynomial P(x) = ( s_a1 * x + s_a0 ) * x.
    P = tl.fma(s_a1, x_val_tile, s_a0) * x_val_tile       # shape: [BLOCK_SIZE, DOUT_TILE]

    # Compute the partial sum over the BLOCK_SIZE chunk: sum_{din in block} (P / Q)
    partial = tl.sum((P / Q), axis=0)  # reduction over din tile; shape: [DOUT_TILE]

    # Each kernel instance contributes its partial sum to an element of the output:
    # The output is stored as a [B, dout] tensor.
    out_ptr = result_ptr + b_id * dout + dout_offs
    tl.atomic_add(out_ptr, partial, mask=dout_mask)

    
def rational_fwd_triton(x, n):
    """
    x: Tensor with shape [bsz, seq_len, din]
    n: Numerator coefficients with shape [dout, din, M] with M==2.
    Returns:
       output: Tensor of shape [bsz, seq_len, dout]
       (each output element is computed via atomic adds over chunks in din)
    """
    bsz, seq_len, din = x.shape
    B = bsz * seq_len  # flatten batch and sequence dimensions
    dout = n.shape[0]
    M = 2  # number of numerator coefficients

    # Tuning constants:
    BLOCK_SIZE = 256   # how many din elements processed per kernel instance
    DOUT_TILE  = 16     # process DOUT_TILE output channels per instance

    # Initialize the accumulation tensor for the output.
    result_flat = torch.zeros((B, dout), dtype=x.dtype, device=x.device)

    # Compute how many chunks are needed along the din dimension.
    n_chunks = ceil(din / BLOCK_SIZE)
    # And how many tiles along the dout dimension.
    n_dout_tiles = ceil(dout / DOUT_TILE)

    # Set up a 3D grid:
    #   grid[0] over the flattened batch dimension (B)
    #   grid[1] over the output channel tiles (n_dout_tiles)
    #   grid[2] over the number of chunks along din (n_chunks)
    grid = (B, n_dout_tiles, n_chunks)

    # launch the kernel
    rational_fwd_kernel_tiled[grid](
        x.contiguous().view(-1),  # reshape x to [B, din]
        n.contiguous(),           # coefficients tensor of shape [dout, din, M]
        result_flat,
        dout, din, M, BLOCK_SIZE, DOUT_TILE
    )

    # Reshape the flat result back into [bsz, seq_len, dout]
    return result_flat.view(bsz, seq_len, dout)


# @triton.jit
# def rational_fwd_kernel(
#     x_ptr,     # pointer to input vector of length “din”
#     a_ptr,     # pointer to numerator coefficients [din x dout x 6]
#     result_ptr,# pointer to output vector of length dout
#     dout:tl.constexpr,       # number of input elements
#     din:tl.constexpr,      # number of output channels
#     M:tl.constexpr,         # number of numerator coefficients
#     BLOCK_SIZE: tl.constexpr,  # number of output channels processed by each instance
    
# ):
#     # Grid indexing:
#     # b_id: index over flattened batch (B)
#     # dout_id: output channel index
#     # chunk_id: block index along the din dimension.
#     b_id    = tl.program_id(0)
#     dout_id = tl.program_id(1)
#     chunk_id = tl.program_id(2)

#     # For this chunk, calculate the starting index in the din dimension
#     start = chunk_id * BLOCK_SIZE
#     # Create a vector of indices within the block.
#     offs = start + tl.arange(0, BLOCK_SIZE)
#     # Create a mask in case the last block is not full.
#     mask = offs < din

#     # Load a block of the input tensor: x has shape [B, din]
#     x_val = tl.load(x_ptr + b_id * din + offs, mask=mask, other=0.0)

#     a_offs = dout_id * (din * M) + offs * M
    
#     # Load numerator coefficients.
#     s_a0 = tl.load(a_ptr + a_offs + 0, mask=mask, other=0.0)
#     s_a1 = tl.load(a_ptr + a_offs + 1, mask=mask, other=0.0)

#     # Compute denominator polynomial Q(x).
#     Q = tl.fma(tl.abs(s_a1)*x_val, x_val, 1.0)

#     # Compute numerator polynomial P(x).
#     P = tl.fma(s_a1, x_val, s_a0)*x_val

#     partial_sum = tl.sum((P / Q), axis=0)

#     # Each kernel instance contributes its partial sum to the output element
#     # corresponding to the (b_id, dout_id) position.
#     out_index = b_id * dout + dout_id
#     tl.atomic_add(result_ptr + out_index, partial_sum)

# def rational_fwd_triton(x, n):
#     """
#     x: Tensor with shape [bsz, seq_len, din]
#     n: Numerator coefficients with shape [dout, din, 4]
#     d: Denominator coefficients with shape [dout, din, 3]
#     BLOCK_SIZE (int): Number of din elements processed per kernel instance.

#     Returns:
#        output: Tensor of shape [bsz, seq_len, dout]
#                (each output element is computed via atomic adds over din chunks)
#     """
#     bsz, seq_len, din = x.shape
#     B = bsz * seq_len  # flatten batch and sequence dimensions
#     dout = n.shape[0]
#     M = 2  # Number of numerator coefficients
    
#     BLOCK_SIZE = 256  # Number of din elements processed per kernel instance
#     # Initialize the output accumulation tensor to zeros.
#     result_flat = torch.zeros((B, dout), dtype=x.dtype, device=x.device)

#     # Compute how many chunks are needed along the din axis.
#     n_chunks = ceil(din / BLOCK_SIZE)

#     # Set up a 3D grid:
#     #   - grid[0] over the flattened batch dimension (B),
#     #   - grid[1] over the output channel dimension (dout),
#     #   - grid[2] over the number of chunks along din.
#     grid = (B, dout, n_chunks)

#     rational_fwd_kernel[grid](
#         x.contiguous().view(-1),  # x reshaped to [B, din]
#         n.contiguous(),           # numerator coefficients, shape [dout, din, M]
#         result_flat,
#         dout, din, M, BLOCK_SIZE
#     )

#     # Reshape the flat output back into [bsz, seq_len, dout] and return.
#     return result_flat.view(bsz, seq_len, dout)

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
    a_ptr,            # [dout, din, 6] (only the first 2 coefficients are used)
    d_x_ptr,          # [B, din]
    d_a_ptr,          # [dout, din, 6]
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

    M = 2  # Number of numerator coefficients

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

    # Load parameter coefficients a (only the first two of 6) for each dout index in the tile.
    # a has shape [dout, din, 6]. For each dout index use: offset = dout_idx * (din*6) + din_id*6.
    a_offsets = col_idx * (din * M) + din_id * M
    a0 = tl.load(a_ptr + a_offsets + 1, mask=col_mask, other=0.0)  # [BLOCK_N]
    a1 = tl.load(a_ptr + a_offsets + 0, mask=col_mask, other=0.0)  # [BLOCK_N]
    a0_tile = a0[None, :]  # [1, BLOCK_N]
    a1_tile = a1[None, :]  # [1, BLOCK_N]

    # ------- Forward Pass -------
    # x_tile: [BLOCK_M, 1]   (x is broadcast along tile columns)
    xp    = x_tile              # x value (broadcasted to [BLOCK_M, BLOCK_N])
    xp2   = xp * xp             # x^2
    abs_a1 = tl.abs(a1_tile)     # |a1|
    Q     = 1.0 + abs_a1 * xp2   # Denom: 1 + |a1|·x^2

    # Compute numerator P = (a0 + a1*x)*x
    P     = (a0_tile + a1_tile * xp) * xp

    # ------- Backward Derivatives -------
    # Gradient with respect to x:
    #   dF/dx = [a0 + 2a1*x – a0*|a1|*x^2] / Q^2
    dnum_dx = a0_tile + 2.0 * a1_tile * xp - a0_tile * abs_a1 * xp2
    dx_tile = (dnum_dx / (Q * Q)) * grad_tile  # grad_tile is the upstream gradient
    dx_reduce = tl.sum(dx_tile, axis=1)         # sum over tile columns → [BLOCK_M]
    
    # Atomic add into d_x (d_x shape: [B, din]). Each row gets the sum for the fixed din index.
    d_x_offsets = row_idx * din + din_id
    tl.atomic_add(d_x_ptr + d_x_offsets, dx_reduce, mask=row_mask)

    # Gradient with respect to a0:
    #   ∂F/∂a0 = x / Q
    da0_tile = (xp / Q) * grad_tile  # [BLOCK_M, BLOCK_N]

    # Gradient with respect to a1:
    #   ∂F/∂a1 = [x^2 * (1 – sign(a1)*a0*x)] / Q^2
    sign_a1 = tl.where(a1_tile < 0, -1.0, 1.0)
    da1_tile = (xp2 * (1.0 - sign_a1 * a0_tile * xp) / (Q * Q)) * grad_tile  # [BLOCK_M, BLOCK_N]

    da0_reduce = tl.sum(da0_tile, axis=0)  # reduce over batch rows -> [BLOCK_N]
    da1_reduce = tl.sum(da1_tile, axis=0)  # [BLOCK_N]

    # Atomic add into d_a (d_a shape: [dout, din, 6]); update only the first 2 coefficients.
    d_a_offsets = col_idx * (din * 2) + din_id * 2
    tl.atomic_add(d_a_ptr + d_a_offsets + 1, da0_reduce, mask=col_mask)
    tl.atomic_add(d_a_ptr + d_a_offsets + 0, da1_reduce, mask=col_mask)

    
def rational_bwd_triton(grad_output, x, n):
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
    grad_output_flat = grad_output.view(B, dout)

    d_x = torch.zeros_like(x_flat, dtype=torch.float32)
    d_n = torch.zeros_like(n, dtype=torch.float32)

    BLOCK_M = 128  # tile height along batch dimension
    BLOCK_N = 64  # tile width along dout dimension

    grid_m = ceil(B / BLOCK_M)
    grid_n = ceil(dout / BLOCK_N)
    # Grid is (batch_tiles, dout_tiles, din), each block works on one fixed din index.
    grid = (grid_m, grid_n, din)

    rational_bwd_kernel[grid](
        grad_output_flat.contiguous(),  # [B, dout]
        x_flat.contiguous(),            # [B, din]
        n.contiguous(),                 # [dout, din, 6]
        d_x,
        d_n,
        B,
        dout,
        din,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N
    )

    d_x = d_x.view(B_orig, L, din)
    return d_x, d_n


class RationalTriton_m2(torch.autograd.Function):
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

        return d_input, d_weight_numerator