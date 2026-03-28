import torch
import helion
import helion.language as hl

@helion.kernel()
def hermite_fwd_func_kernel(
    x: torch.Tensor,        # [B, din]
    coeffs: torch.Tensor,   # [edges, num_coeffs]
    scale: torch.Tensor,    # [edges, 1]
    shift: torch.Tensor,    # [edges, 1]
    order: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    b, ins = x.shape
    edges, num_coeffs = coeffs.shape
    assert edges % ins == 0
    assert num_coeffs >= order + 1

    outs = edges // ins
    out = torch.empty((b, outs), device=x.device, dtype=x.dtype)
    z = torch.empty((b, edges), device=x.device, dtype=x.dtype)

    for batch_tile in hl.tile(b):
        for out_idx in range(outs):
            acc = torch.zeros_like(x[batch_tile, 0])

            for in_idx in range(ins):
                edge_idx = out_idx * ins + in_idx
                x_val = x[batch_tile, in_idx]
                z_val = scale[edge_idx, 0] * x_val + shift[edge_idx, 0]
                z[batch_tile, edge_idx] = z_val

                h0 = torch.ones_like(z_val)
                acc = acc + coeffs[edge_idx, 0] * h0

                if order >= 1:
                    h1 = z_val
                    acc = acc + coeffs[edge_idx, 1] * h1

                    hm2 = h0
                    hm1 = h1
                    for k in range(2, order + 1):
                        hk = z_val * hm1 - (k - 1) * hm2
                        acc = acc + coeffs[edge_idx, k] * hk
                        hm2 = hm1
                        hm1 = hk

            out[batch_tile, out_idx] = acc

    return out, z

@helion.kernel()
def hermite_bwd_func_kernel(
    grad_out: torch.Tensor, # [B, dout]
    z: torch.Tensor,        # [B, num_edges]
    x: torch.Tensor,        # [B, din]
    coeffs: torch.Tensor,   # [num_edges, num_coeffs]
    scale: torch.Tensor,    # [num_edges, 1]
) -> torch.Tensor:
    b, ins = z.shape
    edges, num_coeffs = coeffs.shape
    outs = edges // ins
    order = num_coeffs - 1
    grad_x = torch.empty_like(x)
    grad_s = torch.empty_like(scale)
    grad_t = torch.empty_like(scale)
    grad_c = torch.empty_like(coeffs)

    for batch_tile in hl.tile(b):
        for out_idx in range(outs):
            gout_tile = grad_out[batch_tile, out_idx]
            for in_idx in range(ins):
                edge_idx = out_idx*ins + in_idx
                z_val = z[batch_tile, in_idx]
                x_val = x[batch_tile, in_idx]

                h0 = torch.ones_like(z_val)
                dphi = torch.zeros_like(z_val)
                grad_c[edge_idx, 0] += torch.sum(gout_tile*h0)
                
                if order >= 1:
                    h1 = z_val
                    dphi = dphi + coeffs[edge_idx, 1]*h1
                    grad_c[edge_idx, 1] += torch.sum(gout_tile*h1)

                    hm2 = h0
                    hm1 = h1
                    for k in range(2, order + 1):
                        hk = z_val*hm1 - (k - 1)*hm2
                        dphi += coeffs[edge_idx, k]*k*hm1
                        grad_c[edge_idx, k] += torch.sum(gout_tile*hk)
                        hm2 = hm1
                        hm1 = hk

                prod = gout_tile*dphi
                grad_x[batch_tile, in_idx] += prod*scale[edge_idx, 0]
                grad_t[edge_idx, 0] += torch.sum(prod)
                grad_s[edge_idx, 0] += torch.sum(prod*x_val)
                
    return grad_x, grad_t, grad_s, grad_c

class HermiteHelion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeffs, scale, shifts, order):
        y, z = hermite_fwd_func_kernel(x, coeffs, scale, shifts, order)
        ctx.save_for_backward(z, x, coeffs, scale)
        return y
    
    @staticmethod
    def backward(ctx, grad_out):
        z, x, coeffs, scale = ctx.saved_tensors
        grad_x, grad_t, grad_s, grad_c = hermite_bwd_func_kernel(grad_out, z, x, coeffs, scale)
        return grad_x, grad_c, grad_s, grad_t, None