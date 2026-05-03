import torch
import helion
import helion.language as hl


@helion.kernel(autotune_effort="none", index_dtype=torch.int64)
def hermite_fwd_func_kernel(
    x:        torch.Tensor,  # [B, ins]
    c0:       torch.Tensor,  # [outs, ins]
    c1:       torch.Tensor,  # [outs, ins]
    c2:       torch.Tensor,  # [outs, ins]
    c3:       torch.Tensor,  # [outs, ins]
    c4:       torch.Tensor,  # [outs, ins]
    scale_oi: torch.Tensor,  # [outs, ins]
    shift_oi: torch.Tensor,  # [outs, ins]
    order: int = 4,
) -> torch.Tensor:
    b, ins = x.shape
    outs = c0.shape[0]

    out = torch.empty((b, outs), device=x.device, dtype=x.dtype)

    for batch_tile, out_tile in hl.tile([b, outs]):
        acc = hl.zeros([batch_tile, out_tile], dtype=torch.float32)

        for in_idx in range(ins):
            x_val = x[batch_tile, in_idx]                    # [batch_tile]
            sc    = scale_oi[out_tile, in_idx]               # [out_tile]
            sh    = shift_oi[out_tile, in_idx]               # [out_tile]
            z_val = sc[None, :] * x_val[:, None] + sh[None, :]  # [batch_tile, out_tile]

            h0  = torch.ones_like(z_val)
            h1  = z_val
            h2  = z_val * h1 - 1.0 * h0
            h3  = z_val * h2 - 2.0 * h1
            h4  = z_val * h3 - 3.0 * h2

            phi = (c0[out_tile, in_idx][None, :] * h0
                 + c1[out_tile, in_idx][None, :] * h1
                 + c2[out_tile, in_idx][None, :] * h2
                 + c3[out_tile, in_idx][None, :] * h3
                 + c4[out_tile, in_idx][None, :] * h4)

            acc = acc + phi

        out[batch_tile, out_tile] = acc

    return out


@helion.kernel(autotune_effort="none", index_dtype=torch.int64)
def hermite_bwd_func_kernel(
    grad_out: torch.Tensor,  # [B, outs]
    x:        torch.Tensor,  # [B, ins]
    c0:       torch.Tensor,  # [outs, ins]
    c1:       torch.Tensor,  # [outs, ins]
    c2:       torch.Tensor,  # [outs, ins]
    c3:       torch.Tensor,  # [outs, ins]
    c4:       torch.Tensor,  # [outs, ins]
    scale_oi: torch.Tensor,  # [outs, ins]
    shift_oi: torch.Tensor,  # [outs, ins]
) -> tuple[torch.Tensor, ...]:
    b, ins = x.shape
    outs = c0.shape[0]
    order = 4  # fixed; matches the 5 coefficient planes

    grad_x   = torch.zeros_like(x)
    grad_s   = torch.zeros_like(scale_oi)
    grad_t   = torch.zeros_like(shift_oi)
    dc0      = torch.zeros_like(c0)
    dc1      = torch.zeros_like(c1)
    dc2      = torch.zeros_like(c2)
    dc3      = torch.zeros_like(c3)
    dc4      = torch.zeros_like(c4)

    for batch_tile, out_tile in hl.tile([b, outs]):
        gout_tile = grad_out[batch_tile, out_tile]  # [batch_tile, out_tile]

        for in_idx in range(ins):
            x_val = x[batch_tile, in_idx]                    # [batch_tile]
            sc    = scale_oi[out_tile, in_idx]               # [out_tile]
            sh    = shift_oi[out_tile, in_idx]               # [out_tile]
            z_val = sc[None, :] * x_val[:, None] + sh[None, :]  # [batch_tile, out_tile]

            h0 = torch.ones_like(z_val)
            h1 = z_val
            h2 = z_val * h1 - 1.0 * h0
            h3 = z_val * h2 - 2.0 * h1
            h4 = z_val * h3 - 3.0 * h2

            hl.atomic_add(dc0, [out_tile, in_idx], torch.sum(gout_tile * h0, dim=0))
            hl.atomic_add(dc1, [out_tile, in_idx], torch.sum(gout_tile * h1, dim=0))
            hl.atomic_add(dc2, [out_tile, in_idx], torch.sum(gout_tile * h2, dim=0))
            hl.atomic_add(dc3, [out_tile, in_idx], torch.sum(gout_tile * h3, dim=0))
            hl.atomic_add(dc4, [out_tile, in_idx], torch.sum(gout_tile * h4, dim=0))

            dphi = (c1[out_tile, in_idx][None, :] * h0
                  + c2[out_tile, in_idx][None, :] * 2.0 * h1
                  + c3[out_tile, in_idx][None, :] * 3.0 * h2
                  + c4[out_tile, in_idx][None, :] * 4.0 * h3)

            prod = gout_tile * dphi  # [batch_tile, out_tile]

            # Different out_tile blocks race on the same batch rows — atomic required
            hl.atomic_add(grad_x, [batch_tile, in_idx], torch.sum(prod * sc[None, :], dim=1))

            hl.atomic_add(grad_s, [out_tile, in_idx], torch.sum(prod * x_val[:, None], dim=0))
            hl.atomic_add(grad_t, [out_tile, in_idx], torch.sum(prod, dim=0))

    return grad_x, grad_t, grad_s, dc0, dc1, dc2, dc3, dc4


def _split_coeffs_oi(coeffs, scale, shift, outs, ins, order):
    c_planes = [coeffs[:, k].view(outs, ins).contiguous() for k in range(order + 1)]
    while len(c_planes) < 5:
        c_planes.append(torch.zeros(outs, ins, dtype=coeffs.dtype, device=coeffs.device))
    scale_oi = scale.view(outs, ins).contiguous()
    shift_oi = shift.view(outs, ins).contiguous()
    return c_planes, scale_oi, shift_oi


class HermiteHelion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeffs, scale, shift, order):
        ins  = x.shape[-1]
        outs = coeffs.shape[0] // ins

        c_planes, scale_oi, shift_oi = _split_coeffs_oi(coeffs, scale, shift, outs, ins, order)
        y = hermite_fwd_func_kernel(x, *c_planes, scale_oi, shift_oi, order)

        ctx.save_for_backward(x, coeffs, scale, shift)
        ctx.order = order
        return y

    @staticmethod
    def backward(ctx, grad_out):
        x, coeffs, scale, shift = ctx.saved_tensors
        order = ctx.order
        ins   = x.shape[-1]
        edges = coeffs.shape[0]
        outs  = edges // ins

        c_planes, scale_oi, shift_oi = _split_coeffs_oi(coeffs, scale, shift, outs, ins, order)

        grad_x, grad_t_oi, grad_s_oi, *dc_planes = hermite_bwd_func_kernel(
            grad_out, x, *c_planes, scale_oi, shift_oi
        )

        grad_c = torch.stack(
            [dc_planes[k].reshape(edges) for k in range(order + 1)], dim=1
        )  # [edges, order+1]

        return grad_x, grad_c, grad_s_oi.reshape(edges, 1), grad_t_oi.reshape(edges, 1), None
