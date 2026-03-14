import torch
import helion
import helion.language as hl

@helion.kernel
def rational_fwd_splitk_kernel(
    x,
    a,
    b
):
    B, din = x.size()
    dout = a.size(0)

    out = torch.empty(B, dout, dtype=torch.float32, device=x.device)

    for tile_b in hl.tile(B):
        x_tile = x[tile_b, :].to(torch.float32)

        for d in range(dout):
            a_d = a[d]  # [din, 4]
            b_d = b[d]  # [din, 3]
            num = a_d[:, 3] + x_tile * (a_d[:, 2] + x_tile * (a_d[:, 1] + x_tile * a_d[:, 0]))
            den = 1.0 + x_tile * (b_d[:, 2] + x_tile * (b_d[:, 1] + x_tile * b_d[:, 0]))
            out[tile_b, d] = (num / den).sum(dim=-1)
    
    return out

@helion.kernel
def rational_bwd_params(
    grad_output: torch.Tensor,  # [B, dout]
    x: torch.Tensor,            # [B, din]
    a: torch.Tensor,            # [dout, din, 4]
    b: torch.Tensor,            # [dout, din, 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    B, dout = grad_output.shape
    _, din = x.shape
    M, N = 4, 3

    d_a = torch.zeros_like(a)
    d_b = torch.zeros_like(b)

    for tile_n, tile_k in hl.tile([dout, din]):
        a_tile = a[tile_n, tile_k, :]   # [tile_n, tile_k, M]
        b_tile = b[tile_n, tile_k, :]   # [tile_n, tile_k, N]

        da_acc = hl.zeros([tile_n, tile_k, M], dtype=torch.float32)
        db_acc = hl.zeros([tile_n, tile_k, N], dtype=torch.float32)

        for tile_b in hl.tile(B):
            x_tile = x[tile_b, tile_k]          # [tile_b, tile_k]
            go_tile = grad_output[tile_b, tile_n] # [tile_b, tile_n]

            # compute P, Q, invQ, mpq2 using x_tile and a_tile, b_tile
            # accumulate into da_acc, db_acc
            x1 = x_tile[:, None, :]        # [tile_b, 1, tile_k]
            x2 = x1 * x1
            x3 = x2 * x1

            a0 = a_tile[None, :, :, 0]     # [1, tile_n, tile_k]
            a1 = a_tile[None, :, :, 1]
            a2 = a_tile[None, :, :, 2]
            a3 = a_tile[None, :, :, 3]

            b0 = b_tile[None, :, :, 0].abs()  # [1, tile_n, tile_k]
            b1 = b_tile[None, :, :, 1].abs()
            b2 = b_tile[None, :, :, 2].abs()

            P = a0 + a1*x1 + a2*x2 + a3*x3   # [tile_b, tile_n, tile_k]
            Q = 1 + b0*x1.abs() + b1*x2 + b2*x3.abs()  # [tile_b, tile_n, tile_k]

            invQ = 1/Q
            mpq2 = -(P * invQ) * invQ  # -P / Q^2

            x0 = torch.ones_like(x1)       # [tile_b, 1, tile_k]
            go = go_tile[:, :, None]        # [tile_b, tile_n, 1]

            da_acc[0] += torch.sum(go * invQ * x0, dim=0)  # sum over tile_b
            da_acc[1] += torch.sum(go * invQ * x1, dim=0)
            da_acc[2] += torch.sum(go * invQ * x2, dim=0)
            da_acc[3] += torch.sum(go * invQ * x3, dim=0)

        d_a[tile_n, tile_k, :] = da_acc
        d_b[tile_n, tile_k, :] = db_acc

    return d_a, d_b
            
