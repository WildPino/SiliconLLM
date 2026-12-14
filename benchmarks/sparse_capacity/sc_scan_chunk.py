# Prototype (not in the repo yet): Mamba-1 selective scan in chunks of T steps, with recompute.
# Inside a chunk: S = cumsum(dt*A) (all <= 0 increments), h_t = exp(S_t) h0 + sum_{s<=t} exp(S_t - S_s) dBx_s, computed
# with the masked T x T segment sum (exponents always <= 0: stable). Each chunk runs under torch.utils.checkpoint, so
# autograd keeps only the boundary state (B, Dn, N) per chunk and recomputes the chunk in backward.
import sys, time, torch
import torch.utils.checkpoint as ckpt


def scan_ref(dt, A, Bm, Cm, xx):
    """The phase-55 loop (phase55_ssm.SSMBlock.forward), without the D skip."""
    dA = torch.exp(dt.unsqueeze(-1) * A); dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xx.unsqueeze(-1)
    B, L, Dn = dt.shape; h = torch.zeros(B, Dn, A.shape[1], dtype=dt.dtype, device=dt.device); ys = []
    for t in range(L):
        h = dA[:, t] * h + dBx[:, t]; ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1)


def _chunk(h0, dt, A, Bm, Cm, xx):
    T = dt.shape[1]
    la = dt.unsqueeze(-1) * A                                   # (B,T,Dn,N), <= 0
    S = la.cumsum(1)
    dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xx.unsqueeze(-1)   # (B,T,Dn,N)
    seg = S.unsqueeze(2) - S.unsqueeze(1)                        # (B,t,s,Dn,N) = S_t - S_s
    mask = torch.ones(T, T, dtype=torch.bool, device=dt.device).tril()
    W = torch.where(mask[None, :, :, None, None], seg, seg.new_tensor(float("-inf"))).exp()
    H = torch.einsum("btsdn,bsdn->btdn", W, dBx) + S.exp() * h0.unsqueeze(1)
    y = (H * Cm.unsqueeze(2)).sum(-1)
    return y, H[:, -1]


def scan_chunked(dt, A, Bm, Cm, xx, T=16, recompute=True):
    B, L, Dn = dt.shape; h = torch.zeros(B, Dn, A.shape[1], dtype=dt.dtype, device=dt.device); ys = []
    for a in range(0, L, T):
        args = (h, dt[:, a:a + T], A, Bm[:, a:a + T], Cm[:, a:a + T], xx[:, a:a + T])
        y, h = ckpt.checkpoint(_chunk, *args, use_reentrant=False) if (recompute and torch.is_grad_enabled()) else _chunk(*args)
        ys.append(y)
    return torch.cat(ys, 1)


def check(dev="cpu", B=2, L=64, Dn=32, N=8, T=16):
    torch.manual_seed(0)
    dt = torch.nn.functional.softplus(torch.randn(B, L, Dn, device=dev) - 1).requires_grad_()
    A = (-torch.arange(1, N + 1, dtype=torch.float32, device=dev).repeat(Dn, 1)).requires_grad_()
    Bm, Cm, xx = (torch.randn(B, L, N, device=dev).requires_grad_(), torch.randn(B, L, N, device=dev).requires_grad_(),
                  torch.randn(B, L, Dn, device=dev).requires_grad_())
    ins = (dt, A, Bm, Cm, xx); gy = torch.randn(B, L, Dn, device=dev)
    yr = scan_ref(*ins); gr = torch.autograd.grad(yr, ins, gy)
    yc = scan_chunked(*ins, T=T); gc = torch.autograd.grad(yc, ins, gy)
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))
    out = {"y": rel(yc, yr), **{n: rel(a, b) for n, a, b in zip(("dt", "A", "B", "C", "x"), gc, gr)}}
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    for T in (8, 16, 32):
        print("T", T, {k: f"{v:.1e}" for k, v in check(T=T).items()})
    print("L not a multiple of T:", {k: f"{v:.1e}" for k, v in check(L=50, T=16).items()})
