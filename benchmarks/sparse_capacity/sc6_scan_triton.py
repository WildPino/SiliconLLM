#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_SCAN_KERNEL.md): a fused Triton kernel for the Mamba-1 selective scan of
# phase55_ssm.SSMBlock, forward and backward, as a drop-in for today's loop. Same maths as the loop (and as
# mamba_ssm.selective_scan_ref): a_t = exp(dt_t A), h_t = a_t h_{t-1} + dt_t x_t B_t, y_t = sum_n C_t h_t (+ D x outside).
#   forward : one program per (batch, block of BD channels), the (BD, N) state in registers, a loop over L; the state at
#             every T-th step is saved (B, L/T, Dn, NP) for the backward.
#   backward: chunks of T in reverse; each chunk recomputes its T states from the saved one into a per-program scratch,
#             then runs the reverse recurrence G_t = dy_t C_t + a_{t+1} G_{t+1}. dB, dC are written per channel block
#             and summed in torch; dA per batch, summed in torch.
# Everything in fp32. Needs triton (triton-windows on this machine, with its bundled TinyCC: CC=<triton>/runtime/tcc/tcc.exe).
#   python sc6_scan_triton.py --selftest     (GPU; parity of outputs and gradients against today's loop)
import argparse, math, os, sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

T_CHUNK = 64
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase55"))
import phase55_ssm as _P55                                                     # noqa: E402
TODAY = _P55.SSMBlock.forward                                                  # today's loop, kept before any swap
BD = 32


@triton.jit
def _fwd(dt, x, Bm, Cm, A, y, hs, L, Dn, N, NCH, T: tl.constexpr, BD: tl.constexpr, NP: tl.constexpr):
    b = tl.program_id(0); pd = tl.program_id(1)
    od = pd * BD + tl.arange(0, BD); on = tl.arange(0, NP); md = od < Dn; mn = on < N
    m2 = md[:, None] & mn[None, :]
    Av = tl.load(A + od[:, None] * N + on[None, :], mask=m2, other=0.0)
    h = tl.zeros([BD, NP], dtype=tl.float32)
    for c in range(NCH):
        tl.store(hs + ((b * NCH + c) * Dn + od[:, None]) * NP + on[None, :], h, mask=m2)
        for j in range(T):
            t = c * T + j
            dt_t = tl.load(dt + (b * L + t) * Dn + od, mask=md, other=0.0)
            x_t = tl.load(x + (b * L + t) * Dn + od, mask=md, other=0.0)
            B_t = tl.load(Bm + (b * L + t) * N + on, mask=mn, other=0.0)
            C_t = tl.load(Cm + (b * L + t) * N + on, mask=mn, other=0.0)
            h = tl.exp(dt_t[:, None] * Av) * h + (dt_t * x_t)[:, None] * B_t[None, :]
            tl.store(y + (b * L + t) * Dn + od, tl.sum(h * C_t[None, :], axis=1), mask=md)


@triton.jit
def _bwd(dt, x, Bm, Cm, A, dy, hs, scr, ddt, dx, dBp, dCp, dAp, L, Dn, N, NCH, NDB,
         T: tl.constexpr, BD: tl.constexpr, NP: tl.constexpr):
    b = tl.program_id(0); pd = tl.program_id(1)
    od = pd * BD + tl.arange(0, BD); on = tl.arange(0, NP); md = od < Dn; mn = on < N
    m2 = md[:, None] & mn[None, :]
    lo = tl.arange(0, BD)[:, None] * NP + on[None, :]                     # this program's scratch slot layout
    sb = scr + (b * NDB + pd) * T * BD * NP
    Av = tl.load(A + od[:, None] * N + on[None, :], mask=m2, other=0.0)
    G = tl.zeros([BD, NP], dtype=tl.float32); gA = tl.zeros([BD, NP], dtype=tl.float32)
    for ci in range(NCH):
        c = NCH - 1 - ci
        h0 = tl.load(hs + ((b * NCH + c) * Dn + od[:, None]) * NP + on[None, :], mask=m2, other=0.0)
        h = h0
        for j in range(T):                                                  # recompute the chunk's states
            t = c * T + j
            dt_t = tl.load(dt + (b * L + t) * Dn + od, mask=md, other=0.0)
            x_t = tl.load(x + (b * L + t) * Dn + od, mask=md, other=0.0)
            B_t = tl.load(Bm + (b * L + t) * N + on, mask=mn, other=0.0)
            h = tl.exp(dt_t[:, None] * Av) * h + (dt_t * x_t)[:, None] * B_t[None, :]
            tl.store(sb + j * BD * NP + lo, h)
        tl.debug_barrier()
        for jj in range(T):                                                 # reverse recurrence
            j = T - 1 - jj; t = c * T + j
            dt_t = tl.load(dt + (b * L + t) * Dn + od, mask=md, other=0.0)
            x_t = tl.load(x + (b * L + t) * Dn + od, mask=md, other=0.0)
            B_t = tl.load(Bm + (b * L + t) * N + on, mask=mn, other=0.0)
            C_t = tl.load(Cm + (b * L + t) * N + on, mask=mn, other=0.0)
            dy_t = tl.load(dy + (b * L + t) * Dn + od, mask=md, other=0.0)
            h_t = tl.load(sb + j * BD * NP + lo)
            if j > 0:
                h_p = tl.load(sb + (j - 1) * BD * NP + lo)
            else:
                h_p = h0
            G = G + dy_t[:, None] * C_t[None, :]
            tl.store(dCp + ((b * NDB + pd) * L + t) * N + on, tl.sum(dy_t[:, None] * h_t, axis=0), mask=mn)
            a = tl.exp(dt_t[:, None] * Av)
            ga = G * h_p * a
            gb = tl.sum(G * B_t[None, :], axis=1)
            tl.store(ddt + (b * L + t) * Dn + od, tl.sum(ga * Av, axis=1) + gb * x_t, mask=md)
            tl.store(dx + (b * L + t) * Dn + od, gb * dt_t, mask=md)
            tl.store(dBp + ((b * NDB + pd) * L + t) * N + on, tl.sum(G * (dt_t * x_t)[:, None], axis=0), mask=mn)
            gA += ga * dt_t[:, None]
            G = G * a
        tl.debug_barrier()
    tl.store(dAp + (b * Dn + od[:, None]) * NP + on[None, :], gA, mask=m2)


class FusedScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dt, x, Bm, Cm, A):
        Bsz, L, Dn = dt.shape; N = A.shape[1]; T = T_CHUNK
        assert L % T == 0, "pad L to a multiple of T_CHUNK"
        dt, x, Bm, Cm, A = (t.contiguous().float() for t in (dt, x, Bm, Cm, A))
        NP = triton.next_power_of_2(N); NCH = L // T; NDB = triton.cdiv(Dn, BD)
        y = torch.empty(Bsz, L, Dn, device=dt.device, dtype=torch.float32)
        hs = torch.empty(Bsz, NCH, Dn, NP, device=dt.device, dtype=torch.float32)
        _fwd[(Bsz, NDB)](dt, x, Bm, Cm, A, y, hs, L, Dn, N, NCH, T=T, BD=BD, NP=NP)
        ctx.save_for_backward(dt, x, Bm, Cm, A, hs)
        return y

    @staticmethod
    def backward(ctx, dy):
        dt, x, Bm, Cm, A, hs = ctx.saved_tensors
        Bsz, L, Dn = dt.shape; N = A.shape[1]; T = T_CHUNK
        NP = triton.next_power_of_2(N); NCH = L // T; NDB = triton.cdiv(Dn, BD)
        dy = dy.contiguous().float()
        scr = torch.empty(Bsz * NDB * T * BD * NP, device=dt.device, dtype=torch.float32)
        ddt = torch.empty_like(dt); dx = torch.empty_like(x)
        dBp = torch.empty(Bsz, NDB, L, N, device=dt.device, dtype=torch.float32); dCp = torch.empty_like(dBp)
        dAp = torch.empty(Bsz, Dn, NP, device=dt.device, dtype=torch.float32)
        _bwd[(Bsz, NDB)](dt, x, Bm, Cm, A, dy, hs, scr, ddt, dx, dBp, dCp, dAp, L, Dn, N, NCH, NDB, T=T, BD=BD, NP=NP)
        return ddt, dx, dBp.sum(1), dCp.sum(1), dAp.sum(0)[:, :N]


def m1_forward_fused(s, x):
    """phase55_ssm.SSMBlock.forward with the fused scan (L padded to a multiple of T_CHUNK with zero dt: inert)."""
    B, L, _ = x.shape
    xz = s.in_proj(x); xx, z = xz.chunk(2, dim=-1)
    xx = F.silu(s.conv1d(xx.transpose(1, 2))[:, :, :L].transpose(1, 2))
    dbl = s.x_proj(xx); dt, Bm, Cm = torch.split(dbl, [s.dt_rank, s.N, s.N], dim=-1)
    dt = F.softplus(s.dt_proj(dt))
    A = -torch.exp(s.A_log.float())
    with torch.autocast(device_type=x.device.type, enabled=False):
        dt, Bm, Cm, xf = dt.float(), Bm.float(), Cm.float(), xx.float()
        pad = (-L) % T_CHUNK
        if pad:
            dt, Bm, Cm, xp = (F.pad(t, (0, 0, 0, pad)) for t in (dt, Bm, Cm, xf))
        else:
            xp = xf
        y = FusedScan.apply(dt, xp, Bm, Cm, A)[:, :L] + xf * s.Dskip.float()
    y = y.to(x.dtype) * F.silu(z)
    return s.out_proj(y)


def m1_forward_mamba(s, x):
    """phase55_ssm.SSMBlock.forward with mamba_ssm's CUDA selective_scan_fn (Linux only): the same maths, u (B, Dn, L),
    delta = dt after softplus (delta_softplus False, no delta_bias), B and C (B, N, L), D = Dskip, no z (the gate stays
    outside, as today)."""
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    B, L, _ = x.shape
    xz = s.in_proj(x); xx, z = xz.chunk(2, dim=-1)
    xx = F.silu(s.conv1d(xx.transpose(1, 2))[:, :, :L].transpose(1, 2))
    dbl = s.x_proj(xx); dt, Bm, Cm = torch.split(dbl, [s.dt_rank, s.N, s.N], dim=-1)
    dt = F.softplus(s.dt_proj(dt))
    A = -torch.exp(s.A_log.float())
    with torch.autocast(device_type=x.device.type, enabled=False):
        y = selective_scan_fn(xx.float().transpose(1, 2).contiguous(), dt.float().transpose(1, 2).contiguous(), A,
                              Bm.float().transpose(1, 2).contiguous(), Cm.float().transpose(1, 2).contiguous(),
                              D=s.Dskip.float(), z=None, delta_bias=None, delta_softplus=False).transpose(1, 2)
    y = y.to(x.dtype) * F.silu(z)
    return s.out_proj(y)


def enable_mamba():
    import phase55_ssm as P55
    P55.SSMBlock.forward = m1_forward_mamba


def block_parity(fwd, dev=None, seed=1):
    """Output and gradients of one D256 SSMBlock (B 4, L 512) with `fwd` against today's loop, in fp32 and under bf16
    autocast, beside the chunked lever's gap under bf16 (the rounding floor). Returns a dict of relative errors."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase55"))
    import phase55_ssm as P55, sc6_cores as C6
    dev = dev or torch.device("cuda"); rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    torch.manual_seed(seed); blk = P55.SSMBlock(256, 96, dt_rank=16).to(dev)
    with torch.no_grad():
        blk.A_log.copy_(torch.log(torch.rand_like(blk.A_log) * 15 + 1))
    xin = torch.randn(4, 512, 256, device=dev); loop = TODAY
    def run(f, bf16):
        blk.zero_grad(); xi = xin.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out = f(blk, xi)
        out.float().pow(2).mean().backward()
        return out.float(), {n: p.grad.clone() for n, p in blk.named_parameters()}, xi.grad.clone()
    out = {}
    for bf16 in (False, True):
        o0, g0, x0 = run(loop, bf16); o1, g1, x1 = run(fwd, bf16)
        k = "bf16" if bf16 else "fp32"
        out[f"{k}_out"] = rel(o1, o0); out[f"{k}_grad_max"] = max([rel(g1[n], g0[n]) for n in g0] + [rel(x1, x0)])
    o2, g2, x2 = run(lambda m, v: C6.m1_forward_chunked(m, v, 64), True); o0, g0, x0 = run(loop, True)
    out["bf16_floor_lever_grad_max"] = max([rel(g2[n], g0[n]) for n in g0] + [rel(x2, x0)])
    return out


def enable_fused():
    import phase55_ssm as P55
    P55.SSMBlock.forward = m1_forward_fused


def _loop(dt, x, Bm, Cm, A):
    dA = torch.exp(dt.unsqueeze(-1) * A); dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)
    h = torch.zeros(dt.shape[0], dt.shape[2], A.shape[1], device=dt.device, dtype=dt.dtype); ys = []
    for t in range(dt.shape[1]):
        h = dA[:, t] * h + dBx[:, t]; ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1)


def selftest():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "phase55"))
    import phase55_ssm as P55
    res = []
    def check(name, ok, info=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name:<78} {info}")
    rel = lambda a, b: ((a - b).norm() / b.norm().clamp_min(1e-30)).item()
    dev = torch.device("cuda"); g = torch.Generator(device="cpu").manual_seed(0)
    for (Bsz, L, Dn, N) in ((2, 128, 64, 96), (3, 192, 80, 96), (2, 128, 64, 16)):
        mk = lambda *s: torch.randn(*s, generator=g)
        dt = (F.softplus(mk(Bsz, L, Dn)) * 0.5).to(dev); x = mk(Bsz, L, Dn).to(dev)
        Bm = mk(Bsz, L, N).to(dev); Cm = mk(Bsz, L, N).to(dev); A = (-torch.exp(mk(Dn, N) * 0.5 + 1.0)).to(dev)
        ins = [t.clone().requires_grad_() for t in (dt, x, Bm, Cm, A)]
        ref = [t.double().clone().requires_grad_() for t in (dt, x, Bm, Cm, A)]
        y = FusedScan.apply(*ins); yr = _loop(*ref); w = torch.randn_like(yr)
        (y * w.float()).sum().backward(); (yr * w).sum().backward()
        check(f"forward = the loop in fp64 (B {Bsz}, L {L}, Dn {Dn}, N {N})", rel(y.double(), yr) < 1e-5, f"{rel(y.double(), yr):.1e}")
        errs = {n: rel(a.grad.double(), b.grad) for n, a, b in zip(("dt", "x", "B", "C", "A"), ins, ref)}
        check("gradients = the loop in fp64", max(errs.values()) < 1e-5, " ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    torch.manual_seed(1); blk = P55.SSMBlock(256, 96, dt_rank=16).to(dev)
    with torch.no_grad():
        blk.A_log.copy_(torch.log(torch.rand_like(blk.A_log) * 15 + 1))
    xin = torch.randn(4, 512, 256, device=dev)
    def run(fwd, bf16):
        blk.zero_grad(); xi = xin.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            out = fwd(blk, xi)
        out.float().pow(2).mean().backward()
        return out.float(), {n: p.grad.clone() for n, p in blk.named_parameters()}, xi.grad.clone()
    import sc6_cores as C6
    lever = lambda m, v: C6.m1_forward_chunked(m, v, 64)
    o0, g0, x0 = run(TODAY, False); o1, g1, x1 = run(m1_forward_fused, False)
    eg = {n: rel(g1[n], g0[n]) for n in g0}
    check("SSMBlock D256 in fp32: output = today's loop", rel(o1, o0) < 1e-5, f"{rel(o1, o0):.1e}")
    check("SSMBlock in fp32: every parameter gradient and the input gradient within 1e-5", max(list(eg.values()) + [rel(x1, x0)]) < 1e-5,
          f"max {max(eg.values()):.1e} ({max(eg, key=eg.get)}), input {rel(x1, x0):.1e}")
    o0, g0, x0 = run(TODAY, True); o1, g1, x1 = run(m1_forward_fused, True); o2, g2, x2 = run(lever, True)
    ef = max(rel(g1[n], g0[n]) for n in g0); el = max(rel(g2[n], g0[n]) for n in g0)
    check("SSMBlock in bf16 autocast: gradient gap to the loop within 2x the lever's (same maths, bf16 rounding)",
          ef <= 2 * el + 1e-6, f"fused {ef:.1e}, lever {el:.1e}, output fused {rel(o1, o0):.1e} lever {rel(o2, o0):.1e}")
    xs = torch.randn(2, 300, 256, device=dev)                               # L not a multiple of T: padding inert
    with torch.no_grad():
        check("SSMBlock: L = 300 (padded) = today's loop", rel(m1_forward_fused(blk, xs), TODAY(blk, xs)) < 1e-5)
    print("SELFTEST (fused scan)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})"); return all(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    sys.exit(0 if selftest() else 1)
