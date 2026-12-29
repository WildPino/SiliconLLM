#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_BANK_KERNEL.md, lever 2): the expert computation of a bank on the
# host (sc4_host.HostWeights) as one autograd function, with Triton kernels that read the experts' 2-bit codes and fp32
# scales on the GPU and write no buffer of pairs x D:
#   gate-up forward   per expert, over its pairs sorted by expert: tl.dot of qx and the ternary rows in bf16 with fp32
#                     accumulation (exact integer sums, as sc4_model._GateUp)
#   down forward      per token, slots in order: y[n] = sum_s (sum_j qd[e, d, j] qh[p, j]) * sd[e, d] * sh[p]
#                     (the integer inner sum first, then the two fp32 scales: the engine's order)
#   down backward     per token: da[p, j] = sum_d dy[n, d] sd[e, d] qd[e, d, j]
#   gate-up backward  per token: dqx[n] = sum_s sum_j dG[p, j] Wq[e, j]
#   weight gradients  per expert, over its pairs in order: tl.dot of dG and of dy * sh in bf16 with qx and qh exact in
#                     bf16, fp32 accumulation
# No atomics: every sum runs in a fixed order, so two runs are bitwise equal. The elementwise maths between the kernels
# (scales, gated dReLU, router weight, A2) is sc4_model.experts_sparse's, with its backward written out.
#   python benchmarks/sparse_capacity/sc6_bank_kernel.py            (selftest against sc4_model.experts_sparse)
#   python benchmarks/sparse_capacity/sc6_bank_kernel.py --bench     (kernels against today's path, D384 e2k shapes)
import argparse, math, os, sys, time
import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_model as SM      # noqa: E402

BP = 64            # pairs per tile of the per-expert kernels
BK = 64            # columns of x per step of the gate-up forward (D must be a multiple)
BDC = 64           # columns of D per program of the weight gradients (D must be a multiple)
SB = 8             # slots per step of the per-token kernels (gcd with k)


# --------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _gateup_fwd(qx_ptr, cg_ptr, cu_ptr, order_ptr, tile_e_ptr, tile_s_ptr, end_ptr, out_ptr,
                K: tl.constexpr, D: tl.constexpr, H: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    e = tl.load(tile_e_ptr + pid)
    s0 = tl.load(tile_s_ptr + pid)
    end = tl.load(end_ptr + e)
    offs = s0 + tl.arange(0, BP)
    pm = offs < end
    pp = tl.load(order_ptr + offs, mask=pm, other=0)
    tok = pp // K
    cols = tl.arange(0, 2 * H)
    jj = cols % H
    isg = cols < H
    acc = tl.zeros((BP, 2 * H), dtype=tl.float32)
    for d0 in range(0, D, BK):
        dk = d0 + tl.arange(0, BK)
        x = tl.load(qx_ptr + tok[:, None] * D + dk[None, :], mask=pm[:, None], other=0.0)
        boff = (e * H + jj)[None, :] * (D // 4) + (dk // 4)[:, None]
        bg = tl.load(cg_ptr + boff, mask=isg[None, :], other=0)
        bu = tl.load(cu_ptr + boff, mask=(cols >= H)[None, :], other=0)
        b = tl.where(isg[None, :], bg, bu).to(tl.int32)
        q = ((b >> (2 * (dk % 4))[:, None]) & 3) - 1
        acc += tl.dot(x, q.to(tl.bfloat16), out_dtype=tl.float32)
    tl.store(out_ptr + pp[:, None] * (2 * H) + cols[None, :], acc, mask=pm[:, None])


@triton.jit
def _down_fwd(qh_ptr, sh_ptr, topi_ptr, cd_ptr, sd_ptr, y_ptr, K: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
              SB: tl.constexpr):
    n = tl.program_id(0)
    d = tl.arange(0, BD)
    dm = d < D
    sl = tl.arange(0, SB)
    acc = tl.zeros((BD,), dtype=tl.float32)
    for s0 in range(0, K, SB):                                                   # SB slots at a time, in order
        p = n * K + s0 + sl
        e = tl.load(topi_ptr + p)
        rows = e[:, None] * D + d[None, :]
        w = tl.load(cd_ptr + rows, mask=dm[None, :], other=0).to(tl.int32) & 0xFFFF   # the 8 trits of rows (e, d)
        inner = tl.zeros((SB, BD), dtype=tl.float32)
        for j in tl.static_range(8):                                             # integers: exact in any order
            inner += (((w >> (2 * j)) & 3) - 1).to(tl.float32) * tl.load(qh_ptr + p * 8 + j)[:, None]
        sdv = tl.load(sd_ptr + rows, mask=dm[None, :], other=0.0)
        acc += tl.sum(inner * sdv * tl.load(sh_ptr + p)[:, None], axis=0)
    tl.store(y_ptr + n * D + d, acc, mask=dm)


@triton.jit
def _down_bwd_a(dy_ptr, topi_ptr, cd_ptr, sd_ptr, da_ptr, K: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                SB: tl.constexpr):
    n = tl.program_id(0)
    d = tl.arange(0, BD)
    dm = d < D
    sl = tl.arange(0, SB)
    dyv = tl.load(dy_ptr + n * D + d, mask=dm, other=0.0)
    for s0 in range(0, K, SB):
        p = n * K + s0 + sl
        e = tl.load(topi_ptr + p)
        rows = e[:, None] * D + d[None, :]
        w = tl.load(cd_ptr + rows, mask=dm[None, :], other=0).to(tl.int32) & 0xFFFF
        t = dyv[None, :] * tl.load(sd_ptr + rows, mask=dm[None, :], other=0.0)  # zero on the masked lanes
        for j in tl.static_range(8):
            tl.store(da_ptr + p * 8 + j, tl.sum(t * (((w >> (2 * j)) & 3) - 1).to(tl.float32), axis=1))


@triton.jit
def _gateup_bwd_x(dg_ptr, topi_ptr, cg_ptr, cu_ptr, dqx_ptr, K: tl.constexpr, D: tl.constexpr, H: tl.constexpr,
                  BC: tl.constexpr, SB: tl.constexpr):
    # each code byte is read once: it holds columns 4c..4c+3, summed into four accumulators
    n = tl.program_id(0)
    c = tl.arange(0, BC)
    cm = c < D // 4
    sl = tl.arange(0, SB)
    a0 = tl.zeros((BC,), dtype=tl.float32); a1 = tl.zeros((BC,), dtype=tl.float32)
    a2 = tl.zeros((BC,), dtype=tl.float32); a3 = tl.zeros((BC,), dtype=tl.float32)
    for s0 in range(0, K, SB):
        p = n * K + s0 + sl
        e = tl.load(topi_ptr + p)
        p0 = tl.zeros((SB, BC), dtype=tl.float32); p1 = tl.zeros((SB, BC), dtype=tl.float32)
        p2 = tl.zeros((SB, BC), dtype=tl.float32); p3 = tl.zeros((SB, BC), dtype=tl.float32)
        for j in tl.static_range(2 * H):
            if j < H:
                b = tl.load(cg_ptr + (e * H + j)[:, None] * (D // 4) + c[None, :], mask=cm[None, :], other=0).to(tl.int32)
            else:
                b = tl.load(cu_ptr + (e * H + j - H)[:, None] * (D // 4) + c[None, :], mask=cm[None, :], other=0).to(tl.int32)
            g = tl.load(dg_ptr + p * (2 * H) + j)[:, None]
            p0 += g * ((b & 3) - 1).to(tl.float32)
            p1 += g * (((b >> 2) & 3) - 1).to(tl.float32)
            p2 += g * (((b >> 4) & 3) - 1).to(tl.float32)
            p3 += g * (((b >> 6) & 3) - 1).to(tl.float32)
        a0 += tl.sum(p0, axis=0); a1 += tl.sum(p1, axis=0); a2 += tl.sum(p2, axis=0); a3 += tl.sum(p3, axis=0)
    o = dqx_ptr + n * D + 4 * c
    tl.store(o, a0, mask=cm); tl.store(o + 1, a1, mask=cm); tl.store(o + 2, a2, mask=cm); tl.store(o + 3, a3, mask=cm)


@triton.jit
def _wgrad_gu(dg_ptr, qx_ptr, order_ptr, start_ptr, end_ptr, ex_ptr, dwg_ptr, dwu_ptr,
              K: tl.constexpr, D: tl.constexpr, H: tl.constexpr, BP: tl.constexpr, BDC: tl.constexpr):
    e = tl.load(ex_ptr + tl.program_id(0))
    dk = tl.program_id(1) * BDC + tl.arange(0, BDC)
    st = tl.load(start_ptr + e)
    en = tl.load(end_ptr + e)
    cols = tl.arange(0, 2 * H)
    acc = tl.zeros((2 * H, BDC), dtype=tl.float32)
    for p0 in range(st, en, BP):
        offs = p0 + tl.arange(0, BP)
        pm = offs < en
        pp = tl.load(order_ptr + offs, mask=pm, other=0)
        g = tl.load(dg_ptr + pp[None, :] * (2 * H) + cols[:, None], mask=pm[None, :], other=0.0).to(tl.bfloat16)
        x = tl.load(qx_ptr + (pp // K)[:, None] * D + dk[None, :], mask=pm[:, None], other=0.0)
        acc += tl.dot(g, x, out_dtype=tl.float32)
    jj = cols % H
    tl.store(dwg_ptr + (e * H + jj)[:, None] * D + dk[None, :], acc, mask=(cols < H)[:, None])
    tl.store(dwu_ptr + (e * H + jj)[:, None] * D + dk[None, :], acc, mask=(cols >= H)[:, None])


@triton.jit
def _wgrad_d(dy_ptr, qh_ptr, sh_ptr, order_ptr, start_ptr, end_ptr, ex_ptr, dwd_ptr,
             K: tl.constexpr, D: tl.constexpr, BP: tl.constexpr, BDC: tl.constexpr):
    e = tl.load(ex_ptr + tl.program_id(0))
    dk = tl.program_id(1) * BDC + tl.arange(0, BDC)
    st = tl.load(start_ptr + e)
    en = tl.load(end_ptr + e)
    j16 = tl.arange(0, 16)
    acc = tl.zeros((BDC, 16), dtype=tl.float32)
    for p0 in range(st, en, BP):
        offs = p0 + tl.arange(0, BP)
        pm = offs < en
        pp = tl.load(order_ptr + offs, mask=pm, other=0)
        shv = tl.load(sh_ptr + pp, mask=pm, other=0.0)
        dyt = tl.load(dy_ptr + (pp // K)[None, :] * D + dk[:, None], mask=pm[None, :], other=0.0)
        dyt = (dyt * shv[None, :]).to(tl.bfloat16)
        q = tl.load(qh_ptr + pp[:, None] * 8 + j16[None, :], mask=pm[:, None] & (j16 < 8)[None, :], other=0.0)
        acc += tl.dot(dyt, q.to(tl.bfloat16), out_dtype=tl.float32)
    tl.store(dwd_ptr + e * (D * 8) + dk[:, None] * 8 + j16[None, :], acc, mask=(j16 < 8)[None, :])


# --------------------------------------------------------------------------------------------- host side
def _bd(D):
    return 1 << (D - 1).bit_length()


def sort_pairs(topi, E):
    """Pairs p = n * k + slot grouped by expert (stable): order, start and end of each expert, the used experts, and
    the gate-up tiles (expert, first position) of BP pairs."""
    e = topi.reshape(-1)
    order = torch.sort(e, stable=True).indices
    counts = torch.bincount(e, minlength=E)
    ends = torch.cumsum(counts, 0); starts = ends - counts
    used = torch.nonzero(counts).squeeze(1)
    nt = (counts[used] + BP - 1) // BP
    tile_e = torch.repeat_interleave(used, nt)
    first = torch.repeat_interleave(torch.cumsum(nt, 0) - nt, nt)
    tile_s = starts[tile_e] + (torch.arange(tile_e.numel(), device=topi.device) - first) * BP
    return order, starts, ends, used, tile_e, tile_s


def _quant(x, lim):
    """sc2_model.act_q without autograd: (integer-valued q, absmax / 63 scale), the same operations."""
    s = (x.abs().amax(dim=-1, keepdim=True) / lim).clamp_min(1e-8)
    return torch.round(x / s).clamp_(-lim, lim), s


class _BankExperts(torch.autograd.Function):
    """y = the bank's expert computation (sc4_model.experts_sparse) on the selected pairs, from the GPU codes of hw.
    The backward gives dxf and dtopw and sends the weights' gradients to hw.grads_out, as sc4_host._HostQ does."""
    @staticmethod
    def forward(ctx, xf, topw, topi, anchor, hw):
        N, k = topi.shape; E, h, D = hw.E, hw.h, hw.D
        assert h == 8 and D % BK == 0 and D % BDC == 0, (h, D)
        hw.ready.wait()                                                       # pipelined update: this layer's codes
        cg, cu = hw.codes["Wg"], hw.codes["Wu"]; cd = hw.codes["Wd"].view(torch.int16).view(E, D)
        sg, su, sd = hw.scale["Wg"].view(E, h), hw.scale["Wu"].view(E, h), hw.scale["Wd"].view(E, D)
        topi = topi.contiguous(); sb = math.gcd(k, SB)
        qx, sx = _quant(xf, SM.QA)
        qxb = qx.to(torch.bfloat16).contiguous()
        order, starts, ends, used, tile_e, tile_s = sort_pairs(topi, E)
        gu = torch.empty(N * k, 2 * h, device=xf.device, dtype=torch.float32)
        _gateup_fwd[(tile_e.numel(),)](qxb, cg, cu, order, tile_e, tile_s, ends, gu, K=k, D=D, H=h, BP=BP, BK=BK)
        gu = gu.view(N, k, 2 * h)
        gi, ui = gu[..., :h], gu[..., h:]
        sgr, sur = sg[topi], su[topi]
        sxu = sx.unsqueeze(-1)
        g = gi * sxu * sgr
        u = ui * sxu * sur
        hh = torch.relu(g) * torch.relu(u) * topw.unsqueeze(-1)
        qh, sh = _quant(hh, SM.QA)
        qh, sh = qh.contiguous(), sh.contiguous()
        y = torch.empty(N, D, device=xf.device, dtype=torch.float32)
        _down_fwd[(N,)](qh, sh, topi, cd, sd, y, K=k, D=D, BD=_bd(D), SB=sb)
        ctx.save_for_backward(qxb, sx, topi, topw, g, u, qh, sh, order, starts, ends, used)
        ctx.hw = hw
        return y

    @staticmethod
    def backward(ctx, dy):
        qxb, sx, topi, topw, g, u, qh, sh, order, starts, ends, used = ctx.saved_tensors; hw = ctx.hw
        N, k = topi.shape; E, h, D = hw.E, hw.h, hw.D
        cg, cu = hw.codes["Wg"], hw.codes["Wu"]; cd = hw.codes["Wd"].view(torch.int16).view(E, D)
        sg, su, sd = hw.scale["Wg"].view(E, h), hw.scale["Wu"].view(E, h), hw.scale["Wd"].view(E, D)
        dy = dy.float().contiguous(); sb = math.gcd(k, SB)
        da = torch.empty(N * k, h, device=dy.device, dtype=torch.float32)
        _down_bwd_a[(N,)](dy, topi, cd, sd, da, K=k, D=D, BD=_bd(D), SB=sb)
        dhh = (da.view(N, k, h) * sh) / sh                                    # a = qh * sh, then the STE of A2
        rg, ru = torch.relu(g), torch.relu(u); tw = topw.unsqueeze(-1)
        prod = rg * ru
        dprod = dhh * tw
        dtopw = (dhh * prod).sum(-1)
        dg = torch.where(g > 0, dprod * ru, 0.0)
        du = torch.where(u > 0, dprod * rg, 0.0)
        sxu = sx.unsqueeze(-1)
        dG = torch.cat([dg * sg[topi] * sxu, du * su[topi] * sxu], -1).reshape(N * k, 2 * h).contiguous()
        dqx = torch.empty(N, D, device=dy.device, dtype=torch.float32)
        _gateup_bwd_x[(N,)](dG, topi, cg, cu, dqx, K=k, D=D, H=h, BC=_bd(D // 4), SB=sb)
        dqg = torch.zeros(E, h, D, device=dy.device); dqu = torch.zeros_like(dqg)
        dwd = torch.zeros(E, D, h, device=dy.device)
        if used.numel():
            grid = (used.numel(), D // BDC)
            _wgrad_gu[grid](dG, qxb, order, starts, ends, used, dqg, dqu, K=k, D=D, H=h, BP=BP, BDC=BDC)
            _wgrad_d[grid](dy, qh, sh, order, starts, ends, used, dwd, K=k, D=D, BP=BP, BDC=BDC)
        hw.grads_out(dqg, dqu, dwd * sd.unsqueeze(-1))                        # the mul backward of wdf = qd * sd
        return dqx / sx, dtopw, None, None, None


def bank_experts(xf, topw, topi, hw):
    with torch.autocast(xf.device.type, enabled=False):                     # fp32 around the kernels, as sc4_model's
        return _BankExperts.apply(xf.float(), topw.float(), topi, hw.anchor, hw)


# ----------------------------------------------------------------------------------------------- selftest
class _StubHW:
    """The GPU side of sc4_host.HostWeights for tests: codes and scales from fp32 masters (sc2_model.w_q, packed as
    sc4_host.unpack_codes reads them), and grads_out keeping the straight-through gradients."""
    def __init__(s, E, h, D, dev, seed):
        gen = torch.Generator().manual_seed(seed)
        s.E, s.h, s.D = E, h, D
        s.p = dict(Wg=torch.empty(E, h, D).uniform_(-1, 1, generator=gen), Wu=torch.empty(E, h, D).uniform_(-1, 1, generator=gen),
                   Wd=torch.empty(E, D, h).uniform_(-1, 1, generator=gen))
        s.codes, s.scale, s.q = {}, {}, {}
        for n, w in s.p.items():
            q, sc = SM.w_q(w)
            b = (q + 1).to(torch.uint8).reshape(-1, w.shape[-1] // 4, 4)
            s.codes[n] = (b[..., 0] | (b[..., 1] << 2) | (b[..., 2] << 4) | (b[..., 3] << 6)).reshape(*w.shape[:-1], w.shape[-1] // 4).to(dev)
            s.scale[n] = sc.to(dev); s.q[n] = q.to(dev)
        s.anchor = torch.zeros((), device=dev, requires_grad=True)
        import threading
        s.ready = threading.Event(); s.ready.set(); s.got = None

    def grads_out(s, dqg, dqu, dqd):
        s.got = [d / s.scale[n] for d, n in zip((dqg, dqu, dqd), ("Wg", "Wu", "Wd"))]


def _case(E, D, N, k, seed, dev):
    import sc4_model as M4
    hw = _StubHW(E, 8, D, dev, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    xf = torch.randn(N, D, generator=gen).to(dev)
    topi = torch.stack([torch.randperm(E, generator=gen)[:k] for _ in range(N)]).to(dev)
    topw = (torch.softmax(torch.randn(N, k, generator=gen), -1) * k).to(dev)
    dy = torch.randn(N, D, generator=gen).to(dev)
    # today's path, the weights as leaves (their gradient is what _HostQ.backward would receive)
    x0, w0 = xf.clone().requires_grad_(), topw.clone().requires_grad_()
    qs = [hw.q[n].clone().requires_grad_() for n in ("Wg", "Wu", "Wd")]
    y0 = M4.experts_sparse(x0, w0, topi, qs[0], hw.scale["Wg"], qs[1], hw.scale["Wu"], qs[2], hw.scale["Wd"])
    y0.backward(dy)
    ref = [y0.detach(), x0.grad, w0.grad] + [q.grad / hw.scale[n] for q, n in zip(qs, ("Wg", "Wu", "Wd"))]
    runs = []
    for _ in range(2):
        x1, w1 = xf.clone().requires_grad_(), topw.clone().requires_grad_()
        y1 = bank_experts(x1, w1, topi, hw); y1.backward(dy)
        runs.append([y1.detach(), x1.grad, w1.grad] + hw.got)
    return ref, runs


def selftest():
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    res = []
    def check(name, ok, info=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name} {info}")
    names = ("y", "dx", "dtopw", "dWg", "dWu", "dWd")
    tol = dict(y=1e-5, dx=1e-5, dtopw=1e-5, dWg=1e-2, dWu=1e-2, dWd=1e-2)
    for E, D, N, k, seed in ((64, 128, 96, 16, 0), (256, 192, 64, 128, 1), (2048, 384, 32, 128, 2)):
        ref, runs = _case(E, D, N, k, seed, dev)
        for nm, a, b in zip(names, ref, runs[0]):
            rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
            check(f"E={E} D={D} N={N} k={k}: {nm} against experts_sparse", rel < tol[nm], f"(rel {rel:.2e}, tol {tol[nm]:.0e})")
        check(f"E={E} D={D}: two runs bitwise equal", all(torch.equal(a, b) for a, b in zip(runs[0], runs[1])))
    import sc4_host as H4
    hw = _StubHW(16, 8, 64, dev, 4)
    check("stub codes read back by sc4_host.unpack_codes", all(torch.equal(H4.unpack_codes(hw.codes[n].view(-1, hw.p[n].shape[-1] // 4),
          hw.p[n].shape[-1]).view(hw.p[n].shape), hw.q[n]) for n in hw.p))
    # an expert never selected gets a zero gradient; a bank where one expert takes every token
    hw = _StubHW(32, 8, 64, dev, 5)
    topi = torch.stack([torch.arange(4) for _ in range(40)]).to(dev)       # experts 0-3 only, 40 pairs each
    x = torch.randn(40, 64, device=dev, requires_grad=True); w = torch.ones(40, 4, device=dev, requires_grad=True)
    bank_experts(x, w, topi, hw).sum().backward()
    check("unselected experts: zero gradient", all(float(g[4:].abs().max()) == 0.0 for g in hw.got))
    check("selected experts: nonzero gradient", all(float(g[:4].abs().max()) > 0.0 for g in hw.got))
    integration(check, dev)
    print("SELFTEST (sc6_bank_kernel)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


def integration(check, dev):
    """The levers inside sc4_model.PKBank with a real sc4_host.HostWeights: the bank's output, the gradients to its input
    and to the router, and the straight-through gradients that reach the host, with today's path, lever 1 (bitwise the
    same) and lever 2 (the tolerances of the selftest above); the path each forward reports."""
    import sc4_model as M4, sc4_host as H4
    for E, D in ((256, 128), (2048, 384)):
        torch.manual_seed(3)
        hw = H4.HostWeights(E, 8, D, 128, dev, torch.Generator().manual_seed(4))
        bank = M4.PKBank(D, E, k=128, host=hw).to(dev)
        gen = torch.Generator().manual_seed(5)
        x = torch.randn(2, 96, D, generator=gen).to(dev); dy = torch.randn(2, 96, D, generator=gen).to(dev)
        got = {}
        for mode in ("today", "rebuild", "kernel"):
            bank.rebuild_weights = mode == "rebuild"; bank.bank_kernel = mode == "kernel"
            bank.zero_grad(set_to_none=True); hw.acc_c = 0
            x1 = x.clone().requires_grad_()
            y = bank(x1); (y * dy).sum().backward(); torch.cuda.synchronize()
            got[mode] = [y.detach(), x1.grad] + [p.grad.clone() if p.grad is not None else torch.zeros(1, device=dev) for p in bank.router.parameters()] + \
                        [hw.g[n].clone() for n in H4.NAMES]
            check(f"E={E} D={D}: PKBank reports path {mode}", getattr(bank, "path", None) == mode)
        check(f"E={E} D={D}: lever 1 bitwise equal to today's path (output, input and router gradients, host gradients)",
              all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(got["today"], got["rebuild"])))
        nr = len(list(bank.router.parameters()))
        names = ["y", "dx"] + [f"router {i}" for i in range(nr)] + [f"host g {n}" for n in H4.NAMES]
        for nm, a, b in zip(names, got["today"], got["kernel"]):
            a, b = a.float().cpu(), b.float().cpu()
            rel = float((a - b).norm() / a.norm().clamp_min(1e-30)); tol = 1e-2 if nm.startswith("host") else 1e-5
            check(f"E={E} D={D}: lever 2 {nm} against today's path", rel < tol, f"(rel {rel:.2e}, tol {tol:.0e})")


def bench(N=8192, k=128, E=2048, D=384, reps=5):
    """The expert computation alone, today's path against the kernels, on random inputs at the shapes of one layer of
    D384 e2k (a reading; on a busy PC it is not a timing)."""
    import sc4_model as M4
    dev = torch.device("cuda")
    hw = _StubHW(E, 8, D, dev, 0)
    xf = torch.randn(N, D, device=dev); topw = torch.ones(N, k, device=dev)
    topi = torch.stack([torch.randperm(E, device=dev)[:k] for _ in range(N)])
    dy = torch.randn(N, D, device=dev)
    def today():
        x0, w0 = xf.clone().requires_grad_(), topw.clone().requires_grad_()
        qs = [hw.q[n].clone().requires_grad_() for n in ("Wg", "Wu", "Wd")]
        M4.experts_sparse(x0, w0, topi, qs[0], hw.scale["Wg"], qs[1], hw.scale["Wu"], qs[2], hw.scale["Wd"]).backward(dy)
    def new():
        x1, w1 = xf.clone().requires_grad_(), topw.clone().requires_grad_()
        bank_experts(x1, w1, topi, hw).backward(dy)
    for nm, f in (("today", today), ("kernels", new)):
        f(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(reps):
            f()
        torch.cuda.synchronize()
        print(f"  {nm}: {(time.perf_counter() - t0) / reps * 1e3:.1f} ms per layer, forward and backward; peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bench", action="store_true"); a = ap.parse_args()
    if a.bench:
        bench()
    else:
        sys.exit(0 if selftest() else 1)
