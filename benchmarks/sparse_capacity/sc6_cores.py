#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice: the three cores and the scan lever. Protocol:
# docs/research/SPARSE_CAPACITY/F6_CORES_PROTOCOL.md.
#
#   hybrid   today's core (phases 2-5): Mamba-1 SSM blocks (phase55_ssm.SSMBlock, N 96, expand 2, x_proj rank 26) with
#            one sliding-window attention at layer 5 (window 128, no position embedding). Unchanged.
#   attn     attention only: RoPE sliding-window attention (window 128) in all 8 layers, as sc_attn_mech.RoPESWA (the
#            arm that executed from scratch in the mechanism test) with inner width 13 D / 8 (416 at D256: 8 heads of 52)
#            so that its mixer parameters (3.41 M at D256) match the SSM cores' (3.40-3.57 M) (reviewer, objection 6).
#   m2h      Mamba-2-style hybrid: every SSM block replaced by Mam2Block, the attention at layer 5 unchanged. Scalar decay
#            per head, head dim P 64 (8 heads at expand 2), state N 96 (state per layer 8 x 64 x 96 = Mamba-1's 512 x 96),
#            parallel projections of z, x, B, C, dt at the block start, conv 4 on x B C, gated RMSNorm before out_proj,
#            SSD in chunks of 64 with matmuls (Dao and Gu 2024, ssd_minimal_discrete of state-spaces/mamba).
# Everything else (embedding, MLP/bank, router, norms, head) is the phase-4 model, unchanged. The recipe of the phase-6
# runs (make_opt) is phase 4's AdamW with the reference grouping of mamba_ssm: no weight decay on A_log, D (Dskip) and
# the biases (dt bias included), for every core (reviewer, objection 2: in phase 4's e2k s0 the decay took A_log from a
# mean of 3.60 to 0.06-0.12 per layer). The hybrid runs with the scan lever (same forward, gradients to 1e-6).
#
# The scan lever (Mamba-1 only, for the phase-6 hours): the same sequential loop, run in chunks of T steps under
# torch.utils.checkpoint, so that autograd keeps the (B, Dn, N) state at chunk boundaries and the (B, T, Dn, N) tensors
# of one chunk at a time instead of (B, L, Dn, N). Same forward arithmetic in the same order: the outputs are
# bit-identical; the gradients agree to fp32 rounding (the parameter gradients are summed chunk by chunk).
#
#   python benchmarks/sparse_capacity/sc6_cores.py --selftest
import argparse, math, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
import torch.utils.checkpoint as ckpt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "phase55"))
import phase55_ssm as P55   # noqa: E402

CORES = ("hybrid", "attn", "m2h")
# F6_ENGRAM_PROTOCOL.md: the hybrid core with the fused Triton scan (sc6_scan_triton) in place of the lever, as
#   hybrid_fused   the hybrid e2k model unchanged (the training check of the fused scan: same init, data and lr as the
#                  F6_CORES hybrid run, the first CHECK_STEPS steps)
#   hybrid_engram  every bank replaced by the dense ternary MLP of the active width (sc2_model.DenseMLP, 1,024 hidden =
#                  128 experts x 8) and two Engram-style tables at the e2k bank's parameters (sc6_engram)
#   hybrid_empty   the same module with one row per head: no n-gram information, the same active parameters
#                  (projections, gate, conv): the no-memory control (reviewer, objection 3)
#   hybrid_engram2 the equal-bytes cell (F6_ENGRAM_EM1.md): hybrid_engram with the tables trained in ternary (2 bits per
#                  value, absmean scale per row, straight-through: the bank's quantizer)
# F6_MIXED_PROTOCOL.md (core, bank and table together):
#   hybrid_mixed   the bank with 1,536 experts per layer (n1 x n2 = 48 x 32, k = 128) plus the two modules of hybrid_engram2
#                  (2-bit tables) with sc6_engram.MIX_ROWS rows per head: the e2k model's total within 0.1%, the table at
#                  24.6% of the sparse parameters; the forward keeps the bank's load term (sc6_engram.attach)
#   hybrid_dense   the bankless arm: hybrid_engram's dense ternary MLP (the same generator) and no module: the effect of the
#                  module's active parameters without memory is BPB(hybrid_dense) - BPB(hybrid_empty)
MEM_CORES = ("hybrid_fused", "hybrid_engram", "hybrid_empty", "hybrid_engram2", "hybrid_mixed", "hybrid_dense")
TABLE_CORES = ("hybrid_engram", "hybrid_empty", "hybrid_engram2", "hybrid_mixed")       # with Engram tables (--table-mult)
NOBANK_CORES = ("hybrid_engram", "hybrid_empty", "hybrid_engram2", "hybrid_dense")      # dense MLP: no router, no usage
STAGE_CORES = ("hybrid_engram", "hybrid_engram2", "hybrid_mixed")                       # the table cores with D-R stages
E_CORE = {"hybrid_mixed": 1536}                                                           # experts per layer (default e2k)
E2K_TOTAL = 105_600_480       # the e2k bank arm's parameters (F6_CORES): the mix refuses a total more than 0.1% away
ALL_CORES = CORES + MEM_CORES
CHECK_STEPS = 4000
ATTN_INNER = lambda D: 13 * D // 8
M2 = dict(P=64, N=96, expand=2, conv=4, chunk=64, dt_min=1e-3, dt_max=0.1, a_min=1.0, a_max=16.0)


# ------------------------------------------------------------------------------------------------------ Mamba-2 (SSD)
def segsum(x):
    """Stable segment sum over the last axis: out[..., i, j] = sum_{j < k <= i} x[..., k], -inf above the diagonal
    (ssd_minimal.segsum)."""
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)
    m1 = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~m1, 0)
    xs = torch.cumsum(x, dim=-2)
    m0 = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return xs.masked_fill(~m0, -torch.inf)


def ssd(X, A, B, C, block):
    """ssd_minimal_discrete. X (b, l, h, p), A (b, l, h) = dt * a (<= 0), B and C (b, l, h, n); l a multiple of block.
    h_t = exp(A_t) h_{t-1} + B_t X_t^T (per head, state (p, n)); Y_t = h_t C_t."""
    b, l, h, p = X.shape; c = l // block
    X, B, C = (t.reshape(b, c, block, *t.shape[2:]) for t in (X, B, C))
    A = A.reshape(b, c, block, h).permute(0, 3, 1, 2)                       # b h c l
    Ac = torch.cumsum(A, dim=-1)
    Lm = torch.exp(segsum(A))
    Yd = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lm, X)
    ds = torch.exp(Ac[..., -1:] - Ac)
    st = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, ds, X)
    st = torch.cat([torch.zeros_like(st[:, :1]), st], dim=1)
    dc = torch.exp(segsum(F.pad(Ac[..., -1], (1, 0))))
    st = torch.einsum("bhzc,bchpn->bzhpn", dc, st)[:, :-1]
    Yo = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, st, torch.exp(Ac))
    return (Yd + Yo).reshape(b, l, h, p)


def ssd_ref(X, A, B, C):
    """The recurrence, step by step (selftest only)."""
    b, l, h, p = X.shape; n = B.shape[-1]
    st = X.new_zeros(b, h, p, n); ys = []
    for t in range(l):
        st = torch.exp(A[:, t])[..., None, None] * st + X[:, t, :, :, None] * B[:, t, :, None, :]
        ys.append((st * C[:, t, :, None, :]).sum(-1))
    return torch.stack(ys, 1)


class GatedRMSNorm(nn.Module):
    """y = RMSNorm(y * silu(z)) over the whole inner width (mamba_ssm RMSNormGated, norm_before_gate=False)."""
    def __init__(s, d, eps=1e-5):
        super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps

    def forward(s, y, z):
        y = y * F.silu(z)
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + s.eps) * s.w


class Mam2Block(nn.Module):
    def __init__(s, D, P=M2["P"], N=M2["N"], expand=M2["expand"], conv=M2["conv"], chunk=M2["chunk"]):
        super().__init__()
        s.D, s.Dn, s.P, s.N, s.chunk, s.conv = D, expand * D, P, N, chunk, conv
        s.H = s.Dn // P; assert s.H * P == s.Dn
        s.in_proj = nn.Linear(D, 2 * s.Dn + 2 * N + s.H, bias=False)          # z, x, B, C, dt (one group for B, C)
        cw = s.Dn + 2 * N
        s.conv1d = nn.Conv1d(cw, cw, conv, groups=cw, padding=conv - 1, bias=True)
        dt = torch.exp(torch.rand(s.H) * (math.log(M2["dt_max"]) - math.log(M2["dt_min"])) + math.log(M2["dt_min"]))
        s.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))           # inverse softplus (Mamba-2 init)
        s.A_log = nn.Parameter(torch.log(torch.empty(s.H).uniform_(M2["a_min"], M2["a_max"])))
        s.Dskip = nn.Parameter(torch.ones(s.H))
        s.norm = GatedRMSNorm(s.Dn)
        s.out_proj = nn.Linear(s.Dn, D, bias=False)

    def forward(s, x):
        Bn, L, _ = x.shape
        zxbcdt = s.in_proj(x)
        z, xbc, dt = torch.split(zxbcdt, [s.Dn, s.Dn + 2 * s.N, s.H], dim=-1)
        xbc = F.silu(s.conv1d(xbc.transpose(1, 2))[:, :, :L].transpose(1, 2))
        xx, Bm, Cm = torch.split(xbc, [s.Dn, s.N, s.N], dim=-1)
        ft = torch.promote_types(x.dtype, torch.float32)                     # fp32 scan (fp64 in the selftest)
        with torch.autocast(device_type=x.device.type, enabled=False):
            dt = F.softplus(dt.to(ft) + s.dt_bias.to(ft))                    # (B, L, H)
            A = -torch.exp(s.A_log.to(ft))                                   # (H,)
            pad = (-L) % s.chunk                                             # padded at the end: dt = 0 there, so the
            X = (xx.to(ft) * dt.repeat_interleave(s.P, -1)).view(Bn, L, s.H, s.P)    # pad adds nothing to any output
            Ad = dt * A
            Bh = Bm.to(ft).unsqueeze(2).expand(Bn, L, s.H, s.N)
            Ch = Cm.to(ft).unsqueeze(2).expand(Bn, L, s.H, s.N)
            if pad:
                X, Ad, Bh, Ch = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (X, Ad, Bh, Ch))
            y = ssd(X, Ad, Bh, Ch, s.chunk)[:, :L].reshape(Bn, L, s.Dn)
            y = y + xx.to(ft) * s.Dskip.to(ft).repeat_interleave(s.P)
            y = s.norm(y, z.to(ft))
        return s.out_proj(y.to(x.dtype))


# ------------------------------------------------------------------------------------------------------ the scan lever
def _m1_chunk(h, dt, A, Bm, Cm, xx):
    """Today's loop (phase55_ssm.SSMBlock.forward) over one chunk, from state h."""
    dA = torch.exp(dt.unsqueeze(-1) * A)
    dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xx.unsqueeze(-1)
    dA_t, dBx_t, C_t = dA.unbind(1), dBx.unbind(1), Cm.unbind(1); ys = []
    for t in range(dt.shape[1]):
        h = dA_t[t] * h + dBx_t[t]
        ys.append((h * C_t[t].unsqueeze(1)).sum(-1))
    return torch.stack(ys, 1), h


def m1_forward_chunked(s, x, T=64):
    """phase55_ssm.SSMBlock.forward with the scan in chunks of T under checkpoint (the lever)."""
    B, L, _ = x.shape
    xz = s.in_proj(x); xx, z = xz.chunk(2, dim=-1)
    xx = F.silu(s.conv1d(xx.transpose(1, 2))[:, :, :L].transpose(1, 2))
    dbl = s.x_proj(xx); dt, Bm, Cm = torch.split(dbl, [s.dt_rank, s.N, s.N], dim=-1)
    dt = F.softplus(s.dt_proj(dt))
    A = -torch.exp(s.A_log.float())
    with torch.autocast(device_type=x.device.type, enabled=False):
        dt, Bm, Cm, xf = dt.float(), Bm.float(), Cm.float(), xx.float()
        h = torch.zeros(B, s.Dn, s.N, device=x.device, dtype=torch.float32); ys = []
        for a in range(0, L, T):
            args = (h, dt[:, a:a + T], A, Bm[:, a:a + T], Cm[:, a:a + T], xf[:, a:a + T])
            y, h = ckpt.checkpoint(_m1_chunk, *args, use_reentrant=False) if torch.is_grad_enabled() else _m1_chunk(*args)
            ys.append(y)
        y = torch.cat(ys, 1) + xf * s.Dskip.float()
    y = y.to(x.dtype) * F.silu(z)
    return s.out_proj(y)


class WideRoPESWA(nn.Module):
    """sc_attn_mech.RoPESWA with an inner width other than D: q, k, v in `inner` (H heads of inner / H), o back to D."""
    def __init__(s, D, H, inner, window=128):
        super().__init__(); s.H, s.inner, s.hd, s.win = H, inner, inner // H, window
        assert s.hd * H == inner and s.hd % 2 == 0
        s.qkv = nn.Linear(D, 3 * inner, bias=False); s.o = nn.Linear(inner, D, bias=False)

    def forward(s, x):
        B, L, D = x.shape; H, hd = s.H, s.hd
        q, k, v = s.qkv(x).split(s.inner, dim=-1)
        q = q.view(B, L, H, hd).transpose(1, 2); k = k.view(B, L, H, hd).transpose(1, 2); v = v.view(B, L, H, hd).transpose(1, 2)
        th = 10000.0 ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
        ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * th[None]
        c, sn = ang.cos(), ang.sin()
        def rot(t):
            t = t.float(); e, o = t[..., 0::2], t[..., 1::2]
            return torch.stack((e * c - o * sn, e * sn + o * c), -1).flatten(-2).to(v.dtype)
        q, k = rot(q), rot(k)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        idx = torch.arange(L, device=x.device)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - s.win)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        return s.o((att @ v).transpose(1, 2).reshape(B, L, s.inner))


# ------------------------------------------------------------------------------------------------------ core swap
def swap_core(m, core, seed=0):
    """Replace the mixers of a built phase-4 model (sc4_model.build / sc2_model.Student). The new mixers draw from their
    own generator state (torch.manual_seed(20000 + seed)), after the rest of the model was built as in phase 4."""
    assert core in ALL_CORES, core
    if core == "hybrid" or core in MEM_CORES:
        return [kind(b.mix) for b in m.blocks]
    D = m.blocks[0].norm.w.numel(); H = 8
    torch.manual_seed(20_000 + seed)
    for b in m.blocks:
        if core == "attn":
            b.mix = WideRoPESWA(D, H, ATTN_INNER(D))
        elif isinstance(b.mix, P55.SSMBlock):
            b.mix = Mam2Block(D)
    return [kind(b.mix) for b in m.blocks]


MB_CORE = {"hybrid": 16, "attn": 16, "m2h": 16, "hybrid_fused": 16, "hybrid_engram": 16, "hybrid_empty": 16, "hybrid_engram2": 16,
           "hybrid_mixed": 16, "hybrid_dense": 16}   # micro-batch of the D256 e2k step (16 x 512, no accumulation): the
                                                 # hybrid fits at 16 with the lever (time cell: 3.6 GB, 4.94 s)
CKPT_ROOT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"
REGISTERED = True             # F6_CORES_PROTOCOL registered (the phase-6 runs of the three cores)
REGISTERED_ENGRAM = True     # F6_ENGRAM_PROTOCOL: set to True only in the commit that registers it
REGISTERED_BYTES = True      # F6_ENGRAM_EM1 (the equal-bytes cell): set to True only in the commit that registers it
REGISTERED_MIXED = True      # F6_MIXED_PROTOCOL: set to True only in the commit that registers it


def registered(core):
    """The registration flag of a phase-6 core's protocol (the text runs and the pilots)."""
    if core in ("hybrid_mixed", "hybrid_dense"):
        return REGISTERED_MIXED
    if core == "hybrid_engram2":
        return REGISTERED_BYTES
    return REGISTERED_ENGRAM if core in MEM_CORES else REGISTERED


def stage_registered(core, f6c_flag):
    """The registration flag of the D-R stages (sc_aff_calib2, sc_dr3_named) from a core's text run: the three cores
    under F6_CORES (f6c_flag, the stage script's own), hybrid_engram under F6_ENGRAM, hybrid_engram2 and hybrid_mixed
    under F6_MIXED (EM1 ran no stages)."""
    if core in ("hybrid_engram2", "hybrid_mixed"):
        return REGISTERED_MIXED
    return REGISTERED_ENGRAM if core in MEM_CORES else f6c_flag


def arm_for(core, base):
    """The e2k arm dict of a phase-6 core: its micro-batch and its experts per layer."""
    return dict(base, mb=MB_CORE[core], E=E_CORE.get(core, base["E"]))


def no_decay(name):
    """mamba_ssm's grouping: A_log and D (_no_weight_decay) and every bias (param_grouping: name.endswith("bias"))."""
    return name.endswith("A_log") or name.endswith("Dskip") or name.endswith("bias")


def make_opt(m, lr, table_mult=None):
    """AdamW with the reference grouping; the Engram tables (if any) in a third group without decay and with lr_mult
    (sc4_train.train_step sets lr x lr_mult per group)."""
    import sc2_train as T
    tab = {n for n, p in m.named_parameters() if n.endswith(".table")}
    dec = [p for n, p in m.named_parameters() if not no_decay(n) and n not in tab]
    nod = [p for n, p in m.named_parameters() if no_decay(n) and n not in tab]
    groups = [dict(params=dec, weight_decay=T.WD), dict(params=nod, weight_decay=0.0)]
    if tab:
        assert table_mult is not None, "the tables need their lr multiplier"
        groups.append(dict(params=[p for n, p in m.named_parameters() if n in tab], weight_decay=0.0, lr_mult=float(table_mult)))
    return torch.optim.AdamW(groups, lr=lr, betas=T.BETAS, fused=True)


def enable_lever(T_chunk=64):
    """The scan lever for every Mamba-1 block of this process (phase55_ssm.SSMBlock.forward)."""
    P55.SSMBlock.forward = lambda s, x: m1_forward_chunked(s, x, T_chunk)


def apply_core(m, hws, core, seed, dev, lr, bpe=None, table_mult=None):
    """The phase-6 recipe after sc4_train.build_arm: swap the mixers, rebuild the optimizer with the reference
    grouping (make_opt), and the lever for the hybrid. MEM_CORES: the fused scan; hybrid_engram and hybrid_empty replace
    the banks (their own generator, 30000 + seed, the same for the two) and add the modules, with the e2k tables or
    with one row per head (bpe: the run's BPE, for the canonical map)."""
    import sc4_host as H4
    kinds = swap_core(m, core, seed)
    if core == "hybrid":
        enable_lever()
    elif core in MEM_CORES:
        import sc6_scan_triton as ST
        ST.enable_fused()
        if core != "hybrid_fused":
            import sc2_model as SM, sc6_engram as EG
            assert not hws, "the memory arms keep everything on the GPU"
            D = m.blocks[0].norm.w.numel(); V = m.head.weight.shape[0]
            torch.manual_seed(30_000 + seed)
            if core in NOBANK_CORES:
                for b in m.blocks:
                    b.mlp = SM.DenseMLP(D, SM.ACTIVE)
            else:                                                            # hybrid_mixed: the E_CORE bank of build_arm
                assert all(b.mlp.E == E_CORE[core] for b in m.blocks), [b.mlp.E for b in m.blocks]
            if core in TABLE_CORES:
                rows = {"hybrid_empty": 1, "hybrid_mixed": EG.MIX_ROWS}.get(core, EG.ROWS)
                EG.attach(m, bpe.exp_bytes, V, rows)
                EG.set_quant(m, "ternary" if core in ("hybrid_engram2", "hybrid_mixed") else "fp8")
    m.to(dev)
    opt = make_opt(m, lr, table_mult)
    m.updater = H4.Updater(hws); m._opt = opt
    return opt, kinds


def kind(mix):
    return {"SSMBlock": "m1", "Mam2Block": "m2", "SWABlock": "swa", "RoPESWA": "rope", "WideRoPESWA": "ropew"}[type(mix).__name__]


def mixer_params(m):
    return sum(p.numel() for b in m.blocks for p in b.mix.parameters())


# ------------------------------------------------------------------------------------------------------ selftest
def selftest(dev):
    res = []
    def check(name, ok, detail=""):
        res.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    rel = lambda a, b: float((a - b).detach().abs().max() / b.detach().abs().max().clamp_min(1e-12))
    torch.manual_seed(0)
    b, l, h, p, n = 2, 128, 3, 4, 5
    X = torch.randn(b, l, h, p, dtype=torch.float64, requires_grad=True)
    A = (-F.softplus(torch.randn(b, l, h, dtype=torch.float64))).requires_grad_()
    Bq = torch.randn(b, l, h, n, dtype=torch.float64, requires_grad=True); Cq = torch.randn(b, l, h, n, dtype=torch.float64, requires_grad=True)
    gy = torch.randn(b, l, h, p, dtype=torch.float64)
    y1 = ssd(X, A, Bq, Cq, 32); g1 = torch.autograd.grad(y1, (X, A, Bq, Cq), gy)
    y0 = ssd_ref(X, A, Bq, Cq); g0 = torch.autograd.grad(y0, (X, A, Bq, Cq), gy)
    e = max([rel(y1, y0)] + [rel(u, v) for u, v in zip(g1, g0)])
    check("SSD in chunks = the recurrence, outputs and gradients (fp64)", e < 1e-10, f"max rel {e:.1e}")
    # padding at the end changes no output
    blk = Mam2Block(32, P=8, N=6, chunk=16).double()
    xin = torch.randn(2, 40, 32, dtype=torch.float64)
    ya = blk(xin)
    yb = blk(xin[:, :33])
    check("Mam2Block: a shorter (padded) sequence gives the same prefix (causal, pad inert)", rel(yb, ya[:, :33]) < 1e-12,
          f"{rel(yb, ya[:, :33]):.1e}")
    yc = blk(torch.cat([xin[:, :20], torch.randn(2, 20, 32, dtype=torch.float64)], 1))
    check("Mam2Block: causal (changing the future leaves the past)", rel(yc[:, :20], ya[:, :20]) < 1e-12)
    # Mam2Block against a step-by-step version of the same block
    def blk_ref(s, x):
        Bn, L, _ = x.shape
        z, xbc, dt = torch.split(s.in_proj(x), [s.Dn, s.Dn + 2 * s.N, s.H], dim=-1)
        xbc = F.silu(s.conv1d(xbc.transpose(1, 2))[:, :, :L].transpose(1, 2))
        xx, Bm, Cm = torch.split(xbc, [s.Dn, s.N, s.N], dim=-1)
        dt = F.softplus(dt + s.dt_bias); A = -torch.exp(s.A_log)
        X = (xx * dt.repeat_interleave(s.P, -1)).view(Bn, L, s.H, s.P)
        y = ssd_ref(X, dt * A, Bm.unsqueeze(2).expand(Bn, L, s.H, s.N), Cm.unsqueeze(2).expand(Bn, L, s.H, s.N)).reshape(Bn, L, s.Dn)
        y = y + xx * s.Dskip.repeat_interleave(s.P)
        return s.out_proj(s.norm(y, z))
    check("Mam2Block = its step-by-step recurrence", rel(blk_ref(blk, xin), ya) < 1e-10, f"{rel(blk_ref(blk, xin), ya):.1e}")
    # the lever: bit-identical outputs and gradients to today's loop
    torch.manual_seed(1)
    sb = P55.SSMBlock(64, 12, dt_rank=8).to(dev)
    xs = torch.randn(3, 100, 64, device=dev, requires_grad=True)
    y0 = sb(xs); g0 = torch.autograd.grad(y0.sum(), [xs] + list(sb.parameters()))
    y1 = m1_forward_chunked(sb, xs, T=16); g1 = torch.autograd.grad(y1.sum(), [xs] + list(sb.parameters()))
    ge = max(rel(u, v) for u, v in zip(g1, g0))
    check("scan lever: outputs bit-identical to today's loop, gradients within 1e-6 relative", bool(torch.equal(y0, y1)) and ge < 1e-6,
          f"y {rel(y1, y0):.1e}, grads max {max(rel(u, v) for u, v in zip(g1, g0)):.1e}")
    # swap on a real phase-4 model
    import sc4_model as M4
    for core, want in (("hybrid", ["m1"] * 5 + ["swa"] + ["m1"] * 2), ("attn", ["ropew"] * 8), ("m2h", ["m2"] * 5 + ["swa"] + ["m2"] * 2)):
        torch.manual_seed(0); m = M4.build(64, 256, None, 0)
        got = swap_core(m, core, 0)
        check(f"swap {core}: mixers {got}", got == want, f"mixer params {mixer_params(m):,}")
    torch.manual_seed(0); m_w = M4.build(64, 256, None, 0); swap_core(m_w, "attn", 0)
    check("attn mixer parameters within 5% of m2h's (objection 6)", abs(mixer_params(m_w) / 3401448 - 1) < 0.05, f"{mixer_params(m_w):,}")
    xw = torch.randn(2, 40, 256); yw = m_w.blocks[0].mix(xw); yw2 = m_w.blocks[0].mix(torch.cat([xw[:, :20], torch.randn(2, 20, 256)], 1))
    check("WideRoPESWA is causal", rel(yw2[:, :20], yw[:, :20]) < 1e-6)
    torch.manual_seed(0); m_g = M4.build(64, 256, None, 0); swap_core(m_g, "m2h", 0); opt = make_opt(m_g, 1e-3)
    nod = {n for n, p in m_g.named_parameters() if no_decay(n)}
    want = {n for n in nod if n.endswith(("A_log", "Dskip", "dt_bias", "conv1d.bias"))}
    check("make_opt: A_log, Dskip, dt_bias and biases without decay, weights with it",
          opt.param_groups[1]["weight_decay"] == 0.0 and opt.param_groups[0]["weight_decay"] > 0 and want == nod and len(nod) >= 4 * 7
          and not any(n.endswith("weight") and "mix.in_proj" in n for n in nod), f"{len(nod)} no-decay tensors")
    torch.manual_seed(0); m_h = M4.build(64, 256, None, 0); swap_core(m_h, "hybrid", 0)
    nodh = {n for n, p in m_h.named_parameters() if no_decay(n)}
    check("hybrid: A_log, Dskip and dt_proj.bias without decay", all(any(n.endswith(f"{i}.mix.{k}") for n in nodh)
          for i in (0, 7) for k in ("A_log", "Dskip", "dt_proj.bias")))
    torch.manual_seed(0); m_a = M4.build(64, 256, None, 0); swap_core(m_a, "m2h", 0)
    torch.manual_seed(0); m_b = M4.build(64, 256, None, 0); swap_core(m_b, "m2h", 0)
    check("swap is deterministic", all(torch.equal(u, v) for u, v in zip(m_a.parameters(), m_b.parameters())))
    torch.manual_seed(0); m_h = M4.build(64, 256, None, 0)
    same_rest = all(torch.equal(u, v) for (nu, u), (nv, v) in zip(m_h.named_parameters(), m_b.named_parameters())
                    if ".mix." not in nu and nu == nv)
    check("swap leaves embedding, MLP/bank, norms and head equal to the hybrid's", same_rest)
    ok = all(res); print("SELFTEST", "PASS" if ok else "FAIL", f"({sum(res)}/{len(res)})"); return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sys.exit(0 if selftest(dev) else 1)
