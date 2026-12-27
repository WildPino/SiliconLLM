#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_ENGRAM_PROTOCOL.md): an Engram-style hashed N-gram memory (Cheng et al. 2026, "Conditional
# Memory via Scalable Lookup", arXiv 2601.07372, section 2; code github.com/deepseek-ai/Engram, engram_demo_v1.py) at
# the parameters of the e2k bank, on the same core, for the comparison bank against table.
#   - tokenizer compression (section 2.2): a surjective map of the 2,048 BPE ids to canonical ids by normalized text
#     (NFKC, NFD, strip accents, lowercase, whitespace collapsed and stripped, as the demo); a token whose bytes are not
#     valid UTF-8 keeps its own id
#   - hashed suffix N-grams of orders 2 and 3, K heads per order, each head a table of prime size; the hash is the
#     demo's multiplicative-XOR (random odd multipliers per layer and position), the index is mix % prime of the head
#   - e_t = the concatenation of all heads (eq. 2); k = W_K e_t, v = W_V e_t (eq. 3); gate
#     alpha = sigmoid(signed_sqrt(RMSNorm(h)^T RMSNorm(k) / sqrt(D))) (eq. 4 with the signed square root of the demo
#     and of DeepSeek's release); Y = SiLU(Conv1D(RMSNorm(alpha v))) + alpha v, depthwise causal, kernel 4, dilation 3,
#     zero init (eq. 5); H <- H + Y before the block (section 2.3)
#   - modules at blocks 1 and 4 of 8 (the paper's layers 2 and 15 of 30 and its 12-layer ablation, layers 2 and 6)
#   - one gate (no multi-branch hyper-connections in this core)
#   - the tables train with Adam at 5x the base lr and no weight decay (section 4.1), here AdamW's group with wd 0 and
#     lr_mult (sc4_train.train_step), the multiplier from the pilot (F6_ENGRAM_PROTOCOL section 3)
#   - table init N(0, 1/DH) (not stated in the paper; the demo leaves nn.Embedding's N(0, 1))
#   - the rows are read in FP8 e4m3 with a scale per row and a straight-through gradient, the storage format of the
#     released tables ("Let the Gate Decide", arXiv 2610.35985, section 1: the DeepSeek tables in FP8); quant =
#     "ternary" (absmean per row) and off = True (Y = 0) are readings of a trained model only (reviewer, F6_ENGRAM 1, 3)
#   - rows = 1: one row per head, so no n-gram information reaches the module (the control of F6_ENGRAM, same active
#     parameters: projections, gate, conv)
#   - the equal-bytes cell (F6_ENGRAM_EM1.md): the same table trained with quant = "ternary", the bank's quantizer
#     (sc2_model.w_q: absmean scale per row, straight-through gradient), here per row of DH = 32 values. Codes at 2 bits
#     per value and one scale per row: fewer code bits and fewer scales than the e2k bank (bytes_equal, selftest)
#   - the mixed cell (F6_MIXED_PROTOCOL.md): the same 2-bit modules with MIX_ROWS rows per head beside a bank of 1,536
#     experts per layer; attach keeps the bank's load term in the forward (aux), so the mix trains its router as the
#     bank arm does (selftest: with the table output at zero, logits and aux equal those of the bank model)
import math, os, sys, unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ORDERS = (2, 3)
HEADS = 8                     # per order, as the paper (section 4.1)
DH = 32                       # per head: 2 orders x 8 heads x 32 = 512 per token per module
LAYERS = (1, 4)
ROWS = 91_948                 # per head (the primes nearest to it, half below and half above): the two modules hold the e2k bank's
                              # parameters (rows_for_budget; selftest: total within 0.1% of the e2k model's 105,600,480)
E_MIX = 1536                  # F6_MIXED: the mix's experts per layer (sc6_cores.E_CORE)
MIX_ROWS = 24_068             # per head: the two modules fill the 25,174,144 parameters that 2,048 -> 1,536 experts free
                              # (rows_for_budget; selftest: the mix's total within 0.1% of the e2k model's)
TABLE_LR_MULT = 5.0
STORAGE = {"fp8": "FP8 e4m3, scale per row, STE", "ternary": "ternary (absmean per row of 32 values), 2 bits stored per value, STE"}
HASH_SEED = 20260112


def canonical_map(exp_bytes, V):
    """Token id -> canonical id (dense 0..Vc-1) and Vc. Normalization as engram_demo_v1.py."""
    keys = []
    for t in range(V):
        b = exp_bytes[t] if t < len(exp_bytes) else bytes([t % 256])
        try:
            s = b.decode("utf-8")
            s = unicodedata.normalize("NFKC", s)
            s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
            s = " ".join(s.lower().split())
            keys.append(("t", s) if s else ("raw", b))
        except UnicodeDecodeError:
            keys.append(("raw", b))
    ids = {}; canon = np.empty(V, dtype=np.int64)
    for t, k in enumerate(keys):
        canon[t] = ids.setdefault(k, len(ids))
    return torch.from_numpy(canon), len(ids)


def _is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def primes_around(n, count):
    """count distinct primes, half the nearest below n and half the nearest above, so that their sum stays near count x n.
    n = 1: count tables of one row (the control)."""
    if n == 1:
        return [1] * count
    lo, hi, p, q = [], [], n, n + 1
    while len(lo) < count // 2:
        if _is_prime(p):
            lo.append(p)
        p -= 1
    while len(hi) < count - count // 2:
        if _is_prime(q):
            hi.append(q)
        q += 1
    return lo + hi


class RMS(nn.Module):
    def __init__(s, d, eps=1e-6):
        super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps

    def forward(s, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps) * s.w


class EngramModule(nn.Module):
    def __init__(s, D, rows, layer_id, canon, Vc):
        super().__init__()
        s.D = D; s.nt = len(ORDERS) * HEADS
        s.register_buffer("canon", canon.clone(), persistent=False); s.pad = Vc
        ps = primes_around(rows, s.nt)                                        # distinct primes, one per head
        s.register_buffer("mods", torch.tensor(ps, dtype=torch.int64), persistent=False)
        s.register_buffer("offs", torch.tensor(np.concatenate([[0], np.cumsum(ps)[:-1]]), dtype=torch.int64), persistent=False)
        rng = np.random.default_rng(HASH_SEED + 10007 * layer_id)
        mult = rng.integers(1, 1 << 30, size=max(ORDERS)) * 2 + 1             # odd multipliers, products < 2^48
        s.register_buffer("mult", torch.tensor(mult, dtype=torch.int64), persistent=False)
        s.table = nn.Parameter(torch.empty(sum(ps), DH))
        nn.init.normal_(s.table, std=DH ** -0.5)
        de = s.nt * DH
        s.wk = nn.Linear(de, D, bias=False); s.wv = nn.Linear(de, D, bias=False)
        s.nq = RMS(D); s.nk = RMS(D); s.nv = RMS(D)
        s.conv = nn.Conv1d(D, D, 4, groups=D, dilation=max(ORDERS), bias=True)
        nn.init.zeros_(s.conv.weight); nn.init.zeros_(s.conv.bias)
        s.last_gate = None; s.quant = "fp8"; s.off = False

    def read_rows(s, ix):
        """The rows of ix as stored: FP8 e4m3 with a scale per row (straight-through), or ternary (absmean) for a reading."""
        e = F.embedding(ix, s.table)
        if s.quant == "fp8":
            sc = e.detach().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448.0
            q = (e.detach() / sc).to(torch.float8_e4m3fn).to(e.dtype) * sc
        elif s.quant == "ternary":
            sc = e.detach().abs().mean(-1, keepdim=True).clamp_min(1e-12)
            q = (e.detach() / sc).round().clamp(-1, 1) * sc
        else:
            return e
        return e + (q - e.detach())

    def indices(s, ids):
        """(B, T) token ids -> (B, T, nt) rows of the concatenated table."""
        c = s.canon[ids]
        B, T = c.shape; mx = max(ORDERS)
        cp = F.pad(c, (mx - 1, 0), value=s.pad)                               # positions before the start: pad id
        sh = [cp[:, mx - 1 - k: mx - 1 - k + T] for k in range(mx)]          # sh[k] = token at t - k
        out = []; j = 0
        for n in ORDERS:
            mix = sh[0] * s.mult[0]
            for k in range(1, n):
                mix = torch.bitwise_xor(mix, sh[k] * s.mult[k])
            for h in range(HEADS):
                out.append(torch.remainder(mix, s.mods[j]) + s.offs[j]); j += 1
        return torch.stack(out, -1)

    def forward(s, x, ids):
        B, T, D = x.shape
        if s.off:
            return torch.zeros_like(x)
        e = s.read_rows(s.indices(ids)).reshape(B, T, -1).to(x.dtype)
        k = s.wk(e); v = s.wv(e)
        g = (s.nq(x.float()) * s.nk(k.float())).sum(-1, keepdim=True) / math.sqrt(D)
        g = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
        s.last_gate = g.detach()
        vt = (g * v.float())
        z = s.nv(vt).transpose(1, 2)
        z = F.conv1d(F.pad(z, ((4 - 1) * max(ORDERS), 0)), s.conv.weight, s.conv.bias, groups=D, dilation=max(ORDERS))
        return (F.silu(z).transpose(1, 2) + vt).to(x.dtype)


def attach(m, exp_bytes, V, rows):
    """Engram modules on the blocks LAYERS of a sc2_model.Student; replaces the forward with one that adds Y to the
    residual before each of those blocks. aux: the sum of the blocks' load terms (the mix's banks), as Student.forward;
    0 when no block has one (DenseMLP)."""
    import torch.utils.checkpoint as ckpt
    canon, Vc = canonical_map(exp_bytes, V)
    D = m.emb.weight.shape[1]
    m.engram = nn.ModuleDict({str(l): EngramModule(D, rows, l, canon, Vc) for l in LAYERS})
    m.canon_V = Vc

    def forward(idx):
        x = m.emb(idx)
        for i, b in enumerate(m.blocks):
            if str(i) in m.engram:
                x = x + m.engram[str(i)](x, idx)
            x = ckpt.checkpoint(b, x, use_reentrant=False) if (m.training and m.use_ckpt) else b(x)
        auxs = [b.mlp.aux for b in m.blocks if getattr(b.mlp, "aux", None) is not None]
        return m.head(m.norm_f(x)), (sum(auxs) if auxs else x.new_zeros((), dtype=torch.float32))
    m.forward = forward
    return m


def gate_stats(m):
    """Mean and fraction above 0.5 of the gate of each module at its last forward (a reading)."""
    out = {}
    for l, e in m.engram.items():
        g = e.last_gate
        if g is not None:
            out[l] = dict(mean=float(g.float().mean()), open=float((g > 0.5).float().mean()))
    return out


def rows_for_budget(budget, D):
    """Rows per head so that tables + projections + norms + conv of the two modules fill `budget` parameters."""
    nt = len(ORDERS) * HEADS; de = nt * DH
    fixed = len(LAYERS) * (2 * de * D + 3 * D + 4 * D + D)
    return int((budget - fixed) // (len(LAYERS) * nt * DH))


def table_params(m):
    return [p for n, p in m.named_parameters() if n.endswith(".table")]


def set_quant(m, q):
    """The storage the tables are read in, for every module (training and evaluation alike)."""
    assert q in STORAGE, q
    for e in m.engram.values():
        e.quant = q


def bytes_equal(m_table, m_bank):
    """F6_ENGRAM_EM1: the 2-bit table against the e2k bank, as stored. Code bits: 2 per value / per weight. Scales: one
    per table row (DH values); the bank's w_q scales, one per row of the last dim: E x h for gate and up (rows of D),
    E x D for down (rows of h). Returns the counts and whether the table is at most the bank on both."""
    tv = sum(p.numel() for n, p in m_table.named_parameters() if n.endswith(".table"))
    ts = sum(p.shape[0] for n, p in m_table.named_parameters() if n.endswith(".table"))
    bv = bs = 0
    for b in m_bank.blocks:
        E, h, D = b.mlp.E, b.mlp.h, b.mlp.D
        bv += 3 * E * h * D; bs += 2 * E * h + E * D
    return dict(table_code_bytes=tv * 2 / 8, table_scales=ts, bank_code_bytes=bv * 2 / 8, bank_scales=bs,
                ok=(tv <= bv and ts <= bs))


def bank_codes(m):
    """Code values and w_q scales of a model's banks (0, 0 without banks)."""
    bv = bs = 0
    for b in m.blocks:
        if hasattr(b.mlp, "E"):
            E, h, D = b.mlp.E, b.mlp.h, b.mlp.D
            bv += 3 * E * h * D; bs += 2 * E * h + E * D
    return bv, bs


E2K_BANK = (2048, 8, 256, 8)  # the e2k bank arm: experts per layer, expert hidden, D, layers


def bytes_mixed(m_mix, ref=E2K_BANK):
    """F6_MIXED: the mix's sparse codes and scales (its 2-bit tables plus its bank) against the e2k bank's (ref). The
    projections (wk, wv: full precision) are outside this count and printed apart."""
    tv = sum(p.numel() for n, p in m_mix.named_parameters() if n.endswith(".table"))
    ts = sum(p.shape[0] for n, p in m_mix.named_parameters() if n.endswith(".table"))
    mv, ms = bank_codes(m_mix)
    E, h, D, L = ref; bv, bs = 3 * E * h * D * L, (2 * E * h + E * D) * L
    proj = sum(p.numel() for n, p in m_mix.named_parameters() if n.startswith("engram.") and (".wk." in n or ".wv." in n))
    return dict(mix_code_bytes=(tv + mv) * 2 / 8, mix_scales=ts + ms, table_code_bytes=tv * 2 / 8, mix_bank_code_bytes=mv * 2 / 8,
                bank_code_bytes=bv * 2 / 8, bank_scales=bs, share=tv / (tv + mv), projections=proj, projections_fp16_bytes=proj * 2,
                ok=(tv + mv <= bv and ts + ms <= bs))


def selftest():
    sys.path.insert(0, HERE)
    import sc2_model as SM
    res = []
    def check(name, ok, info=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name:<70} {info}")
    eb = [bytes([t]) for t in range(256)] + [b" The", b"the", b" the", b"\xc3", b"Caf\xc3\xa9", b"cafe"]
    canon, Vc = canonical_map(eb, len(eb))
    check("canonical map: ' The', 'the', ' the' one id; 'Cafe' with accent = 'cafe'; bad UTF-8 kept",
          canon[256] == canon[257] == canon[258] and canon[260] == canon[261] and canon[259] != canon[256], f"Vc {Vc}")
    torch.manual_seed(0)
    m = SM.Student(2048, M=0, quant=True)
    rows = 1000
    attach(m, [bytes([t % 256]) for t in range(2048)], 2048, rows)
    e = m.engram["1"]
    ids = torch.randint(0, 2048, (2, 40))
    ix = e.indices(ids)
    check("indices inside each head's table", bool(((ix - e.offs) >= 0).all() and ((ix - e.offs) < e.mods).all()))
    ids2 = ids.clone(); ids2[:, 30:] = torch.randint(0, 2048, (2, 10))
    check("hash is causal (changing the future leaves earlier rows)", bool((e.indices(ids2)[:, :30] == ix[:, :30]).all()))
    ids3 = ids.clone(); ids3[:, 10] = (ids3[:, 10] + 1) % 2048
    d = (e.indices(ids3) != ix).any(-1)[0]
    check("a token changes rows at t, t+1 (2- and 3-grams), t+2 (3-grams) only", bool(d[10] and d[11] and d[12] and not d[13:].any() and not d[:10].any()))
    x = torch.randn(2, 40, 256)
    y = e(x, ids)
    check("zero conv init: Y = gated value at start", torch.allclose(y, (e.last_gate * e.wv(e.read_rows(ix).reshape(2, 40, -1))), atol=1e-5))
    r = F.embedding(ix, e.table); q = e.read_rows(ix)
    rel8 = float(((q - r).abs().max(-1).values / r.abs().amax(-1)).max())
    g = torch.autograd.grad(e.read_rows(ix).sum(), e.table)[0]
    check("FP8 rows: within e4m3 rounding (<= 1/16 of the row max), gradient straight through",
          rel8 <= 1 / 16 and rel8 > 0 and torch.equal(g, torch.autograd.grad(F.embedding(ix, e.table).sum(), e.table)[0]), f"max rel {rel8:.4f}")
    e.quant = "ternary"; qt = e.read_rows(ix)
    gt = torch.autograd.grad(e.read_rows(ix).sum(), e.table)[0]; e.quant = "fp8"
    check("ternary reading: three levels per row", all(len(torch.unique(qt[0, 0, j])) <= 3 for j in range(4)))
    check("ternary training (EM1): the rows are sign(round) x absmean of the row, gradient straight through",
          torch.allclose(qt, (r / r.abs().mean(-1, keepdim=True)).round().clamp(-1, 1) * r.abs().mean(-1, keepdim=True), atol=1e-6)
          and torch.equal(gt, torch.autograd.grad(F.embedding(ix, e.table).sum(), e.table)[0]))
    set_quant(m, "ternary"); check("set_quant: every module", all(x.quant == "ternary" for x in m.engram.values())); set_quant(m, "fp8")
    e.off = True; check("off: Y = 0", float(e(x, ids).abs().max()) == 0.0); e.off = False
    m1 = SM.Student(2048, M=0, quant=True); attach(m1, [bytes([t % 256]) for t in range(2048)], 2048, 1)
    i1 = m1.engram["1"].indices(ids)
    check("rows = 1: every position reads the same rows (no n-gram information)", bool((i1 == i1[0, 0]).all()))
    lg, aux = m(ids)
    check("forward: logits and aux 0", lg.shape == (2, 40, 2048) and float(aux) == 0.0)
    x2 = torch.randn(2, 40, 256); x2b = x2.clone(); x2b[:, 25:] += 1.0; ids_b = ids.clone(); ids_b[:, 25:] = 7
    with torch.no_grad():
        e.conv.weight.normal_(); ya = e(x2, ids); yb = e(x2b, ids_b)
    check("module causal with a nonzero conv", torch.allclose(ya[:, :25], yb[:, :25], atol=1e-5))
    # the totals against the e2k model (the comparison is at equal parameters)
    import sc4_model as M4
    torch.manual_seed(0); me = M4.build(2048, 2048, None, 0); ne = sum(p.numel() for p in me.parameters())
    torch.manual_seed(0); md = SM.Student(2048, M=0, quant=True); attach(md, [bytes([t % 256]) for t in range(2048)], 2048, ROWS)
    nd = sum(p.numel() for p in md.parameters())
    check("engram arm total within 0.1% of the e2k model's", abs(nd / ne - 1) < 1e-3, f"{nd:,} against {ne:,}")
    check("rows_for_budget gives ROWS", rows_for_budget(ne - sum(p.numel() for p in SM.Student(2048, M=0, quant=True).parameters()), 256) == ROWS)
    be = bytes_equal(md, me)
    check("EM1 equal bytes: the 2-bit table has fewer code bits and fewer scales than the e2k bank", be["ok"],
          f"codes {be['table_code_bytes'] / 1e6:.2f} against {be['bank_code_bytes'] / 1e6:.2f} MB, scales {be['table_scales']:,} against {be['bank_scales']:,}")
    # planted positive: a stream whose next token is a fixed function of the two before it; embedding + one module +
    # head learns it, embedding + head alone (a bigram) cannot
    # F6_MIXED: the mix's total, its share and bytes, and its forward with the table off = the bank model's
    torch.manual_seed(0); mm = M4.build(2048, E_MIX, None, 0); nb = sum(p.numel() for p in mm.parameters())
    check("mixed: rows_for_budget of the parameters that 2,048 -> 1,536 experts free gives MIX_ROWS", rows_for_budget(ne - nb, 256) == MIX_ROWS,
          f"{rows_for_budget(ne - nb, 256):,} rows, budget {ne - nb:,}")
    attach(mm, [bytes([t % 256]) for t in range(2048)], 2048, MIX_ROWS); set_quant(mm, "ternary")
    nm = sum(p.numel() for p in mm.parameters())
    check("mixed: total within 0.1% of the e2k model's", abs(nm / ne - 1) < 1e-3, f"{nm:,} against {ne:,}")
    bm = bytes_mixed(mm)
    check("mixed: the e2k reference of bytes_mixed is the e2k model's banks", bank_codes(me) == (3 * 2048 * 8 * 256 * 8, (2 * 2048 * 8 + 2048 * 256) * 8))
    check("mixed: table share of the sparse parameters in 20-25%", 0.20 <= bm["share"] <= 0.25, f"{bm['share']:.4f}")
    check("mixed: sparse codes and scales at most the e2k bank's (2-bit form)", bm["ok"],
          f"codes {bm['mix_code_bytes'] / 1e6:.2f} against {bm['bank_code_bytes'] / 1e6:.2f} MB, scales {bm['mix_scales']:,} against "
          f"{bm['bank_scales']:,}; projections {bm['projections']:,} ({bm['projections_fp16_bytes'] / 1e6:.2f} MB at fp16, apart)")
    if torch.cuda.is_available():
        dv = torch.device("cuda")
        torch.manual_seed(0); mb_ = M4.build(2048, E_MIX, None, 0).to(dv)
        torch.manual_seed(0); mx_ = M4.build(2048, E_MIX, None, 0)
        attach(mx_, [bytes([t % 256]) for t in range(2048)], 2048, MIX_ROWS); mx_ = mx_.to(dv); set_quant(mx_, "ternary")
        for e_ in mx_.engram.values(): e_.off = True
        idx = torch.randint(0, 2048, (2, 64), device=dv)
        with torch.no_grad():
            l0, a0 = mb_(idx); l1, a1 = mx_(idx)
        check("mixed, table output at zero: logits and aux equal the E = 1,536 bank model's (bitwise)",
              bool(torch.equal(l0, l1)) and bool(torch.equal(a0, a1)) and float(a1) > 0, f"aux {float(a1):.5f}")
        for e_ in mx_.engram.values(): e_.off = False
        mx_.train(); lg_, ax_ = mx_(idx); (lg_.float().logsumexp(-1).mean() + ax_).backward()
        gr = mx_.blocks[0].mlp.router.K1.grad; gt = mx_.engram["1"].table.grad
        check("mixed, table on: aux > 0 and gradients reach the router keys and the table",
              float(ax_) > 0 and gr is not None and float(gr.abs().sum()) > 0 and gt is not None and float(gt.abs().sum()) > 0)
        del mb_, mx_; torch.cuda.empty_cache()
    else:
        check("mixed: the forward checks need CUDA", False)
    print("  planted control (CPU, ~1 min) ...", flush=True)
    ok_on, acc_on = planted(True); ok_off, acc_off = planted(False)
    check("planted: with the module the trigram rule is learned (> 0.9), without it not (< 0.3)", acc_on > 0.9 and acc_off < 0.3,
          f"with {acc_on:.3f}, without {acc_off:.3f}")
    _, a3_on = planted(True, order=3, V=16, steps=800); _, a3_off = planted(False, order=3, V=16, steps=800)
    check("planted, 3-gram path: a rule of the three previous tokens is learned (> 0.9), without the module not (< 0.3)",
          a3_on > 0.9 and a3_off < 0.3, f"with {a3_on:.3f}, without {a3_off:.3f}")
    _, a2t = planted(True, quant="ternary")
    check("planted, the table trained at 2 bits (EM1): the trigram rule is learned (> 0.9)", a2t > 0.9, f"with {a2t:.3f}")
    print("SELFTEST (engram)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})"); return all(res)


def planted(with_module, V=64, steps=400, seed=0, order=2, quant="fp8"):
    g = torch.Generator().manual_seed(seed)
    rule = torch.randint(0, V, (V,) * order, generator=g)                     # next = rule[t-order, ..., t-1]
    def look(x, t):
        return rule[tuple(x[:, t - order + j] for j in range(order))]
    def batch(n=32, L=64):
        x = torch.empty(n, L, dtype=torch.long); x[:, :order] = torch.randint(0, V, (n, order), generator=g)
        for t in range(order, L):
            x[:, t] = look(x, t)
            flip = torch.rand(n, generator=g) < 0.1                           # 10% noise keeps the stream from cycling
            x[flip, t] = torch.randint(0, V, (int(flip.sum()),), generator=g)
        return x
    torch.manual_seed(seed)
    D = 64; emb = nn.Embedding(V, D); head = nn.Linear(D, V)
    canon = torch.arange(V); mod = EngramModule(D, 4099, 0, canon, V); mod.quant = quant
    ps = list(emb.parameters()) + list(head.parameters()) + (list(mod.parameters()) if with_module else [])
    opt = torch.optim.Adam(ps, lr=3e-3)
    for _ in range(steps):
        x = batch(); h = emb(x[:, :-1])
        if with_module:
            h = h + mod(h, x[:, :-1])
        loss = F.cross_entropy(head(h).reshape(-1, V), x[:, 1:].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = batch(256); h = emb(x[:, :-1])
        if with_module:
            h = h + mod(h, x[:, :-1])
        pred = head(h).argmax(-1)[:, order - 1:]; tgt = x[:, order:]
        clean = torch.stack([look(x, t) for t in range(order, x.shape[1])], 1) == tgt   # positions without noise
        acc = float((pred == tgt)[clean].float().mean())
    return True, acc


def parity(core, ckpt, data_dir, out):
    """F6_ENGRAM section 4, rule 1b (reviewer, objection 2): on a trained checkpoint, the fused scan against the lever
    (the same maths): val BPB on the curve set (262,144 tokens) and the gradient of one training batch (bf16 autocast).
    Gate: |BPB difference| <= 5e-4 and gradient cosine >= 0.999."""
    import json
    sys.path.insert(0, HERE)
    import sc2_train as T, sc4_train as S4, sc6_cores as C6, sc6_scan_triton as ST
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    data = S4.Data4(data_dir, 0)
    m, opt, hws = S4.build_arm(C6.arm_for(core, S4.ARMS["e2k"]) if core in C6.ALL_CORES else dict(S4.ARMS["e2k"], mb=16), data.V, 0, dev)
    opt, _ = C6.apply_core(m, hws, core, 0, dev, 3e-3, bpe=data.d.bpe, table_mult=1.0 if core in C6.TABLE_CORES else None)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()})
    val = data.ids[data.ntr:data.ntr + T.VAL_CURVE_TOK + 1]
    torch.manual_seed(0); xy = data.batch(16).to(dev)
    def bpb():
        m.eval(); return T.eval_stream(m, val, data.el, dev, 16)["bpb"]
    def grad():
        m.train(); m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(xy[:, :-1]); loss = F.cross_entropy(lg.float().reshape(-1, data.V), xy[:, 1:].reshape(-1))
        loss.backward()
        return torch.cat([p.grad.float().flatten() for p in m.parameters() if p.grad is not None])
    ST.enable_fused(); b_f, g_f = bpb(), grad()
    C6.enable_lever(); b_l, g_l = bpb(), grad()
    cos = float((g_f @ g_l) / (g_f.norm() * g_l.norm())); rel = float((g_f - g_l).norm() / g_l.norm())
    ok = abs(b_f - b_l) <= 5e-4 and cos >= 0.999
    res = dict(core=core, ckpt=ckpt, step=ck.get("step"), bpb_fused=b_f, bpb_lever=b_l, d_bpb=b_f - b_l, grad_cos=cos, grad_rel=rel, ok=ok)
    print("PARITY", json.dumps(res)); print(f"FUSED/LEVER PARITY ({core}): {'PASS' if ok else 'FAIL'}")
    json.dump(res, open(out, "w"), indent=1)
    return ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--parity", action="store_true"); ap.add_argument("--core")
    ap.add_argument("--ckpt"); ap.add_argument("--data-dir"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.parity:
        sys.exit(0 if parity(a.core, a.ckpt, a.data_dir, a.out) else 1)
    sys.exit(0 if selftest() else 1)
