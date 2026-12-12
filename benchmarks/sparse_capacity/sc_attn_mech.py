#!/usr/bin/env python3
# Sparse Capacity, mechanism test before phase 6 (ATTN_MECH_PROTOCOL.md): how many attention layers the core needs to
# execute the explicit affine families (sc_aff.py), trained from scratch on those lines only.
# Arms (dense ternary MLP of hidden 4D in place of the bank; everything else is the phase-4 core: SWA window 128 without
# positional encoding, Mamba-1 SSM with its width-4 convolution). Sequences of 512 tokens, as in phase 4: past position
# 128 the attention sees a full window and gets no position from the causal mask.
#   rope  D256 L8, attention with RoPE at every layer   (positive control and gate: if it fails, the run is VOID)
#   attn  D256 L8, attention without RoPE at every layer (reading)
#   a2    D256 L8, attention at layers 1 and 5         (H3's hybrid placement: the second layer and layer 2 + L/2)
#   a1    D256 L8, attention at layer 5                (the phase-4 core)
#   a4    D256 L8, attention at layers 1, 3, 5, 7
#   big1  D512 L12, attention at layer 7               (only if no D256 hybrid executes; learning rate from a pilot)
# Same tokens for every arm; exact (all answer tokens greedy) and per-digit accuracy on held-out (rule, input) pairs
# whose rules never appear in training. This script prints numbers; the verdict is sc_attn_mech_verdict.py's.
#   python benchmarks/sparse_capacity/sc_attn_mech.py --selftest --data-dir DIR
#   python benchmarks/sparse_capacity/sc_attn_mech.py --time --data-dir DIR [--arms ...]   (speed, not a benchmark)
#   python benchmarks/sparse_capacity/sc_attn_mech.py --run [--resume] --data-dir DIR
import argparse, hashlib, json, math, os, random, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F
import sc2_model as SM, sc2_train as T, sc4_train as S4, sc_aff as A
sys.path.insert(0, os.path.join(HERE, "..", "phase55"))
from phase55_ssm import SWABlock  # noqa: E402


class RoPESWA(SWABlock):
    """SWABlock with rotary position embedding on q and k (Su et al. 2021, eq. 14-15: 2-D rotations of consecutive
    pairs by m theta_i, theta_i = 10000^(-2(i-1)/d), d the head dim)."""
    def forward(s, x):
        B, L, D = x.shape; H, hd = s.H, s.hd
        q, k, v = s.qkv(x).split(D, dim=-1)
        q = q.view(B, L, H, hd).transpose(1, 2); k = k.view(B, L, H, hd).transpose(1, 2); v = v.view(B, L, H, hd).transpose(1, 2)
        th = 10000.0 ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)      # (hd/2,)
        ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * th[None]            # (L, hd/2)
        c, sn = ang.cos(), ang.sin()
        def rot(t):
            t = t.float(); e, o = t[..., 0::2], t[..., 1::2]
            return torch.stack((e * c - o * sn, e * sn + o * c), -1).flatten(-2).to(v.dtype)
        q, k = rot(q), rot(k)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        idx = torch.arange(L, device=x.device)
        mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - s.win)
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        return s.o((att @ v).transpose(1, 2).reshape(B, L, D))

REGISTERED = False
AMEND = 1                              # amendment 1, after the VOID run (results/sparse_capacity/attn_mech): lines in three parts
PARTS = ("mul", "add", "full")         # per line, uniform: b = 0 | a = 1 | the full rule (the test is full rules only)
FAMS = ("aff",)                        # amendment 1: aff only in training and readings, as in the pilot (affperm halved
                                       # the full-aff exposure the pilot validated; the decision was on aff already)
RES = os.path.join(HERE, "..", "..", "results", "sparse_capacity", "attn_mech_em1")
CKPT_DIR = "E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/em1"
ARMS = {                               # micro: sequences per micro-batch (memory only; the step is MB sequences)
    "rope": dict(D=256, L=8,  H=8, swa=tuple(range(8)), rope=True, micro=16),
    "attn": dict(D=256, L=8,  H=8, swa=tuple(range(8)), micro=16),
    "a2":   dict(D=256, L=8,  H=8, swa=(1, 5), micro=16),
    "a1":   dict(D=256, L=8,  H=8, swa=(5,), micro=16),
    "a4":   dict(D=256, L=8,  H=8, swa=(1, 3, 5, 7), micro=16),
    "big1": dict(D=512, L=12, H=8, swa=(7,), micro=4),
}
ORDER = ("rope", "attn", "a2", "a1", "a4")   # big1 after them, only if the rule asks for it
SEQ, MB, MICRO = 512, 16, 16           # 8,192 tokens per step; MICRO: sequences per forward in the readings
GPU_FRACTION = 0.97                    # the allocator stops at the physical memory (no silent spill to the host)
STEPS = 3000                           # 24.6 M tokens per arm
SEED = 0
LR, WARMUP, WD, BETAS, CLIP = 3e-3, 200, 0.1, (0.9, 0.95), 1.0     # phase 2's peak, AdamW and clip (sc2_train)
DECAY_FROM, LR_FLOOR = 2700, 0.1       # WSD (Hu et al. 2024): stable to step 2,700, linear decay to 0.1 x in the last 10%
BIG_LRS, BIG_PILOT = (3e-3, 1.5e-3), 300   # big1's pilot: 300 steps at each, the lower mean loss of the last 50 wins
CURVE_EVERY, CURVE_N = 250, 256       # plus a curve at DECAY_FROM (the end of the stable phase)
CAP_H = dict(rope=0.6, attn=0.6, a2=3.5, a1=4.0, a4=2.5, big1=18.0)   # ~1.5 x the measured time (protocol section 3)
CKPT_MIN = 60
SRCS = ("sc_attn_mech.py", "sc_attn_mech_verdict.py", "sc_aff.py", "sc2_model.py", "sc2_train.py", "../phase55/phase55_ssm.py")
DIGIT_POS = (1, 3, 5, 7)               # answer tokens: '"' d ' ' d ' ' d ' ' d '"' '\n'


def build(arm, V, seed):
    c = ARMS[arm]; s0, act = dict(SM.S0), SM.ACTIVE
    SM.S0 = dict(s0, D=c["D"], L=c["L"], H=c["H"], swa_layer=-1); SM.ACTIVE = 4 * c["D"]
    try:
        torch.manual_seed(seed); m = SM.Student(V, M=0, quant=True)
        for i in c["swa"]:
            m.blocks[i].mix = (RoPESWA if c.get("rope") else SWABlock)(c["D"], c["H"])
    finally:
        SM.S0, SM.ACTIVE = s0, act
    kinds = [{"SWABlock": "attn", "RoPESWA": "rope"}.get(type(b.mix).__name__, "ssm") for b in m.blocks]
    return m, kinds


def lr_at(i, steps, peak=None):
    """WSD: linear warm-up, constant, linear decay to LR_FLOOR x over the steps from DECAY_FROM (an extension resumes
    from the checkpoint taken at DECAY_FROM, at the constant rate)."""
    peak = LR if peak is None else peak
    if i < WARMUP:
        return peak * (i + 1) / WARMUP
    if i < DECAY_FROM:
        return peak
    return peak * (1 - (1 - LR_FLOOR) * (i - DECAY_FROM + 1) / max(1, steps - DECAY_FROM))


def part_rule(rule, part):
    """Amendment 1. With a and b uniform, y = a x + b (mod 10) is uniform given any subset of (a, x, b) without both x
    and b; the smallest informative piece is the (x, b) interaction, and the add pilot (a = 1) did not learn it alone.
    The VOID run's answer loss sat at ln 10 for 3,000 steps. With b = 0, y = a x already depends on x alone (parity,
    0 and 5 fixed): the low-order term the gradient can grow first (Barak et al. 2022; Abbe et al. 2023)."""
    ab, pi = rule
    if part == "mul":
        ab = tuple((a, 0) for a, _ in ab)
    elif part == "add":
        ab = tuple((1, b) for _, b in ab)
    return ab, pi


def stream_new_rules(fam, test_pairs, seed, counts=None):
    """sc_aff.stream without the held-out rules: no rule of the test set appears in training, with any input. Each line
    is one of PARTS of a random rule (amendment 1)."""
    rules = {r for r, _ in test_pairs}; rng = random.Random(seed)
    while True:
        rule, x = A.random_rule(rng, fam), A.rand_digits(rng)
        part = PARTS[rng.randrange(len(PARTS))]; rule = part_rule(rule, part)
        if rule not in rules:
            if counts is not None:
                counts[part] = counts.get(part, 0) + 1
            yield A.line(rule, fam, x)


def mixed(gens, seed):
    rng = random.Random(seed)
    while True:
        yield next(gens[FAMS[rng.randrange(len(FAMS))]])


class Data:
    """Lines of the families in FAMS (amendment 1: aff only), packed back to back; never a held-out rule."""
    def __init__(s, data_dir, seed):
        s.d4 = S4.Data4(data_dir, seed=50); s.enc = s.d4.enc; s.V = s.d4.V
        s.tests = {f: A.test_set(f) for f in FAMS}
        s.seed = seed; s.reset(0)

    def reset(s, lines_done):
        s.parts = {}; s.rng = random.Random(s.seed)
        s.gens = {f: stream_new_rules(f, s.tests[f][0], s.seed + 1 + j, s.parts) for j, f in enumerate(FAMS)}
        s.buf = []; s.lines = 0; s.counts = {f: 0 for f in FAMS}
        while s.lines < lines_done:
            s._line()
        s.buf = []

    def _line(s):
        f = FAMS[s.rng.randrange(len(FAMS))]; s.counts[f] += 1; s.lines += 1
        return s.enc(next(s.gens[f]))

    def batch(s, n):
        rows = []
        for _ in range(n):
            while len(s.buf) < SEQ + 1:
                s.buf += s._line()
            rows.append(s.buf[:SEQ + 1]); s.buf = s.buf[SEQ + 1:]
        return torch.tensor(rows)


def eval_family(m, data, dev, f, n):
    """Exact match and per-digit accuracy (teacher-forced greedy) on the first n held-out pairs, the call at the end of a
    512-token row (past position 128: a full attention window); contexts of training-like lines of both families with
    a fixed seed. Control: another test rule's name in the call, scored against the true answer."""
    tests = data.tests[f][0][:n]; rng = random.Random(11)
    fg = mixed({g: stream_new_rules(g, data.tests[g][0], A.FILL_SEED + j) for j, g in enumerate(FAMS)}, A.FILL_SEED)
    items, wrong = [], []
    for rule, x in tests:
        ans = data.enc(A.p_answer(A.apply_rule(rule, x))); ctx = []
        while len(ctx) < SEQ + 1:
            ctx += data.enc(next(fg))
        items.append((ctx + data.enc(A.e_prefix(rule, f, x)), ans))
        other = rule
        while other == rule:
            other = tests[rng.randrange(len(tests))][0]
        wrong.append((ctx + data.enc(A.e_prefix(other, f, x)), ans))

    def score(its):
        exact, digit = [], []
        m.eval()
        with torch.no_grad():
            for i in range(0, len(its), MICRO):
                rows, spans = [], []
                for ctx, ans in its[i:i + MICRO]:
                    seq = (ctx + ans)[-(SEQ + 1):]; assert len(seq) == SEQ + 1
                    rows.append(seq); spans.append((SEQ + 1 - len(ans), len(ans)))
                xy = torch.tensor(rows, device=dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16):
                    lg, _ = m(xy[:, :-1])
                pr = lg.argmax(-1)
                for j, (a0, na) in enumerate(spans):
                    ok = (pr[j, a0 - 1:a0 - 1 + na] == xy[j, a0:a0 + na]).cpu().numpy()
                    exact.append(bool(ok.all())); digit.append([bool(ok[p]) for p in DIGIT_POS])
        m.train()
        return np.array(exact), np.array(digit)
    ex, dg = score(items); exw, dgw = score(wrong)
    return dict(acc=float(ex.mean()), n=len(ex), digit=[round(float(v), 4) for v in dg.mean(0)],
                ctl_wrong_name=float(exw.mean()), ctl_wrong_name_digit=[round(float(v), 4) for v in dgw.mean(0)])


def readings(m, data, dev, n):
    return {f: eval_family(m, data, dev, f, n) for f in FAMS}


def src_key():
    h = hashlib.sha256()
    for f in SRCS:
        h.update(T.sha256(os.path.join(HERE, f)).encode())
    return h.hexdigest()


def train_step(m, opt, xy, i, steps, micro, peak=None):
    for g in opt.param_groups:
        g["lr"] = lr_at(i, steps, peak)
    tot = 0.0; acc = xy.shape[0] // micro
    for c in range(acc):
        part = xy[c * micro:(c + 1) * micro]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(part[:, :-1])
        loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), part[:, 1:].reshape(-1))
        (loss / acc).backward(); tot += float(loss.detach()) / acc
    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP))
    opt.step(); opt.zero_grad(set_to_none=True)
    return tot, gn


def make_opt(m):
    return torch.optim.AdamW(m.parameters(), lr=LR, betas=BETAS, weight_decay=WD, fused=True)


def time_arms(data_dir, arms=ORDER):
    dev = torch.device("cuda"); torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    data = Data(data_dir, 777); out = {}
    for arm in arms:
        m, kinds = build(arm, data.V, 0); m = m.to(dev); opt = make_opt(m); torch.cuda.reset_peak_memory_stats()
        ts = []
        for i in range(8):
            xy = data.batch(MB).to(dev); torch.cuda.synchronize(); t0 = time.time()
            train_step(m, opt, xy, i, STEPS, ARMS[arm]["micro"]); torch.cuda.synchronize(); ts.append(time.time() - t0)
        t0 = time.time(); r = readings(m, data, dev, CURVE_N); tcur = time.time() - t0
        out[arm] = dict(kinds=kinds, params=sum(p.numel() for p in m.parameters()), step_s=float(np.median(ts[3:])),
                        peak_gb=torch.cuda.max_memory_allocated() / 1e9, curve_s=tcur)
        print("TIME", arm, json.dumps(out[arm]), flush=True)
        del m, opt; torch.cuda.empty_cache()
    return out


def selftest(data_dir):
    ok = []
    def check(name, v, info=""):
        ok.append(bool(v)); print(f"  {'ok  ' if v else 'FAIL'} {name:70s} {info}", flush=True)
    A.selftest(S4.Data4(data_dir, seed=50).enc)
    data = Data(data_dir, 5)
    for arm in ORDER + ("big1",):
        m, kinds = build(arm, data.V, 0)
        want = [("rope" if ARMS[arm].get("rope") else "attn") if i in ARMS[arm]["swa"] else "ssm" for i in range(ARMS[arm]["L"])]
        check(f"{arm}: mixers {''.join(k[0] for k in kinds)}", kinds == want)
        check(f"{arm}: width {ARMS[arm]['D']}, dense MLP hidden 4D", m.blocks[0].mlp.gate.out_features == 4 * ARMS[arm]["D"],
              f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f} M")
    held = {A.line(r, f, x) for f in FAMS for r, x in data.tests[f][0]}
    probe = Data(data_dir, 9); seen = 0
    for _ in range(40000):
        f = FAMS[probe.rng.randrange(len(FAMS))]; seen += next(probe.gens[f]) in held
    check("stream: no held-out line in 40,000 training lines", seen == 0, seen)
    data.batch(64)
    check("stream: aff only (amendment 1)", set(data.counts) == {"aff"} and data.counts["aff"] == data.lines, data.counts)
    data.reset(1234); b1 = data.batch(4); d2 = Data(data_dir, 5); d2.reset(1234)
    check("reset to a line count gives the same next batch", torch.equal(b1, d2.batch(4)))
    check("lr: WSD (warm-up, 3e-3 to step 2,700, linear to 0.1 x at the end)",
          abs(lr_at(WARMUP, STEPS) - LR) < 1e-12 and lr_at(DECAY_FROM - 1, STEPS) == LR and abs(lr_at(STEPS - 1, STEPS) - LR * LR_FLOOR) < 1e-12)
    import re
    rules = {f: {r for r, _ in data.tests[f][0]} for f in FAMS}
    names = {f: {A.e_name(r, f) for r in rules[f]} for f in FAMS}
    def hits(gen_of):
        n = 0; rng = random.Random(3)
        for _ in range(20000):
            f = FAMS[rng.randrange(len(FAMS))]
            n += re.search(r"(lin_[0-9_]+?(?:__perm_[0-9_]+?)?)\(", next(gen_of[f])).group(1) in names[f]
        return n
    probe = Data(data_dir, 9); old = {f: A.stream(f, data.tests[f][1], 9) for f in FAMS}
    h_new, h_old = hits(probe.gens), hits(old)
    check("stream: no held-out rule in 20,000 lines; sc_aff.stream (pairs only excluded) does show some", h_new == 0 and h_old > 0,
          f"new {h_new}, sc_aff.stream {h_old}")
    for f in A.FAMILIES:
        cnt = {}; g = stream_new_rules(f, A.test_set(f)[0], 21, cnt)
        for _ in range(6000):
            next(g)
        check(f"amendment 1, {f}: thirds within 4 SD (+-146 of 2,000)", all(abs(cnt.get(k, 0) - 2000) <= 146 for k in PARTS), cnt)
    rng = random.Random(5); keep = True
    for _ in range(2000):
        r = A.random_rule(rng, "affperm"); mu, ad = part_rule(r, "mul"), part_rule(r, "add")
        keep &= [a for a, _ in mu[0]] == [a for a, _ in r[0]] and all(b == 0 for _, b in mu[0]) and mu[1] == r[1]
        keep &= [b for _, b in ad[0]] == [b for _, b in r[0]] and all(a == 1 for a, _ in ad[0]) and ad[1] == r[1]
        keep &= part_rule(r, "full") == r
    check("amendment 1: mul keeps the a's and pi (b = 0), add keeps the b's and pi (a = 1), full is the rule", keep)
    rp = RoPESWA(64, 4); x = torch.randn(1, 40, 64)
    check("RoPE block runs and is causal (output at t independent of tokens after t)",
          torch.allclose(rp(x)[0, :20], rp(torch.cat([x[:, :20], torch.randn(1, 20, 64)], 1))[0, :20], atol=1e-6))
    print("SELFTEST (attention mechanism test)", "PASS" if all(ok) else "FAIL", f"({sum(ok)}/{len(ok)})")
    return all(ok)


def git_clean_pushed():
    def g(*a):
        return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = g("status", "--porcelain", "--", *SRCS)
    head = g("rev-parse", "HEAD"); up = g("rev-parse", "@{u}")
    return dirty == "" and head == up and head != "", head


def run_arm(arm, data_dir, resume, head, skey, peak=None, steps=STEPS, tag=None):
    """One arm (tag: its result folder; the big1 pilots use their own tags and fewer steps)."""
    tag = tag or arm; peak = LR if peak is None else peak
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    out = os.path.join(RES, tag); os.makedirs(out, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ck_path = os.path.join(CKPT_DIR, f"{tag}.pt"); log = os.path.join(out, "train.jsonl")
    data = Data(data_dir, 1000 + SEED); m, kinds = build(arm, data.V, SEED); m = m.to(dev); opt = make_opt(m)
    micro = ARMS[arm]["micro"]; start, wall0 = 0, 0.0
    if resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert ck["key"] == [tag, skey], "checkpoint from other sources"
        m.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start, wall0 = ck["step"], ck["wall"]
        data.reset(ck["lines"]); data.buf = ck["buf"]; torch.set_rng_state(ck["rng"])
        keep = [l for l in open(log) if json.loads(l).get("step", 0) <= start]          # drop records past the checkpoint
        open(log, "w").writelines(keep)
        print("RESUMED", tag, start, flush=True)
    else:
        open(log, "w").close()
        cfg = dict(arm=arm, tag=tag, core=ARMS[arm], mixers=kinds, params=sum(p.numel() for p in m.parameters()), seq=SEQ,
                   families=FAMS, tokens_per_step=SEQ * MB, micro=micro, steps=steps, tokens=steps * SEQ * MB, seed=SEED,
                   lr=dict(peak=peak, warmup=WARMUP, decay_from=DECAY_FROM, floor=LR_FLOOR, wd=WD, betas=BETAS, clip=CLIP),
                   cap_h=CAP_H[arm], amend=AMEND, parts=PARTS, git_head=head, src_key=skey, registered=REGISTERED)
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
        for k, v in cfg.items():
            print("CONFIG", k, "=", v, flush=True)
    t0 = time.time() - wall0 * 3600; last_ck = time.time(); capped = False; losses = []
    def logj(d):
        with open(log, "a") as fh:
            fh.write(json.dumps(d) + "\n")
    def save(path, i):
        torch.save(dict(key=[tag, skey], model=m.state_dict(), opt=opt.state_dict(), step=i, lines=data.lines,
                        buf=data.buf, rng=torch.get_rng_state(), wall=(time.time() - t0) / 3600), path)
    curves = steps == STEPS
    if start == 0 and curves:
        r = readings(m, data, dev, CURVE_N); logj(dict(kind="curve", step=0, **r))
    m.train(); steps_done = steps
    for i in range(start, steps):
        xy = data.batch(MB).to(dev); loss, gn = train_step(m, opt, xy, i, steps, micro, peak); losses.append(loss)
        if (i + 1) % 50 == 0:
            print(f"{tag} step {i + 1:5d}/{steps} loss {loss:.4f} gn {gn:.2f} lr {lr_at(i, steps, peak):.2e} wall {(time.time() - t0) / 3600:.2f} h", flush=True)
            logj(dict(kind="step", step=i + 1, loss=loss, gn=gn))
        if curves and ((i + 1) % CURVE_EVERY == 0 or i + 1 == DECAY_FROM):
            r = readings(m, data, dev, CURVE_N); logj(dict(kind="curve", step=i + 1, **r))
            print(f"{tag} curve {i + 1}: " + "  ".join(f"{f} {r[f]['acc']:.3f} {r[f]['digit']}" for f in FAMS), flush=True)
        if curves and i + 1 == DECAY_FROM:
            save(os.path.join(CKPT_DIR, f"{tag}_stable.pt"), i + 1)                   # an extension resumes here
        if time.time() - last_ck > CKPT_MIN * 60 or i + 1 == steps:
            save(ck_path, i + 1); last_ck = time.time()
        if (time.time() - t0) / 3600 > CAP_H[arm]:
            capped = True; steps_done = i + 1; break
    if not curves:                                                                    # a pilot: its loss only
        res = dict(arm=arm, tag=tag, peak=peak, steps=steps_done, loss_last50=float(np.mean(losses[-50:])), git_head=head)
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1); print("PILOT", json.dumps(res), flush=True)
        return res
    r = readings(m, data, dev, A.E_TEST)
    res = dict(arm=arm, tag=tag, peak=peak, steps=steps_done, capped=capped, wall_hours=(time.time() - t0) / 3600,
               git_head=head, src_key=skey, registered=REGISTERED, lines=data.counts, parts=dict(data.parts), **r)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    print("RESULT", json.dumps(res), flush=True)
    return res


def done(tag):
    p = os.path.join(RES, tag, "result.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--time", action="store_true")
    ap.add_argument("--run", action="store_true"); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--arms", default=",".join(ORDER))
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest(a.data_dir) else 1)
    if a.time:
        os.makedirs(RES, exist_ok=True)
        json.dump(dict(note="speed of each arm, PC in use: not a benchmark", seq=SEQ, arms=time_arms(a.data_dir, a.arms.split(","))),
                  open(os.path.join(RES, "time.json"), "w"), indent=1)
        return
    if a.run:
        ok, head = git_clean_pushed()
        if not (ok and REGISTERED):
            raise SystemExit(f"REFUSED: sources dirty or not pushed, or not registered (head {head})")
        skey = src_key()
        import sc_attn_mech_verdict as V
        for arm in ORDER:
            if not done(arm):
                run_arm(arm, a.data_dir, a.resume, head, skey)
            if arm == "rope":                                                         # the gate: stop if the control fails
                st, _ = V.arm_state(done("rope"), V.curves(os.path.join(RES, "rope")), "aff")
                if st != "executes":
                    print("STOP: the positive control does not execute aff (" + st + ")", flush=True); return
        if V.needs_big1():
            if not all(done(f"big1_lr{lr:g}") for lr in BIG_LRS):
                for lr in BIG_LRS:
                    if not done(f"big1_lr{lr:g}"):
                        run_arm("big1", a.data_dir, a.resume, head, skey, peak=lr, steps=BIG_PILOT, tag=f"big1_lr{lr:g}")
            best = min(BIG_LRS, key=lambda lr: done(f"big1_lr{lr:g}")["loss_last50"])
            print("BIG1 LR", best, flush=True)
            if not done("big1"):
                run_arm("big1", a.data_dir, a.resume, head, skey, peak=best)
        else:
            print("big1 not needed by the rule", flush=True)


if __name__ == "__main__":
    main()
