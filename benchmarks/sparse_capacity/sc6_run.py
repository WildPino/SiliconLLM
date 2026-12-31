#!/usr/bin/env python3
# Sparse Capacity, phase 6 (docs/research/SPARSE_CAPACITY/F6_PROTOCOL.md): the runner of the four arms at D384 L10 on
# the Comma stream, and the driver that rotates them. The verdict is computed by a separate script.
#
#   run        arm   model                                                 seed
#   none_s0    none  hybrid core, dense ternary MLP of the active width       0
#   e2k_s0     e2k   hybrid core, 2,048 experts per layer on the host        0
#   e2k_s1     e2k   the same                                                1 (initialization and data order)
#   e16k_s0    e16k  hybrid core, 16,384 experts per layer on the host       0
#   none_h_s0  none  none_s0's continuation from its 0.8 T checkpoint to the hours of e2k (a reading)
#
# Phase 6's recipe (F6_CORES: AdamW with the reference grouping, the fused scan, bf16 autocast, 16 x 512 tokens per
# step, clip 1), bank lever 2 and host levers 1-3; constant lr after 2,000 warmup steps, then (1 - sqrt) to zero over
# the last 20% (Hagele et al. 2024). The stream: K phone books (16,384, 65,536, 262,144 entries) 4%, P named books
# 1.2%, the explicit book 0.4%, Comma text 94.4% (sc6_data.py).
#
# The driver (rotation, T rule, pilots, timing, resume test) is sc6_drive.py, outside the hashed sources.
#
#   python benchmarks/sparse_capacity/sc6_run.py --selftest                 (no GPU: the schedule and the stream)
#   python benchmarks/sparse_capacity/sc6_run.py --run <run> --to <step>    (a child: one chunk of one run)
#   python benchmarks/sparse_capacity/sc6_run.py --test <dir> --test-arm <arm> --to <step>    (the resume test's child)
import argparse, hashlib, json, math, os, platform, random, shutil, subprocess, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import sc6_data as D6       # noqa: E402

REGISTERED = True                       # F6_PROTOCOL.md registered on 2026-12-31
D, L, H = 384, 10, 8
V = D6.V
SEQ, MB = 512, 16
TOK_STEP = SEQ * MB
ARMS = {"none": dict(E=2048, host=False, core="hybrid_dense"),
        "e2k": dict(E=2048, host=True, core="hybrid_fused"),
        "e16k": dict(E=16384, host=True, core="hybrid_fused")}
RUNS = {"none_s0": ("none", 0), "e2k_s0": ("e2k", 0), "e2k_s1": ("e2k", 1), "e16k_s0": ("e16k", 0), "none_h_s0": ("none", 0)}
MAIN = ("none_s0", "e2k_s0", "e2k_s1", "e16k_s0")
CONT = "none_h_s0"
S_K, S_P, S_E = 0.04, 0.012, 0.004
K_SIZES = (16384, 65536, 262144)
K_UNSEEN = 2048
K_EVAL, K_CURVE = 4096, 512
P_BOOKS = (64, 512)
WARMUP = 2000
PILOT_STEPS, PILOT_WARMUP = 12288, 2000                  # the arms' warmup (second review, item 8)
PILOT_VAL_OFF = 20_000_000                                # the pilots' BPB: 2 M val tokens from here, not the arms' first 2 M
TEST_SCHED = (3e-3, 10, 40, 100)       # the resume test: warmup 10, cooldown from 40, end 100 (the load at 50 is inside it)
CURVE_EVERY = 12288
TIME_EVERY = 50
CKPT_S = 2 * 3600
SPIKE, SPIKE_FROM, EFF_MIN, EFF_TOK = (500, 0.10), 2000, 0.5, 1 << 18
EXIT = {0: "ok", 2: "nonfinite", 3: "spike", 4: "dead_bank"}
RESULTS = os.path.join(ROOT, "results", "sparse_capacity", "f6")
CKPT_ROOT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6/run"
TOK_DIR = "C:/SiliconLLM_f6"           # train.u16 on the SSD: the windows are drawn at random places
PLAN = os.path.join(RESULTS, "plan.json")
TRITON = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"
SRC = ("sc2_model.py", "sc2_train.py", "sc2_probes.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py",
       "sc_proc.py", "sc_rt_train.py", "sc_trace.py", os.path.join("csrc", "adamw_tern.c"), "sc6_cores.py",
       "sc6_scan_triton.py", "sc6_bank_kernel.py", "sc6_data.py", "sc6_run.py", os.path.join("..", "phase55", "phase55_ssm.py"))


def src_digest():
    h = hashlib.sha256()
    for f in SRC:
        h.update(f.encode()); h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------------ data
def make_kbooks(seed=12345):
    """sc2_probes.make_books with phase 6's sizes: disjoint books {name: number}, 5 lowercase letters and 8 digits,
    all unique; then K_UNSEEN names in no book (the floor)."""
    import string
    rng = random.Random(seed); names, nums, books = set(), set(), []
    for size in K_SIZES:
        b = {}
        while len(b) < size:
            nm = "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
            nu = rng.randrange(10_000_000, 100_000_000)
            if nm in names or nu in nums:
                continue
            names.add(nm); nums.add(nu); b[nm] = nu
        books.append(b)
    unseen = []
    while len(unseen) < K_UNSEEN:
        nm = "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
        if nm not in names:
            names.add(nm); unseen.append((nm, rng.randrange(10_000_000, 100_000_000)))
    return books, unseen


class Data6:
    """The phase 6 stream. Rows of SEQ + 1 tokens: K lines (any of the three books, then any entry), P named lines
    (books 64 and 512), explicit lines, or a window of the Comma training split at a random place. The attribute names
    are those the readings of sc_rt_train and sc2_train expect (k_tok, pbooks, ptest, punseen, etest, pfill, efill)."""
    def __init__(s, seed, data_dir=None, tok_dir=None):
        import sc2_probes as PR, sc_proc as PP
        data_dir, tok_dir = data_dir or D6.OUT, tok_dir or TOK_DIR
        s.t6 = D6.Tok6(data_dir); s.V = V
        s.meta = json.load(open(os.path.join(data_dir, "meta.json")))
        tr = os.path.join(tok_dir, "train.u16")
        if os.path.getsize(tr) != 2 * s.meta["splits"]["train"]["tokens"]:
            sys.exit(f"ERROR: {tr} does not match meta.json")
        s.ids = np.memmap(tr, dtype=np.uint16, mode="r"); s.ntr = len(s.ids)
        s.val = np.fromfile(os.path.join(data_dir, "val.u16"), dtype=np.uint16, count=2_000_000 + 1).astype(np.int64)
        s.val_pilot = np.fromfile(os.path.join(data_dir, "val.u16"), dtype=np.uint16, count=2_000_000 + 1,
                                  offset=2 * PILOT_VAL_OFF).astype(np.int64)
        s.el = np.array(s.t6.exp_len, dtype=np.int64)
        import sc2_train as T
        s.ts_sha = T.sha256(tr, limit=1 << 28)                                       # first 256 MiB: identity, cheap
        s.books, s.kunseen = make_kbooks()
        enc_b = lambda xs: [a.tolist() for a in s.t6.encode_batch(xs)]
        s.k_tok = []
        for b in s.books:
            nm = list(b)
            s.k_tok.append(list(zip(enc_b([PR.k_prefix(n) for n in nm]), enc_b([PR.k_answer(b[n]) for n in nm]))))
        s.ku_tok = list(zip(enc_b([PR.k_prefix(n) for n, _ in s.kunseen]), enc_b([PR.k_answer(v) for _, v in s.kunseen])))
        knames = {n for b in s.books for n in b} | {n for n, _ in s.kunseen}
        books, s.punseen, s.ptest = PP.make_pbooks(forbidden=knames)
        s.pbooks = books
        s.etest, ekeys = PP.e_test_set()
        s.pgen = PP.p_train_stream(books[:len(P_BOOKS)], s.ptest, 6000 + seed)
        s.egen = PP.e_train_stream(ekeys, 6500 + seed)
        s._ekeys, s._PP = ekeys, PP
        s.reset_fill()
        s.rng = random.Random(8000 + seed); s.krng = random.Random(5000 + seed); s.nrng = np.random.default_rng(5000 + seed)
        s.counts = dict(c=0, k=0, p=0, e=0); s.pn = s.en = 0

    def enc(s, text):
        return s.t6.encode(text.encode())

    def reset_fill(s):
        PP = s._PP
        s.pfill = PP.p_train_stream(s.pbooks[:len(P_BOOKS)], s.ptest, 99); s.efill = PP.e_train_stream(s._ekeys, 99)

    def _lines(s, gen, attr):
        out = []
        while len(out) < SEQ + 1:
            out += s.enc(next(gen)); setattr(s, attr, getattr(s, attr) + 1)
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def k_seq(s):
        out = []
        while len(out) < SEQ + 1:
            b = s.k_tok[s.krng.randrange(len(s.k_tok))]
            pre, ans = b[s.krng.randrange(len(b))]
            out += pre + ans
        off = s.krng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def text_seq(s):
        p = int(s.nrng.integers(0, s.ntr - SEQ - 1))
        return np.asarray(s.ids[p:p + SEQ + 1], dtype=np.int64)

    def rows(s, n):
        out = []
        for _ in range(n):
            u = s.rng.random()
            if u < S_K: out.append(s.k_seq()); s.counts["k"] += 1
            elif u < S_K + S_P: out.append(s._lines(s.pgen, "pn")); s.counts["p"] += 1
            elif u < S_K + S_P + S_E: out.append(s._lines(s.egen, "en")); s.counts["e"] += 1
            else: out.append(s.text_seq()); s.counts["c"] += 1
        return np.stack(out)

    def batch(s, n):
        import torch
        return torch.from_numpy(s.rows(n))

    def state(s):
        return dict(rng=s.rng.getstate(), krng=s.krng.getstate(), nrng=s.nrng.bit_generator.state, pn=s.pn, en=s.en,
                    counts=dict(s.counts))

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.krng.setstate(st["krng"]); s.nrng.bit_generator.state = st["nrng"]
        for _ in range(st["pn"]): next(s.pgen)
        for _ in range(st["en"]): next(s.egen)
        s.pn, s.en, s.counts = st["pn"], st["en"], dict(st["counts"])


def k_split_bad(data, n=2000):
    """K lines: prefix | answer tokenizes as the whole line (the first n entries of each book and the unseen names)."""
    bad = 0
    for b, toks in zip(data.books + [dict(data.kunseen)], data.k_tok + [data.ku_tok]):
        for (nm, num), (pre, ans) in list(zip(b.items(), toks))[:n]:
            bad += data.enc(f'tel["{nm}"] = {num}\n') != pre + ans
    return bad


# ------------------------------------------------------------------------------------------------------- schedule
def lr_fn(sch):
    """sch = (lr, warmup, cool_from, end): linear warmup, constant, then lr x (1 - sqrt((i - c0) / (end - c0)))
    (Hagele et al. 2024, section 3.1); cool_from None: constant after the warmup (T not fixed yet)."""
    lr, wu, c0, end = sch
    def f(i, steps=None):
        if i < wu:
            return lr * (i + 1) / wu
        if c0 is None or i < c0:
            return lr
        return lr * (1.0 - math.sqrt(min(1.0, (i - c0) / (end - c0))))
    return f


def cool_from(T_steps):
    return T_steps - T_steps // 5


def sched_for(run, plan):
    if run == "pilot":
        return (plan["pilot_lr"], PILOT_WARMUP, cool_from(PILOT_STEPS), PILOT_STEPS)
    if run == "test":
        return TEST_SCHED
    end = plan.get("T_h_steps") if run == CONT else plan.get("T_steps")
    return (plan["lr"], WARMUP, cool_from(end) if end else None, end)


# ------------------------------------------------------------------------------------------------------------ model
def torch_setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return torch.device("cuda")


class TimedEvent(threading.Event):
    """hw.ready with the time the forward waited for a layer's codes (the exposed part of the pipelined update)."""
    def __init__(s):
        super().__init__(); s.waited = 0.0; s.set()

    def wait(s, timeout=None):
        if s.is_set():
            return True
        t0 = time.perf_counter(); r = super().wait(timeout); s.waited += time.perf_counter() - t0
        return r


def build6(arm, seed, dev, lr):
    """sc4_train.build_arm at D384 L10 (sc6_time.build), then phase 6's recipe (sc6_cores.apply_core: the fused scan,
    the reference grouping) and, for the banks on the host, bank lever 2 (F6_BANK_KERNEL)."""
    import sc2_model as SM, sc4_train as S4, sc6_cores as C6
    SM.S0.update(D=D, L=L, H=H); SM.ACTIVE = 4 * D
    m, _, hws = S4.build_arm(dict(E=arm["E"], host=arm["host"], mb=MB), V, seed, dev)
    opt, kinds = C6.apply_core(m, hws, arm["core"], seed, dev, lr)
    if arm["host"]:
        m.bank_out_of_ckpt = True
        for b in m.blocks:
            b.mlp.rebuild_weights = False; b.mlp.bank_kernel = True
    for hw in hws:
        hw.ready = TimedEvent()
    m.wait_s = 0.0
    orig = m.updater.wait
    def timed_wait():
        t0 = time.perf_counter(); orig(); m.wait_s += time.perf_counter() - t0
    m.updater.wait = timed_wait
    return m, opt, hws, kinds


def param_counts(m, arm):
    import sc4_model as M4
    if arm["core"] == "hybrid_dense":
        n = sum(p.numel() for p in m.parameters()); return dict(total=n, active=n)
    return M4.counts(m)


class Monitor:
    """CPU (system, this process, the others, in cores), free RAM and GPU busy share, sampled every 2 s and averaged
    over each logging window."""
    def __init__(s, every=2.0):
        import psutil
        s.ps = psutil; s.proc = psutil.Process(); s.lock = threading.Lock(); s.reset()
        try:
            import pynvml as N
            N.nvmlInit(); s.nv, s.h = N, N.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            s.nv = None
        psutil.cpu_percent(None); s.proc.cpu_percent(None)
        threading.Thread(target=s._loop, args=(every,), daemon=True).start()

    def reset(s):
        with s.lock:
            s.acc = dict(n=0, sys=0.0, own=0.0, gpu=0.0, ram=0.0)

    def _loop(s, every):
        ncpu = s.ps.cpu_count()
        while True:
            time.sleep(every)
            try:
                sysc = s.ps.cpu_percent(None) * ncpu / 100; own = s.proc.cpu_percent(None) / 100
                gpu = float(s.nv.nvmlDeviceGetUtilizationRates(s.h).gpu) if s.nv else float("nan")
                ram = s.ps.virtual_memory().available / 2**30
            except Exception:
                continue
            with s.lock:
                a = s.acc; a["n"] += 1; a["sys"] += sysc; a["own"] += own; a["gpu"] += gpu; a["ram"] += ram

    def read(s):
        with s.lock:
            a = s.acc; n = max(1, a["n"])
            out = dict(samples=a["n"], cpu_sys=a["sys"] / n, cpu_own=a["own"] / n, cpu_other=max(0.0, (a["sys"] - a["own"]) / n),
                       gpu_busy=a["gpu"] / n / 100, ram_free_gb=a["ram"] / n)
        s.reset()
        return out


# --------------------------------------------------------------------------------------------------------- readings
def eval_k6(m, data, dev, n):
    """K per book: exact match of the 8 digits and the newline after a context of K lines (sc2_train.k_items), on n
    entries drawn per book; the floor: the same on the unseen names, whose numbers no book holds. ok strings per item
    for the paired SE of the verdict."""
    import sc2_train as T, sc2_probes as PR
    rng = random.Random(4242); res = {}
    for bi, size in enumerate(K_SIZES):
        entries = random.Random(bi).sample(range(size), min(n, size))
        ok = T.score_items(m, T.k_items(data, rng, bi, entries), dev, MB)
        res[str(size)] = dict(acc=float(np.mean(ok)), n=len(ok), ok="".join("1" if x else "0" for x in ok))
    items = [(T.k_context(data, rng, SEQ + 1) + pre, ans) for pre, ans in data.ku_tok[:n]]
    ok = T.score_items(m, items, dev, MB)
    res["unseen"] = dict(acc=float(np.mean(ok)), n=len(ok), ok="".join("1" if x else "0" for x in ok))
    return res


def readings6(m, data, dev, final):
    import sc4_train as S4, sc_rt_train as RT, sc2_train as T, sc_proc as PP
    if not final:
        out = S4.readings(m, data, dev, False, MB); out["k"] = eval_k6(m, data, dev, K_CURVE)
        for v in out["k"].values():
            v.pop("ok")
        return out
    data.reset_fill()
    out = dict(p=RT.eval_p(m, data, dev, MB, (64, 512, 0)), e=RT.eval_e(m, data, dev, MB, None), k=eval_k6(m, data, dev, K_EVAL))
    items = []
    for nm, rule in list(data.punseen.items()):
        for x in sorted(data.ptest[nm]):
            items.append((RT.fill(data, data.pfill, SEQ + 1) + data.enc(PP.p_prefix(nm, x)), data.enc(PP.p_answer(PP.apply_rule(rule, x)))))
    out["p"]["unseen"] = float(np.mean(T.score_items(m, items, dev, MB)))
    return out


def top1_common(val):
    """The top-1 of always answering the commonest target token of the held-out stream (the top-1 control)."""
    y = val[1:]
    return float(np.bincount(y, minlength=V).max() / len(y))


def digest(m, opt, hws):
    h = hashlib.sha256()
    for n, p in sorted(m.named_parameters()):
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy())
        st = opt.state.get(p, {})
        for k in sorted(st):
            if hasattr(st[k], "detach"):
                h.update(k.encode()); h.update(st[k].detach().cpu().contiguous().reshape(-1).numpy())
    for hw in hws:
        for d in (hw.p, hw.m, hw.v, hw.codes_h, hw.scale_h):
            for k in sorted(d):
                h.update(d[k].contiguous().numpy())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ child
def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def emit(fh, rec):
    fh.write(json.dumps(rec, default=float) + "\n"); fh.flush()


def child(a):
    import torch
    import sc4_train as S4, sc4_host as H4, sc4_adamw as KA, sc_proc as PP, sc2_train as T
    dev = torch_setup()
    test = a.test is not None
    run = "test" if test else a.run
    arm_name, seed = (a.test_arm, 0) if test else ("none", 0) if run == "pilot" else RUNS[run]
    arm = ARMS[arm_name]
    plan = json.load(open(PLAN)) if not test else {}
    if run == "pilot":
        plan = dict(plan, pilot_lr=a.lr)
    sch = sched_for(run, plan)
    end = sch[3]
    if end is not None and a.to > end:
        sys.exit(f"REFUSED: --to {a.to} is beyond the end of {run} ({end})")
    tag = f"pilot_lr{a.lr:g}" if run == "pilot" else run
    run_dir = a.test if test else os.path.join(RESULTS, tag)
    ckpt_dir = a.test if test else os.path.join(CKPT_ROOT, tag)
    os.makedirs(run_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    last, prev = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "prev.pt")
    if not test and os.path.exists(os.path.join(run_dir, "result.json")):
        sys.exit(f"REFUSED: {tag} is finished (result.json exists)")
    head, upstream = git("rev-parse", "HEAD"), git("rev-parse", "@{u}")
    dirty = git("status", "--porcelain", "--", *[os.path.normpath(os.path.join("benchmarks", "sparse_capacity", f)) for f in SRC])
    sd = src_digest()
    data = Data6(seed)
    m, opt, hws, kinds = build6(arm, seed, dev, sch[0])
    LR = lr_fn(sch); S4.lr_at = lambda i, steps: LR(i)
    key = [arm_name, seed, sd] + (["pilot", a.lr] if run == "pilot" else [] if test else ["lr", plan["lr"]])
    cnt = param_counts(m, arm)
    cfg = dict(mode="TEST (not a measurement)" if test else "RUN", run=run, arm=arm_name, seed=seed, git_head=head,
               pushed=head == upstream, dirty_files=dirty.splitlines(), src_digest=sd, registered=REGISTERED,
               python=sys.version.split()[0], torch=torch.__version__, gpu=torch.cuda.get_device_name(0), cpu=platform.processor(),
               shape=dict(D=D, L=L, H=H, active_hidden=4 * D), mixers=kinds, core=arm["core"], E=arm["E"], bank_on_host=arm["host"],
               bank_lever=2 if arm["host"] else None, params=cnt, V=V, seq=SEQ, tokens_per_step=TOK_STEP, micro_batch=MB,
               schedule=dict(lr=sch[0], warmup=sch[1], cool_from=sch[2], end=sch[3], form="constant, then 1 - sqrt to zero"),
               to=a.to, opt_groups=[dict(n=len(g["params"]), weight_decay=g["weight_decay"]) for g in opt.param_groups],
               betas=T.BETAS, wd=T.WD, eps=KA.EPS, clip=T.CLIP, shares=dict(k=S_K, p=S_P, e=S_E), k_books=K_SIZES,
               p_books=P_BOOKS, data_dir=D6.OUT, tok_dir=TOK_DIR, tokenizer_sha256=data.meta["tokenizer_sha256"],
               train_tokens=data.ntr, threads=hws[0].nthreads if hws else None,
               host_levers=dict(zero_skip=H4.ZERO_SKIP, copy_stream=H4.COPY_STREAM) if hws else None,
               restart=a.restart, skip_to=a.skip_to)
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if not test:
        if dirty: refuse.append("uncommitted changes in the hashed sources")
        if head != upstream: refuse.append("HEAD is not pushed")
        if not REGISTERED: refuse.append("the protocol is not registered")
    if "3060" not in cfg["gpu"]: refuse.append("not the RTX 3060")
    if PP.check_tokens(data.enc): refuse.append("P digits are not one token each with this tokenizer")
    if k_split_bad(data, 200): refuse.append("K lines split differently apart and together")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1, default=str)
    start, prev_sec, blocks, blk = 0, 0.0, [], []
    torch.manual_seed(9000 + seed)
    src = os.path.join(ckpt_dir, f"{a.restart}.pt") if a.restart else last if os.path.exists(last) else prev if os.path.exists(prev) else None
    if src is None and run == CONT:
        src = os.path.join(CKPT_ROOT, "none_s0", "branch.pt")
    if src is not None:
        ck = S4.load_ckpt(src, m, opt, hws, data, dev)
        if ck["cfg_key"] != key:
            sys.exit(f"REFUSED: checkpoint {src} is {ck['cfg_key']}, this run is {key}")
        if a.plant_no_data_restore:                                          # the resume test's planted fault
            data.__init__(seed)
        start, prev_sec = ck["step"], ck["train_sec"]
        blocks, blk = list(ck["extra"].get("blocks", [])), list(ck["extra"].get("blk", []))
        print(f"RESUMED from {os.path.basename(src)} at step {start}")
        if a.restart == "prev" and os.path.exists(last):                     # the aborted trajectory's checkpoint goes
            os.remove(last)
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    emit(log, dict(kind="start", step=start, to=a.to, time=time.time(), resumed=src is not None, src=src and os.path.basename(src),
                   git_head=head, pid=os.getpid()))
    if a.skip_to:                                                            # spike restart: the batches since are skipped
        assert a.skip_to > start, (a.skip_to, start)
        for _ in range(a.skip_to - start):
            data.rows(MB)
        emit(log, dict(kind="skip", from_step=start, batches=a.skip_to - start))
    curve_val = data.val[:T.VAL_CURVE_TOK + 1]
    if start == 0 and run in RUNS:
        emit(log, dict(kind="curve", step=0, **T.eval_stream(m, curve_val, data.el, dev, MB), **readings6(m, data, dev, False)))
        m.train()
    mon = Monitor()
    t0 = time.time(); t_ck = time.time(); train_sec = lambda: prev_sec + (time.time() - t0)
    t_win, i_win, eval_win = time.time(), start, 0.0
    torch.cuda.reset_peak_memory_stats()
    m.train()
    losses, gns = [], []
    def save(i):
        if os.path.exists(last):
            os.replace(last, prev)
        S4.save_ckpt(last, m, opt, hws, i, data, key, train_sec(), dict(blocks=blocks, blk=blk))
    for i in range(start, a.to):
        xy = data.batch(MB).to(dev, non_blocking=True)
        timed = (i % TIME_EVERY == 0)
        tot, gn, tm = S4.train_step(m, opt, hws, xy, V, i, end or 0, timed, mb=MB)
        if test:
            losses.append(tot); gns.append(gn)
        if not (math.isfinite(tot) and math.isfinite(gn)):
            emit(log, dict(kind="stop", why="nonfinite", step=i, loss=tot, gnorm=gn)); print(f"STOP: non-finite at step {i}"); sys.exit(2)
        blk.append(tot)
        if len(blk) == SPIKE[0]:
            bm = float(np.mean(blk)); blk = []
            if i + 1 > SPIKE_FROM + SPIKE[0] and blocks and bm > min(blocks) + SPIKE[1]:
                emit(log, dict(kind="stop", why="spike", step=i, block_start=i + 1 - SPIKE[0], block_mean=bm, best=min(blocks)))
                print(f"STOP: loss spike at step {i} ({bm:.4f} against the best block {min(blocks):.4f})"); sys.exit(3)
            blocks.append(bm)
        if timed:
            now = time.time()
            win = dict(steps=i - i_win, sec=now - t_win - eval_win) if i > i_win else None
            if win:
                win["s_per_step"] = win["sec"] / win["steps"]
            waits = dict(ready=sum(hw.ready.waited for hw in hws), update=m.wait_s)
            for hw in hws:
                hw.ready.waited = 0.0
            m.wait_s = 0.0
            t_win, i_win, eval_win = now, i, 0.0
            emit(log, dict(kind="step", step=i, time=now, loss=tot, gnorm=gn, lr=LR(i), times=tm, host=dict(m.updater.last),
                           window=win, waits=waits, mon=mon.read(), counts=dict(data.counts),
                           peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:7d} loss {tot:.4f} gn {gn:.2f} lr {LR(i):.2e}" + (f" s/step {win['s_per_step']:.3f}" if win else ""), flush=True)
        if run in RUNS and (i + 1) % CURVE_EVERY == 0:
            te = time.time()
            us = dict(eff_min=1.0, eff_by_layer=None, used_min=1.0) if not arm["host"] else T.expert_usage(m, data.val, dev, MB, EFF_TOK)
            emit(log, dict(kind="curve", step=i + 1, **T.eval_stream(m, curve_val, data.el, dev, MB), eff_min=us["eff_min"],
                           eff_by_layer=us["eff_by_layer"], used_min=us["used_min"], **readings6(m, data, dev, False)))
            m.train(); eval_win += time.time() - te
            if arm["host"] and i + 1 >= SPIKE_FROM and us["eff_min"] < EFF_MIN:
                emit(log, dict(kind="stop", why="dead_bank", step=i + 1, eff_min=us["eff_min"]))
                print(f"STOP (VOID): eff_min {us['eff_min']:.3f} < {EFF_MIN} at step {i + 1}"); sys.exit(4)
        if run != "pilot" and time.time() - t_ck > CKPT_S and i + 1 < a.to:
            te = time.time(); save(i + 1); t_ck = time.time(); eval_win += t_ck - te
            emit(log, dict(kind="ckpt", step=i + 1, save_s=t_ck - te))
    m.updater.wait()
    if run != "pilot":
        te = time.time(); save(a.to)
        emit(log, dict(kind="ckpt", step=a.to, save_s=time.time() - te))
        if run == "none_s0" and sch[2] is not None and a.to == sch[2]:          # the continuation's branch
            shutil.copyfile(last, os.path.join(ckpt_dir, "branch.pt")); emit(log, dict(kind="branch", step=a.to))
    emit(log, dict(kind="chunk_done", step=a.to, time=time.time(), train_sec=train_sec(), counts=dict(data.counts)))
    if test:
        json.dump(dict(arm=arm_name, start=start, to=a.to, losses_hex=[x.hex() for x in losses], gn_hex=[x.hex() for x in gns],
                       digest=digest(m, opt, hws), planted=a.plant_no_data_restore),
                  open(os.path.join(run_dir, f"test_{start}_{a.to}.json"), "w"), indent=1)
        return
    if end is not None and a.to == end:                                      # the final readings
        res = dict(run=run, arm=arm_name, seed=seed, lr=sch[0], steps=end, tokens=end * TOK_STEP, train_hours=train_sec() / 3600,
                   counts=dict(data.counts), git_head=head, src_digest=sd, registered=REGISTERED, params=cnt)
        if run == "pilot":
            res["val"] = T.eval_stream(m, data.val_pilot, data.el, dev, MB); res["val_slice"] = [PILOT_VAL_OFF, PILOT_VAL_OFF + 2_000_000]
        else:
            res["val"] = T.eval_stream(m, data.val, data.el, dev, MB, temps=T.TEMPS)
            res["top1_common"] = top1_common(data.val)
            res["usage"] = S4.usage(m, data.val, dev, MB) if arm["host"] else None
            res.update(readings6(m, data, dev, True))
            shutil.copyfile(last, os.path.join(ckpt_dir, "final.pt"))
        json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1, default=float)
        emit(log, dict(kind="done", time=time.time()))
        print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("k",)}, default=float)[:4000])
    print(f"CHUNK DONE {run} {start} -> {a.to}")


def time_arm(arm_name, path):
    """Idle-PC timing of one arm's step in a run (pipelined): 10 warm steps, then 100 timed, on the real stream."""
    import torch, psutil
    import sc4_train as S4
    dev = torch_setup()
    data = Data6(0)
    m, opt, hws, kinds = build6(ARMS[arm_name], 0, dev, 1.5e-3)
    LR = lr_fn((1.5e-3, 10, None, None)); S4.lr_at = lambda i, steps: LR(i)
    m.train(); xs = [data.batch(MB) for _ in range(110)]
    for i in range(110):
        if i == 10:
            m.updater.wait(); torch.cuda.synchronize(); t0 = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
        S4.train_step(m, opt, hws, xs[i].to(dev, non_blocking=True), V, i, 0, False, mb=MB)
    m.updater.wait(); torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 100
    out = dict(arm=arm_name, s_per_step=dt, h_per_G_tokens=dt / TOK_STEP * 1e9 / 3600, params=param_counts(m, ARMS[arm_name]),
               gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, rss_gb=psutil.Process().memory_info().rss / 1e9,
               mixers=kinds, threads=hws[0].nthreads if hws else None)
    json.dump(out, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------------- selftest
def selftest():
    res = []
    def check(name, ok, detail=""):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    f = lr_fn((1.0, 10, 80, 100))
    check("schedule: warmup, constant, 1 - sqrt to zero", abs(f(0) - 0.1) < 1e-12 and f(10) == 1.0 and f(79) == 1.0
          and abs(f(84) - (1 - math.sqrt(0.2))) < 1e-12 and f(100) == 0.0)
    check("schedule: constant while T is not fixed", lr_fn((1.0, 10, None, None))(10 ** 6) == 1.0)
    if os.path.exists(os.path.join(D6.OUT, "meta.json")) and os.path.exists(os.path.join(TOK_DIR, "train.u16")):
        import sc_proc as PP
        a, b = Data6(0), Data6(0)
        x = [a.rows(16) for _ in range(40)]
        check("data: two streams of one seed are the same", all((u == b.rows(16)).all() for u in x))
        c = Data6(0)
        for _ in range(30):
            c.rows(16)
        st = c.state(); dd = Data6(0); dd.restore(st)
        check("data: a restored stream continues the same", all((c.rows(16) == dd.rows(16)).all() for _ in range(10)))
        e = Data6(1)
        check("data: seed 1 is another stream", not (e.rows(16) == Data6(0).rows(16)).all())
        n = 20000; w = Data6(0); w.rows(n); cnt = w.counts
        ok = all(abs(cnt[k] / n - p) < 4 * math.sqrt(p * (1 - p) / n) for k, p in (("k", S_K), ("p", S_P), ("e", S_E)))
        check("data: the shares of K, P and explicit rows", ok, cnt)
        check("data: K lines split the same apart and together", k_split_bad(a) == 0)
        check("data: P digits one token each", PP.check_tokens(a.enc) == 0)
        check("data: the K books are disjoint and of the planned sizes", [len(bk) for bk in a.books] == list(K_SIZES)
              and len({n for bk in a.books for n in bk}) == sum(K_SIZES))
    else:
        print("(data checks skipped: the encoded data is not there yet)")
    print("SELFTEST (phase 6 runner)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--time-arm", nargs=2)
    g.add_argument("--run", choices=list(RUNS) + ["pilot"]); g.add_argument("--test")
    ap.add_argument("--to", type=int); ap.add_argument("--lr", type=float)
    ap.add_argument("--restart", choices=("last", "prev")); ap.add_argument("--skip-to", type=int)
    ap.add_argument("--test-arm", choices=list(ARMS)); ap.add_argument("--plant-no-data-restore", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.time_arm:
        return time_arm(*a.time_arm)
    if a.to is None or (a.run == "pilot") != (a.lr is not None) or (a.test is not None) != (a.test_arm is not None):
        sys.exit("REFUSED: a child needs --to; --lr goes with the pilot only; --test with --test-arm")
    return child(a)


if __name__ == "__main__":
    main()
