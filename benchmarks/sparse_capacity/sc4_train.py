#!/usr/bin/env python3
# Sparse Capacity, phase 4 (D-M): a bank beyond the VRAM, and two banks inside it with the same router and the same
# tokens. Protocol: docs/research/SPARSE_CAPACITY/F4_BEYOND_VRAM_PROTOCOL.md. The verdict is computed by sc4_verdict.py.
#
#   arm  E per layer  bank (8 layers)  where the masters and AdamW live
#   e2k      2,048       101 M         GPU (phase 2's path: fused AdamW on the GPU)
#   e8k      8,192       403 M         GPU
#   e32k    32,768     1,611 M         host RAM, 19.3 GB with the AdamW state (+6.4 GB pinned gradient); the GPU holds
#                                       the ternary codes and scales (0.43 bytes per weight), sent once per step
# Same core (rung-1 S0, phase 2), same product-key router, same expert maths (sc4_model), same recipe (phase 2's AdamW,
# lr 3e-3, 200 warmup, cosine to 10%, clip 1), same data stream and batches per seed. Readings in the stream: K
# (phase 2's book), P named (64, 512) and the explicit book (sc_proc), with digits separated by spaces.
#
#   python benchmarks/sparse_capacity/sc4_train.py --selftest
#   python benchmarks/sparse_capacity/sc4_train.py --dry --arm <arm> --data-dir <m0>      (real shapes; not a measurement)
#   python benchmarks/sparse_capacity/sc4_train.py --equiv --data-dir <m0>               (host path = GPU path, one step)
#   python benchmarks/sparse_capacity/sc4_train.py --run --arm <arm> --data-dir <m0> [--resume]   (after registration)
import argparse, json, math, os, platform, random, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_model as SM      # noqa: E402
import sc2_train as T       # noqa: E402
import sc4_model as M4      # noqa: E402
import sc4_host as H4       # noqa: E402
import sc4_adamw as KA      # noqa: E402
import sc_proc as PP        # noqa: E402
import sc_rt_train as RT    # noqa: E402
import sc6_cores as C6      # noqa: E402  (phase 6 core choice: --core; the hybrid is phase 4 unchanged)
import sc6_engram as EG     # noqa: E402  (F6_ENGRAM_PROTOCOL: the Engram-style tables)

ROOT = T.ROOT
CKPT_ROOT = "E:/SiliconLLM_Artifacts/sparse_capacity/f4"
REGISTERED = True            # set to True only in the commit that registers the protocol
ARMS = {"e2k": dict(E=2048, host=False, mb=16), "e8k": dict(E=8192, host=False, mb=8), "e32k": dict(E=32768, host=True, mb=16),
        # the equivalence arm (gate G0): e32k's host path at e2k's size, the first STOP_EQ steps of e2k's schedule
        "e2k-h": dict(E=2048, host=True, mb=16, stop=4000)}
SPIKE = (500, 0.10)          # stop rule: mean loss of a 500-step block above the best earlier block mean + 0.10
SPIKE_FROM = 2000
EFF_MIN = 0.5                # stop rule (VOID): exp(entropy of the expert load) / E of some layer below this, at a curve
EFF_TOK = 1 << 18            #   point from SPIKE_FROM on, over this many validation tokens
PACE_REF = {"m1": dict(phase2_m1=True, host=False, mb=16)}   # the pace cell's reference: phase 2's m1 (dense, E = 128)
TOKENS = 240_000_000          # per arm (protocol section 3)
SEQ, MB = T.SEQ, 16           # 16 x 512 = 8,192 tokens per step; e8k in two micro-batches of 8 (its masters and AdamW
                              # take 6.4 GB of the GPU); the host arm in one (its gradient is not accumulated)
S_K, S_P, S_E = 0.04, 0.12, 0.04
P_BOOKS = (64, 512)           # named books in the stream (the 4,096 book of sc_proc is not used)
CURVE_EVERY = 2000            # ~16 M tokens
TIME_EVERY = 50
PILOT_STEPS = 1000           # phase 6 (F6_CORES_PROTOCOL section 2): the lr pilots
CKPT_MIN = {False: 60, True: 180}
NTHR = None                  # the host AdamW's threads: sc4_host.HOST_THREADS (8 from F6_PROFILE_KERNEL; phases 4-5: 6)


class Data4:
    """Phase 2's code windows and K book, plus the P streams (named books 64 and 512, and the explicit book). The
    attribute names are those the readings of sc_rt_train expect."""
    def __init__(s, data_dir, seed):
        s.d = T.Data(data_dir, 5000 + seed)
        s.V = s.d.V; s.el = s.d.el; s.enc = s.d.enc; s.ids = s.d.ids; s.ntr = s.d.ntr; s.p62 = s.d.p62; s.ts_sha = s.d.ts_sha
        knames = {n for b in s.d.books for n in b} | {n for n, _ in s.d.unseen}
        books, s.punseen, s.ptest = PP.make_pbooks(forbidden=knames)
        s.pbooks = books                                                      # all three, for the readings' indexing
        s.etest, ekeys = PP.e_test_set()
        s.pgen = PP.p_train_stream(books[:len(P_BOOKS)], s.ptest, 6000 + seed)
        s.egen = PP.e_train_stream(ekeys, 6500 + seed)
        s._ekeys = ekeys; s.reset_fill()
        s.rng = random.Random(8000 + seed); s.counts = dict(c=0, k=0, p=0, e=0); s.pn = s.en = 0

    def reset_fill(s):
        s.pfill = PP.p_train_stream(s.pbooks[:len(P_BOOKS)], s.ptest, 99); s.efill = PP.e_train_stream(s._ekeys, 99)

    def _lines(s, gen, attr):
        out = []
        while len(out) < SEQ + 1:
            out += s.enc(next(gen)); setattr(s, attr, getattr(s, attr) + 1)
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def batch(s, n):
        rows = []
        for _ in range(n):
            u = s.rng.random()
            if u < S_K: rows.append(s.d.k_seq()); s.counts["k"] += 1
            elif u < S_K + S_P: rows.append(s._lines(s.pgen, "pn")); s.counts["p"] += 1
            elif u < S_K + S_P + S_E: rows.append(s._lines(s.egen, "en")); s.counts["e"] += 1
            else: rows.append(s.d.code_seq()); s.counts["c"] += 1
        return torch.from_numpy(np.stack(rows))

    def state(s):
        return dict(rng=s.rng.getstate(), drng=s.d.rng.getstate(), nrng=s.d.nrng.bit_generator.state, pn=s.pn, en=s.en,
                    counts=dict(s.counts))

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.d.rng.setstate(st["drng"]); s.d.nrng.bit_generator.state = st["nrng"]
        for _ in range(st["pn"]): next(s.pgen)
        for _ in range(st["en"]): next(s.egen)
        s.pn, s.en, s.counts = st["pn"], st["en"], dict(st["counts"])


def lr_at(i, steps):
    return T.lr_at(i, steps)                                                  # phase 2's schedule over this run's steps


def build_arm(arm, V, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    if arm.get("phase2_m1"):
        m = SM.Student(V, M=1, quant=True).to(dev); hws = []
    elif arm["host"]:
        m, hws = H4.build(V, arm["E"], dev, seed, NTHR)
        m = m.to(dev)
    else:
        m = M4.build(V, arm["E"], None, seed).to(dev); hws = []
    opt = torch.optim.AdamW(m.parameters(), lr=T.LR, betas=T.BETAS, weight_decay=T.WD, fused=True)
    m.updater = H4.Updater(hws); m._opt = opt
    return m, opt, hws


def train_step(m, opt, hws, xy, V, i, steps, timed=False, skip_host_layer=None, mb=MB, pipelined=True):
    """One optimizer step on MB sequences, in micro-batches of mb (the mean loss of each, divided by their number, as
    phase 2's accumulation). Returns (loss, grad norm before the clip, timings)."""
    accum = xy.shape[0] // mb
    assert accum * mb == xy.shape[0]
    lr = lr_at(i, steps)
    for gp in opt.param_groups: gp["lr"] = lr * gp.get("lr_mult", 1.0)          # lr_mult: the Engram tables (F6_ENGRAM)
    for hw in hws:
        hw.timed = timed; hw.t["grad_out"] = 0.0                            # gradients were zeroed by the last update
    if timed:
        torch.cuda.synchronize(); t0 = time.perf_counter()
    tot = 0.0
    for c in range(accum):
        for hw in hws:
            hw.acc_c = c                                                     # host banks: add to the sum after the first
        x = xy[c * mb:(c + 1) * mb]
        with torch.autocast(xy.device.type, dtype=torch.bfloat16):
            lg, aux = m(x[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, V), x[:, 1:].reshape(-1))
            full = loss + aux
        (full / accum).backward(); tot += float(loss.detach()) / accum
    if hws:
        total, coef = H4.clip_(m, hws, T.CLIP)
    else:
        total = torch.nn.utils.clip_grad_norm_(m.parameters(), T.CLIP); coef = None
    gn = float(total)
    if timed:
        torch.cuda.synchronize(); t1 = time.perf_counter()
    opt.step(); opt.zero_grad(set_to_none=True)
    if hws:
        torch.cuda.synchronize()                                             # the GPU is done with the old codes
        m.updater.start(i + 1, lr, float(coef), T.BETAS, T.WD, KA.EPS, skip_layer=skip_host_layer, sync=not pipelined)
    if timed:
        torch.cuda.synchronize(); t2 = time.perf_counter()
        t = dict(fwd_bwd=t1 - t0, update_issue=t2 - t1)
        if hws:
            t["grad_out"] = sum(hw.t["grad_out"] for hw in hws)
        return tot, gn, t
    return tot, gn, None


def host_times(hws):
    """The host update times of the last finished update (call after Updater.wait)."""
    return dict(host_adam=sum(hw.t["host_adam"] for hw in hws), upload_issue=sum(hw.t["upload"] for hw in hws))


def readings(m, data, dev, final, mb=MB):
    """K, P named (64, 512), explicit: the readings of sc_rt_train on this arm. The context streams start afresh at
    every call, so a reading does not depend on the earlier ones (nor on a resume)."""
    data.reset_fill()
    out = dict(p=RT.eval_p(m, data, dev, mb, (64, 512, 0) if final else (64, 128, 0)),
               e=RT.eval_e(m, data, dev, mb, None if final else 512))
    if final:
        out["k"] = RT.eval_k(m, data, dev, mb)
        items = []
        for nm, rule in list(data.punseen.items()):
            for x in sorted(data.ptest[nm]):
                items.append((RT.fill(data, data.pfill, SEQ + 1) + data.enc(PP.p_prefix(nm, x)),
                              data.enc(PP.p_answer(PP.apply_rule(rule, x)))))
        out["p"]["unseen"] = float(np.mean(T.score_items(m, items, dev, mb)))
    return out


def usage(m, stream, dev, mb):
    """Expert usage over 1 M validation tokens (sc2_train.expert_usage), plus the KL of the load to the uniform
    distribution, the usage measure of PKM and PEER (Lample et al. 2019 section 4.2; PEER table 2)."""
    out = T.expert_usage(m, stream, dev, mb, 1 << 20)
    kl = []
    for b in m.blocks:
        p = b.mlp.count_acc / b.mlp.count_acc.sum(); nz = p[p > 0]
        kl.append(float(math.log(b.mlp.E) + (nz * nz.log()).sum()))
    out["kl_uniform_by_layer"] = kl; out["kl_uniform_max"] = max(kl)
    return out


def save_ckpt(path, m, opt, hws, i, data, cfg_key, train_sec, extra=None):
    m.updater.wait()
    st = dict(model=m.state_dict(), opt=opt.state_dict(), step=i, cfg_key=cfg_key, data=data.state(), extra=extra or {},
              torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), train_sec=train_sec,
              host=[hw.state() for hw in hws])
    torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)


def load_ckpt(path, m, opt, hws, data, dev):
    m.updater.wait()
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)    # mapped: a plain load leaves ~2x the file
                                                                             # committed after the copy (sc4_memprof.py)
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); opt.load_state_dict(ck["opt"])
    for hw, hs in zip(hws, ck["host"]):
        hw.load_state(hs)
    data.restore(ck["data"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
    return ck


# ------------------------------------------------------------------------------------------------------- checks
def equiv(a, dev):
    """The host path against the GPU path, from the same init and the same batches. The two paths are the same maths
    up to float rounding: the kernel's per-row scale sums |w| in another order than torch's mean (up to ~2.7e-7
    relative, kernel selftest), and AdamW runs on the CPU instead of CUDA. The yardstick is a null twin: the GPU path
    again, with every w_q scale multiplied by (1 + 2.4e-7), the same size of rounding. PASS: the host path stays as
    close to the GPU path as the null twin does (within 3x), and a planted negative (one host layer never updated)
    lands far outside. Cases (review of 2026-11-28): the peak lr from the first step (constant 3e-3); the clip forced
    on (max norm 0.05: the coefficient enters the kernel); E = 32,768 on one layer (the e32k layer shape). Then the
    pipelined update against the synchronous one over 30 steps, and the resume, both bitwise."""
    import copy
    data = Data4(a.data_dir, 0)
    res = []; EARLY = 6
    def check(name, val, tol):
        ok = bool(val <= tol); res.append(ok); print(f"  {'ok  ' if ok else 'FAIL'} {name:<84} {val:.3e}  (tol {tol:.3g})")
    g = globals(); lr0, clip0 = g["lr_at"], T.CLIP
    g["lr_at"] = lambda i, steps: T.LR                                       # the peak lr from the first step
    xs = [data.batch(MB).to(dev) for _ in range(31)]
    def traj(E, K, host, perturb=False, skip=None, pipelined=True, mb=MB):
        torch.cuda.empty_cache()
        m, o, hws = build_arm(dict(E=E, host=host), data.V, 0, dev)
        wq = SM.w_q
        if perturb:
            def wq2(w, dim=-1):
                q, sc = wq(w, dim); return q, sc * (1 + 2.4e-7)
            SM.w_q = wq2
        losses, gns = [], []
        try:
            for i in range(K):
                l, gn, _ = train_step(m, o, hws, xs[i], data.V, i, 1000, skip_host_layer=skip, pipelined=pipelined, mb=mb)
                losses.append(l); gns.append(gn)
            m.updater.wait()
        finally:
            SM.w_q = wq
        return m, o, hws, np.array(losses), np.array(gns)
    def case(name, E, K, planted, mb=MB):
        _, _, _, lg, gg = traj(E, K, False, mb=mb)
        _, _, _, ln, gnl = traj(E, K, False, perturb=True, mb=mb)
        mh, oh, hws, lh, gh = traj(E, K, True, mb=mb)
        _, _, _, ls, _ = traj(E, K, True, skip=planted, mb=mb)
        d_null, d_host, d_neg = (float(np.abs(x - lg).max()) for x in (ln, lh, ls))
        # rounding differences grow with the steps (at lr 3e-3 the null twin itself drifts by ~1e-2 in 20 steps), a
        # skipped update shows at once: the planted negative is read on the first EARLY steps
        e_host, e_neg = (float(np.abs(x - lg)[:EARLY].max()) for x in (lh, ls))
        print(f"  [{name}] losses over {K} steps: GPU {lg[0]:.4f} -> {lg[-1]:.4f}; max |diff| null twin {d_null:.2e}, "
              f"host {d_host:.2e}, planted {d_neg:.2e}; first {EARLY} steps host {e_host:.2e}, planted {e_neg:.2e}; "
              f"grad norm GPU {gg[0]:.3f} -> {gg[-1]:.3f}")
        for nm_, x in (("null", ln), ("host", lh), ("planted", ls)):
            print(f"    |diff| per step, {nm_:8s}", " ".join(f"{v:.1e}" for v in np.abs(x - lg)))
        check(f"[{name}] host vs GPU, max loss difference / (3 x the null twin's)", d_host / max(3 * d_null, 1e-12), 1)
        check(f"[{name}] host vs GPU, max grad-norm difference / (3 x the null twin's)",
              float(np.abs(gh - gg).max()) / max(3 * float(np.abs(gnl - gg).max()), 1e-12), 1)
        check(f"[{name}] planted negative far outside, first {EARLY} steps: 10 x host diff / planted diff",
              10 * e_host / max(e_neg, 1e-12), 1)
        return gg
    try:
        case("E 2048, lr 3e-3", 2048, 20, 3)
        T.CLIP = 0.05
        gg = case("E 2048, clip 0.05", 2048, 12, 3)
        check("[E 2048, clip 0.05] the clip was on at every step: max over steps of 0.05 / grad norm", float((0.05 / gg).max()), 0.5)
        T.CLIP = clip0
        case("E 32768 on layer 0, 128 elsewhere", [32768] + [128] * 7, 10, 0)
        case("E 2048, accumulation 4 x 4 sequences", 2048, 12, 3, mb=4)
        # planted negative of the accumulation: the host banks overwrite instead of adding (the code before the lever)
        go = H4.HostWeights.grads_out
        def overwrite(hw, *g):
            hw.acc_c = 0; return go(hw, *g)
        H4.HostWeights.grads_out = overwrite
        try:
            _, _, _, lo, _ = traj(2048, 12, True, mb=4)
        finally:
            H4.HostWeights.grads_out = go
        _, _, _, lg4, _ = traj(2048, 12, False, mb=4); _, _, _, lh4, _ = traj(2048, 12, True, mb=4)
        e_h, e_o = float(np.abs(lh4 - lg4)[:EARLY].max()), float(np.abs(lo - lg4)[:EARLY].max())
        print(f"  [accumulation] first {EARLY} steps: host {e_h:.2e}, overwriting host {e_o:.2e}")
        check(f"[accumulation] planted overwrite far outside, first {EARLY} steps: 10 x host diff / overwrite diff", 10 * e_h / max(e_o, 1e-12), 1)
        # pipelined against synchronous, 30 steps, host path at E = 2,048
        mp, _, hp, lp, _ = traj(2048, 30, True)
        ms_, _, hs, lsy, _ = traj(2048, 30, True, pipelined=False)
        check("pipelined update = synchronous one over 30 steps: losses, host masters and moments, GPU parameters (max abs)",
              max([float(np.abs(lp - lsy).max())] +
                  [float((x.p[n] - y.p[n]).abs().max()) for x, y in zip(hp, hs) for n in H4.NAMES] +
                  [float((x.m[n] - y.m[n]).abs().max()) for x, y in zip(hp, hs) for n in H4.NAMES] +
                  [float((u - v).abs().max()) for u, v in zip(mp.parameters(), ms_.parameters())]), 0)
        del ms_, hs
        # resume: save, one step, reload, the same step again: bitwise (host masters, moments, GPU parameters)
        mh, oh, hws, K = mp, None, hp, 30
        oh = mp._opt
        st = [copy.deepcopy(hw.state()) for hw in hws]; msd = copy.deepcopy(mh.state_dict()); osd = copy.deepcopy(oh.state_dict())
        xr = data.batch(MB).to(dev)
        l1 = train_step(mh, oh, hws, xr, data.V, K, 1000)[0]; mh.updater.wait()
        after = [copy.deepcopy(hw.state()) for hw in hws]; core1 = [p.detach().clone() for p in mh.parameters()]
        for hw, s_ in zip(hws, st): hw.load_state(s_)
        mh.load_state_dict(msd); oh.load_state_dict(copy.deepcopy(osd))      # the optimizer aliases the loaded tensors
        l2 = train_step(mh, oh, hws, xr, data.V, K, 1000)[0]; mh.updater.wait()
        check("resume: the same step after reloading, loss (abs)", abs(l1 - l2), 0)
        check("resume: the same step after reloading, host masters and moments, GPU parameters (max abs)",
              max([float((x[d][n] - getattr(hw, d)[n]).abs().max()) for x, hw in zip(after, hws) for d in ("p", "m", "v") for n in H4.NAMES] +
                  [float((u - v).abs().max()) for u, v in zip(core1, mh.parameters())]), 0)
    finally:
        g["lr_at"] = lr0; T.CLIP = clip0
    print("EQUIV (host path = GPU path)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


def cpu_load():
    import subprocess
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).LoadPercentage"],
                           capture_output=True, text=True, timeout=60)
        return int(r.stdout.strip().split()[0])
    except Exception:
        return None


def other_python():
    """Command lines of the other python processes (a contended pace cell must be visible)."""
    import subprocess
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.ProcessId.ToString() + ' ' + $_.CommandLine }"],
                           capture_output=True, text=True, timeout=60)
        me = str(os.getpid())
        return [l[:160] for l in r.stdout.splitlines() if l.strip() and not l.startswith(me + " ") and "sc4_train.py" not in l]
    except Exception:
        return None


def pace_cell(a, dev, warm=20, n=200):
    """Gate G1's measurement: tokens per second of one arm over n steps after warm, real data and real shapes, no
    evaluation, no checkpoint. Before the registration it runs as a dry (estimate, file marked so)."""
    arm = {**ARMS, **PACE_REF}[a.arm]; steps = TOKENS // (SEQ * MB)
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", "benchmarks/sparse_capacity", "docs/research/SPARSE_CAPACITY")
    official = REGISTERED and head == upstream and not dirty and n == 200 and warm == 20 and not a.from_ckpt
    data = Data4(a.data_dir, a.seed)
    m, opt, hws = build_arm(arm, data.V, a.seed, dev)
    if a.from_ckpt:                                                          # a reading: the pace mid-run
        load_ckpt(os.path.join(CKPT_ROOT, f"f4_{a.arm}_s{a.seed}", "last.pt"), m, opt, hws, data, dev)
    torch.manual_seed(9000 + a.seed); m.train()
    skip = "all" if a.skip_host else None
    load0 = cpu_load()
    marks = []
    for i in range(warm + n):                                                 # batches made inside the clock, as in the run
        if i == warm:
            m.updater.wait(); torch.cuda.synchronize(); t0 = time.perf_counter()
        tot, gn, _ = train_step(m, opt, hws, data.batch(MB).to(dev, non_blocking=True), data.V, i, steps, mb=arm["mb"],
                                skip_host_layer=skip)
        if not (math.isfinite(tot) and math.isfinite(gn)):
            sys.exit(f"STOP: non-finite at step {i}")
        if i >= warm:
            marks.append(time.perf_counter())
    m.updater.wait(); torch.cuda.synchronize(); sec = time.perf_counter() - t0
    per = np.diff([t0] + marks)                                              # wall time between step returns (no sync)
    out = dict(arm=a.arm, official=official, skip_host=a.skip_host, from_ckpt=a.from_ckpt, git_head=head, dirty=dirty.splitlines(), steps=n, sec=sec,
               step_s=sec / n, tok_s=n * SEQ * MB / sec, step_min=float(per.min()), step_median=float(np.median(per)),
               step_max=float(per.max()), host=dict(m.updater.last), peak_gb=torch.cuda.max_memory_allocated() / 2**30,
               cpu_load_before=load0, cpu_load_after=cpu_load(), other_python=other_python(), gpu=torch.cuda.get_device_name(0),
               time=time.time())
    tag = a.arm + ("_nohost" if a.skip_host else "") + ("_mid" if a.from_ckpt else "")
    reading_ok = REGISTERED and head == upstream and not dirty and n == 200
    path = os.path.join(a.out, f"f4_time_{tag}_s{a.seed}" + ("" if (official or reading_ok) else "_dry") + ".json")
    json.dump(out, open(path, "w"), indent=1); print("PACE", json.dumps(out)); print("->", path)
    return True


def parts_cell(a, dev, warm=5, n=50):
    """Reading for the projected pace (protocol section 4, G1): per layer and per step, the routing of the sparse path
    (product-key router, load loss and the grouping by expert) against m1's router scan (softmax over 128, top-k,
    load loss), each as forward + backward + the forward again (checkpoint recompute), at the run's shapes (N = 8,192
    tokens, D = 256). Random inputs: the grouping sees a near-uniform routing."""
    E = ARMS[a.arm]["E"]; N, D, k = SEQ * MB, SM.S0["D"], SM.ACTIVE // SM.H_EXP
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", "benchmarks/sparse_capacity", "docs/research/SPARSE_CAPACITY")
    official = REGISTERED and head == upstream and not dirty and n == 50
    torch.manual_seed(0)
    x = torch.randn(N, D, device=dev)
    pk = M4.PKRouter(D, E).to(dev)
    m1r = nn.Linear(D, 128, bias=True).to(dev)
    def sparse(grad):
        with torch.set_grad_enabled(grad):
            xr = x.requires_grad_(grad)
            ti, tw, (p1, p2) = pk(xr, k); l, _ = pk.load(ti, p1, p2, k); M4.Layout(ti, E)
            if grad:
                (tw.sum() + l).backward()
    def dense(grad):
        with torch.set_grad_enabled(grad):
            xr = x.requires_grad_(grad)
            probs = torch.softmax(m1r(xr), dim=-1); tv, ti = probs.topk(k, dim=-1); tw = tv / tv.sum(-1, keepdim=True) * k
            cnt = torch.bincount(ti.reshape(-1), minlength=128).float(); l = 128 * ((cnt / (N * k)) * probs.mean(0)).sum()
            if grad:
                (tw.sum() + l).backward()
    def clock(f):
        for _ in range(warm):
            f(True); f(False)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n):
            f(True); f(False)
        torch.cuda.synchronize(); return (time.perf_counter() - t0) / n
    ts, td = clock(sparse), clock(dense)
    L = len(SM.Student(8, M=1).blocks)
    out = dict(arm=a.arm, E=E, official=official, git_head=head, dirty=dirty.splitlines(), reps=n,
               sparse_route_per_layer_s=ts, m1_route_per_layer_s=td, layers=L, delta_route_per_step_s=L * (ts - td),
               cpu_load=cpu_load(), other_python=other_python(), gpu=torch.cuda.get_device_name(0), time=time.time())
    path = os.path.join(a.out, f"f4_time_parts_{a.arm}_s{a.seed}" + ("" if official else "_dry") + ".json")
    json.dump(out, open(path, "w"), indent=1); print("PARTS", json.dumps(out)); print("->", path)
    return True


def selftest(dev):
    ok = M4.selftest(dev) and KA.selftest() and PP.selftest()
    print("SELFTEST (phase 4)", "PASS" if ok else "FAIL")
    return ok


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true")
    g.add_argument("--equiv", action="store_true"); g.add_argument("--run", action="store_true")
    g.add_argument("--time", action="store_true", help="the pace cell: 20 warm-up + 200 measured steps (machine free)")
    g.add_argument("--time-parts", action="store_true", help="reading: the sparse routing against m1's router scan")
    ap.add_argument("--arm", choices=list(ARMS) + list(PACE_REF), default="e2k")
    ap.add_argument("--skip-host", action="store_true", help="pace cell, reading: the host update skipped (its exposed cost)")
    ap.add_argument("--from-ckpt", action="store_true", help="pace cell, reading: from the arm's run checkpoint (mid-run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--dry-steps", type=int, default=30)
    ap.add_argument("--pace-n", type=int, default=200, help="measured steps of the pace cell (official only at 200)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sparse_capacity"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--core", choices=C6.ALL_CORES, default=None, help="phase 6 core choice (F6_CORES_PROTOCOL.md): e2k, the f6 recipe; "
                    "hybrid_fused / hybrid_engram / hybrid_empty: F6_ENGRAM_PROTOCOL.md; hybrid_engram2: F6_ENGRAM_EM1.md; "
                    "hybrid_mixed / hybrid_dense: F6_MIXED_PROTOCOL.md")
    ap.add_argument("--table-mult", type=float, default=None, help="F6_ENGRAM: the lr multiplier of the Engram tables")
    ap.add_argument("--lr", type=float, default=None, help="phase 6: the peak lr (from the pilots)")
    ap.add_argument("--fallback", action="store_true", help="phase 6: the one rerun at the other pilot lr after a spike (tag _fb)")
    ap.add_argument("--pilot", action="store_true", help="phase 6: the lr pilot, PILOT_STEPS steps of the run's schedule at --lr")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if a.selftest:
        sys.exit(0 if selftest(dev) else 1)
    if a.equiv:
        sys.exit(0 if equiv(a, dev) else 1)
    if a.run and not REGISTERED:
        sys.exit("REFUSED: the protocol is not registered yet")
    if a.time:
        sys.exit(0 if pace_cell(a, dev, warm=20 if a.pace_n == 200 else 5, n=a.pace_n) else 1)
    if a.time_parts:
        sys.exit(0 if parts_cell(a, dev) else 1)
    if a.arm in PACE_REF:
        sys.exit("REFUSED: m1 is the pace cell's reference only")
    arm = ARMS[a.arm]
    if a.pilot and not a.core:
        sys.exit("REFUSED: --pilot is for the phase-6 cores")
    if a.core:
        if a.arm != "e2k" or a.lr is None:
            sys.exit("REFUSED: the core choice runs e2k with an explicit --lr")
        arm = C6.arm_for(a.core, arm); T.LR = a.lr                         # lr_at reads T.LR; E: the mix's 1,536
        if (a.core in C6.TABLE_CORES) != (a.table_mult is not None):
            sys.exit("REFUSED: --table-mult goes with the table cores (%s), and only with them" % ", ".join(C6.TABLE_CORES))
    steps = TOKENS // (SEQ * MB)
    if not a.core:
        tag = f"f4_{a.arm}_s{a.seed}" + ("_dry" if a.dry else "")
    else:
        tm = f"_tm{a.table_mult:g}" if a.table_mult is not None else ""
        tag = (f"f6c_pilot_{a.core}_lr{a.lr:g}{tm}" if a.pilot else f"f6c_{a.core}_{a.arm}_s{a.seed}" + ("_fb" if a.fallback else "")) + ("_dry" if a.dry else "")
    run_dir = os.path.join(a.out, tag); ckpt_dir = os.path.join(C6.CKPT_ROOT if a.core else CKPT_ROOT, tag)
    if (a.run or a.pilot) and os.path.exists(os.path.join(run_dir, "result.json")):
        sys.exit(f"REFUSED: {tag} is finished (result.json exists)")
    if (a.run or a.pilot) and a.core and not C6.registered(a.core):
        sys.exit("REFUSED: the core choice is not registered yet")
    os.makedirs(run_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "last.pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    src_files = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
                 "sc_rt_train.py", os.path.join("csrc", "adamw_tern.c"), "sc6_cores.py", "sc_attn_mech.py",
                 os.path.join("..", "phase55", "phase55_ssm.py"), "sc6_engram.py", "sc6_scan_triton.py", "sc6_bank_kernel.py")
    if a.core:                                                               # phase 6: only the hashed sources (reviewer 2, M1)
        dirty = T.git("status", "--porcelain", "--", *[os.path.normpath(os.path.join("benchmarks", "sparse_capacity", f)) for f in src_files])
    else:
        dirty = T.git("status", "--porcelain", "--", "benchmarks/sparse_capacity", "docs/research/SPARSE_CAPACITY")
    srcs = {f: T.sha256(os.path.join(HERE, f)) for f in src_files}
    reg_flag = C6.registered(a.core) if a.core else REGISTERED
    memarm = a.core in C6.TABLE_CORES                                        # Engram tables (the mix too)
    nobank = a.core in C6.NOBANK_CORES                                       # no bank: no expert usage, no router
    data = Data4(a.data_dir, a.seed)
    m, opt, hws = build_arm(arm, data.V, a.seed, dev)
    if a.core:
        opt, kinds = C6.apply_core(m, hws, a.core, a.seed, dev, a.lr, bpe=data.d.bpe, table_mult=a.table_mult)
    else:
        kinds = [C6.kind(b.mix) for b in m.blocks]
    key = [a.arm, a.seed, head] if not a.core else [a.arm, a.seed, head, a.core, a.lr] + ([a.table_mult] if a.table_mult is not None else [])
    if nobank:
        tabs = sum(p.numel() for n, p in m.named_parameters() if n.endswith(".table"))
        ntot = sum(p.numel() for p in m.parameters())
        cnt = dict(total=ntot, tables=tabs, engram=sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram.")),
                   active=ntot - tabs, canonical_ids=getattr(m, "canon_V", None))
    elif memarm:                                                             # the mix: bank plus tables (F6_MIXED)
        c4 = M4.counts(m); tabs = sum(p.numel() for n, p in m.named_parameters() if n.endswith(".table"))
        cnt = dict(total=c4["total"], bank=c4["bank"], router=c4["router"], tables=tabs,
                   engram=sum(p.numel() for n, p in m.named_parameters() if n.startswith("engram.")),
                   active=c4["active"] - tabs, E=c4["E"], share=tabs / (tabs + c4["bank"]), canonical_ids=getattr(m, "canon_V", None),
                   bytes=EG.bytes_mixed(m))
    else:
        cnt = M4.counts(m)
    aux0 = None
    if memarm and not nobank:                                                # the mix keeps the bank's load term (F6_MIXED)
        m.eval()
        with torch.no_grad():
            _, aux0 = m(torch.zeros(2, 64, dtype=torch.long, device=dev)); aux0 = float(aux0)
        m.train()
        for b in m.blocks:
            b.mlp.count_acc = None
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", arm=a.arm, seed=a.seed, git_head=head,
               core=a.core, recipe=("f6 (mamba_ssm no-decay grouping, fused Triton scan)" if a.core in C6.MEM_CORES else
                                    "f6 (mamba_ssm no-decay grouping, lever for the hybrid)") if a.core else "phase 4",
               table_mult=a.table_mult, engram=(dict(orders=EG.ORDERS, heads=EG.HEADS, dh=EG.DH, layers=EG.LAYERS,
                                                     rows={"hybrid_empty": 1, "hybrid_mixed": EG.MIX_ROWS}.get(a.core, EG.ROWS),
                                                     table_rows_module1=int(m.engram["1"].table.shape[0]), storage=EG.STORAGE[m.engram["1"].quant])
                                                if memarm else None),
               pilot=a.pilot, mixers=kinds, mixer_params=C6.mixer_params(m),
               pushed=(head == upstream), dirty_files=dirty.splitlines(), src_sha256=srcs, registered=reg_flag,
               python=sys.version.split()[0], torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               cpu=platform.processor(), E=arm["E"], bank_on_host=arm["host"], params=cnt,
               host_bytes=sum(hw.nbytes()["host"] for hw in hws), gpu_bank_bytes=sum(hw.nbytes()["gpu"] for hw in hws),
               router=("none (dense MLP of %d hidden)" % SM.ACTIVE) if nobank else "product keys, dk 128, n1 x n2 = %d x %d" % M4.pk_shape(arm["E"]),
               aux_at_init=aux0,
               k=SM.ACTIVE // SM.H_EXP,
               micro_batch=arm["mb"], accum=MB // arm["mb"], tokens=steps * SEQ * MB, steps=steps, lr=T.LR, warmup=T.WARMUP,
               opt_groups=[dict(n=len(g["params"]), weight_decay=g["weight_decay"], lr_mult=g.get("lr_mult", 1.0)) for g in opt.param_groups],
               lr_floor=T.LR_FLOOR, schedule="phase 2 (linear warmup, cosine to the floor)", wd=T.WD, betas=T.BETAS,
               eps=KA.EPS, clip=T.CLIP, shares=dict(k=S_K, p=S_P, e=S_E), p_books=P_BOOKS, p_digits_spaced=True,
               tokens_per_expert=steps * SEQ * MB * (SM.ACTIVE // SM.H_EXP) / arm["E"],
               data_dir=a.data_dir, ts_sha256_first256MiB=data.ts_sha, threads=hws[0].nthreads if hws else None,
               host_levers=dict(zero_skip=H4.ZERO_SKIP, copy_stream=H4.COPY_STREAM) if hws else None)
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if dirty and not a.dry: refuse.append("uncommitted changes in the apparatus")
    if head != upstream and not a.dry: refuse.append("HEAD is not pushed")
    if "3060" not in cfg["gpu"]: refuse.append("not the RTX 3060")
    if PP.check_tokens(data.enc): refuse.append("P digits are not one token each with this BPE")
    if a.core == "hybrid_mixed":                                             # F6_MIXED section 5
        if abs(cnt["total"] / C6.E2K_TOTAL - 1) > 1e-3: refuse.append(f"the mix's total {cnt['total']:,} is more than 0.1% from {C6.E2K_TOTAL:,}")
        if not (aux0 and aux0 > 0): refuse.append("the mix's forward drops the bank's load term")
        if not cnt["bytes"]["ok"]: refuse.append("the mix's sparse codes or scales exceed the e2k bank's")
    if not a.dry and not selftest(dev): refuse.append("selftest failed")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1, default=str)
    if a.dry:
        steps_run = a.dry_steps
    elif a.pilot:
        steps_run = PILOT_STEPS
    else:
        steps_run = min(steps, arm.get("stop", steps))                      # e2k-h: the first 4,000 steps of e2k's schedule
        if a.core == "hybrid_fused":
            steps_run = C6.CHECK_STEPS                                       # F6_ENGRAM: the fused scan's training check
    start, prev_sec, blocks, blk = 0, 0.0, [], []                            # spike rule: 500-step block means
    torch.manual_seed(9000 + a.seed)
    if a.resume and os.path.exists(ckpt_path):
        ck = load_ckpt(ckpt_path, m, opt, hws, data, dev)
        if ck["cfg_key"] != key:
            sys.exit(f"REFUSED: checkpoint is {ck['cfg_key']}")
        start, prev_sec = ck["step"], ck["train_sec"]; print(f"RESUMED at step {start}")
        blocks, blk = list(ck["extra"].get("blocks", [])), list(ck["extra"].get("blk", []))
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=bool(start)))
    val = data.ids[data.ntr:data.ntr + T.VAL_TOK + 1]; curve_val = val[:T.VAL_CURVE_TOK + 1]
    if start == 0 and not a.dry and not a.pilot:
        T.emit(log, dict(kind="curve", step=0, bpb=T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"], **readings(m, data, dev, False, arm["mb"])))
    t0 = time.time(); t_ck = time.time(); train_sec = lambda: prev_sec + (time.time() - t0)
    t_win, i_win, eval_win = time.time(), start, 0.0
    torch.cuda.reset_peak_memory_stats()
    tab0 = m.engram["1"].table.detach().clone() if (a.dry and memarm) else None
    m.train()
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        timed = (i % TIME_EVERY == 0) or a.dry or a.pilot
        tot, gn, tm = train_step(m, opt, hws, xy, data.V, i, steps, timed, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i, loss=tot, gnorm=gn)); sys.exit(f"STOP: non-finite at step {i}")
        if memarm and i == start:                                            # the table group runs at lr x table_mult (reviewer 8)
            g3 = opt.param_groups[-1]
            assert abs(g3["lr"] - lr_at(i, steps) * a.table_mult) < 1e-12 and g3.get("lr_mult") == a.table_mult, (g3["lr"], g3.get("lr_mult"))
        blk.append(tot)
        if len(blk) == SPIKE[0]:
            bm = float(np.mean(blk)); blk = []
            if i + 1 > SPIKE_FROM + SPIKE[0] and blocks and bm > min(blocks) + SPIKE[1]:
                T.emit(log, dict(kind="stop", why="spike", step=i, block_mean=bm, best=min(blocks)))
                sys.exit(f"STOP: loss spike at step {i} ({bm:.4f} against the best block {min(blocks):.4f})")
            blocks.append(bm)
        if timed:
            us = [1.0] if nobank else [float(b.mlp.stats["used"]) for b in m.blocks]
            now = time.time()
            win = dict(steps=i - i_win, sec=now - t_win - eval_win,
                       tok_s=(i - i_win) * SEQ * MB / max(1e-9, now - t_win - eval_win)) if i > i_win else None
            t_win, i_win, eval_win = now, i, 0.0
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=lr_at(i, steps), times=tm, host=dict(m.updater.last),
                             window=win, counts=dict(data.counts), used_min=min(us), peak_gb=torch.cuda.max_memory_allocated() / 2**30,
                             **(dict(gate=EG.gate_stats(m), lr_groups=[g["lr"] for g in opt.param_groups]) if memarm else {})))
            print(f"step {i:6d}/{steps} loss {tot:.4f} gn {gn:.2f} " + " ".join(f"{k} {v:.3f}" for k, v in {**tm, **m.updater.last}.items())
                  + (f" tok/s {win['tok_s']:.0f}" if win else ""), flush=True)
        if not a.dry and not a.pilot and ((i + 1) % CURVE_EVERY == 0 or i == steps - 1):
            te = time.time()
            us_ = dict(eff_min=1.0, eff_by_layer=None, used_min=1.0) if nobank else T.expert_usage(m, val, dev, arm["mb"], EFF_TOK)
            T.emit(log, dict(kind="curve", step=i + 1, bpb=T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"],
                             eff_min=us_["eff_min"], eff_by_layer=us_["eff_by_layer"], used_min=us_["used_min"],
                             **readings(m, data, dev, False, arm["mb"])))
            m.train(); eval_win += time.time() - te
            if not nobank and i + 1 >= SPIKE_FROM and us_["eff_min"] < EFF_MIN:
                T.emit(log, dict(kind="stop", why="dead_bank", step=i + 1, eff_min=us_["eff_min"]))
                sys.exit(f"STOP (VOID): expert usage eff_min {us_['eff_min']:.3f} < {EFF_MIN} at step {i + 1}")
        if not a.dry and not a.pilot and (time.time() - t_ck > CKPT_MIN[arm["host"]] * 60 or i == steps - 1):
            te = time.time(); save_ckpt(ckpt_path, m, opt, hws, i + 1, data, key, train_sec(),
                                        dict(blocks=blocks, blk=blk))
            t_ck = time.time(); eval_win += t_ck - te
    if a.dry and memarm:                                                     # the table rows that were read have moved
        moved = float((m.engram["1"].table.detach() != tab0).any(-1).float().mean())
        print(f"DRY TABLE: rows moved {moved:.4f} of the first module's table")
        if moved == 0.0:
            sys.exit("REFUSED: the table did not move in the dry run")
    if a.dry:                                                                # one curve, one checkpoint round trip
        t1 = time.time(); bpb = T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"]; rd = readings(m, data, dev, False, arm["mb"])
        t_curve = time.time() - t1
        t1 = time.time(); save_ckpt(ckpt_path, m, opt, hws, steps_run, data, key, train_sec()); t_save = time.time() - t1
        m.updater.wait()
        before = [p.detach().clone() for p in m.parameters()] + [getattr(hw, d)["Wd"].clone() for hw in hws for d in ("p", "m", "v")]
        t1 = time.time(); load_ckpt(ckpt_path, m, opt, hws, data, dev); t_load = time.time() - t1
        after = [p.detach() for p in m.parameters()] + [getattr(hw, d)["Wd"] for hw in hws for d in ("p", "m", "v")]
        same = max(float((u.cpu() - v.cpu()).abs().max()) for u, v in zip(before, after))
        rec = dict(kind="dry_done", peak_gb=torch.cuda.max_memory_allocated() / 2**30, curve_s=t_curve, ckpt_save_s=t_save,
                   ckpt_load_s=t_load, ckpt_gb=os.path.getsize(ckpt_path) / 2**30, ckpt_roundtrip_maxabs=same, curve_bpb=bpb, readings=rd)
        T.emit(log, rec); print("DRY DONE", json.dumps({k: v for k, v in rec.items() if k != "readings"})); os.remove(ckpt_path); return
    if a.pilot:                                                              # phase 6: the lr pilot (sc6_verdict --pilot)
        losses = [json.loads(l)["loss"] for l in open(os.path.join(run_dir, "train.jsonl")) if '"kind": "step"' in l]
        rec = dict(core=a.core, lr=a.lr, table_mult=a.table_mult, steps=steps_run, mean_loss_last100=float(np.mean(losses[-100:])), git_head=head,
                   registered=C6.registered(a.core))
        json.dump(rec, open(os.path.join(run_dir, "result.json"), "w"), indent=1); print("PILOT DONE", json.dumps(rec)); return
    if steps_run < steps:                                                    # e2k-h: the equivalence arm stops here
        json.dump(dict(arm=a.arm, seed=a.seed, git_head=head, steps=steps_run, registered=reg_flag,
                       train_hours=train_sec() / 3600), open(os.path.join(run_dir, "result.json"), "w"), indent=1)
        T.emit(log, dict(kind="done", time=time.time())); print(f"DONE (equivalence arm, {steps_run} steps) -> {run_dir}"); return
    res = dict(arm=a.arm, core=a.core, lr=a.lr, seed=a.seed, git_head=head, steps=steps, registered=reg_flag, train_hours=train_sec() / 3600,
               counts=dict(data.counts))
    mb = arm["mb"]
    res["val"] = T.eval_stream(m, val, data.el, dev, mb, temps=T.TEMPS)
    if data.p62 is not None:
        res["p62"] = T.eval_stream(m, data.p62, data.el, dev, mb)
    res["usage"] = None if nobank else usage(m, val, dev, mb)
    if memarm:
        T.eval_stream(m, val[:T.VAL_CURVE_TOK + 1], data.el, dev, mb); res["gate"] = EG.gate_stats(m)   # gate of the last val batch
    if a.core in ("hybrid_engram", "hybrid_engram2", "hybrid_mixed"):         # readings (reviewer 1, 3): the FP8 table in ternary, Y = 0
        q0 = m.engram["1"].quant
        if q0 == "fp8":
            EG.set_quant(m, "ternary"); res["val_table_ternary"] = T.eval_stream(m, val, data.el, dev, mb)
        EG.set_quant(m, q0)
        for e in m.engram.values(): e.off = True
        res["val_table_off"] = T.eval_stream(m, val, data.el, dev, mb)
        if a.core == "hybrid_mixed":                                         # F6_MIXED section 4: the table inert in the mix
            res["k_table_off"] = RT.eval_k(m, data, dev, mb)
        for e in m.engram.values(): e.off = False
    res.update(readings(m, data, dev, True, mb))
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps(res)); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
