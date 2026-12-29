#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice (F6_CORES_PROTOCOL.md), the D-R reading per core, stage 2: named aff books
# from examples and from definition (sc_dr3_def). The readings are judged by sc6_verdict.py; this script prints numbers.
# Derived from sc_dr2_named.py (DR2 stage 2): same start, recipe, steps and lr, with these books.
#
# Starts from the core's stage-1 checkpoint (the AFF calibration v2 recipe from the core's phase-6 text run,
# f6c_t1_<core>.pt; model and AdamW state with the f6 grouping, e2k on the GPU) and trains STEPS steps of 16 x 512
# tokens on (exact shares, in groups of 8 rows): 25% explicit aff lines in three parts (keeps the execution), 12.5% use
# lines (EX and DEMO, 1/2 each: the same exposure), 12.5% definition lines (DEMO and UNDEMO, 16 templates, in windows
# of their own), 12.5% phase 4's explicit book, 37.5% phase 4's stream as replay. Learning rate constant at 3e-4. The
# trainer logs every use line and every definition whole inside a training window.
#
#   python benchmarks/sparse_capacity/sc_dr3_named.py --selftest --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_dr3_named.py --dry --core <core> --dry-steps 300 --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_dr3_named.py --run --core <core> --data-dir <m0> [--resume]
import argparse, array, hashlib, json, math, os, platform, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_train as T       # noqa: E402
import sc4_train as S4      # noqa: E402
import sc_rt_train as RT    # noqa: E402
import sc_aff as A          # noqa: E402
import sc_aff_calib2 as C2  # noqa: E402
import sc_dr2_books as NB   # noqa: E402
import sc_dr3_def as D3     # noqa: E402
import sc6_cores as C6      # noqa: E402

ROOT = T.ROOT
CKPT_DIR = C6.CKPT_ROOT
SRC = {c: (f"{C6.CKPT_ROOT}/f6c_t1_{c}.pt", f"f6c_t1_{c}") for c in C6.CORES + C6.STAGE_CORES}   # F6_MIXED: hybrid_engram2, hybrid_mixed
REGISTERED = True             # F6_CORES_PROTOCOL registered
SEQ, MB = S4.SEQ, S4.MB
S4_F4_STEPS = 29296           # phase 4's steps (both arms)
STEPS = 5500
CAP_H = {"hybrid": 14.0, "attn": 8.0, "m2h": 8.0, "hybrid_engram": 8.0, "hybrid_engram2": 8.0, "hybrid_mixed": 14.0}   # wall time, ~1.5 x the measured step plus the readings
KINDS = ["aff"] * 2 + ["use"] + ["def"] + ["e4"] + ["replay"] * 3   # per group of 8 rows
LR0 = 3e-4
CURVE_EVERY, CURVE_FN, CURVE_AFF, CKPT_MIN = 1000, 64, 256, 60
S1_CORES = ("hybrid", "hybrid_engram2", "hybrid_mixed")   # seed 1 of stage 2: F6_CORES_EM1, F6_MIXED_EM1
SRCS = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
        "sc_rt_train.py", "sc_aff.py", "sc_aff_calib2.py", "sc_dr2_books.py", "sc_dr3_def.py", "sc_dr3_named.py",
        "sc6_cores.py", "../phase55/phase55_ssm.py", "sc_attn_mech.py", "sc6_engram.py", "sc6_scan_triton.py",
        "sc6_bank_kernel.py")


def lr_const(i, steps):
    return LR0


class DataN:
    """Phase 4's stream (a fresh seed per stage-2 seed), the v2 explicit aff stream in three parts (same held-out pairs
    as stage 1), the DR3 books, and the logs of the use lines and definitions trained on. Attributes as C2.eval_family
    expects (d4, tests, seen)."""
    def __init__(s, data_dir, seed):
        s.d4 = S4.Data4(data_dir, 60 + seed)
        s.tests = {"aff": A.test_set("aff")}
        s.parts = {}; s.seen = set()
        s.agen = C2.stream_parts("aff", s.tests["aff"][1], 7400 + seed, s.parts, s.seen)
        d = s.d4.d
        forbidden = ({n for b in d.books for n in b} | {n for n, _ in d.unseen} | {n for b in s.d4.pbooks for n in b}
                     | set(s.d4.punseen))
        s.bk, s.unseen, s.pool, s.held = D3.make(forbidden)
        s.fnames = [n for b in ("ex", "demo", "undemo") for n in sorted(s.bk[b])]; s.fid = {n: i for i, n in enumerate(s.fnames)}
        s.rule = {n: r for b in s.bk.values() for n, r in b.items()}
        s.ugen = D3.use_stream(s.bk, s.pool, 6100 + seed); s.dgen = D3.def_stream(s.bk, 6200 + seed)
        s.rng = random.Random(8400 + seed); s.counts = dict(aff=0, use=0, def_=0, e4=0, replay=0); s.an = s.un = s.dn = 0
        s.plog = array.array("i")                                            # pairs (function id, input as an int)
        s.dlog = array.array("i")                                            # function ids of whole definitions

    def _lines(s, gen, attr, log=None):
        out, spans = [], []
        while len(out) < SEQ + 1:
            line = next(gen); t = s.d4.enc(line); spans.append((len(out), len(out) + len(t), line)); out += t
            setattr(s, attr, getattr(s, attr) + 1)
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        for a, b, line in spans:
            if log and a >= off and b <= off + SEQ + 1:                      # the whole line is in the window
                if log == "use":
                    nm, x = NB.parse(line); s.plog.append(s.fid[nm]); s.plog.append(int(x))
                else:
                    s.dlog.append(s.fid[D3.def_name(line)])
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def batch(s, n):
        assert n % 8 == 0
        rows = []
        for _ in range(n // 8):
            kinds = list(KINDS); s.rng.shuffle(kinds)
            for kd in kinds:
                if kd == "replay":
                    rows.append(s.d4.batch(1)[0])
                elif kd == "e4":
                    rows.append(torch.from_numpy(s.d4._lines(s.d4.egen, "en")))
                elif kd == "aff":
                    rows.append(torch.from_numpy(s._lines(s.agen, "an")))
                elif kd == "use":
                    rows.append(torch.from_numpy(s._lines(s.ugen, "un", log="use")))
                else:
                    rows.append(torch.from_numpy(s._lines(s.dgen, "dn", log="def")))
                s.counts["def_" if kd == "def" else kd] += 1
        return torch.stack(rows)

    def examples(s):
        ex, a = {}, s.plog
        for j in range(0, len(a), 2):
            nm = s.fnames[a[j]]; x = str(a[j + 1]).zfill(NB.DIG)
            ex.setdefault(nm, []).append((x, NB.apply_rule(s.rule[nm], x)))
        return ex

    def def_counts(s):
        c = {}
        for f in s.dlog:
            c[s.fnames[f]] = c.get(s.fnames[f], 0) + 1
        return c

    def state(s):
        return dict(rng=s.rng.getstate(), counts=dict(s.counts), an=s.an, un=s.un, dn=s.dn, parts=dict(s.parts),
                    plog=s.plog.tobytes(), dlog=s.dlog.tobytes(), seen=sorted(s.seen), d4=s.d4.state())

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.counts = dict(st["counts"]); s.d4.restore(st["d4"])
        for _ in range(st["an"]): next(s.agen)
        for _ in range(st["un"]): next(s.ugen)
        for _ in range(st["dn"]): next(s.dgen)
        s.an, s.un, s.dn = st["an"], st["un"], st["dn"]; s.parts.clear(); s.parts.update(st["parts"])
        s.plog = array.array("i"); s.plog.frombytes(st["plog"]); s.dlog = array.array("i"); s.dlog.frombytes(st["dlog"])
        s.seen.clear(); s.seen.update(_rule_tuple(r) for r in st["seen"])


def _rule_tuple(r):
    ab, pi = r
    return tuple(tuple(p) for p in ab), tuple(pi)


def readings(m, data, dev, mb, final, n_fn=None):
    """The DR3 books (apply, explicit twin, recall, scaffolded chain of thought, controls), the explicit aff (the
    execution ceiling of the arm) and phase 4's explicit; K at the end. Contexts rebuilt from fixed seeds at every
    call: a reading does not depend on the earlier ones, on the core or on a resume."""
    data.d4.reset_fill()
    nf = n_fn if n_fn is not None else (D3.N_DEF if final else CURVE_FN)
    p = D3.evaluate(m, data.d4, dev, mb, data.bk, data.unseen, data.pool, data.held, n_fn=nf)
    if not final:
        for b, rec in p.items():
            for k in ("names", "fn"):
                rec.pop(k, None)
            for kind in ("apply", "explicit", "recall", "recall_d", "incontext", "incontext_w", "cot"):
                if kind in rec:
                    rec[kind].pop("items", None); rec[kind].pop("preds", None)
    out = dict(p=p, aff=C2.eval_family(m, data, dev, mb, "aff", None if final else CURVE_AFF),
               e_phase4=RT.eval_e(m, data.d4, dev, mb, None if final else 512))
    if final:
        out["k"] = RT.eval_k(m, data.d4, dev, mb)
    m.train()
    return out


def src_key():
    h = hashlib.sha256()
    for f in SRCS:
        h.update(T.sha256(os.path.join(HERE, f)).encode())
    return h.hexdigest()


def oracle(data, exs):
    """DR2's oracle per book: EX and DEMO both hold 256 functions, so oracle_from_log is called once per book (its
    output is keyed by book size; reviewer, objection 1)."""
    return {b: NB.oracle_from_log([data.bk[b]], data.pool, data.held, exs)[str(len(data.bk[b]))] for b in ("ex", "demo")}


def lines_per_window(data, n=64):
    """Use lines and definitions whole inside a window, on n windows each (a reading for the exposures)."""
    d2 = DataN.__new__(DataN); d2.__dict__.update(data.__dict__); d2.plog = array.array("i"); d2.dlog = array.array("i")
    d2.ugen = D3.use_stream(data.bk, data.pool, 1); d2.dgen = D3.def_stream(data.bk, 3); d2.rng = random.Random(2); d2.un = d2.dn = 0
    for _ in range(n):
        d2._lines(d2.ugen, "un", log="use"); d2._lines(d2.dgen, "dn", log="def")
    return len(d2.plog) / 2 / n, len(d2.dlog) / n


def selftest(data_dir):
    ok = D3.selftest(None) and C6.selftest(torch.device("cpu"))
    data = DataN(data_dir, 0); res = []
    def check(name, c, val=""):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name:<78} {val}")
    check("named digits are tokens 48-57 at the answer positions (3000 lines)", NB.check_tokens(data.d4.enc) == 0)
    check("explicit aff tokens as stage 1", A.check_tokens(data.d4.enc) == 0)
    ok = ok and D3.selftest(data.d4.enc)
    b2, _, p2, h2 = NB.make_books({n for b in data.d4.d.books for n in b} | {n for n, _ in data.d4.d.unseen}
                                  | {n for b in data.d4.pbooks for n in b} | set(data.d4.punseen))
    check("EX is DR2's positive book with DR2's forbidden names", data.bk["ex"] == b2[0])
    for _ in range(250):
        data.batch(MB)
    tot = sum(data.counts.values()); got = {k: round(v / tot, 4) for k, v in data.counts.items()}
    check("shares (4,000 rows): 0.25 / 0.125 / 0.125 / 0.125 / 0.375", got == {"aff": 0.25, "use": 0.125, "def_": 0.125, "e4": 0.125, "replay": 0.375}, got)
    n = len(data.plog) // 2
    check("use lines and definitions are logged", n > 0 and len(data.dlog) > 0, (n, len(data.dlog)))
    ex = data.examples()
    bad = sum(NB.apply_rule(data.rule[nm], x) != y or x not in data.pool[nm] for nm, v in ex.items() for x, y in v)
    check("every logged use is a pool input of its function, with its true output", bad == 0, bad)
    check("no UNDEMO name in the use log", not (set(ex) & set(data.bk["undemo"])))
    dc = data.def_counts()
    check("definitions logged only for DEMO and UNDEMO", set(dc) <= set(data.bk["demo"]) | set(data.bk["undemo"]))
    st = data.state(); nxt = data.batch(8); d2 = DataN(data_dir, 0); d2.restore(st)
    check("restore: the same next batch and the same logs", torch.equal(nxt, d2.batch(8)) and d2.plog[:n] == data.plog[:n]
          and d2.dlog[:len(st["dlog"]) // 4] == data.dlog[:len(st["dlog"]) // 4])
    lpw, dpw = lines_per_window(data)
    rows = STEPS * MB / len(KINDS)
    exp = dict(use_per_window=round(lpw, 1), def_per_window=round(dpw, 1),
               ex=round(rows * lpw * D3.USE_SHARE_EX / D3.N_DEF, 1), demo_uses=round(rows * lpw * (1 - D3.USE_SHARE_EX) / D3.N_DEF, 1),
               defs=round(rows * dpw / (2 * D3.N_DEF), 1))
    check("projected exposures per function (reading): EX and DEMO uses equal, ~350", 300 < exp["ex"] < 400 and abs(exp["ex"] / exp["demo_uses"] - 1) < 0.01, exp)
    orc = oracle(data, data.examples())
    check("oracle per book: EX and DEMO each with its own entry (objection 1)", set(orc) == {"ex", "demo"} and all("ctl_excl_par" in v for v in orc.values()))
    check("lr: constant 3e-4", all(lr_const(i, STEPS) == 3e-4 for i in (0, 100, STEPS - 1)))
    print("SELFTEST (DR3 stage 2)", "PASS" if ok and all(res) else "FAIL")
    return ok and all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--resume", action="store_true"); ap.add_argument("--dry-steps", type=int, default=20)
    ap.add_argument("--core", choices=C6.CORES + C6.STAGE_CORES, required=False, default="hybrid"); ap.add_argument("--seed", type=int, choices=(0, 1), default=0)   # 1: F6_CORES_EM1 (hybrid), F6_MIXED_EM1 (S1_CORES)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.data_dir) else 1)
    if a.run and not C6.stage_registered(a.core, REGISTERED):
        sys.exit("REFUSED: the run is not registered yet")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    S4.lr_at = lr_const
    src_path, src_tag = SRC[a.core]
    if a.seed == 1 and a.core not in S1_CORES:
        sys.exit(f"REFUSED: seed 1 is registered for {', '.join(S1_CORES)} only (F6_CORES_EM1, F6_MIXED_EM1)")
    tag = f"f6c_t2_{a.core}_s{a.seed}" + ("_dry" if a.dry else "")
    run_dir = os.path.join(ROOT, "results", "sparse_capacity", tag); os.makedirs(run_dir, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, tag + ".pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", *[os.path.normpath(os.path.join("benchmarks", "sparse_capacity", f)) for f in SRCS])
    skey = src_key(); data = DataN(a.data_dir, a.seed); arm = C6.arm_for(a.core, S4.ARMS["e2k"])
    m, opt, hws = S4.build_arm(arm, data.d4.V, a.seed, dev)
    opt, kinds = C6.apply_core(m, hws, a.core, a.seed, dev, LR0, bpe=data.d4.d.bpe,
                               table_mult=1.0 if a.core in C6.TABLE_CORES else None)   # lr_mult: the checkpoint's group
    resumed = a.resume and os.path.exists(ckpt_path) and not a.dry
    cap_h = CAP_H[a.core]
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", core=a.core, mixers=kinds, arm="e2k", seed=a.seed, micro_batch=arm["mb"],
               start_from=src_path, git_head=head, pushed=(head == upstream), dirty_sources=dirty.splitlines(), src_key=skey,
               registered=C6.stage_registered(a.core, REGISTERED), steps=STEPS, tokens=STEPS * SEQ * MB, cap_hours=cap_h, kinds_per_8=KINDS, lr=dict(constant=LR0),
               books={b: len(v) for b, v in data.bk.items()}, unseen=len(data.unseen), templates=len(D3.TEMPLATES),
               use_share_ex=D3.USE_SHARE_EX, test_undemo=D3.TEST_UNDEMO, pool=NB.POOL, test_per_fn=NB.TEST_PER_FN,
               curve_every=CURVE_EVERY, curve_fn=CURVE_FN, curve_aff=CURVE_AFF, explicit_test_pairs=A.E_TEST, digit_pos=NB.DIGIT_POS,
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__, python=sys.version.split()[0], cpu=platform.processor())
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if dirty and not a.dry: refuse.append("uncommitted changes in the training sources")
    if not resumed and head != upstream and not a.dry: refuse.append("HEAD is not pushed")
    if NB.check_tokens(data.d4.enc) or A.check_tokens(data.d4.enc): refuse.append("digits are not one token each with this BPE")
    if "3060" not in cfg["gpu"]: refuse.append("not the RTX 3060")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json" if not resumed else f"config_resume_{int(time.time())}.json"), "w"), indent=1)
    key = [tag, skey]
    if resumed:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        if ck["key"] != key:
            sys.exit(f"REFUSED: checkpoint is {ck['key']}")
        start, prev_sec, src_info = ck["step"], ck["wall_sec"], ck["src_info"]
    else:
        ck = torch.load(src_path, map_location="cpu", weights_only=False, mmap=True)
        if ck["key"][0] != src_tag or ck["step"] not in (5500, 8000):
            sys.exit(f"REFUSED: the start checkpoint is {ck['key'][0]} at step {ck['step']}")
        src_info = dict(path=src_path, key=list(ck["key"]), step=ck["step"])
        start, prev_sec = 0, 0.0
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); opt.load_state_dict(ck["opt"])
    if resumed:
        data.restore(ck["data"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"RESUMED at step {start}", flush=True)
    else:
        torch.manual_seed(9200 + a.seed)
    del ck
    print(f"START FROM {src_info}", flush=True)
    def save(i, path=ckpt_path):
        st = dict(model=m.state_dict(), opt=opt.state_dict(), step=i, key=key, data=data.state(), wall_sec=wall(), src_info=src_info,
                  torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    t0 = time.time(); wall = lambda: prev_sec + (time.time() - t0)
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=resumed, git_head=head, src_info=src_info))
    if start == 0 and not a.dry:
        T.emit(log, dict(kind="curve", step=0, **readings(m, data, dev, arm["mb"], False)))
    steps_run = a.dry_steps if a.dry else STEPS; t_ck = time.time(); m.train(); torch.cuda.reset_peak_memory_stats()
    capped = False; i = start - 1                                             # a resume of a finished run keeps its step
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        tot, gn, tm = S4.train_step(m, opt, hws, xy, data.d4.V, i, STEPS, i % 50 == 0 or a.dry, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i)); sys.exit(f"STOP: non-finite at step {i}")
        if i % 50 == 0 or a.dry:
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=LR0, times=tm, counts=dict(data.counts),
                             plog_lines=len(data.plog) // 2, dlog_lines=len(data.dlog), wall_h=wall() / 3600,
                             peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:5d}/{STEPS} loss {tot:.4f} gn {gn:.2f} wall {wall() / 3600:.2f} h", flush=True)
        if not a.dry and (i + 1) % CURVE_EVERY == 0 and i + 1 < STEPS:
            te = time.time(); rd = readings(m, data, dev, arm["mb"], False)
            T.emit(log, dict(kind="curve", step=i + 1, curve_s=time.time() - te, **rd))
            print(f"curve {i + 1}: " + " ".join(f"{b} apply {rd['p'][b]['apply']['acc']:.3f}" for b in ("ex", "demo", "undemo"))
                  + " ".join(f" {b} recall {rd['p'][b]['recall']['acc']:.3f}" for b in ("demo", "undemo"))
                  + f" aff {rd['aff']['acc']:.3f} e4 {rd['e_phase4']['acc']:.3f}", flush=True)
        if not a.dry and time.time() - t_ck > CKPT_MIN * 60:
            save(i + 1); t_ck = time.time()
        if not a.dry and wall() > cap_h * 3600:
            capped = True; T.emit(log, dict(kind="cap", step=i + 1, wall_h=wall() / 3600)); break
    done_steps = i + 1
    if a.dry:
        # the explicit aff of the dry is printed, not gated (the dry is not a measurement)
        t1 = time.time(); aff = C2.eval_family(m, data, dev, arm["mb"], "aff"); t_aff = time.time() - t1
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], False); t_curve = time.time() - t1
        t1 = time.time(); fin = readings(m, data, dev, arm["mb"], True, n_fn=8); t_fin8 = time.time() - t1   # smoke of the final path
        exs = data.examples(); orc = oracle(data, exs)
        for b in ("ex", "demo"):                                             # the final path of the seen-output share
            orc[b]["model_seen_output_share"] = NB.seen_output_share(exs, data.held, fin["p"][b]["names"], fin["p"][b]["apply"]["preds"])
        rec = dict(kind="dry_done", steps=steps_run, core=a.core, aff_full=aff["acc"], aff_digit=aff["digit"], e4=rd["e_phase4"]["acc"],
                   curve={b: {k: rd["p"][b][k]["acc"] for k in ("apply", "explicit", "recall", "cot") if k in rd["p"][b]} for b in ("ex", "demo", "undemo")},
                   aff_full_s=t_aff, curve_s=t_curve, final_smoke_s=t_fin8,
                   final_smoke_k=fin["k"].get("primary") if isinstance(fin.get("k"), dict) else None,
                   oracle_ceiling={b: v["ceiling"] for b, v in orc.items()}, plog_lines=len(data.plog) // 2,
                   smoke_seen_output_share={b: v["model_seen_output_share"] for b, v in orc.items()},
                   smoke_final_keys=sorted(fin["p"]["undemo"]),
                   dlog_lines=len(data.dlog), peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30, wall_h=wall() / 3600)
        T.emit(log, rec); print("DRY DONE", json.dumps(rec)); return
    save(done_steps)
    res = dict(core=a.core, mixers=kinds, seed=a.seed, git_head=head, src_key=skey, registered=C6.stage_registered(a.core, REGISTERED), src_info=src_info, steps=done_steps,
               capped=capped, wall_hours=wall() / 3600, counts=dict(data.counts), parts=dict(data.parts), plog_lines=len(data.plog) // 2,
               dlog_lines=len(data.dlog))
    res.update(readings(m, data, dev, arm["mb"], True))
    exs = data.examples(); res["oracle"] = oracle(data, exs)
    for b in ("ex", "demo"):                                                 # the pair memoriser's signature (DR2's B1)
        rec = res["p"][b]
        res["oracle"][b]["model_seen_output_share"] = NB.seen_output_share(exs, data.held, rec["names"], rec["apply"]["preds"])
    dc = data.def_counts()
    res["def_exposures"] = {b: dict(min=min(dc.get(n, 0) for n in data.bk[b]), mean=sum(dc.get(n, 0) for n in data.bk[b]) / D3.N_DEF)
                            for b in ("demo", "undemo")}
    val = data.d4.ids[data.d4.ntr:data.d4.ntr + T.VAL_TOK + 1]
    res["val"] = T.eval_stream(m, val, data.d4.el, dev, arm["mb"])
    np.save(os.path.join(run_dir, "plog.npy"), np.frombuffer(data.plog.tobytes(), dtype=np.int32))
    np.save(os.path.join(run_dir, "dlog.npy"), np.frombuffer(data.dlog.tobytes(), dtype=np.int32))
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("p", "oracle", "k")})); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
