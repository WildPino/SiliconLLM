#!/usr/bin/env python3
# Sparse Capacity, the run that hosts the large-procedure-book probe of D-R. Protocol:
# docs/research/SPARSE_CAPACITY/DR_PROC_BIG_PROTOCOL.md (section 5). The verdict is computed by sc_dr_verdict.py.
#
# Phase 4's arms, model, recipe and shares (sc4_train: same core, product-key router, expert maths, AdamW, lr schedule,
# 240 M tokens, 16 x 512 tokens per step, K 4%, P 12%, explicit 4%), with the probe's stream in place of phase 4's P:
#   - P: sc_proc_big's named books (positive 512, then 2,048 to 32,768 unique functions), inputs from each pool of 16;
#   - explicit: sc_proc_big's explicit book (the rule written in the call), held-out (rule, input) pairs never trained.
# The trainer logs every named line that lies whole inside a training window (function, input): the oracle ceiling and
# the "seen" items are computed from what the model was actually trained on.
# Pause: when the file PAUSE exists, the run saves its checkpoint at the end of the step and exits with code 3 (the
# chain waits for the file to go and resumes). A resume needs the same arm, seed and training sources (sha256).
#
#   python benchmarks/sparse_capacity/sc_dr_train.py --selftest --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_dr_train.py --dry --arm <arm> --data-dir <m0> [--dry-final]
#   python benchmarks/sparse_capacity/sc_dr_train.py --run --arm <arm> --seed <s> --data-dir <m0> [--resume]
import argparse, array, hashlib, json, math, os, platform, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_model as SM      # noqa: E402
import sc2_train as T       # noqa: E402
import sc4_model as M4      # noqa: E402
import sc4_train as S4      # noqa: E402
import sc4_adamw as KA      # noqa: E402
import sc_proc as PP        # noqa: E402
import sc_proc_big as PB    # noqa: E402
import sc_rt_train as RT    # noqa: E402

ROOT = T.ROOT
CKPT_ROOT = "E:/SiliconLLM_Artifacts/sparse_capacity/dr"
PAUSE = os.path.join(CKPT_ROOT, "PAUSE")
REGISTERED = True             # set to True only in the commit that registers the run
ARMS = {k: S4.ARMS[k] for k in ("e2k", "e8k", "e32k")}
SEQ, MB, TOKENS = S4.SEQ, S4.MB, S4.TOKENS
S_K, S_P, S_E = S4.S_K, S4.S_P, S4.S_E
CURVE_EVERY = S4.CURVE_EVERY
CURVE_FN, CURVE_E = 128, 256  # curve readings: the first 128 functions of each frozen sample (held-out only), 256 explicit
SRCS = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
        "sc_proc_big.py", "sc_rt_train.py", "sc_dr_train.py", os.path.join("csrc", "adamw_tern.c"))


class DataDR:
    """Phase 2's code windows and K book (sc2_train.Data), the probe's named and explicit streams, and the log of the
    named lines trained on. Attribute names as the readings of sc_rt_train expect (d, enc, ...)."""
    def __init__(s, data_dir, seed):
        s.d = T.Data(data_dir, 5000 + seed)
        s.V = s.d.V; s.el = s.d.el; s.enc = s.d.enc; s.ids = s.d.ids; s.ntr = s.d.ntr; s.p62 = s.d.p62; s.ts_sha = s.d.ts_sha
        old, oldu, _ = PP.make_pbooks()
        forbidden = ({n for b in s.d.books for n in b} | {n for n, _ in s.d.unseen} | {n for b in old for n in b} | set(oldu))
        s.books, s.unseen, s.pool, s.held = PB.make_books(forbidden)
        s.fnames = [n for b in s.books for n in b]; s.fid = {n: i for i, n in enumerate(s.fnames)}
        s.etest, s.ekeys = PB.e_test_set()
        s.pgen = PB.named_stream(s.books, s.pool, 6000 + seed); s.egen = PB.e_stream(s.ekeys, 6500 + seed)
        s.rng = random.Random(8000 + seed); s.counts = dict(c=0, k=0, p=0, e=0); s.pn = s.en = 0
        s.plog = array.array("i")                                            # pairs (function id, input as an int)

    def _lines(s, gen, attr, log=False):
        out, spans = [], []
        while len(out) < SEQ + 1:
            line = next(gen); t = s.enc(line); spans.append((len(out), len(out) + len(t), line)); out += t
            setattr(s, attr, getattr(s, attr) + 1)
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        if log:
            for a, b, line in spans:
                if a >= off and b <= off + SEQ + 1:                          # the whole line is in the window
                    nm, x = parse_named(line); s.plog.append(s.fid[nm]); s.plog.append(int(x))
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def batch(s, n):
        rows = []
        for _ in range(n):
            u = s.rng.random()
            if u < S_K: rows.append(s.d.k_seq()); s.counts["k"] += 1
            elif u < S_K + S_P: rows.append(s._lines(s.pgen, "pn", log=True)); s.counts["p"] += 1
            elif u < S_K + S_P + S_E: rows.append(s._lines(s.egen, "en")); s.counts["e"] += 1
            else: rows.append(s.d.code_seq()); s.counts["c"] += 1
        return torch.from_numpy(np.stack(rows))

    def examples(s):
        """{name: [(input, output), ...]} of the named lines trained on, for the oracle ceiling and the seen items."""
        ex, a = {}, s.plog
        for j in range(0, len(a), 2):
            nm = s.fnames[a[j]]; x = str(a[j + 1]).zfill(PB.DIG)
            ex.setdefault(nm, []).append((x, PB.apply_rule(rule_of(s, nm), x)))
        return ex

    def state(s):
        return dict(rng=s.rng.getstate(), drng=s.d.rng.getstate(), nrng=s.d.nrng.bit_generator.state, pn=s.pn, en=s.en,
                    counts=dict(s.counts), plog=s.plog.tobytes())

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.d.rng.setstate(st["drng"]); s.d.nrng.bit_generator.state = st["nrng"]
        for _ in range(st["pn"]): next(s.pgen)
        for _ in range(st["en"]): next(s.egen)
        s.pn, s.en, s.counts = st["pn"], st["en"], dict(st["counts"])
        s.plog = array.array("i"); s.plog.frombytes(st["plog"])


def parse_named(line):
    nm = line[len("assert f_"):line.index("(")]
    return nm, line.split('("')[1][:2 * PB.DIG - 1].replace(" ", "")


def rule_of(data, nm):
    for b in data.books:
        if nm in b:
            return b[nm]
    raise KeyError(nm)


def readings(m, data, dev, final, mb):
    """P (all six books; held-out and seen at the end, held-out on the first CURVE_FN functions at a curve), the
    explicit book of this family, and K at the end (phase 2's book, sc_rt_train.eval_k). Contexts are rebuilt from fixed
    seeds at every call: a reading does not depend on the earlier ones, on the arm, or on a resume."""
    p = PB.evaluate(m, data, dev, mb, data.books, data.unseen, data.pool, data.held,
                    n_fn=PB.EVAL_FN if final else CURVE_FN, kinds=("held", "seen") if final else ("held",))
    if not final:
        for rec in p.values():
            for kind in ("held", "seen"):
                if isinstance(rec, dict) and kind in rec:
                    rec[kind].pop("items", None)
    out = dict(p=p, e=PB.eval_explicit(m, data, dev, mb, data.etest, data.ekeys, None if final else CURVE_E))
    if final:
        out["k"] = RT.eval_k(m, data, dev, mb)
    return out


def src_key():
    h = hashlib.sha256()
    for f in SRCS:
        h.update(T.sha256(os.path.join(HERE, f)).encode())
    return h.hexdigest()


def proc_mem():
    try:
        import sc4_memprof as MP
        c = MP.counters(); return dict(private_gb=c["private_gb"], ws_gb=c["ws_gb"], peak_ws_gb=c["peak_ws_gb"],
                                       peak_private_gb=c["peak_private_gb"], threads=c["threads"])
    except Exception as e:                                                   # not on Windows
        return dict(error=str(e))


def selftest(dev, data_dir):
    ok = PB.selftest()
    data = DataDR(data_dir, 0); res = []
    def check(name, c, val=""):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name:<78} {val}")
    for _ in range(400):
        data.batch(MB)
    n = len(data.plog) // 2
    check("named lines are logged (400 batches)", n > 0, n)
    ex = data.examples(); bad = sum(PB.apply_rule(rule_of(data, nm), x) != y or x not in data.pool[nm] for nm, v in ex.items() for x, y in v)
    check("every logged line is a pool input of its function, with its true output", bad == 0, bad)
    st = data.state(); nxt = data.batch(4)
    d2 = DataDR(data_dir, 0); d2.restore(st); nxt2 = d2.batch(4)
    check("restore: the same next batches and the same log", torch.equal(nxt, nxt2) and d2.plog[:len(st["plog"]) // 4] == data.plog[:len(st["plog"]) // 4])
    check("the probe's digits are one token each with this BPE", PB.check_tokens(data.enc) == 0)
    print("SELFTEST (D-R host run)", "PASS" if ok and all(res) else "FAIL")
    return ok and all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--arm", choices=list(ARMS), default="e2k"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", required=True); ap.add_argument("--dry-steps", type=int, default=30)
    ap.add_argument("--dry-final", action="store_true", help="dry: also time the final readings")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sparse_capacity")); ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if a.selftest:
        sys.exit(0 if selftest(dev, a.data_dir) else 1)
    if a.run and not REGISTERED:
        sys.exit("REFUSED: the run is not registered yet")
    arm = ARMS[a.arm]; steps = TOKENS // (SEQ * MB)
    tag = f"dr_{a.arm}_s{a.seed}" + ("_dry" if a.dry else "")
    run_dir = os.path.join(a.out, tag); ckpt_dir = os.path.join(CKPT_ROOT, tag)
    os.makedirs(run_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "last.pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", *[os.path.join("benchmarks", "sparse_capacity", f) for f in SRCS])
    skey = src_key()
    data = DataDR(a.data_dir, a.seed)
    m, opt, hws = S4.build_arm(arm, data.V, a.seed, dev)
    cnt = M4.counts(m)
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", arm=a.arm, seed=a.seed, git_head=head,
               pushed=(head == upstream), dirty_sources=dirty.splitlines(), src_key=skey, registered=REGISTERED,
               python=sys.version.split()[0], torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
               cpu=platform.processor(), E=arm["E"], bank_on_host=arm["host"], params=cnt,
               host_bytes=sum(hw.nbytes()["host"] for hw in hws), router="product keys, n1 x n2 = %d x %d" % M4.pk_shape(arm["E"]),
               k=SM.ACTIVE // SM.H_EXP, micro_batch=arm["mb"], accum=MB // arm["mb"], tokens=steps * SEQ * MB, steps=steps,
               lr=T.LR, warmup=T.WARMUP, lr_floor=T.LR_FLOOR, wd=T.WD, betas=T.BETAS, eps=KA.EPS, clip=T.CLIP,
               shares=dict(k=S_K, p=S_P, e=S_E), p_books=[len(b) for b in data.books], p_share_positive=PB.SHARE_POS,
               p_pool=PB.POOL, p_test_per_fn=PB.TEST_PER_FN, eval_fn=PB.EVAL_FN, curve_fn=CURVE_FN, pause_file=PAUSE,
               updater="one persistent worker (sc4_host.Updater)", ckpt_load="mmap",
               data_dir=a.data_dir, ts_sha256_first256MiB=data.ts_sha, threads=S4.NTHR)
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if dirty and not a.dry: refuse.append("uncommitted changes in the training sources")
    if "3060" not in cfg["gpu"]: refuse.append("not the RTX 3060")
    if PB.check_tokens(data.enc): refuse.append("probe digits are not one token each with this BPE")
    start, prev_sec, blocks, blk = 0, 0.0, [], []
    torch.manual_seed(9000 + a.seed)
    resumed = a.resume and os.path.exists(ckpt_path) and not a.dry
    if not resumed and head != upstream and not a.dry: refuse.append("HEAD is not pushed")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json" if not resumed else f"config_resume_{int(time.time())}.json"), "w"), indent=1, default=str)
    if resumed:
        ck = S4.load_ckpt(ckpt_path, m, opt, hws, data, dev)
        if ck["cfg_key"] != [a.arm, a.seed, skey]:
            sys.exit(f"REFUSED: checkpoint is {ck['cfg_key']}")
        start, prev_sec = ck["step"], ck["train_sec"]; print(f"RESUMED at step {start}", flush=True)
        blocks, blk = list(ck["extra"].get("blocks", [])), list(ck["extra"].get("blk", [])); del ck
    steps_run = a.dry_steps if a.dry else steps
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=bool(start), git_head=head, mem=proc_mem()))
    val = data.ids[data.ntr:data.ntr + T.VAL_TOK + 1]; curve_val = val[:T.VAL_CURVE_TOK + 1]
    if start == 0 and not a.dry:
        T.emit(log, dict(kind="curve", step=0, bpb=T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"], **readings(m, data, dev, False, arm["mb"])))
    t0 = time.time(); t_ck = time.time(); train_sec = lambda: prev_sec + (time.time() - t0)
    t_win, i_win, eval_win = time.time(), start, 0.0
    torch.cuda.reset_peak_memory_stats(); m.train()
    key = [a.arm, a.seed, skey]
    def save(i):
        S4.save_ckpt(ckpt_path, m, opt, hws, i, data, key, train_sec(), dict(blocks=blocks, blk=blk))
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        timed = (i % S4.TIME_EVERY == 0) or a.dry
        tot, gn, tm = S4.train_step(m, opt, hws, xy, data.V, i, steps, timed, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i, loss=tot, gnorm=gn)); sys.exit(f"STOP: non-finite at step {i}")
        blk.append(tot)
        if len(blk) == S4.SPIKE[0]:
            bm = float(np.mean(blk)); blk = []
            if i + 1 > S4.SPIKE_FROM + S4.SPIKE[0] and blocks and bm > min(blocks) + S4.SPIKE[1]:
                T.emit(log, dict(kind="stop", why="spike", step=i, block_mean=bm, best=min(blocks)))
                sys.exit(f"STOP: loss spike at step {i} ({bm:.4f} against the best block {min(blocks):.4f})")
            blocks.append(bm)
        if timed:
            now = time.time()
            win = dict(steps=i - i_win, sec=now - t_win - eval_win,
                       tok_s=(i - i_win) * SEQ * MB / max(1e-9, now - t_win - eval_win)) if i > i_win else None
            t_win, i_win, eval_win = now, i, 0.0
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=S4.lr_at(i, steps), times=tm, host=dict(m.updater.last),
                             window=win, counts=dict(data.counts), plog_lines=len(data.plog) // 2, mem=proc_mem(),
                             peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:6d}/{steps} loss {tot:.4f} gn {gn:.2f}" + (f" tok/s {win['tok_s']:.0f}" if win else ""), flush=True)
        if not a.dry and ((i + 1) % CURVE_EVERY == 0 or i == steps - 1):
            te = time.time()
            us_ = T.expert_usage(m, val, dev, arm["mb"], S4.EFF_TOK)
            T.emit(log, dict(kind="curve", step=i + 1, bpb=T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"],
                             eff_min=us_["eff_min"], eff_by_layer=us_["eff_by_layer"], used_min=us_["used_min"],
                             curve_s=time.time() - te, **readings(m, data, dev, False, arm["mb"])))
            m.train(); eval_win += time.time() - te
            if i + 1 >= S4.SPIKE_FROM and us_["eff_min"] < S4.EFF_MIN:
                T.emit(log, dict(kind="stop", why="dead_bank", step=i + 1, eff_min=us_["eff_min"]))
                sys.exit(f"STOP (VOID): expert usage eff_min {us_['eff_min']:.3f} < {S4.EFF_MIN} at step {i + 1}")
        if not a.dry and (time.time() - t_ck > S4.CKPT_MIN[arm["host"]] * 60 or i == steps - 1):
            te = time.time(); save(i + 1); t_ck = time.time(); eval_win += t_ck - te
        if not a.dry and os.path.exists(PAUSE) and i < steps - 1:
            save(i + 1); T.emit(log, dict(kind="pause", step=i + 1, time=time.time()))
            print(f"PAUSED at step {i + 1} (checkpoint saved; remove {PAUSE} and resume)", flush=True); sys.exit(3)
    if a.dry:
        rec = dict(kind="dry_done")
        t1 = time.time(); rec["curve_bpb"] = T.eval_stream(m, curve_val, data.el, dev, arm["mb"])["bpb"]
        us_ = T.expert_usage(m, val, dev, arm["mb"], S4.EFF_TOK); rd = readings(m, data, dev, False, arm["mb"]); rec["curve_s"] = time.time() - t1
        rec["mem_after_curve"] = proc_mem()
        if a.dry_final:
            t1 = time.time(); fin = readings(m, data, dev, True, arm["mb"]); rec["final_readings_s"] = time.time() - t1
            rec["final_p_acc"] = {k: v.get("held", {}).get("acc", v.get("acc")) for k, v in fin["p"].items()}
            rec["mem_after_final"] = proc_mem()
        t1 = time.time(); save(steps_run); rec["ckpt_save_s"] = time.time() - t1; rec["ckpt_gb"] = os.path.getsize(ckpt_path) / 2**30
        m.updater.wait()
        before = [p.detach().clone() for p in m.parameters()] + [getattr(hw, d)["Wd"].clone() for hw in hws for d in ("p", "m", "v")]
        plog0 = data.plog.tobytes()
        t1 = time.time(); S4.load_ckpt(ckpt_path, m, opt, hws, data, dev); rec["ckpt_load_s"] = time.time() - t1
        after = [p.detach() for p in m.parameters()] + [getattr(hw, d)["Wd"] for hw in hws for d in ("p", "m", "v")]
        rec["ckpt_roundtrip_maxabs"] = max(float((u.cpu() - v.cpu()).abs().max()) for u, v in zip(before, after))
        rec["plog_roundtrip"] = data.plog.tobytes() == plog0
        rec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30; rec["mem_end"] = proc_mem()
        rec["curve_p_held"] = {k: v["held"]["acc"] for k, v in rd["p"].items() if "held" in v}
        T.emit(log, rec); print("DRY DONE", json.dumps(rec)); os.remove(ckpt_path); return
    res = dict(arm=a.arm, seed=a.seed, git_head=head, src_key=skey, steps=steps, registered=REGISTERED,
               train_hours=train_sec() / 3600, counts=dict(data.counts))
    mb = arm["mb"]
    res["val"] = T.eval_stream(m, val, data.el, dev, mb, temps=T.TEMPS)
    if data.p62 is not None:
        res["p62"] = T.eval_stream(m, data.p62, data.el, dev, mb)
    res["usage"] = S4.usage(m, val, dev, mb)
    res.update(readings(m, data, dev, True, mb))
    res["oracle"] = PB.oracle_from_log(data.books, data.pool, data.held, data.examples())
    np.save(os.path.join(run_dir, "plog.npy"), np.frombuffer(data.plog.tobytes(), dtype=np.int32))
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("p", "oracle")})); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
