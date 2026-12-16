#!/usr/bin/env python3
# Sparse Capacity, D-R at D256, the two-stage test (DR2_PROTOCOL.md), stage 2: the named aff books. The verdict is
# computed by sc_dr2_verdict.py from result.json; this script prints numbers.
#
# Starts from a stage-1 checkpoint (the AFF calibration v2 recipe: e2k from aff_calib2.pt, e32k from dr2_t1_e32k.pt;
# model, AdamW state and, for e32k, the host bank) and trains STEPS steps of 16 x 512 tokens on (exact shares, in
# groups of 8 rows): 25% explicit aff lines in three parts (the v2 stream: keeps the execution), 25% named lines
# (sc_dr2_books: positive 256, books 1,024 / 2,048 / 4,096; held digits never seen at their position), 12.5% phase 4's explicit book, 37.5% phase 4's stream as
# replay. Learning rate constant at 3e-4, as stage 1. The trainer logs every named line that lies whole inside a
# training window: the oracle ceiling and the seen items come from what the model was trained on.
#
#   python benchmarks/sparse_capacity/sc_dr2_named.py --selftest --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_dr2_named.py --dry --arm e2k --dry-steps 300 --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_dr2_named.py --run --arm <arm> --seed <s> --data-dir <m0> [--resume]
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

ROOT = T.ROOT
CKPT_DIR = "E:/SiliconLLM_Artifacts/sparse_capacity/dr2"
SRC = {"e2k": ("E:/SiliconLLM_Artifacts/sparse_capacity/aff_calib2/aff_calib2.pt", "aff_calib2"),
       "e32k": ("E:/SiliconLLM_Artifacts/sparse_capacity/dr2/dr2_t1_e32k.pt", "dr2_t1_e32k")}
REGISTERED = True             # set to True only in the commit that registers the run (DR2_PROTOCOL)
SEQ, MB = S4.SEQ, S4.MB
S4_F4_STEPS = 29296           # phase 4's steps (both arms)
STEPS = 5500
CAP_H = {"e2k": 16.0, "e32k": 24.0}       # wall time (reviewer objection 8: the PC is in use meanwhile)
KINDS = ["aff"] * 2 + ["named"] * 2 + ["e4"] + ["replay"] * 3        # per group of 8 rows
LR0 = 3e-4
CURVE_EVERY, CURVE_FN, CURVE_AFF, CKPT_MIN = 1000, 128, 256, {"e2k": 60, "e32k": 180}
SRCS = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
        "sc_rt_train.py", "sc_aff.py", "sc_aff_calib2.py", "sc_dr2_books.py", "sc_dr2_named.py")


def lr_const(i, steps):
    return LR0


class DataN:
    """Phase 4's stream (a fresh seed per stage-2 seed), the v2 explicit aff stream in three parts (same held-out pairs
    as stage 1), the named books, and the log of the named lines trained on. Attributes as C2.eval_family expects
    (d4, tests, seen)."""
    def __init__(s, data_dir, seed):
        s.d4 = S4.Data4(data_dir, 60 + seed)
        s.tests = {"aff": A.test_set("aff")}
        s.parts = {}; s.seen = set()
        s.agen = C2.stream_parts("aff", s.tests["aff"][1], 7400 + seed, s.parts, s.seen)
        d = s.d4.d
        forbidden = ({n for b in d.books for n in b} | {n for n, _ in d.unseen} | {n for b in s.d4.pbooks for n in b}
                     | set(s.d4.punseen))
        s.books, s.unseen, s.pool, s.held = NB.make_books(forbidden)
        s.fnames = [n for b in s.books for n in b]; s.fid = {n: i for i, n in enumerate(s.fnames)}
        s.rule = {n: r for b in s.books for n, r in b.items()}
        s.ngen = NB.named_stream(s.books, s.pool, 6100 + seed)
        s.rng = random.Random(8400 + seed); s.counts = dict(aff=0, named=0, e4=0, replay=0); s.an = s.nn = 0
        s.plog = array.array("i")                                            # pairs (function id, input as an int)

    def _lines(s, gen, attr, log=False):
        out, spans = [], []
        while len(out) < SEQ + 1:
            line = next(gen); t = s.d4.enc(line); spans.append((len(out), len(out) + len(t), line)); out += t
            setattr(s, attr, getattr(s, attr) + 1)
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        if log:
            for a, b, line in spans:
                if a >= off and b <= off + SEQ + 1:                          # the whole line is in the window
                    nm, x = NB.parse(line); s.plog.append(s.fid[nm]); s.plog.append(int(x))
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
                else:
                    rows.append(torch.from_numpy(s._lines(s.ngen, "nn", log=True)))
                s.counts[kd] += 1
        return torch.stack(rows)

    def examples(s):
        ex, a = {}, s.plog
        for j in range(0, len(a), 2):
            nm = s.fnames[a[j]]; x = str(a[j + 1]).zfill(NB.DIG)
            ex.setdefault(nm, []).append((x, NB.apply_rule(s.rule[nm], x)))
        return ex

    def state(s):
        return dict(rng=s.rng.getstate(), counts=dict(s.counts), an=s.an, nn=s.nn, parts=dict(s.parts), plog=s.plog.tobytes(),
                    seen=sorted(s.seen), d4=s.d4.state())

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.counts = dict(st["counts"]); s.d4.restore(st["d4"])
        for _ in range(st["an"]): next(s.agen)
        for _ in range(st["nn"]): next(s.ngen)
        s.an, s.nn = st["an"], st["nn"]; s.parts.clear(); s.parts.update(st["parts"])
        s.plog = array.array("i"); s.plog.frombytes(st["plog"])
        s.seen.clear(); s.seen.update(_rule_tuple(r) for r in st["seen"])


def _rule_tuple(r):
    ab, pi = r
    return tuple(tuple(p) for p in ab), tuple(pi)


def readings(m, data, dev, mb, final, n_fn=None):
    """Named books (held-out; seen too at the end), the explicit aff (the execution ceiling of the arm) and phase 4's
    explicit; K at the end. Contexts rebuilt from fixed seeds at every call: a reading does not depend on the earlier
    ones, on the arm or on a resume."""
    data.d4.reset_fill()
    nf = n_fn if n_fn is not None else (NB.EVAL_FN if final else CURVE_FN)
    p = NB.evaluate(m, data.d4, dev, mb, data.books, data.unseen, data.pool, data.held, n_fn=nf,
                    kinds=("held", "seen") if final else ("held",))
    if not final:
        for rec in p.values():
            rec.pop("names", None) if isinstance(rec, dict) else None
            for kind in ("held", "seen"):
                if isinstance(rec, dict) and kind in rec:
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


def lines_per_window(data, n=64):
    """Named lines whole inside a window, on n windows (a reading for the exposures)."""
    d2 = DataN.__new__(DataN); d2.__dict__.update(data.__dict__); d2.plog = array.array("i")
    d2.ngen = NB.named_stream(data.books, data.pool, 1); d2.rng = random.Random(2); d2.nn = 0
    for _ in range(n):
        d2._lines(d2.ngen, "nn", log=True)
    return len(d2.plog) / 2 / n


def selftest(data_dir):
    ok = NB.selftest(None)
    data = DataN(data_dir, 0); res = []
    def check(name, c, val=""):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name:<78} {val}")
    check("named digits are tokens 48-57 at the answer positions (3000 lines)", NB.check_tokens(data.d4.enc) == 0)
    check("explicit aff tokens as stage 1", A.check_tokens(data.d4.enc) == 0)
    for _ in range(250):
        data.batch(MB)
    tot = sum(data.counts.values()); got = {k: round(v / tot, 3) for k, v in data.counts.items()}
    check("shares (4,000 rows): exactly 0.25 / 0.25 / 0.125 / 0.375", got == {"aff": 0.25, "named": 0.25, "e4": 0.125, "replay": 0.375}, got)
    pt = sum(data.parts.values())
    check(f"explicit parts ({pt} lines): each within 1/3 +- 4 SE", all(abs(v / pt - 1 / 3) < 4 * (2 / 9 / pt) ** .5 for v in data.parts.values()), data.parts)
    n = len(data.plog) // 2
    check("named lines are logged", n > 0, n)
    ex = data.examples()
    bad = sum(NB.apply_rule(data.rule[nm], x) != y or x not in data.pool[nm] for nm, v in ex.items() for x, y in v)
    check("every logged line is a pool input of its function, with its true output", bad == 0, bad)
    keys = data.tests["aff"][1]; g = C2.stream_parts("aff", keys, 7400, {}); seen = {next(g) for _ in range(20000)}
    check("no held-out explicit (rule, input) line in 20,000 stream lines", not ({A.line(r_, "aff", x) for r_, x in keys} & seen))
    st = data.state(); nxt = data.batch(8); d2 = DataN(data_dir, 0); d2.restore(st)
    check("restore: the same next batch, the same log and seen rules", torch.equal(nxt, d2.batch(8)) and d2.plog[:n] == data.plog[:n]
          and d2.seen >= set(_rule_tuple(r) for r in st["seen"]))
    d1 = DataN(data_dir, 1); b0, b1 = DataN(data_dir, 0).batch(8), d1.batch(8)
    check("seed 1 changes the stream order", not torch.equal(b0, b1))
    lpw = lines_per_window(data)
    lines = lpw * STEPS * MB * KINDS.count("named") / len(KINDS)
    exp = {str(len(b)): round(lines * (NB.SHARE_POS if i == 0 else (1 - NB.SHARE_POS) / len(NB.BIG_SIZES)) / len(b), 1)
           for i, b in enumerate(data.books)}
    check("named lines whole per window, and projected exposures per function (reading)", lpw > 0, dict(per_window=round(lpw, 1), exposures=exp))
    check("lr: constant 3e-4", all(lr_const(i, STEPS) == 3e-4 for i in (0, 100, STEPS - 1)))
    print("SELFTEST (DR2 stage 2)", "PASS" if ok and all(res) else "FAIL")
    return ok and all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--resume", action="store_true"); ap.add_argument("--dry-steps", type=int, default=20)
    ap.add_argument("--arm", choices=list(SRC), default="e2k"); ap.add_argument("--seed", type=int, choices=(0, 1), default=0)
    ap.add_argument("--src", default=None, help="dry only: another start checkpoint (e.g. phase 4's e32k, for the host path)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.data_dir) else 1)
    if a.run and not REGISTERED:
        sys.exit("REFUSED: the run is not registered yet")
    if a.src and not a.dry:
        sys.exit("REFUSED: --src is for the dry only")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    S4.lr_at = lr_const
    src_path, src_tag = (a.src, None) if a.src else SRC[a.arm]
    tag = f"dr2_t2_{a.arm}_s{a.seed}" + ("_dry" if a.dry else "")
    run_dir = os.path.join(ROOT, "results", "sparse_capacity", tag); os.makedirs(run_dir, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, tag + ".pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", *[os.path.join("benchmarks", "sparse_capacity", f) for f in SRCS])
    skey = src_key(); data = DataN(a.data_dir, a.seed); arm = S4.ARMS[a.arm]
    m, opt, hws = S4.build_arm(arm, data.d4.V, a.seed, dev)
    resumed = a.resume and os.path.exists(ckpt_path) and not a.dry
    cap_h = CAP_H[a.arm]
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", arm=a.arm, seed=a.seed, bank_on_host=arm["host"], start_from=src_path,
               git_head=head, pushed=(head == upstream), dirty_sources=dirty.splitlines(), src_key=skey, registered=REGISTERED,
               steps=STEPS, tokens=STEPS * SEQ * MB, cap_hours=cap_h, kinds_per_8=KINDS, lr=dict(constant=LR0),
               books=[len(b) for b in data.books], unseen=len(data.unseen), pool=NB.POOL, test_per_fn=NB.TEST_PER_FN,
               share_pos=NB.SHARE_POS, eval_fn=NB.EVAL_FN, curve_every=CURVE_EVERY, curve_fn=CURVE_FN, curve_aff=CURVE_AFF,
               explicit_test_pairs=A.E_TEST, digit_pos=NB.DIGIT_POS, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               python=sys.version.split()[0], cpu=platform.processor())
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
        if src_tag is not None:                                              # a stage-1 checkpoint, finished
            if ck["key"][0] != src_tag or ck["step"] not in (5500, 8000):
                sys.exit(f"REFUSED: the start checkpoint is {ck['key'][0]} at step {ck['step']}")
        # host bank: AdamW's bias correction counts the bank's updates since phase 4 began (reviewer objection 5): 29,296
        # phase-4 steps plus the stage-1 steps; phase 4's own checkpoint (the dry's --src) already counts its 29,296
        host_steps = (S4_F4_STEPS + ck["step"]) if src_tag is not None else ck["step"]
        src_info = dict(path=src_path, key=list(ck.get("key", ck.get("cfg_key", []))), step=ck["step"], host_steps=host_steps)
        start, prev_sec = 0, 0.0
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); opt.load_state_dict(ck["opt"])
    if len(ck.get("host", [])) != len(hws):
        sys.exit(f"REFUSED: the checkpoint has {len(ck.get('host', []))} host banks, the arm {len(hws)}")
    for hw, hs in zip(hws, ck.get("host", [])):
        hw.load_state(hs)
    if resumed:
        data.restore(ck["data"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"RESUMED at step {start}", flush=True)
    else:
        torch.manual_seed(9200 + a.seed)
    del ck
    print(f"START FROM {src_info}", flush=True)
    host_off = src_info["host_steps"] if hws else 0                          # e2k: no host bank, the step only feeds the constant lr
    def save(i, path=ckpt_path):
        m.updater.wait()
        st = dict(model=m.state_dict(), opt=opt.state_dict(), step=i, key=key, data=data.state(), wall_sec=wall(), src_info=src_info,
                  torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), host=[hw.state() for hw in hws])
        torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    t0 = time.time(); wall = lambda: prev_sec + (time.time() - t0)
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=resumed, git_head=head, src_info=src_info))
    if start == 0 and not a.dry:
        T.emit(log, dict(kind="curve", step=0, **readings(m, data, dev, arm["mb"], False)))
    steps_run = a.dry_steps if a.dry else STEPS; t_ck = time.time(); m.train(); torch.cuda.reset_peak_memory_stats()
    capped = False; i = start - 1
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        tot, gn, tm = S4.train_step(m, opt, hws, xy, data.d4.V, i + host_off, STEPS, i % 50 == 0 or a.dry, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i)); sys.exit(f"STOP: non-finite at step {i}")
        if i % 50 == 0 or a.dry:
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=LR0, times=tm, counts=dict(data.counts),
                             plog_lines=len(data.plog) // 2, wall_h=wall() / 3600, peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:5d}/{STEPS} loss {tot:.4f} gn {gn:.2f} wall {wall() / 3600:.2f} h", flush=True)
        if not a.dry and (i + 1) % CURVE_EVERY == 0 and i + 1 < STEPS:
            te = time.time(); rd = readings(m, data, dev, arm["mb"], False)
            T.emit(log, dict(kind="curve", step=i + 1, curve_s=time.time() - te, **rd))
            print(f"curve {i + 1}: " + " ".join(f"{b} {rd['p'][b]['held']['acc']:.3f}" for b in rd["p"] if b != "unseen")
                  + f" aff {rd['aff']['acc']:.3f} e4 {rd['e_phase4']['acc']:.3f}", flush=True)
        if not a.dry and time.time() - t_ck > CKPT_MIN[a.arm] * 60:
            save(i + 1); t_ck = time.time()
        if not a.dry and wall() > cap_h * 3600:
            capped = True; T.emit(log, dict(kind="cap", step=i + 1, wall_h=wall() / 3600)); break
    done_steps = i + 1
    if a.dry:
        # DR2_PROTOCOL section 4: the gate of the dry is the explicit aff on all 2,048 held-out pairs (>= 0.5)
        t1 = time.time(); aff = C2.eval_family(m, data, dev, arm["mb"], "aff"); t_aff = time.time() - t1
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], False); t_curve = time.time() - t1
        t1 = time.time(); fin = readings(m, data, dev, arm["mb"], True, n_fn=8); t_fin8 = time.time() - t1   # smoke of the final path
        exs = data.examples(); orc = NB.oracle_from_log(data.books, data.pool, data.held, exs)
        for bk in data.books:                                                # the final path of the seen-output share (B1)
            fr = fin["p"][str(len(bk))]
            orc[str(len(bk))]["model_seen_output_share"] = NB.seen_output_share(exs, data.held, fr["names"], fr["held"]["preds"])
        rec = dict(kind="dry_done", steps=steps_run, aff_full=aff["acc"], aff_digit=aff["digit"], e4=rd["e_phase4"]["acc"],
                   curve_p_held={b: v["held"]["acc"] for b, v in rd["p"].items() if "held" in v}, aff_full_s=t_aff, curve_s=t_curve,
                   final_smoke_s=t_fin8, final_smoke_k=fin["k"].get("primary") if isinstance(fin.get("k"), dict) else None,
                   oracle_ceiling={b: v["ceiling"] for b, v in orc.items()}, plog_lines=len(data.plog) // 2,
                   smoke_seen_output_share={b: v["model_seen_output_share"] for b, v in orc.items()},
                   ctl_excl_par={b: v["ctl_excl_par"]["digit"] for b, v in orc.items()},
                   peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30, wall_h=wall() / 3600)
        if hws:                                                              # the host checkpoint round trip
            tmp = ckpt_path + ".dry"; save(steps_run, tmp)
            before = [getattr(hw, d)[w].clone() for hw in hws for d in ("p", "m", "v") for w in ("Wg", "Wu", "Wd")]
            ck2 = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)
            for hw, hs in zip(hws, ck2["host"]):
                hw.load_state(hs)
            after = [getattr(hw, d)[w] for hw in hws for d in ("p", "m", "v") for w in ("Wg", "Wu", "Wd")]
            rec["ckpt_roundtrip_maxabs"] = max(float((u - v).abs().max()) for u, v in zip(before, after)); del ck2; os.remove(tmp)
        T.emit(log, rec); print("DRY DONE", json.dumps(rec)); return
    save(done_steps)
    res = dict(arm=a.arm, seed=a.seed, git_head=head, src_key=skey, registered=REGISTERED, src_info=src_info, steps=done_steps,
               capped=capped, wall_hours=wall() / 3600, counts=dict(data.counts), parts=dict(data.parts), plog_lines=len(data.plog) // 2)
    res.update(readings(m, data, dev, arm["mb"], True))
    exs = data.examples(); res["oracle"] = NB.oracle_from_log(data.books, data.pool, data.held, exs)
    for b in data.books:                                                     # B1: the pair memoriser's signature, per book
        rec = res["p"][str(len(b))]
        res["oracle"][str(len(b))]["model_seen_output_share"] = NB.seen_output_share(exs, data.held, rec["names"], rec["held"]["preds"])
    val = data.d4.ids[data.d4.ntr:data.d4.ntr + T.VAL_TOK + 1]
    res["val"] = T.eval_stream(m, val, data.d4.el, dev, arm["mb"])
    np.save(os.path.join(run_dir, "plog.npy"), np.frombuffer(data.plog.tobytes(), dtype=np.int32))
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k not in ("p", "oracle", "k")})); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
