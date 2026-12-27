#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: the explicit calibration v2 (AFF_CALIB2_PROTOCOL.md). The verdict is computed by
# sc_aff_verdict2.py from result.json; this script prints numbers.
#
# The recipe of sc_aff_calib.py (AFF_CALIB_PROTOCOL.md) with one change: the aff lines come in three parts, as in the
# mechanism test's amendment 1 (ATTN_MECH_PROTOCOL.md section 9). Each aff line is, uniformly, the rule with b = 0
# (y = a x), with a = 1 (y = x + b) or the full rule; the test is full rules only, as before. aff only: its two rows of
# every 8 take the two rows affperm had (affperm would halve the full-rule exposure, as the mechanism test's reviewer
# objected). Resumes phase 4's e2k s0 (final checkpoint, step 29,296: model and AdamW state) and trains STEPS more
# steps of 16 x 512 tokens on (exact shares, in groups of 8 rows): 50% aff lines in three parts, 12.5% phase 4's
# explicit book and 37.5% phase 4's own stream as replay. Learning rate constant at 3e-4. Cap: CAP_H hours of wall
# time; at the cap the run stops and takes its final readings where it is.
#
#   python benchmarks/sparse_capacity/sc_aff_calib2.py --selftest --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_aff_calib2.py --dry --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_aff_calib2.py --run --data-dir <m0> [--resume]
#
# DR2_PROTOCOL.md, stage 1 (2026-12-16): --arm e32k runs the same recipe from phase 4's e32k s0 (bank on the host,
# sc4_host), tag dr2_t1_e32k, cap 24 h; --steps 8000 --resume is the one extension of the NOT YET rule (cap 34 h of
# wall time in all), with its result in result_8000.json. The host bank's AdamW step continues from phase 4's 29,296.
# --arm e2k (the default) is the run of AFF_CALIB2_PROTOCOL.md, unchanged.
# F6_CORES_PROTOCOL.md (phase 6 core choice): --arm f6_hybrid | f6_attn | f6_m2h runs the same recipe from that core's
# text run (f6c_<core>_e2k_s0, sc4_train --core), e2k on the GPU, the f6 optimizer grouping, tag f6c_t1_<core>.
import argparse, hashlib, json, math, os, platform, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_train as T       # noqa: E402
import sc4_train as S4      # noqa: E402
import sc_rt_train as RT    # noqa: E402
import sc_aff as A          # noqa: E402
import sc6_cores as C6      # noqa: E402

ROOT = T.ROOT
F4_CKPT = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e2k_s0/last.pt"
CKPT_DIR = "E:/SiliconLLM_Artifacts/sparse_capacity/aff_calib2"
ARM_RUN = {"e2k": dict(f4=F4_CKPT, ckpt_dir=CKPT_DIR, tag="aff_calib2", cap={5500: 11.0}, ckpt_min=60),
           "e32k": dict(f4="E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e32k_s0/last.pt",
                        ckpt_dir="E:/SiliconLLM_Artifacts/sparse_capacity/dr2", tag="dr2_t1_e32k",
                        cap={5500: 24.0, 8000: 34.0}, ckpt_min=180),
           **{f"f6_{c}": dict(f4=f"{C6.CKPT_ROOT}/f6c_{c}_e2k_s0/last.pt", ckpt_dir=C6.CKPT_ROOT, tag=f"f6c_t1_{c}",
                              cap={5500: 12.0 if c in ("hybrid", "hybrid_mixed") else 6.0}, ckpt_min=60, core=c)
              for c in C6.CORES + C6.STAGE_CORES}}           # hybrid_engram2, hybrid_mixed: F6_MIXED_PROTOCOL (stage 1)
REGISTERED = True             # set to True only in the commit that registers the run (e2k: AFF_CALIB2_PROTOCOL)
REGISTERED_E32K = True        # DR2_PROTOCOL stage 1: set to True only in the commit that registers DR2
REGISTERED_F6C = True         # F6_CORES_PROTOCOL registered (hybrid_engram: C6.REGISTERED_ENGRAM, F6_ENGRAM_PROTOCOL)
F4_STEPS = 29296
SEQ, MB = S4.SEQ, S4.MB
STEPS, CAP_H = 5500, 11.0
FAMS = ("aff",)
PARTS = ("mul", "add", "full")   # per aff line, uniform: b = 0 | a = 1 | the full rule
SHARE = {"aff": 0.5, "e4": 0.125}   # the rest (0.375): phase 4's stream (replay)
DIGIT_POS = (1, 3, 5, 7)          # answer tokens: '"' d ' ' d ' ' d ' ' d '"' '\n'
LR0 = 3e-4                    # constant: phase 4's final value (the two pilots, AFF_CALIB_PROTOCOL.md section 2)
CURVE_EVERY, CURVE_N, CKPT_MIN = 500, 256, 60
SRCS = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
        "sc_rt_train.py", "sc_aff.py", "sc_aff_calib2.py", "sc6_cores.py", "sc_attn_mech.py", "../phase55/phase55_ssm.py", "sc6_engram.py", "sc6_scan_triton.py")


def lr_calib(i, steps):
    return LR0


def part_rule(rule, part):
    """As sc_attn_mech.part_rule (amendment 1): with a and b uniform, y = a x + b (mod 10) is uniform given any subset of
    (a, x, b) without both x and b; with b = 0 the answer already depends on x alone."""
    ab, pi = rule
    if part == "mul":
        ab = tuple((a, 0) for a, _ in ab)
    elif part == "add":
        ab = tuple((1, b) for _, b in ab)
    return ab, pi


def stream_parts(fam, keys, seed, counts, seen=None):
    """sc_aff.stream with each line one of PARTS of a random rule; the held-out (rule, input) pairs are excluded after
    the transformation, as sc_aff.stream excludes them. seen: the test rules the stream emits (with another input), for
    the reading on test pairs whose rule never appeared in training (reviewer, objection 5)."""
    rng = random.Random(seed); test_rules = {r for r, _ in keys}
    while True:
        rule, x = A.random_rule(rng, fam), A.rand_digits(rng)
        part = PARTS[rng.randrange(len(PARTS))]; rule = part_rule(rule, part)
        if (rule, x) not in keys:
            counts[part] = counts.get(part, 0) + 1
            if seen is not None and rule in test_rules:
                seen.add(rule)
            yield A.line(rule, fam, x)


class DataA:
    """Phase 4's stream (sc4_train.Data4, a fresh seed: replay of the distribution, not of the same lines) plus the two
    affine families. Attribute names as the phase-4 readings expect (etest, efill, ...) via the wrapped Data4."""
    def __init__(s, data_dir):
        s.d4 = S4.Data4(data_dir, 50)
        s.tests = {f: A.test_set(f) for f in FAMS}
        s.parts = {}; s.seen = set()
        s.gens = {f: stream_parts(f, s.tests[f][1], 7300 + i, s.parts, s.seen) for i, f in enumerate(FAMS)}
        s.rng = random.Random(8300); s.counts = {f: 0 for f in FAMS}; s.counts["e4"] = 0; s.counts["replay"] = 0
        s.lines = {f: 0 for f in FAMS}

    def _lines(s, f):
        out = []
        while len(out) < SEQ + 1:
            out += s.d4.enc(next(s.gens[f])); s.lines[f] += 1
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def batch(s, n):
        """Exact shares: every group of 8 rows holds four aff rows, one of phase 4's explicit book and three of phase 4's
        stream, in a random order."""
        assert n % 8 == 0
        rows = []
        for _ in range(n // 8):
            kinds = ["aff"] * 4 + ["e4"] + ["replay"] * 3; s.rng.shuffle(kinds)
            for kd in kinds:
                if kd == "replay":
                    rows.append(s.d4.batch(1)[0])
                elif kd == "e4":
                    rows.append(torch.from_numpy(s.d4._lines(s.d4.egen, "en")))
                else:
                    rows.append(torch.from_numpy(s._lines(kd)))
                s.counts[kd] += 1
        return torch.stack(rows)

    def state(s):
        return dict(rng=s.rng.getstate(), counts=dict(s.counts), lines=dict(s.lines), parts=dict(s.parts), d4=s.d4.state())

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.counts = dict(st["counts"]); s.d4.restore(st["d4"])
        for f in FAMS:
            for _ in range(st["lines"][f]):
                next(s.gens[f])
        s.lines = dict(st["lines"]); s.parts.clear(); s.parts.update(st["parts"])


def eval_family(m, data, dev, mb, f, n=None):
    """Exact match (all answer tokens greedy) and token accuracy on held-out (rule, input) pairs of family f; contexts
    from the family's stream with a fixed seed. Controls: copy of the input; the model with another test rule's name
    in the call, scored against the true answer (does it read the name?)."""
    tests = data.tests[f][0] if n is None else data.tests[f][0][:n]
    fg = A.stream(f, data.tests[f][1], A.FILL_SEED); rng = random.Random(11)
    items, wrong, copy = [], [], []
    for rule, x in tests:
        y = A.apply_rule(rule, x); ans = data.d4.enc(A.p_answer(y)); ctx = RT.fill(data.d4, fg, SEQ + 1)
        items.append((ctx + data.d4.enc(A.e_prefix(rule, f, x)), ans))
        other = rule
        while other == rule:
            other = tests[rng.randrange(len(tests))][0]
        wrong.append((ctx + data.d4.enc(A.e_prefix(other, f, x)), ans)); copy.append(x == y)
    ok = T.score_items(m, items, dev, mb)                                     # the registered exact: every answer token
    dg = score_digits(m, items, dev, mb); dw = score_digits(m, wrong, dev, mb)  # readings per position (v2)
    new = [o for (rule, _), o in zip(tests, ok) if rule not in data.seen]     # test rules the stream never emitted
    return dict(acc=float(np.mean(ok)), n=len(ok), tok_acc=float(np.mean(RT.score_tokens(m, items, dev, mb))),
                ctl_wrong_name=float(np.mean(T.score_items(m, wrong, dev, mb))),
                base_y_eq_x=float(np.mean(copy)),                             # share of test pairs with y == x (not a model reading)
                acc_unseen_rule=float(np.mean(new)) if new else None, n_unseen_rule=len(new),
                digit=[round(float(v), 4) for v in np.mean(dg, 0)], ctl_wrong_name_digit=[round(float(v), 4) for v in np.mean(dw, 0)])


def score_digits(model, items, dev, mb):
    """Per item, the four answer digits right or not (teacher-forced argmax, as T.score_items): a reading per position,
    not a condition."""
    model.eval(); out = []
    for i in range(0, len(items), mb):
        ch = items[i:i + mb]; rows, spans = [], []
        for ctx, ans in ch:
            seq = (ctx + ans)[-(SEQ + 1):]; assert len(seq) == SEQ + 1
            rows.append(seq); spans.append(SEQ + 1 - len(ans))
        xy = torch.tensor(rows, device=dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16):
            lg, _ = model(xy[:, :-1])
        pred = lg.argmax(-1)
        for j, a0 in enumerate(spans):
            out.append([bool(pred[j, a0 + p - 1] == xy[j, a0 + p]) for p in DIGIT_POS])
    model.train()
    return out


def readings(m, data, dev, mb, final):
    data.d4.reset_fill()
    out = {f: eval_family(m, data, dev, mb, f, None if final else CURVE_N) for f in FAMS}
    out["e_phase4"] = RT.eval_e(m, data.d4, dev, mb, None if final else 512)
    if final:
        out["k"] = RT.eval_k(m, data.d4, dev, mb)
    m.train()
    return out


def src_key():
    h = hashlib.sha256()
    for f in SRCS:
        h.update(T.sha256(os.path.join(HERE, f)).encode())
    return h.hexdigest()


def selftest(data_dir):
    data = DataA(data_dir); res = []
    def check(name, c, val=""):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name:<70} {val}")
    ok = A.selftest(data.d4.enc)
    for _ in range(250):
        data.batch(MB)
    tot = sum(data.counts.values()); got = {k: round(v / tot, 3) for k, v in data.counts.items()}
    check("shares (4,000 rows): exactly 0.5 / 0.125 / 0.375", got == {"aff": 0.5, "e4": 0.125, "replay": 0.375}, got)
    pt = sum(data.parts.values()); pg = {k: round(v / pt, 3) for k, v in data.parts.items()}
    check(f"parts ({pt} lines): each within 1/3 +- 4 SE", set(pg) == set(PARTS) and all(abs(v / pt - 1 / 3) < 4 * (2 / 9 / pt) ** .5 for v in data.parts.values()), pg)
    rng = random.Random(5); r = A.random_rule(rng, "aff")
    check("part mul: b = 0, a kept", part_rule(r, "mul")[0] == tuple((a, 0) for a, _ in r[0]))
    check("part add: a = 1, b kept", part_rule(r, "add")[0] == tuple((1, b) for _, b in r[0]))
    check("part full: unchanged", part_rule(r, "full") == r)
    keys = data.tests["aff"][1]; g = stream_parts("aff", keys, 1, {}); seen = {next(g) for _ in range(20000)}
    check("no held-out (rule, input) line in 20,000 stream lines", not ({A.line(r_, "aff", x) for r_, x in keys} & seen))
    ans = data.d4.enc(A.p_answer("1234")); digs = [ans[p] for p in DIGIT_POS]
    check("answer tokens: digits at DIGIT_POS", [data.d4.enc(c)[0] for c in "1234"] == digs, (ans, digs))
    st = data.state(); nxt = data.batch(8); d2 = DataA(data_dir); d2.restore(st)
    check("restore gives the same next batch", torch.equal(nxt, d2.batch(8)))
    check("seen test rules tracked (a reading; ~7% expected by the end of the run)", isinstance(data.seen, set), len(data.seen))
    check("lr: constant 3e-4", all(lr_calib(i, STEPS) == 3e-4 for i in (0, 100, STEPS - 1)))
    print("SELFTEST (calibration)", "PASS" if ok and all(res) else "FAIL")
    return ok and all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--resume", action="store_true"); ap.add_argument("--dry-steps", type=int, default=20)
    ap.add_argument("--arm", choices=list(ARM_RUN), default="e2k"); ap.add_argument("--steps", type=int, choices=(5500, 8000), default=STEPS)
    a = ap.parse_args()
    run_cfg = ARM_RUN[a.arm]
    if run_cfg.get("core"):                                                  # the text run after a spike fallback (tag _fb)
        fb = run_cfg["f4"].replace("_e2k_s0/", "_e2k_s0_fb/")
        if os.path.exists(fb):
            run_cfg = dict(run_cfg, f4=fb)
    if a.steps not in run_cfg["cap"]:
        sys.exit(f"REFUSED: {a.steps} steps are not registered for {a.arm}")
    if a.steps != STEPS and not (a.run and a.resume):
        sys.exit("REFUSED: the extension only resumes a finished 5,500-step run")
    n_steps, cap_h = a.steps, run_cfg["cap"][a.steps]
    if a.selftest:
        sys.exit(0 if selftest(a.data_dir) else 1)
    core = run_cfg.get("core")                                                # None: phase 4's core and recipe (e2k, e32k)
    reg = C6.stage_registered(core, REGISTERED_F6C) if core else (REGISTERED_E32K if a.arm == "e32k" else REGISTERED)
    if a.run and not reg:
        sys.exit("REFUSED: the run is not registered yet")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    S4.lr_at = lr_calib                                                       # sc4_train.train_step reads S4.lr_at
    tag = run_cfg["tag"] + ("_dry" if a.dry else "")
    run_dir = os.path.join(ROOT, "results", "sparse_capacity", tag); os.makedirs(run_dir, exist_ok=True); os.makedirs(run_cfg["ckpt_dir"], exist_ok=True)
    ckpt_path = os.path.join(run_cfg["ckpt_dir"], tag + ".pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", *[os.path.normpath(os.path.join("benchmarks", "sparse_capacity", f)) for f in SRCS])
    skey = src_key(); data = DataA(a.data_dir)
    arm = S4.ARMS[a.arm] if not core else C6.arm_for(core, S4.ARMS["e2k"])
    m, opt, hws = S4.build_arm(arm, data.d4.V, 0, dev)
    if core:
        opt, kinds = C6.apply_core(m, hws, core, 0, dev, LR0, bpe=data.d4.d.bpe,
                                   table_mult=1.0 if core in C6.TABLE_CORES else None)   # lr_mult: the checkpoint's group
    else:
        kinds = [C6.kind(b.mix) for b in m.blocks]
    resumed = a.resume and os.path.exists(ckpt_path) and not a.dry
    if a.steps != STEPS and not resumed:
        sys.exit("REFUSED: no 5,500-step checkpoint to extend")
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", arm=a.arm, core=core, mixers=kinds, micro_batch=arm["mb"], bank_on_host=arm["host"], start_from=run_cfg["f4"], git_head=head, pushed=(head == upstream),
               dirty_sources=dirty.splitlines(), src_key=skey, registered=reg, steps=n_steps, tokens=n_steps * SEQ * MB,
               cap_hours=cap_h, shares=dict(SHARE, replay=1 - sum(SHARE.values())), replay_shares_within=dict(k=S4.S_K, p=S4.S_P, e=S4.S_E),
               lr=dict(constant=LR0), families=FAMS, parts=PARTS, digit_pos=DIGIT_POS,
               test_pairs=A.E_TEST, curve_every=CURVE_EVERY, curve_n=CURVE_N, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, python=sys.version.split()[0], cpu=platform.processor())
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if dirty and not a.dry: refuse.append("uncommitted changes in the training sources")
    if not resumed and head != upstream and not a.dry: refuse.append("HEAD is not pushed")
    if A.check_tokens(data.d4.enc): refuse.append("digits are not one token each with this BPE")
    if (a.arm == "e32k" or core) and "3060" not in cfg["gpu"]: refuse.append("not the RTX 3060")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json" if not resumed else f"config_resume_{int(time.time())}.json"), "w"), indent=1)
    key = [tag, skey]
    if resumed:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        if ck["key"] != key:
            sys.exit(f"REFUSED: checkpoint is {ck['key']}")
        start, prev_sec = ck["step"], ck["wall_sec"]
        if a.steps != STEPS and not STEPS <= start <= a.steps:
            sys.exit(f"REFUSED: the extension resumes between steps {STEPS} and {a.steps}, the checkpoint is at {start}")
    else:
        ck = torch.load(run_cfg["f4"], map_location="cpu", weights_only=False, mmap=True)
        assert ck["step"] == 29296 and ck["cfg_key"][0] == (a.arm if not core else "e2k") and (not core or ck["cfg_key"][3] == core), (ck["step"], ck["cfg_key"])
        start, prev_sec = 0, 0.0
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); opt.load_state_dict(ck["opt"])
    assert len(ck.get("host", [])) == len(hws), (len(ck.get("host", [])), len(hws))
    for hw, hs in zip(hws, ck.get("host", [])):
        hw.load_state(hs)
    if resumed:
        data.restore(ck["data"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"RESUMED at step {start}", flush=True)
    else:
        torch.manual_seed(9100)
    del ck
    def save(i, path=ckpt_path):
        m.updater.wait()
        st = dict(model=m.state_dict(), opt=opt.state_dict(), step=i, key=key, data=data.state(), wall_sec=wall(),
                  torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), host=[hw.state() for hw in hws])
        torch.save(st, path + ".tmp"); os.replace(path + ".tmp", path)
        return

    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    t0 = time.time(); wall = lambda: prev_sec + (time.time() - t0)
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=resumed, git_head=head))
    if start == 0 and not a.dry:
        T.emit(log, dict(kind="curve", step=0, **readings(m, data, dev, arm["mb"], False)))
    steps_run = a.dry_steps if a.dry else n_steps; t_ck = time.time(); m.train(); torch.cuda.reset_peak_memory_stats()
    capped = False; i = start - 1                                             # a resume of a finished run keeps its step (B2)
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        tot, gn, tm = S4.train_step(m, opt, hws, xy, data.d4.V, i + (F4_STEPS if hws else 0), n_steps, i % 50 == 0 or a.dry, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i)); sys.exit(f"STOP: non-finite at step {i}")
        if i % 50 == 0 or a.dry:
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=lr_calib(i, n_steps), times=tm, counts=dict(data.counts),
                             wall_h=wall() / 3600, peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:5d}/{n_steps} loss {tot:.4f} gn {gn:.2f} lr {lr_calib(i, n_steps):.2e} wall {wall() / 3600:.2f} h", flush=True)
        if not a.dry and (i + 1) % CURVE_EVERY == 0 and i + 1 < n_steps:
            te = time.time(); rd = readings(m, data, dev, arm["mb"], False)
            T.emit(log, dict(kind="curve", step=i + 1, curve_s=time.time() - te, **rd))
            print(f"curve {i + 1}: " + " ".join(f"{f} {rd[f]['acc']:.3f}" for f in FAMS) + f" e4 {rd['e_phase4']['acc']:.3f}", flush=True)
        if not a.dry and time.time() - t_ck > run_cfg["ckpt_min"] * 60:
            save(i + 1); t_ck = time.time()
        if not a.dry and wall() > cap_h * 3600:
            capped = True; T.emit(log, dict(kind="cap", step=i + 1, wall_h=wall() / 3600)); break
    done_steps = i + 1
    if a.dry:
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], False)
        rec = dict(kind="dry_done", steps=steps_run, curve_s=time.time() - t1, curve={f: rd[f]["acc"] for f in FAMS}, digit={f: rd[f]["digit"] for f in FAMS},
                   e4=rd["e_phase4"]["acc"], peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30)
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], True); rec["final_readings_s"] = time.time() - t1
        if hws:                                                              # DR2 stage 1: the host checkpoint round trip
            tmp = ckpt_path + ".dry"; t1 = time.time(); save(steps_run, tmp); rec["ckpt_save_s"] = time.time() - t1
            before = [getattr(hw, d)[w].clone() for hw in hws for d in ("p", "m", "v") for w in ("Wg", "Wu", "Wd")]
            ck2 = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)
            for hw, hs in zip(hws, ck2["host"]):
                hw.load_state(hs)
            after = [getattr(hw, d)[w] for hw in hws for d in ("p", "m", "v") for w in ("Wg", "Wu", "Wd")]
            rec["ckpt_roundtrip_maxabs"] = max(float((u - v).abs().max()) for u, v in zip(before, after))
            del ck2; os.remove(tmp)
        T.emit(log, rec); print("DRY DONE", json.dumps(rec)); return
    save(done_steps)
    res = dict(git_head=head, core=core, src_key=skey, registered=reg, steps=done_steps, capped=capped, wall_hours=wall() / 3600,
               counts=dict(data.counts), lines=dict(data.lines), parts=dict(data.parts))
    res.update(readings(m, data, dev, arm["mb"], True))
    val = data.d4.ids[data.d4.ntr:data.d4.ntr + T.VAL_TOK + 1]
    res["val"] = T.eval_stream(m, val, data.d4.el, dev, arm["mb"])
    json.dump(res, open(os.path.join(run_dir, "result.json" if n_steps == STEPS else f"result_{n_steps}.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "k"})); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
