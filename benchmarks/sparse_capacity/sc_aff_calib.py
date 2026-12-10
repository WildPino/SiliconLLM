#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: the short calibration of the explicit reading (AFF_CALIB_PROTOCOL.md). The verdict is
# computed by sc_aff_verdict.py from result.json; this script prints numbers.
#
# Resumes phase 4's e2k s0 (final checkpoint, step 29,296: model and AdamW state) and trains STEPS more steps of
# 16 x 512 tokens on (exact shares, in groups of 8 rows): 25% explicit lines of the family affperm
# (y[i] = a_i x[pi[i]] + b_i), 25% of the family aff (y[i] = a_i x[i] + b_i), 12.5% phase 4's explicit book and 37.5%
# phase 4's own stream as replay (code, K, P, explicit, its shares). Learning rate constant at phase 4's final value
# (3e-4): re-warming lost the phase-4 explicit in a pilot (replay against forgetting as in Ibrahim et al. 2024, arXiv
# 2403.08763). Cap: CAP_H hours of wall time; at the cap the run stops and takes its final readings where it is.
#
#   python benchmarks/sparse_capacity/sc_aff_calib.py --selftest --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_aff_calib.py --dry --data-dir <m0>
#   python benchmarks/sparse_capacity/sc_aff_calib.py --run --data-dir <m0> [--resume]
import argparse, hashlib, json, math, os, platform, random, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_train as T       # noqa: E402
import sc4_train as S4      # noqa: E402
import sc_rt_train as RT    # noqa: E402
import sc_aff as A          # noqa: E402

ROOT = T.ROOT
F4_CKPT = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e2k_s0/last.pt"
CKPT_DIR = "E:/SiliconLLM_Artifacts/sparse_capacity/aff_calib"
REGISTERED = True             # set to True only in the commit that registers the run
SEQ, MB = S4.SEQ, S4.MB
STEPS, CAP_H = 5500, 11.0
SHARE = {"affperm": 0.25, "aff": 0.25, "e4": 0.125}   # the rest (0.375): phase 4's stream (replay)
LR0 = 3e-4                    # constant: phase 4's final value (the two pilots, AFF_CALIB_PROTOCOL.md section 2)
CURVE_EVERY, CURVE_N, CKPT_MIN = 500, 256, 60
SRCS = ("sc2_model.py", "sc2_train.py", "sc4_model.py", "sc4_host.py", "sc4_adamw.py", "sc4_train.py", "sc_proc.py",
        "sc_rt_train.py", "sc_aff.py", "sc_aff_calib.py")


def lr_calib(i, steps):
    return LR0


class DataA:
    """Phase 4's stream (sc4_train.Data4, a fresh seed: replay of the distribution, not of the same lines) plus the two
    affine families. Attribute names as the phase-4 readings expect (etest, efill, ...) via the wrapped Data4."""
    def __init__(s, data_dir):
        s.d4 = S4.Data4(data_dir, 50)
        s.tests = {f: A.test_set(f) for f in A.FAMILIES}
        s.gens = {f: A.stream(f, s.tests[f][1], 7100 + i) for i, f in enumerate(A.FAMILIES)}
        s.rng = random.Random(8100); s.counts = {f: 0 for f in A.FAMILIES}; s.counts["e4"] = 0; s.counts["replay"] = 0
        s.lines = {f: 0 for f in A.FAMILIES}

    def _lines(s, f):
        out = []
        while len(out) < SEQ + 1:
            out += s.d4.enc(next(s.gens[f])); s.lines[f] += 1
        off = s.rng.randrange(0, len(out) - SEQ) if len(out) > SEQ + 1 else 0
        return np.asarray(out[off:off + SEQ + 1], dtype=np.int64)

    def batch(s, n):
        """Exact shares: every group of 8 rows holds two rows of each family, one of phase 4's explicit book and three of
        phase 4's stream, in a random order."""
        assert n % 8 == 0
        rows = []
        for _ in range(n // 8):
            kinds = [f for f in A.FAMILIES for _ in range(2)] + ["e4"] + ["replay"] * 3; s.rng.shuffle(kinds)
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
        return dict(rng=s.rng.getstate(), counts=dict(s.counts), lines=dict(s.lines), d4=s.d4.state())

    def restore(s, st):
        s.rng.setstate(st["rng"]); s.counts = dict(st["counts"]); s.d4.restore(st["d4"])
        for f in A.FAMILIES:
            for _ in range(st["lines"][f]):
                next(s.gens[f])
        s.lines = dict(st["lines"])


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
    ok = T.score_items(m, items, dev, mb)
    return dict(acc=float(np.mean(ok)), n=len(ok), tok_acc=float(np.mean(RT.score_tokens(m, items, dev, mb))),
                ctl_wrong_name=float(np.mean(T.score_items(m, wrong, dev, mb))), ctl_copy=float(np.mean(copy)))


def readings(m, data, dev, mb, final):
    data.d4.reset_fill()
    out = {f: eval_family(m, data, dev, mb, f, None if final else CURVE_N) for f in A.FAMILIES}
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
    check("shares (4,000 rows): exactly 0.25 / 0.25 / 0.125 / 0.375", got == {"affperm": 0.25, "aff": 0.25, "e4": 0.125, "replay": 0.375}, got)
    st = data.state(); nxt = data.batch(8); d2 = DataA(data_dir); d2.restore(st)
    check("restore gives the same next batch", torch.equal(nxt, d2.batch(8)))
    check("lr: constant 3e-4", all(lr_calib(i, STEPS) == 3e-4 for i in (0, 100, STEPS - 1)))
    print("SELFTEST (calibration)", "PASS" if ok and all(res) else "FAIL")
    return ok and all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true"); g.add_argument("--dry", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--resume", action="store_true"); ap.add_argument("--dry-steps", type=int, default=20)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.data_dir) else 1)
    if a.run and not REGISTERED:
        sys.exit("REFUSED: the run is not registered yet")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    S4.lr_at = lr_calib                                                       # sc4_train.train_step reads S4.lr_at
    tag = "aff_calib" + ("_dry" if a.dry else "")
    run_dir = os.path.join(ROOT, "results", "sparse_capacity", tag); os.makedirs(run_dir, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, tag + ".pt")
    head, upstream = T.git("rev-parse", "HEAD"), T.git("rev-parse", "@{u}")
    dirty = T.git("status", "--porcelain", "--", *[os.path.join("benchmarks", "sparse_capacity", f) for f in SRCS])
    skey = src_key(); data = DataA(a.data_dir); arm = S4.ARMS["e2k"]
    m, opt, hws = S4.build_arm(arm, data.d4.V, 0, dev)
    resumed = a.resume and os.path.exists(ckpt_path) and not a.dry
    cfg = dict(mode="DRY (not a measurement)" if a.dry else "RUN", start_from=F4_CKPT, git_head=head, pushed=(head == upstream),
               dirty_sources=dirty.splitlines(), src_key=skey, registered=REGISTERED, steps=STEPS, tokens=STEPS * SEQ * MB,
               cap_hours=CAP_H, shares=dict(SHARE, replay=1 - sum(SHARE.values())), replay_shares_within=dict(k=S4.S_K, p=S4.S_P, e=S4.S_E),
               lr=dict(constant=LR0), families=A.FAMILIES,
               test_pairs=A.E_TEST, curve_every=CURVE_EVERY, curve_n=CURVE_N, gpu=torch.cuda.get_device_name(0),
               torch=torch.__version__, python=sys.version.split()[0], cpu=platform.processor())
    for k, v in cfg.items():
        print(f"CONFIG {k} = {v}")
    refuse = []
    if dirty and not a.dry: refuse.append("uncommitted changes in the training sources")
    if not resumed and head != upstream and not a.dry: refuse.append("HEAD is not pushed")
    if A.check_tokens(data.d4.enc): refuse.append("digits are not one token each with this BPE")
    if refuse:
        sys.exit("REFUSED: " + "; ".join(refuse))
    json.dump(cfg, open(os.path.join(run_dir, "config.json" if not resumed else f"config_resume_{int(time.time())}.json"), "w"), indent=1)
    key = [tag, skey]
    if resumed:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        if ck["key"] != key:
            sys.exit(f"REFUSED: checkpoint is {ck['key']}")
        start, prev_sec = ck["step"], ck["wall_sec"]
    else:
        ck = torch.load(F4_CKPT, map_location="cpu", weights_only=False, mmap=True)
        assert ck["step"] == 29296 and ck["cfg_key"][0] == "e2k", (ck["step"], ck["cfg_key"])
        start, prev_sec = 0, 0.0
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); opt.load_state_dict(ck["opt"])
    if resumed:
        data.restore(ck["data"]); torch.set_rng_state(ck["torch_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"RESUMED at step {start}", flush=True)
    else:
        torch.manual_seed(9100)
    del ck
    def save(i):
        st = dict(model=m.state_dict(), opt=opt.state_dict(), step=i, key=key, data=data.state(), wall_sec=wall(),
                  torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        torch.save(st, ckpt_path + ".tmp"); os.replace(ckpt_path + ".tmp", ckpt_path)
    log = open(os.path.join(run_dir, "train.jsonl"), "a")
    t0 = time.time(); wall = lambda: prev_sec + (time.time() - t0)
    T.emit(log, dict(kind="start", step=start, time=time.time(), resumed=resumed, git_head=head))
    if start == 0 and not a.dry:
        T.emit(log, dict(kind="curve", step=0, **readings(m, data, dev, arm["mb"], False)))
    steps_run = a.dry_steps if a.dry else STEPS; t_ck = time.time(); m.train(); torch.cuda.reset_peak_memory_stats()
    capped = False; i = start
    for i in range(start, steps_run):
        xy = data.batch(MB).to(dev, non_blocking=True)
        tot, gn, tm = S4.train_step(m, opt, [], xy, data.d4.V, i, STEPS, i % 50 == 0 or a.dry, mb=arm["mb"])
        if not (math.isfinite(tot) and math.isfinite(gn)):
            T.emit(log, dict(kind="stop", why="nonfinite", step=i)); sys.exit(f"STOP: non-finite at step {i}")
        if i % 50 == 0 or a.dry:
            T.emit(log, dict(kind="step", step=i, loss=tot, gnorm=gn, lr=lr_calib(i, STEPS), times=tm, counts=dict(data.counts),
                             wall_h=wall() / 3600, peak_gb=torch.cuda.max_memory_allocated() / 2**30))
            print(f"step {i:5d}/{STEPS} loss {tot:.4f} gn {gn:.2f} lr {lr_calib(i, STEPS):.2e} wall {wall() / 3600:.2f} h", flush=True)
        if not a.dry and (i + 1) % CURVE_EVERY == 0 and i + 1 < STEPS:
            te = time.time(); rd = readings(m, data, dev, arm["mb"], False)
            T.emit(log, dict(kind="curve", step=i + 1, curve_s=time.time() - te, **rd))
            print(f"curve {i + 1}: " + " ".join(f"{f} {rd[f]['acc']:.3f}" for f in A.FAMILIES) + f" e4 {rd['e_phase4']['acc']:.3f}", flush=True)
        if not a.dry and time.time() - t_ck > CKPT_MIN * 60:
            save(i + 1); t_ck = time.time()
        if not a.dry and wall() > CAP_H * 3600:
            capped = True; T.emit(log, dict(kind="cap", step=i + 1, wall_h=wall() / 3600)); break
    done_steps = i + 1
    if a.dry:
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], False)
        rec = dict(kind="dry_done", steps=steps_run, curve_s=time.time() - t1, curve={f: rd[f]["acc"] for f in A.FAMILIES},
                   e4=rd["e_phase4"]["acc"], peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30)
        t1 = time.time(); rd = readings(m, data, dev, arm["mb"], True); rec["final_readings_s"] = time.time() - t1
        T.emit(log, rec); print("DRY DONE", json.dumps(rec)); return
    save(done_steps)
    res = dict(git_head=head, src_key=skey, registered=REGISTERED, steps=done_steps, capped=capped, wall_hours=wall() / 3600,
               counts=dict(data.counts), lines=dict(data.lines))
    res.update(readings(m, data, dev, arm["mb"], True))
    val = data.d4.ids[data.d4.ntr:data.d4.ntr + T.VAL_TOK + 1]
    res["val"] = T.eval_stream(m, val, data.d4.el, dev, arm["mb"])
    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"), indent=1)
    T.emit(log, dict(kind="done", time=time.time()))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "k"})); print(f"DONE -> {run_dir}")


if __name__ == "__main__":
    main()
