#!/usr/bin/env python3
# Sparse Capacity, phase 6 (docs/research/SPARSE_CAPACITY/F6_PROTOCOL.md section 5): the verdict of (a), (b) and (c),
# computed from the files the runs wrote; it chooses nothing. The numbers come first, the verdict after them.
#
#   python benchmarks/sparse_capacity/sc6_f6verdict.py --selftest     (planted data: the rules must see what was planted)
#   python benchmarks/sparse_capacity/sc6_f6verdict.py                (after the runs, the suite and the engine timing)
#
# Inputs:
#   results/sparse_capacity/f6/<run>/result.json        k: per book, the ok string of each entry, and the unseen names
#   results/sparse_capacity/f6/<run>/suite.json         {task: {"ref": r, "docs": [score per doc], "control": [...]}}
#   results/sparse_capacity/f6/engine.json              {"parity": bool, "tok_s": {"e2k": {"1": [x, ...], "6": [...]}, "e16k": ...}}
#   results/sparse_capacity/f6/seed_floor.json          sc6_seedfloor.py: the across-seed variance of the summed accuracy of (c)
import argparse, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RESULTS = os.path.join(ROOT, "results", "sparse_capacity", "f6")
DELTA = 0.2                    # (c): the bank arm keeps at least 80% of none's skill above chance
PLANT = 2.0                    # (c): the planted deficit, in units of DELTA: e2k s1 brought to Delta = -0.4 (a reading, amendment 1)
B = 10_000                     # bootstrap resamples (paired, over docs, within each task)
SE_K = 4                       # every "above" and every (b) gap: 4 standard errors
K_PRIMARY, K_BOOKS, K_CEIL = "65536", ("16384", "65536", "262144"), 0.9
A_MIN, A_THREADS, A_REPS, A_CTL = 0.9, ("1", "6"), 4, 0.05   # (a): 4 interleaved runs per arm, control within 5%
COUNT_ARMS = ("none_s0", "e2k_s0", "e2k_s1", "e16k_s0")


# ----------------------------------------------------------------------------------------------------------- (c)
# The tasks of (c), fixed before the run (F6_PYTHIA: the two read at D384's tokens), with the metric of
# sc6_pythia_read.SCORE and the reference: LAMBADA, the best model-free floor of its docs (a word drawn from the passage,
# 0.0137, above the best constant word, 0.0031: sc6_pythia's controls); SciQ, the higher of chance (0.25) and the mean
# question-less control of the four arms (the context-free score of the choices).
C_TASKS = {"lambada_openai": dict(metric="acc", ref=0.013726273710741898, control=False),
           "sciq": dict(metric="acc_norm", ref=0.25, control=True)}
SEED_FLOOR = os.path.join(RESULTS, "seed_floor.json")   # sc6_seedfloor.py, before the launch: the variance across the
                                                        # PolyPythias 70m seeds at step1000 of the summed accuracy of C_TASKS


def seed_floor():
    if not os.path.exists(SEED_FLOOR):
        return None
    f = json.load(open(SEED_FLOOR))
    return float(f["var_sum"]) if sorted(f["tasks"]) == sorted(C_TASKS) else None


def guard(suite, t):
    """A fixed task counts if none is SE_K SE above its reference and, with a control, SE_K paired SE above its own
    question-less control. The reference for the skill: max(ref, the mean control of the arms)."""
    spec = C_TASKS[t]; x = np.asarray(suite[t]["none_s0"]["docs"], float); n = len(x)
    ref = spec["ref"]
    if spec["control"]:
        ref = max(ref, float(np.mean([np.mean(suite[t][a]["control"]) for a in COUNT_ARMS])))
        d = x - np.asarray(suite[t]["none_s0"]["control"], float)
        ctl_ok = d.mean() >= SE_K * d.std(ddof=1) / math.sqrt(n)
    else:
        ctl_ok = True
    se = x.std(ddof=1) / math.sqrt(n)
    return dict(n=n, none=float(x.mean()), ref=ref, se=float(se), counts=bool(x.mean() - spec["ref"] >= SE_K * se and ctl_ok))


def delta(acc_x, acc_n, refs):
    """Delta_X = sum_t (acc_t(X) - acc_t(none)) / sum_t (acc_t(none) - ref_t)."""
    return float(sum(a - b for a, b in zip(acc_x, acc_n)) / sum(b - r for b, r in zip(acc_n, refs)))


def boot(arms, n_docs, refs, seed=0):
    """Paired bootstrap over docs, within each task, the same resampled docs for every arm in `arms` and for none.
    Returns the B resampled Deltas of each arm."""
    rng = np.random.default_rng(seed)
    num = {a: np.zeros(B) for a in arms}; skill = np.zeros(B)
    for t in range(len(n_docs)):
        m = len(n_docs[t])
        for b0 in range(0, B, 1000):
            idx = rng.integers(0, m, (min(1000, B - b0), m)); sl = slice(b0, b0 + len(idx))
            an = n_docs[t][idx].mean(1)
            for a, xs in arms.items():
                num[a][sl] += xs[t][idx].mean(1) - an
            skill[sl] += an - refs[t]
    return {a: v / skill for a, v in num.items()}


def decide(est, var):
    h = 1.96 * math.sqrt(var); lo, hi = est - h, est + h
    dec = "PASS" if lo >= -DELTA else "FAIL" if hi < -DELTA else "NOT DECIDED"
    sd = max(math.sqrt(var), 1e-12); Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    probs = dict(pass_at_0=1 - Phi((-DELTA + h) / sd), pass_at_minus_delta=1 - Phi(h / sd),
                 fail_at_minus_2delta=Phi((-DELTA - h + 2 * DELTA) / sd))
    return dict(delta=est, lo=lo, hi=hi, half_width=h, decision=dec, probabilities=probs)


def plant(x_docs, n_docs, refs, seed=1):
    """e2k s1 with correct answers flipped to wrong in every counted task, so that its Delta on these docs is
    -PLANT x DELTA: a share f of its correct docs in each task, drawn at random, exactly round(f x correct) of them, with
    f = (sum acc_x - sum acc_n + PLANT x DELTA x sum(acc_n - ref)) / sum acc_x. Its Delta is set on the observed
    accuracies, so it carries no seed noise: it FAILs when the half-width is below DELTA (amendment 1: a reading)."""
    rng = np.random.default_rng(seed)
    ax, an = [x.mean() for x in x_docs], [n.mean() for n in n_docs]
    f = min(1.0, max(0.0, (sum(ax) - sum(an) + PLANT * DELTA * sum(a - r for a, r in zip(an, refs))) / sum(ax)))
    out = []
    for x in x_docs:
        y = x.copy(); idx = np.flatnonzero(y > 0); k = min(len(idx), int(round(f * y.sum())))
        y[rng.choice(idx, size=k, replace=False)] = 0.0; out.append(y)
    return out, f


def c_rule(suite, seed_var=False):
    """seed_var: the across-seed variance of the summed accuracy of the counted tasks (the floor of the seed term);
    False reads it from seed_floor.json; None means it is missing (NOT DECIDED)."""
    seed_var = seed_floor() if seed_var is False else seed_var
    g = {t: guard(suite, t) for t in C_TASKS if t in suite}
    tasks = [t for t, v in g.items() if v["counts"]]
    res = dict(tasks=g, counted=tasks)
    if not tasks:
        return dict(res, verdict="NOT DECIDED (no fixed task counts)")
    refs = [g[t]["ref"] for t in tasks]
    get = lambda a: [np.asarray(suite[t][a]["docs"], float) for t in tasks]
    none = get("none_s0"); s0, s1 = get("e2k_s0"), get("e2k_s1"); e16 = get("e16k_s0")
    e2k = [(a + b) / 2 for a, b in zip(s0, s1)]
    pl, f = plant(s1, none, refs)
    bs = boot(dict(e2k=e2k, e16k=e16, s0=s0, s1=s1, planted=pl), none, refs)
    acc = lambda xs: [x.mean() for x in xs]
    an = acc(none); S = sum(a - r for a, r in zip(an, refs))
    d0, d1 = delta(acc(s0), an, refs), delta(acc(s1), an, refs)
    gap_var = float(np.var(bs["s0"] - bs["s1"]))
    floor2 = None if seed_var is None else seed_var / S ** 2                     # one arm's seed variance, in Delta units
    est2 = max(0.0, ((d0 - d1) ** 2 - gap_var) / 2)
    sig2 = max(est2, floor2 or 0.0)
    res["seed"] = dict(d_s0=d0, d_s1=d1, gap=abs(d0 - d1), ok=abs(d0 - d1) <= DELTA, var_from_pair=est2, var_floor=floor2,
                       var_used=sig2, floor_missing=floor2 is None)
    res["e2k"] = decide(delta(acc(e2k), an, refs), float(np.var(bs["e2k"])) + 1.5 * sig2)
    res["e16k"] = decide(delta(acc(e16), an, refs), float(np.var(bs["e16k"])) + 2.0 * sig2)
    res["planted"] = dict(decide(delta(acc(pl), an, refs), float(np.var(bs["planted"])) + 2.0 * sig2), flip_share=f)
    res["planted"]["ok"] = res["planted"]["decision"] == "FAIL"                 # amendment 1: a reading of the power,
    if floor2 is None:                                                          # as the seed gap; the bounds carry the seeds
        res["verdict"] = "NOT DECIDED (the seed floor is not recorded)"
    else:
        v = {a: res[a]["decision"] for a in ("e2k", "e16k")}
        v["as_a_whole"] = "PASS" if all(x == "PASS" for x in v.values()) else "FAIL" if "FAIL" in v.values() else "NOT DECIDED"
        res["verdict"] = v
    return res


def c_reading_all(suite):
    """A reading beside (c): Delta over every task of the suite whose none is SE_K SE above chance (doc term only)."""
    out = {}
    for t, by in suite.items():
        if not all(a in by for a in COUNT_ARMS):
            continue
        n = np.asarray(by["none_s0"]["docs"], float); ref = by["none_s0"].get("ref")
        if ref is None or n.mean() - ref < SE_K * n.std(ddof=1) / math.sqrt(len(n)):
            continue
        out[t] = {a: float(np.mean(by[a]["docs"]) - n.mean()) / (n.mean() - ref) for a in COUNT_ARMS if a != "none_s0"}
    return out


# ----------------------------------------------------------------------------------------------------------- (b)
def bits(s):
    return np.frombuffer(s.encode(), np.uint8) - 48


def b_rule(k):
    """k[run][book]["ok"]: per-entry exact match (the same entries and contexts in every arm); k[run]["unseen"]: the
    floor. A book counts if both e2k seeds are SE_K SE above the floor and at most K_CEIL. Primary K65,536; if it does
    not count, its neighbour away from the bound it fails. PASS: e16k - max(e2k s0, s1) >= SE_K paired SE."""
    res = dict(books={})
    for bk in K_BOOKS:
        row = {}
        for r in ("e2k_s0", "e2k_s1", "e16k_s0"):
            ok = bits(k[r][bk]["ok"]).astype(float); fl = bits(k[r]["unseen"]["ok"]).astype(float)
            se = math.sqrt(max(ok.var(ddof=1) / len(ok) + fl.var(ddof=1) / len(fl), 1e-12))
            row[r] = dict(acc=float(ok.mean()), floor=float(fl.mean()), se=se)
        lowok = all(row[r]["acc"] - row[r]["floor"] >= SE_K * row[r]["se"] for r in ("e2k_s0", "e2k_s1"))
        highok = all(row[r]["acc"] <= K_CEIL for r in ("e2k_s0", "e2k_s1"))
        best = max(("e2k_s0", "e2k_s1"), key=lambda r: row[r]["acc"])
        d = bits(k["e16k_s0"][bk]["ok"]).astype(float) - bits(k[best][bk]["ok"]).astype(float)
        row.update(counts=lowok and highok, at_floor=not lowok, at_ceiling=not highok, gap=float(d.mean()),
                   se_paired=float(d.std(ddof=1) / math.sqrt(len(d))), against=best)
        res["books"][bk] = row
    pb = res["books"][K_PRIMARY]
    use = K_PRIMARY if pb["counts"] else "262144" if pb["at_ceiling"] else "16384"
    res["book_used"] = use
    u = res["books"][use]
    if not u["counts"]:
        res["verdict"] = "NOT DECIDED (no book counts)"
    else:
        res["verdict"] = "PASS" if u["gap"] >= SE_K * u["se_paired"] else "FAIL"
    return res


# ----------------------------------------------------------------------------------------------------------- (a)
def a_rule(eng):
    """eng["tok_s"][arm][threads]: the tok/s of each of at least A_REPS interleaved runs (e2k, e16k, e2k again, ...).
    The ratio is e16k's median over e2k's; the control, e2k's second half over its first half of the runs."""
    if not eng.get("parity"):
        return dict(verdict="NOT DECIDED (engine parity fails)")
    ts = eng["tok_s"]; med = lambda xs: float(np.median(xs))
    if any(len(ts[a][t]) < A_REPS for a in ("e2k", "e16k") for t in A_THREADS):
        return dict(verdict=f"NOT DECIDED (fewer than {A_REPS} runs per arm)")
    ratio = {t: med(ts["e16k"][t]) / med(ts["e2k"][t]) for t in A_THREADS}
    spread = {t: [min(ts["e16k"][t]) / max(ts["e2k"][t]), max(ts["e16k"][t]) / min(ts["e2k"][t])] for t in A_THREADS}
    ctl = {}
    for t in A_THREADS:
        x = ts["e2k"][t]; h = len(x) // 2
        ctl[t] = med(x[h:]) / med(x[:h])
    out = dict(ratio=ratio, min_max=spread, control=ctl)
    if any(abs(v - 1) > A_CTL for v in ctl.values()):
        return dict(out, verdict=f"NOT DECIDED (the e2k control is off by more than {A_CTL})")
    return dict(out, verdict="PASS" if all(v >= A_MIN for v in ratio.values()) else "FAIL")


# ------------------------------------------------------------------------------------------------------ selftest
def synth_suite(gap_e2k, gap_e16k, seed_gap=0.0, rng=None, n=(5153, 1000), acc=(0.12, 0.55), ctl=(None, 0.28)):
    """Per-doc 0/1 scores on the two fixed tasks: none at acc, the bank arms at acc + gap x (acc - ref)."""
    rng = rng or np.random.default_rng(0)
    suite = {}
    for (t, spec), m, a, c in zip(C_TASKS.items(), n, acc, ctl):
        r = max(spec["ref"], c or 0.0)
        p = a + (rng.random(m) - 0.5) * 2 * min(a, 1 - a, 0.3)                   # per-doc difficulty, mean a, inside [0, 1]
        draw = lambda q: (rng.random(m) < np.clip(q, 0, 1)).astype(float)
        sk = a - r
        mk = lambda q: dict(docs=draw(q), **({"control": draw(np.full(m, c))} if spec["control"] else {}))
        suite[t] = {"none_s0": mk(p), "e2k_s0": mk(p + (gap_e2k + seed_gap / 2) * sk), "e2k_s1": mk(p + (gap_e2k - seed_gap / 2) * sk),
                    "e16k_s0": mk(p + gap_e16k * sk)}
    return suite


def selftest():
    res = []
    def check(name, ok, detail=""):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    rng = np.random.default_rng(0)
    sd = 2 * 0.01 ** 2
    fmt = lambda r, a: f"{a} {r[a]['delta']:+.3f} [{r[a]['lo']:+.3f}, {r[a]['hi']:+.3f}] {r[a]['decision']}"
    r = c_rule(synth_suite(0.0, 0.0, rng=rng), sd)
    check("(c) equal arms pass, the planted deficit fails", isinstance(r["verdict"], dict) and r["verdict"]["as_a_whole"] == "PASS" and r["planted"]["ok"],
          fmt(r, "e16k") + "; " + fmt(r, "planted"))
    r = c_rule(synth_suite(0.0, -0.5, rng=rng), sd)
    check("(c) a bank arm at -0.5 of none's skill fails", isinstance(r["verdict"], dict) and r["verdict"]["e16k"] == "FAIL", fmt(r, "e16k"))
    r = c_rule(synth_suite(0.0, 0.0, seed_gap=0.6, rng=rng), sd)
    check("(c) a seed gap above delta widens the bounds: NOT DECIDED", isinstance(r["verdict"], dict) and r["verdict"]["as_a_whole"] == "NOT DECIDED"
          and not r["seed"]["ok"], f"gap {r['seed']['gap']:.3f}, " + fmt(r, "e16k"))
    r = c_rule(synth_suite(0.0, 0.0, rng=rng, n=(300, 150)), sd)
    check("(c) too few docs: the arms and the planted arm are NOT DECIDED", isinstance(r["verdict"], dict) and r["verdict"]["as_a_whole"] == "NOT DECIDED"
          and r["planted"]["decision"] != "FAIL", fmt(r, "e16k") + "; " + fmt(r, "planted"))
    r = c_rule(synth_suite(0.0, -1.0, rng=rng), 2 * 0.045 ** 2)
    check("(c) a large loss fails even where the planted -0.4 cannot", isinstance(r["verdict"], dict) and r["verdict"]["e16k"] == "FAIL"
          and r["planted"]["decision"] != "FAIL", fmt(r, "e16k") + "; " + fmt(r, "planted"))
    r = c_rule(synth_suite(0.0, 0.0, rng=rng, acc=(0.015, 0.29)), sd)
    check("(c) none at its reference: no fixed task counts", r["counted"] == [] and r["verdict"].startswith("NOT DECIDED"), r["counted"])
    r0 = c_rule(synth_suite(0.0, 0.0, rng=np.random.default_rng(3)), 0.0)
    r1 = c_rule(synth_suite(0.0, 0.0, rng=np.random.default_rng(3)), 2 * 0.03 ** 2)
    check("(c) the seed floor widens the bounds", r1["e16k"]["half_width"] > r0["e16k"]["half_width"] * 1.2,
          f"{r0['e16k']['half_width']:.3f} -> {r1['e16k']['half_width']:.3f}")
    r = c_rule(synth_suite(0.0, 0.0, rng=rng), None)
    check("(c) no recorded seed floor is NOT DECIDED", str(r["verdict"]).startswith("NOT DECIDED (the seed floor"))
    # (b)
    def kres(acc, n=4096, fl=0.0, seed=0):
        g = np.random.default_rng(seed)
        mk = lambda p: "".join("1" if x else "0" for x in g.random(n) < p)
        return {bk: dict(ok=mk(a)) for bk, a in zip(K_BOOKS, acc)} | dict(unseen=dict(ok=mk(fl)))
    k = dict(e2k_s0=kres((0.95, 0.40, 0.05), seed=1), e2k_s1=kres((0.95, 0.41, 0.05), seed=2), e16k_s0=kres((0.97, 0.55, 0.10), seed=3))
    r = b_rule(k)
    check("(b) a larger bank 0.14 above on K65,536 passes", r["verdict"] == "PASS" and r["book_used"] == "65536", r["books"]["65536"]["gap"])
    k["e16k_s0"] = kres((0.95, 0.405, 0.05), seed=4)
    r = b_rule(k)
    check("(b) an equal bank fails", r["verdict"] == "FAIL", r["books"]["65536"]["gap"])
    k = dict(e2k_s0=kres((0.99, 0.95, 0.60), seed=1), e2k_s1=kres((0.99, 0.96, 0.61), seed=2), e16k_s0=kres((0.99, 0.97, 0.75), seed=3))
    r = b_rule(k)
    check("(b) K65,536 at the ceiling: the harder neighbour is used", r["book_used"] == "262144" and r["verdict"] == "PASS", r["book_used"])
    k = dict(e2k_s0=kres((0.0, 0.0, 0.0), seed=1), e2k_s1=kres((0.0, 0.0, 0.0), seed=2), e16k_s0=kres((0.1, 0.0, 0.0), seed=3))
    check("(b) every book at the floor is NOT DECIDED", b_rule(k)["verdict"].startswith("NOT DECIDED"))
    # (a)
    rep = lambda x, j=0.01: [x * (1 + j * d) for d in (-1, 1, 0, 0.5)]
    eng = dict(parity=True, tok_s=dict(e2k={"1": rep(10.0), "6": rep(30.0)}, e16k={"1": rep(9.5), "6": rep(26.0)}))
    check("(a) 0.87 at 6 threads fails", a_rule(eng)["verdict"] == "FAIL", a_rule(eng)["ratio"])
    eng["tok_s"]["e16k"]["6"] = rep(28.0)
    check("(a) 0.95 and 0.93 pass", a_rule(eng)["verdict"] == "PASS", a_rule(eng)["ratio"])
    check("(a) no parity is NOT DECIDED", a_rule(dict(eng, parity=False))["verdict"].startswith("NOT DECIDED"))
    eng2 = dict(parity=True, tok_s=dict(e2k={"1": [10.0, 10.0, 9.0, 9.0], "6": rep(30.0)}, e16k=eng["tok_s"]["e16k"]))
    check("(a) an e2k control off by 10% is NOT DECIDED", a_rule(eng2)["verdict"].startswith("NOT DECIDED (the e2k control"), a_rule(eng2).get("control"))
    eng3 = dict(parity=True, tok_s=dict(e2k={"1": [10.0], "6": [30.0]}, e16k={"1": [9.5], "6": [28.0]}))
    check("(a) one run per arm is NOT DECIDED", a_rule(eng3)["verdict"].startswith("NOT DECIDED (fewer"))
    print("SELFTEST (phase 6 verdict)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    load = lambda r, f: json.load(open(os.path.join(RESULTS, r, f)))
    out = {}
    k = {r: load(r, "result.json")["k"] for r in ("e2k_s0", "e2k_s1", "e16k_s0")}
    out["b"] = b_rule(k)
    suite = {}
    for r in COUNT_ARMS:
        for t, v in load(r, "suite.json").items():
            suite.setdefault(t, {})[r] = v
    out["c"] = c_rule(suite)
    eng = os.path.join(RESULTS, "engine.json")
    out["a"] = a_rule(json.load(open(eng))) if os.path.exists(eng) else dict(verdict="NOT DECIDED (no engine timing)")
    print("NUMBERS"); print(json.dumps({x: {k2: v for k2, v in out[x].items() if k2 != "verdict"} for x in out}, indent=1, default=float))
    print("VERDICT"); print(json.dumps({x: out[x]["verdict"] for x in out}, indent=1))
    json.dump(out, open(os.path.join(RESULTS, "verdict.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
