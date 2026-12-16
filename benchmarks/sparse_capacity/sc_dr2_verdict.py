#!/usr/bin/env python3
# Sparse Capacity, D-R at D256, the two-stage test: the registered rules of DR2_PROTOCOL.md, from the result files of
# sc_aff_calib2.py (stage 1, e32k) and sc_dr2_named.py (stage 2). It prints the numbers and applies the rules; it
# chooses nothing else.
#   --t1:          stage 1 of e32k: PROCEED (>= 0.5), EXTEND (NOT YET at 5,500 steps: one extension to 8,000) or STOP
#   --measurable:  after e2k stage 2: the named positive passes and one large book meets both conditions, or STOP
#   (no flag):     e32k against e2k on the deciding book; without e2k s1 it says whether s1 is to be run
#   python benchmarks/sparse_capacity/sc_dr2_verdict.py [--t1 | --measurable] [--selftest]
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc_aff_verdict2 as V2  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
POS, BIG = "256", ("1024", "2048", "4096")
TPF = 4
BAND_LO, BAND_HI, TARGET, CEIL = 0.05, 0.50, 0.25, 0.8   # BAND_HI and TARGET in units of e2k's explicit aff (objection 3)
EXEC_FLOOR, N_AFF = 0.5, 2048                             # each arm keeps the execution at the end of stage 2 (objection 13)
MARGIN, NSE, GAIN_MIN = 0.10, 4.0, 0.05
T1_STEPS, T1_EXT = 5500, 8000


def se_mean(v):
    n = len(v); mu = sum(v) / n
    return (sum((x - mu) ** 2 for x in v) / (n - 1) / n) ** 0.5 if n > 1 else 0.0


def per_fn(items):
    return [sum(items[i:i + TPF]) / TPF for i in range(0, len(items), TPF)]


# ------------------------------------------------------------------------------------------------ stage 1 (e32k)
def t1(r5, curves, r8=None):
    """The rule of the AFF calibration v2 on e32k at 5,500 steps; NOT YET gives the one extension to 8,000 steps
    (registered cap), judged on the threshold alone. A run stopped by its cap is STOP (objection 7)."""
    out, v = V2.decide(r5, curves)
    out = ["stage 1, e32k, at 5,500 steps (rule of AFF_CALIB2_PROTOCOL section 2):"] + ["  " + l for l in out]
    if r5["capped"] or r5["steps"] != T1_STEPS:
        out.append(f"STAGE 1 e32k: STOP (stopped by the cap at step {r5['steps']})"); return "STOP", out
    if v == "EXECUTES":
        out.append("STAGE 1 e32k: PROCEED"); return "PROCEED", out
    if v == "NOT YET" and not r5["capped"] and r5["steps"] == T1_STEPS:
        if r8 is None:
            out.append(f"STAGE 1 e32k: EXTEND (one extension to {T1_EXT} steps)"); return "EXTEND", out
        e4, acc = r8["e_phase4"]["acc"], r8["aff"]["acc"]
        out.append(f"extension: steps {r8['steps']} (capped: {r8['capped']}), wall {r8['wall_hours']:.2f} h; control {e4:.3f}; "
                   f"aff exact {acc:.3f} (>= {V2.PASS_ACC}), per digit {r8['aff'].get('digit')}")
        if r8["capped"] or r8["steps"] != T1_EXT:
            out.append(f"STAGE 1 e32k: STOP (the extension was stopped by the cap at step {r8['steps']})"); return "STOP", out
        if e4 > V2.CONTROL_MIN and acc >= V2.PASS_ACC:
            out.append("STAGE 1 e32k: PROCEED (extended)"); return "PROCEED", out
        out.append("STAGE 1 e32k: STOP (under 0.5 also after the extension: the two arms would not be paired)"); return "STOP", out
    why = {"VOID": "the control does not read", "CLOSED": "aff does not pass, curve flat", "NO CURVE": "no curve"}[v]
    out.append(f"STAGE 1 e32k: STOP ({why})"); return "STOP", out


# ------------------------------------------------------------------------------------------------ stage 2
def dedupe(curves):
    """One curve per step, the last written (a resume replays the steps since the checkpoint; objection 9)."""
    by = {}
    for c in curves:
        by[c["step"]] = c
    return [by[k] for k in sorted(by)]


def ctl_max(r, book):
    p = r["p"]; o = r["oracle"][book]
    tab = max(o.get("ctl_table", {}).get("exact", 0.0), o.get("ctl_excl_par", {}).get("exact", 0.0))   # B1: exclusion with parity
    return max(p[book]["ctl_copy"], p[book]["ctl_blind"], p["unseen"]["acc"], tab)


def comparable(r, name, out):
    ok = (not r["capped"]) and r["steps"] == 5500
    if not ok:
        out.append(f"{name}: stage 2 stopped at step {r['steps']} (capped {r['capped']}): not comparable")
    return ok


def above(acc, ctl, se):
    d = acc - ctl
    return d >= MARGIN and (se == 0 or d / se >= NSE), d, (d / se if se else float("inf"))


def measurable(e0, out):
    """(verdict, book): verdict YES, or NO with its cause (objection 4): POSITIVE, GRID (all books above or below the
    band), EXECUTION (e2k's explicit aff under the floor at the end of stage 2), CAPPED."""
    if not comparable(e0, "e2k s0", out):
        return "NO (CAPPED)", None
    ce = e0["aff"]["acc"]
    out.append(f"e2k s0 explicit aff at the end of stage 2 (execution ceiling): {ce:.3f}, per digit {e0['aff'].get('digit')} (floor {EXEC_FLOOR})")
    if ce < EXEC_FLOOR:
        out.append("D-R MEASURABLE AFTER e2k s0: NO (EXECUTION): the core lost the execution next to the names"); return "NO (EXECUTION)", None
    pos = e0["p"][POS]["held"]; c = ctl_max(e0, POS)
    ok_pos, d, z = above(pos["acc"], c, pos["se_fn"])
    out.append(f"named positive ({POS}) in e2k s0: {pos['acc']:.3f} against control {c:.3f}: margin {d:+.3f} ({z:.1f} SE) "
               f"-> {'PASS' if ok_pos else 'FAIL'}")
    hi, tg = BAND_HI * ce, TARGET * ce
    out.append(f"band on held-out exact: [{BAND_LO}, {hi:.3f}] (upper = {BAND_HI} x the execution ceiling), target {tg:.3f}, oracle ceiling >= {CEIL}")
    cand, side = [], []
    for b in BIG:
        acc, ceil = e0["p"][b]["held"]["acc"], e0["oracle"][b]["ceiling"]
        inb = BAND_LO <= acc <= hi and ceil >= CEIL
        side.append("above" if acc > hi else "below" if acc < BAND_LO else "in")
        out.append(f"  book {b:>5}: e2k s0 held-out {acc:.3f}, oracle ceiling {ceil:.3f} -> {'in the band' if inb else 'out'}")
        if inb:
            cand.append((abs(acc - tg), b))
    book = min(cand)[1] if cand else None
    out.append(f"deciding book: {book if book else 'NONE (no large book meets both conditions)'}")
    if not ok_pos:
        v = "NO (POSITIVE)"
    elif book is None:
        v = "NO (GRID: " + ("all above the band" if all(x == "above" for x in side) else "all below the band" if all(x == "below" for x in side)
                          else "no book in the band with its ceiling") + ")"
    else:
        v = "YES"
    out.append(f"D-R MEASURABLE AFTER e2k s0: {v}")
    return v, book


def verdict(e0, big, e1=None, t1_steps=None):
    """t1_steps: {arm: steps of its stage 1}; the explicit aff of each arm is printed beside the gain."""
    out = []
    mv, book = measurable(e0, out)
    if mv != "YES":
        out.append(f"D-R AT D256 (two-stage test): NOT MEASURABLE ({mv[4:-1]})"); return "NOT MEASURABLE", out
    if not comparable(big, "e32k s0", out) or (e1 is not None and not comparable(e1, "e2k s1", out)):
        out.append("D-R AT D256 (two-stage test): NOT COMPARABLE (a stage-2 run stopped by its cap)"); return "NOT COMPARABLE", out
    c2, c32 = e0["aff"]["acc"], big["aff"]["acc"]
    if c32 < EXEC_FLOOR:
        out.append(f"D-R AT D256 (two-stage test): NOT COMPARABLE (e32k explicit aff {c32:.3f} under the floor {EXEC_FLOOR})"); return "NOT COMPARABLE", out
    a, b0 = big["p"][book]["held"], e0["p"][book]["held"]
    c = ctl_max(big, book); ok1, d1, z1 = above(a["acc"], c, a["se_fn"])
    out.append(f"1. e32k on book {book}: {a['acc']:.3f} against its control {c:.3f}: margin {d1:+.3f} ({z1:.1f} SE) -> {'yes' if ok1 else 'no'}")
    fa, fb = per_fn(a["items"]), per_fn(b0["items"])
    gain = a["acc"] - b0["acc"]; se_p = se_mean([u - v for u, v in zip(fa, fb)])
    thr = [GAIN_MIN, NSE * se_p]
    if e1 is not None:
        s1 = e1["p"][book]["held"]["acc"]; thr.append(2 * abs(b0["acc"] - s1))
        out.append(f"   e2k s0 {b0['acc']:.3f}, e2k s1 {s1:.3f}: 2|s0 - s1| = {thr[2]:.3f}")
    need = max(thr); ok2 = gain >= need
    out.append(f"2. gain e32k - e2k s0 = {gain:+.3f}; paired SE {se_p:.4f}; threshold max({', '.join(f'{t:.3f}' for t in thr)}) = {need:.3f} "
               f"-> {'yes' if ok2 else 'no'}")
    steps = t1_steps or {}
    out.append(f"   beside the gain (addition 1): explicit aff, the execution ceiling, e2k {c2:.3f} "
               f"(stage 1 {steps.get('e2k', '?')} steps), e32k {c32:.3f} (stage 1 {steps.get('e32k', '?')} steps)")
    # objection 2: when e32k executes better than e2k beyond 2 SE, the gain is also read at e2k's execution ceiling
    se_c = ((c2 * (1 - c2) + c32 * (1 - c32)) / N_AFF) ** 0.5; sep = True
    if c32 - c2 > 2 * se_c:
        g_n = a["acc"] * c2 / c32 - b0["acc"]; sep = g_n >= need
        out.append(f"   e32k executes better by {c32 - c2:+.3f} (> 2 SE = {2 * se_c:.3f}): gain at e2k's ceiling {g_n:+.3f} "
                   f"against {need:.3f} -> {'separated' if sep else 'NOT separated from the execution'}")
    out.append(f"   readings per digit on book {book} (addition 2, not a gate): e2k {b0.get('digit')}, e32k {a.get('digit')}, "
               f"gain {[round(u - v, 4) for u, v in zip(a.get('digit', []), b0.get('digit', []))]}; computed baselines per digit: "
               f"table {e0['oracle'][book].get('ctl_table', {}).get('digit')}, exclusion {e0['oracle'][book].get('ctl_excl', {}).get('digit')}, "
               f"exclusion with parity {e0['oracle'][book].get('ctl_excl_par', {}).get('digit')}; held digits answered with an output seen "
               f"at that position: e2k {e0['oracle'][book].get('model_seen_output_share')}, e32k {big['oracle'][book].get('model_seen_output_share')}")
    out.append("   scope: the e2k and e32k cores come from two independent phase-4 runs; s0 - s1 measures the stage-2 stream order only")
    if not (ok1 and ok2):
        v = "NO D-R SIGNAL"
    elif not sep:
        v = "SIGNAL NOT SEPARATED FROM EXECUTION"
    elif e1 is None:
        v = "FIRST TWO PASS -> run e2k s1 (the third threshold needs it)"
    else:
        v = "D-R SIGNAL REGISTERED"
    out.append(f"D-R AT D256 (two-stage test): {v}")
    return v, out


def readings(runs):
    out = ["", "Readings (not the rule): per book held-out exact and digits, seen (emitted) exact"]
    for name, r in runs.items():
        if r is None:
            continue
        for b in (POS,) + BIG:
            p = r["p"][b]; seen, cnt = p.get("seen", {}).get("items"), r["oracle"][b]["seen_counts"]
            em = [ok for ok, c in zip(seen or [], cnt) if c > 0]
            o = r["oracle"][b]
            out.append(f"  {name:8s} {b:>5}: held {p['held']['acc']:.3f} digits {p['held'].get('digit')}, seen (emitted) "
                       f"{(sum(em) / len(em)) if em else float('nan'):.3f}, ceiling {o['ceiling']:.3f}, lookup ceiling "
                       f"{o.get('lookup_ceiling')}, table {o.get('ctl_table')}, exclusion {o.get('ctl_excl')}, exclusion with parity "
                       f"{o.get('ctl_excl_par')}, model's seen-output share {o.get('model_seen_output_share')}, lines per function {o['lines_per_fn']:.1f}")
        out.append(f"  {name:8s} unseen names {r['p']['unseen']['acc']:.3f}, explicit aff {r['aff']['acc']:.3f}, phase-4 explicit "
                   f"{r['e_phase4']['acc']:.3f}, K2048 {r['k'].get('2048')}, val BPB {r['val']['bpb']:.4f}")
    return out


def load(tag, name="result.json"):
    p = os.path.join(RES, tag, name)
    return json.load(open(p)) if os.path.exists(p) else None


def selftest():
    import random
    rng = random.Random(0); res = []
    def arm(accs, unseen=0.0, n=1024, aff=0.56):
        p = {}
        for b, acc in accs.items():
            nn = 256 if b == POS else n
            items = [int(rng.random() < acc) for _ in range(nn * TPF)]
            p[b] = dict(held=dict(acc=sum(items) / len(items), se_fn=se_mean(per_fn(items)), items=items, digit=[acc] * 4),
                        seen=dict(items=items[:]), ctl_copy=0.0, ctl_blind=0.0)
        p["unseen"] = dict(acc=unseen)
        return dict(p=p, aff=dict(acc=aff, digit=[0.99, 0.75, 0.75, 0.99]), steps=5500, capped=False,
                    oracle={b: dict(ceiling=0.95 if b != "4096" else 0.7, seen_counts=[1] * len(p[b]["held"]["items"]), lines_per_fn=10,
                                    ctl_table=dict(exact=1e-4, digit=[0.1] * 4)) for b in accs})
    base = {POS: 0.5, "1024": 0.40, "2048": 0.14, "4096": 0.04}       # band at aff 0.56: [0.05, 0.28], target 0.14
    e0, e1 = arm(base), arm(base)
    v, _ = verdict(e0, arm({**base, "2048": 0.30}), e1); res.append(("signal at +0.16 on the deciding book", v == "D-R SIGNAL REGISTERED"))
    v, _ = verdict(e0, arm({**base, "2048": 0.15}), e1); res.append(("no signal at +0.01", v == "NO D-R SIGNAL"))
    v, _ = verdict(e0, arm({**base, "2048": 0.30})); res.append(("no s1, first two pass: run s1", v.startswith("FIRST TWO PASS")))
    v, _ = verdict(e0, arm({**base, "2048": 0.15})); res.append(("no s1, gain fails: no signal (s1 can only raise the bar)", v == "NO D-R SIGNAL"))
    o = []; v, _ = verdict(arm({**base, POS: 0.05}), arm(base)); mv, _ = measurable(arm({**base, POS: 0.05}), o)
    res.append(("positive fails: not measurable (POSITIVE)", v == "NOT MEASURABLE" and mv == "NO (POSITIVE)"))
    mv, _ = measurable(arm({POS: 0.55, **{b: 0.50 for b in BIG}}), []); res.append(("all books above the band: GRID", mv.startswith("NO (GRID: all above")))
    mv, _ = measurable(arm({POS: 0.55, **{b: 0.01 for b in BIG}}), []); res.append(("all books below the band: GRID", mv.startswith("NO (GRID: all below")))
    mv, _ = measurable(arm(base, aff=0.45), []); res.append(("e2k execution under the floor: EXECUTION", mv == "NO (EXECUTION)"))
    ok_, book = measurable(e0, []); res.append(("deciding book closest to 0.25 x ceiling (2048)", book == "2048"))
    ok_, book = measurable(arm({**base, "2048": 0.6, "4096": 0.14}), []); res.append(("a book under the oracle ceiling 0.8 is not chosen", book != "4096"))
    big = arm({**base, "2048": 0.30}, aff=0.80)                         # e32k executes better: 0.30 x 0.56/0.80 = 0.21, gain at e2k's ceiling +0.07
    v, _ = verdict(e0, big, e1); res.append(("better execution, gain survives at e2k's ceiling: registered", v == "D-R SIGNAL REGISTERED"))
    big = arm({**base, "2048": 0.20}, aff=0.80)                         # 0.20 x 0.7 = 0.14: all of the gain is execution
    v, _ = verdict(e0, big, e1); res.append(("better execution explains the gain: not separated", v == "SIGNAL NOT SEPARATED FROM EXECUTION"))
    v, _ = verdict(e0, arm({**base, "2048": 0.30}, aff=0.45), e1); res.append(("e32k under the execution floor: not comparable", v == "NOT COMPARABLE"))
    capd = arm({**base, "2048": 0.30}); capd["capped"] = True; capd["steps"] = 5000
    v, _ = verdict(e0, capd, e1); res.append(("e32k stage 2 capped: not comparable", v == "NOT COMPARABLE"))
    res.append(("dedupe keeps the last curve per step", [c["v"] for c in dedupe([dict(step=1, v=0), dict(step=2, v=1), dict(step=1, v=2)])] == [2, 1]))
    # stage 1
    def r5(acc, capped=False, steps=5500, e4=0.95, dg=(0.9, 0.5, 0.5, 0.9)):
        return dict(steps=steps, capped=capped, wall_hours=14.0, e_phase4=dict(acc=e4),
                    aff=dict(acc=acc, n=2048, tok_acc=0.9, ctl_wrong_name=0.0, base_y_eq_x=0.0, digit=list(dg),
                             ctl_wrong_name_digit=[0.1] * 4, acc_unseen_rule=acc, n_unseen_rule=1900))
    def cv(step, acc, dg=(0.2, 0.2, 0.2, 1.0)):
        return dict(step=step, aff=dict(acc=acc, digit=list(dg)), e_phase4=dict(acc=0.95 + 0.005 * ((step // 500) % 2)))
    rising = [cv(s, 0.004 if s < 4000 else 0.05) for s in range(500, 5001, 500)]
    flat = [cv(s, 0.004) for s in range(500, 5001, 500)]
    res.append(("t1: >= 0.5 proceeds", t1(r5(0.56), flat)[0] == "PROCEED"))
    res.append(("t1: NOT YET extends", t1(r5(0.30), rising)[0] == "EXTEND"))
    res.append(("t1: flat stops", t1(r5(0.006, dg=(0.2, 0.2, 0.2, 1.0)), flat)[0] == "STOP"))
    res.append(("t1: extended and >= 0.5 proceeds", t1(r5(0.30), rising, r5(0.52, steps=8000))[0] == "PROCEED"))
    res.append(("t1: extended and under 0.5 stops", t1(r5(0.30), rising, r5(0.45, steps=8000))[0] == "STOP"))
    res.append(("t1: capped before 5,500 is not extended", t1(r5(0.30, capped=True, steps=5100), rising)[0] == "STOP"))
    res.append(("t1: capped but executing is STOP too", t1(r5(0.56, capped=True, steps=5100), flat)[0] == "STOP"))
    res.append(("t1: extension capped is STOP", t1(r5(0.30), rising, r5(0.52, capped=True, steps=7600))[0] == "STOP"))
    res.append(("t1: control at 0.7 is void, stops", t1(r5(0.56, e4=0.70), flat)[0] == "STOP"))
    for name, c in res:
        print(f"  {'ok  ' if c else 'FAIL'} {name}")
    ok = all(c for _, c in res); print("SELFTEST (DR2 verdict)", "PASS" if ok else "FAIL", f"({sum(c for _, c in res)}/{len(res)})"); return ok


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group()
    g.add_argument("--t1", action="store_true"); g.add_argument("--measurable", action="store_true"); g.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.t1:
        r5 = load("dr2_t1_e32k")
        if r5 is None:
            sys.exit("missing dr2_t1_e32k/result.json")
        curves = dedupe([d for d in (json.loads(l) for l in open(os.path.join(RES, "dr2_t1_e32k", "train.jsonl"))) if d.get("kind") == "curve"
                         and d["step"] <= T1_STEPS])
        v, out = t1(r5, curves, load("dr2_t1_e32k", f"result_{T1_EXT}.json")); fn = "dr2_t1_verdict.txt"
    else:
        e0 = load("dr2_t2_e2k_s0")
        if e0 is None:
            sys.exit("missing dr2_t2_e2k_s0/result.json")
        if a.measurable:
            out = []; measurable(e0, out); fn = "dr2_verdict_measurable.txt"
        else:
            big, e1 = load("dr2_t2_e32k_s0"), load("dr2_t2_e2k_s1")
            if big is None:
                sys.exit("missing dr2_t2_e32k_s0/result.json")
            st = {"e2k": e0["src_info"]["step"], "e32k": big["src_info"]["step"]}
            v, out = verdict(e0, big, e1, st); out += readings({"e2k s0": e0, "e2k s1": e1, "e32k s0": big}); fn = "dr2_verdict.txt"
    txt = "\n".join(out); print(txt); open(os.path.join(RES, fn), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
