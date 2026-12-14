#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: the registered rule of the explicit calibration v2 (AFF_CALIB2_PROTOCOL.md section 3):
# the rule of AFF_CALIB_PROTOCOL.md section 3 on aff alone, with the outcomes for D-R written before the run. Reads
# results/sparse_capacity/aff_calib2/result.json and the curves of train.jsonl. It chooses nothing.
#   python benchmarks/sparse_capacity/sc_aff_verdict2.py
#   python benchmarks/sparse_capacity/sc_aff_verdict2.py --selftest
import argparse, json, math, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "sparse_capacity")
PASS_ACC, CONTROL_MIN = 0.5, 0.7
ORDER = ("aff",)                                 # v2: aff only
CURVE_N, FINAL_N, M_FLOOR, E4_FROM, E4_TO = 256, 2048, 0.02, 2500, 5000


def margin(y34, yend, s_e4):
    se = math.sqrt(y34 * (1 - y34) / CURVE_N + yend * (1 - yend) / FINAL_N)
    return max(M_FLOOR, 3 * se, 3 * s_e4), se


DIG13 = (0, 1, 2)          # v2, reviewer objection 1: the first three digits (the last was already 1.000 in v1)


def d13(rec):
    return sum(rec["digit"][k] for k in DIG13) / len(DIG13)


def decide(r, curves):
    """r: result.json; curves: the curve records of train.jsonl. Returns (lines, verdict)."""
    out = []; e4 = r["e_phase4"]["acc"]
    out.append(f"steps {r['steps']} (capped: {r['capped']}), wall {r['wall_hours']:.2f} h")
    out.append(f"control: phase-4 explicit {e4:.3f} (must be > {CONTROL_MIN})")
    for f in ORDER:
        x = r[f]
        out.append(f"{f:8s}: exact {x['acc']:.3f} on {x['n']} held-out pairs (>= {PASS_ACC}), tokens {x['tok_acc']:.3f}, "
                   f"wrong-name control {x['ctl_wrong_name']:.3f}, test pairs with y == x {x['base_y_eq_x']:.3f}")
        out.append(f"          per digit {x.get('digit')}, wrong-name per digit {x.get('ctl_wrong_name_digit')}; exact on the "
                   f"{x.get('n_unseen_rule')} test pairs whose rule never appeared {x.get('acc_unseen_rule')} (readings)")
    if not e4 > CONTROL_MIN:
        out.append("VERDICT: VOID (the phase-4 explicit fell to the control limit: the instrument does not read)")
        return out, "VOID"
    passing = [f for f in ORDER if r[f]["acc"] >= PASS_ACC]
    if passing:
        out.append(f"VERDICT: EXECUTES ({passing[0]})")
        out.append("D-R AT D256: closed by the stream, not by the core -> propose a cheap D-R test from phase 4's e2k and "
                   "e32k checkpoints with the easy parts in the stream, with the hours (no run without the go)")
        return out, "EXECUTES"
    # no variant passes: the shape of the curves (amendment of 2026-12-11)
    q = 0.75 * r["steps"]
    before = [c for c in curves if 0 < c["step"] <= q]
    if not before:
        out.append("VERDICT: NOT YET JUDGEABLE (no curve point before 3/4 of the run)")
        return out, "NO CURVE"
    c34 = max(before, key=lambda c: c["step"])
    e4s = [c["e_phase4"]["acc"] for c in curves if E4_FROM <= c["step"] <= E4_TO]
    s_e4 = statistics.stdev(e4s) if len(e4s) >= 2 else 0.0
    out.append(f"curve rule: y34 at step {c34['step']} ({CURVE_N} pairs), phase-4 explicit SD over steps {E4_FROM}-{E4_TO}: "
               f"{s_e4:.4f} ({len(e4s)} readings)")
    rising = []
    for f in ORDER:
        y34, yend = c34[f]["acc"], r[f]["acc"]; M, se = margin(y34, yend, s_e4)
        out.append(f"  {f:8s}: y34 {y34:.3f}, end {yend:.3f}, delta {yend - y34:+.3f}, margin {M:.3f} "
                   f"(floor {M_FLOOR}, 3 SE {3 * se:.3f}, 3 s_e4 {3 * s_e4:.3f}) -> {'RISING' if yend - y34 >= M else 'flat'}")
        if yend - y34 >= M:
            rising.append(f)
        # v2: the exact is about the product of the digits, so it hides progress on digits 1-3 (0.21 -> 0.33 moves the
        # exact by ~0.027, under v1's margin). The mean of digits 1-3 rising by its own margin also means NOT YET. Its
        # standard error is taken per item (256 and 2,048), conservative for a mean of three correlated digits.
        if "digit" in c34[f] and "digit" in r[f]:
            p34, pend = d13(c34[f]), d13(r[f]); Md, sed = margin(p34, pend, s_e4)
            out.append(f"  {f:8s}: digits 1-3 mean y34 {p34:.3f}, end {pend:.3f}, delta {pend - p34:+.3f}, margin {Md:.3f} "
                       f"(3 SE {3 * sed:.3f}) -> {'RISING' if pend - p34 >= Md else 'flat'}")
            if pend - p34 >= Md and f not in rising:
                rising.append(f)
    if rising:
        out.append(f"VERDICT: NOT YET ({', '.join(rising)} still rising): D-R at D256 not decided; propose the cost of an extension "
                   "with its own rule, written before")
        return out, "NOT YET"
    out.append("VERDICT: DOES NOT KNOW (aff does not pass, curve flat)")
    out.append("D-R AT D256: stays closed, also with the three-part stream; D-R goes to phase 6")
    return out, "CLOSED"


def selftest():
    ok = []
    def rr(a2, e4=0.88, steps=5500, dg=(0.2, 0.2, 0.2, 1.0)):
        return dict(steps=steps, capped=False, wall_hours=9.5, e_phase4=dict(acc=e4),
                    aff=dict(acc=a2, n=2048, tok_acc=0.7, ctl_wrong_name=0.0, base_y_eq_x=0.0, digit=list(dg), ctl_wrong_name_digit=[0.1] * 4,
                             acc_unseen_rule=a2, n_unseen_rule=1900))
    def cv(step, a2, e4=0.88, dg=(0.2, 0.2, 0.2, 1.0)):
        return dict(step=step, aff=dict(acc=a2, digit=list(dg)), e_phase4=dict(acc=e4))
    flat = [cv(s, 0.0, 0.88 + 0.01 * ((s // 500) % 2)) for s in range(500, 5001, 500)]
    ok.append(decide(rr(0.004), flat)[1] == "CLOSED")
    ok.append(decide(rr(0.30), flat[:7] + [cv(4000, 0.10)] + flat[8:])[1] == "NOT YET")
    ok.append(decide(rr(0.62), flat)[1] == "EXECUTES")
    ok.append(decide(rr(0.50), flat)[1] == "EXECUTES")                        # the threshold is inclusive
    ok.append(decide(rr(0.62, e4=0.65), flat)[1] == "VOID")
    ok.append(decide(rr(0.62, e4=0.70), flat)[1] == "VOID")                   # the control must be strictly above 0.7
    noisy = [cv(s, 0.20, 0.88 + (0.06 if (s // 500) % 2 else -0.06)) for s in range(500, 5001, 500)]
    ok.append(decide(rr(0.26), noisy)[1] == "CLOSED")                         # +0.06 inside 3 SD of a noisy control
    ok.append(decide(rr(0.036, dg=(0.33, 0.33, 0.33, 1.0)), flat)[1] == "NOT YET")   # objection 1: exact flat, digits rising
    ok.append(decide(rr(0.012, dg=(0.22, 0.23, 0.22, 1.0)), flat)[1] == "CLOSED")    # digits within the margin
    print("SELFTEST (verdict rule v2)", "PASS" if all(ok) else "FAIL", ok)
    return all(ok)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    run = os.path.join(RES, "aff_calib2")
    r = json.load(open(os.path.join(run, "result.json")))
    curves = [d for d in (json.loads(l) for l in open(os.path.join(run, "train.jsonl"))) if d.get("kind") == "curve"]
    out, _ = decide(r, curves)
    txt = "\n".join(out); print(txt); open(os.path.join(RES, "aff_calib2_verdict.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
