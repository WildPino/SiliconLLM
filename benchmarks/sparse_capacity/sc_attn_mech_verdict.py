#!/usr/bin/env python3
# Sparse Capacity, mechanism test before phase 6: the registered rule of ATTN_MECH_PROTOCOL.md section 4, read from
# results/sparse_capacity/attn_mech_em1/<arm>/result.json and train.jsonl (amendment 1; the VOID run is in attn_mech/).
# It chooses nothing: it applies the rule.
#   python benchmarks/sparse_capacity/sc_attn_mech_verdict.py
#   python benchmarks/sparse_capacity/sc_attn_mech_verdict.py --selftest
import argparse, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "sparse_capacity")
PASS, M_FLOOR, CURVE_N, BACK, DECAY_FROM = 0.5, 0.03, 256, 700, 2700
FAMS = ("aff",)                                    # amendment 1: aff only


def curves(d):
    p = os.path.join(d, "train.jsonl")
    return [x for x in (json.loads(l) for l in open(p)) if x.get("kind") == "curve"] if os.path.exists(p) else []


def _m(p1, p2, n):
    return max(M_FLOOR, 3 * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n))


def arm_state(r, cv, f):
    """'executes' | 'not yet' | 'no' for family f. Not yet: under 0.5, but over the last 700 steps of the stable phase
    (curve at min(DECAY_FROM, steps) against the curve 700 steps earlier, 256 pairs each) the exact rises by its margin,
    or the mean of digits 1-3 rises by its own (768 digit readings each)."""
    y = r[f]["acc"]
    if y >= PASS:
        return "executes", dict(end=y)
    end = min(DECAY_FROM, r["steps"])
    at = [c for c in cv if 0 < c["step"] <= end]
    if not at:
        return "no", dict(end=y, note="no curve")
    cb = max(at, key=lambda c: c["step"]); ref = [c for c in cv if c["step"] <= cb["step"] - BACK]
    if not ref:
        return "no", dict(end=y, note="no reference curve")
    ca = max(ref, key=lambda c: c["step"])
    ea, eb = ca[f]["acc"], cb[f]["acc"]; da, db = (sum(c[f]["digit"][:3]) / 3 for c in (ca, cb))
    Me, Md = _m(ea, eb, CURVE_N), _m(da, db, 3 * CURVE_N)
    rising = eb - ea >= Me or db - da >= Md
    return ("not yet" if rising else "no"), dict(end=y, steps=(ca["step"], cb["step"]), exact=(ea, eb, round(Me, 3)),
                                                  digits13=(round(da, 3), round(db, 3), round(Md, 3)))


def load():
    R, C = {}, {}
    for arm in ("rope", "attn", "a2", "a1", "a4", "big1"):
        d = os.path.join(RES, "attn_mech_em1", arm)
        if os.path.exists(os.path.join(d, "result.json")):
            R[arm] = json.load(open(os.path.join(d, "result.json"))); C[arm] = curves(d)
    return R, C


def states(R, C):
    return {(a, f): arm_state(R[a], C[a], f)[0] for a in R for f in FAMS}


def needs_big1(R=None, C=None):
    if R is None:
        R, C = load()
    st = states(R, C); g = lambda a: st.get((a, "aff"), "missing")
    return g("rope") == "executes" and all(g(a) == "no" for a in ("a2", "a1", "a4"))


def decide(R, C):
    out = []
    for arm in ("rope", "attn", "a2", "a1", "a4", "big1"):
        if arm not in R:
            out.append(f"{arm}: not run"); continue
        for f in FAMS:
            s, d = arm_state(R[arm], C[arm], f)
            out.append(f"{arm:5s} {f:8s}: exact {R[arm][f]['acc']:.3f}, per digit {R[arm][f]['digit']}, wrong-name "
                       f"{R[arm][f]['ctl_wrong_name']:.3f} {R[arm][f].get('ctl_wrong_name_digit', '')}, steps {R[arm]['steps']} (capped {R[arm]['capped']}) -> {s} {d}")
    st = states(R, C); g = lambda a: st.get((a, "aff"), "missing")
    if g("rope") != "executes":
        v = "VOID (the RoPE positive control does not execute aff: the recipe or the budget does not learn the task)" + \
            (" - control not yet: propose its extension" if g("rope") == "not yet" else "")
    elif g("a2") == "executes":
        v = "TWO ATTENTIONS (a2 executes aff; layers 2 and 2 + L/2 as in H3)" + \
            (" - a1 executes too: one would suffice at this scale" if g("a1") == "executes" else "")
    elif g("a2") == "not yet":
        v = "SUSPENDED: a2 not yet; propose its extension"
    elif g("a1") == "executes":
        v = "ONE ATTENTION (a1 executes aff, a2 does not)"
    elif g("a4") == "executes":
        v = "FOUR ATTENTIONS (a4 executes aff, a1 and a2 do not; layers 1, 3, 5, 7 of 8)"
    elif "not yet" in (g("a1"), g("a4")):
        v = "SUSPENDED: " + ", ".join(a for a in ("a1", "a4") if g(a) == "not yet") + " not yet; propose the extension"
    elif g("big1") == "executes":
        v = "SIZE (no D256 hybrid executes aff, big1 does: one attention at D512)"
    elif g("big1") == "not yet":
        v = "SUSPENDED: big1 not yet; propose its extension"
    elif g("big1") == "no":
        v = "NONE (no hybrid executes aff at this budget, the RoPE control does)"
    else:
        v = "INCOMPLETE (big1 required by the rule and not run)"
    out.append("VERDICT: " + v)
    if g("rope") == "executes":                       # amendment 1: what a1 (the phase-4 core) says about D-R at D256
        dr = {"executes": "closed by the stream, not by the core (a1, the phase-4 core, executes aff with the three-part "
                          "stream): propose a cheap D-R test from the phase-4 e2k and e32k checkpoints with the easy parts "
                          "in the stream, with its hours, before phase 6",
              "not yet": "undecided (a1 not yet)",
              "no": "closure stands (a1 does not execute aff even with the three-part stream)"}.get(g("a1"), "a1 not run")
        out.append("D-R AT D256: " + dr)
    return out, v


def selftest():
    def r(y, steps=3000):
        return dict(steps=steps, capped=False, aff=dict(acc=y, digit=[0.2, 0.2, 0.2, 1], ctl_wrong_name=0),
                    affperm=dict(acc=y, digit=[0.2, 0.2, 0.2, 1], ctl_wrong_name=0))
    def cv(e2000, e2700, d2000=0.2, d2700=0.2):
        out = []
        for s in (250, 500, 1000, 1500, 2000, 2250, 2500, 2700, 2750, 3000):
            e, d = (e2000, d2000) if s <= 2000 else (e2700, d2700)
            out.append(dict(step=s, aff=dict(acc=e, digit=[d, d, d, 1]), affperm=dict(acc=e, digit=[d, d, d, 1])))
        return out
    flat = cv(0.0, 0.0)
    def run(R, C=None):
        return decide(R, C or {a: flat for a in R})[1]
    ok = [run(dict(rope=r(0.9), attn=r(0.1), a2=r(0.8), a1=r(0.7), a4=r(0.9))).startswith("TWO"),
          run(dict(rope=r(0.9), attn=r(0.1), a2=r(0.01), a1=r(0.7), a4=r(0.9))).startswith("ONE"),
          run(dict(rope=r(0.9), attn=r(0.1), a2=r(0.01), a1=r(0.01), a4=r(0.9))).startswith("FOUR"),
          run(dict(rope=r(0.9), attn=r(0.1), a2=r(0.01), a1=r(0.01), a4=r(0.01), big1=r(0.7))).startswith("SIZE"),
          run(dict(rope=r(0.9), attn=r(0.1), a2=r(0.01), a1=r(0.01), a4=r(0.01), big1=r(0.0))).startswith("NONE"),
          run(dict(rope=r(0.2), a2=r(0.8))).startswith("VOID"),
          needs_big1(dict(rope=r(0.9), a2=r(0.01), a1=r(0.01), a4=r(0.01)), {a: flat for a in ("rope", "a2", "a1", "a4")}),
          not needs_big1(dict(rope=r(0.9), a2=r(0.6), a1=r(0.01), a4=r(0.01)), {a: flat for a in ("rope", "a2", "a1", "a4")})]
    R = dict(rope=r(0.9), attn=r(0.1), a2=r(0.05), a1=r(0.01), a4=r(0.01)); C = {a: flat for a in R}
    C["a2"] = cv(0.0, 0.0, 0.20, 0.30); ok.append(run(R, C).startswith("SUSPENDED: a2"))     # digits 1-3 rise by 0.10
    C["a2"] = cv(0.0, 0.0, 0.20, 0.21); ok.append(run(R, C).startswith("INCOMPLETE"))        # flat: big1 needed
    C["a2"] = cv(0.02, 0.12); ok.append(run(R, C).startswith("SUSPENDED: a2"))               # exact rises by 0.10
    dr = lambda R: [l for l in decide(R, {a: flat for a in R})[0] if l.startswith("D-R AT D256")]
    ok.append(dr(dict(rope=r(0.9), attn=r(0.1), a2=r(0.8), a1=r(0.7), a4=r(0.9)))[0].startswith("D-R AT D256: closed by the stream"))
    ok.append(dr(dict(rope=r(0.9), attn=r(0.1), a2=r(0.8), a1=r(0.01), a4=r(0.9)))[0].startswith("D-R AT D256: closure stands"))
    ok.append(dr(dict(rope=r(0.2), a2=r(0.8))) == [])
    print("SELFTEST (mechanism verdict)", "PASS" if all(ok) else "FAIL", ok)
    return all(ok)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    R, C = load(); out, _ = decide(R, C); txt = "\n".join(out); print(txt)
    open(os.path.join(RES, "attn_mech_em1_verdict.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
