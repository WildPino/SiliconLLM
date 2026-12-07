#!/usr/bin/env python3
# Sparse Capacity, D-R: the verdict of the large-procedure-book probe (DR_PROC_BIG_PROTOCOL.md sections 3-4), from the
# result files of sc_dr_train.py. It prints the numbers and applies the registered rule; it chooses nothing else.
#   --measurable-only: after e2k s0, the conduction gate of section 5 (the named positive passes in e2k, and one large
#   book meets both conditions of section 3); the chain stops if it does not.
#
#   python benchmarks/sparse_capacity/sc_dr_verdict.py [--measurable-only] [--selftest]
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
POS, BIG = "512", ("2048", "4096", "8192", "16384", "32768")
TPF = 4                                                                     # answers per function (sc_proc_big.TEST_PER_FN)
BAND, TARGET, CEIL = (0.05, 0.50), 0.25, 0.8
MARGIN, NSE, GAIN_MIN = 0.10, 4.0, 0.05


def se_mean(v):
    n = len(v); mu = sum(v) / n
    return (sum((x - mu) ** 2 for x in v) / (n - 1) / n) ** 0.5 if n > 1 else 0.0


def per_fn(items):
    return [sum(items[i:i + TPF]) / TPF for i in range(0, len(items), TPF)]


def ctl_max(r, book):
    p = r["p"]; return max(p[book]["ctl_copy"], p[book]["ctl_blind"], p["unseen"]["acc"])


def above(acc, ctl, se):
    """Margin over the control of at least MARGIN and NSE standard errors."""
    d = acc - ctl
    return d >= MARGIN and (se == 0 or d / se >= NSE), d, (d / se if se else float("inf"))


def measurable(e0, out):
    pos = e0["p"][POS]["held"]; c = ctl_max(e0, POS)
    ok_pos, d, z = above(pos["acc"], c, pos["se_fn"])
    out.append(f"named positive (512) in e2k s0: {pos['acc']:.3f} against control {c:.3f}: margin {d:+.3f} ({z:.1f} SE) -> {'PASS' if ok_pos else 'FAIL'}")
    cand = []
    for b in BIG:
        acc, ceil = e0["p"][b]["held"]["acc"], e0["oracle"][b]["ceiling"]
        inb = BAND[0] <= acc <= BAND[1] and ceil >= CEIL
        out.append(f"  book {b:>5}: e2k s0 held-out {acc:.3f}, oracle ceiling {ceil:.3f} -> {'in the band' if inb else 'out'}")
        if inb:
            cand.append((abs(acc - TARGET), b))
    book = min(cand)[1] if cand else None
    out.append(f"deciding book: {book if book else 'NONE (no large book meets both conditions)'}")
    return ok_pos and book is not None, book


def verdict(e0, e1, big, mid=None):
    out = []
    ok, book = measurable(e0, out)
    if not ok:
        out.append("D-R PROBE: NOT MEASURABLE in this run"); return "NOT MEASURABLE", out
    a, b0 = big["p"][book]["held"], e0["p"][book]["held"]
    c = ctl_max(big, book); ok1, d1, z1 = above(a["acc"], c, a["se_fn"])
    out.append(f"1. e32k on book {book}: {a['acc']:.3f} against its control {c:.3f}: margin {d1:+.3f} ({z1:.1f} SE) -> {'yes' if ok1 else 'no'}")
    fa, fb = per_fn(a["items"]), per_fn(b0["items"])
    gain = a["acc"] - b0["acc"]; se_p = se_mean([u - v for u, v in zip(fa, fb)])
    thr = [GAIN_MIN, NSE * se_p]
    if e1 is not None:
        s1 = e1["p"][book]["held"]["acc"]; thr.append(2 * abs(b0["acc"] - s1))
        out.append(f"   e2k s0 {b0['acc']:.3f}, e2k s1 {s1:.3f}: 2|s0 - s1| = {thr[2]:.3f}")
    need = max(thr)
    ok2 = gain >= need
    out.append(f"2. gain e32k - e2k s0 = {gain:+.3f}; paired SE {se_p:.4f}; threshold max({', '.join(f'{t:.3f}' for t in thr)}) = {need:.3f} -> {'yes' if ok2 else 'no'}")
    ok3 = True
    if mid is not None:
        m_ = mid["p"][book]["held"]["acc"]; ok3 = b0["acc"] < m_ < a["acc"]
        out.append(f"3. monotone e2k < e8k < e32k: {b0['acc']:.3f} < {m_:.3f} < {a['acc']:.3f} -> {'yes' if ok3 else 'no'}")
    else:
        out.append("3. no middle arm: monotonicity not read")
    if e1 is None:
        v = "READING ONLY (no second e2k seed: the rule does not register a signal)"
    else:
        v = "D-R SIGNAL REGISTERED" if ok1 and ok2 and ok3 else "NO D-R SIGNAL"
    out.append(f"D-R PROBE: {v}")
    return v, out


def readings(runs):
    """Seen against held-out per book, the seen items split by how many times the run trained on them."""
    out = ["", "Readings (not the rule): seen items by emissions in that run (0 = never trained, excluded from 'seen')"]
    for name, r in runs.items():
        if r is None:
            continue
        for b in (POS,) + BIG:
            seen, cnt = r["p"][b].get("seen", {}).get("items"), r["oracle"][b]["seen_counts"]
            if seen is None:
                continue
            by = {}
            for ok, c in zip(seen, cnt):
                k = "0" if c == 0 else "1" if c == 1 else "2-4" if c <= 4 else "5+"
                by.setdefault(k, []).append(ok)
            emitted = [ok for ok, c in zip(seen, cnt) if c > 0]
            out.append(f"  {name:8s} {b:>5}: held {r['p'][b]['held']['acc']:.3f}, seen (emitted) "
                       f"{(sum(emitted) / len(emitted)) if emitted else float('nan'):.3f}; "
                       + ", ".join(f"{k}: {sum(v) / len(v):.3f} (n {len(v)})" for k, v in sorted(by.items())))
    return out


def load(tag):
    p = os.path.join(RES, tag, "result.json")
    return json.load(open(p)) if os.path.exists(p) else None


def selftest():
    import random
    rng = random.Random(0)
    def arm(accs, unseen=0.0, n=1024):
        p = {}
        for b, acc in accs.items():
            items = [int(rng.random() < acc) for _ in range(n * TPF)]
            p[b] = dict(held=dict(acc=sum(items) / len(items), se_fn=se_mean(per_fn(items)), items=items),
                        seen=dict(items=items[:]), ctl_copy=0.0, ctl_blind=0.0)
        p["unseen"] = dict(acc=unseen)
        return dict(p=p, oracle={b: dict(ceiling=0.95 if b != "32768" else 0.6, seen_counts=[1] * (n * TPF)) for b in accs})
    base = {POS: 0.99, "2048": 0.9, "4096": 0.6, "8192": 0.3, "16384": 0.1, "32768": 0.02}
    e0, e1 = arm(base), arm(base)
    res = []
    v, o = verdict(e0, e1, arm({**base, "8192": 0.45})); res.append(("signal when e32k is +0.15 on the deciding book", v == "D-R SIGNAL REGISTERED"))
    v, o = verdict(e0, e1, arm({**base, "8192": 0.31})); res.append(("no signal at +0.01", v == "NO D-R SIGNAL"))
    v, o = verdict(e0, None, arm({**base, "8192": 0.45})); res.append(("no second seed: reading only", v.startswith("READING ONLY")))
    v, o = verdict(arm({**base, POS: 0.05}), e1, arm(base)); res.append(("positive fails: not measurable", v == "NOT MEASURABLE"))
    flat = {POS: 0.99, **{b: 0.95 for b in BIG}}
    v, o = verdict(arm(flat), e1, arm(flat)); res.append(("all books saturated: not measurable", v == "NOT MEASURABLE"))
    ok_, book = measurable(e0, []); res.append(("the deciding book is the one closest to 0.25 (8192)", book == "8192"))
    lowceil = arm({**base, "8192": 0.6, "16384": 0.6, "32768": 0.25})
    ok_, book = measurable(lowceil, []); res.append(("a book under the ceiling 0.8 is not chosen (32768 at 0.25)", book != "32768"))
    for name, c in res:
        print(f"  {'ok  ' if c else 'FAIL'} {name}")
    ok = all(c for _, c in res); print("SELFTEST (D-R verdict)", "PASS" if ok else "FAIL"); return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--measurable-only", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    e0 = load("dr_e2k_s0")
    if e0 is None:
        sys.exit("missing dr_e2k_s0/result.json")
    if a.measurable_only:
        out = []; ok, _ = measurable(e0, out); out.append(f"D-R MEASURABLE AFTER e2k s0: {'YES' if ok else 'NO'}")
        txt = "\n".join(out); print(txt); open(os.path.join(RES, "dr_verdict_measurable.txt"), "w").write(txt + "\n"); return
    e1, big, mid = load("dr_e2k_s1"), load("dr_e32k_s0"), load("dr_e8k_s0")
    if big is None:
        sys.exit("missing dr_e32k_s0/result.json")
    v, out = verdict(e0, e1, big, mid)
    out += readings({"e2k s0": e0, "e2k s1": e1, "e8k s0": mid, "e32k s0": big})
    txt = "\n".join(out); print(txt); open(os.path.join(RES, "dr_verdict.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
