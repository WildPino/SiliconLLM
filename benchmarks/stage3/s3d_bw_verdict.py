"""Stage 3, S3D amendment 1 verdict: reads s3d_bw.json, applies the registered lines.  Chooses nothing.

Lines (S3D_AMENDMENT1_BANDWIDTH_ROWS_20261208.md):
  VOID if the run is not complete; an arm has no OK process; a row and its read arm cover different bytes; the planted control
       (the head at 4,096 rows, 4.2 MB, read only) does not read above the box's theoretical peak, 51.2 GB/s.
  Amendment 1b: the 256 arms pass a named gate (readable processes' CPU over the cell, plus 5 s of the whole machine before and
       after, each below the 4.39% bar); VOID also if the planted spinner (E1_256_spin, one thread beside E1_256) is missing or its
       named occupancy is not at or above the bar.
  Today's ceiling: E30's BW-CEIL (median of the four sizes >= 1 GB) per round, median over rounds; its best, the max.
  For each row X of E1, E1_bn, E1s, O1, H1 (medians of the rounds' medians):
    CACHED       if X or X_rd reads above 51.2 GB/s;
    OVER         if X reads above 1.03 x max(X_rd's GB/s, today's best ceiling): the dot moves its bytes faster than reading
                 them does, so it moves fewer bytes than counted;
    otherwise REAL.
  FOOTPRINT HOLDS if E1_256 <= 1.10 x E1, otherwise FOOTPRINT COSTS (sx3's experts take E1s x E1_256 / E1).
  ROWS HOLD if every row is REAL and the footprint holds; ROWS COST if every row is REAL and the footprint costs; otherwise
  ROWS DO NOT HOLD (the rows named go back to the desk).
  T1 = E1s' + O1 + H1 + A1 + 3.70, with A1 = 5.604 from S3D's session; the margin is 40.49 - T1.

Usage: python -I benchmarks/stage3/s3d_bw_verdict.py --cells C [--json J]
       python -I benchmarks/stage3/s3d_bw_verdict.py selftest
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

ARMS = ("E1", "E1_rd", "E1_256", "E1_256_rd", "E1_bn", "E1_bn_rd", "E1s", "E1s_rd", "O1", "O1_rd", "H1", "H1_rd", "H_hot_rd")
ROWS = ("E1", "E1_bn", "E1s", "O1", "H1")
PEAK, OVER, FOOT, BAR = 51.2, 1.03, 1.10, 4.39
A1_S3D, SMALL1, LINE = 5.604, 3.70, 40.49
S3D_MS = {"E1": 10.613, "E1_bn": 10.043, "E1s": 12.328, "O1": 12.114, "H1": 4.021}


def judge(cells: dict) -> dict:
    why = []
    if cells.get("verdict_input") != "COMPLETE":
        why.append(f"run: {cells.get('verdict_input')}")
    procs = [p for p in cells.get("processes", []) if p.get("status") == "OK"]
    ok = {x: [p for p in procs if p.get("arm") == x] for x in ARMS + ("E30",)}
    missing = [x for x, v in ok.items() if not v]
    if missing:
        return {"label": "VOID", "why": why + [f"no OK process: {missing}"]}
    spin = [p for p in cells.get("processes", []) if p.get("arm") == "E1_256_spin"]
    if not spin:
        why.append("planted spinner missing (E1_256_spin)")
    elif not all(p.get("named_foreign_pct", 0.0) >= BAR for p in spin):
        why.append(f"planted spinner not refused: named {[round(p.get('named_foreign_pct', 0.0), 2) for p in spin]}% against {BAR}")
    ms = {x: st.median(p["ms_median"] for p in ok[x]) for x in ARMS}
    gb = {x: st.median(p["gb_s"] for p in ok[x]) for x in ARMS}
    by = {x: st.median(p["bytes_per_step"] for p in ok[x]) for x in ARMS}
    mm = {x: [min(p["ms_median"] for p in ok[x]), max(p["ms_median"] for p in ok[x])] for x in ARMS}
    ceil_med = st.median(p["ceiling_median_gb_s"] for p in ok["E30"])
    ceil_best = max(p["ceiling_best_gb_s"] for p in ok["E30"])
    for x in ROWS + ("E1_256",):
        if by[x] != by[x + "_rd"]:
            why.append(f"{x} and its read arm cover {by[x]:.0f} and {by[x + '_rd']:.0f} bytes")
    if any(abs(p.get("units_per_layer", 0) - 4) > 1e-9 for x in ("E1", "E1_256", "E1s") for p in ok[x]):
        why.append("an expert arm did not read 4 experts per layer")
    if not gb["H_hot_rd"] > PEAK:
        why.append(f"planted control did not fire: the 4.2 MB head read {gb['H_hot_rd']:.1f} GB/s, not above {PEAK}")
    rows = {}
    for x in ROWS:
        if gb[x] > PEAK or gb[x + "_rd"] > PEAK:
            rows[x] = "CACHED"
        elif gb[x] > OVER * max(gb[x + "_rd"], ceil_best):
            rows[x] = "OVER"
        else:
            rows[x] = "REAL"
    foot = "FOOTPRINT HOLDS" if ms["E1_256"] <= FOOT * ms["E1"] else "FOOTPRINT COSTS"
    e1s = ms["E1s"] * (1.0 if foot == "FOOTPRINT HOLDS" else ms["E1_256"] / ms["E1"])
    t1 = e1s + ms["O1"] + ms["H1"] + A1_S3D + SMALL1
    out = {"ms": ms, "min_max": mm, "gb_s": gb, "bytes_per_step": by, "ceiling_median_gb_s": ceil_med, "ceiling_best_gb_s": ceil_best,
           "peak_gb_s": PEAK, "rows": rows, "dot_over_read": {x: ms[x] / ms[x + "_rd"] for x in ROWS + ("E1_256",)},
           "e1_256_over_e1": ms["E1_256"] / ms["E1"], "footprint": foot, "E1s_used": e1s, "T1": t1, "margin_ms": LINE - t1,
           "against_s3d": {x: ms[x] - S3D_MS[x] for x in ROWS},
           "big_unnamed_pct": {x: st.median(p.get("unnamed_pct", float("nan")) for p in ok[x]) for x in ("E1_256", "E1_256_rd")},
           "spinner_named_pct": [p.get("named_foreign_pct") for p in spin]}
    if why:
        out.update(label="VOID", why=why)
        return out
    if all(v == "REAL" for v in rows.values()):
        out["label"] = "ROWS HOLD" if foot == "FOOTPRINT HOLDS" else "ROWS COST"
    else:
        out["label"] = "ROWS DO NOT HOLD: " + ", ".join(f"{x} {v}" for x, v in rows.items() if v != "REAL")
    return out


def selftest() -> int:
    base_ms = {"E1": 10.6, "E1_rd": 10.4, "E1_256": 11.0, "E1_256_rd": 10.8, "E1_bn": 10.0, "E1_bn_rd": 9.9, "E1s": 12.3, "E1s_rd": 12.0,
               "O1": 12.1, "O1_rd": 12.0, "H1": 4.0, "H1_rd": 4.1, "H_hot_rd": 0.009}
    byt = {"E1": 403275776, "E1_256": 403275776, "E1_bn": 393097216, "E1s": 458332384, "O1": 468942848, "H1": 161585152, "H_hot_rd": 4210688}

    def cells(status="COMPLETE", drop=None, bytes_over=None, best=40.8, spin=8.3, **over):
        m = dict(base_ms, **over)
        procs = []
        for r in range(3):
            for a in ARMS:
                if a == drop:
                    continue
                b = byt[a[:-3] if a.endswith("_rd") and a != "H_hot_rd" else a]
                if bytes_over and a == bytes_over:
                    b += 1
                procs.append({"arm": a, "status": "OK", "round": r, "ms_median": m[a], "gb_s": b / m[a] / 1e6, "bytes_per_step": b,
                              "units_per_layer": 4.0 if a.startswith("E") else 0.0})
            procs.append({"arm": "E30", "status": "OK", "round": r, "ceiling_median_gb_s": 36.3, "ceiling_best_gb_s": best})
        if spin is not None:
            procs.append({"arm": "E1_256_spin", "status": "VOID" if spin >= 4.39 else "OK", "round": 0, "named_foreign_pct": spin})
        return {"verdict_input": status, "processes": procs}
    J = judge
    cases = [
        ("holds", J(cells())["label"] == "ROWS HOLD"),
        ("T1", abs(J(cells())["T1"] - (12.3 + 12.1 + 4.0 + 5.604 + 3.7)) < 1e-9),
        ("footprint costs", J(cells(E1_256=11.8))["label"] == "ROWS COST"),
        ("footprint scales E1s", abs(J(cells(E1_256=11.8))["E1s_used"] - 12.3 * 11.8 / 10.6) < 1e-9),
        ("edge footprint holds", J(cells(E1_256=10.6 * 1.10))["footprint"] == "FOOTPRINT HOLDS"),
        ("over: dot faster than read and ceiling", J(cells(O1=10.0, O1_rd=12.0, best=40.0))["rows"]["O1"] == "OVER"),
        ("not over: read arm itself fast", J(cells(O1=11.5, O1_rd=11.4, best=36.0))["rows"]["O1"] == "REAL"),
        ("cached", J(cells(H1=3.0, H1_rd=3.0))["rows"]["H1"] == "CACHED"),
        ("cached label", J(cells(H1=3.0, H1_rd=3.0))["label"].startswith("ROWS DO NOT HOLD")),
        ("void planted", J(cells(H_hot_rd=0.2))["label"] == "VOID"),
        ("void missing arm", J(cells(drop="E1_256_rd"))["label"] == "VOID"),
        ("void bytes", J(cells(bytes_over="O1_rd"))["label"] == "VOID"),
        ("void run", J(cells(status="VOID: pre-flight occupancy"))["label"] == "VOID"),
        ("void spinner missing", J(cells(spin=None))["label"] == "VOID"),
        ("void spinner not refused", J(cells(spin=3.0))["label"] == "VOID"),
        ("spinner refused passes", J(cells(spin=4.39))["label"] == "ROWS HOLD"),
    ]
    bad = [n for n, ok in cases if not ok]
    print(f"selftest {'PASS' if not bad else 'FAIL'} {len(cases) - len(bad)}/{len(cases)}", bad or "")
    return 1 if bad else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = judge(json.loads(a.cells.read_text(encoding="utf-8")))
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
