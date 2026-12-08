"""Stage 3, S3D verdict: reads s3d_cells.json, part 1's two parities and part 2's reuse, applies the registered lines.  Chooses nothing.

Lines (S3D_BAL_IN_ENGINE_TWO_TOKEN_STEP_PROTOCOL_20261207.md):
  VOID if a check fails (rel_err >= 0.02, wrong rows <= 0.5, two columns against one > 1e-5; attention, two queries in one call
       against two calls > 1e-5); the time does not move with context (A1_512 >= 0.6 A1); mini's parity fails (top-1 disagreement
       > 0.0820 or |NLL difference| > 0.01) or the planted parity passes; an arm without an OK process; the cell's own count of
       distinct experts per layer is not 4 (one token), 8, 6, 4 (E2 sharing 0, 2, 4).
  ROW HOLDS if E1 <= 1.10 x 14.02 = 15.42 ms (medians of the rounds' medians), otherwise ROW COSTS.
  T1 = E1s + O1 + H1 + A1 + 3.70;  T2 = E2_tr + O2 + H2 + A2 + 7.40;  T2_0 the same with E2_0;  draft 1.5 ms.
  alpha_line = (T2_0 + 1.5 - 40.49) / (40.49 + T2_0 - T2);  alpha_be = (T2_0 + 1.5 - T1) / (T1 + T2_0 - T2).
  SPECULATION CAN REACH THE LINE if alpha_line <= 0.85, otherwise CANNOT REACH THE LINE.
Reported: every arm's ms with min..max, ratios, sx3's form with every measured row and its distance from the line, part 2's reuse.

Usage: python -I benchmarks/stage3/s3d_verdict.py --cells C --parity P --planted Q --reuse R [--json J]
       python -I benchmarks/stage3/s3d_verdict.py selftest
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

DESK_E1, DESK = 14.02, {"E1_bn": 13.77, "E1s": 15.44, "O1": 15.25, "H1": 4.14, "A1": 5.57}
HOLD = 1.10
SMALL1, SMALL2, DRAFT, LINE, ALPHA = 3.70, 7.40, 1.5, 40.49, 0.85
A3_TOP1, NLL_TOL = 0.0820, 0.01
ARMS = ("E1", "E1_bn", "E1s", "E2_0", "E2_2", "E2_4", "E2_tr", "O1", "O2", "H1", "H2", "A1", "A2", "A1_512")
UNITS = {"E1": 4, "E1_bn": 4, "E1s": 4, "E2_0": 8, "E2_2": 6, "E2_4": 4}


def parity_ok(p: dict) -> bool:
    return 1 - p.get("top1_agreement", 0) <= A3_TOP1 and abs(p.get("nll_diff", 1)) <= NLL_TOL


def arm_of(p: dict) -> str:
    """The arm a process ran, read from its command line.  s3d_cells.py up to 318bdfd let the cell's RESULT line overwrite its own
    arm name with the cell's (E2, O, H, A), so the name comes from the arguments, which the runner checked against CONFIG."""
    cmd = [str(x) for x in p.get("cmd", [])]
    if "--arm" not in cmd:
        return p.get("arm", "")
    opt = lambda k, d: cmd[cmd.index(k) + 1] if k in cmd else d  # noqa: E731
    a = opt("--arm", "")
    if a == "E2":
        return f"E2_{opt('--share', '0')}"
    if a in ("O", "H"):
        return f"{a}{opt('--ny', '1')}"
    if a == "A":
        return "A1_512" if opt("--ctx", "2048") == "512" else f"A{opt('--nq', '1')}"
    return a


def judge(cells: dict, par: dict, planted: dict, reuse: dict) -> dict:
    why = []
    if cells.get("verdict_input") != "COMPLETE":
        why.append(f"run: {cells.get('verdict_input')}")
    ok = {x: [p for p in cells.get("processes", []) if p.get("status") == "OK" and arm_of(p) == x] for x in ARMS}
    missing = [x for x, v in ok.items() if not v]
    if missing:
        return {"label": "VOID", "why": why + [f"no OK process: {missing}"]}
    for name, c in cells.get("checks", {}).items():
        if name == "A":
            if not (c.get("att_one_vs_two", 1) <= 1e-5 and c.get("ik_fail", 1) == 0):
                why.append(f"check A: {c}")
            continue
        mats = {k: v for k, v in c.items() if isinstance(v, dict)}
        if not mats or not all(m.get("rel_err", 1) < 0.02 and m.get("rel_err_wrong", 0) > 0.5 and m.get("two_cols", 1) <= 1e-5
                               for m in mats.values()):
            why.append(f"check {name}: {c}")
    if set(cells.get("checks", {})) != {"E1", "E1_bn", "E1s", "O", "H", "A"}:
        why.append(f"checks missing: {sorted(cells.get('checks', {}))}")
    for x, u in UNITS.items():
        if any(abs(p.get("units_per_layer", 0) - u) > 1e-9 for p in ok[x]):
            why.append(f"{x} read {[p.get('units_per_layer') for p in ok[x]]} experts per layer, not {u}")
    if any(p.get("ik_fail", 1) for v in ok.values() for p in v):
        why.append("ik refused a call")
    ms = {x: st.median(p["ms_median"] for p in v) for x, v in ok.items()}
    mm = {x: [min(p["ms_median"] for p in v), max(p["ms_median"] for p in v)] for x, v in ok.items()}
    if not ms["A1_512"] < 0.6 * ms["A1"]:
        why.append(f"time does not move with context: {ms['A1_512']:.3f} vs {ms['A1']:.3f}")
    if not parity_ok(par):
        why.append(f"mini parity: top1 {par.get('top1_agreement')}, nll diff {par.get('nll_diff')}")
    if parity_ok(planted):
        why.append(f"planted parity passes: top1 {planted.get('top1_agreement')}, nll diff {planted.get('nll_diff')}")
    t1 = ms["E1s"] + ms["O1"] + ms["H1"] + ms["A1"] + SMALL1
    t2 = ms["E2_tr"] + ms["O2"] + ms["H2"] + ms["A2"] + SMALL2
    t20 = ms["E2_0"] + ms["O2"] + ms["H2"] + ms["A2"] + SMALL2
    a_line = (t20 + DRAFT - LINE) / (LINE + t20 - t2)
    a_be = (t20 + DRAFT - t1) / (t1 + t20 - t2)
    out = {"ms": ms, "min_max": mm, "row_line_ms": HOLD * DESK_E1, "e1_minus_desk": ms["E1"] - DESK_E1, "e1_minus_e1_bn": ms["E1"] - ms["E1_bn"],
           "against_desk": {x: ms[x] - d for x, d in DESK.items()},
           "ratios": {"E2_4/E1s": ms["E2_4"] / ms["E1s"], "E2_2/E1s": ms["E2_2"] / ms["E1s"], "E2_0/E1s": ms["E2_0"] / ms["E1s"],
                      "E2_tr/E1s": ms["E2_tr"] / ms["E1s"], "O2/O1": ms["O2"] / ms["O1"], "H2/H1": ms["H2"] / ms["H1"],
                      "A2/A1": ms["A2"] / ms["A1"], "A1_512/A1": ms["A1_512"] / ms["A1"]},
           "T1": t1, "T2": t2, "T2_0": t20, "sx3_form_ms": t1, "line_ms": LINE, "sx3_over_line_ms": t1 - LINE,
           "tok_s_plain": 1e3 / t1, "alpha_line": a_line, "alpha_be": a_be, "alpha_bar": ALPHA,
           "speculation_at_085_ms": (ALPHA * t2 + (1 - ALPHA) * t20 + DRAFT) / (1 + ALPHA),
           "parity": par, "planted": planted, "reuse": {k: reuse.get(k) for k in ("rho", "rho_far", "rho_random", "slot_repeat", "union3", "trace_rho")}}
    if why:
        out.update(label="VOID", why=why)
        return out
    out["row"] = "ROW HOLDS" if ms["E1"] <= HOLD * DESK_E1 else "ROW COSTS"
    out["speculation"] = "SPECULATION CAN REACH THE LINE" if a_line <= ALPHA else "SPECULATION CANNOT REACH THE LINE"
    out["label"] = f"{out['row']}; {out['speculation']}"
    return out


def selftest() -> int:
    base = {"E1": 14.5, "E1_bn": 13.9, "E1s": 15.8, "E2_0": 30.5, "E2_2": 25.0, "E2_4": 22.0, "E2_tr": 26.0, "O1": 15.0, "O2": 17.0,
            "H1": 4.2, "H2": 4.6, "A1": 5.6, "A2": 6.5, "A1_512": 1.4}
    mat = {"rel_err": 0.007, "rel_err_wrong": 1.4, "two_cols": 0.0}
    good_checks = {"E1": {"arm": "E1", "experts": mat, "experts_down": mat}, "E1_bn": {"arm": "E1_bn", "experts": mat, "experts_down": mat},
                   "E1s": {"arm": "E1s", "experts": mat, "experts_down": mat, "slot": mat}, "O": {"arm": "O", "organs": mat},
                   "H": {"arm": "H", "head": mat}, "A": {"arm": "A", "att_one_vs_two": 3e-7, "ik_fail": 0}}

    def cells(status="COMPLETE", checks=None, drop=None, units=None, **over):
        m = dict(base, **over)
        procs = [{"arm": a, "status": "OK", "round": r, "ms_median": m[a] + 0.01 * (r - 1), "ik_fail": 0,
                  "units_per_layer": (units or {}).get(a, UNITS.get(a, 0.0))} for r in range(3) for a in ARMS if a != drop]
        return {"verdict_input": status, "processes": procs, "checks": checks or good_checks}
    par, bad_par = {"top1_agreement": 0.97, "nll_diff": 0.002}, {"top1_agreement": 0.70, "nll_diff": 0.4}
    reuse = {"rho": 0.3}
    J = lambda c, p=par, q=bad_par: judge(c, p, q, reuse)  # noqa: E731
    bad_chk = dict(good_checks, E1s={"arm": "E1s", "experts": mat, "experts_down": mat, "slot": dict(mat, rel_err=0.3)})
    t1 = 15.8 + 15.0 + 4.2 + 5.6 + 3.7
    cases = [
        ("holds and reaches", J(cells())["label"] == "ROW HOLDS; SPECULATION CAN REACH THE LINE"),
        ("costs", J(cells(E1=15.5))["row"] == "ROW COSTS"),
        ("edge holds", J(cells(E1=15.41))["row"] == "ROW HOLDS"),
        ("cannot reach", J(cells(E2_tr=40.0, E2_0=40.0))["speculation"] == "SPECULATION CANNOT REACH THE LINE"),
        ("alpha formula", abs(J(cells())["alpha_line"] - ((30.5 + 17 + 4.6 + 6.5 + 7.4 + 1.5 - 40.49) / (40.49 + 30.5 - 26.0))) < 1e-9),
        ("T1", abs(J(cells())["T1"] - t1) < 1e-6),
        ("void check", J(cells(checks=bad_chk))["label"] == "VOID"),
        ("void missing check", J(cells(checks={k: v for k, v in good_checks.items() if k != "A"}))["label"] == "VOID"),
        ("void context", J(cells(A1_512=4.0))["label"] == "VOID"),
        ("void parity", J(cells(), p=bad_par)["label"] == "VOID"),
        ("void planted passes", J(cells(), q=par)["label"] == "VOID"),
        ("void missing arm", J(cells(drop="E2_tr"))["label"] == "VOID"),
        ("void sharing not done", J(cells(units={"E2_4": 8.0}))["label"] == "VOID"),
        ("void run", J(cells(status="VOID: pre-flight occupancy"))["label"] == "VOID"),
        ("names from the command", [arm_of({"arm": "E2", "cmd": ["x", "--arm", "E2", "--share", "2"]}),
                                    arm_of({"arm": "O", "cmd": ["x", "--arm", "O", "--ny", "2"]}),
                                    arm_of({"arm": "A", "cmd": ["x", "--arm", "A", "--ctx", "512", "--nq", "1"]}),
                                    arm_of({"arm": "A", "cmd": ["x", "--arm", "A", "--ctx", "2048", "--nq", "2", "--a2", "one"]}),
                                    arm_of({"arm": "E2_tr", "cmd": ["x", "--arm", "E2_tr", "--trace", "t"]})]
         == ["E2_2", "O2", "A1_512", "A2", "E2_tr"]),
    ]
    bad = [n for n, ok in cases if not ok]
    print(f"selftest {'PASS' if not bad else 'FAIL'} {len(cases) - len(bad)}/{len(cases)}", bad or "")
    return 1 if bad else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    for x in ("--cells", "--parity", "--planted", "--reuse"):
        ap.add_argument(x, type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rd = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    out = judge(rd(a.cells), rd(a.parity), rd(a.planted), rd(a.reuse))
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
