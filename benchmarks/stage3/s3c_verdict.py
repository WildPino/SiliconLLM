"""Stage 3, S3C verdict: reads s3c_cells.json and s3c_parity.json, applies the registered lines, prints the label.  Chooses nothing.

Lines (S3C_IK_ATTENTION_IN_ENGINE_PROTOCOL_20261129.md):
  VOID if a check fails: the engine's own attention rel_err > 1e-4, ik's (engine or ggml) >= 0.02, either wrong KV head <= 0.5;
       the time does not move with context (eng_ik_512 >= 0.6 eng_ik); mini's parity fails (top-1 disagreement > 0.0820, A3's
       tolerance from llama.cpp's own floor, amendment 1; or |mean NLL difference| > 0.01 nats); an arm without an OK process.
  PORT HOLDS  if eng_ik <= 1.10 x ggml_ik (medians of the rounds' medians): ik's kernel keeps its speed in the engine's pool.
  PORT COSTS  otherwise.
Reported: every arm's ms with min..max; eng_ik - 5.95 (the desk's row); sx3's form on flash's desk with eng_ik in place of 5.95.

Usage: python -I benchmarks/stage3/s3c_verdict.py --cells benchmarks/stage3/results/s3c_cells.json --parity benchmarks/stage3/results/s3c_parity.json
           [--json benchmarks/stage3/results/s3c_verdict.json]
       python -I benchmarks/stage3/s3c_verdict.py selftest
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

DESK_ATT_MS = 5.95      # stage 2: ik's flash path, q8_0, ggml's pool, the row the desk carries
SX3_FORM_MS = 44.47     # S3A: sx3's form on flash's desk
LINE_MS = 40.49
HOLD_RATIO = 1.10
A3_TOP1 = 0.0820       # C50-A2b: twice llama.cpp's own top-1 disagreement (4.10%), A3's registered tolerance (amendment 1)
ARMS = ("eng_ik", "eng_own", "ggml_ik", "eng_ik_512")


def judge(cells: dict, par: dict) -> dict:
    why = []
    ok = {x: [p for p in cells.get("processes", []) if p.get("status") == "OK" and p.get("arm") == x] for x in ARMS}
    if cells.get("verdict_input") != "COMPLETE":
        why.append(f"run: {cells.get('verdict_input')}")
    missing = [x for x, v in ok.items() if not v]
    if missing:
        why.append(f"no OK process: {missing}")
        return {"label": "VOID", "why": why}
    ch = cells.get("checks", {})
    own, ik = ch.get("own", {}), ch.get("ik", {})
    if not (own.get("rel_err", 1) <= 1e-4 and own.get("rel_err_wrong_head", 0) > 0.5):
        why.append(f"engine's own attention check: {own}")
    if not (ik.get("rel_err", 1) < 0.02 and ik.get("rel_err_wrong_head", 0) > 0.5):
        why.append(f"engine's ik attention check: {ik}")
    if not all(p.get("rel_err", 1) < 0.02 and p.get("rel_err_wrong", 0) > 0.5 for p in ok["ggml_ik"]):
        why.append("ggml_ik check")
    ms = {x: st.median(p["ms_median"] for p in v) for x, v in ok.items()}
    mm = {x: [min(p["ms_median"] for p in v), max(p["ms_median"] for p in v)] for x, v in ok.items()}
    if not ms["eng_ik_512"] < 0.6 * ms["eng_ik"]:
        why.append(f"time does not move with context: {ms['eng_ik_512']:.3f} vs {ms['eng_ik']:.3f}")
    if not (1 - par.get("top1_agreement", 0) <= A3_TOP1 and abs(par.get("nll_diff", 1)) <= 0.01):
        why.append(f"mini parity: top1 {par.get('top1_agreement')}, nll diff {par.get('nll_diff')}")
    ratio = ms["eng_ik"] / ms["ggml_ik"]
    out = {"ms": ms, "min_max": mm, "ratio_eng_ik_over_ggml_ik": ratio, "hold_ratio": HOLD_RATIO,
           "eng_ik_minus_desk_ms": ms["eng_ik"] - DESK_ATT_MS, "eng_own_over_eng_ik": ms["eng_own"] / ms["eng_ik"],
           "sx3_form_ms": SX3_FORM_MS - DESK_ATT_MS + ms["eng_ik"], "line_ms": LINE_MS,
           "sx3_over_line_ms": SX3_FORM_MS - DESK_ATT_MS + ms["eng_ik"] - LINE_MS, "parity": par}
    if why:
        out.update(label="VOID", why=why)
        return out
    out["label"] = "PORT HOLDS" if ratio <= HOLD_RATIO else "PORT COSTS"
    return out


def selftest() -> int:
    def cells(eng_ik=6.0, own=11.0, gg=5.95, e512=2.0, chk=True, status="COMPLETE"):
        procs = []
        for r in range(3):
            for a, m in (("eng_ik", eng_ik), ("eng_own", own), ("ggml_ik", gg), ("eng_ik_512", e512)):
                p = {"arm": a, "status": "OK", "ms_median": m + 0.01 * r, "round": r}
                if a == "ggml_ik":
                    p.update(rel_err=0.006, rel_err_wrong=1.3)
                procs.append(p)
        c = {"own": {"rel_err": 0.0, "rel_err_wrong_head": 1.4}, "ik": {"rel_err": 0.0027 if chk else 0.5, "rel_err_wrong_head": 1.4}}
        return {"verdict_input": status, "processes": procs, "checks": c}
    par = {"top1_agreement": 0.995, "nll_diff": 0.001}
    cases = [
        ("holds", judge(cells(), par)["label"] == "PORT HOLDS"),
        ("costs", judge(cells(eng_ik=7.0), par)["label"] == "PORT COSTS"),
        ("edge holds at 1.10", judge(cells(eng_ik=5.95 * 1.10 - 0.02), par)["label"] == "PORT HOLDS"),
        ("void check", judge(cells(chk=False), par)["label"] == "VOID"),
        ("void context", judge(cells(e512=5.0), par)["label"] == "VOID"),
        ("void parity", judge(cells(), {"top1_agreement": 0.9, "nll_diff": 0.001})["label"] == "VOID"),
        ("parity at the A3 floor", judge(cells(), {"top1_agreement": 0.9778, "nll_diff": -0.005})["label"] == "PORT HOLDS"),
        ("void nll", judge(cells(), {"top1_agreement": 0.99, "nll_diff": 0.05})["label"] == "VOID"),
        ("void run", judge(cells(status="VOID: pre-flight occupancy"), par)["label"] == "VOID"),
        ("sx3 form", abs(judge(cells(eng_ik=6.95, gg=6.9), par)["sx3_form_ms"] - (44.47 + 1.0)) < 0.05),
    ]
    bad = [n for n, ok in cases if not ok]
    print(f"selftest {'PASS' if not bad else 'FAIL'} {len(cases) - len(bad)}/{len(cases)}", bad or "")
    return 1 if bad else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--parity", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = judge(json.loads(a.cells.read_text(encoding="utf-8")), json.loads(a.parity.read_text(encoding="utf-8")))
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
