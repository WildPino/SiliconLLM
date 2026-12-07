#!/usr/bin/env python3
# Sparse Capacity, phase 5 (D-M): the time cell T and the gates of the engine (F5_ENGINE_PROTOCOL.md sections 2-3).
# Machine free: the D-R run paused (its PAUSE file), nothing else on the CPU. For e2k, e8k, e32k at 1 and 6 threads:
# sc5_engine --bench on 4,096 validation tokens, 5 repetitions after 64 warm-up tokens; e2k twice at 1 thread (the
# ratio's own dispersion). Then G-T and, with the parity files, the phase verdict. It prints the numbers; the rule is the
# registered one.
#
#   python benchmarks/sparse_capacity/sc5_time.py            (the cell, then the verdict)
#   python benchmarks/sparse_capacity/sc5_time.py --verdict  (the verdict from the saved cell)
import argparse, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
F5 = "E:/SiliconLLM_Artifacts/sparse_capacity/f5"
ENGINE = os.path.join(F5, "bin", "sc5_engine.exe")
IDS = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data/ts_m0.u16"
VAL_OFF, NTOK, REPS = 2249895426, 4096, 5
RATIO_MED, RATIO_WORST = 0.8, 0.75


def bench(arm, threads):
    cmd = [ENGINE, os.path.join(F5, f"{arm}.sc5"), "--bench", IDS, str(VAL_OFF), str(NTOK), "--threads", str(threads), "--reps", str(REPS)]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    cfg = next(l for l in out.splitlines() if l.startswith("CONFIG"))
    line = next(l for l in out.splitlines() if l.startswith("BENCH"))
    toks = [float(v) for v in line.split(":")[1].split("(")[0].split()]
    rss = float(re.search(r"rss_GB ([0-9.]+)", line).group(1))
    return dict(arm=arm, threads=threads, tok_s=toks, median=statistics.median(toks), rss_gb=rss, config=cfg)


def cell():
    rows = []
    for threads in (1, 6):
        for arm in ("e2k", "e8k", "e32k"):
            r = bench(arm, threads); rows.append(r); print(json.dumps({k: v for k, v in r.items() if k != "config"}), flush=True)
    r = bench("e2k", 1); r["repeat"] = True; rows.append(r); print(json.dumps({k: v for k, v in r.items() if k != "config"}), flush=True)
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), ntok=NTOK, reps=REPS, rows=rows)
    json.dump(rec, open(os.path.join(RES, "f5_time.json"), "w"), indent=1)


def verdict():
    rec = json.load(open(os.path.join(RES, "f5_time.json"))); out = []
    def get(arm, thr, rep=False):
        return next(r for r in rec["rows"] if r["arm"] == arm and r["threads"] == thr and r.get("repeat", False) == rep)
    for thr in (1, 6):
        for arm in ("e2k", "e8k", "e32k"):
            r = get(arm, thr); out.append(f"{arm:5s} {thr} thread(s): median {r['median']:.1f} tok/s, min {min(r['tok_s']):.1f}, max {max(r['tok_s']):.1f}, RSS {r['rss_gb']:.3f} GB")
    a, b = get("e2k", 1), get("e2k", 1, True)
    out.append(f"control: e2k against itself, ratio of medians {b['median'] / a['median']:.3f} (worst {min(b['tok_s']) / max(a['tok_s']):.3f})")
    e8, e32 = get("e8k", 1), get("e32k", 1)
    med, worst = e32["median"] / e8["median"], min(e32["tok_s"]) / max(e8["tok_s"])
    gt = med >= RATIO_MED and worst > RATIO_WORST
    out.append(f"G-T (1 thread): e32k / e8k median {med:.3f} (>= {RATIO_MED}), worst {worst:.3f} (> {RATIO_WORST}) -> {'PASS' if gt else 'FAIL'}")
    e8t, e32t = get("e8k", 6), get("e32k", 6)
    out.append(f"reading, 6 threads: e32k / e8k median {e32t['median'] / e8t['median']:.3f}")
    gp = {}
    for arm in ("e8k", "e32k"):
        p = os.path.join(RES, f"f5_parity_{arm}.json")
        gp[arm] = json.load(open(p)).get("verdict", "missing") if os.path.exists(p) else "missing"
        out.append(f"G-P {arm}: {gp[arm]}")
    ok = gt and all(v == "PARITY PASS" for v in gp.values())
    out.append(f"D-M, PHASE 5: {'PASS' if ok else 'FAIL or incomplete'}")
    txt = "\n".join(out); print(txt); open(os.path.join(RES, "f5_verdict.txt"), "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verdict", action="store_true"); a = ap.parse_args()
    if not a.verdict:
        cell()
    verdict()


if __name__ == "__main__":
    main()
