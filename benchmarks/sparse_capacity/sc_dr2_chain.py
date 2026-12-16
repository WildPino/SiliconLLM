#!/usr/bin/env python3
# Sparse Capacity, D-R at D256, the two-stage test: the chain of DR2_PROTOCOL.md section 4, in order, with its stops:
#   0. dries (not measurements): e2k stage 2, 300 steps, gate: explicit aff on all 2,048 pairs >= 0.5; under it, one
#      dry of 600 steps with the same gate, else STOP (the stream is to be redone); e32k stage 1, 20 steps (host path, checkpoint round trip, final readings timed);
#      e32k stage 2 from phase 4's e32k, 20 steps (host path of stage 2)
#   1. e2k stage 2 s0; sc_dr2_verdict.py --measurable: NO -> STOP
#   2. e32k stage 1 (5,500 steps); sc_dr2_verdict.py --t1: PROCEED / EXTEND / STOP; EXTEND -> one extension to 8,000
#      steps (--steps 8000 --resume), then --t1 again: PROCEED / STOP
#   3. e32k stage 2 s0; sc_dr2_verdict.py: "FIRST TWO PASS" -> 4, else done
#   4. e2k stage 2 s1; sc_dr2_verdict.py
# A run that exits with STOP or REFUSED stops the chain; any other failure is resumed up to twice (--resume).
#   python benchmarks/sparse_capacity/sc_dr2_chain.py --data-dir <dir> [--from NAME]
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/dr2"
F4_E32K = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e32k_s0/last.pt"
DRY_GATE = 0.5


def dry_rec(log):
    for l in open(log, errors="replace"):
        if l.startswith("DRY DONE "):
            return json.loads(l[len("DRY DONE "):])
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--from", dest="start", default=None)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    chain = open(os.path.join(RES, "dr2_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    t1 = py + [os.path.join(HERE, "sc_aff_calib2.py")]; t2 = py + [os.path.join(HERE, "sc_dr2_named.py")]
    vd = py + [os.path.join(HERE, "sc_dr2_verdict.py")]
    def run(name, cmd, resumable):
        fails = 0
        while True:
            log = os.path.join(LOGS, f"{name}.log"); note(kind="start", name=name, fails=fails)
            with open(log, "a" if resumable else "w") as f:                  # B3: a verdict or dry log holds only its own call
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n"); f.flush()
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
            tail = open(log, errors="replace").read()[-4000:]; note(kind="end", name=name, rc=rc)
            if rc == 0:
                return log, tail
            if "STOP" in tail or "REFUSED" in tail or not resumable:
                note(kind="chain_stop", name=name, why="STOP/REFUSED or not resumable"); sys.exit(1)
            fails += 1
            if fails >= 3:
                note(kind="chain_stop", name=name, why="three failures"); sys.exit(1)
    steps = ["dry_t2_e2k", "dry_t1_e32k", "dry_t2_e32k", "t2_e2k_s0", "t1_e32k", "t2_e32k_s0", "t2_e2k_s1"]
    skip = steps.index(a.start) if a.start else 0
    note(kind="chain_start", pid=os.getpid(), start=a.start)
    def on(name):
        return steps.index(name) >= skip
    if on("dry_t2_e2k"):
        log, _ = run("dry_t2_e2k", t2 + ["--dry", "--arm", "e2k", "--dry-steps", "300"] + dd, False)
        rec = dry_rec(log)
        if rec is None or not rec["aff_full"] >= DRY_GATE:
            # objection 13: a dip right after the names enter is not yet a stream to redo; one dry of 600 steps decides
            note(kind="dry_retry", aff_full=rec and rec["aff_full"])
            log, _ = run("dry_t2_e2k_600", t2 + ["--dry", "--arm", "e2k", "--dry-steps", "600"] + dd, False)
            rec = dry_rec(log)
            if rec is None or not rec["aff_full"] >= DRY_GATE:
                note(kind="chain_stop", name="dry_t2_e2k", why=f"explicit aff in the 600-step dry {rec and rec['aff_full']} < {DRY_GATE}: the stream is to be redone"); sys.exit(1)
    if on("dry_t1_e32k"):
        run("dry_t1_e32k", t1 + ["--dry", "--arm", "e32k", "--dry-steps", "20"] + dd, False)
    if on("dry_t2_e32k"):
        run("dry_t2_e32k", t2 + ["--dry", "--arm", "e32k", "--dry-steps", "20", "--src", F4_E32K] + dd, False)
    if on("t2_e2k_s0"):
        run("t2_e2k_s0", t2 + ["--run", "--resume", "--arm", "e2k", "--seed", "0"] + dd, True)
        _, tail = run("measurable", vd + ["--measurable"], False)
        if "D-R MEASURABLE AFTER e2k s0: YES" not in tail:
            note(kind="chain_stop", name="measurable", why="not measurable after e2k: no e32k run"); sys.exit(0)
    if on("t1_e32k"):
        if not os.path.exists(os.path.join(RES, "dr2_t1_e32k", "result.json")):
            run("t1_e32k", t1 + ["--run", "--resume", "--arm", "e32k"] + dd, True)
        _, tail = run("t1_verdict", vd + ["--t1"], False)
        if "STAGE 1 e32k: EXTEND" in tail:
            run("t1_e32k_ext", t1 + ["--run", "--resume", "--arm", "e32k", "--steps", "8000"] + dd, True)
            _, tail = run("t1_verdict_ext", vd + ["--t1"], False)
        if "STAGE 1 e32k: PROCEED" not in tail:
            note(kind="chain_stop", name="t1_verdict", why="e32k stage 1 does not execute"); sys.exit(0)
    if on("t2_e32k_s0"):
        run("t2_e32k_s0", t2 + ["--run", "--resume", "--arm", "e32k", "--seed", "0"] + dd, True)
        _, tail = run("verdict", vd, False)
        if "FIRST TWO PASS" not in tail:
            note(kind="chain_done", why="verdict without s1 is final"); return
    if on("t2_e2k_s1"):
        run("t2_e2k_s1", t2 + ["--run", "--resume", "--arm", "e2k", "--seed", "1"] + dd, True)
        run("verdict_s1", vd, False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
