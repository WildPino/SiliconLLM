#!/usr/bin/env python3
# Sparse Capacity, D-R: the chain of the run that hosts the large-procedure-book probe (DR_PROC_BIG_PROTOCOL.md
# section 5), in order:
#   1. e2k s0; sc_dr_verdict.py --measurable-only: if the probe is not measurable, the chain stops (no larger run)
#   2. e2k s1, e32k s0 (and e8k s0 with --with-e8k); sc_dr_verdict.py
# Pause: a run exits with code 3 when the PAUSE file exists (checkpoint saved). The chain then waits until the file is
# removed and resumes the same run (--resume); a pause is not a failure. A run that exits with STOP or REFUSED stops the
# chain; any other failure is resumed up to twice.
#
#   python benchmarks/sparse_capacity/sc_dr_chain.py --data-dir <dir> [--from-step N] [--with-e8k]
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/dr"
PAUSE = os.path.join(LOGS, "PAUSE")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--from-step", type=int, default=0)
    ap.add_argument("--with-e8k", action="store_true")
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    chain = open(os.path.join(RES, "dr_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = sys.executable
    tr = [py, os.path.join(HERE, "sc_dr_train.py"), "--run", "--resume", "--data-dir", a.data_dir]
    vd = [py, os.path.join(HERE, "sc_dr_verdict.py")]
    steps = [("run_e2k_s0", tr + ["--arm", "e2k", "--seed", "0"], True),
             ("measurable", vd + ["--measurable-only"], False),
             ("run_e2k_s1", tr + ["--arm", "e2k", "--seed", "1"], True),
             ("run_e32k_s0", tr + ["--arm", "e32k", "--seed", "0"], True)]
    if a.with_e8k:
        steps.append(("run_e8k_s0", tr + ["--arm", "e8k", "--seed", "0"], True))
    steps.append(("verdict", vd, False))
    note(kind="chain_start", pid=os.getpid(), from_step=a.from_step, with_e8k=a.with_e8k)
    for k, (name, cmd, resumable) in enumerate(steps):
        if k < a.from_step:
            continue
        fails = 0
        while True:
            log = os.path.join(LOGS, f"{name}.log")
            note(kind="start", step=k, name=name, fails=fails)
            with open(log, "a") as f:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            tail = open(log, errors="replace").read()[-4000:]
            note(kind="end", step=k, name=name, rc=rc)
            if rc == 0:
                break
            if rc == 3 and "PAUSED" in tail:
                note(kind="paused", name=name)
                while os.path.exists(PAUSE):
                    time.sleep(60)
                note(kind="unpaused", name=name); continue
            if "STOP" in tail or "REFUSED" in tail or not resumable:
                note(kind="chain_stop", name=name, why="STOP/REFUSED or not resumable"); return
            fails += 1
            if fails >= 3:
                note(kind="chain_stop", name=name, why="three failures"); return
        if name == "measurable":
            txt = open(os.path.join(RES, "dr_verdict_measurable.txt")).read()
            if "D-R MEASURABLE AFTER e2k s0: YES" not in txt:
                note(kind="chain_stop", name=name, why="the probe is not measurable after e2k s0: no larger run"); return
    note(kind="chain_done")


if __name__ == "__main__":
    main()
