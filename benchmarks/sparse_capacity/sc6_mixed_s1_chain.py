#!/usr/bin/env python3
# Sparse Capacity, phase 6: the chain of F6_MIXED_EM1.md (seed 1 of D-R stage 2 for the 2-bit table and the mix), in
# order: for hybrid_engram2, then hybrid_mixed, the stage 2 dry (20 steps) and the run with --seed 1 from the same
# stage 1 checkpoint (f6c_t1_<core>.pt); then sc6_verdict --stage2-seeds (a reading, no rule). A crash without STOP or
# REFUSED is retried twice with --resume; a failed dry skips its run.
#   python benchmarks/sparse_capacity/sc6_mixed_s1_chain.py --data-dir <dir>
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs_mixed_s1"
TRITON = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"          # triton-windows, isolated (F6_SCAN_KERNEL)
CORES = (("hybrid_engram2", "table2"), ("hybrid_mixed", "mix"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.environ["PYTHONPATH"] = TRITON; os.environ["CC"] = os.path.join(TRITON, "triton", "runtime", "tcc", "tcc.exe")
    chain = open(os.path.join(RES, "f6m_s1_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    t2 = py + [os.path.join(HERE, "sc_dr3_named.py")]; vd = py + [os.path.join(HERE, "sc6_verdict.py")]
    def run(name, cmd, resumable):
        fails = 0
        while True:
            log = os.path.join(LOGS, f"{name}.log"); note(kind="start", name=name, fails=fails)
            with open(log, "a" if resumable else "w") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n"); f.flush()
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
            tail = open(log, errors="replace").read()[-4000:]; note(kind="end", name=name, rc=rc)
            if rc == 0:
                return True
            if "REFUSED" in tail or "STOP" in tail or not resumable:
                note(kind="void", name=name, why=(tail.strip().splitlines() or [""])[-2][:300]); return False
            fails += 1
            if fails >= 3:
                note(kind="void", name=name, why="three failures"); return False
    note(kind="chain_start", pid=os.getpid())
    for core, short in CORES:
        if os.path.exists(os.path.join(RES, f"f6c_t2_{core}_s1", "result.json")):
            continue
        if not (run(f"dry_t2_{short}_s1", t2 + ["--dry", "--core", core, "--seed", "1", "--dry-steps", "20"] + dd, False)
                and run(f"t2_{short}_s1", t2 + ["--run", "--resume", "--core", core, "--seed", "1"] + dd, True)):
            note(kind="reading_lost", name=f"stage 2 seed 1 of {core}")
    run("stage2_seeds", vd + ["--stage2-seeds"], False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
