#!/usr/bin/env python3
# Sparse Capacity, phase 5: the parity cells P of F5_ENGINE_PROTOCOL.md for e8k and e32k, in order: export, reference and
# null-twin logits (GPU), engine logits at 1 and 6 threads and the planted control (CPU, not a timing), the comparison.
#
#   python benchmarks/sparse_capacity/sc5_chain.py [--arms e8k e32k]
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
F5 = "E:/SiliconLLM_Artifacts/sparse_capacity/f5"
IDS = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data/ts_m0.u16"
VAL_OFF, N, SEQ = "2249895426", "65536", "512"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", default=["e8k", "e32k"]); a = ap.parse_args()
    py = sys.executable; eng = os.path.join(F5, "bin", "sc5_engine.exe")
    log = open(os.path.join(F5, "chain.log"), "a")
    def run(name, cmd):
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} START {name}\n"); log.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} END {name} rc={rc}\n"); log.flush()
        if rc != 0:
            sys.exit(f"{name} failed (rc {rc})")
    for arm in a.arms:
        model = os.path.join(F5, f"{arm}.sc5")
        run(f"export {arm}", [py, os.path.join(HERE, "sc5_export.py"), "--arm", arm])
        run(f"ref {arm}", [py, os.path.join(HERE, "sc5_parity.py"), "--dump", "--arm", arm])
        run(f"null {arm}", [py, os.path.join(HERE, "sc5_parity.py"), "--dump", "--arm", arm, "--null"])
        for kind, extra in (("engine", ["--threads", "1"]), ("engine_t6", ["--threads", "6"]), ("plant_a2", ["--threads", "6", "--plant", "a2"])):
            run(f"{kind} {arm}", [eng, model, "--dump", IDS, VAL_OFF, N, SEQ, os.path.join(F5, f"{arm}_{kind}.f32")] + extra)
        run(f"compare {arm}", [py, os.path.join(HERE, "sc5_parity.py"), "--compare", "--arm", arm])
    log.write("CHAIN DONE\n"); log.flush()


if __name__ == "__main__":
    main()
