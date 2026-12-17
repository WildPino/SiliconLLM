#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice: the chain of F6_CORES_PROTOCOL.md section 5, in order:
#   1. lr pilots: each core at 1.5e-3 and 3e-3, 1,000 steps of the run's schedule (sc4_train --run --pilot); then
#      sc6_verdict --pilot (the lr of each core)
#   2. dries (not measurements): each core's text run, 30 steps
#   3. text runs: hybrid, attn, m2h (sc4_train --run --core, the f6 recipe, 240 M tokens each); a run that stops by its
#      rules is VOID and the chain goes on with the next core; then sc6_verdict --text (the core choice)
#   4. D-R readings, for each core with a valid text run: dry and run of stage 1 (sc_aff_calib2 --arm f6_<core>), dry
#      and run of stage 2 (sc_dr3_named --core <core>); a failure of one core skips that core only
#   5. sc6_verdict --dr
# A crash without STOP or REFUSED is retried (twice with --resume, once for steps that do not resume); a text run stopped
# by a loss spike is rerun once at the other pilot lr (tag _fb).
#   python benchmarks/sparse_capacity/sc6_chain.py --data-dir <dir> [--from NAME]
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs"
CORES = ("hybrid", "attn", "m2h")
PILOT_LRS = ("0.0015", "0.003")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--from", dest="start", default=None)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    chain = open(os.path.join(RES, "f6c_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    tx = py + [os.path.join(HERE, "sc4_train.py")]; t1 = py + [os.path.join(HERE, "sc_aff_calib2.py")]
    t2 = py + [os.path.join(HERE, "sc_dr3_named.py")]; vd = py + [os.path.join(HERE, "sc6_verdict.py")]
    def run(name, cmd, resumable):
        """True if the step ended with exit 0; False (VOID for its core) otherwise. A crash without STOP or REFUSED is
        retried: twice with --resume for resumable steps, once from scratch for the others (second review M2)."""
        fails = 0
        while True:
            log = os.path.join(LOGS, f"{name}.log"); note(kind="start", name=name, fails=fails)
            with open(log, "a" if resumable else "w") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n"); f.flush()
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
            tail = open(log, errors="replace").read()[-4000:]; note(kind="end", name=name, rc=rc)
            if rc == 0:
                return True, tail
            if "REFUSED" in tail or "STOP" in tail or not resumable:
                note(kind="void", name=name, why=(tail.strip().splitlines() or [""])[-2][:300]); return False, tail
            fails += 1
            if fails >= (3 if resumable else 2):
                note(kind="void", name=name, why="three failures"); return False, tail
    done = lambda d: os.path.exists(os.path.join(RES, d, "result.json"))
    steps = ["pilots", "dries", "text", "text_verdict", "dr", "dr_verdict"]
    skip = steps.index(a.start) if a.start else 0
    on = lambda n: steps.index(n) >= skip
    note(kind="chain_start", pid=os.getpid(), start=a.start)
    if on("pilots"):
        for c in CORES:
            for lr in PILOT_LRS:
                if not done(f"f6c_pilot_{c}_lr{float(lr):g}"):
                    run(f"pilot_{c}_{lr}", tx + ["--run", "--pilot", "--arm", "e2k", "--core", c, "--lr", lr] + dd, False)
    ok, tail = run("pilot_verdict", vd + ["--pilot"], False)
    lrs = dict(re.findall(r"PILOT (\w+): LR ([0-9.e-]+)", tail))
    note(kind="lrs", lrs=lrs)
    cores = [c for c in CORES if c in lrs]
    if on("dries"):
        for c in list(cores):
            ok, _ = run(f"dry_text_{c}", tx + ["--dry", "--arm", "e2k", "--core", c, "--lr", lrs[c], "--dry-steps", "30"] + dd, False)
            if not ok:
                cores.remove(c)
    valid = []
    for c in cores:
        if done(f"f6c_{c}_e2k_s0") or done(f"f6c_{c}_e2k_s0_fb"):
            valid.append(c); continue
        if on("text"):
            ok, tail = run(f"text_{c}", tx + ["--run", "--resume", "--arm", "e2k", "--core", c, "--lr", lrs[c]] + dd, True)
            if not ok and "loss spike" in tail:                              # one rerun at the other pilot lr (M7)
                other = [x for x in PILOT_LRS if float(x) != float(lrs[c])][0]; note(kind="fallback", core=c, lr=other)
                ok, _ = run(f"text_{c}_fb", tx + ["--run", "--resume", "--fallback", "--arm", "e2k", "--core", c, "--lr", other] + dd, True)
            if ok:
                valid.append(c)
    if on("text_verdict"):
        run("text_verdict", vd + ["--text"], False)
    if on("dr"):
        for c in valid:
            if done(f"f6c_t2_{c}_s0"):
                continue
            if not done(f"f6c_t1_{c}"):
                ok, _ = run(f"dry_t1_{c}", t1 + ["--dry", "--arm", f"f6_{c}", "--dry-steps", "20"] + dd, False)
                ok = ok and run(f"t1_{c}", t1 + ["--run", "--resume", "--arm", f"f6_{c}"] + dd, True)[0]
                if not ok:
                    continue
            ok, _ = run(f"dry_t2_{c}", t2 + ["--dry", "--core", c, "--dry-steps", "20"] + dd, False)
            if ok:
                run(f"t2_{c}", t2 + ["--run", "--resume", "--core", c] + dd, True)
    if on("dr_verdict"):
        run("dr_verdict", vd + ["--dr"], False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
