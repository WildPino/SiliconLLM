#!/usr/bin/env python3
# Sparse Capacity, phase 6: the chain of F6_ENGRAM_EM1.md (the equal-bytes cell), in order:
#   0. selftests: sc6_engram (with the planted control of the 2-bit table), sc6_verdict
#   1. table lr pilot: hybrid_engram2 at table multipliers 1 and 5, 1,000 steps each; sc6_verdict --engram2-pilot
#   2. the 2-bit table arm: dry (30 steps), text run (240 M tokens; a loss spike reruns it once at the other multiplier,
#      tag _fb)
#   3. the fused/lever parity on its trained checkpoint (sc6_engram --parity)
#   4. sc6_verdict --engram-bytes (the bank run, the empty table and the bank's parity are those of F6_ENGRAM)
# A crash without STOP or REFUSED is retried (twice with --resume, once for steps that do not resume).
#   python benchmarks/sparse_capacity/sc6_bytes_chain.py --data-dir <dir>
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs_bytes"
TRITON = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"          # triton-windows, isolated (F6_SCAN_KERNEL)
LR = "0.003"                                                           # the hybrid's pilot lr (F6_CORES)
CKPT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"                     # sc6_cores.CKPT_ROOT
MULTS = ("1", "5")
CORE = "hybrid_engram2"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.environ["PYTHONPATH"] = TRITON; os.environ["CC"] = os.path.join(TRITON, "triton", "runtime", "tcc", "tcc.exe")
    chain = open(os.path.join(RES, "f6b_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    tx = py + [os.path.join(HERE, "sc4_train.py")]; vd = py + [os.path.join(HERE, "sc6_verdict.py")]
    eg = py + [os.path.join(HERE, "sc6_engram.py")]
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
                return True, tail
            if "REFUSED" in tail or "STOP" in tail or not resumable:
                note(kind="void", name=name, why=(tail.strip().splitlines() or [""])[-2][:300]); return False, tail
            fails += 1
            if fails >= (3 if resumable else 2):
                note(kind="void", name=name, why="three failures"); return False, tail
    done = lambda d: os.path.exists(os.path.join(RES, d, "result.json"))
    note(kind="chain_start", pid=os.getpid())
    ok = run("selftest_engram", eg, False)[0] and run("selftest_verdict", vd + ["--selftest"], False)[0]
    if not ok:
        note(kind="chain_stop", why="selftest"); return
    for tm in MULTS:
        if not done(f"f6c_pilot_{CORE}_lr{float(LR):g}_tm{float(tm):g}"):
            run(f"pilot_tm{tm}", tx + ["--run", "--pilot", "--arm", "e2k", "--core", CORE, "--lr", LR, "--table-mult", tm] + dd, False)
    ok, tail = run("pilot_verdict", vd + ["--engram2-pilot"], False)
    mm = re.findall(r"PILOT TABLE MULT: ([0-9.]+)", tail)
    if not mm:
        note(kind="chain_stop", why="no pilot"); return
    tm = mm[0]; note(kind="table_mult", table_mult=tm)
    table_ok = done(f"f6c_{CORE}_e2k_s0") or done(f"f6c_{CORE}_e2k_s0_fb")
    if not table_ok:
        ok, _ = run("dry_table2", tx + ["--dry", "--arm", "e2k", "--core", CORE, "--lr", LR, "--table-mult", tm, "--dry-steps", "30"] + dd, False)
        if ok:
            ok, tail = run("text_table2", tx + ["--run", "--resume", "--arm", "e2k", "--core", CORE, "--lr", LR, "--table-mult", tm] + dd, True)
            if not ok and "loss spike" in tail:
                other = [x for x in MULTS if float(x) != float(tm)][0]; note(kind="fallback", table_mult=other)
                ok, _ = run("text_table2_fb", tx + ["--run", "--resume", "--fallback", "--arm", "e2k", "--core", CORE, "--lr", LR,
                                                     "--table-mult", other] + dd, True)
        table_ok = ok
    if not table_ok:
        note(kind="chain_stop", why="no 2-bit table run"); return
    fb = done(f"f6c_{CORE}_e2k_s0_fb")
    out = os.path.join(RES, f"f6e_parity_{CORE}.json")
    if not os.path.exists(out):
        run(f"parity_{CORE}", eg + ["--parity", "--core", CORE, "--ckpt", f"{CKPT}/f6c_{CORE}_e2k_s0{'_fb' if fb else ''}/last.pt", "--out", out] + dd, False)
    run("verdict", vd + ["--engram-bytes"], False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
