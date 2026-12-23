#!/usr/bin/env python3
# Sparse Capacity, phase 6: the chain of F6_ENGRAM_PROTOCOL.md section 3, in order:
#   0. selftests: sc6_engram (with its planted control), sc6_verdict
#   1. the fused scan's training check: the hybrid e2k with the fused scan, the first 4,000 steps of the F6_CORES hybrid
#      run (same init, data, lr), then sc6_verdict --engram-check; FAIL stops the chain (the arms would not be paired);
#      and the fused/lever parity on the trained F6_CORES hybrid checkpoint (sc6_engram --parity)
#   2. table lr pilot: hybrid_engram at table multipliers 1 and 5, 1,000 steps each; sc6_verdict --engram-pilot
#   3. the table arm: dry (30 steps), text run (240 M tokens; a loss spike reruns it once at the other multiplier, tag
#      _fb), the fused/lever parity on its trained checkpoint, stage 1 (sc_aff_calib2 --arm f6_hybrid_engram) and
#      stage 2 (sc_dr3_named --core hybrid_engram), each with its dry
#   4. the no-memory control: dry and text run of hybrid_empty (the same module, one row per head), the same multiplier
#   5. sc6_verdict --engram
# A crash without STOP or REFUSED is retried (twice with --resume, once for steps that do not resume).
#   python benchmarks/sparse_capacity/sc6_engram_chain.py --data-dir <dir> [--from NAME]
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs_engram"
TRITON = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"          # triton-windows, isolated (F6_SCAN_KERNEL)
LR = "0.003"                                                           # the hybrid's pilot lr (F6_CORES)
CKPT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"                     # sc6_cores.CKPT_ROOT
MULTS = ("1", "5")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--from", dest="start", default=None)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.environ["PYTHONPATH"] = TRITON; os.environ["CC"] = os.path.join(TRITON, "triton", "runtime", "tcc", "tcc.exe")
    chain = open(os.path.join(RES, "f6e_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    tx = py + [os.path.join(HERE, "sc4_train.py")]; t1 = py + [os.path.join(HERE, "sc_aff_calib2.py")]
    t2 = py + [os.path.join(HERE, "sc_dr3_named.py")]; vd = py + [os.path.join(HERE, "sc6_verdict.py")]
    eg = py + [os.path.join(HERE, "sc6_engram.py")]
    def parity(core, ck):
        out = os.path.join(RES, f"f6e_parity_{core}.json")
        if not os.path.exists(out):
            run(f"parity_{core}", eg + ["--parity", "--core", core, "--ckpt", ck, "--out", out] + dd, False)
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
    steps = ["selftest", "check", "pilots", "table", "t1", "t2", "empty", "verdict"]
    skip = steps.index(a.start) if a.start else 0
    on = lambda n: steps.index(n) >= skip
    note(kind="chain_start", pid=os.getpid(), start=a.start)
    if on("selftest"):
        ok = run("selftest_engram", py + [os.path.join(HERE, "sc6_engram.py")], False)[0] and \
             run("selftest_verdict", vd + ["--selftest"], False)[0]
        if not ok:
            note(kind="chain_stop", why="selftest"); return
    if on("check"):
        if not done("f6c_hybrid_fused_e2k_s0"):
            ok, _ = run("check_fused", tx + ["--run", "--resume", "--arm", "e2k", "--core", "hybrid_fused", "--lr", LR] + dd, True)
            if not ok:
                note(kind="chain_stop", why="check run void"); return
        ok, tail = run("check_verdict", vd + ["--engram-check"], False)
        if not ok:
            note(kind="chain_stop", why="FUSED SCAN CHECK: FAIL" if "FUSED SCAN CHECK: FAIL" in tail else "check verdict did not run"); return
        parity("hybrid", f"{CKPT}/f6c_hybrid_e2k_s0/last.pt")
    if on("pilots"):
        for tm in MULTS:
            if not done(f"f6c_pilot_hybrid_engram_lr{float(LR):g}_tm{float(tm):g}"):
                run(f"pilot_tm{tm}", tx + ["--run", "--pilot", "--arm", "e2k", "--core", "hybrid_engram", "--lr", LR, "--table-mult", tm] + dd, False)
    ok, tail = run("pilot_verdict", vd + ["--engram-pilot"], False)
    mm = re.findall(r"PILOT TABLE MULT: ([0-9.]+)", tail)
    if not mm:
        note(kind="chain_stop", why="no pilot"); return
    tm = mm[0]; note(kind="table_mult", table_mult=tm)
    table_ok = done("f6c_hybrid_engram_e2k_s0") or done("f6c_hybrid_engram_e2k_s0_fb")
    if on("table") and not table_ok:
        ok, _ = run("dry_table", tx + ["--dry", "--arm", "e2k", "--core", "hybrid_engram", "--lr", LR, "--table-mult", tm, "--dry-steps", "30"] + dd, False)
        if ok:
            ok, tail = run("text_table", tx + ["--run", "--resume", "--arm", "e2k", "--core", "hybrid_engram", "--lr", LR, "--table-mult", tm] + dd, True)
            if not ok and "loss spike" in tail:
                other = [x for x in MULTS if float(x) != float(tm)][0]; note(kind="fallback", table_mult=other)
                ok, _ = run("text_table_fb", tx + ["--run", "--resume", "--fallback", "--arm", "e2k", "--core", "hybrid_engram", "--lr", LR,
                                                    "--table-mult", other] + dd, True)
        table_ok = ok
    if table_ok:
        fb = os.path.exists(os.path.join(RES, "f6c_hybrid_engram_e2k_s0_fb", "result.json"))
        parity("hybrid_engram", f"{CKPT}/f6c_hybrid_engram_e2k_s0{'_fb' if fb else ''}/last.pt")
    if table_ok and on("t1") and not done("f6c_t1_hybrid_engram"):
        ok, _ = run("dry_t1_table", t1 + ["--dry", "--arm", "f6_hybrid_engram", "--dry-steps", "20"] + dd, False)
        table_ok = ok and run("t1_table", t1 + ["--run", "--resume", "--arm", "f6_hybrid_engram"] + dd, True)[0]
    if table_ok and on("t2") and not done("f6c_t2_hybrid_engram_s0"):
        ok, _ = run("dry_t2_table", t2 + ["--dry", "--core", "hybrid_engram", "--dry-steps", "20"] + dd, False)
        if ok:
            run("t2_table", t2 + ["--run", "--resume", "--core", "hybrid_engram"] + dd, True)
    if on("empty") and not done("f6c_hybrid_empty_e2k_s0"):
        ok, _ = run("dry_empty", tx + ["--dry", "--arm", "e2k", "--core", "hybrid_empty", "--lr", LR, "--table-mult", tm, "--dry-steps", "30"] + dd, False)
        if ok:
            run("text_empty", tx + ["--run", "--resume", "--arm", "e2k", "--core", "hybrid_empty", "--lr", LR, "--table-mult", tm] + dd, True)
    if on("verdict"):
        run("verdict", vd + ["--engram"], False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
