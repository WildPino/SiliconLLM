#!/usr/bin/env python3
# Sparse Capacity, phase 6: the chain of F6_MIXED_PROTOCOL.md section 3 (core, bank and table together), in order:
#   0. selftests: sc4_train (the router at E = 1,536 against brute force at k = 128 and 16), sc6_engram (the mix's
#      total, share and bytes, its forward with the table off = the bank model's, the planted controls), sc6_verdict
#   2. stages 1 and 2 of the D-R readings for the 2-bit table of EM1 (hybrid_engram2), each with its dry: a reading
#   3. the bankless arm (hybrid_dense): dry (30 steps) and text run (240 M tokens)
#   4. the table multiplier pilot on the mix, 1 and 5, 1,000 steps each; sc6_verdict --mixed-pilot
#   5. the mix (hybrid_mixed): dry (30 steps), text run (240 M tokens; a loss spike reruns it once at the other
#      multiplier, tag _fb)
#   6. the fused/lever parity on its trained checkpoint (sc6_engram --parity)
#   7. stages 1 and 2 for the mix, each with its dry
#   8. sc6_verdict --mixed
# Step 1 of the protocol (the CPU reading of the table read) is a bench on an idle machine: it runs after the chain.
# A crash without STOP or REFUSED is retried (twice with --resume, once for steps that do not resume). A reading that
# fails (the stages) is noted and the chain goes on; a text run that fails skips what depends on it.
#   python benchmarks/sparse_capacity/sc6_mixed_chain.py --data-dir <dir> [--from NAME]
import argparse, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs_mixed"
TRITON = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"          # triton-windows, isolated (F6_SCAN_KERNEL)
LR = "0.003"                                                           # the hybrid's pilot lr (F6_CORES)
CKPT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"                     # sc6_cores.CKPT_ROOT
MULTS = ("1", "5")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--from", dest="start", default=None)
    a = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.environ["PYTHONPATH"] = TRITON; os.environ["CC"] = os.path.join(TRITON, "triton", "runtime", "tcc", "tcc.exe")
    chain = open(os.path.join(RES, "f6m_chain.jsonl"), "a")
    def note(**kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S"); chain.write(json.dumps(kw) + "\n"); chain.flush(); print(kw, flush=True)
    py = [sys.executable, "-u"]; dd = ["--data-dir", a.data_dir]
    tx = py + [os.path.join(HERE, "sc4_train.py")]; t1 = py + [os.path.join(HERE, "sc_aff_calib2.py")]
    t2 = py + [os.path.join(HERE, "sc_dr3_named.py")]; vd = py + [os.path.join(HERE, "sc6_verdict.py")]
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
    def stages(core, short):
        """Stage 1 (sc_aff_calib2 --arm f6_<core>) and stage 2 (sc_dr3_named --core <core>), each after its dry."""
        if not done(f"f6c_t1_{core}"):
            ok, _ = run(f"dry_t1_{short}", t1 + ["--dry", "--arm", f"f6_{core}", "--dry-steps", "20"] + dd, False)
            if not (ok and run(f"t1_{short}", t1 + ["--run", "--resume", "--arm", f"f6_{core}"] + dd, True)[0]):
                note(kind="reading_lost", name=f"stages of {core}"); return
        if not done(f"f6c_t2_{core}_s0"):
            ok, _ = run(f"dry_t2_{short}", t2 + ["--dry", "--core", core, "--dry-steps", "20"] + dd, False)
            if not (ok and run(f"t2_{short}", t2 + ["--run", "--resume", "--core", core] + dd, True)[0]):
                note(kind="reading_lost", name=f"stage 2 of {core}")
    steps = ["selftest", "t_table2", "dense", "pilots", "mix", "t_mix", "verdict"]
    skip = steps.index(a.start) if a.start else 0
    on = lambda n: steps.index(n) >= skip
    note(kind="chain_start", pid=os.getpid(), start=a.start)
    if on("selftest"):
        ok = run("selftest_train", tx + ["--selftest"], False)[0] and run("selftest_engram", eg, False)[0] and \
             run("selftest_verdict", vd + ["--selftest"], False)[0]
        if not ok:
            note(kind="chain_stop", why="selftest"); return
    if on("t_table2"):
        stages("hybrid_engram2", "table2")
    if on("dense") and not done("f6c_hybrid_dense_e2k_s0"):
        ok, _ = run("dry_dense", tx + ["--dry", "--arm", "e2k", "--core", "hybrid_dense", "--lr", LR, "--dry-steps", "30"] + dd, False)
        if ok:
            run("text_dense", tx + ["--run", "--resume", "--arm", "e2k", "--core", "hybrid_dense", "--lr", LR] + dd, True)
    if on("pilots"):
        for tm in MULTS:
            if not done(f"f6c_pilot_hybrid_mixed_lr{float(LR):g}_tm{float(tm):g}"):
                run(f"pilot_tm{tm}", tx + ["--run", "--pilot", "--arm", "e2k", "--core", "hybrid_mixed", "--lr", LR, "--table-mult", tm] + dd, False)
    ok, tail = run("pilot_verdict", vd + ["--mixed-pilot"], False)
    mm = re.findall(r"PILOT TABLE MULT: ([0-9.]+)", tail)
    if not mm:
        note(kind="chain_stop", why="no pilot"); return
    tm = mm[0]; note(kind="table_mult", table_mult=tm)
    mix_ok = done("f6c_hybrid_mixed_e2k_s0") or done("f6c_hybrid_mixed_e2k_s0_fb")
    if on("mix") and not mix_ok:
        ok, _ = run("dry_mix", tx + ["--dry", "--arm", "e2k", "--core", "hybrid_mixed", "--lr", LR, "--table-mult", tm, "--dry-steps", "30"] + dd, False)
        if ok:
            ok, tail = run("text_mix", tx + ["--run", "--resume", "--arm", "e2k", "--core", "hybrid_mixed", "--lr", LR, "--table-mult", tm] + dd, True)
            if not ok and "loss spike" in tail:
                other = [x for x in MULTS if float(x) != float(tm)][0]; note(kind="fallback", table_mult=other)
                ok, _ = run("text_mix_fb", tx + ["--run", "--resume", "--fallback", "--arm", "e2k", "--core", "hybrid_mixed", "--lr", LR,
                                                  "--table-mult", other] + dd, True)
        mix_ok = ok
    if mix_ok:
        fb = done("f6c_hybrid_mixed_e2k_s0_fb")
        out = os.path.join(RES, "f6e_parity_hybrid_mixed.json")
        if not os.path.exists(out):
            run("parity_hybrid_mixed", eg + ["--parity", "--core", "hybrid_mixed", "--ckpt",
                                             f"{CKPT}/f6c_hybrid_mixed_e2k_s0{'_fb' if fb else ''}/last.pt", "--out", out] + dd, False)
        if on("t_mix"):
            stages("hybrid_mixed", "mix")
    if on("verdict"):
        run("verdict", vd + ["--mixed"], False)
    note(kind="chain_done")


if __name__ == "__main__":
    main()
