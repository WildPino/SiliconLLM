# F6_CORES_EM1: dry and run of the hybrid's stage 2 at seed 1, then sc6_verdict --induce_s1. Writes its OCCUPATO row with
# its own PID, moves it to Storico at the end. Logs in f6c/logs.
import os, subprocess, sys, time
P = "D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md"
REPO = "D:/_THINGS/Progetti/SiliconLLM_sparse"; B = REPO + "/benchmarks/sparse_capacity"
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
LOGS = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c/logs"
TAG = "Sparse Capacity: seed 1 del tempo 2 dell'ibrido (F6_CORES_EM1)"
def edit(f):
    raw = open(P, "rb").read(); crlf = b"\r\n" in raw; t = f(raw.decode("utf-8").replace("\r\n", "\n"))
    open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def drop_rows(t):
    return "\n".join(l for l in t.split("\n") if not (l.startswith("|") and TAG in l))
def add_after(t, header, row):
    i = t.index(header); j = t.index("|---|", i); j = t.index("\n", j) + 1
    return t[:j] + row + "\n" + t[j:]
edit(lambda t: add_after(drop_rows(t), "## OCCUPATO", f"| {os.getpid()} | {TAG}: dry 20 passi, run 5.500 passi, verdetto | si, 3060 | 1-6 thread | ~12 GB | no | {time.strftime('%Y-%m-%d %H:%M')} | ~9-10 h | qualita, non tempi; log {LOGS} |"))
def step(name, args):
    with open(f"{LOGS}/{name}.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {args}\n"); f.flush()
        rc = subprocess.run([sys.executable, "-u"] + args, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
    return rc
rcs = [step("dry_t2_hybrid_s1", [B + "/sc_dr3_named.py", "--dry", "--core", "hybrid", "--seed", "1", "--dry-steps", "20", "--data-dir", DATA])]
if rcs[-1] == 0:
    rcs.append(step("t2_hybrid_s1", [B + "/sc_dr3_named.py", "--run", "--resume", "--core", "hybrid", "--seed", "1", "--data-dir", DATA]))
    if rcs[-1] != 0 and "STOP" not in open(f"{LOGS}/t2_hybrid_s1.log", errors="replace").read()[-3000:]:
        rcs.append(step("t2_hybrid_s1", [B + "/sc_dr3_named.py", "--run", "--resume", "--core", "hybrid", "--seed", "1", "--data-dir", DATA]))
    rcs.append(step("induce_s1_verdict", [B + "/sc6_verdict.py", "--induce_s1"]))
edit(lambda t: add_after(drop_rows(t), "## Storico (ultime righe)", f"| {time.strftime('%d-%m')} | {os.getpid()} | {TAG} | finita (exit {rcs}), vedi logs/induce_s1_verdict.log; GPU libera |"))
