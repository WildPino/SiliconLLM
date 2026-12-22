# Chain of the phase-6 core comparison (F6_CORES_PROTOCOL.md, PRENOTAZIONI rule 3): on start writes its OCCUPATO row with
# its own PID, runs sc6_chain.py, at the end moves the row to Storico. Log next to this file.
import os, subprocess, sys, time
P = "D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md"
REPO = "D:/_THINGS/Progetti/SiliconLLM_sparse"; B = REPO + "/benchmarks/sparse_capacity"
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"
TAG = "Sparse Capacity: confronto dei nuclei della fase 6 (F6_CORES)"
def edit(f):
    raw = open(P, "rb").read(); crlf = b"\r\n" in raw; t = f(raw.decode("utf-8").replace("\r\n", "\n"))
    open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def drop_rows(t):
    return "\n".join(l for l in t.split("\n") if not (l.startswith("|") and TAG in l))
def add_after(t, header, row):
    i = t.index(header); j = t.index("|---|", i); j = t.index("\n", j) + 1
    return t[:j] + row + "\n" + t[j:]
edit(lambda t: add_after(drop_rows(t), "## OCCUPATO", f"| {os.getpid()} | {TAG}: piloti di lr, testo di ibrido/attn/m2h (240 M token ciascuno), poi D-R in due tempi per nucleo | si, 3060 | 1-6 thread | ~12 GB | no | {time.strftime('%Y-%m-%d %H:%M')} | ~115-120 h (~22-12 sera) | qualita, non tempi; si ferma da sola agli stop registrati; log {OUT}/logs |"))
with open(f"{OUT}/chain.log", "a") as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start\n"); f.flush()
    rc = subprocess.run([sys.executable, "-u", B + "/sc6_chain.py", "--data-dir", DATA], cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
edit(lambda t: add_after(drop_rows(t), "## Storico (ultime righe)", f"| {time.strftime('%d-%m')} | {os.getpid()} | {TAG} | finita (exit {rc}), vedi results/sparse_capacity/f6c_chain.jsonl; GPU libera |"))
