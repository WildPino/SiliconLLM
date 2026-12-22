# Time cell of the phase-6 core choice (sc6_time.py, not a benchmark): writes its OCCUPATO row with its own PID, runs the
# cell, at the end moves the row to Storico. Log next to this file.
import os, subprocess, sys, time
P = "D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md"
REPO = "D:/_THINGS/Progetti/SiliconLLM_sparse"; B = REPO + "/benchmarks/sparse_capacity"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"
TAG = "Sparse Capacity: cella dei tempi dei nuclei (fase 6)"
def edit(f):
    raw = open(P, "rb").read(); crlf = b"\r\n" in raw; t = f(raw.decode("utf-8").replace("\r\n", "\n"))
    open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def drop_rows(t):
    return "\n".join(l for l in t.split("\n") if not (l.startswith("|") and TAG in l))
def add_after(t, header, row):
    i = t.index(header); j = t.index("|---|", i); j = t.index("\n", j) + 1
    return t[:j] + row + "\n" + t[j:]
edit(lambda t: add_after(drop_rows(t), "## OCCUPATO", f"| {os.getpid()} | {TAG}: passi di 8.192 token, ibrido/leva/sola attenzione/Mamba-2, D256 e D512 | si, 3060 | 6 thread | ~60 GB con e16k sull'host | no | {time.strftime('%Y-%m-%d %H:%M')} | ~1 h | tempi indicativi, PC in uso; log {OUT} |"))
with open(f"{OUT}/time.log", "a") as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start\n"); f.flush()
    rc = subprocess.run([sys.executable, "-u", B + "/sc6_time.py"] + sys.argv[1:], cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
edit(lambda t: add_after(drop_rows(t), "## Storico (ultime righe)", f"| {time.strftime('%d-%m')} | {os.getpid()} | {TAG} | finita (exit {rc}), vedi results/sparse_capacity/f6_cores_time.json; GPU libera |"))
