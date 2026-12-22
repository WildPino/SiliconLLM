# Time cell of the step levers on Windows (F6_SCAN_KERNEL.md; sc6_time.py --kernel, not a benchmark): Triton for Windows
# from E:/SiliconLLM_Artifacts/tools (isolated, CC = its TinyCC). Moves its CODA row to OCCUPATO with its own PID, runs,
# then moves it to Storico.
import os, subprocess, sys, time
P = "D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md"
REPO = "D:/_THINGS/Progetti/SiliconLLM_sparse"; B = REPO + "/benchmarks/sparse_capacity"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/f6c"; TW = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"
TAG = "Sparse Capacity: tempi delle leve del passo (scan fuso, compile)"
def edit(f):
    raw = open(P, "rb").read(); crlf = b"\r\n" in raw; t = f(raw.decode("utf-8").replace("\r\n", "\n"))
    open(P, "wb").write((t.replace("\n", "\r\n") if crlf else t).encode("utf-8"))
def drop_rows(t):
    return "\n".join(l for l in t.split("\n") if not (l.startswith("|") and TAG in l))
def add_after(t, header, row):
    i = t.index(header); j = t.index("|---|", i); j = t.index("\n", j) + 1
    return t[:j] + row + "\n" + t[j:]
edit(lambda t: add_after(drop_rows(t), "## OCCUPATO", f"| {os.getpid()} | {TAG}: 12 configurazioni, D256 e D512 | si, 3060 | 6 thread | ~60 GB con e16k sull'host | no | {time.strftime('%Y-%m-%d %H:%M')} | ~1,5 h | tempi indicativi, PC in uso; log {OUT}/kernel.log |"))
env = dict(os.environ, CC=TW + "/triton/runtime/tcc/tcc.exe", PYTHONPATH=TW)
with open(f"{OUT}/kernel.log", "a") as f:
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start\n"); f.flush()
    rc = subprocess.run([sys.executable, "-u", B + "/sc6_time.py", "--kernel"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {rc}\n")
edit(lambda t: add_after(drop_rows(t), "## Storico (ultime righe)", f"| {time.strftime('%d-%m')} | {os.getpid()} | {TAG} | finita (exit {rc}), vedi results/sparse_capacity/f6_cores_time_kernel.json; GPU libera |"))
