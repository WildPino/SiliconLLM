# Queued chain of the AFF calibration v2 (PRENOTAZIONI rule 4): on start, moves its CODA row to OCCUPATO with its own
# PID; runs the dry (20 steps, not a measurement), then the registered run, then the verdict script; at the end moves the
# row to Storico. Logs next to this file.
import os, subprocess, sys, time
P = "D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md"
REPO = "D:/_THINGS/Progetti/SiliconLLM_sparse"; B = REPO + "/benchmarks/sparse_capacity"
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/aff_calib2"
TAG = "Sparse Capacity: taratura AFF v2 (D-R a D256, flusso a tre parti)"
def edit(f):
    t = open(P, encoding="utf-8").read(); open(P, "w", encoding="utf-8").write(f(t))
def drop_rows(t):
    return "\n".join(l for l in t.split("\n") if not (l.startswith("|") and TAG in l))
def add_after(t, header, row):
    i = t.index(header); j = t.index("|---|", i); j = t.index("\n", j) + 1
    return t[:j] + row + "\n" + t[j:]
edit(lambda t: add_after(drop_rows(t), "## OCCUPATO", f"| {os.getpid()} | {TAG}: dry, run (5.500 passi), verdetto | si, 3060 | 1-2 thread | ~12 GB | no | {time.strftime('%Y-%m-%d %H:%M')} | ~10 h (tetto 11 h) | qualita, non tempi; log {OUT} |"))
rc = []
import json
def dry_control_ok():
    """AFF_CALIB2_PROTOCOL section 2: the dry of 300 steps (not a measurement) must keep the phase-4 explicit above 0.7
    on its 512 curve pairs; otherwise the chain stops before the run."""
    for l in open(f"{OUT}/dry.log"):
        if l.startswith("DRY DONE "):
            return json.loads(l[len("DRY DONE "):])["e4"] > 0.7
    return False
for name, cmd in (("dry", [sys.executable, "-u", B + "/sc_aff_calib2.py", "--dry", "--dry-steps", "300", "--data-dir", DATA]),
                  ("calib", [sys.executable, "-u", B + "/sc_aff_calib2.py", "--run", "--resume", "--data-dir", DATA]),
                  ("verdict", [sys.executable, "-u", B + "/sc_aff_verdict2.py"])):
    with open(f"{OUT}/{name}.log", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {' '.join(cmd)}\n"); f.flush()
        r = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} exit {r}\n"); rc.append(r)
    if r != 0:
        break
    if name == "dry" and not dry_control_ok():
        rc.append("dry control <= 0.7: stopped before the run"); break
edit(lambda t: add_after(drop_rows(t), "## Storico (ultime righe)", f"| {time.strftime('%d-%m')} | {os.getpid()} | {TAG} | finita (exit {rc}), GPU libera |"))
