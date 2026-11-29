"""Stage 3, S3C: the timing session, queued behind other bookings.  Launched by MACCHINA/aspetta.py when the blocking PIDs end.

1. Waits until PRENOTAZIONI.md's OCCUPATO table holds no row but this one (rule 2: a benchmark starts only on an empty table),
   checking every 10 minutes, for at most 72 h.
2. Moves its own row from CODA to OCCUPATO with its PID (rule 3).
3. Runs s3c_cells.py run, then s3c_verdict.py (the label comes from the separate script).
4. Removes its row and adds a storico row.
The run's own pre-flight still VOIDs the cell if the machine is busy for any reason the table does not show.

Usage: python -I benchmarks/stage3/s3c_chain.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOK = Path("D:/_THINGS/Progetti/MACCHINA/PRENOTAZIONI.md")
TAG = "S3C"
RES = ROOT / "benchmarks" / "stage3" / "results"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3C: tempi dell'attenzione di ik nel motore (s3c_chain.py) | no | tutta | ~2 GB | si | {start} | ~20 min "
       "| BENCHMARK: nessuno lanci nulla finche c'e questa riga; log C:/SiliconLLM_fast/s3c.out.log |")


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def read() -> tuple[list[bytes], bytes]:
    b = BOOK.read_bytes()
    nl = b"\r\n" if b"\r\n" in b else b"\n"
    return b.split(nl), nl


def write(lines: list[bytes], nl: bytes) -> None:
    tmp = BOOK.with_suffix(".md.tmp")
    tmp.write_bytes(nl.join(lines))
    os.replace(tmp, BOOK)


def section(lines: list[bytes], name: bytes) -> tuple[int, int]:
    """Row indexes [first, end) of the table under '## name'."""
    h = next(i for i, x in enumerate(lines) if x.strip().lower() == b"## " + name.lower())
    i = h + 1
    while not lines[i].startswith(b"|---"):
        i += 1
    j = i + 1
    while j < len(lines) and lines[j].startswith(b"|"):
        j += 1
    return i + 1, j


def others_busy() -> list[str]:
    lines, _ = read()
    a, b = section(lines, b"OCCUPATO")
    return [x.decode("utf-8", "replace") for x in lines[a:b] if TAG.encode() not in x and x.strip()]


def take() -> None:
    lines, nl = read()
    a, b = section(lines, b"CODA")
    lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
    a, b = section(lines, b"OCCUPATO")
    lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
    write(lines, nl)


def release(outcome: str) -> None:
    lines, nl = read()
    a, b = section(lines, b"OCCUPATO")
    lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
    a, _ = section(lines, b"Storico (ultime righe)")
    lines.insert(a, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3C (s3c_chain.py, tempi) | {outcome} |".encode("utf-8"))
    write(lines, nl)


def main() -> int:
    t0 = time.time()
    while True:
        busy = others_busy()
        if not busy:
            break
        if time.time() - t0 > 72 * 3600:
            print(stamp(), "still booked after 72 h, giving up:", busy, flush=True)
            return 1
        print(stamp(), "OCCUPATO not empty, waiting:", [x[:60] for x in busy], flush=True)
        time.sleep(600)
    take()
    print(stamp(), "booked, running the cells", flush=True)
    rc = subprocess.run([sys.executable, "-I", str(ROOT / "benchmarks/stage3/s3c_cells.py"), "run", "--out", str(RES / "s3c_cells.json")]).returncode
    print(stamp(), "cells rc", rc, flush=True)
    rc2 = subprocess.run([sys.executable, "-I", str(ROOT / "benchmarks/stage3/s3c_verdict.py"), "--cells", str(RES / "s3c_cells.json"),
                          "--parity", str(RES / "s3c_parity.json"), "--json", str(RES / "s3c_verdict.json")]).returncode
    release("finita, macchina libera" if rc == 0 else f"finita con rc {rc} (vedi s3c_cells.json), macchina libera")
    print(stamp(), "S3C DONE", rc, rc2, flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
