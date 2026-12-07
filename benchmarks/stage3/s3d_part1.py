"""Stage 3, S3D part 1, mini end to end: bal-TQ2_0 in the engine against the same values in Q8_0.  CPU, no idle machine.

1. Books itself in PRENOTAZIONI.md's OCCUPATO (not a benchmark).
2. Converts rowx_exp's file both ways (s3d_convert.py; each checks its values against the Q4_0 file's, bit for bit).
3. The engine scores A4's documents 13-18 (13,838 positions, read by no parity) with: q8 (reference), tq2 (judged), tq2 --bal-nocorr (planted).
4. Parity as S3C's (s3c_cells.parity): results/s3d_parity.json (q8 against tq2) and s3d_parity_planted.json (q8 against tq2 nocorr).
5. Frees its row and adds a storico row.  The lines are read by s3d_verdict.py, not here.

Usage: python -I benchmarks/stage3/s3d_part1.py
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import s3c_chain as B  # noqa: E402  (the booking table helpers)
import s3c_cells as C  # noqa: E402

ART = Path("E:/SiliconLLM_Artifacts/stage3/s3d")
DOCS = Path("E:/SiliconLLM_Artifacts/campaigns/chatbot50_20261016/a4/inputs/docs.tsv")
ENGINE = ROOT / "benchmarks" / "chatbot50" / "bin" / "c50_engine_s3d.exe"
RES = HERE / "results"
TAG = "S3D-1"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3D parte 1: conversioni e parita di bal su mini (s3d_part1.py) | no | tutta | ~12 GB | no | {start} "
       "| ~2 h | log C:/SiliconLLM_fast/s3d1.out.log |")


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def book() -> None:
    lines, nl = B.read()
    a, b = B.section(lines, b"OCCUPATO")
    lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
    B.write(lines, nl)


def release(outcome: str) -> None:
    lines, nl = B.read()
    a, b = B.section(lines, b"OCCUPATO")
    lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x and b"S3D parte 1" not in x] + lines[b:]
    a, _ = B.section(lines, b"Storico (ultime righe)")
    lines.insert(a, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3D parte 1 (s3d_part1.py) | {outcome} |".encode("utf-8"))
    B.write(lines, nl)


def run(cmd: list[str]) -> int:
    print(stamp(), "RUN", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-book", action="store_true")
    a = ap.parse_args()
    ART.mkdir(parents=True, exist_ok=True)
    if not a.no_book:
        book()
    rc = 0
    try:
        docs = ART / "docs13_18.tsv"
        docs.write_text("\n".join(DOCS.read_text(encoding="utf-8").splitlines()[12:18]) + "\n", encoding="utf-8")
        for kind in ("q8", "tq2"):
            out, js = ART / f"rowx_exp_{kind}.gguf", RES / f"s3d_convert_{kind}.json"
            ok = js.exists() and out.exists() and json.loads(js.read_text(encoding="utf-8")).get("status") == "OK"
            if not ok and run([sys.executable, "-I", str(HERE / "s3d_convert.py"), "convert", "--kind", kind, "--out", str(out), "--json", str(js)]):
                rc = 1
                return rc
        print(stamp(), "CONFIG engine_sha256", C.S0.sha256(ENGINE), flush=True)
        arms = {"q8": ["--model", str(ART / "rowx_exp_q8.gguf")], "tq2": ["--model", str(ART / "rowx_exp_tq2.gguf")],
                "tq2_nocorr": ["--model", str(ART / "rowx_exp_tq2.gguf"), "--bal-nocorr"]}
        for arm, extra in arms.items():
            if run([str(ENGINE)] + extra + ["--score", str(docs), "--out", str(ART / arm)]):
                rc = 1
                return rc
        for other, name in (("tq2", "s3d_parity.json"), ("tq2_nocorr", "s3d_parity_planted.json")):
            ns = argparse.Namespace(own=ART / "q8.pos.bin", ik=ART / f"{other}.pos.bin", json=RES / name)
            rc |= C.parity(ns)
        return rc
    finally:
        if not a.no_book:
            release("finita, macchina libera" if rc == 0 else f"finita con rc {rc}, macchina libera")
        print(stamp(), "S3D PART 1 DONE", rc, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
