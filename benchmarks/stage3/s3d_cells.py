"""Stage 3, S3D part 3: the step's rows at flash's shapes, one token and two, timed.  Idle machine, timing cells.

Arms (protocol S3D_BAL_IN_ENGINE_TWO_TOKEN_STEP_PROTOCOL_20261207.md), all in bin/s3d_step.exe:
  E1 (judged), E1_bn, E1s, E2_0, E2_2, E2_4, E2_tr (part 2's trace), O1, O2, H1, H2, A1, A2 (two queries in one call), A1_512.
Before any timing: --check on E1, E1_bn, E1s, O, H and A (every path against a double product on dequantized rows, the wrong rows,
two columns against one; attention with two queries in one call against two calls).  3 rounds, rotated; occupancy, pre-flight and
replacements as S3C.  Every arm takes enough steps to time 6-30 s, and each process starts 15 s after the previous one ends:
sessions 1 and 3 were VOID on processes of 0-3 s (H1 read 10-20% foreign occupancy, E1_bn 4.6-5.7% against the 4.39% bar, after
processes that free up to 16 GB), while 17 s processes read 3%.  Every process states its CONFIG, checked against the arm's; the expert arms print the distinct experts read
per layer.  The run prints numbers only; s3d_verdict.py reads them.

chain: waits until part 1's parity and part 2's trace exist, the processes named by --wait-closed are not running, and
PRENOTAZIONI.md's OCCUPATO holds no other row (every 10 minutes, at
most 72 h), books itself, runs the cells, then s3d_verdict.py, and releases its row.

Usage: python -I benchmarks/stage3/s3d_cells.py run --out benchmarks/stage3/results/s3d_cells.json [--dry]
       python -I benchmarks/stage3/s3d_cells.py chain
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
sys.path.insert(0, str(ROOT / "benchmarks" / "chatbot50"))
sys.path.insert(0, str(ROOT / "benchmarks" / "donor_adaptation" / "engine"))
import c50_s0_run as S0  # noqa: E402
import e44_interval as E44  # noqa: E402
import s3c_chain as B  # noqa: E402

CELL = HERE / "bin" / "s3d_step.exe"
TRACE = Path("E:/SiliconLLM_Artifacts/stage3/s3d/trace_pairs.bin")
TRACE_USED = TRACE
RES = HERE / "results"
ROUNDS = 3
SETTLE_S = 15
ARMS = {
    "E1": (["--arm", "E1", "--steps", "1024"], {"arm": "E1"}),
    "E1_bn": (["--arm", "E1_bn", "--steps", "1024"], {"arm": "E1_bn"}),
    "E1s": (["--arm", "E1s", "--steps", "1024"], {"arm": "E1s"}),
    "E2_0": (["--arm", "E2", "--share", "0", "--steps", "1024"], {"arm": "E2", "share": 0}),
    "E2_2": (["--arm", "E2", "--share", "2", "--steps", "1024"], {"arm": "E2", "share": 2}),
    "E2_4": (["--arm", "E2", "--share", "4", "--steps", "1024"], {"arm": "E2", "share": 4}),
    "E2_tr": (["--arm", "E2_tr", "--trace", str(TRACE), "--steps", "1024"], {"arm": "E2_tr", "trace": str(TRACE)}),
    "O1": (["--arm", "O", "--ny", "1", "--steps", "512"], {"arm": "O", "ny": 1}),
    "O2": (["--arm", "O", "--ny", "2", "--steps", "512"], {"arm": "O", "ny": 2}),
    "H1": (["--arm", "H", "--ny", "1", "--steps", "2048"], {"arm": "H", "ny": 1}),
    "H2": (["--arm", "H", "--ny", "2", "--steps", "2048"], {"arm": "H", "ny": 2}),
    "A1": (["--arm", "A", "--ctx", "2048", "--nq", "1", "--steps", "1024"], {"arm": "A", "ctx": 2048, "nq": 1}),
    "A2": (["--arm", "A", "--ctx", "2048", "--nq", "2", "--a2", "one", "--steps", "1024"], {"arm": "A", "ctx": 2048, "nq": 2, "a2": "one"}),
    "A1_512": (["--arm", "A", "--ctx", "512", "--nq", "1", "--steps", "4096"], {"arm": "A", "ctx": 512, "nq": 1}),
}
CHECKS = {"E1": ["--arm", "E1"], "E1_bn": ["--arm", "E1_bn"], "E1s": ["--arm", "E1s"], "O": ["--arm", "O"], "H": ["--arm", "H"],
          "A": ["--arm", "A", "--ctx", "2048"]}
TAG = "S3D parte 3"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3D parte 3: tempi del passo a uno e due token (s3d_cells.py) | no | tutta | ~18 GB | si | {start} "
       "| ~1 h | BENCHMARK: nessuno lanci nulla finche c'e questa riga; log C:/SiliconLLM_fast/s3d3.out.log |")


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def one(arm: str, dry: bool) -> dict:
    args, want = ARMS[arm]
    if TRACE_USED != TRACE:   # --trace (dry runs before part 2): the arm reads that file and its CONFIG must say so
        args = [str(TRACE_USED) if x == str(TRACE) else x for x in args]
        want = {k: str(TRACE_USED) if v == str(TRACE) else v for k, v in want.items()}
    cmd = [str(CELL)] + args + (["--steps", "4"] if dry else [])
    want = dict(want, steps=int(cmd[len(cmd) - 1 - cmd[::-1].index("--steps") + 1]))
    if not dry:
        time.sleep(SETTLE_S)   # the previous process's teardown (up to 16 GB freed) ends before this one starts
    t0 = time.time()
    split = E44.Split()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    system, foreign = split.close(E44._process_times(int(proc._handle)))
    lines = out.decode(errors="replace").splitlines()
    config = [json.loads(x[7:]) for x in lines if x.startswith("CONFIG ")]
    rows = [json.loads(x[7:]) for x in lines if x.startswith("RESULT ")]
    rec = {"arm": arm, "cmd": cmd, "returncode": proc.returncode, "config": config, "stderr_tail": err.decode(errors="replace")[-300:],
           "system_pct": system, "foreign_pct": foreign, "wall_s": time.time() - t0}
    if proc.returncode or len(config) != 1 or len(rows) != 1 or any(config[0].get(k) != v for k, v in want.items()):
        rec["status"] = "FAILED"
        return rec
    rec.update(rows[0])
    rec["cell_arm"], rec["arm"] = rows[0].get("arm"), arm   # the RESULT line names the cell's arm (E2, O, H, A), not the runner's
    rec["status"] = "OK" if foreign == foreign and foreign < S0.OCC_BAR else "VOID"
    return rec


def checks() -> dict:
    res = {}
    for name, args in CHECKS.items():
        proc = subprocess.run([str(CELL)] + args + ["--check"], capture_output=True, text=True)
        rows = [json.loads(x[6:]) for x in proc.stdout.splitlines() if x.startswith("CHECK ")]
        res[name] = rows[0] if proc.returncode == 0 and len(rows) == 1 else {"failed": proc.returncode, "stderr": proc.stderr[-300:]}
        print(stamp(), "CHECK", name, json.dumps(res[name]), flush=True)
    return res


def run(a: argparse.Namespace) -> int:
    global TRACE_USED
    TRACE_USED = a.trace
    rep = {"cell": "S3D-cells", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cell_sha256": S0.sha256(CELL),
           "trace": str(a.trace), "trace_sha256": S0.sha256(a.trace) if a.trace.exists() else None, "rounds": ROUNDS, "processes": [], "occ_bar_pct": S0.OCC_BAR}

    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print("CONFIG", json.dumps({k: rep[k] for k in ("cell_sha256", "trace_sha256", "rounds")}), list(ARMS), flush=True)
    rep["checks"] = checks()
    save()
    if not a.dry:
        pre = E44.watch(S0.PREFLIGHT_SECONDS)
        mean = sum(pre) / len(pre) if pre else float("nan")
        rep["preflight"] = {"mean": mean, "admissible": bool(pre) and mean < S0.OCC_BAR}
        if not rep["preflight"]["admissible"]:
            rep["verdict_input"] = "VOID: pre-flight occupancy"
            save()
            return 1
    names, repl = list(ARMS), {}
    for r in range(1 if a.dry else ROUNDS):
        for arm in names[r % len(names):] + names[:r % len(names)]:
            while True:
                rec = one(arm, a.dry)
                rec["round"] = r
                rep["processes"].append(rec)
                save()
                print(f"r{r} {arm} {rec['status']} foreign={rec.get('foreign_pct', float('nan')):.2f}% {rec.get('ms_median')} "
                      f"units={rec.get('units_per_layer')} wall={rec['wall_s']:.0f}", flush=True)
                if rec["status"] == "FAILED":
                    rep["verdict_input"] = f"VOID: {arm} failed"
                    save()
                    return 1
                if rec["status"] == "OK" or a.dry:
                    break
                repl[arm] = repl.get(arm, 0) + 1
                if repl[arm] > S0.MAX_REPLACEMENTS:
                    rep["verdict_input"] = f"VOID: more than {S0.MAX_REPLACEMENTS} replacements ({arm})"
                    save()
                    return 1
    rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    rep["verdict_input"] = "DRY" if a.dry else "COMPLETE"
    save()
    return 0


def edit(fn) -> None:
    lines, nl = B.read()
    B.write(fn(lines), nl)


def drop(lines: list[bytes], sec: bytes) -> list[bytes]:
    s, e = B.section(lines, sec)
    return lines[:s] + [x for x in lines[s:e] if TAG.encode() not in x] + lines[e:]


def running(names: list[str]) -> list[str]:
    """Which of these process names are running (tasklist, image names without .exe)."""
    if not names:
        return []
    out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout.lower()
    return [n for n in names if f'"{n.lower()}.exe"' in out]


def chain(a: argparse.Namespace) -> int:
    t0, need = time.time(), [RES / "s3d_parity.json", RES / "s3d_parity_planted.json", RES / "s3d_reuse.json", TRACE]
    while True:
        missing = [str(p) for p in need if not p.exists()]
        lines, _ = B.read()
        s, e = B.section(lines, b"OCCUPATO")
        busy = [x.decode("utf-8", "replace") for x in lines[s:e] if x.strip() and TAG.encode() not in x]
        apps = running(a.wait_closed)
        if not missing and not busy and not apps:
            break
        if time.time() - t0 > 72 * 3600:
            print(stamp(), "gave up after 72 h:", missing, busy, flush=True)
            return 1
        print(stamp(), "waiting:", missing, [x[:60] for x in busy], apps, flush=True)
        time.sleep(600)

    def take(lines):
        lines = drop(lines, b"CODA")
        _, b = B.section(lines, b"OCCUPATO")
        lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
        return lines
    edit(take)
    rc = 1
    try:
        print(stamp(), "booked, running the cells", flush=True)
        rc = subprocess.run([sys.executable, "-I", str(HERE / "s3d_cells.py"), "run", "--out", str(RES / "s3d_cells.json")]).returncode
        print(stamp(), "cells rc", rc, flush=True)
        rc2 = subprocess.run([sys.executable, "-I", str(HERE / "s3d_verdict.py"), "--cells", str(RES / "s3d_cells.json"),
                              "--parity", str(RES / "s3d_parity.json"), "--planted", str(RES / "s3d_parity_planted.json"),
                              "--reuse", str(RES / "s3d_reuse.json"), "--json", str(RES / "s3d_verdict.json")]).returncode
        print(stamp(), "verdict rc", rc2, flush=True)
    finally:
        def release(lines):
            lines = drop(lines, b"OCCUPATO")
            s, _ = B.section(lines, b"Storico (ultime righe)")
            out = "finita, macchina libera" if rc == 0 else f"finita con rc {rc} (vedi s3d_cells.json), macchina libera"
            lines.insert(s, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3D parte 3 (s3d_cells.py, tempi) | {out} |".encode("utf-8"))
            return lines
        edit(release)
        print(stamp(), "S3D PART 3 DONE", rc, flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--dry", action="store_true", help="checks and one short process per arm, no pre-flight")
    r.add_argument("--trace", type=Path, default=TRACE, help="E2_tr's trace (default: part 2's)")
    r.set_defaults(fn=run)
    c = sp.add_parser("chain")
    c.add_argument("--wait-closed", default="", type=lambda x: [y for y in x.split(",") if y],
                   help="process names that must not be running (the fourth session read HWiNFO64 and Task Manager at 1.85%% together)")
    c.set_defaults(fn=chain)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
