"""Stage 3, S3D amendment 1: are the byte-bound rows real?  Idle machine, timing cells.

S3D's expert, organ and head rows read 37-40 GB/s, above the box's measured 36.30 (E30's median).  This session times, in one
sitting, each row beside the same jobs reading the same bytes without the dot (--read), the experts at flash's 256 per layer
(--nexp 256, 25.8 GB of bal) beside 64, a planted control that works inside L3 (the head at 4,096 rows, 4.2 MB, read only), and
E30's own instrument (e30_bandwidth.c, unchanged) for today's ceiling.  3 rounds, rotated; occupancy, pre-flight, settle and
replacements as S3D part 3.  The run prints numbers only; s3d_bw_verdict.py reads them.

chain: waits until the processes named by --wait-closed are not running and PRENOTAZIONI.md's OCCUPATO holds no row but the
Sparse Capacity D-R run's, which pauses for a benchmark through its PAUSE file (its booking row says so): the chain writes the
file, waits for the run's 'paused' line, books itself, runs, judges, releases, and removes the file in every case.

Usage: python -I benchmarks/stage3/s3d_bw.py run --out benchmarks/stage3/results/s3d_bw.json [--dry]
       python -I benchmarks/stage3/s3d_bw.py chain [--wait-closed HWiNFO64,Taskmgr]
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
sys.path.insert(0, str(HERE))
import s3d_cells as C  # noqa: E402

S0, E44, B = C.S0, C.E44, C.B
RES = HERE / "results"
E30 = HERE / "bin" / "e30_bandwidth.exe"
E30_REPS = 5
ROUNDS = 3
DR_LOG = Path("E:/SiliconLLM_Artifacts/sparse_capacity/dr/chain.out.log")
DR_PAUSE = Path("E:/SiliconLLM_Artifacts/sparse_capacity/dr/PAUSE")
DR_TAG = b"Sparse Capacity: run D-R"
TAG = "S3D emendamento 1"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3D emendamento 1: le righe legate alla banda (s3d_bw.py) | no | tutta | ~30 GB | si | {start} "
       "| ~30 min | BENCHMARK: nessuno lanci nulla finche c'e questa riga; il run D-R e in pausa (PAUSE); log C:/SiliconLLM_fast/s3d_bw.out.log |")

ARMS = {
    "E1": (["--arm", "E1", "--steps", "1024"], {"arm": "E1", "read": 0, "experts_per_layer": 64}),
    "E1_rd": (["--arm", "E1", "--read", "--steps", "1024"], {"arm": "E1", "read": 1, "experts_per_layer": 64}),
    "E1_256": (["--arm", "E1", "--nexp", "256", "--steps", "1024"], {"arm": "E1", "read": 0, "experts_per_layer": 256}),
    "E1_256_rd": (["--arm", "E1", "--nexp", "256", "--read", "--steps", "1024"], {"arm": "E1", "read": 1, "experts_per_layer": 256}),
    "E1_bn": (["--arm", "E1_bn", "--steps", "1024"], {"arm": "E1_bn", "read": 0}),
    "E1_bn_rd": (["--arm", "E1_bn", "--read", "--steps", "1024"], {"arm": "E1_bn", "read": 1}),
    "E1s": (["--arm", "E1s", "--steps", "1024"], {"arm": "E1s", "read": 0}),
    "E1s_rd": (["--arm", "E1s", "--read", "--steps", "1024"], {"arm": "E1s", "read": 1}),
    "O1": (["--arm", "O", "--ny", "1", "--steps", "512"], {"arm": "O", "ny": 1, "read": 0}),
    "O1_rd": (["--arm", "O", "--ny", "1", "--read", "--steps", "512"], {"arm": "O", "ny": 1, "read": 1}),
    "H1": (["--arm", "H", "--ny", "1", "--steps", "2048"], {"arm": "H", "ny": 1, "read": 0, "voc": 157184}),
    "H1_rd": (["--arm", "H", "--ny", "1", "--read", "--steps", "2048"], {"arm": "H", "ny": 1, "read": 1, "voc": 157184}),
    "H_hot_rd": (["--arm", "H", "--ny", "1", "--read", "--voc", "4096", "--steps", "1000000"], {"arm": "H", "read": 1, "voc": 4096}),
}


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def e30(dry: bool) -> dict:
    if not dry:
        time.sleep(C.SETTLE_S)
    cmd = [str(E30), "6", "1" if dry else str(E30_REPS)]
    t0 = time.time()
    split = E44.Split()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    system, foreign = split.close(E44._process_times(int(proc._handle)))
    sizes = []
    for x in out.decode(errors="replace").splitlines():
        if x and not x.startswith("#"):
            b, mb, best, med = x.split(",")
            sizes.append({"bytes": int(b), "mb": float(mb), "best_gb_s": float(best), "median_gb_s": float(med)})
    rec = {"arm": "E30", "cmd": cmd, "returncode": proc.returncode, "sizes": sizes, "stderr_tail": err.decode(errors="replace")[-300:],
           "system_pct": system, "foreign_pct": foreign, "wall_s": time.time() - t0}
    big = [s for s in sizes if s["mb"] >= 1024]
    if proc.returncode or len(big) != 4:
        rec["status"] = "FAILED"
        return rec
    mid = sorted(s["median_gb_s"] for s in big)[1:3]
    rec["ceiling_median_gb_s"] = sum(mid) / 2   # E30's BW-CEIL: the median of the four sizes >= 1 GB
    rec["ceiling_best_gb_s"] = max(s["best_gb_s"] for s in big)
    rec["status"] = "OK" if foreign == foreign and foreign < S0.OCC_BAR else "VOID"
    return rec


def run(a: argparse.Namespace) -> int:
    C.ARMS = ARMS
    rep = {"cell": "S3D-bw", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cell_sha256": S0.sha256(C.CELL), "e30_sha256": S0.sha256(E30),
           "rounds": ROUNDS, "processes": [], "occ_bar_pct": S0.OCC_BAR}

    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print("CONFIG", json.dumps({k: rep[k] for k in ("cell_sha256", "e30_sha256", "rounds")}), list(ARMS) + ["E30"], flush=True)
    save()
    if not a.dry:
        pre = E44.watch(S0.PREFLIGHT_SECONDS)
        mean = sum(pre) / len(pre) if pre else float("nan")
        rep["preflight"] = {"mean": mean, "admissible": bool(pre) and mean < S0.OCC_BAR}
        if not rep["preflight"]["admissible"]:
            rep["verdict_input"] = "VOID: pre-flight occupancy"
            save()
            return 1
    names, repl = list(ARMS) + ["E30"], {}
    for r in range(1 if a.dry else ROUNDS):
        for arm in names[r % len(names):] + names[:r % len(names)]:
            while True:
                rec = e30(a.dry) if arm == "E30" else C.one(arm, a.dry)
                rec["round"] = r
                rep["processes"].append(rec)
                save()
                print(f"r{r} {arm} {rec['status']} foreign={rec.get('foreign_pct', float('nan')):.2f}% {rec.get('ms_median', rec.get('ceiling_median_gb_s'))} "
                      f"gb_s={rec.get('gb_s', rec.get('ceiling_best_gb_s'))} wall={rec['wall_s']:.0f}", flush=True)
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


def dr_paused_since(t: str) -> bool:
    """The D-R chain's last line is a 'paused' event written at or after t (its log is one dict per line)."""
    try:
        last = [x for x in DR_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()][-1]
    except (OSError, IndexError):
        return False
    return "'kind': 'paused'" in last and last.split("'time': '")[-1][:19] >= t


def chain(a: argparse.Namespace) -> int:
    t0 = time.time()
    while True:
        lines, _ = B.read()
        s, e = B.section(lines, b"OCCUPATO")
        busy = [x.decode("utf-8", "replace") for x in lines[s:e] if x.strip() and x.startswith(b"| ") and not x.startswith(b"| PID")
                and not x.startswith(b"|---") and TAG.encode() not in x and DR_TAG not in x]
        apps = C.running(a.wait_closed)
        if not busy and not apps:
            break
        if time.time() - t0 > 72 * 3600:
            print(stamp(), "gave up after 72 h:", busy, apps, flush=True)
            return 1
        print(stamp(), "waiting:", [x[:60] for x in busy], apps, flush=True)
        time.sleep(600)
    rc = 1
    paused_at = stamp()
    DR_PAUSE.write_text(f"S3D amendment 1, {paused_at}\n", encoding="utf-8")
    try:
        lines, _ = B.read()
        dr_running = any(DR_TAG in x for x in lines[slice(*B.section(lines, b"OCCUPATO"))])
        t1 = time.time()
        while dr_running and not dr_paused_since(paused_at):
            if time.time() - t1 > 3 * 3600:
                print(stamp(), "the D-R run did not pause within 3 h", flush=True)
                return 1
            print(stamp(), "waiting for the D-R run to pause", flush=True)
            time.sleep(60)

        def take(lines):
            lines = drop(lines, b"CODA")
            _, b = B.section(lines, b"OCCUPATO")
            lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
            return lines
        edit(take)
        try:
            print(stamp(), "booked, the D-R run paused, running", flush=True)
            rc = subprocess.run([sys.executable, "-I", str(HERE / "s3d_bw.py"), "run", "--out", str(RES / "s3d_bw.json")]).returncode
            print(stamp(), "cells rc", rc, flush=True)
            rc2 = subprocess.run([sys.executable, "-I", str(HERE / "s3d_bw_verdict.py"), "--cells", str(RES / "s3d_bw.json"),
                                  "--json", str(RES / "s3d_bw_verdict.json")]).returncode
            print(stamp(), "verdict rc", rc2, flush=True)
        finally:
            def release(lines):
                lines = drop(lines, b"OCCUPATO")
                s, _ = B.section(lines, b"Storico (ultime righe)")
                out = "finita, macchina libera" if rc == 0 else f"finita con rc {rc} (vedi s3d_bw.json), macchina libera"
                lines.insert(s, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3D emendamento 1 (s3d_bw.py, tempi) | {out} |".encode("utf-8"))
                return lines
            edit(release)
    finally:
        if DR_PAUSE.exists():
            DR_PAUSE.unlink()
        print(stamp(), "PAUSE removed; S3D AMENDMENT 1 DONE", rc, flush=True)
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--dry", action="store_true", help="one short process per arm, no pre-flight")
    r.set_defaults(fn=run)
    c = sp.add_parser("chain")
    c.add_argument("--wait-closed", default="", type=lambda x: [y for y in x.split(",") if y])
    c.set_defaults(fn=chain)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
