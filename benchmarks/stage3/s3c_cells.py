"""Stage 3, S3C: ik_llama.cpp's flash attention inside the engine, timed at flash's shape.  Idle machine, timing cells.

Arms (protocol S3C_IK_ATTENTION_IN_ENGINE_PROTOCOL_20261129.md):
  eng_ik      the engine's ik branch (c50_engine.c ik_attention, engine pool), q8_0, context 2048   <- judged
  eng_own     the engine's own attention job, same binary, q8_0, 2048                              <- the engine's row today
  ggml_ik     stage 2's s2l_attn: ik's kernel in ggml's own pool, q8_0, 2048 (the desk's 5.95 ms)  <- the bridge
  eng_ik_512  eng_ik at context 512                                                                 <- control: the time moves with context
Before any timing: --check on eng_own and eng_ik at 2048 (rel_err, wrong KV head).  3 rounds, rotated; occupancy, pre-flight and
replacements as stage 2's s2l_cells.py.  The run prints numbers only; s3c_verdict.py reads them.

Usage: python -I benchmarks/stage3/s3c_cells.py run --out benchmarks/stage3/results/s3c_cells.json [--dry]
       python -I benchmarks/stage3/s3c_cells.py parity --own <run>.pos.bin --ik <run>.pos.bin --json benchmarks/stage3/results/s3c_parity.json
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "chatbot50"))
sys.path.insert(0, str(ROOT / "benchmarks" / "donor_adaptation" / "engine"))
import c50_s0_run as S0  # noqa: E402
import e44_interval as E44  # noqa: E402

CELL = HERE / "bin" / "s3c_attn.exe"
GGML = ROOT / "benchmarks" / "stage2" / "bin" / "s2l_attn.exe"
ROUNDS = 3
ARMS = {
    "eng_ik": ([str(CELL), "--att", "ik", "--ctx", "2048"], '"att": "ik"', '"ctx": 2048'),
    "eng_own": ([str(CELL), "--att", "own", "--ctx", "2048"], '"att": "own"', '"ctx": 2048'),
    "ggml_ik": ([str(GGML), "--path", "fa", "--kv", "q8_0", "--ctx", "2048", "--threads", "6"], '"path": "fa", "kv": "q8_0"', '"ctx": 2048'),
    "eng_ik_512": ([str(CELL), "--att", "ik", "--ctx", "512"], '"att": "ik"', '"ctx": 512'),
}


def launch(cmd: list[str]) -> tuple[subprocess.Popen, bytes, bytes, float, float]:
    split = E44.Split()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate()
    system, foreign = split.close(E44._process_times(int(proc._handle)))
    return proc, out, err, system, foreign


def one(arm: str, dry: bool) -> dict:
    cmd, want, want_ctx = ARMS[arm]
    cmd = cmd + ((["--steps", "4"] if "s3c" in cmd[0] else ["--tokens", "2", "--reps", "1"]) if dry else [])
    t0 = time.time()
    proc, out, err, system, foreign = launch(cmd)
    lines = out.decode(errors="replace").splitlines()
    config = [x for x in lines if x.startswith("CONFIG ")]
    rows = [json.loads(x[7:]) for x in lines if x.startswith("RESULT ")]
    rec = {"arm": arm, "cmd": cmd, "returncode": proc.returncode, "config": config, "stderr_tail": err.decode(errors="replace")[-300:],
           "system_pct": system, "foreign_pct": foreign, "wall_s": time.time() - t0}
    if proc.returncode or len(config) != 1 or len(rows) != 1 or want not in config[0] or want_ctx not in config[0]:
        rec["status"] = "FAILED"
        return rec
    rec.update(rows[0])
    rec["status"] = "OK" if foreign == foreign and foreign < S0.OCC_BAR else "VOID"
    return rec


def checks() -> dict:
    res = {}
    for att in ("own", "ik"):
        proc = subprocess.run([str(CELL), "--att", att, "--ctx", "2048", "--check"], capture_output=True, text=True)
        rows = [json.loads(x[6:]) for x in proc.stdout.splitlines() if x.startswith("CHECK ")]
        res[att] = rows[0] if proc.returncode == 0 and len(rows) == 1 else {"failed": proc.returncode, "stderr": proc.stderr[-300:]}
    return res


def run(a: argparse.Namespace) -> int:
    rep = {"cell": "S3C-cells", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "cell_sha256": S0.sha256(CELL), "ggml_sha256": S0.sha256(GGML),
           "rounds": ROUNDS, "processes": [], "occ_bar_pct": S0.OCC_BAR}

    def save():
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print("CONFIG", json.dumps({k: rep[k] for k in ("cell_sha256", "ggml_sha256", "rounds")}), list(ARMS), flush=True)
    rep["checks"] = checks()
    save()
    print("CHECKS", json.dumps(rep["checks"]), flush=True)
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
                print(f"r{r} {arm} {rec['status']} foreign={rec.get('foreign_pct', float('nan')):.2f}% {rec.get('ms_median')} wall={rec['wall_s']:.0f}", flush=True)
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


REC = struct.Struct("<iiiiffd")


def read_pos(p: Path) -> list[tuple]:
    b = p.read_bytes()
    return [REC.unpack_from(b, i) for i in range(0, len(b), REC.size)]


def parity(a: argparse.Namespace) -> int:
    """Mini, end to end: the engine scoring the same documents with its own attention and with ik's, both on a q8_0 cache."""
    own, ik = read_pos(a.own), read_pos(a.ik)
    if len(own) != len(ik) or any(x[:3] != y[:3] for x, y in zip(own, ik)):
        print(json.dumps({"status": "FAILED: the two runs did not score the same positions"}))
        return 1
    n = len(own)
    top1 = sum(x[3] == y[3] for x, y in zip(own, ik)) / n
    dlp = [abs(x[4] - y[4]) for x, y in zip(own, ik)]
    nll_own, nll_ik = -sum(x[4] for x in own) / n, -sum(y[4] for y in ik) / n
    out = {"positions": n, "top1_agreement": top1, "mean_abs_dlogp_target": sum(dlp) / n, "max_abs_dlogp_target": max(dlp),
           "nll_own": nll_own, "nll_ik": nll_ik, "nll_diff": nll_ik - nll_own,
           "own_sha256": S0.sha256(a.own), "ik_sha256": S0.sha256(a.ik)}
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--dry", action="store_true", help="checks and one short process per arm, no pre-flight")
    r.set_defaults(fn=run)
    q = sp.add_parser("parity")
    q.add_argument("--own", type=Path, required=True)
    q.add_argument("--ik", type=Path, required=True)
    q.add_argument("--json", type=Path)
    q.set_defaults(fn=parity)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
