"""Stage 3, S3D part 2: expert reuse between adjacent tokens on mini, at sx3's form.  CPU, no idle machine.

run      sx3's form (e2e_rowx's file, top slot in layers 1-19 from the IQ3_KS copy, S3A's command) scores A4's documents 1-12 (29,921
         positions; context 8192, as the engine read them in S3C: document 2 has 4,617 tokens, past the tool's default 4096) at k = 4, mass 16, every position, with the hook writing the kept ids (--moe-dump).  Books itself in PRENOTAZIONI.md.
measure  from the dump: rho = mean over MoE layers and adjacent positions of |S_t & S_t+1| / 4; the top slot repeated; rho per layer; the
         union over three positions.  Trivial control: the same on pairs 64 positions apart in one document; random is 4/256.
         Writes the trace part 3 reads: 4,096 adjacent pairs, for flash's MoE layers 1-31 the ids of mini's layer max(1, round(i * 19 / 31)).
Reported, no label (the speculation line is s3d_verdict.py's).

Usage: python -I benchmarks/stage3/s3d_reuse.py run [--no-book]
       python -I benchmarks/stage3/s3d_reuse.py measure
       python -I benchmarks/stage3/s3d_reuse.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import s3c_chain as B  # noqa: E402

TOOL = ROOT / "benchmarks" / "stage2" / "bin" / "s2x_llama_score_ua_avx2_s3d.exe"
MODEL = Path("E:/SiliconLLM_Artifacts/stage2/s2n/q4/e2e_rowx.gguf")
MODEL_SHA = "cc047475472ab952729824894037a94e345c71724c07d06ae206d31331e387f1"
COPY = Path("C:/SiliconLLM_fast/s3a/slot3-q8.gguf")
DOCS = Path("E:/SiliconLLM_Artifacts/campaigns/chatbot50_20261016/a4/inputs/docs.tsv")
ART = Path("E:/SiliconLLM_Artifacts/stage3/s3d")
DUMP = ART / "reuse_ids.bin"
TRACE = ART / "trace_pairs.bin"
RES = HERE / "results"
K, NE, MINI_MOE, FLASH_MOE, PAIRS, FAR = 4, 256, 19, 31, 4096, 64
TAG = "S3D parte 2"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3D parte 2: riuso degli esperti su mini (s3d_reuse.py) | no | tutta | ~30 GB | no | {start} | ~1 h "
       "| log C:/SiliconLLM_fast/s3d2.out.log |")


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def doc_lengths() -> list[int]:
    return [len(x.split("\t")[1].split(",")) for x in DOCS.read_text(encoding="utf-8").splitlines()[:12]]


def read_dump(p: Path) -> dict[int, np.ndarray]:
    """layer -> [tokens, K] ids, records concatenated in order."""
    b, off, per = p.read_bytes(), 0, {}
    while off < len(b):
        layer, n, k = np.frombuffer(b, np.int32, 3, off)
        off += 12
        ids = np.frombuffer(b, np.int16, int(n) * int(k), off).reshape(int(n), int(k))
        off += ids.nbytes
        per.setdefault(int(layer), []).append(ids)
    return {l: np.concatenate(v) for l, v in per.items()}


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a_i & b_i| for rows of K ids."""
    return (a[:, :, None] == b[:, None, :]).any(-1).sum(-1)


def measure_ids(per: dict[int, np.ndarray], lens: list[int]) -> tuple[dict, np.ndarray]:
    layers = sorted(per)
    n = per[layers[0]].shape[0]
    fed = lens if sum(lens) == n else [x - 1 for x in lens]
    if sum(fed) != n or any(per[l].shape[0] != n for l in layers):
        raise ValueError(f"token count {n} does not match the documents ({sum(lens)})")
    starts = np.cumsum([0] + fed[:-1])
    adj = np.concatenate([np.arange(s, s + f - 1) for s, f in zip(starts, fed)])
    far = np.concatenate([np.arange(s, s + f - FAR) for s, f in zip(starts, fed) if f > FAR])
    tri = np.concatenate([np.arange(s, s + f - 2) for s, f in zip(starts, fed)])
    out = {"layers": layers, "tokens": int(n), "pairs_adjacent": int(adj.size), "pairs_far": int(far.size), "per_layer": {}}
    ra, rf, rs, un = [], [], [], []
    for l in layers:
        x = per[l]
        a = overlap(x[adj], x[adj + 1]) / K
        f = overlap(x[far], x[far + FAR]) / K
        s = (x[adj, 0] == x[adj + 1, 0]).mean()
        u = np.array([len(set(r)) for r in np.concatenate([x[tri], x[tri + 1], x[tri + 2]], axis=1)]).mean()
        out["per_layer"][str(l)] = {"rho": float(a.mean()), "rho_far": float(f.mean()), "slot_repeat": float(s), "union3": float(u)}
        ra.append(a.mean()); rf.append(f.mean()); rs.append(s); un.append(u)
    out.update(rho=float(np.mean(ra)), rho_far=float(np.mean(rf)), rho_random=K / NE, slot_repeat=float(np.mean(rs)),
               union3=float(np.mean(un)), union3_disjoint=3 * K)
    rng = np.random.default_rng(20261207)
    pick = np.sort(rng.choice(adj, size=min(PAIRS, adj.size), replace=False))
    trace = np.zeros((pick.size, FLASH_MOE, 2, K), dtype=np.int16)
    for i in range(1, FLASH_MOE + 1):
        m = max(1, round(i * MINI_MOE / FLASH_MOE))
        trace[:, i - 1, 0] = per[m][pick]
        trace[:, i - 1, 1] = per[m][pick + 1]
    out["trace_rho"] = float((overlap(trace[:, :, 0].reshape(-1, K), trace[:, :, 1].reshape(-1, K)) / K).mean())
    return out, trace


def run(a: argparse.Namespace) -> int:
    ART.mkdir(parents=True, exist_ok=True)
    if not a.no_book:
        while True:
            busy = B.others_busy()
            if not busy:
                break
            print(stamp(), "OCCUPATO not empty, waiting:", [x[:60] for x in busy], flush=True)
            time.sleep(600)
        lines, nl = B.read()
        s, e = B.section(lines, b"CODA")
        lines = lines[:s] + [x for x in lines[s:e] if TAG.encode() not in x] + lines[e:]
        _, b = B.section(lines, b"OCCUPATO")
        lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
        B.write(lines, nl)
    rc = 1
    try:
        docs = ART / "docs1_12.tsv"
        docs.write_text("\n".join(DOCS.read_text(encoding="utf-8").splitlines()[:12]) + "\n", encoding="utf-8")
        cmd = [str(TOOL), "--model", str(MODEL), "--ids", str(docs), "--out", str(ART / "reuse"), "--threads", "6", "--ubatch", "512", "--ctx", "8192",
               "--max-projected-s", str(24 * 3600), "--exact-from", str(COPY), "--exact-mode", "top", "--exact-layers", "1-19",
               "--moe-mode", "top", "--moe-k", "4", "--moe-mass", "16", "--moe-dump", str(DUMP)]
        print(stamp(), "RUN", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        lines = p.stdout.splitlines()
        rec = {"cmd": cmd, "returncode": p.returncode, "config": [x for x in lines if x.startswith("CONFIG")],
               "moe": [x for x in lines if x.startswith(("MOE", "DUMP", "MIX"))], "stderr_tail": p.stderr[-400:], "tool_sha256": B_sha(TOOL)}
        need = [f"model={MODEL} ", "moe_k=4 ", "moe_mass=16 ", "exact_layers=1-19 ", f"exact_from={COPY} ", f"moe_dump={DUMP} "]
        ok = p.returncode == 0 and len(rec["config"]) == 1 and all(x in rec["config"][0] for x in need) and any(x.startswith("DUMP") for x in rec["moe"])
        rec["status"] = "COMPLETE" if ok else "FAILED"
        (RES / "s3d_reuse_run.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(stamp(), rec["status"], rec["moe"], flush=True)
        rc = 0 if ok else 1
        if ok:
            rc = measure(a)
        return rc
    finally:
        if not a.no_book:
            lines, nl = B.read()
            s, e = B.section(lines, b"OCCUPATO")
            lines = lines[:s] + [x for x in lines[s:e] if TAG.encode() not in x] + lines[e:]
            s, _ = B.section(lines, b"Storico (ultime righe)")
            lines.insert(s, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3D parte 2 (s3d_reuse.py) | "
                            f"{'finita' if rc == 0 else f'finita con rc {rc}'}, macchina libera |".encode("utf-8"))
            B.write(lines, nl)
        print(stamp(), "S3D PART 2 DONE", rc, flush=True)


def B_sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measure(a: argparse.Namespace) -> int:
    out, trace = measure_ids(read_dump(DUMP), doc_lengths())
    trace.tofile(TRACE)
    out.update(dump_sha256=B_sha(DUMP), trace=str(TRACE), trace_shape=list(trace.shape), trace_sha256=B_sha(TRACE),
               model_sha256_pinned=MODEL_SHA)
    (RES / "s3d_reuse.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "per_layer"}))
    return 0


def selftest() -> int:
    rng = np.random.default_rng(1)
    lens = [300, 200]
    n = sum(lens)
    rand = {l: np.stack([rng.choice(NE, K, replace=False) for _ in range(n)]).astype(np.int16) for l in range(1, MINI_MOE + 1)}
    r1, _ = measure_ids(rand, lens)
    same = {l: np.repeat(rng.choice(NE, (1, K), replace=False), n, axis=0).astype(np.int16) for l in range(1, MINI_MOE + 1)}
    r2, t2 = measure_ids(same, lens)
    cases = {"random near 4/256": abs(r1["rho"] - K / NE) < 0.01, "constant routing gives 1": r2["rho"] == 1.0 and r2["rho_far"] == 1.0,
             "union3 of constant is K": r2["union3"] == K, "trace keeps the overlap": r2["trace_rho"] == 1.0 and t2.shape[1] == FLASH_MOE,
             "far control sees no adjacency": abs(r1["rho_far"] - K / NE) < 0.01}
    try:
        measure_ids(rand, [100])
        cases["count mismatch caught"] = False
    except ValueError:
        cases["count mismatch caught"] = True
    good = all(cases.values())
    print(f"selftest {'PASS' if good else 'FAIL'} {json.dumps(cases)}")
    return 0 if good else 1


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--no-book", action="store_true")
    r.set_defaults(fn=run)
    m = sp.add_parser("measure")
    m.set_defaults(fn=measure)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
