"""Stage 3, second test (S3B): sx19 with its exact slot read from bal plus an R-split residual.  CPU only, Ling-mini.

    sxr  e2e_rowx's file unchanged, top slot in layers 1-19 read from a copy whose values are e2e_rowx's own bal codes refined by R-split
         (S3A's gate: per row and per parent level, 4 centroids in units of the parent block's d, imatrix-weighted 1-D k-means, fp16
         table of 16 values per row; 2 more bits per weight).  The values are held in a Q8_0 container on the SSD, as S3A's.
Panels and slot exactly as sx19 and sx3 (s2n_exact.py's command).

export   computes R-split for every routed expert of layers 1-19 (6 processes), quantizes it to Q8_0 and writes it over a copy of S3A's
         Q8_0 container (same names, shapes and types).  Controls:
           same as the gate   the fast k-means equals s3a_residual_gate.r_split on 8 experts (max abs difference <= 1e-6 of the scale);
           gate reproduced    on the gate's sample (its seed), the container's weighted error is within 2% of the gate's R-split 0.00902;
           structure          every bal block of 32 of the R-split values holds at most 16 values (4 levels x 4 centroids), on that
                              sample (zero and exception blocks, 0.11%, keep their own codes as bins);
           container          Q8_0's squared error against the R-split values is <= 1% of R-split's own error, on that sample;
           untouched          every tensor that is not a routed expert of layers 1-19 equals S3A's container byte for byte;
           planted            the BF16 source fails "structure", S3A's IQ3_KS values fail "gate reproduced".
verdict  as S3A's, chosen by nothing else (paired bootstrap, stage 1's seed and draws):
    The slot kept, sxr - sx19 on recall: KEEPS (lower >= -2.625) / LOSES (upper < -2.625) / NOT SHOWN.
    The slot on the stack, sxr - e2e_rowx on recall: PAYS / COSTS / NOT SHOWN.
    Reported: sxr - sx3 on recall and all panels (what halving the copy's error buys); sxr's stage 1 label and chat gate;
    desk (flash): 53.21 GB, 46.29 ms.
    VOID if an export control fails, a pin differs, a panel is not COMPLETE, or a CONFIG or MIX line does not confirm the slot and its copy.

Usage: python -I benchmarks/stage3/s3b_split.py export --json benchmarks/stage3/results/s3b_export.json
       python -I benchmarks/stage3/s3b_split.py verdict --json benchmarks/stage3/results/s3b_verdict.json
       python -I benchmarks/stage3/s3b_split.py selftest
       python -I benchmarks/stage3/s3b_split.py chain
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage1"))
sys.path.insert(0, str(HERE.parents[0] / "stage2"))
sys.path.insert(0, str(HERE))
import s2n_exact as X  # noqa: E402
import s3a_residual_gate as G  # noqa: E402
import s3a_slot3 as A  # noqa: E402
from s1t_export import BF16, gguf  # noqa: E402
from gguf.quants import dequantize, quantize  # noqa: E402

COPY = Path("C:/SiliconLLM_fast/s3b/split-q8.gguf")
GATE_WREL, GATE_TOL, MAX_DISTINCT = 0.00902202824568364, 0.02, 16       # s3a_residual_gate.json, R-split
RESID_BPW = 2.125                                                       # flash: 2 bits + 16 fp16 per row of 4096 / 1024 (mean 0.125)
NAMES = ("ref", "top4dm16", "e2e_rowx", "sx19", "sx3", "sxr")
R = HERE / "results"
RUN = R / "s3b_run.json"
WORKERS = 6


def desk() -> dict:
    d = A.DESK
    gb = 99857989632 * RESID_BPW / 8 / 1e9
    ms = (29.45 / 4) * RESID_BPW / d["ram"]["slot copy"]["stored (Q4_K_M)"]["bpw"]
    total = d["ram"]["without the slot's copy"]["total_gb"] + gb
    return {"ram_gb": round(total, 2), "slot_ms": round(ms, 2), "form_ms": round(43.05 + ms, 2), "over_line_ms": round(43.05 + ms - 40.49, 2)}


def r_split_fast(W: np.ndarray, d: np.ndarray, lev: np.ndarray, w: np.ndarray) -> np.ndarray:
    """G.r_split, bit for bit: the same unsorted centroids and first-index nearest assignment (sequential strict comparisons equal
    argmin), with the weighted masks computed once per level.  A first version sorted the centroids and assigned by midpoints; where an
    imatrix column is zero a centroid can sit empty, and sorting then reached another solution in 2-5 rows of 2,048 (S3B's VOID)."""
    pos = np.where(d > 0, d, np.nan)
    med = np.nan_to_num(np.nanmedian(pos, axis=1, keepdims=True), nan=1.0)
    d = np.where(d > 0, d, med).astype(np.float32)
    u = W / d
    out = np.zeros_like(W)
    wb = np.broadcast_to(w, W.shape)

    def assign(c):
        best = np.abs(u - c[:, 0:1])
        a = np.zeros(u.shape, dtype=np.int64)
        for k in range(1, 4):
            dk = np.abs(u - c[:, k:k + 1])
            better = dk < best
            a[better], best = k, np.where(better, dk, best)
        return a
    for L in np.unique(lev).tolist():
        m = lev == L
        big = np.float32(1e30)
        lo = np.where(m, u, big).min(axis=1, keepdims=True)
        hi = np.where(m, u, -big).max(axis=1, keepdims=True)
        lo, hi = np.where(lo > hi, 0, lo), np.where(lo > hi, 0, hi)
        c = lo + (hi - lo) * np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float32)[None, :]
        wm, wu = wb * m, wb * u * m
        for _ in range(G.ITERS):
            a = assign(c)
            for k in range(4):
                mk = a == k
                den = (wm * mk).sum(axis=1)
                num = (wu * mk).sum(axis=1)
                c[:, k] = np.where(den > 0, num / np.where(den > 0, den, 1), c[:, k])
        c = c.astype(np.float16).astype(np.float32)
        a = assign(c)
        out = np.where(m, np.take_along_axis(c, a, axis=1) * d, out)
    return out


def _tensor(name: str) -> tuple[str, list[bytes]]:
    imat, _ = G.experts_imatrix()
    src = {t.name: t for t in gguf.GGUFReader(str(BF16)).tensors}[name]
    par = {t.name: t for t in gguf.GGUFReader(str(X.MODEL)).tensors}[name]
    cols, n_exp = int(src.shape[0]), int(src.shape[-1])
    wimp = imat[name].reshape(n_exp, cols)
    out = []
    for e in range(n_exp):
        W = G.expert(src, e)
        d, lev = G.q4_0_parts(par, e)
        v = r_split_fast(W, d, lev, wimp[e][None, :].astype(np.float32))
        out.append(np.ascontiguousarray(quantize(v, gguf.GGMLQuantizationType.Q8_0)).tobytes())
    return name, out


def build() -> dict:
    COPY.parent.mkdir(parents=True, exist_ok=True)
    tmp = COPY.with_suffix(".part")
    shutil.copyfile(A.COPY, tmp)
    rd = gguf.GGUFReader(str(tmp))
    T = {t.name: t for t in rd.tensors}
    names = sorted(n for n in T if "_exps" in n and n.split(".")[1] != "0")
    for n in names:
        if T[n].tensor_type.name != "Q8_0":
            raise SystemExit(f"{n}: {T[n].tensor_type.name} in S3A's container, expected Q8_0")
    mm = np.memmap(tmp, mode="r+")
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        for n, parts in ex.map(_tensor, names):
            t = T[n]
            o, per = int(t.data_offset), int(t.n_bytes) // int(t.shape[-1])
            for e, b in enumerate(parts):
                if len(b) != per:
                    raise SystemExit(f"{n}[{e}]: {len(b)} bytes, expected {per}")
                mm[o + e * per:o + (e + 1) * per] = np.frombuffer(b, dtype=np.uint8)
            print(n, f"{time.time() - t0:.0f}s", flush=True)
    mm.flush()
    del mm, rd, T, t                       # the reader's memmaps keep the file open on Windows
    import gc
    gc.collect()
    tmp.replace(COPY)
    return {"tensors": len(names), "build_s": round(time.time() - t0, 1)}


def controls(copy: Path, plant: str | None = None) -> dict:
    """The gate's sample (same seed and order): fast = gate's r_split, the gate's error reproduced, structure, container; untouched tensors."""
    imat, _ = G.experts_imatrix()
    src = {t.name: t for t in gguf.GGUFReader(str(BF16)).tensors}
    par = {t.name: t for t in gguf.GGUFReader(str(X.MODEL)).tensors}
    box = {t.name: t for t in gguf.GGUFReader(str(copy)).tensors}
    iq3 = {t.name: t for t in gguf.GGUFReader(str(A.IQ3_BF16)).tensors}
    rng = np.random.default_rng(G.SEED)
    names = sorted(n for n in src if "_exps" in n and n.split(".")[1] != "0")
    num = den = cerr = rerr = 0.0
    worst, same_max, checked = 0, 0.0, 0
    for n in names:
        t = src[n]
        cols = int(t.shape[0])
        wimp = imat[n].reshape(int(t.shape[-1]), cols)
        for e in rng.choice(int(t.shape[-1]), G.PER_TENSOR, replace=False):
            W = G.expert(t, int(e))
            w = wimp[e][None, :].astype(np.float32)
            d, lev = G.q4_0_parts(par[n], int(e))
            v = r_split_fast(W, d, lev, w)
            if plant == "bf16":
                v = W.copy()
            if checked < 8:
                ref = G.r_split(W, d, lev, w)
                same_max = max(same_max, float(np.abs(ref - v).max() / (np.abs(ref).max() + 1e-30)))
            checked += 1
            got = G.expert(iq3[n], int(e)) if plant == "iq3" else G.expert(box[n], int(e))
            num += float((w * (got - W) ** 2).sum())
            den += float((w * W * W).sum())
            cerr += float(((got - v) ** 2).sum())
            rerr += float(((v - W) ** 2).sum())
            blk = (np.isin(lev, (-3, -1, 1, 3)) & (d > 0)).reshape(-1, 32).all(axis=1)     # bal blocks; zero and exception blocks keep their codes
            vb = np.sort(v.reshape(-1, 32)[blk], axis=1)
            worst = max(worst, int((1 + (np.diff(vb, axis=1) != 0).sum(axis=1)).max()) if len(vb) else 0)
    wrel = num / den
    base = {t.name: t for t in gguf.GGUFReader(str(A.COPY)).tensors}
    mb, mc = np.memmap(A.COPY, mode="r"), np.memmap(copy, mode="r")
    first = min(int(t.data_offset) for t in base.values())
    untouched = bool(np.array_equal(mb[:first], mc[:first])) and all(
        np.array_equal(mb[int(t.data_offset):int(t.data_offset) + int(t.n_bytes)], mc[int(t.data_offset):int(t.data_offset) + int(t.n_bytes)])
        for n, t in base.items() if n not in names)
    rec = {"fast_vs_gate_max_rel": same_max, "same_as_gate": same_max <= 1e-6, "weighted_rel": wrel,
           "gate_reproduced": abs(wrel - GATE_WREL) <= GATE_TOL * GATE_WREL, "max_distinct_per_32": worst, "structure": worst <= MAX_DISTINCT,
           "container_ratio": cerr / max(rerr, 1e-30), "container_ok": cerr <= A.CONTAINER_MAX * rerr, "untouched": untouched}
    rec["ok"] = all(rec[k] for k in ("same_as_gate", "gate_reproduced", "structure", "container_ok", "untouched"))
    return rec


def export() -> dict:
    t0 = time.time()
    b = build() if not COPY.exists() else {"tensors": 57, "build_s": None}
    c = controls(COPY)
    p1, p2 = controls(COPY, plant="bf16"), controls(COPY, plant="iq3")
    ok = c["ok"] and b["tensors"] == 57 and not p1["structure"] and not p2["gate_reproduced"]
    return {**b, **c, "planted_bf16_fails_structure": not p1["structure"], "planted_iq3_fails_gate": not p2["gate_reproduced"], "ok": ok,
            "copy": str(COPY), "copy_sha256": X.sha256(COPY), "desk": desk(), "seconds": round(time.time() - t0, 1)}


def judge(arms: dict, deg: dict, valid: bool) -> dict:
    J = X.JUDGED
    n = {p: len(arms["ref"][p]) for p in J}
    for x in NAMES:
        if {p: len(arms[x][p]) for p in J} != n:
            raise SystemExit(f"{x} does not score the same items as ref")

    def rec(x, idx=None):
        return float(np.mean([100.0 * (arms[x][p] if idx is None else arms[x][p][idx[p]]).mean() for p in X.RECALL]))
    rng = np.random.default_rng(X.SEED)
    b = {k: [] for k in ("keep", "stack", "vs3", "vs3all", "all", "d")}
    for _ in range(X.DRAWS):
        idx = {p: rng.integers(0, n[p], n[p]) for p in J}
        b["keep"].append(rec("sxr", idx) - rec("sx19", idx))
        b["stack"].append(rec("sxr", idx) - rec("e2e_rowx", idx))
        b["vs3"].append(rec("sxr", idx) - rec("sx3", idx))
        b["vs3all"].append(X.points(arms["sxr"], idx) - X.points(arms["sx3"], idx))
        b["all"].append(X.points(arms["sxr"], idx) - X.points(arms["sx19"], idx))
        b["d"].append(X.points(arms["sxr"], idx) - X.points(arms["ref"], idx))
    a = {x: X.points(arms[x]) for x in NAMES}
    r = {x: rec(x) for x in NAMES}
    chat = {x: int(arms[x]["chat"].sum()) for x in NAMES}
    k, c = X.ci(b["keep"]), X.ci(b["d"])
    keep = "KEEPS" if k[0] >= -A.HALF_GAIN else "LOSES" if k[1] < -A.HALF_GAIN else "NOT SHOWN"
    chat_ok = chat["sxr"] >= chat["ref"] - X.CHAT_MARGIN and deg["sxr"] <= deg["ref"] + X.DEGEN_MARGIN
    dk = desk()
    return {"valid": valid, "all_vs_ref": {x: a[x] - a["ref"] for x in NAMES[1:]}, "recall_vs_ref": {x: r[x] - r["ref"] for x in NAMES[1:]},
            "chat": chat, "degenerate": deg,
            "kept": {"recall": r["sxr"] - r["sx19"], "ci95": k, "threshold": -A.HALF_GAIN, "all": a["sxr"] - a["sx19"], "all_ci95": X.ci(b["all"]),
                     "label": keep if valid else "VOID"},
            "slot_on_stack": {"recall": r["sxr"] - r["e2e_rowx"], "ci95": X.ci(b["stack"]),
                              "label": X.three(X.ci(b["stack"]), "PAYS", "COSTS", "NOT SHOWN") if valid else "VOID"},
            "over_sx3": {"recall": r["sxr"] - r["sx3"], "ci95": X.ci(b["vs3"]), "all": a["sxr"] - a["sx3"], "all_ci95": X.ci(b["vs3all"])},
            "sxr": {"delta": a["sxr"] - a["ref"], "ci95": c, "label": X.label(c) if valid else "VOID", "chat_ok": chat_ok,
                    "desk_ram_gb": dk["ram_gb"], "desk_ms": dk["form_ms"], "desk_tok_s": 1000.0 / dk["form_ms"], "over_line_ms": dk["over_line_ms"]}}


def verdict() -> dict:
    arms = {x: {p: X.vec(json.loads((X.SCORES / f"{x}.json").read_text(encoding="utf-8")), p) for p in X.JUDGED} for x in NAMES}
    deg = {x: X.degenerate_count(X.WORK / x) for x in NAMES}
    ex = json.loads((R / "s3b_export.json").read_text(encoding="utf-8"))
    ru = json.loads(RUN.read_text(encoding="utf-8"))["arms"].get("sxr", {})
    p = ru.get("panels", {})
    valid = bool(ex["ok"] and ru.get("model_sha256") == X.MODEL_SHA and ru.get("p0_sha256") == ex["copy_sha256"] and ru.get("layers") == "1-19"
                 and all(p.get(x[0], {}).get("status") == "COMPLETE" for x in X.PANELS)
                 and all("exact_layers=1-19 " in p[x[0]]["config"][0] and f"exact_from={COPY} " in p[x[0]]["config"][0] for x in X.PANELS))
    return judge(arms, deg, valid)


def selftest() -> int:
    rng = np.random.default_rng(4)
    n = {"nq": 300, "tqa": 300, "gsm8k": 100, "arc": 300, "mmlu": 300, "chat": 40}
    base = {p: rng.random(k) < 0.5 for p, k in n.items()}

    def up(v, share, val):
        out = {}
        for p, x in v.items():
            x = x.copy()
            x[rng.random(len(x)) < share] = val
            out[p] = x
        return out
    arms = {x: {p: v.copy() for p, v in base.items()} for x in NAMES}
    arms["ref"] = up(base, 0.2, True)
    arms["sx19"] = up(base, 0.15, True)
    deg = {x: 0 for x in NAMES}
    cases = [(judge(dict(arms, sxr=arms["sx19"]), deg, True)["kept"]["label"], "KEEPS"),
             (judge(arms, deg, True)["kept"]["label"], "LOSES"),
             (judge(dict(arms, sxr=arms["sx19"]), deg, True)["slot_on_stack"]["label"], "PAYS"),
             (judge(arms, deg, False)["kept"]["label"], "VOID"), (judge(arms, deg, False)["sxr"]["label"], "VOID"),
             (judge(arms, dict(deg, sxr=9), True)["sxr"]["chat_ok"], False),
             (desk() == {"ram_gb": 53.21, "slot_ms": 3.24, "form_ms": 46.29, "over_line_ms": 5.8}, True)]
    W = rng.standard_normal((4, 64)).astype(np.float32)
    d = np.full((4, 64), 0.5, dtype=np.float32)
    lev = rng.choice([-3, -1, 1, 3], size=(4, 64)).astype(np.int8)
    w = rng.random((1, 64)).astype(np.float32)
    cases.append((float(np.abs(r_split_fast(W, d, lev, w) - G.r_split(W, d, lev, w)).max()) == 0.0, True))
    bad = [i for i, (x, y) in enumerate(cases) if x != y]
    print("selftest", "PASS" if not bad else f"FAIL {bad} {[cases[i] for i in bad]}", len(cases))
    return 0 if not bad else 1


def chain() -> None:
    js = R / "s3b_export.json"
    X.step("benchmarks/stage3/s3b_split.py", "selftest")
    if not js.exists():
        X.step("benchmarks/stage3/s3b_split.py", "export", "--json", str(js))
    rec = json.loads(js.read_text(encoding="utf-8"))
    if not rec["ok"]:
        raise SystemExit("stopped: the R-split copy fails a control (VOID)")
    if not (X.SCORES / "sxr.json").exists():
        X.step("benchmarks/stage3/s3b_split.py", "run", "--copy-sha", rec["copy_sha256"])
        X.step("benchmarks/chatbot50/c50_s2_checks.py", "--a4-inputs", X.A4, "--s2-inputs", X.S2, "--arm-a4", str(X.WORK / "sxr"),
               "--arm-s2", str(X.WORK / "sxr"), "--out", str(X.SCORES / "sxr.json"))
    X.step("benchmarks/stage3/s3b_split.py", "verdict", "--json", str(R / "s3b_verdict.json"))
    print("S3B DONE", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "run", "verdict", "selftest", "chain"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--copy-sha", default="")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "chain":
        chain()
        return 0
    if a.cmd == "run":
        X.P0, X.P0_SHA, X.ARMS = COPY, a.copy_sha, {"sxr": "1-19"}
        return X.run("sxr", RUN)
    R.mkdir(parents=True, exist_ok=True)
    if a.cmd == "export":
        out = export()
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("EXPORT", "OK" if out["ok"] else "VOID", json.dumps(out), flush=True)
        return 0 if out["ok"] else 1
    out = verdict()
    a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
