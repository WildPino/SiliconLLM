"""S3A's weight-level gate for the residual copy (protocol, "Gate before any residual cell").  CPU only, minutes, no panels.

The parent is what the 2-bit path already holds: e2e_rowx's routed experts (bal codes with the trained scales, in a Q4_0 container:
value = d * (q - 8), q - 8 in {-3, -1, 1, 3}).  Two residual forms over it, against mini's BF16 weights:
    R-add-32 / R-add-256  W - parent coded at 2 bits, levels {-1.5, -0.5, 0.5, 1.5} * s, one fp16 s per block of 32 / 256 along the row,
                          s chosen per block by imatrix-weighted least squares over a grid (2.5 / 2.0625 bits per weight);
    R-split               Any-Precision's form: per row and per parent level, 4 centroids in units of the parent block's d, fitted by
                          imatrix-weighted 1-D k-means (2 bits per weight plus 16 fp16 values per row).
Beside them, on the same weights: the parent, P0 (Q4_K_M) and the IQ3_KS copy (S3A's export).
Error: imatrix-weighted relative squared error, sum w (What - W)^2 / sum w W^2, with w the per-expert column importance (S2M's
fit24 mean per expert); unweighted relative error beside.  The gate passes for a form if its weighted error is below IQ3_KS's.
Sample: 8 routed experts per tensor (fixed seed), all 57 tensors of layers 1-19.  The share of parent weights in bal's zero or
exception blocks is reported.

Usage: python -I benchmarks/stage3/s3a_residual_gate.py --json benchmarks/stage3/results/s3a_residual_gate.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage1"))
sys.path.insert(0, str(HERE.parents[0] / "stage2"))
sys.path.insert(0, str(HERE))
from s1t_export import BF16, gguf  # noqa: E402
from s2z_ks import experts_imatrix  # noqa: E402
import s2n_exact as X  # noqa: E402
import s3a_slot3 as A  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

SEED, PER_TENSOR, ITERS = 20261129, 8, 15
LEVELS = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
GRID = np.linspace(0.2, 1.4, 25, dtype=np.float32)


def expert(t, e: int) -> np.ndarray:
    """Expert e of a 3-D expert tensor as (rows, cols) float32."""
    raw = np.asarray(t.data)
    n_exp = int(t.shape[-1])
    if t.tensor_type.name == "BF16":
        u = raw.reshape(n_exp, -1)[e].view(np.uint16) if raw.dtype != np.uint16 else raw.reshape(n_exp, -1)[e]
        v = (u.astype(np.uint32) << 16).view(np.float32)
        return v.reshape(int(t.shape[1]), int(t.shape[0]))
    b = raw.reshape(n_exp, -1)[e].reshape(int(t.shape[1]), -1)
    return dequantize(b, t.tensor_type).astype(np.float32).reshape(int(t.shape[1]), int(t.shape[0]))


def q4_0_parts(t, e: int) -> tuple[np.ndarray, np.ndarray]:
    """(d per value, level q - 8 per value) of a Q4_0 expert, both (rows, cols)."""
    rows, cols = int(t.shape[1]), int(t.shape[0])
    raw = np.asarray(t.data).reshape(int(t.shape[-1]), -1)[e].reshape(rows, cols // 32, 18)
    d = raw[..., :2].copy().view(np.float16).astype(np.float32)[..., 0]
    qs = raw[..., 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).astype(np.int8) - 8
    return np.repeat(d, 32, axis=1), q.reshape(rows, cols)


def err(w: np.ndarray, W: np.ndarray, Wh: np.ndarray) -> tuple[float, float, float, float]:
    e2 = (Wh - W) ** 2
    return float((w * e2).sum()), float((w * W * W).sum()), float(e2.sum()), float((W * W).sum())


def r_add(R: np.ndarray, w: np.ndarray, block: int) -> np.ndarray:
    rows, cols = R.shape
    r = R.reshape(rows, cols // block, block)
    ww = np.broadcast_to(w, R.shape).reshape(rows, cols // block, block)
    s0 = np.abs(r).max(axis=-1, keepdims=True) / 1.5 + 1e-12
    best, best_e = None, None
    for g in GRID:
        s = (s0 * g).astype(np.float16).astype(np.float32)
        safe = np.where(s > 0, s, 1)                   # a scale under fp16's range is stored as 0 and codes nothing
        q = np.where(s > 0, LEVELS[np.clip(np.round(r / safe + 1.5), 0, 3).astype(np.int64)] * s, 0)
        e = (ww * (q - r) ** 2).sum(axis=-1, keepdims=True)
        if best is None:
            best, best_e = q, e
        else:
            m = e < best_e
            best, best_e = np.where(m, q, best), np.where(m, e, best_e)
    return best.reshape(rows, cols)


def r_split(W: np.ndarray, d: np.ndarray, lev: np.ndarray, w: np.ndarray) -> np.ndarray:
    """bal's zero blocks (d = 0) and exception blocks (other codes, S2N's export) keep their own code as the bin; a zero block takes its
    row's median nonzero d as the unit."""
    pos = np.where(d > 0, d, np.nan)
    med = np.nan_to_num(np.nanmedian(pos, axis=1, keepdims=True), nan=1.0)
    d = np.where(d > 0, d, med).astype(np.float32)
    u = W / d
    out = np.zeros_like(W)
    wb = np.broadcast_to(w, W.shape)
    for L in np.unique(lev).tolist():
        m = lev == L
        big = np.float32(1e30)
        lo = np.where(m, u, big).min(axis=1, keepdims=True)
        hi = np.where(m, u, -big).max(axis=1, keepdims=True)
        lo, hi = np.where(lo > hi, 0, lo), np.where(lo > hi, 0, hi)
        c = lo + (hi - lo) * np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float32)[None, :]
        for _ in range(ITERS):
            a = np.abs(u[:, :, None] - c[:, None, :]).argmin(axis=-1)
            for k in range(4):
                mk = m & (a == k)
                den = (wb * mk).sum(axis=1)
                num = (wb * u * mk).sum(axis=1)
                c[:, k] = np.where(den > 0, num / np.where(den > 0, den, 1), c[:, k])
        c = c.astype(np.float16).astype(np.float32)
        a = np.abs(u[:, :, None] - c[:, None, :]).argmin(axis=-1)
        out = np.where(m, np.take_along_axis(c, a, axis=1) * d, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    t0 = time.time()
    imat, _ = experts_imatrix()
    src = {t.name: t for t in gguf.GGUFReader(str(BF16)).tensors}
    par = {t.name: t for t in gguf.GGUFReader(str(X.MODEL)).tensors}
    p0 = {t.name: t for t in gguf.GGUFReader(str(X.P0)).tensors}
    iq3 = {t.name: t for t in gguf.GGUFReader(str(A.IQ3_BF16)).tensors}
    forms = ("parent", "P0", "IQ3_KS", "R-add-256", "R-add-32", "R-split")
    acc = {f: np.zeros(4) for f in forms}
    split_table_bits, split_weights, off_bal = 0, 0, 0
    rng = np.random.default_rng(SEED)
    names = sorted(n for n in src if "_exps" in n and n.split(".")[1] != "0")
    for n in names:
        t = src[n]
        cols = int(t.shape[0])
        wimp = imat[n].reshape(int(t.shape[-1]), cols)
        for e in rng.choice(int(t.shape[-1]), PER_TENSOR, replace=False):
            W = expert(t, int(e))
            w = wimp[e][None, :].astype(np.float32)
            P = expert(par[n], int(e))
            d, lev = q4_0_parts(par[n], int(e))
            if not np.allclose(d * lev, P, rtol=0, atol=1e-6):
                raise SystemExit(f"{n}: the Q4_0 parse does not give the parent's values")
            off_bal += int((~np.isin(lev, (-3, -1, 1, 3)) | (d == 0)).sum())
            R = W - P
            got = {"parent": P, "P0": expert(p0[n], int(e)), "IQ3_KS": expert(iq3[n], int(e)),
                   "R-add-256": P + r_add(R, w, 256), "R-add-32": P + r_add(R, w, 32), "R-split": r_split(W, d, lev, w)}
            for f, Wh in got.items():
                acc[f] += err(w, W, Wh)
            split_table_bits += W.shape[0] * 16 * 16
            split_weights += W.size
        print(n, f"{time.time() - t0:.0f}s", flush=True)
    res = {f: {"weighted_rel": float(acc[f][0] / acc[f][1]), "rel": float(acc[f][2] / acc[f][3])} for f in forms}
    ref = res["IQ3_KS"]["weighted_rel"]
    bpw = {"parent": 2.0, "P0": 4.833, "IQ3_KS": 3.19, "R-add-256": 2.0 + 2.0625, "R-add-32": 2.0 + 2.5,
           "R-split": 2.0 + 2.0 + split_table_bits / split_weights}
    out = {"note": "weight-level gate, mini's routed experts, layers 1-19, 8 experts per tensor", "seed": SEED, "tensors": len(names),
           "parent_off_bal_share": float(off_bal / split_weights), "forms": {f: res[f] | {"bits_per_weight_read_by_slot": round(bpw[f], 3)} for f in forms},
           "gate": {f: bool(res[f]["weighted_rel"] < ref) for f in ("R-add-256", "R-add-32", "R-split")}, "seconds": round(time.time() - t0, 1)}
    a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
