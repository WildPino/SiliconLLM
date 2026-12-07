"""Stage 3, S3D part 1: rowx_exp's file (bal experts with e2e_rowx's scales in Q4_0, organs exact from P0) converted without loss.

  tq2  routed experts as bal-TQ2_0 with four codes, plus <name>.bal_flat (I8, one bit per group of 256 per row)   <- judged
  q8   routed experts as Q8_0 holding Q4_0's fields: the reference the engine reads with its existing Q8_0 path
Every other tensor and every key are copied as they are.

The Q4_0 export (s1t_export.py, bal_levels) wrote a group of 256 as 8 blocks of one d: four-level groups d = s/2 and q in {-3, -1, 1, 3};
outlier groups d = s and q in {-1, 0, 1}.  Here a group with any even q is flat (ternary): TQ2_0 code q + 1, scale d.  The others are
four-level: code (q + 3) / 2, scale 2d (fp16, exact).  An outlier group with no zero reads the same values either way.
Control: each converted tensor is dequantized and compared with the Q4_0 tensor's own values, bit for bit; the run fails otherwise.
A planted control (`selftest`) moves one code and must be caught.

Usage: python -I benchmarks/stage3/s3d_convert.py convert --kind tq2|q8 --out E:/.../rowx_exp_tq2.gguf --json benchmarks/stage3/results/s3d_convert_tq2.json
       python -I benchmarks/stage3/s3d_convert.py selftest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "E:/SiliconLLM_Artifacts/campaigns/chatbot50_20261016/tools/llama.cpp-5b335f4/gguf-py")
import gguf  # noqa: E402

SRC = Path("E:/SiliconLLM_Artifacts/stage2/s2n/q4/rowx_exp.gguf")
SRC_SHA = "a2a257ec99f192d015b968670934c6408180899f6c8c4e0c4e0504c9e07db7fe"
Q = gguf.GGMLQuantizationType


def q4_fields(raw: np.ndarray, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Q4_0 bytes of a [rows, cols] tensor -> (d fp16 per block [rows, cols/32], q int8 in element order [rows, cols])."""
    b = raw.reshape(-1, cols // 32, 18)
    d = b[:, :, :2].copy().view(np.float16)[..., 0]
    qs = b[:, :, 2:]
    q = np.concatenate([(qs & 15), (qs >> 4)], axis=-1).astype(np.int8) - 8
    return d, q.reshape(-1, cols)


def to_tq2(d: np.ndarray, q: np.ndarray, cols: int) -> tuple[np.ndarray, np.ndarray, dict]:
    rows, g = q.shape[0], cols // 256
    dg = d.reshape(rows, g, 8)
    if not (dg == dg[:, :, :1]).all():
        raise ValueError("a group of 256 holds more than one d")
    qg = q.reshape(rows, g, 256)
    flat = (qg % 2 == 0).any(-1)
    if np.abs(qg).max() > 3 or np.abs(qg[flat]).max(initial=0) > 1 or ((qg[~flat] % 2) == 0).any():
        raise ValueError("codes outside bal's grids")
    code = np.where(flat[..., None], qg + 1, (qg + 3) // 2).astype(np.uint8)          # [rows, g, 256]
    dt = np.where(flat, dg[:, :, 0], (dg[:, :, 0].astype(np.float32) * 2).astype(np.float16))
    c = code.reshape(rows, g, 2, 4, 32)                                                # half, shift l, byte m: idx = half*128 + l*32 + m
    packed = (c[:, :, :, 0] | (c[:, :, :, 1] << 2) | (c[:, :, :, 2] << 4) | (c[:, :, :, 3] << 6)).reshape(rows, g, 64)
    blocks = np.concatenate([packed, dt[..., None].view(np.uint8).reshape(rows, g, 2)], axis=-1).reshape(rows, g * 66)
    flrb = (g + 7) // 8
    bits = np.zeros((rows, flrb * 8), dtype=np.uint8)
    bits[:, :g] = flat
    fl = np.packbits(bits.reshape(rows, flrb, 8), axis=-1, bitorder="little").reshape(rows, flrb)
    return blocks, fl, {"groups": int(rows * g), "flat_groups": int(flat.sum())}


def tq2_values(blocks: np.ndarray, fl: np.ndarray, cols: int) -> np.ndarray:
    rows, g = blocks.shape[0], cols // 256
    b = blocks.reshape(rows, g, 66)
    d = b[:, :, 64:66].copy().view(np.float16)[..., 0].astype(np.float32)
    p = b[:, :, :64].reshape(rows, g, 2, 1, 32)
    code = ((p >> (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 1, 4, 1)) & 3).reshape(rows, g, 256).astype(np.float32)
    flat = np.unpackbits(fl, axis=-1, bitorder="little")[:, :g].astype(bool)
    return (d[..., None] * (code - np.where(flat, 1.0, 1.5)[..., None].astype(np.float32))).reshape(rows, cols)


def to_q8(d: np.ndarray, q: np.ndarray, cols: int) -> np.ndarray:
    rows = q.shape[0]
    return np.concatenate([d[..., None].view(np.uint8).reshape(rows, cols // 32, 2),
                           q.reshape(rows, cols // 32, 32).view(np.uint8)], axis=-1).reshape(rows, cols // 32 * 34)


def q8_values(blocks: np.ndarray, cols: int) -> np.ndarray:
    b = blocks.reshape(blocks.shape[0], cols // 32, 34)
    d = b[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
    return (d[..., None] * b[:, :, 2:].view(np.int8).astype(np.float32)).reshape(blocks.shape[0], cols)


def q4_values(d: np.ndarray, q: np.ndarray, cols: int) -> np.ndarray:
    return (d.astype(np.float32)[..., None] * q.reshape(q.shape[0], cols // 32, 32).astype(np.float32)).reshape(q.shape[0], cols)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def convert(a: argparse.Namespace) -> int:
    t0 = time.time()
    src_sha = sha256(SRC)
    if src_sha != SRC_SHA:
        print(json.dumps({"status": "FAILED: source sha", "sha": src_sha}))
        return 1
    r = gguf.GGUFReader(SRC)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = gguf.GGUFWriter(a.out, arch=arch, use_temp_file=False)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    rec = {"kind": a.kind, "source": str(SRC), "source_sha256": src_sha, "tensors": {}}
    plan = []                                                               # (tensor, name, numpy shape, dtype, type, part)
    for t in r.tensors:
        if t.tensor_type != Q.Q4_0:
            plan.append((t, t.name, np.asarray(t.data).shape, np.asarray(t.data).dtype, t.tensor_type, "copy"))
            continue
        cols = int(t.shape[0])
        lead = tuple(int(x) for x in reversed(t.shape[1:]))                 # numpy order: experts, rows
        if a.kind == "tq2":
            plan.append((t, t.name, lead + (cols // 256 * 66,), np.dtype(np.uint8), Q.TQ2_0, "tq2"))
            plan.append((t, t.name[: -len(".weight")] + ".bal_flat", lead + ((cols // 256 + 7) // 8,), np.dtype(np.int8), Q.I8, "flat"))
        else:
            plan.append((t, t.name, lead + (cols // 32 * 34,), np.dtype(np.uint8), Q.Q8_0, "q8"))
    for _, name, shape, dt, typ, _ in plan:
        w.add_tensor_info(name, shape, dt, int(np.prod(shape)) * dt.itemsize, typ)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    pending = None                                                          # the flag array computed with its tq2 tensor
    for t, name, shape, dt, typ, part in plan:
        if part == "copy":
            w.write_tensor_data(np.asarray(t.data))
            continue
        if part == "flat":
            w.write_tensor_data(pending.view(np.int8).reshape(shape))
            continue
        cols = int(t.shape[0])
        d, q = q4_fields(np.asarray(t.data).reshape(-1), cols)
        want = q4_values(d, q, cols)
        if part == "tq2":
            blocks, pending, info = to_tq2(d, q, cols)
            same = np.array_equal(tq2_values(blocks, pending, cols).view(np.uint32), want.view(np.uint32))
        else:
            blocks, info = to_q8(d, q, cols), {}
            same = np.array_equal(q8_values(blocks, cols).view(np.uint32), want.view(np.uint32))
        rec["tensors"][t.name] = info | {"values_equal": bool(same)}
        if not same:
            w.close()
            Path(a.out).unlink()
            rec["status"] = f"FAILED: values differ in {t.name}"
            print(json.dumps(rec)[:400])
            return 1
        w.write_tensor_data(blocks.reshape(shape))
        print(time.strftime("%H:%M:%S"), t.name, info, flush=True)
    w.close()
    rec.update(status="OK", out=str(a.out), out_sha256=sha256(Path(a.out)), seconds=round(time.time() - t0, 1),
               converted=len(rec["tensors"]), flat_groups=sum(v.get("flat_groups", 0) for v in rec["tensors"].values()))
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "tensors"}))
    return 0


def selftest() -> int:
    rng = np.random.default_rng(7)
    rows, cols = 64, 512
    d = np.repeat(rng.uniform(0.001, 0.02, (rows, cols // 256)).astype(np.float16), 8, axis=1)
    q = rng.choice(np.array([-3, -1, 1, 3], dtype=np.int8), (rows, cols))
    q[5, :256] = rng.choice(np.array([-1, 0, 1], dtype=np.int8), 256)          # one outlier group
    want = q4_values(d, q, cols)
    blocks, fl, info = to_tq2(d, q, cols)
    ok_tq = np.array_equal(tq2_values(blocks, fl, cols), want) and info["flat_groups"] == 1
    ok_q8 = np.array_equal(q8_values(to_q8(d, q, cols), cols), want)
    bad = blocks.copy()
    bad[3, 10] ^= 1                                                             # planted: one code moved
    caught = not np.array_equal(tq2_values(bad, fl, cols), want)
    fl2 = fl.copy()
    fl2[5, 0] ^= 1                                                              # planted: the outlier flag dropped
    caught_flag = not np.array_equal(tq2_values(blocks, fl2, cols), want)
    try:
        q2 = q.copy()
        q2[0, 0] = 2
        to_tq2(d, q2, cols)
        caught_grid = False
    except ValueError:
        caught_grid = True
    res = {"tq2_exact": ok_tq, "q8_exact": ok_q8, "planted_code": caught, "planted_flag": caught_flag, "planted_grid": caught_grid}
    good = all(res.values())
    print(f"selftest {'PASS' if good else 'FAIL'} {json.dumps(res)}")
    return 0 if good else 1


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("convert")
    c.add_argument("--kind", choices=["tq2", "q8"], required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    return convert(a)


if __name__ == "__main__":
    raise SystemExit(main())
