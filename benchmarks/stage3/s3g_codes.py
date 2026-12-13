"""S3G: the organs' IQ2_KS codes trained end to end on sx3+V, Ling-mini.  Commands:

    grid      ik_llama.cpp's quantizer writes the organs in IQ2_KS again (S2L's command: same file, imatrix and rules) and the levels of every block of 32
              are decoded from its bytes: value = fp32(d_row x s_block) x table[code], s_block an integer in -16..15, table iq2nl_values or its shifted
              half.  Controls: the decoded values, rounded to BF16, must equal ks_stk4's organ bytes exactly (so the grid is the one sx3 reads); the
              nearest level of each original BF16 weight must give back ik's code (reported; the latent start relies on it).
              Writes D/grid/<tensor>.pt: levels fp32 [R, I/32, 4], codes uint8 [R, I], and the original weights' BF16 [R, I].

Usage: python -I benchmarks/stage3/s3g_codes.py grid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "stage2"))
sys.path.insert(0, str(HERE.parents[0] / "stage1"))

D = Path("E:/SiliconLLM_Artifacts/stage3/s3g")
R = ROOT / "benchmarks" / "stage3" / "results"
IK = Path("E:/SiliconLLM_Artifacts/wallmap/tools/ik_llama.cpp")
IK_QUANT = IK / "build-fa" / "bin" / "llama-quantize.exe"
IMAT_ORGANS = Path("E:/SiliconLLM_Artifacts/stage2/s2y/imatrix-organs.dat")       # S2L's legacy imatrix for the organs (s2y_ks.py)
CUSTOM = (r"attn_qkv=iq2_ks,attn_output=iq2_ks,ffn_gate_shexp=iq2_ks,ffn_up_shexp=iq2_ks,ffn_down_shexp=iq2_ks,"
          r"blk\.0\.ffn_gate\.weight=iq2_ks,blk\.0\.ffn_up\.weight=iq2_ks,blk\.0\.ffn_down\.weight=iq2_ks")     # s2y_ks.CUSTOM
IQ2NL = np.array([-31, -13, 1, 17, -26, -8, 6, 22], dtype=np.float32)       # ik's iq2nl_values (ggml-common.h)
LAYERS = 20


def organ_names() -> list[str]:
    out = []
    for i in range(LAYERS):
        out += [f"blk.{i}.attn_qkv.weight", f"blk.{i}.attn_output.weight"]
        out += ([f"blk.0.ffn_{p}.weight" for p in ("gate", "up", "down")] if i == 0 else
                [f"blk.{i}.ffn_{p}_shexp.weight" for p in ("gate", "up", "down")])
    return out


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def ik_reader(path: Path):
    """ik_llama.cpp's gguf-py (it knows IQ2_KS), imported apart from llama.cpp's."""
    sys.path.insert(0, str(IK / "gguf-py"))
    for k in [k for k in sys.modules if k == "gguf" or k.startswith("gguf.")]:
        del sys.modules[k]
    import gguf as ikg   # noqa: E402
    sys.path.pop(0)
    rd = ikg.GGUFReader(str(path))
    for k in [k for k in sys.modules if k == "gguf" or k.startswith("gguf.")]:
        del sys.modules[k]
    return rd


def decode_iq2_ks(raw: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """IQ2_KS bytes of a [rows, cols] tensor -> (levels fp32 [rows, cols/32, 4], codes uint8 [rows, cols]), as dequantize_row_iq2_ks reads them:
    a row is fp16 d then cols/256 blocks of (uint16 extra, uint8 scales[4], uint8 qs[64])."""
    nb = cols // 256
    b = np.ascontiguousarray(raw).view(np.uint8).reshape(rows, 2 + nb * 70)
    d = b[:, :2].copy().view(np.float16)[:, 0].astype(np.float32)                       # [rows]
    blk = b[:, 2:].reshape(rows, nb, 70)
    extra = blk[:, :, :2].copy().view(np.uint16)[..., 0].astype(np.int32)               # [rows, nb]
    sc = blk[:, :, 2:6].astype(np.int32)                                                 # [rows, nb, 4]
    qs = blk[:, :, 6:].astype(np.int32)                                                  # [rows, nb, 64]
    levels = np.zeros((rows, nb, 8, 4), dtype=np.float32)
    codes = np.zeros((rows, nb, 8, 32), dtype=np.uint8)
    for b32 in range(8):
        ib64, half = divmod(b32, 2)
        nib = (sc[:, :, ib64] >> (4 * half)) & 0xF
        hb = (extra >> (8 + 2 * ib64 + half)) & 1
        s = (nib | (hb << 4)) - 16
        shifted = (extra >> (2 * ib64 + half)) & 1
        dl = (d[:, None] * s.astype(np.float32)).astype(np.float32)                    # fp32(d x s), as ik: float d times an int
        tab = np.where(shifted[..., None] == 1, IQ2NL[4:][None, None, :], IQ2NL[:4][None, None, :])
        levels[:, :, b32, :] = (dl[..., None] * tab).astype(np.float32)
        off, shift = 32 * (ib64 // 2), 4 * (ib64 % 2) + 2 * half
        codes[:, :, b32, :] = ((qs[:, :, off:off + 32] >> shift) & 3).astype(np.uint8)
    return levels.reshape(rows, nb * 8, 4), codes.reshape(rows, cols)


def dequant(levels: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """levels fp32 [R, B, 4], codes uint8/int64 [R, B*32] -> fp32 [R, B*32]."""
    r, nb, _ = levels.shape
    return torch.gather(levels, 2, codes.view(r, nb, 32).long()).view(r, nb * 32)


def nearest(levels: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The code of the level nearest to each weight (ties to the lower code).  w fp32 [R, B*32] -> int64 [R, B*32]."""
    r, nb, _ = levels.shape
    dist = (w.view(r, nb, 32, 1) - levels.view(r, nb, 1, 4)).abs()
    return dist.argmin(-1).view(r, nb * 32)


def grid(a) -> int:
    import s2n_train as T                       # llama.cpp's gguf-py: ks_stk4 and the BF16 originals
    from s1t_export import BF16, RUNTIME
    g = D / "grid"
    g.mkdir(parents=True, exist_ok=True)
    ks = D / "ks-im.gguf"
    t0 = time.time()
    if not ks.exists():
        env = {**os.environ, "PATH": os.pathsep.join([str(RUNTIME), os.environ.get("PATH", "")])}
        cmd = [str(IK_QUANT), "--imatrix", str(IMAT_ORGANS), "--ignore-imatrix-rules", "--custom-q", CUSTOM, str(BF16), str(ks) + ".tmp", "Q8_0", "6"]
        q = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        (D / "ks-im.log").write_text(q.stdout + q.stderr, encoding="utf-8")
        if q.returncode:
            raise SystemExit(f"quantize failed ({q.returncode}); see {D / 'ks-im.log'}")
        os.replace(str(ks) + ".tmp", ks)
    ik = {t.name: t for t in ik_reader(ks).tensors}
    stk = {t.name: t for t in T.gguf.GGUFReader(str(T.KS)).tensors}
    org = {t.name: t for t in T.gguf.GGUFReader(str(BF16)).tensors}
    rec = {"ks_im_sha256": sha256(ks), "imatrix_sha256": sha256(IMAT_ORGANS), "ks_stk4_sha256": T.KS_SHA, "tensors": {}}
    for n in organ_names():
        t = ik[n]
        assert t.tensor_type.name == "IQ2_KS", (n, t.tensor_type.name)
        cols, rows = int(t.shape[0]), int(t.shape[1])
        lv, cd = decode_iq2_ks(np.asarray(t.data), rows, cols)
        lv_t, cd_t = torch.from_numpy(lv), torch.from_numpy(cd)
        val = dequant(lv_t, cd_t).to(torch.bfloat16)
        want = T.bf16(stk[n])
        same = int((val.view(torch.int16) == want.view(torch.int16)).sum())
        w0 = T.bf16(org[n])
        near = nearest(lv_t, w0.float())
        agree = int((near == cd_t.long()).sum())
        rec["tensors"][n] = {"shape": [rows, cols], "bytes_equal": same, "n": rows * cols, "nearest_agrees": agree,
                             "zero_blocks": int((lv_t.abs().amax(-1) == 0).sum()), "blocks": int(lv_t.shape[0] * lv_t.shape[1])}
        torch.save({"levels": lv_t, "codes": cd_t, "orig": w0}, g / f"{n}.pt")
        print(n, rows, cols, "bytes equal", same, "/", rows * cols, "nearest agrees", agree, flush=True)
    tot = sum(v["n"] for v in rec["tensors"].values())
    rec["all_bytes_equal"] = all(v["bytes_equal"] == v["n"] for v in rec["tensors"].values())
    rec["nearest_agrees_share"] = sum(v["nearest_agrees"] for v in rec["tensors"].values()) / tot
    rec["weights"] = tot
    rec["seconds"] = round(time.time() - t0, 1)
    (R / "s3g_grid.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "tensors"}))
    return 0 if rec["all_bytes_equal"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid"])
    a = ap.parse_args()
    return {"grid": grid}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
