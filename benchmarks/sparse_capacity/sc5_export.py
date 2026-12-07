#!/usr/bin/env python3
# Sparse Capacity, phase 5 (D-M): export of a phase-4 checkpoint to the engine's file (sc5_engine.c, magic SC5M).
# Protocol: docs/research/SPARSE_CAPACITY/F5_ENGINE_PROTOCOL.md.
#
# Header: 32 int32 (magic, version, V D N H L swa dt_rank xr Dn conv win E n1 n2 dk h k, zeros). Then, fp32 unless said:
#   emb (V, D)
#   per layer: norm (D); SWA: qkv (3D, D), o (D, D); SSM: in_proj (2Dn, D), conv w (Dn, conv), conv b (Dn), x_proj V
#     (xr, Dn), x_proj U (dt_rank + 2N, xr), dt_proj w (Dn, dt_rank), dt_proj b (Dn), A = -exp(A_log) (Dn, N), Dskip (Dn),
#     out_proj (D, Dn); norm2 (D); router q (dk, D), K1 (n1, dk/2), K2 (n2, dk/2), b1 (n1), b2 (n2);
#     bank: gate codes (E h, D/4) uint8, gate scales (E h), up codes, up scales, down codes (E D, h/4) uint8, down scales (E D)
#   norm_f (D), head (V, D)
# Codes: ternary q + 1, 4 per byte, little end first (sc4_host.unpack_codes). q and the scales are sc2_model.w_q of the
# fp32 masters (per row: absmean over the last dim), computed on the GPU in fp32 as in the GPU arms' forward. For the
# host arm the trained codes came from the fused kernel (sc4_adamw.pack); the export counts the codes where the two differ.
#
#   python benchmarks/sparse_capacity/sc5_export.py --arm e8k [--out E:/.../f5/e8k.sc5]
import argparse, hashlib, json, os, struct, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_model as SM      # noqa: E402
import sc4_model as M4      # noqa: E402

CK = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_{arm}_s0/last.pt"
OUT = "E:/SiliconLLM_Artifacts/sparse_capacity/f5"
MAGIC = 0x4d354353


def pack(q):
    """(rows, n) integer-valued in {-1, 0, 1} -> (rows, n/4) uint8, code q + 1, element 4b + p in bits 2p of byte b."""
    c = (q + 1).to(torch.uint8).reshape(q.shape[0], -1, 4)
    return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()


def wq_rows(w, dev):
    """sc2_model.w_q on the GPU, per row of the last dim: (q, scale) on the CPU."""
    q, s = SM.w_q(w.to(dev).float())
    return q.cpu(), s.reshape(-1).cpu()


def export(arm, out, dev):
    ck = torch.load(CK.format(arm=arm), map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]; host = ck["host"]
    L = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    swa = next(int(k.split(".")[1]) for k in sd if k.endswith("mix.qkv.weight"))
    l0 = 0 if swa != 0 else 1
    V, D = sd["emb.weight"].shape; Dn, N = sd[f"blocks.{l0}.mix.A_log"].shape
    xr = sd[f"blocks.{l0}.mix.x_proj.Vl.weight"].shape[0]; dtr = sd[f"blocks.{l0}.mix.dt_proj.weight"].shape[1]
    conv = sd[f"blocks.{l0}.mix.conv1d.weight"].shape[2]
    n1, n2 = sd["blocks.0.mlp.router.K1"].shape[0], sd["blocks.0.mlp.router.K2"].shape[0]; dk = sd["blocks.0.mlp.router.q.weight"].shape[0]
    E = n1 * n2; h = SM.H_EXP; k = SM.ACTIVE // h; H = SM.S0["H"]; win = 128
    hdr = [MAGIC, 1, V, D, N, H, L, swa, dtr, xr, Dn, conv, win, E, n1, n2, dk, h, k] + [0] * 13
    f = open(out + ".tmp", "wb"); f.write(struct.pack("<32i", *hdr)); hsh = hashlib.sha256(); hsh.update(struct.pack("<32i", *hdr))
    def w(t, dtype=np.float32):
        b = np.ascontiguousarray(t.detach().cpu().numpy().astype(dtype)).tobytes(); f.write(b); hsh.update(b)
    w(sd["emb.weight"]); diff = 0; rows = 0
    for l in range(L):
        p = f"blocks.{l}."
        w(sd[p + "norm.w"])
        if l == swa:
            w(sd[p + "mix.qkv.weight"]); w(sd[p + "mix.o.weight"])
        else:
            m = p + "mix."
            w(sd[m + "in_proj.weight"]); w(sd[m + "conv1d.weight"].reshape(Dn, conv)); w(sd[m + "conv1d.bias"])
            w(sd[m + "x_proj.Vl.weight"]); w(sd[m + "x_proj.Ul.weight"]); w(sd[m + "dt_proj.weight"]); w(sd[m + "dt_proj.bias"])
            w(-torch.exp(sd[m + "A_log"].float())); w(sd[m + "Dskip"]); w(sd[m + "out_proj.weight"])
        w(sd[p + "norm2.w"])
        r = p + "mlp.router."
        w(sd[r + "q.weight"]); w(sd[r + "K1"]); w(sd[r + "K2"]); w(sd[r + "b1"]); w(sd[r + "b2"])
        masters = host[l]["p"] if host else {n: sd[p + "mlp." + n] for n in ("Wg", "Wu", "Wd")}
        for n in ("Wg", "Wu", "Wd"):
            mw = masters[n]; q, s = wq_rows(mw, dev)
            q2 = q.reshape(-1, q.shape[-1])
            w(pack(q2), np.uint8); w(s)
            if host:                                                          # the codes the run trained with: the kernel's pack
                import sc4_adamw as KA
                codes = torch.empty(*mw.shape[:-1], mw.shape[-1] // 4, dtype=torch.uint8); sc = torch.empty(*mw.shape[:-1], 1)
                KA.pack(mw.contiguous(), codes, sc, 6)
                diff += int((codes.reshape(q2.shape[0], -1) != pack(q2)).sum()); rows += q2.shape[0]
        print(f"layer {l} done", flush=True)
    w(sd["norm_f.w"]); w(sd["head.weight"]); f.close(); os.replace(out + ".tmp", out)
    meta = dict(arm=arm, ckpt=CK.format(arm=arm), step=ck["step"], cfg_key=ck["cfg_key"], file=out, bytes=os.path.getsize(out),
                sha256=hsh.hexdigest(), V=V, D=D, L=L, swa=swa, E=E, n1=n1, n2=n2, dk=dk, h=h, k=k,
                kernel_vs_wq_code_bytes_differing=diff if host else None)
    json.dump(meta, open(out + ".json", "w"), indent=1); print("EXPORT", json.dumps(meta))
    return meta


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--out", default="")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    export(a.arm, a.out or os.path.join(OUT, f"{a.arm}.sc5"), torch.device("cuda"))


if __name__ == "__main__":
    main()
