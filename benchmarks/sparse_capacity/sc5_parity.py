#!/usr/bin/env python3
# Sparse Capacity, phase 5 (D-M): the PyTorch reference of a phase-4 checkpoint and the parity of the engine's logits.
# Protocol: docs/research/SPARSE_CAPACITY/F5_ENGINE_PROTOCOL.md.
#
# Reference: the phase-4 model (sc4_model.build) from the checkpoint, in fp32 on the GPU (no autocast, no TF32): the core
# and the router from the state dict, the bank from w_q of the fp32 masters (as the export). It reads the checkpoint,
# not the engine's file, so a layout error in the export shows as a parity failure.
# Null twin: the same reference with every nn.Linear summed in two halves of its input (a legitimate fp32 reordering):
# how far two correct fp32 implementations drift on this model. The gate compares the engine with the reference against
# this drift (protocol section 3).
#
#   python benchmarks/sparse_capacity/sc5_parity.py --dump --arm e8k [--null]     reference logits -> E:/.../f5/
#   python benchmarks/sparse_capacity/sc5_parity.py --compare --arm e8k           engine, null and planted against the reference
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_model as SM      # noqa: E402
import sc2_train as T       # noqa: E402
import sc4_model as M4      # noqa: E402

CK = "E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_{arm}_s0/last.pt"
F5 = "E:/SiliconLLM_Artifacts/sparse_capacity/f5"
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
SEQ, NWIN = 512, 128                                                        # 65,536 validation positions
TOL = dict(mult=3.0, top1_floor=0.001, bpb_floor=2e-5)                     # protocol section 3 (floors set on e2k, the development arm)


class QSource:
    """The bank of one layer as w_q of its fp32 masters: int8 q and fp32 scales kept on the GPU, q made fp32 per call."""
    def __init__(s, masters, dev):
        s.q, s.s = {}, {}
        for n in ("Wg", "Wu", "Wd"):
            q, sc = SM.w_q(masters[n].to(dev).float())
            s.q[n] = q.to(torch.int8); s.s[n] = sc
            del q

    def get(s):
        return tuple(t for n in ("Wg", "Wu", "Wd") for t in (s.q[n].float(), s.s[n]))


def build(arm, dev):
    ck = torch.load(CK.format(arm=arm), map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]; L = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
    V = sd["emb.weight"].shape[0]; E = sd["blocks.0.mlp.router.K1"].shape[0] * sd["blocks.0.mlp.router.K2"].shape[0]
    srcs = []
    def factory(li, E_):
        masters = ck["host"][li]["p"] if ck["host"] else {n: sd[f"blocks.{li}.mlp.{n}"] for n in ("Wg", "Wu", "Wd")}
        src = QSource(masters, dev); srcs.append(src); return src
    torch.manual_seed(0)
    m = M4.build(V, E, factory, 0)
    core = {k: v for k, v in sd.items() if not k.split(".")[-1] in ("Wg", "Wu", "Wd")}
    missing, unexpected = m.load_state_dict(core, strict=False)
    assert not unexpected and all(k.split(".")[-1] in ("Wg", "Wu", "Wd") for k in missing), (missing, unexpected)
    return m.to(dev).eval(), V


def val_ids():
    meta = json.load(open(os.path.join(DATA, "meta_m0.json"))); ntr = int(meta["n_train_tok"])
    ids = np.memmap(os.path.join(DATA, "ts_m0.u16"), dtype=np.uint16, mode="r")
    return ntr, np.asarray(ids[ntr:ntr + NWIN * SEQ + 1], dtype=np.int64)


def ksplit_linear(orig):
    def lin(x, w, b=None):
        h = w.shape[1] // 2
        y = orig(x[..., :h], w[:, :h]) + orig(x[..., h:], w[:, h:])
        return y + b if b is not None else y
    return lin


def dump(arm, null, dev):
    m, V = build(arm, dev); ntr, ids = val_ids()
    out = os.path.join(F5, f"{arm}_{'null' if null else 'ref'}.f32")
    orig = F.linear
    if null:
        F.linear = ksplit_linear(orig)
    t0 = time.time(); f = open(out, "wb")
    with torch.no_grad():
        for a in range(0, NWIN, 8):
            x = torch.from_numpy(np.stack([ids[w * SEQ:(w + 1) * SEQ] for w in range(a, min(a + 8, NWIN))])).to(dev)
            lg, _ = m(x)
            f.write(lg.float().cpu().numpy().astype(np.float32).tobytes())
    f.close(); F.linear = orig
    print(f"DUMP {out} ({time.time() - t0:.0f} s); val offset {ntr}")


def read(path, V):
    return np.fromfile(path, dtype=np.float32).reshape(-1, V)


def stats(lg, ref, tgt, el):
    t = torch.from_numpy(lg); r = torch.from_numpy(ref); y = torch.from_numpy(tgt)
    ce = F.cross_entropy(t, y, reduction="sum").item(); ce_r = F.cross_entropy(r, y, reduction="sum").item()
    nb = float(el[tgt].sum())
    return dict(top1_disagree=float((t.argmax(-1) != r.argmax(-1)).float().mean()), bpb=ce / math.log(2) / nb,
                bpb_ref=ce_r / math.log(2) / nb, dbpb=abs(ce - ce_r) / math.log(2) / nb,
                top1_acc=float((t.argmax(-1) == y).float().mean()), top1_acc_ref=float((r.argmax(-1) == y).float().mean()),
                max_abs=float((t - r).abs().max()), mean_abs=float((t - r).abs().mean()))


def compare(arm):
    bpe = T.Bpe.load(os.path.join(DATA, "bpe2048_ts.bin")); el = np.array(bpe.exp_len + [1] * max(0, 2048 - len(bpe.exp_len)), dtype=np.float64)
    ntr, ids = val_ids(); V = 2048
    tgt = np.concatenate([ids[w * SEQ + 1:(w + 1) * SEQ + 1] for w in range(NWIN)])
    ref = read(os.path.join(F5, f"{arm}_ref.f32"), V)
    res = dict(arm=arm, n=len(tgt), tol=TOL)
    for kind in ("null", "engine", "engine_t6", "plant_a2"):
        p = os.path.join(F5, f"{arm}_{kind}.f32")
        if os.path.exists(p):
            res[kind] = stats(read(p, V)[:len(tgt)], ref, tgt, el)
    if "null" in res and "engine" in res:
        nz = res["null"]
        lim_t = max(TOL["mult"] * nz["top1_disagree"], TOL["top1_floor"]); lim_b = max(TOL["mult"] * nz["dbpb"], TOL["bpb_floor"])
        res["limits"] = dict(top1_disagree=lim_t, dbpb=lim_b)
        def ok(r): return r["top1_disagree"] <= lim_t and r["dbpb"] <= lim_b
        res["engine_pass"] = ok(res["engine"])
        if "plant_a2" in res:
            res["plant_fails"] = not ok(res["plant_a2"])
        if "engine_t6" in res:
            a = read(os.path.join(F5, f"{arm}_engine.f32"), V); b = read(os.path.join(F5, f"{arm}_engine_t6.f32"), V)
            res["threads_bitwise"] = bool(np.array_equal(a, b))
        g = res["engine_pass"] and res.get("plant_fails", False) and res.get("threads_bitwise", False)
        res["verdict"] = ("PARITY PASS" if g else "PARITY FAIL") if res.get("plant_fails", False) else "VOID (the planted control passes: the gate is blind)"
    json.dump(res, open(os.path.join(HERE, "..", "..", "results", "sparse_capacity", f"f5_parity_{arm}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dump", action="store_true"); g.add_argument("--compare", action="store_true")
    ap.add_argument("--arm", required=True); ap.add_argument("--null", action="store_true")
    a = ap.parse_args(); os.makedirs(F5, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if a.dump:
        dump(a.arm, a.null, torch.device("cuda"))
    else:
        compare(a.arm)


if __name__ == "__main__":
    main()
