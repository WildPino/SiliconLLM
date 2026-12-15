"""S3G's training: the organs' IQ2_KS codes trained end to end with the scales (codes), against the scales alone (m2v), both on sx3+V.

The arms are S2N's e2e_rowx run again (s2n_core's step and loss; s2n_train's teacher, data, split, packing, order, forms, held-out sets,
Adafactor for the scales with exp(tau + theta) and ROWX_LR by a cosine to 0, 1.5 M positions) with one change each:
    m2v    the fused QKV's V rows (2560-3071) of every layer hold P0's values, as sxa_v's file holds them (read from it); every row multiplier trains.
    m2v2   m2v with the second data order (seed + 1, as e2e_row2): the data-order spread on the control.
    codes  m2v, and every other organ weight (attention's Q, K and output, layer 0's dense FFN, the shared expert) is a latent fp32 weight read
           through the nearest of its block's four IQ2_KS levels (s3g_codes.py grid), the gradient passed straight through (STE, Bengio et al. 2013;
           EfficientQAT's Block-AP, Chen et al. 2024, for the codes; here end to end, as PV-Tuning's STE row, Malinovskii et al. 2024).  The levels
           never change, so every block of 32 keeps at most four values and the file stays IQ2_KS's; the row multipliers train as in m2v.
           Latents start at the original BF16 weights, or on ik's level where that is not the nearest (0.09-0.14%, s3g_grid.json), so the codes
           at step 0 are sx3's; they train by Adafactor at LC (picked),
           by a cosine to 0, in their own group: a step moves a latent by about LC x the tensor's RMS.
    pick   m2v and codes at each LC in LCS for PICK_POS positions; held-out 'pick' mean top-1 decides (KL beside); pick_minus_m2v_top1 > 0 is
           the gate for training codes (s3g_cell.py chain).
    plant  the instrument's positive (s3g's planted control), at the picked LC: in the shared expert's down projection of layers 5-14, 5% of
           weights (seeded) start PLANT_OFF of a level gap past the midpoint to a neighbouring level drawn at random up or down (a wrong code), and
           another 5% start PLANT_OFF short of the same midpoint (decoys: right code, same distance).  Those tensors' latents and every row
           multiplier train, with the arm's cosine, for PLANT_POS positions.
           PASS if the share of planted weights back on their code is >= 2x, and >= 0.10 above, the share of decoys pushed off theirs.
export   the arm's file: ks_stk4 with organ values bf16(level[code]) (codes) or ks_stk4's own (m2v), V rows sxa_v's, every row times its multiplier
         (s2n_export's rule), experts' d times theirs; read back byte for byte, every block of 32 outside V checked for <= 4 values, and every
         organ value outside V checked against its block's level at its code times the row multiplier (IQ2_KS re-encoded with d' = d x mult,
         within two BF16 roundings, REENC_TOL).
export-check  the file read as it is (s2n_train.load, arm none) on held-out 'acts' must keep >= 0.8 of the training's top-1 gain.

Usage: python -I benchmarks/stage3/s3g_train.py --arm m2v|m2v2|codes --out DIR --json F [--lc LC]
       python -I benchmarks/stage3/s3g_train.py --pick --out DIR --json F
       python -I benchmarks/stage3/s3g_train.py --plant --lc LC --out DIR --json F
       python -I benchmarks/stage3/s3g_train.py --export --arm m2v|m2v2|codes --out DIR --gguf FILE --json F
       python -I benchmarks/stage3/s3g_train.py --export-check --gguf FILE --train-json F --json F
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "stage2"))
import s2n_core as C  # noqa: E402
import s2n_train as T  # noqa: E402
import s2n_export as E  # noqa: E402
import s3g_codes as G  # noqa: E402

SH = C.MINI
V0, V1 = 2560, 3072                      # the fused QKV's V rows: [Q 2048 | K 512 | V 512]
SXA_V = Path("E:/SiliconLLM_Artifacts/stage3/s3e/sxa_v.gguf")
SXA_V_SHA = "900e53c9d1a5f7e2c82528c55c4c6fc197abb43e796d658a95665095d0c46f21"      # s3e_export.json
GRID = G.D / "grid"
LCS = (1e-3, 3e-3, 1e-2)
REENC_TOL = 2.0 ** -7 + 2.0 ** -14      # bf16(bf16(level) x m) against level x m: two roundings of 2^-8 each, and their product
PICK_POS, PLANT_POS, PLANT_SHARE, PLANT_OFF = 150_000, 300_000, 0.05, 0.05
PLANT_LAYERS = range(5, 15)
PLANT_RATIO, PLANT_MARGIN = 2.0, 0.10
GPU_MAX_GB = None        # no stop: the peak reserved depends on the batch and the data order (23.3-30.4 GB seen on the 3060, 12 GB of it on the card, the rest the driver's shared memory, capped by the driver at half the RAM); it is logged at every checkpoint and kept in each result


class Latent:
    """One organ tensor's latent weights (fp32, GPU) and its block levels; rows [r0, r1) are latent, the rest come from the host tensor."""

    def __init__(self, name: str, dev, r0: int, r1: int):
        g = torch.load(GRID / f"{name}.pt", weights_only=True)
        self.levels = g["levels"][r0:r1].to(dev)
        self.ik = g["codes"][r0:r1].to(dev)
        w = g["orig"][r0:r1].float().to(dev)
        q = G.dequant(self.levels, self.ik)
        self.off_start = int((G.nearest(self.levels, w) != self.ik.long()).sum())     # ik's code is not the nearest level (~0.12%, s3g_grid.json)
        w = torch.where(G.nearest(self.levels, w) == self.ik.long(), w, q)            # those start on ik's level: at step 0 the codes are sx3's
        self.w = w.requires_grad_(True)
        self.r0, self.r1 = r0, r1
        self.frozen = (self.levels.abs().amax(-1) == 0)      # blocks of zeros: one level

    def codes(self) -> torch.Tensor:
        return G.nearest(self.levels, self.w.detach())

    def value(self) -> torch.Tensor:
        """Q(w) with the straight-through gradient: forward the level, backward the identity."""
        with torch.no_grad():
            q = G.dequant(self.levels, self.codes())
        return self.w + (q - self.w).detach() if torch.is_grad_enabled() else q


class CodeMat(C.Mat):
    """A row-scaled organ matrix whose rows [r0, r1) are read through a Latent."""

    def __init__(self, base: C.Mat, lat: Latent):
        self.__dict__.update(base.__dict__)
        self.lat = lat

    def apply(self, x, src, sl=None):
        q = self.lat.value()
        w = q.to(src.dtype) if (self.lat.r0, self.lat.r1) == (0, src.shape[0]) else torch.cat([src[:self.lat.r0], q.to(src.dtype), src[self.lat.r1:]])
        return super().apply(x, w, sl)


def v_rows() -> dict[int, torch.Tensor]:
    if G.sha256(SXA_V) != SXA_V_SHA:
        raise SystemExit("sxa_v.gguf differs from its pin")
    by = {t.name: t for t in T.gguf.GGUFReader(str(SXA_V)).tensors}
    return {i: T.bf16(by[f"blk.{i}.attn_qkv.weight"])[V0:V1].clone() for i in range(SH.layers)}


def load(dev, arm: str):
    """s2n_train.load as e2e_rowx (row multipliers, exp form) with V from sxa_v; codes: Latents on every organ but V."""
    layers, embed, head, out_norm, glob = T.load(dev, "e2e_rowx")
    vr = v_rows()
    lats = {}
    for L in layers:
        qkv = L.host["attn_qkv"].clone()
        qkv[V0:V1] = vr[L.i]
        L.host["attn_qkv"] = qkv.pin_memory()
        if arm not in ("codes", "plant"):
            continue
        for n in T.ORGANS:
            if n not in L.mats:
                continue
            if arm == "plant" and not (n == "ffn_down_shexp" and L.i in PLANT_LAYERS):
                continue
            r1 = V0 if n == "attn_qkv" else L.host[n].shape[0]
            lat = Latent(f"blk.{L.i}.{n}.weight", dev, 0, r1)
            lats[f"{L.i}.{n}"] = lat
            L.mats[n] = CodeMat(L.mats[n], lat)
    return layers, embed, head, out_norm, lats


def plant(lats: dict, seed: int) -> dict:
    """Moves PLANT_SHARE of each latent PLANT_OFF of a gap past the midpoint to a random neighbour (wrong code) and as many PLANT_OFF short of it
    (decoys).  Returns their masks."""
    marks = {}
    g = torch.Generator(device="cpu").manual_seed(seed)
    for k, lat in lats.items():
        r, i = lat.w.shape
        c = lat.ik.long()
        live = ~lat.frozen.repeat_interleave(32, 1)
        u = torch.rand(r, i, generator=g).to(lat.w.device)
        wrong = (u < PLANT_SHARE) & live
        decoy = (u >= PLANT_SHARE) & (u < 2 * PLANT_SHARE) & live
        up = torch.rand(r, i, generator=g).to(lat.w.device) < 0.5                  # the neighbour's side drawn at random, then kept inside 0..3
        nb = torch.where(c == 3, c - 1, torch.where(c == 0, c + 1, torch.where(up, c + 1, c - 1)))
        lv = lat.levels.view(r, i // 32, 1, 4).expand(r, i // 32, 32, 4).reshape(r, i, 4)
        here, there = lv.gather(-1, c[..., None])[..., 0], lv.gather(-1, nb[..., None])[..., 0]
        mid, gap = (here + there) / 2, there - here
        with torch.no_grad():
            lat.w[wrong] = (mid + PLANT_OFF * gap)[wrong]
            lat.w[decoy] = (mid - PLANT_OFF * gap)[decoy]
        marks[k] = (wrong, decoy)
    return marks


def train(arm: str, lc: float, positions: int, out_dir: Path, dev, log=print) -> dict:
    layers, embed, head, out_norm, lats = load(dev, arm)
    model = (layers, embed, head, out_norm)
    scales = [q for L in layers for q in L.params()]
    groups = [{"params": scales, "lr": T.ROWX_LR, "eps": (None, 1.0), "base": T.ROWX_LR}]
    if lats:
        groups.append({"params": [l.w for l in lats.values()], "lr": lc, "base": lc})
    marks = plant(lats, T.SEED) if arm == "plant" else None
    opt = torch.optim.Adafactor(groups, lr=T.ROWX_LR)
    docs = T.teacher_docs()
    tr, ho_pick, ho_acts = T.split(docs)
    order = list(range(len(tr)))
    random.Random(T.SEED + (1 if arm == "m2v2" else 0)).shuffle(order)       # e2e_rowx's data order; m2v2 the second (as e2e_row2)
    ordered = [tr[i] for i in order]
    seqs = C.pack_docs(ordered, T.SEQ)
    total_steps = -(-len(seqs) // T.SEQS_PER_STEP)       # the cosine runs over the whole 1.5 M, also for the pick's 150 k

    def lr_at(base: float, step: int) -> float:
        return base * 0.5 * (1 + math.cos(math.pi * step / total_steps))
    ck = out_dir / "state.pt"
    params = [q for g in groups for q in g["params"]]
    st = {"cursor": 0, "step": 0, "seen": 0, "curve": [], "before": None, "seconds": 0.0}
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        for q, v in zip(params, s["params"]):
            q.data.copy_(v)
        opt.load_state_dict(s["opt"])
        st = s["st"]
    if st["before"] is None and arm != "plant":
        st["before"] = {"pick": T.evaluate(model, ho_pick, dev), "acts": T.evaluate(model, ho_acts, dev)}
        log("held-out before", json.dumps(st["before"]))
    torch.cuda.synchronize(); torch.cuda.empty_cache()             # the evaluation's cached blocks are not the step's
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time() - st["seconds"]
    while st["cursor"] < len(seqs) and st["seen"] < positions:
        group = seqs[st["cursor"]:st["cursor"] + T.SEQS_PER_STEP]
        built = [T.sequence(ordered, g[0], dev) for g in group]
        total = sum(b[4] for b in built)
        acc_kl, acc_agree = 0.0, 0
        for j, (tok, seg, ids, lp, nv) in enumerate(built):
            form = T.FORMS[T.TRAIN_FORMS[(st["cursor"] + j) % 2]]
            r = C.step(layers, embed, head, out_norm, tok, ids, lp, SH, form, dev, train=True, weight=nv / total, seg=seg)
            acc_kl, acc_agree = acc_kl + r["kl"], acc_agree + r["agree"]
        for g in opt.param_groups:
            g["lr"] = lr_at(g["base"], st["step"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        st["cursor"] += len(group)
        st["seen"] += total
        st["step"] += 1
        st["curve"].append({"step": st["step"], "seen": st["seen"], "kl": acc_kl / total, "top1": acc_agree / total})
        peak = torch.cuda.max_memory_reserved() / 2 ** 30
        if GPU_MAX_GB is not None and peak > GPU_MAX_GB:
            raise SystemExit(f"GPU peak reserved {peak:.2f} GB over {GPU_MAX_GB} at step {st['step']}")
        if positions > PICK_POS and arm != "plant" and st.get("mid") is None and st["seen"] >= PICK_POS:     # where the pick reads
            st["mid"] = {"step": st["step"], "seen": st["seen"], "pick": T.evaluate(model, ho_pick, dev), "acts": T.evaluate(model, ho_acts, dev)}
            log("held-out at the pick's length", json.dumps(st["mid"]))
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        if st["step"] % 25 == 0:
            st["seconds"] = time.time() - t0
            torch.save({"params": [q.detach() for q in params], "opt": opt.state_dict(), "st": st}, ck)
            log(f"step {st['step']} seen {st['seen']} kl {st['curve'][-1]['kl']:.4f} top1 {st['curve'][-1]['top1']:.4f} {st['seconds']:.0f} s "
                f"peak {peak:.2f} GB")
    st["seconds"] = time.time() - t0
    torch.save({"params": [q.detach() for q in params], "opt": opt.state_dict(), "st": st}, ck)
    res = {"arm": arm, "lc": lc, "positions": st["seen"], "steps": st["step"], "seconds": st["seconds"], "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30,
           "before": st["before"], "mid": st.get("mid"), "curve": st["curve"]}
    if lats:
        flips = {}
        for k, lat in lats.items():
            c = lat.codes()
            flips[k] = {"changed": int((c != lat.ik.long()).sum()), "n": c.numel()}
        res["codes_changed_share"] = sum(v["changed"] for v in flips.values()) / sum(v["n"] for v in flips.values())
        res["codes_changed"] = flips
        torch.save({k: lat.codes().to(torch.uint8).cpu() for k, lat in lats.items()}, out_dir / "codes.pt")
    if arm == "plant":
        back = sum(int((lats[k].codes() == lats[k].ik.long())[w].sum()) for k, (w, d) in marks.items())
        nw = sum(int(w.sum()) for w, d in marks.values())
        off = sum(int((lats[k].codes() != lats[k].ik.long())[d].sum()) for k, (w, d) in marks.items())
        nd = sum(int(d.sum()) for w, d in marks.values())
        res["plant"] = {"planted": nw, "back": back / nw, "decoys": nd, "decoys_off": off / nd}
        res["plant"]["pass"] = res["plant"]["back"] >= PLANT_RATIO * res["plant"]["decoys_off"] and res["plant"]["back"] - res["plant"]["decoys_off"] >= PLANT_MARGIN
        return res
    res["after"] = {"pick": T.evaluate(model, ho_pick, dev), "acts": T.evaluate(model, ho_acts, dev)}
    log("held-out after", json.dumps(res["after"]))
    sc = {f"{L.i}.{n}": m.p.detach().cpu() for L in layers for n, m in L.mats.items() if m.kind == "row"}
    torch.save(sc, out_dir / "scales.pt")
    v = torch.cat([x.reshape(-1).float() for x in sc.values()])
    res["multipliers"] = {"n": v.numel(), "mean": float(v.mean()), "abs_dev_mean": float((v - 1).abs().mean()), "min": float(v.min()), "max": float(v.max())}
    return res


# ---------------------------------------------------------------- export

def organ_values(arm: str, out_dir: Path) -> dict[str, np.ndarray]:
    """Per organ tensor, the BF16 bits before the multipliers: ks_stk4's (m2v) or bf16(level[trained code]) (codes); V rows from sxa_v."""
    stk = {t.name: t for t in T.gguf.GGUFReader(str(T.KS)).tensors}
    vr = v_rows()
    cd = torch.load(out_dir / "codes.pt", weights_only=True) if arm == "codes" else {}
    out = {}
    for n in G.organ_names():
        i, kind = int(n.split(".")[1]), n.split(".")[2]
        w = T.bf16(stk[n]).clone()
        key = f"{i}.{kind}"
        if key in cd:
            g = torch.load(GRID / f"{n}.pt", weights_only=True)
            r1 = cd[key].shape[0]
            w[:r1] = G.dequant(g["levels"][:r1], cd[key]).to(torch.bfloat16)
        if kind == "attn_qkv":
            w[V0:V1] = vr[i]
        out[n] = w.view(torch.int16).numpy().view(np.uint16).reshape(-1)
    return out


def expected(t, src_bytes: np.ndarray, organ: dict, sc: dict) -> np.ndarray:
    n = t.name.split(".")[2]
    i = int(t.name.split(".")[1])
    s = sc[f"{i}.{n}"].float().numpy()
    if n in T.ORGANS:
        return E.patched(t, s, organ[t.name].view(np.uint8))
    return E.patched(t, s, src_bytes)


def export(arm: str, out_dir: Path, gguf_out: Path) -> dict:
    sc = torch.load(out_dir / "scales.pt", weights_only=True)
    organ = organ_values(arm, out_dir)
    tmp = gguf_out.with_suffix(".tmp")
    shutil.copyfile(T.KS, tmp)
    rd = T.gguf.GGUFReader(str(T.KS))
    mm = np.memmap(tmp, mode="r+")
    targets = [t for t in rd.tensors if len(t.name.split(".")) > 2 and t.name.split(".")[2] in T.ORGANS + T.EXPERTS]
    for t in targets:
        o = int(t.data_offset)
        mm[o:o + int(t.n_bytes)] = expected(t, np.asarray(t.data).view(np.uint8).reshape(-1), organ, sc)
    mm.flush()
    del mm
    shutil.move(str(tmp), gguf_out)
    # read back: patched tensors against the expected bytes, the rest and the header against ks_stk4
    src, dst = np.memmap(T.KS, mode="r"), np.memmap(gguf_out, mode="r")
    bad, mask = [], np.ones(src.shape[0], dtype=bool)
    grid_bad, reenc_worst, reenc_zero_bad = 0, 0.0, 0
    cd = torch.load(out_dir / "codes.pt", weights_only=True) if arm == "codes" else {}
    for t in targets:
        o, nb = int(t.data_offset), int(t.n_bytes)
        mask[o:o + nb] = False
        want = expected(t, np.asarray(t.data).view(np.uint8).reshape(-1), organ, sc)
        if not np.array_equal(np.asarray(dst[o:o + nb]), want):
            bad.append(t.name)
        if t.name.split(".")[2] in T.ORGANS:
            r, c = int(t.shape[1]), int(t.shape[0])
            v = np.asarray(dst[o:o + nb]).view(np.uint16).reshape(r, c)
            if t.name.split(".")[2] == "attn_qkv":
                v = v[:V0]
            b = np.sort(v.reshape(-1, 32), axis=1)
            grid_bad += int(((b[:, 1:] != b[:, :-1]).sum(1) + 1 > 4).sum())
            # re-encoding: every value (V rows aside) must be its block's IQ2_KS level at its code times the row multiplier, i.e. IQ2_KS with
            # d' = d x multiplier (whose fp16 rounding adds 2^-11 more on flash), within two BF16 roundings (REENC_TOL)
            g = torch.load(GRID / f"{t.name}.pt", weights_only=True)
            key = f"{t.name.split('.')[1]}.{t.name.split('.')[2]}"
            nr = v.shape[0]
            cds = cd[key][:nr] if key in cd else g["codes"][:nr]
            lv = G.dequant(g["levels"][:nr], cds).numpy()
            m = sc[key].float().numpy()
            m = m.reshape(-1, 1)[:nr] if np.ndim(m) else m
            want_v = lv * m
            got = E.from_bf16(v)
            rel = float(np.max(np.abs(got - want_v) / np.maximum(np.abs(want_v), 1e-30) * (np.abs(want_v) > 0)))
            reenc_worst = max(reenc_worst, rel)
            reenc_zero_bad += int(((want_v == 0) & (got != 0)).sum())
    rest = bool(np.array_equal(np.asarray(src[mask]), np.asarray(dst[mask])))
    rec = {"arm": arm, "out": str(gguf_out), "patched": len(targets), "bad": bad, "rest_equal": rest, "blocks_over_4_values": grid_bad,
           "reencode_worst_rel": reenc_worst, "reencode_zero_bad": reenc_zero_bad}
    rec["ok"] = not bad and rest and grid_bad == 0 and reenc_worst <= REENC_TOL and reenc_zero_bad == 0
    rec["out_sha256"] = G.sha256(gguf_out)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("m2v", "m2v2", "codes"))
    ap.add_argument("--lc", type=float)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--plant", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--export-check", action="store_true")
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--train-json", type=Path)
    a = ap.parse_args()
    if a.export:
        res = export(a.arm, a.out, a.gguf)
        a.json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(res), flush=True)
        return 0 if res["ok"] else 1
    dev = torch.device("cuda")
    cfg = {"ks": str(T.KS), "teacher": str(T.TEACH), "sxa_v": str(SXA_V), "grid": str(GRID), "seq": T.SEQ, "seqs_per_step": T.SEQS_PER_STEP,
           "rowx_lr": T.ROWX_LR, "lcs": LCS, "seed": T.SEED, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "argv": sys.argv[1:]}
    print("CONFIG", json.dumps(cfg), flush=True)
    log = lambda *x: print(*x, flush=True)          # noqa: E731
    if a.export_check:
        res = T.export_check(a.gguf, a.train_json, dev)
    elif a.pick:
        res = {"lcs": {}}
        d = a.out / "pick_m2v"
        d.mkdir(parents=True, exist_ok=True)
        r = train("m2v", 0.0, PICK_POS, d, dev, log)                  # the baseline: the scales alone at the pick's length
        res["m2v"] = {"after": r["after"]["pick"], "before": r["before"]["pick"], "seconds": r["seconds"], "steps": r["steps"]}
        for lc in LCS:
            d = a.out / f"pick_{lc:g}"
            d.mkdir(parents=True, exist_ok=True)
            r = train("codes", lc, PICK_POS, d, dev, log)
            res["lcs"][f"{lc:g}"] = {"after": r["after"]["pick"], "before": r["before"]["pick"], "seconds": r["seconds"], "steps": r["steps"],
                                     "codes_changed_share": r["codes_changed_share"], "gpu_peak_reserved_gb": r["gpu_peak_reserved_gb"]}
            a.json.write_text(json.dumps({"config": cfg, **res}, indent=1) + "\n", encoding="utf-8")
        res["pick"] = max(res["lcs"], key=lambda k: res["lcs"][k]["after"]["mean_top1"])
        res["pick_minus_m2v_top1"] = res["lcs"][res["pick"]]["after"]["mean_top1"] - res["m2v"]["after"]["mean_top1"]     # reported, not a gate
    elif a.plant:
        a.out.mkdir(parents=True, exist_ok=True)
        if a.lc is None:
            raise SystemExit("the plant runs at the pick's LC: --lc")
        res = train("plant", a.lc, PLANT_POS, a.out, dev, log)
    else:
        a.out.mkdir(parents=True, exist_ok=True)
        if a.arm == "codes" and a.lc is None:
            raise SystemExit("codes needs --lc (the pick's)")
        res = train(a.arm, a.lc or 0.0, T.TRAIN_POS, a.out, dev, log)
        res["acts"] = res["after"]["acts"]["mean_top1"] - res["before"]["acts"]["mean_top1"] >= T.ACTS_MARGIN
    a.json.write_text(json.dumps({"config": cfg, **res}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("curve", "codes_changed")})[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
