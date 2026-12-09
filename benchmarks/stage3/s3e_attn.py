"""Stage 3, S3E: attention's cheap forms on sx3, Ling-mini, CPU only.  Does a stored form of part of attention buy back recall, and at what ms?

Every arm is sx3 (e2e_rowx's file, organs IQ2_KS and bal experts with e2e_rowx's scales, top slot in layers 1-19 read from S3A's IQ3_KS copy)
with part of attention replaced by P0's values (the stored Q4_K_M file: fused QKV at Q6_K, output at Q4_K), dequantized and held in BF16:
    sxa_v    the V rows of every layer's fused QKV (rows 2560-3071 of 3072)
    sxa_kv   the K and V rows of every layer (rows 2048-3071)
    sxa_l3   all of attention (QKV and output) in 3 of mini's 20 layers: in the upper layers 10-18 (where attribute extraction runs, Geva et
             al. 2023), the 3 whose attention is furthest from P0 in e2e_rowx's file (relative squared error, QKV and output together)
    sxa_all  all of attention in every layer: the control, an upper bound for what attention's stored values hold
Panels and slot exactly as sx3 (s2n_exact.py's command, the slot read from the copy): generation at k = 4 (mass 16, decode only), scoring at k = 8.

export   writes each arm's file from e2e_rowx.gguf and reads every tensor back: patched rows against bf16(dequant(P0)), every other row and tensor
         against e2e_rowx's bytes.  Layout check: each patched block's cosine with e2e_rowx's own rows must be >= 0.8 (another slice gives ~0).
verdict  numbers and labels, chosen by nothing else (paired bootstrap, stage 1's seed and draws):
    per arm, arm - sx3 on recall (mean of nq and tqa): BUYS RECALL (lower > 0) / COSTS RECALL (upper < 0) / NOT SHOWN; all panels beside;
    stage 1's label and chat gate; flash's ms at the measured organ rate and on the desk, and the margin left under the 40.49 line;
    the thesis count: the arm's point plus the codes' desk at its top, against the point stage 1's label needs at the arm's own CI width.
    VOID if an export does not read back, a pin differs, a panel is not COMPLETE, or a CONFIG or MIX line does not confirm model, slot and copy.
desk     flash's ms per arm from the byte map (bytes added over IQ2_KS, at 39.143 GB/s measured and at the desk's 32).

Usage: python -I benchmarks/stage3/s3e_attn.py export --json benchmarks/stage3/results/s3e_export.json
       python -I benchmarks/stage3/s3e_attn.py desk --json benchmarks/stage3/results/s3e_desk.json
       python -I benchmarks/stage3/s3e_attn.py verdict --json benchmarks/stage3/results/s3e_verdict.json
       python -I benchmarks/stage3/s3e_attn.py selftest
       python -I benchmarks/stage3/s3e_attn.py chain       (books the machine, exports, runs each arm's panels and scores, then the verdict)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S2 = HERE.parents[0] / "stage2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(S2))
import s2n_exact as X  # noqa: E402
import s2n_export as E  # noqa: E402
import s3c_chain as B  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

gguf = E.gguf
BASE, BASE_SHA = X.MODEL, X.MODEL_SHA
P0, P0_SHA = X.P0, X.P0_SHA
R = HERE / "results"
S3A = json.loads((R / "s3a_export.json").read_text(encoding="utf-8"))
COPY, COPY_SHA = Path(S3A["copy"]), S3A["copy_sha256"]
D = Path("E:/SiliconLLM_Artifacts/stage3/s3e")
RUN = R / "s3e_run.json"
LAYERS = 20
Q, KV = 2048, 512                     # mini: 16 heads x 128, 4 KV heads x 128; fused QKV rows are [Q | K | V] (c50_engine.c)
UPPER = range(10, 19)                 # Geva et al.: attribute extraction in the upper layers, GPT-2's 24-45 of 48 -> mini's 10-18
N_FEW = 3                             # 3 of 20 layers (15%) against flash's 4 of 32 (12.5%): the nearest share from above
COS_MIN = 0.8
ARMS = ("sxa_v", "sxa_kv", "sxa_l3", "sxa_all")
NAMES = ("ref", "top4dm16", "e2e_rowx", "sx19", "sx3") + ARMS
TAG = "S3E"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3E: forme economiche dell'attenzione su mini (pannelli, s3e_attn.py) | no | 6 thread | ~30 GB | no | {start} "
       "| ~16-24 h | qualita, non tempi; log C:/SiliconLLM_fast/s3e.out.log |")

# Flash (byte map w0_byte_map.json): 32 layers, d 4096, 4 KV heads x 128; QKV Q6_K on 16 layers and Q4_K on 16, output Q4_K.
F_L, F_D, F_KV = 32, 4096, 512
B_Q6, B_Q4, B_KS = 210 / 256, 144 / 256, 70 / 256      # bytes per weight; IQ2_KS also carries 2 bytes per row
RATE_MEAS, RATE_DESK = 39.143, 32.0                     # O1's measured GB/s (s3d_bw_verdict.json); the stage's desk rate
LINE, T1_TODAY, T1_S3D = 40.49, 37.139, 37.767          # s3d_bw_verdict.json, s3d_verdict.json
FEW_FLASH = (5, 4)                                      # sxa_l3 on flash: the same share (5 of 32), and the 4 of 32 asked for
CODES_TOP = 2.5 / 3                                     # the codes' desk at its top: +2.5 recall points, recall is 2 of 6 panels
BUDGET = 5.0


def few_layers(errs: dict) -> list[int]:
    return sorted(sorted(UPPER, key=lambda i: -errs[i])[:N_FEW])


def plan(arm: str, few: list[int]) -> dict:
    """{tensor name: (row start, row end) or None for the whole tensor}."""
    out = {}
    for i in range(LAYERS):
        if arm == "sxa_v":
            out[f"blk.{i}.attn_qkv.weight"] = (Q + KV, Q + 2 * KV)
        elif arm == "sxa_kv":
            out[f"blk.{i}.attn_qkv.weight"] = (Q, Q + 2 * KV)
        elif arm == "sxa_all" or (arm == "sxa_l3" and i in few):
            out[f"blk.{i}.attn_qkv.weight"] = None
            out[f"blk.{i}.attn_output.weight"] = None
    return out


def rows_of(t, values: np.ndarray) -> np.ndarray:
    return values.reshape(int(t.shape[1]), int(t.shape[0]))


def base_values(t) -> np.ndarray:
    return rows_of(t, E.from_bf16(np.asarray(t.data).reshape(-1).view(np.uint16)))


def p0_values(t) -> np.ndarray:
    return rows_of(t, dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1))


def attention_errors() -> dict:
    b = {t.name: t for t in gguf.GGUFReader(str(BASE)).tensors}
    p = {t.name: t for t in gguf.GGUFReader(str(P0)).tensors}
    out = {}
    for i in range(LAYERS):
        num = den = 0.0
        for n in (f"blk.{i}.attn_qkv.weight", f"blk.{i}.attn_output.weight"):
            x, y = base_values(b[n]), p0_values(p[n])
            num += float(((x - y) ** 2).sum())
            den += float((y * y).sum())
        out[i] = num / den
    return out


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def export(arm: str, few: list[int], out: Path, plant: str | None = None) -> dict:
    """plant='slice': sxa_v's V block filled with P0's K rows; plant='shuffle': one patched block's rows permuted."""
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BASE, out)
    rd, pr = gguf.GGUFReader(str(BASE)), gguf.GGUFReader(str(P0))
    P = {t.name: t for t in pr.tensors}
    pl = plan(arm, few)
    mm = np.memmap(out, mode="r+")
    for t in rd.tensors:
        if t.name not in pl:
            continue
        if t.tensor_type.name != "BF16":
            raise SystemExit(f"{t.name}: {t.tensor_type.name}, expected BF16")
        w = base_values(t).copy()
        s = pl[t.name] or (0, w.shape[0])
        src = p0_values(P[t.name])
        if plant == "slice" and t.name == "blk.7.attn_qkv.weight":
            w[s[0]:s[1]] = src[Q:Q + KV]
        else:
            w[s[0]:s[1]] = src[s[0]:s[1]]
        if plant == "shuffle" and t.name == "blk.7.attn_qkv.weight":
            w[s[0]:s[1]] = w[s[0]:s[1]][np.random.default_rng(0).permutation(s[1] - s[0])]
        o = int(t.data_offset)
        mm[o:o + int(t.n_bytes)] = E.to_bf16(w.reshape(-1)).view(np.uint8)
    mm.flush()
    del mm
    return verify(arm, few, out)


def verify(arm: str, few: list[int], out: Path) -> dict:
    rd, pr = gguf.GGUFReader(str(BASE)), gguf.GGUFReader(str(P0))
    P = {t.name: t for t in pr.tensors}
    pl = plan(arm, few)
    src, dst = np.memmap(BASE, mode="r"), np.memmap(out, mode="r")
    if src.shape != dst.shape:
        return {"ok": False, "bad": ["file size"]}
    first = min(int(t.data_offset) for t in rd.tensors)
    bad = [] if np.array_equal(src[:first], dst[:first]) else ["header"]
    cs, patched = {}, 0
    for t in rd.tensors:
        o, nb = int(t.data_offset), int(t.n_bytes)
        if t.name not in pl:
            if not np.array_equal(src[o:o + nb], dst[o:o + nb]):
                bad.append(t.name)
            continue
        patched += 1
        got = rows_of(t, E.from_bf16(np.asarray(dst[o:o + nb]).view(np.uint16)))
        ref = base_values(t)
        s = pl[t.name] or (0, ref.shape[0])
        want = E.from_bf16(E.to_bf16(p0_values(P[t.name])[s[0]:s[1]].reshape(-1))).reshape(s[1] - s[0], -1)
        cs[t.name] = cos(got[s[0]:s[1]], ref[s[0]:s[1]])
        keep = np.ones(ref.shape[0], bool)
        keep[s[0]:s[1]] = False
        if not np.array_equal(got[s[0]:s[1]], want) or not np.array_equal(got[keep], ref[keep]) or cs[t.name] < COS_MIN:
            bad.append(t.name)
    n_want = {"sxa_v": LAYERS, "sxa_kv": LAYERS, "sxa_l3": 2 * N_FEW, "sxa_all": 2 * LAYERS}[arm]
    return {"ok": not bad and patched == n_want, "bad": bad[:20], "patched": patched, "tensors": len(rd.tensors),
            "cos_min": min(cs.values()) if cs else None, "cos_mean": float(np.mean(list(cs.values()))) if cs else None}


def desk() -> dict:
    """Flash's ms per arm: the bytes the stored rows add over IQ2_KS, at the measured organ rate and at the desk's."""
    per_v = F_KV * F_D                                    # weights in one layer's V (or K) rows
    qkv, o = F_D * (F_D + 2 * F_KV), F_D * F_D
    ks = lambda w, rows: w * B_KS + 2 * rows             # noqa: E731
    v_stored = 16 * per_v * B_Q6 + 16 * per_v * B_Q4      # V rows sit in the fused QKV: Q6_K on 16 layers, Q4_K on 16
    v_add = v_stored - F_L * ks(per_v, F_KV)
    layer_add = (qkv * (B_Q6 + B_Q4) / 2 + o * B_Q4) - ks(qkv, F_D + 2 * F_KV) - ks(o, F_D)
    add = {"sxa_v": v_add, "sxa_kv": 2 * v_add, "sxa_all": F_L * layer_add}
    for n in FEW_FLASH:
        add[f"sxa_l3 ({n} of {F_L} on flash)"] = n * layer_add
    rows = {}
    for k, b in add.items():
        ms_m, ms_d = 1e3 * b / RATE_MEAS / 1e9, 1e3 * b / RATE_DESK / 1e9
        rows[k] = {"added_mb": round(b / 1e6, 2), "ms_measured_rate": round(ms_m, 3), "ms_desk": round(ms_d, 3),
                   "margin_left_today": round(LINE - T1_TODAY - ms_m, 3), "margin_left_s3d_desk": round(LINE - T1_S3D - ms_d, 3)}
    rows["codes (organs)"] = {"added_mb": 0.0, "ms_measured_rate": 0.0, "ms_desk": 0.0,
                              "margin_left_today": round(LINE - T1_TODAY, 3), "margin_left_s3d_desk": round(LINE - T1_S3D, 3)}
    return {"note": "DESK-MODEL, Ling-flash, k = 4: stored attention bytes over IQ2_KS, read at O1's measured 39.143 GB/s (today's rows, "
                    "T1 37.139) and at the desk's 32 GB/s (S3D's rows, T1 37.767); no Q4_K/Q6_K attention kernel is timed in the engine",
            "rows": rows}


def judge(arms: dict, deg: dict, valid: bool, dk: dict) -> dict:
    J = X.JUDGED
    n = {p: len(arms["ref"][p]) for p in J}
    for x in NAMES:
        if {p: len(arms[x][p]) for p in J} != n:
            raise SystemExit(f"{x} does not score the same items as ref")

    def rec(x, idx=None):
        return float(np.mean([100.0 * (arms[x][p] if idx is None else arms[x][p][idx[p]]).mean() for p in X.RECALL]))
    rng = np.random.default_rng(X.SEED)
    b = {(k, x): [] for k in ("rec", "all", "d") for x in ARMS}
    for _ in range(X.DRAWS):
        idx = {p: rng.integers(0, n[p], n[p]) for p in J}
        s_rec, s_all = rec("sx3", idx), X.points(arms["sx3"], idx)
        ref_all = X.points(arms["ref"], idx)
        for x in ARMS:
            a = X.points(arms[x], idx)
            b[("rec", x)].append(rec(x, idx) - s_rec)
            b[("all", x)].append(a - s_all)
            b[("d", x)].append(a - ref_all)
    a = {x: X.points(arms[x]) for x in NAMES}
    r = {x: rec(x) for x in NAMES}
    chat = {x: int(arms[x]["chat"].sum()) for x in NAMES}
    rows = dk["rows"]
    out = {"valid": valid, "all_vs_ref": {x: a[x] - a["ref"] for x in NAMES[1:]}, "recall_vs_ref": {x: r[x] - r["ref"] for x in NAMES[1:]},
           "chat": chat, "degenerate": deg, "arms": {}}
    for x in ARMS:
        c = X.ci(b[("d", x)])
        cr = X.ci(b[("rec", x)])
        need = -BUDGET + (a[x] - a["ref"] - c[0])          # the point whose CI lower end sits at -5, at this arm's own width
        top = a[x] - a["ref"] + CODES_TOP
        key = x if x != "sxa_l3" else f"sxa_l3 ({FEW_FLASH[0]} of {F_L} on flash)"
        ms = rows[key]["ms_measured_rate"]
        out["arms"][x] = {
            "recall_gain": r[x] - r["sx3"], "recall_ci95": cr,
            "recall_label": X.three(cr, "BUYS RECALL", "COSTS RECALL", "NOT SHOWN") if valid else "VOID",
            "all_gain": a[x] - a["sx3"], "all_ci95": X.ci(b[("all", x)]),
            "delta": a[x] - a["ref"], "ci95": c, "label": X.label(c) if valid else "VOID",
            "chat_ok": chat[x] >= chat["ref"] - X.CHAT_MARGIN and deg[x] <= deg["ref"] + X.DEGEN_MARGIN,
            "flash_ms_measured": ms, "flash_ms_desk": rows[key]["ms_desk"],
            "margin_left_today": rows[key]["margin_left_today"], "margin_left_s3d_desk": rows[key]["margin_left_s3d_desk"],
            "fits_margin": rows[key]["margin_left_today"] >= 0, "recall_per_ms": (r[x] - r["sx3"]) / ms if ms else None,
            "thesis": {"point_with_codes_top": top, "point_label_needs": need, "reaches": bool(top >= need)}}
    return out


def verdict() -> dict:
    arms = {x: {p: X.vec(json.loads((X.SCORES / f"{x}.json").read_text(encoding="utf-8")), p) for p in X.JUDGED} for x in NAMES}
    deg = {x: X.degenerate_count(X.WORK / x) for x in NAMES}
    ex = json.loads((R / "s3e_export.json").read_text(encoding="utf-8"))
    ru = json.loads(RUN.read_text(encoding="utf-8"))["arms"]
    ok = bool(ex["ok"])
    for x in ARMS:
        p = ru.get(x, {}).get("panels", {})
        ok = ok and ru.get(x, {}).get("model_sha256") == ex["arms"][x]["out_sha256"] and ru[x].get("p0_sha256") == COPY_SHA and ru[x].get("layers") == "1-19"
        ok = ok and all(p.get(y[0], {}).get("status") == "COMPLETE" for y in X.PANELS)
        ok = ok and all("exact_layers=1-19 " in p[y[0]]["config"][0] and f"exact_from={COPY} " in p[y[0]]["config"][0]
                        and f"model={ex['arms'][x]['out']} " in p[y[0]]["config"][0] for y in X.PANELS)
    return judge(arms, deg, ok, desk())


def selftest() -> int:
    rng = np.random.default_rng(5)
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
    arms["ref"] = up(base, 0.3, True)
    deg = {x: 0 for x in NAMES}
    dk = desk()
    J = lambda **kw: judge(dict(arms, **kw), deg, True, dk)["arms"]   # noqa: E731
    cases = [(J(sxa_v=up(base, 0.2, True))["sxa_v"]["recall_label"], "BUYS RECALL"),
             (J()["sxa_kv"]["recall_label"], "NOT SHOWN"),
             (J(sxa_l3=up(base, 0.2, False))["sxa_l3"]["recall_label"], "COSTS RECALL"),
             (judge(arms, deg, False, dk)["arms"]["sxa_all"]["recall_label"], "VOID"),
             (judge(arms, dict(deg, sxa_v=9), True, dk)["arms"]["sxa_v"]["chat_ok"], False),
             (J(sxa_all=arms["ref"])["sxa_all"]["thesis"]["reaches"], True),
             (J()["sxa_v"]["thesis"]["reaches"], False),
             (abs(dk["rows"]["sxa_v"]["ms_measured_rate"] - 0.7158) < 0.002, True),
             (abs(dk["rows"]["sxa_kv"]["ms_measured_rate"] - 2 * dk["rows"]["sxa_v"]["ms_measured_rate"]) < 1e-9, True),
             (dk["rows"]["sxa_all"]["margin_left_today"] < 0, True),
             (few_layers({i: float(i % 7) for i in range(LAYERS)}), [11, 12, 13]),
             (plan("sxa_kv", [])["blk.3.attn_qkv.weight"], (2048, 3072)),
             (len(plan("sxa_l3", [10, 12, 14])), 6)]
    tmp = D / "selftest.gguf"
    few = [10, 12, 14]
    cases.append((export("sxa_v", few, tmp)["ok"], True))
    v = export("sxa_v", few, tmp, plant="slice")             # K rows written where V belongs: wrong values and a cosine near 0
    cases.append((v["ok"] or "blk.7.attn_qkv.weight" not in v["bad"], False))
    v = export("sxa_l3", few, tmp, plant="shuffle")          # layer 7 is not among the few: the planted rows are written nowhere
    cases.append((v["ok"], True))
    v = export("sxa_all", few, tmp, plant="shuffle")
    cases.append((v["ok"] or "blk.7.attn_qkv.weight" not in v["bad"], False))
    tmp.unlink()
    bad = [i for i, (x, y) in enumerate(cases) if x != y]
    print("selftest", "PASS" if not bad else f"FAIL {bad} {[cases[i] for i in bad]}", len(cases))
    return 0 if not bad else 1


def export_all() -> dict:
    if X.sha256(BASE) != BASE_SHA or X.sha256(P0) != P0_SHA:
        raise SystemExit("a model differs from its pin")
    errs = attention_errors()
    few = few_layers(errs)
    rec = {"base": str(BASE), "base_sha256": BASE_SHA, "p0": str(P0), "p0_sha256": P0_SHA, "attention_rel_err": errs, "upper": list(UPPER),
           "few_layers": few, "arms": {}}
    for x in ARMS:
        out = D / f"{x}.gguf"
        v = export(x, few, out)
        rec["arms"][x] = v | {"out": str(out), "out_sha256": X.sha256(out)}
        print("EXPORT", x, "OK" if v["ok"] else "VOID", json.dumps({k: w for k, w in v.items() if k != "bad"}), flush=True)
    rec["ok"] = all(v["ok"] for v in rec["arms"].values())
    return rec


def chain() -> None:
    t0 = time.time()
    while True:
        lines, _ = B.read()
        a, b = B.section(lines, b"OCCUPATO")
        bench = [x for x in lines[a:b] if x.strip() and TAG.encode() not in x and b"| si |" in x]
        if not bench:
            break
        if time.time() - t0 > 72 * 3600:
            raise SystemExit("gave up after 72 h: a benchmark holds the machine")
        print(B.stamp(), "waiting: a benchmark is running", flush=True)
        time.sleep(600)
    lines, nl = B.read()
    a, b = B.section(lines, b"CODA")
    lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
    _, b = B.section(lines, b"OCCUPATO")
    lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
    B.write(lines, nl)
    outcome = "finita con errore, macchina libera"
    try:
        js = R / "s3e_export.json"
        if not js.exists():
            X.step("benchmarks/stage3/s3e_attn.py", "export", "--json", str(js))
        ex = json.loads(js.read_text(encoding="utf-8"))
        if not ex["ok"]:
            raise SystemExit("stopped: an export does not read back (VOID)")
        X.step("benchmarks/stage3/s3e_attn.py", "selftest")
        for x in ARMS:
            if not (X.SCORES / f"{x}.json").exists():
                X.step("benchmarks/stage3/s3e_attn.py", "run", "--arm", x, "--model-sha", ex["arms"][x]["out_sha256"])
                X.step("benchmarks/chatbot50/c50_s2_checks.py", "--a4-inputs", X.A4, "--s2-inputs", X.S2, "--arm-a4", str(X.WORK / x),
                       "--arm-s2", str(X.WORK / x), "--out", str(X.SCORES / f"{x}.json"))
        X.step("benchmarks/stage3/s3e_attn.py", "verdict", "--json", str(R / "s3e_verdict.json"))
        outcome = "finita, macchina libera"
    finally:
        lines, nl = B.read()
        a, b = B.section(lines, b"OCCUPATO")
        lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
        a, _ = B.section(lines, b"Storico (ultime righe)")
        lines.insert(a, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3E (s3e_attn.py, pannelli) | {outcome} |".encode("utf-8"))
        B.write(lines, nl)
        print(B.stamp(), "S3E DONE", outcome, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "run", "verdict", "desk", "selftest", "chain"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--model-sha", default="")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "chain":
        chain()
        return 0
    if a.cmd == "run":                       # sx3's panels and slot (from the IQ3_KS copy) on the arm's file
        X.MODEL, X.MODEL_SHA = D / f"{a.arm}.gguf", a.model_sha
        X.P0, X.P0_SHA, X.ARMS = COPY, COPY_SHA, {a.arm: "1-19"}
        return X.run(a.arm, RUN)
    R.mkdir(parents=True, exist_ok=True)
    out = export_all() if a.cmd == "export" else verdict() if a.cmd == "verdict" else desk()
    a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if a.cmd != "export":
        print(json.dumps(out, indent=1))
    return 0 if a.cmd != "export" or out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
