"""Stage 3, first test (S3A): sx19 with its exact slot read from a 3-bit copy.  CPU only, Ling-mini.

    sx3  e2e_rowx's file (IQ2_KS organs, bal experts, e2e_rowx's scales), top slot in layers 1-19 read from an IQ3_KS copy of mini's routed
         experts (ik_llama.cpp, fit24 imatrix per expert, as S2M's IQ2_KS) instead of P0's Q4_K_M.  The hook's tools are mainline llama.cpp,
         which has no IQ3_KS: the copy's values are held in a Q8_0 container, as S2M held IQ2_KS's.
Panels and slot exactly as sx19 (s2n_exact.py's command): generation at k = 4 (mass 16, decode only), scoring at k = 8.

export   ik's quantizer writes the routed experts in IQ3_KS from mini's BF16 (other tensors Q8_0, unused), then requantizes the file to
         BF16 (for the checks) and to Q8_0 (the container the hook reads, on the SSD).  Controls:
           imatrix arrived  the log loads every entry and names no expert tensor without weights;
           3-bit            every block of 32 expert weights holds at most 8 values (first 2^20 blocks of each tensor);
           container        Q8_0's squared error against the BF16 values is <= 1% of IQ3_KS's own squared error, per tensor;
           planted          the BF16 source passed as the copy fails "3-bit", and as the container fails "container".
         Reported per tensor: IQ3_KS's and P0's (Q4_K_M) relative squared error against BF16.
verdict  numbers and labels, chosen by nothing else (paired bootstrap, stage 1's seed and draws):
    The slot kept, sx3 - sx19 on recall (mean of nq and tqa), against half of the slot's gain on the stack (+5.25 / 2):
      KEEPS (lower >= -2.625) / LOSES (upper < -2.625) / NOT SHOWN.
    The slot on the stack, sx3 - e2e_rowx on recall: PAYS / COSTS / NOT SHOWN.
    sx3: stage 1's label and chat gate.  Desk (flash): RAM 66.50 GB, 44.47 ms (s2_close_desk.json).
    VOID if the export fails a control, a pin differs, a panel is not COMPLETE, or a CONFIG or MIX line does not confirm the slot and its copy.
desk     the residual copy's RAM and ms (amendment rule: written before any residual cell).

Usage: python -I benchmarks/stage3/s3a_slot3.py export --json benchmarks/stage3/results/s3a_export.json
       python -I benchmarks/stage3/s3a_slot3.py verdict --json benchmarks/stage3/results/s3a_verdict.json
       python -I benchmarks/stage3/s3a_slot3.py desk --json benchmarks/stage3/results/s3a_desk.json
       python -I benchmarks/stage3/s3a_slot3.py selftest
       python -I benchmarks/stage3/s3a_slot3.py chain
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S2 = HERE.parents[0] / "stage2"
sys.path.insert(0, str(HERE.parents[0] / "stage1"))
sys.path.insert(0, str(S2))
import s2n_exact as X  # noqa: E402
from s1t_export import BF16, gguf  # noqa: E402
from s2y_ks import IK, run as qrun  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

D = Path("E:/SiliconLLM_Artifacts/stage3/s3a")
DAT = Path("E:/SiliconLLM_Artifacts/stage2/s2y/imatrix-all.dat")
DAT_ENTRIES = 176                                   # s2z_ks.json: the same imatrix file
IQ3, IQ3_BF16 = D / "slot3.gguf", D / "slot3-bf16.gguf"
COPY = Path("C:/SiliconLLM_fast/s3a/slot3-q8.gguf")   # the hook reads experts at random: on the SSD
EXPS = "ffn_gate_exps=iq3_ks,ffn_up_exps=iq3_ks,ffn_down_exps=iq3_ks"
MAX_DISTINCT, CONTAINER_MAX = 8, 0.01
HALF_GAIN = 5.25 / 2                                # S2N amendment 4: the slot on the stack, recall +5.25
DESK = json.loads((S2 / "results" / "s2_close_desk.json").read_text(encoding="utf-8"))
NAMES = ("ref", "top4dm16", "e2e_rowx", "sx19", "sx3")
R = HERE / "results"
RUN = R / "s3a_run.json"


def log_check(text: str) -> bool:
    m = re.search(r"loaded (\d+) importance matrix entries", text)
    missing = re.findall(r"did not find weights for (\S+)", text)
    return bool(m) and int(m.group(1)) == DAT_ENTRIES and not [x for x in missing if "_exps" in x]


def bf16(t) -> np.ndarray:
    return (np.asarray(t.data).reshape(-1).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def values(t) -> np.ndarray:
    if t.tensor_type.name == "BF16":
        return bf16(t)
    return dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1)


def distinct32(v: np.ndarray) -> int:
    b = np.sort(v[: min(v.size, 32 << 20)].reshape(-1, 32), axis=1)
    return int((1 + (np.diff(b, axis=1) != 0).sum(axis=1)).max())


def checks(copy_bf16: Path, container: Path, p0: Path = X.P0) -> dict:
    got = {t.name: t for t in gguf.GGUFReader(str(copy_bf16)).tensors}
    box = {t.name: t for t in gguf.GGUFReader(str(container)).tensors}
    src = {t.name: t for t in gguf.GGUFReader(str(BF16)).tensors}
    ref = {t.name: t for t in gguf.GGUFReader(str(p0)).tensors}
    out, worst, ratio = {}, 0, 0.0
    for n in (x for x in src if "_exps" in x):
        o, d = bf16(src[n]), values(got[n])
        e = float(((d - o) ** 2).sum())
        k = distinct32(d)
        c = float(((values(box[n]) - d) ** 2).sum()) / max(e, 1e-30)
        p = values(ref[n])
        out[n] = {"rel": e / float((o * o).sum()), "rel_p0": float(((p - o) ** 2).sum() / (o * o).sum()), "max_distinct_per_32": k, "container_ratio": c}
        worst, ratio = max(worst, k), max(ratio, c)
    return {"tensors": len(out), "max_distinct_per_32": worst, "container_ratio_max": ratio,
            "mean_rel": float(np.mean([v["rel"] for v in out.values()])), "mean_rel_p0": float(np.mean([v["rel_p0"] for v in out.values()])),
            "three_bit": worst <= MAX_DISTINCT, "container_ok": ratio <= CONTAINER_MAX, "per_tensor": out}


def export() -> dict:
    t0 = time.time()
    D.mkdir(parents=True, exist_ok=True)
    COPY.parent.mkdir(parents=True, exist_ok=True)
    log = D / "slot3.log"
    if not IQ3.exists():
        qrun([str(IK), "--imatrix", str(DAT), "--ignore-imatrix-rules", "--custom-q", EXPS, str(BF16), str(IQ3), "Q8_0", "6"], log)
    if not IQ3_BF16.exists():
        qrun([str(IK), "--allow-requantize", "--pure", str(IQ3), str(IQ3_BF16), "BF16", "6"], D / "slot3-bf16.log")
    if not COPY.exists():
        qrun([str(IK), "--allow-requantize", "--pure", str(IQ3), str(COPY), "Q8_0", "6"], D / "slot3-q8.log")
    arrived = log_check(log.read_text(encoding="utf-8", errors="replace"))
    c = checks(IQ3_BF16, COPY)
    ok = arrived and c["three_bit"] and c["container_ok"] and c["tensors"] == 20 * 3 - 3   # layers 1-19, three tensors each
    return {"imatrix_arrived": arrived, **c, "ok": ok, "copy": str(COPY), "copy_sha256": X.sha256(COPY), "seconds": round(time.time() - t0, 1)}


def judge(arms: dict, deg: dict, valid: bool) -> dict:
    J = X.JUDGED
    n = {p: len(arms["ref"][p]) for p in J}
    for x in NAMES:
        if {p: len(arms[x][p]) for p in J} != n:
            raise SystemExit(f"{x} does not score the same items as ref")

    def rec(x, idx=None):
        return float(np.mean([100.0 * (arms[x][p] if idx is None else arms[x][p][idx[p]]).mean() for p in X.RECALL]))
    rng = np.random.default_rng(X.SEED)
    b = {k: [] for k in ("keep", "stack", "all", "d")}
    for _ in range(X.DRAWS):
        idx = {p: rng.integers(0, n[p], n[p]) for p in J}
        b["keep"].append(rec("sx3", idx) - rec("sx19", idx))
        b["stack"].append(rec("sx3", idx) - rec("e2e_rowx", idx))
        b["all"].append(X.points(arms["sx3"], idx) - X.points(arms["sx19"], idx))
        b["d"].append(X.points(arms["sx3"], idx) - X.points(arms["ref"], idx))
    a = {x: X.points(arms[x]) for x in NAMES}
    r = {x: rec(x) for x in NAMES}
    chat = {x: int(arms[x]["chat"].sum()) for x in NAMES}
    k, c = X.ci(b["keep"]), X.ci(b["d"])
    keep = "KEEPS" if k[0] >= -HALF_GAIN else "LOSES" if k[1] < -HALF_GAIN else "NOT SHOWN"
    chat_ok = chat["sx3"] >= chat["ref"] - X.CHAT_MARGIN and deg["sx3"] <= deg["ref"] + X.DEGEN_MARGIN
    ram, slot = DESK["ram"]["slot copy"]["IQ3_KS"], DESK["slot"]["IQ3_KS"]
    return {"valid": valid, "all_vs_ref": {x: a[x] - a["ref"] for x in NAMES[1:]}, "recall_vs_ref": {x: r[x] - r["ref"] for x in NAMES[1:]},
            "chat": chat, "degenerate": deg,
            "kept": {"recall": r["sx3"] - r["sx19"], "ci95": k, "threshold": -HALF_GAIN, "all": a["sx3"] - a["sx19"], "all_ci95": X.ci(b["all"]),
                     "label": keep if valid else "VOID"},
            "slot_on_stack": {"recall": r["sx3"] - r["e2e_rowx"], "ci95": X.ci(b["stack"]),
                              "label": X.three(X.ci(b["stack"]), "PAYS", "COSTS", "NOT SHOWN") if valid else "VOID"},
            "sx3": {"delta": a["sx3"] - a["ref"], "ci95": c, "label": X.label(c) if valid else "VOID", "chat_ok": chat_ok,
                    "desk_ram_gb": ram["total_gb"], "desk_ms": slot["sx19_form_ms"], "desk_tok_s": 1000.0 / slot["sx19_form_ms"],
                    "over_line_ms": slot["over_line_ms"]}}


def verdict() -> dict:
    arms = {x: {p: X.vec(json.loads((X.SCORES / f"{x}.json").read_text(encoding="utf-8")), p) for p in X.JUDGED} for x in NAMES}
    deg = {x: X.degenerate_count(X.WORK / x) for x in NAMES}
    ex = json.loads((R / "s3a_export.json").read_text(encoding="utf-8"))
    ru = json.loads(RUN.read_text(encoding="utf-8"))["arms"].get("sx3", {})
    p = ru.get("panels", {})
    valid = bool(ex["ok"] and ru.get("model_sha256") == X.MODEL_SHA and ru.get("p0_sha256") == ex["copy_sha256"] and ru.get("layers") == "1-19"
                 and all(p.get(x[0], {}).get("status") == "COMPLETE" for x in X.PANELS)
                 and all("exact_layers=1-19 " in p[x[0]]["config"][0] and f"exact_from={COPY} " in p[x[0]]["config"][0] for x in X.PANELS))
    return judge(arms, deg, valid)


def desk() -> dict:
    """The residual copy: ~2 bits of correction over the bal codes already in RAM; the slot reads both.  Same rules as s2_close_desk.py."""
    base = DESK["ram"]["without the slot's copy"]["total_gb"]
    routed = 99857989632                                  # flash's routed parameters, byte map
    stored = DESK["ram"]["slot copy"]["stored (Q4_K_M)"]["bpw"]
    slot_stored_ms = 29.45 / 4                            # S2F: one stored slot per MoE layer at k = 4
    rows = {}
    for tag, bpw in (("2 bits + fp16 scale per 256", 2.0625), ("2 bits + fp16 scale per 32", 2.5)):
        gb = routed * bpw / 8 / 1e9
        add = slot_stored_ms * bpw / stored               # the bal read stays in the row; the residual is read on top
        rows[tag] = {"residual_gb": round(gb, 2), "total_gb": round(base + gb, 2), "fits_72": base + gb <= 72.0,
                     "slot_ms": round(add, 2), "sx19_form_ms": round(43.05 + add, 2), "over_line_ms": round(43.05 + add - 40.49, 2)}
    rows["for comparison: IQ3_KS copy"] = {"total_gb": DESK["ram"]["slot copy"]["IQ3_KS"]["total_gb"], "slot_ms": DESK["slot"]["IQ3_KS"]["slot_ms"]}
    rows["for comparison: stored copy"] = {"total_gb": DESK["ram"]["slot copy"]["stored (Q4_K_M)"]["total_gb"], "slot_ms": 3.92}
    return {"note": "DESK-MODEL, Ling-flash, k = 4: residual bytes at 32 GB/s on top of the bal slot's measured rate; no kernel reads both today",
            "rows": rows}


def selftest() -> int:
    rng = np.random.default_rng(3)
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
    cases = [(judge(dict(arms, sx3=arms["sx19"]), deg, True)["kept"]["label"], "KEEPS"),
             (judge(arms, deg, True)["kept"]["label"], "LOSES"),
             (judge(dict(arms, sx3=up(arms["sx19"], 0.06, False)), deg, True)["kept"]["label"] in ("NOT SHOWN", "LOSES"), True),
             (judge(dict(arms, sx3=arms["sx19"]), deg, True)["slot_on_stack"]["label"], "PAYS"),
             (judge(arms, deg, True)["slot_on_stack"]["label"], "NOT SHOWN"),
             (judge(arms, deg, False)["kept"]["label"], "VOID"), (judge(arms, deg, False)["sx3"]["label"], "VOID"),
             (judge(arms, dict(deg, sx3=9), True)["sx3"]["chat_ok"], False),
             (abs(judge(arms, deg, True)["sx3"]["desk_ms"] - 44.47) < 1e-9, True),
             (log_check(f"loaded {DAT_ENTRIES} importance matrix entries"), True),
             (log_check(f"loaded {DAT_ENTRIES} importance matrix entries\ndid not find weights for blk.3.ffn_up_exps.weight"), False),
             (distinct32(np.repeat(np.arange(8, dtype=np.float32), 4)), 8),
             (distinct32(np.arange(32, dtype=np.float32)), 32)]
    d = desk()["rows"]
    cases += [(d["2 bits + fp16 scale per 256"]["fits_72"], True), (abs(d["2 bits + fp16 scale per 256"]["residual_gb"] - 25.74) < 0.01, True)]
    if IQ3_BF16.exists() and COPY.exists():                 # planted, on the real files: the BF16 source as the copy, and as the container
        s = checks(BF16, COPY)
        cases.append((s["three_bit"], False))
        s2 = checks(IQ3_BF16, BF16)
        cases.append((s2["container_ok"], False))
    bad = [i for i, (x, y) in enumerate(cases) if x != y]
    print("selftest", "PASS" if not bad else f"FAIL {bad} {[cases[i] for i in bad]}", len(cases))
    return 0 if not bad else 1


def chain() -> None:
    js = R / "s3a_export.json"
    if not js.exists():
        X.step("benchmarks/stage3/s3a_slot3.py", "export", "--json", str(js))
    rec = json.loads(js.read_text(encoding="utf-8"))
    if not rec["ok"]:
        raise SystemExit("stopped: the 3-bit copy fails a control (VOID)")
    X.step("benchmarks/stage3/s3a_slot3.py", "selftest")
    if not (X.SCORES / "sx3.json").exists():
        X.step("benchmarks/stage3/s3a_slot3.py", "run", "--copy-sha", rec["copy_sha256"])
        X.step("benchmarks/chatbot50/c50_s2_checks.py", "--a4-inputs", X.A4, "--s2-inputs", X.S2, "--arm-a4", str(X.WORK / "sx3"),
               "--arm-s2", str(X.WORK / "sx3"), "--out", str(X.SCORES / "sx3.json"))
    X.step("benchmarks/stage3/s3a_slot3.py", "verdict", "--json", str(R / "s3a_verdict.json"))
    print("S3A DONE", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "run", "verdict", "desk", "selftest", "chain"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--copy-sha", default="")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "chain":
        chain()
        return 0
    if a.cmd == "run":                       # sx19's panels and slot, the slot read from the 3-bit copy
        X.P0, X.P0_SHA, X.ARMS = COPY, a.copy_sha, {"sx3": "1-19"}
        return X.run("sx3", RUN)
    R.mkdir(parents=True, exist_ok=True)
    if a.cmd == "export":
        out = export()
        a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print("EXPORT", "OK" if out["ok"] else "VOID", json.dumps({k: v for k, v in out.items() if k != "per_tensor"}), flush=True)
        return 0 if out["ok"] else 1
    out = verdict() if a.cmd == "verdict" else desk()
    a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
