"""S3G's panels, verdict and chain.  Arms: ref, sxa_v (sx3+V, S3E's file), m2v (sx3+V with its scales trained again), codes (sx3+V+codes);
m2v2 (m2v's second data order) runs the recall panels only.

Panels per arm: stage 1's six (nq, tqa, gsm8k, arc, mmlu, chat) with chat and gsm8k widened as S3F (chat 400, gsm8k 500), and the new chat panel
(amendment 1: chatw, generated in stage 1's form and tuned on popularity, s3g_chatw.py; Mintaka's chatm came out VOID and stays on record only).
ref's and sxa_v's stage-1 and S3F outputs are reused (same binaries, settings and files); m2v and codes run them all; every hooked arm runs chatw
with sx3's slot from S3A's IQ3_KS copy (s2n_exact's command).
Three chat panels: wide (S3F's 400), new (chatw), both (the two together).  Every other panel is the same in the three readings.

verdict  numbers and labels, chosen by nothing else (paired bootstrap, stage 1's seed and draws; every panel resampled by item):
    per arm (sxa_v, m2v, codes) and chat panel: stage 1's label, the chat gate as a share (rate >= ref's - 10 points; degenerate share of chat and
        gsm8k outputs <= ref's + 3/140, on that panel's own outputs), the point the label needs, and beside it the error ratio (arm's failures /
        ref's failures on that chat panel, CI95) and the chat loss at T = 70% ((ratio - 1) x 30 points); on new also a CI resampled by
        language and template.
        An arm's stage-1 label is the lowest of its three readings; it is declared only if the new panel is valid.
    codes on recall: codes - m2v on the mean of nq and tqa: BUYS RECALL (lower > 0 and the difference > |m2v2 - m2v| on recall) / COSTS RECALL
        (upper < 0 and the difference < -that spread) / NOT SHOWN; held-out top-1 and KL of every trained arm and all panels beside.
    beside: m2v - sxa_v (the scales trained with V in place), codes - sxa_v.
    VOID: the grid does not match ks_stk4 byte for byte, an export does not read back or its check fails, a pin differs, a panel is not COMPLETE,
        a CONFIG or MIX line does not confirm model, slot and copy.  The new panel's own validity (band and trivial control on B) is separate:
        if it fails, the new and both readings are VOID and no stage-1 label is declared.
    No LC beating m2v at the pick stops codes before its training (CODES DO NOT PAY AT THE PICK); the planted control failing too (NOT MEASURED).

Usage: python -I benchmarks/stage3/s3g_cell.py run --arm m2v|m2v2|codes|sxa_v --family old|x|m|recall
       python -I benchmarks/stage3/s3g_cell.py score --arm A
       python -I benchmarks/stage3/s3g_cell.py verdict --json benchmarks/stage3/results/s3g_verdict.json
       python -I benchmarks/stage3/s3g_cell.py selftest
       python -I benchmarks/stage3/s3g_cell.py chain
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
for p in (HERE.parent / "chatbot50", HERE.parent / "stage1", HERE.parent / "stage2", HERE):
    sys.path.insert(0, str(p))
import s3f_panels as F  # noqa: E402
import s3g_chat as MK  # noqa: E402
import s3g_chatw as M  # noqa: E402

X, S1, A4, B = F.X, F.S1, F.A4, F.B
R = HERE / "results"
D = Path("E:/SiliconLLM_Artifacts/stage3/s3g")
TR = D / "train"
FILES = {"m2v": D / "m2v.gguf", "m2v2": D / "m2v2.gguf", "codes": D / "codes.gguf"}
NAME = {"m2v": "s3g_m2v", "m2v2": "s3g_m2v2", "codes": "s3g_codes", "sxa_v": "sxa_v", "ref": "ref"}       # names in the shared score dirs
RUNS = {"old": R / "s3g_run_old.json", "x": R / "s3g_run_x.json", "m": R / "s3g_run_m.json", "recall": R / "s3g_run_recall.json"}
T_RATE = 0.70                           # ref on stage 1's chat: the new panel's target, for the loss normalised to it
ARMS = ("sxa_v", "m2v", "codes")
CHATS = ("wide", "new", "both")
ORDER = ("OVER BUDGET", "UNDECIDED", "WITHIN BUDGET", "WITHIN SHARE")
TAG = "S3G"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3G em. 1: codici degli organi su sx3+V e chat generata (s3g_cell.py chain), fase {phase} | {gpu} | {cpu} | {ram} | no "
       "| {start} | ~30-40 h in tutto | qualita, non tempi; log C:/SiliconLLM_fast/s3g.out.log |")


def model_of(arm: str) -> tuple[Path, str]:
    if arm == "sxa_v":
        return F.HOOKED["sxa_v"]
    ex = json.loads((R / f"s3g_export_{arm}.json").read_text(encoding="utf-8"))
    return Path(ex["out"]), ex["out_sha256"]


def run(arm: str, family: str) -> int:
    """One panel family of a hooked arm, with sx3's slot from S3A's copy."""
    X.MODEL, X.MODEL_SHA = model_of(arm)
    X.P0, X.P0_SHA, X.ARMS = F.COPY, F.COPY_SHA, {NAME[arm]: "1-19"}
    if family == "x":
        X.INPUTS, X.WORK, X.PANELS = {"x": F.INP}, F.WORK, F.PANELS_X
    elif family == "m":
        X.INPUTS, X.WORK, X.PANELS = {"m": M.INP}, M.WORK, [(M.PANEL, "m", "generate", ["--max-new", "256"])]
    elif family == "recall":                             # m2v2: the recall panels only, for the data-order spread
        X.PANELS = [y for y in X.PANELS if y[0] in X.RECALL]
    return X.run(NAME[arm], RUNS[family])


def score_recall(n: str) -> None:
    """nq and tqa alone, scored as c50_s2_checks scores them."""
    import c50_s2_checks as SC2
    tok = A4.Tokenizer.from_file(A4.TOKENIZER)
    res = {}
    for name in X.RECALL:
        rows = A4.gen_rows(X.WORK / n, name)
        items = []
        for m in A4.meta(Path(X.S2), name):
            c = SC2.qa_check(A4.decode(tok, rows[m["item"]]["gen"]), m["aliases"])
            items.append({"item": m["item"], "correct": c["match"]})
        res[name] = {"items": items, "correct": sum(i["correct"] for i in items), "n": len(items)}
    (X.SCORES / f"{n}_recall.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def score(arm: str) -> None:
    n = NAME[arm]
    if arm == "m2v2":
        score_recall(n)
        return
    if arm in ("m2v", "codes"):
        X.step("benchmarks/chatbot50/c50_s2_checks.py", "--a4-inputs", X.A4, "--s2-inputs", X.S2, "--arm-a4", str(X.WORK / n),
               "--arm-s2", str(X.WORK / n), "--out", str(X.SCORES / f"{n}.json"))
        F.score(n)
    M.score(n, M.PANEL)


# ---------------------------------------------------------------- judging

def vectors(arm: str) -> dict[str, np.ndarray]:
    n = NAME[arm]
    old = json.loads((X.SCORES / f"{n}.json").read_text(encoding="utf-8"))
    v = {p: X.vec(old, p) for p in X.JUDGED}
    new = json.loads((F.SC / f"{n}.json").read_text(encoding="utf-8"))
    v["chat"] = np.concatenate([v["chat"], [bool(i["correct"]) for i in new["chatx"]["items"]]])
    v["gsm8k"] = np.concatenate([v["gsm8k"], [bool(i["correct"]) for i in new["gsm8kx"]["items"]]])
    if (M.SC / f"{n}_{M.PANEL}.json").exists():
        m = json.loads((M.SC / f"{n}_{M.PANEL}.json").read_text(encoding="utf-8"))
        v["chatn"] = np.array([bool(i["correct"]) for i in sorted(m["items"], key=lambda i: i["item"])])
    return v


def degenerate_share(arm: str) -> dict[str, float]:
    """Per chat panel: wide = stage 1's chat and gsm8k outputs plus S3F's; new = chatw's outputs; both = all of them."""
    n = NAME[arm]
    new = json.loads((F.SC / f"{n}.json").read_text(encoding="utf-8"))
    d, o = X.degenerate_count(X.WORK / n) + new["degenerate"], 140 + new["outputs"]
    out = {"wide": d / o}
    if (M.SC / f"{n}_{M.PANEL}.json").exists():
        m = json.loads((M.SC / f"{n}_{M.PANEL}.json").read_text(encoding="utf-8"))
        out["new"] = m["degenerate"] / m["n"]
        out["both"] = (d + m["degenerate"]) / (o + m["n"])
    return out


def clusters(arm: str = "ref") -> np.ndarray | None:
    p = M.SC / f"{NAME[arm]}_{M.PANEL}.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    return np.array([i["cell_fine"] for i in sorted(m["items"], key=lambda i: i["item"])])


def panels_for(v: dict, chat: str) -> dict:
    out = {p: v[p] for p in X.JUDGED}
    out["chat"] = v["chat"] if chat == "wide" else v["chatn"] if chat == "new" else np.concatenate([v["chat"], v["chatn"]])
    return out


def lowest(labels: list[str]) -> str:
    return min(labels, key=lambda s: ORDER.index(s) if s in ORDER else -1)


def judge(vec: dict, deg: dict, valid: bool, new_valid: bool, spread: float | None = None, cl: np.ndarray | None = None) -> dict:
    """spread: |recall(m2v2) - recall(m2v)|, the data-order spread that codes - m2v must pass.  cl: chatw's language/template groups, for a cluster CI."""
    names = [x for x in ARMS if x in vec]
    chats = CHATS if new_valid else ("wide",)
    sets = {c: {x: panels_for(vec[x], c) for x in ["ref"] + names} for c in chats}
    n = {c: {p: len(sets[c]["ref"][p]) for p in X.JUDGED} for c in chats}
    for c in chats:
        for x in names:
            if {p: len(sets[c][x][p]) for p in X.JUDGED} != n[c]:
                raise SystemExit(f"{x} does not score the same items as ref on {c}")
    rng = np.random.default_rng(X.SEED)
    b = {(c, x, k): [] for c in chats for x in names for k in ("d", "ratio")}
    bcl = {x: [] for x in names}
    groups = None
    if new_valid and cl is not None:
        groups = [np.flatnonzero(cl == g) for g in sorted(set(cl.tolist()))]
    rec = {k: [] for k in ("codes_m2v", "codes_sxa_v", "m2v_sxa_v")}
    allb = {k: [] for k in ("codes_m2v",)}

    def recall(v, idx=None):
        return float(np.mean([100.0 * (v[p] if idx is None else v[p][idx[p]]).mean() for p in X.RECALL]))
    for _ in range(X.DRAWS):
        base = {p: rng.integers(0, n["wide"][p], n["wide"][p]) for p in X.JUDGED}
        idx = {"wide": base}
        if new_valid:
            im = rng.integers(0, len(vec["ref"]["chatn"]), len(vec["ref"]["chatn"]))
            idx |= {"new": dict(base, chat=im), "both": dict(base, chat=np.concatenate([base["chat"], n["wide"]["chat"] + im]))}
            if groups is not None:                       # the new panel resampled by language and template (items share a template's form)
                pick = rng.integers(0, len(groups), len(groups))
                icl = dict(base, chat=np.concatenate([groups[k] for k in pick]))
                r0 = X.points(sets["new"]["ref"], icl)
                for x in names:
                    bcl[x].append(X.points(sets["new"][x], icl) - r0)
        for c in chats:
            r = X.points(sets[c]["ref"], idx[c])
            fr = 1 - sets[c]["ref"]["chat"][idx[c]["chat"]].mean()
            for x in names:
                b[(c, x, "d")].append(X.points(sets[c][x], idx[c]) - r)
                b[(c, x, "ratio")].append((1 - sets[c][x]["chat"][idx[c]["chat"]].mean()) / max(fr, 1e-9))
        if "codes" in names and "m2v" in names:
            rec["codes_m2v"].append(recall(vec["codes"], base) - recall(vec["m2v"], base))
            allb["codes_m2v"].append(X.points(sets["wide"]["codes"], base) - X.points(sets["wide"]["m2v"], base))
        if "codes" in names:
            rec["codes_sxa_v"].append(recall(vec["codes"], base) - recall(vec["sxa_v"], base))
        if "m2v" in names:
            rec["m2v_sxa_v"].append(recall(vec["m2v"], base) - recall(vec["sxa_v"], base))
    out = {"valid": valid, "new_panel_valid": new_valid, "n": {c: n[c] for c in chats}, "arms": {}}
    rref = {c: float(sets[c]["ref"]["chat"].mean()) for c in chats}
    out["ref_chat_rate"] = rref
    for x in names:
        o = {}
        for c in CHATS:
            if c not in chats:
                o[c] = {"label": "VOID"}
                continue
            ok = valid
            d = X.points(sets[c][x]) - X.points(sets[c]["ref"])
            ci = X.ci(b[(c, x, "d")])
            rate = float(sets[c][x]["chat"].mean())
            gate = rate >= rref[c] - F.CHAT_SHARE - 1e-12 and deg[x][c] <= deg["ref"][c] + F.DEGEN_SHARE + 1e-12
            o[c] = {"delta": d, "ci95": ci, "label": X.label(ci) if ok else "VOID", "chat_rate": rate, "chat_ok": gate,
                    "point_label_needs": -F.BUDGET + (d - ci[0]), "error_ratio": (1 - rate) / max(1 - rref[c], 1e-9),
                    "error_ratio_ci95": X.ci(b[(c, x, "ratio")]), "degenerate_share": deg[x][c],
                    "chat_loss_at_T": 100.0 * ((1 - rate) / max(1 - rref[c], 1e-9) - 1) * (1 - T_RATE)}
            if c == "new" and bcl[x]:
                o[c]["ci95_cluster"] = X.ci(bcl[x])
        labs = [o[c]["label"] for c in CHATS]
        o["stage1_label"] = lowest(labs) if valid and new_valid else "NOT DECLARED"
        o["stage1_fits"] = o["stage1_label"] in ("WITHIN SHARE", "WITHIN BUDGET") and all(o[c].get("chat_ok") for c in CHATS)
        o["recall_vs_ref"] = recall(vec[x]) - recall(vec["ref"])
        out["arms"][x] = o
    if rec["codes_m2v"]:
        c = X.ci(rec["codes_m2v"])
        dd = recall(vec["codes"]) - recall(vec["m2v"])
        sp = spread if spread is not None else float("inf")
        line = "BUYS RECALL" if c[0] > 0 and dd > sp else "COSTS RECALL" if c[1] < 0 and dd < -sp else "NOT SHOWN"
        out["codes_on_recall"] = {"diff": dd, "ci95": c, "order_spread": spread,
                                  "line": line if valid else "VOID",
                                  "all_panels_wide": X.points(sets["wide"]["codes"]) - X.points(sets["wide"]["m2v"]), "all_ci95": X.ci(allb["codes_m2v"])}
    for k in ("codes_sxa_v", "m2v_sxa_v"):
        if rec[k]:
            a, z = k.split("_", 1)
            out[f"recall_{k}"] = {"diff": recall(vec[a]) - recall(vec[z]), "ci95": X.ci(rec[k])}
    return out


def recall_of(n: str) -> float:
    r = json.loads((X.SCORES / f"{n}_recall.json").read_text(encoding="utf-8"))
    return float(np.mean([100.0 * r[p]["correct"] / r[p]["n"] for p in X.RECALL]))


def trained(arm: str) -> list[str]:
    pick = json.loads((R / "s3g_pick.json").read_text(encoding="utf-8")) if (R / "s3g_pick.json").exists() else {}
    plant = json.loads((R / "s3g_plant.json").read_text(encoding="utf-8")) if (R / "s3g_plant.json").exists() else {}
    out = ["m2v", "m2v2"]
    if pick.get("pick_minus_m2v_top1", 0) > 0 and plant.get("plant", {}).get("pass"):
        out.append("codes")
    return out


def validity(arms: list[str]) -> tuple[bool, bool, dict]:
    why = {}
    g = json.loads((R / "s3g_grid.json").read_text(encoding="utf-8"))
    why["grid"] = bool(g["all_bytes_equal"])
    for arm in arms:
        if arm == "sxa_v":
            continue
        p = R / f"s3g_export_{arm}.json"
        why[f"export_{arm}"] = p.exists() and bool(json.loads(p.read_text(encoding="utf-8"))["ok"])
        chk = R / f"s3g_export_check_{arm}.json"
        why[f"export_check_{arm}"] = chk.exists() and bool(json.loads(chk.read_text(encoding="utf-8"))["ok"])
    fams = (("old", [y[0] for y in X.PANELS], ("m2v", "codes")), ("x", [y[0] for y in F.PANELS_X], ("m2v", "codes")),
            ("m", [M.PANEL], ("sxa_v", "m2v", "codes")), ("recall", list(X.RECALL), ("m2v2",)))
    for fam, panels, who in fams:
        ru = json.loads(RUNS[fam].read_text(encoding="utf-8"))["arms"] if RUNS[fam].exists() else {}
        for arm in who:
            if arm not in arms or (fam == "m" and not new_panel_valid()):
                continue
            r = ru.get(NAME[arm], {})
            try:
                mp, ms = model_of(arm)
            except FileNotFoundError:
                why[f"{fam}_{arm}"] = False
                continue
            ok = r.get("model_sha256") == ms and r.get("p0_sha256") == F.COPY_SHA and r.get("layers") == "1-19"
            ok = ok and all(r["panels"].get(p, {}).get("status") == "COMPLETE" and "exact_layers=1-19 " in r["panels"][p]["config"][0]
                            and f"exact_from={F.COPY} " in r["panels"][p]["config"][0] and f"model={mp} " in r["panels"][p]["config"][0] for p in panels)
            why[f"{fam}_{arm}"] = bool(ok)
    new_valid = new_panel_valid()
    why["new_panel"] = new_valid
    return all(v for k, v in why.items() if k != "new_panel"), new_valid, why


def new_split(names: list[str], vec: dict) -> dict:
    """Amendment 1 (reviewer's objection 1): chatw reaches 70% through less popular facts, so its error ratio is read split.  knowledge =
    the five Wikidata categories, rest = arithmetic and words; each arm's error ratio to ref on each, per category, and the arm's failure
    ratio on recall (nq and tqa) beside: a chat-gap reading of r uses the rest, or r against the recall ratio."""
    sc = {}
    for x in names:
        p = M.SC / f"{NAME[x]}_{M.PANEL}.json"
        if not p.exists():
            return {}
        sc[x] = json.loads(p.read_text(encoding="utf-8"))["items"]
    def rate(x, keep):
        its = [i for i in sc[x] if keep(i["cell"])]
        return sum(bool(i["correct"]) for i in its) / max(1, len(its))
    groups = {"knowledge": lambda c: c not in ("arithmetic", "words"), "rest": lambda c: c in ("arithmetic", "words")}
    groups |= {c: (lambda c0: lambda c: c == c0)(c) for c in M.QUOTA}
    rr = {x: float(np.mean([vec[x][p].mean() for p in X.RECALL])) for x in names}
    out = {}
    for x in names:
        o = {g: {"rate": rate(x, k), "error_ratio": (1 - rate(x, k)) / max(1 - rate("ref", k), 1e-9)} for g, k in groups.items()}
        o["recall_failure_ratio"] = (1 - rr[x]) / max(1 - rr["ref"], 1e-9)
        out[x] = o
    return out


def verdict() -> dict:
    tr = trained("x")
    names = ["ref", "sxa_v", "m2v"] + (["codes"] if "codes" in tr else [])
    vec = {x: vectors(x) for x in names}
    deg = {x: degenerate_share(x) for x in names}
    valid, new_valid, why = validity(names[1:] + ["m2v2"])
    spread = abs(recall_of(NAME["m2v2"]) - float(np.mean([100.0 * vec["m2v"][p].mean() for p in X.RECALL])))
    out = judge(vec, deg, valid, new_valid, spread, clusters("ref"))
    out["why"] = why
    out["new_split"] = new_split(names, vec)
    mk = json.loads(MK.CAL.read_text(encoding="utf-8")) if MK.CAL.exists() else {}
    out["mintaka_panel"] = {"outcome": mk.get("outcome"), "valid": bool(mk.get("check_B", {}).get("valid")),
                            "ref_rate_B": mk.get("check_B", {}).get("ref_rate_B"), "line": "VOID (amendment 1: replaced by chatw)"}
    out["recall_m2v2"] = recall_of(NAME["m2v2"])
    pick = json.loads((R / "s3g_pick.json").read_text(encoding="utf-8")) if (R / "s3g_pick.json").exists() else {}
    plant = json.loads((R / "s3g_plant.json").read_text(encoding="utf-8")) if (R / "s3g_plant.json").exists() else {}
    out["pick"] = {k: pick.get(k) for k in ("pick", "pick_minus_m2v_top1")}
    out["plant"] = plant.get("plant")
    ho = {a: json.loads((R / f"s3g_train_{a}.json").read_text(encoding="utf-8"))["after"] for a in ("m2v", "m2v2", "codes")
          if (R / f"s3g_train_{a}.json").exists()}
    out["held_out"] = ho                                                  # codes - m2v beside, m2v2 - m2v as its order spread
    if "codes" not in names:
        out["codes_on_recall"] = {"line": "CODES DO NOT PAY AT THE PICK" if pick and pick.get("pick_minus_m2v_top1", 0) <= 0
                                  else "NOT MEASURED: the planted control failed"}
    return out


def selftest() -> int:
    ok = []
    rng = np.random.default_rng(1)

    def arm(p_old, p_m, n=None):
        n = n or {"nq": 600, "tqa": 600, "gsm8k": 500, "arc": 600, "mmlu": 570, "chat": 400}
        v = {p: rng.random(n[p]) < p_old for p in n}
        v["chatn"] = rng.random(500) < p_m
        return v
    ref = arm(0.6, 0.7)
    same = {p: v.copy() for p, v in ref.items()}
    worse = {p: v & (rng.random(len(v)) > 0.3) for p, v in ref.items()}
    z = {"wide": 0.0, "new": 0.0, "both": 0.0}
    j = judge({"ref": ref, "sxa_v": same, "m2v": same, "codes": worse}, {"ref": z, "sxa_v": z, "m2v": z, "codes": z}, True, True, 0.5)
    ok.append(j["arms"]["sxa_v"]["stage1_label"] == "WITHIN SHARE")                      # a copy of ref is within share on all three
    ok.append(abs(j["arms"]["sxa_v"]["wide"]["error_ratio"] - 1) < 1e-9)
    ok.append(j["arms"]["codes"]["stage1_label"] == "OVER BUDGET")                        # 30% of passes removed everywhere
    ok.append(j["codes_on_recall"]["line"] == "COSTS RECALL")
    ok.append(j["arms"]["codes"]["wide"]["error_ratio"] > 1.3)
    # a loss on the new chat panel alone lowers the stage-1 label to the new reading
    only_m = {p: v.copy() for p, v in ref.items()}
    only_m["chatn"] = ref["chatn"] & (rng.random(500) > 0.6)
    j = judge({"ref": ref, "sxa_v": only_m}, {"ref": z, "sxa_v": z}, True, True, cl=np.array([f"c{i % 8}" for i in range(500)]))
    ok.append(j["arms"]["sxa_v"]["wide"]["label"] == "WITHIN SHARE" and j["arms"]["sxa_v"]["stage1_label"] == j["arms"]["sxa_v"]["new"]["label"] != "WITHIN SHARE")
    ok.append(not j["arms"]["sxa_v"]["new"]["chat_ok"])                                   # 40% of the new panel's passes lost: the gate fails there
    # the new panel invalid: no stage-1 label, the wide reading stands
    ok.append("ci95_cluster" in j["arms"]["sxa_v"]["new"] and j["arms"]["sxa_v"]["new"]["chat_loss_at_T"] > 0)
    # a codes - m2v gap inside the data-order spread is NOT SHOWN even with a CI past zero
    j = judge({"ref": ref, "sxa_v": same, "m2v": same, "codes": worse}, {"ref": z, "sxa_v": z, "m2v": z, "codes": z}, True, True, 100.0)
    ok.append(j["codes_on_recall"]["line"] == "NOT SHOWN")
    # a degenerate rise on the new panel alone fails the gate there only
    j = judge({"ref": ref, "sxa_v": same}, {"ref": z, "sxa_v": {"wide": 0.0, "new": 0.1, "both": 0.0}}, True, True)
    ok.append(j["arms"]["sxa_v"]["wide"]["chat_ok"] and not j["arms"]["sxa_v"]["new"]["chat_ok"])
    j = judge({"ref": ref, "sxa_v": same}, {"ref": z, "sxa_v": z}, True, False)
    ok.append(j["arms"]["sxa_v"]["stage1_label"] == "NOT DECLARED" and j["arms"]["sxa_v"]["wide"]["label"] == "WITHIN SHARE"
              and j["arms"]["sxa_v"]["new"]["label"] == "VOID")
    print("selftest", "PASS" if all(ok) else "FAIL", sum(ok), "/", len(ok))
    return 0 if all(ok) else 1


# ---------------------------------------------------------------- chain

def book(phase: str, gpu: str, cpu: str, ram: str) -> None:
    lines, nl = B.read()
    a, b = B.section(lines, b"OCCUPATO")
    lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
    _, b = B.section(lines, b"OCCUPATO")
    lines.insert(b, ROW.format(pid=os.getpid(), phase=phase, gpu=gpu, cpu=cpu, ram=ram, start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
    B.write(lines, nl)


def gpu_busy() -> list[str]:
    lines, _ = B.read()
    a, b = B.section(lines, b"OCCUPATO")
    out = []
    for x in lines[a:b]:
        cols = [c.strip() for c in x.decode("utf-8", "replace").split("|")]
        if TAG not in x.decode("utf-8", "replace") and len(cols) > 6 and (cols[3].lower().startswith("si") or cols[6].lower() == "si"):
            out.append(x.decode("utf-8", "replace"))
    return out


def soft(*cmd: str) -> bool:
    """A step whose failure is an outcome, not an error (the tuning that cannot reach the band, the judging half outside it)."""
    print(">", " ".join(cmd), flush=True)
    ok = subprocess.run([sys.executable, "-I", *cmd], cwd=ROOT).returncode == 0
    print(B.stamp(), " ".join(cmd[1:]), "ok" if ok else "outcome: no valid new panel", flush=True)
    return ok


def new_panel_valid() -> bool:
    cal = json.loads(M.CAL.read_text(encoding="utf-8")) if M.CAL.exists() else {}
    return bool(cal.get("check_B", {}).get("valid"))


def chain() -> None:
    outcome = "finita con errore, macchina libera"
    try:
        # 1. the new chat panel (amendment 1, chatw): ref on A, the tuning, ref on B, then sx3+V on it (CPU)
        book("1 chat generata (solo ref, poi sx3+V)", "no", "6 thread", "~12 GB")
        X.step("benchmarks/stage3/s3g_chatw.py", "selftest")
        X.step("benchmarks/stage3/s3g_cell.py", "selftest")
        if not M.CAL.exists():
            X.step("benchmarks/stage3/s3g_chatw.py", "run-ref", "--half", "A")
            soft("benchmarks/stage3/s3g_chatw.py", "calibrate")
        cal = json.loads(M.CAL.read_text(encoding="utf-8"))
        if cal["outcome"] == "PANEL WRITTEN" and "check_B" not in cal:
            X.step("benchmarks/stage3/s3g_chatw.py", "run-ref", "--half", "B")
            soft("benchmarks/stage3/s3g_chatw.py", "check-b")
        if new_panel_valid() and not (M.SC / f"sxa_v_{M.PANEL}.json").exists():
            X.step("benchmarks/stage3/s3g_cell.py", "run", "--arm", "sxa_v", "--family", "m")
            X.step("benchmarks/stage3/s3g_cell.py", "score", "--arm", "sxa_v")
        # 2. the GPU: planted control, pick, both trainings, exports and their checks
        t0 = time.time()
        while gpu_busy():
            if time.time() - t0 > 7 * 24 * 3600:
                raise SystemExit("gave up after 7 days: the GPU stays booked")
            book("in attesa della GPU", "no", "-", "-")
            print(B.stamp(), "waiting for the GPU:", gpu_busy()[0][:120], flush=True)
            time.sleep(900)
        book("2 addestramento (GPU)", "si, 3060", "1 thread", "~20 GB + memoria GPU condivisa fino a ~19 GB visti (tetto del driver: meta della RAM)")
        TR.mkdir(parents=True, exist_ok=True)
        if not (R / "s3g_pick.json").exists():          # the pick, with m2v at the same length as its baseline
            X.step("benchmarks/stage3/s3g_train.py", "--pick", "--out", str(TR), "--json", str(R / "s3g_pick.json"))
        pick = json.loads((R / "s3g_pick.json").read_text(encoding="utf-8"))
        if pick["pick_minus_m2v_top1"] > 0 and not (R / "s3g_plant.json").exists():     # the planted control at the picked LC
            X.step("benchmarks/stage3/s3g_train.py", "--plant", "--lc", str(pick["pick"]), "--out", str(TR / "plant"), "--json", str(R / "s3g_plant.json"))
        arms = trained("x")
        for arm in arms:
            if not (R / f"s3g_train_{arm}.json").exists():
                extra = ["--lc", str(pick["pick"])] if arm == "codes" else []
                X.step("benchmarks/stage3/s3g_train.py", "--arm", arm, "--out", str(TR / arm), "--json", str(R / f"s3g_train_{arm}.json"), *extra)
            if not (R / f"s3g_export_{arm}.json").exists():
                X.step("benchmarks/stage3/s3g_train.py", "--export", "--arm", arm, "--out", str(TR / arm), "--gguf", str(FILES[arm]),
                       "--json", str(R / f"s3g_export_{arm}.json"))
            if not (R / f"s3g_export_check_{arm}.json").exists():
                X.step("benchmarks/stage3/s3g_train.py", "--export-check", "--gguf", str(FILES[arm]), "--train-json", str(R / f"s3g_train_{arm}.json"),
                       "--json", str(R / f"s3g_export_check_{arm}.json"))
        # 3. the panels of the trained arms (CPU)
        book("3 pannelli dei bracci addestrati", "no", "6 thread", "~30 GB")
        new_ok = new_panel_valid()
        if not (X.SCORES / f"{NAME['m2v2']}_recall.json").exists():
            X.step("benchmarks/stage3/s3g_cell.py", "run", "--arm", "m2v2", "--family", "recall")
            X.step("benchmarks/stage3/s3g_cell.py", "score", "--arm", "m2v2")
        for arm in [x for x in arms if x != "m2v2"]:
            if not (X.SCORES / f"{NAME[arm]}.json").exists():
                X.step("benchmarks/stage3/s3g_cell.py", "run", "--arm", arm, "--family", "old")
                X.step("benchmarks/stage3/s3g_cell.py", "run", "--arm", arm, "--family", "x")
                if new_ok:
                    X.step("benchmarks/stage3/s3g_cell.py", "run", "--arm", arm, "--family", "m")
                X.step("benchmarks/stage3/s3g_cell.py", "score", "--arm", arm)
        X.step("benchmarks/stage3/s3g_cell.py", "verdict", "--json", str(R / "s3g_verdict.json"))
        outcome = "finita, macchina libera"
    finally:
        lines, nl = B.read()
        a, b = B.section(lines, b"OCCUPATO")
        lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
        a, _ = B.section(lines, b"Storico (ultime righe)")
        lines.insert(a, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3G em. 1 (s3g_cell.py chain) | {outcome} |".encode("utf-8"))
        B.write(lines, nl)
        print(B.stamp(), "S3G DONE", outcome, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "verdict", "selftest", "chain"))
    ap.add_argument("--arm", choices=("sxa_v", "m2v", "m2v2", "codes"))
    ap.add_argument("--family", choices=("old", "x", "m", "recall"))
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a.arm, a.family)
    if a.cmd == "score":
        score(a.arm)
        return 0
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "chain":
        chain()
        return 0
    out = verdict()
    a.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
