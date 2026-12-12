"""Stage 3, S3F: stage 1's chat and gsm8k panels widened, Ling-mini, CPU only.  Is the label's width quality, or the 40 chat items?

S3E found that resampling the 40-item chat panel alone gives 83% of the variance of sx3's overall delta, and V's overall loss sat on the two
small panels (chat 40, gsm8k 100).  This cell adds items to those two panels only and re-reads four arms on them:
    chat    the frozen 40 (a4_chat_panel_v1.json) plus 360 new items (a4_chat_panel_v2_ext.json: 180 IT, 180 EN, 7 categories), written
            before any arm ran on them; the same pass rule (keyword, language, end on a stop ID within 256 tokens)
    gsm8k   the first 100 of GSM8K's test file plus the next 400 in file order (items 100-499)
Only the new items run; the old items' outputs and scores are stage 1's and S3E's, unchanged.  Arms: ref (stage 1's reference, P0 with no
hook mode), sx3, sxa_v (sx3 with P0's V rows) and sxa_all (sx3 with all of P0's attention), each exactly as in its own cell.

build    writes the new inputs (chatx, gsm8kx) with A4's renderer, after checking it reproduces A4's own first and last chat and gsm8k lines
verdict  numbers and labels, chosen by nothing else (paired bootstrap, stage 1's seed and draws, on the widened panels):
    per arm: stage 1's label; the chat gate as a share (chat pass rate >= ref's - 10 points, the old 4 of 40) and degenerate answers as a
    share (<= ref's + 3 of 140 outputs); the point the label needs at the arm's own width, and with the chat panel held fixed (an infinite
    chat panel: the most widening can give); V against sx3 on chat (COSTS CHAT / KEEPS CHAT / NOT SHOWN) and on gsm8k
    trivial control: each response scored against another item's keywords (gsm8k: answer) must pass <= 5% for ref, else VOID
    VOID if a pin differs, an input differs from its manifest, a panel is not COMPLETE, or a CONFIG / MIX / MOE line does not confirm the arm
desk     today's data only, no run: the needed point projected at 400 chat and 500 gsm8k items and with an infinite chat panel; and the
         recall levers that fit the margin on flash (V, the organ codes, k = 5, more precise slot copies), in ms and GB, summed

Usage: python -I benchmarks/stage3/s3f_panels.py build --json benchmarks/stage3/results/s3f_inputs.json
       python -I benchmarks/stage3/s3f_panels.py desk --json benchmarks/stage3/results/s3f_desk.json
       python -I benchmarks/stage3/s3f_panels.py selftest
       python -I benchmarks/stage3/s3f_panels.py chain        (books the machine, runs and scores each arm's new items, then the verdict)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE.parent / "chatbot50", HERE.parent / "stage1", HERE.parent / "stage2", HERE):
    sys.path.insert(0, str(p))
import s2n_exact as X  # noqa: E402
import s1_run as S1  # noqa: E402
import s3c_chain as B  # noqa: E402
import c50_a4_checks as A4  # noqa: E402

R = HERE / "results"
V1 = ROOT / "benchmarks" / "chatbot50" / "a4_chat_panel_v1.json"
EXT = ROOT / "benchmarks" / "chatbot50" / "a4_chat_panel_v2_ext.json"
D = Path("E:/SiliconLLM_Artifacts/stage3/s3f")
INP, WORK, SC = D / "inputs", D / "work", D / "scores"
RUN = R / "s3f_run.json"
OLD_A4 = Path(X.A4)
INPUTS_SHA = "aab7f9960eecbd0e9a2617f3ca6b71d9ca6944a6991cc29a484bb72836fc414a"                          # manifest.json's sha256 after build, registered with the protocol
GSM_FROM, GSM_TO = 100, 500
ARMS = ("ref", "sx3", "sxa_v", "sxa_all")
JUDGED = tuple(X.JUDGED)
S3A = json.loads((R / "s3a_export.json").read_text(encoding="utf-8"))
COPY, COPY_SHA = Path(S3A["copy"]), S3A["copy_sha256"]
S3E_EX = json.loads((R / "s3e_export.json").read_text(encoding="utf-8"))
HOOKED = {"sx3": (X.MODEL, X.MODEL_SHA),
          "sxa_v": (Path(S3E_EX["arms"]["sxa_v"]["out"]), S3E_EX["arms"]["sxa_v"]["out_sha256"]),
          "sxa_all": (Path(S3E_EX["arms"]["sxa_all"]["out"]), S3E_EX["arms"]["sxa_all"]["out_sha256"])}
PANELS_X = [("chatx", "x", "generate", ["--max-new", "256"]), ("gsm8kx", "x", "generate", ["--max-new", "384"])]
CHAT_SHARE = 4 / 40                      # stage 1's gate (chat >= ref - 4 of 40) as a share
DEGEN_SHARE = 3 / 140                    # stage 1's gate (degenerate <= ref + 3 of 140 chat and gsm8k outputs) as a share
SHUFFLE_MAX = 0.05
BUDGET = 5.0
TAG = "S3F"
ROW = ("| {pid} | SiliconLLM, tappa 3 S3F: pannelli chat e gsm8k allargati su mini (s3f_panels.py) | no | 6 thread | ~30 GB | no | {start} "
       "| ~15-20 h | qualita, non tempi; log C:/SiliconLLM_fast/s3f.out.log |")


def sha256(p: Path) -> str:
    return S1.sha256(p)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def kw_hit(keys: list[str], text: str) -> bool:
    t = A4.fold(text)
    return any(re.search(r"(?<!\w)" + re.escape(A4.fold(k)) + r"(?!\w)", t) for k in keys)


# ---------------------------------------------------------------- build

def check_items(v1: list[dict], ext: list[dict]) -> list[str]:
    bad = []
    ids = [x["id"] for x in v1 + ext]
    if len(set(ids)) != len(ids):
        bad.append("ids repeat")
    ps = [A4.fold(x["prompt"]) for x in v1 + ext]
    if len(set(ps)) != len(ps):
        bad.append("prompts repeat")
    if sum(x["lang"] == "it" for x in ext) != 180 or sum(x["lang"] == "en" for x in ext) != 180:
        bad.append("not 180 IT and 180 EN")
    bad += [f"{x['id']}: a keyword sits in its own prompt" for x in ext if kw_hit(x["must_contain_any"], x["prompt"])]
    return bad


def build() -> dict:
    import pyarrow.parquet as pq       # only the build reads GSM8K's parquet
    import c50_a4_tasks as T
    p = T.PATHS["gsm8k_test.parquet"]
    if sha_bytes(p.read_bytes()) != T.PINNED["gsm8k_test.parquet"]:
        raise SystemExit("gsm8k_test.parquet differs from its pin")
    tok = T.Tokenizer.from_file(str(T.SRC / "tokenizer.json"))
    cfg = json.loads((T.SRC / "tokenizer_config.json").read_text(encoding="utf-8"))
    template = T.ImmutableSandboxedEnvironment(trim_blocks=False, lstrip_blocks=False).from_string(cfg["chat_template"])

    def chat(user: str) -> list[int]:
        text = template.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True, tools=None)
        return tok.encode(text, add_special_tokens=False).ids

    v1 = json.loads(V1.read_text(encoding="utf-8"))["items"]
    ext = json.loads(EXT.read_text(encoding="utf-8"))["items"]
    gsm = pq.read_table(p).to_pylist()
    old_chat = (OLD_A4 / "chat.tsv").read_text(encoding="ascii").splitlines()
    old_gsm = (OLD_A4 / "gsm8k.tsv").read_text(encoding="ascii").splitlines()
    same = {f"chat {i}": ",".join(map(str, chat(v1[i]["prompt"]))) == old_chat[i].split("\t")[1] for i in (0, len(v1) - 1)}
    same |= {f"gsm8k {i}": ",".join(map(str, chat(gsm[i]["question"] + T.GSM8K_SUFFIX))) == old_gsm[i].split("\t")[1] for i in (0, GSM_FROM - 1)}
    bad = check_items(v1, ext)
    if not all(same.values()) or bad:
        raise SystemExit(f"build refused: renderer reproduces A4 {same}; items {bad}")
    INP.mkdir(parents=True, exist_ok=True)
    man = {"cell": "S3F inputs", "chat_ext_sha256": sha256(EXT), "chat_v1_sha256": sha256(V1), "gsm8k_source_sha256": T.PINNED["gsm8k_test.parquet"],
           "gsm8k_items": [GSM_FROM, GSM_TO], "renderer_reproduces_a4": same, "files": {}}

    def write(name: str, lines: list[str], meta: list[dict]) -> None:
        data = "".join(lines).encode("ascii")
        mdata = "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta).encode("utf-8")
        (INP / f"{name}.tsv").write_bytes(data)
        (INP / f"{name}_meta.jsonl").write_bytes(mdata)
        man["files"][name] = {"tsv_sha256": sha_bytes(data), "meta_sha256": sha_bytes(mdata), "lines": len(lines), "items": len(meta)}

    lines, meta = [], []
    for i, x in enumerate(ext):
        ids = chat(x["prompt"])
        lines.append(f"{i}\t{','.join(map(str, ids))}\n")
        meta.append({"item": i, **x, "prompt_tokens": len(ids)})
    write("chatx", lines, meta)
    lines, meta = [], []
    for j, g in enumerate(gsm[GSM_FROM:GSM_TO]):
        ids = chat(g["question"] + T.GSM8K_SUFFIX)
        lines.append(f"{j}\t{','.join(map(str, ids))}\n")
        meta.append({"item": j, "source_index": GSM_FROM + j, "answer": g["answer"].split("####")[-1].strip().replace(",", ""), "prompt_tokens": len(ids)})
    write("gsm8kx", lines, meta)
    (INP / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {**man, "manifest_sha256": sha256(INP / "manifest.json")}


# ---------------------------------------------------------------- run and score

def run_ref() -> int:
    if sha256(S1.MODEL[0]) != S1.MODEL[1]:
        raise SystemExit("ref's model differs from its pin")
    report = json.loads(RUN.read_text(encoding="utf-8"))
    if report.setdefault("inputs_manifest_sha256", {"x": S1.check_inputs(INP)}) != {"x": S1.check_inputs(INP)}:
        raise SystemExit("inputs changed since the run began")
    rec = report["arms"].setdefault("ref", {"panels": {}, "model": str(S1.MODEL[0]), "model_sha256": S1.MODEL[1], "mode": "none"})
    (WORK / "ref").mkdir(parents=True, exist_ok=True)
    exe = S1.HERE / "bin" / "s1_llama_generate_avx2.exe"
    for panel, src, tool, extra in PANELS_X:
        if rec["panels"].get(panel, {}).get("status") == "COMPLETE":
            continue
        cmd = [str(exe), "--model", str(S1.MODEL[0]), "--prompts", str(INP / f"{panel}.tsv"), "--out", str(WORK / "ref" / panel),
               "--threads", "6", "--ubatch", "512", "--max-projected-s", str(X.GUARD_S)] + extra + S1.moe_args("ref") + ["--stop", S1.STOP]
        r = X.launch(cmd, [])
        ok = r["status"] == "COMPLETE" and len(r["moe"]) == 1 and S1.confirms("ref", tool, r["config"][0], r["moe"][0])
        r["status"] = "COMPLETE" if ok else "STOPPED: CONFIG/MOE does not confirm ref"
        rec["panels"][panel] = r
        RUN.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print("ref", panel, r["status"], r["wall_s"], flush=True)
        if not ok:
            return 1
    return 0


def run(arm: str) -> int:
    if not RUN.exists():
        RUN.write_text(json.dumps({"cell": "S3F", "arms": {}}, indent=1) + "\n", encoding="utf-8")
    X.INPUTS, X.WORK, X.PANELS = {"x": INP}, WORK, PANELS_X
    if arm == "ref":
        return run_ref()
    X.MODEL, X.MODEL_SHA = HOOKED[arm]
    X.P0, X.P0_SHA, X.ARMS = COPY, COPY_SHA, {arm: "1-19"}
    return X.run(arm, RUN)


def meta(panel: str) -> list[dict]:
    return [json.loads(x) for x in (INP / f"{panel}_meta.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def score(arm: str) -> dict:
    tok = A4.Tokenizer.from_file(A4.TOKENIZER)
    res, deg, outs = {"arm": arm}, 0, 0
    for panel in ("chatx", "gsm8kx"):
        rows = A4.gen_rows(WORK / arm, panel)
        items = []
        for m in meta(panel):
            r = rows[m["item"]]
            text = A4.decode(tok, r["gen"])
            deg += int(A4.rollout_flags(r["gen"])["degenerate"])
            outs += 1
            if panel == "chatx":
                c = A4.chat_check(m, text, r["stop"] == "EOS")
                items.append({"item": m["item"], "id": m["id"], "lang": m["lang"], "cat": m["cat"], **c, "correct": c["pass"], "text": text})
            else:
                got = A4.gsm8k_answer(text)
                items.append({"item": m["item"], "answer": m["answer"], "got": got, "correct": A4.num_equal(got, m["answer"]), "text": text})
        res[panel] = {"items": items, "correct": sum(i["correct"] for i in items), "n": len(items)}
    res["degenerate"], res["outputs"] = deg, outs
    SC.mkdir(parents=True, exist_ok=True)
    (SC / f"{arm}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


# ---------------------------------------------------------------- judging

def shuffled(items: list[dict], keys: list, panel: str) -> float:
    """Each response scored against the item n/2 away: a check that passes on that is not item-specific."""
    n = len(items)
    hits = 0
    for i, it in enumerate(items):
        k = keys[(i + n // 2) % n]
        hits += kw_hit(k, it["text"]) if panel == "chatx" else A4.num_equal(it["got"], k)
    return hits / n


def clusters(cats: list[str]) -> list[np.ndarray]:
    """Chat clusters: each old item alone; new items by (language, category)."""
    out, groups = [], {}
    for i, c in enumerate(cats):
        if c is None:
            out.append(np.array([i]))
        else:
            groups.setdefault(c, []).append(i)
    return out + [np.array(v) for v in groups.values()]


def judge(wide: dict, deg: dict, outs: int, cats: list, valid: bool, ctrl: dict, lever: dict) -> dict:
    n = {p: len(wide["ref"][p]) for p in JUDGED}
    for x in ARMS:
        if {p: len(wide[x][p]) for p in JUDGED} != n:
            raise SystemExit(f"{x} does not score the same items as ref")
    cl = clusters(cats)
    rng = np.random.default_rng(X.SEED)
    names = ARMS[1:]
    b = {(k, x): [] for k in ("d", "inf", "clu") for x in names}
    bv = {"chat": [], "gsm8k": []}
    for _ in range(X.DRAWS):
        idx = {p: rng.integers(0, n[p], n[p]) for p in JUDGED}
        inf = dict(idx, chat=np.arange(n["chat"]))
        clu = dict(idx, chat=np.concatenate([cl[j] for j in rng.integers(0, len(cl), len(cl))]))
        r = {k: X.points(wide["ref"], ix) for k, ix in (("d", idx), ("inf", inf), ("clu", clu))}
        for x in names:
            for k, ix in (("d", idx), ("inf", inf), ("clu", clu)):
                b[(k, x)].append(X.points(wide[x], ix) - r[k])
        for p in bv:
            bv[p].append(100.0 * (wide["sxa_v"][p][idx[p]].mean() - wide["sx3"][p][idx[p]].mean()))
    a = {x: X.points(wide[x]) for x in ARMS}
    rate = {x: float(wide[x]["chat"].mean()) for x in ARMS}
    drate = {x: deg[x] / outs for x in ARMS}
    out = {"valid": valid, "controls": ctrl, "n": n, "chat_rate": rate, "degenerate_rate": drate, "arms": {}}
    for x in names:
        c, ci_inf, ci_clu = (X.ci(b[(k, x)]) for k in ("d", "inf", "clu"))
        delta = a[x] - a["ref"]
        lab = X.label(c) if valid else "VOID"
        chat_ok = rate[x] >= rate["ref"] - CHAT_SHARE - 1e-12 and drate[x] <= drate["ref"] + DEGEN_SHARE + 1e-12
        out["arms"][x] = {"delta": delta, "ci95": c, "label": lab, "chat_ok": chat_ok,
                          "fits": lab in ("WITHIN SHARE", "WITHIN BUDGET") and chat_ok,
                          "panels": {p: 100.0 * float(wide[x][p].mean()) for p in JUDGED},
                          "point_label_needs": -BUDGET + (delta - c[0]),
                          "point_label_needs_infinite_chat": -BUDGET + (delta - ci_inf[0]),
                          "ci95_chat_clustered": ci_clu, "label_chat_clustered": X.label(ci_clu) if valid else "VOID"}
    cv, gv = X.ci(bv["chat"]), X.ci(bv["gsm8k"])
    out["v_on_chat"] = {"diff_points": 100.0 * (rate["sxa_v"] - rate["sx3"]), "ci95": cv,
                        "line": "COSTS CHAT" if cv[1] < 0 else "KEEPS CHAT" if cv[0] > -100.0 * CHAT_SHARE else "NOT SHOWN"}
    out["v_on_gsm8k"] = {"diff_points": 100.0 * float(wide["sxa_v"]["gsm8k"].mean() - wide["sx3"]["gsm8k"].mean()), "ci95": gv,
                         "line": "COSTS GSM8K" if gv[1] < 0 else "NOT SHOWN"}
    v = out["arms"]["sxa_v"]
    out["thesis"] = {"sx3_v_codes_top": v["delta"] + lever["codes_top_overall"],
                     "sx3_v_codes_top_iq3k_ceiling": v["delta"] + lever["codes_top_overall"] + lever["iq3k_ceiling_overall"],
                     "needs": v["point_label_needs"], "needs_infinite_chat": v["point_label_needs_infinite_chat"]}
    out["thesis"]["reaches"] = {k: out["thesis"][k] >= v["point_label_needs"] for k in ("sx3_v_codes_top", "sx3_v_codes_top_iq3k_ceiling")}
    return out


LEVER = {"codes_top_overall": 2.5 / 3, "iq3k_ceiling_overall": (9.25 - 7.583333) / 3}   # codes desk; sx19 - sx3 on recall (S3A)


def verdict() -> dict:
    old = {x: {p: X.vec(json.loads((X.SCORES / f"{x}.json").read_text(encoding="utf-8")), p) for p in JUDGED} for x in ARMS}
    new = {x: json.loads((SC / f"{x}.json").read_text(encoding="utf-8")) for x in ARMS}
    wide = {}
    for x in ARMS:
        wide[x] = dict(old[x])
        wide[x]["chat"] = np.concatenate([old[x]["chat"], np.array([bool(i["correct"]) for i in new[x]["chatx"]["items"]])])
        wide[x]["gsm8k"] = np.concatenate([old[x]["gsm8k"], np.array([bool(i["correct"]) for i in new[x]["gsm8kx"]["items"]])])
    deg = {x: X.degenerate_count(X.WORK / x) + new[x]["degenerate"] for x in ARMS}
    outs = 140 + new["ref"]["outputs"]
    cm, gm = meta("chatx"), meta("gsm8kx")
    ctrl = {"chat_shuffled_ref": shuffled(new["ref"]["chatx"]["items"], [m["must_contain_any"] for m in cm], "chatx"),
            "gsm8k_shuffled_ref": shuffled(new["ref"]["gsm8kx"]["items"], [m["answer"] for m in gm], "gsm8kx"),
            "ref_new_chat_rate": new["ref"]["chatx"]["correct"] / new["ref"]["chatx"]["n"],
            "ref_old_chat_rate": float(old["ref"]["chat"].mean()),
            "ref_new_gsm8k_rate": new["ref"]["gsm8kx"]["correct"] / new["ref"]["gsm8kx"]["n"]}
    ctrl["shuffle_ok"] = ctrl["chat_shuffled_ref"] <= SHUFFLE_MAX and ctrl["gsm8k_shuffled_ref"] <= SHUFFLE_MAX
    ru = json.loads(RUN.read_text(encoding="utf-8"))
    man_ok = S1.check_inputs(INP) == INPUTS_SHA and ru.get("inputs_manifest_sha256") == {"x": INPUTS_SHA}
    ok = man_ok and ctrl["shuffle_ok"]
    for x in ARMS:
        p = ru["arms"].get(x, {}).get("panels", {})
        ok = ok and all(p.get(y[0], {}).get("status") == "COMPLETE" for y in PANELS_X)
        if x != "ref":
            ok = ok and ru["arms"][x].get("model_sha256") == HOOKED[x][1] and ru["arms"][x].get("p0_sha256") == COPY_SHA
            ok = ok and all(f"exact_from={COPY} " in p[y[0]]["config"][0] and f"model={HOOKED[x][0]} " in p[y[0]]["config"][0] for y in PANELS_X)
    cats = [None] * len(old["ref"]["chat"]) + [f"{m['lang']}-{m['cat']}" for m in cm]
    return judge(wide, deg, outs, cats, bool(ok), ctrl, LEVER)


# ---------------------------------------------------------------- desk (no run)

# flash, today's rows (s3d_bw_verdict.json): E1 = 4 bal experts, E1s = 3 bal + the IQ3_KS slot
E1, E1S, RATE_E1, RATE_E1S, RATE_DESK = 10.491, 11.891, 38.44, 38.54, 32.0
LINE, T1_TODAY, T1_S3D = 40.49, 37.139, 37.767
IQ3KS_BPW, IQ3K_BPW = 3.1875, 3.4375
RAM_SX3 = 66.50                                       # GB on flash with the IQ3_KS copy (s2_close_desk.json)


def levers() -> dict:
    bal = E1 / 4
    slot = E1S - 3 * bal
    per_bpw = slot / IQ3KS_BPW
    resc = RATE_DESK / RATE_E1S
    s3e = json.loads((R / "s3e_desk.json").read_text(encoding="utf-8"))["rows"]["sxa_v"]
    rows = {
        "V stored (S3E)": {"ms": s3e["ms_measured_rate"], "ms_desk": s3e["ms_desk"], "gb": s3e["added_mb"] / 1e3,
                           "recall": 2.75, "recall_kind": "measured on mini, BUYS [+1.00, +4.50]"},
        "organ codes": {"ms": 0.0, "ms_desk": 0.0, "gb": 0.0, "recall": 2.5,
                        "recall_kind": "desk top (codes page); storing all of attention returned +2.58, V alone +2.75"},
        "k = 5": {"ms": bal, "ms_desk": bal * RATE_E1 / RATE_DESK, "gb": 0.0, "recall": 1.58,
                  "recall_kind": "ceiling: top4dm16's whole recall loss against ref (k = 8)"},
        "slot copy IQ3_K (3.44 bpw)": {"ms": (IQ3K_BPW - IQ3KS_BPW) * per_bpw, "ms_desk": 1.80 - 1.42, "gb": 69.6 - RAM_SX3, "recall": 1.67,
                                       "recall_kind": "ceiling: sx19 - sx3 (the stored copy's recall); IQ3_K's own not measured"},
        "slot copy R-split (bal + 2.125 bpw)": {"ms": (3.24 - 1.42) * resc, "ms_desk": 3.24 - 1.42, "gb": 53.21 - RAM_SX3, "recall": 0.58,
                                                "recall_kind": "measured on mini (S3B), NOT SHOWN over sx3; needs a kernel of our own"},
        "slot copy stored Q4_K_M": {"ms": (3.92 - 1.42) * resc, "ms_desk": 3.92 - 1.42, "gb": 87.01 - RAM_SX3, "recall": 1.67,
                                    "recall_kind": "measured on mini (sx19 - sx3); 87 GB does not fit 72"},
    }
    for r in rows.values():
        r["ms"], r["ms_desk"], r["gb"] = round(r["ms"], 3), round(r["ms_desk"], 3), round(r["gb"], 3)
    combos = {"V + codes": ["V stored (S3E)", "organ codes"],
              "V + codes + IQ3_K": ["V stored (S3E)", "organ codes", "slot copy IQ3_K (3.44 bpw)"],
              "V + codes + k = 5": ["V stored (S3E)", "organ codes", "k = 5"],
              "V + codes + IQ3_K + k = 5": ["V stored (S3E)", "organ codes", "slot copy IQ3_K (3.44 bpw)", "k = 5"],
              "V + codes + R-split": ["V stored (S3E)", "organ codes", "slot copy R-split (bal + 2.125 bpw)"],
              "codes + k = 5 (no V)": ["organ codes", "k = 5"]}
    sums = {}
    for k, parts in combos.items():
        ms = sum(rows[p]["ms"] for p in parts)
        msd = sum(rows[p]["ms_desk"] for p in parts)
        gb = RAM_SX3 + sum(rows[p]["gb"] for p in parts)
        rec = sum(rows[p]["recall"] for p in parts)
        sums[k] = {"ms": round(ms, 3), "margin_left_today": round(LINE - T1_TODAY - ms, 3), "margin_left_s3d_desk": round(LINE - T1_S3D - msd, 3),
                   "ram_gb": round(gb, 2), "fits_ram_72": gb <= 72.0, "recall_at_ceilings": round(rec, 2),
                   "point_recall_route": round(-4.293860 + rec / 3, 2)}
    return {"note": "DESK-MODEL, Ling-flash, k = 4 unless named: ms at today's measured rows (E1, E1s), and on the desk at 32 GB/s against "
                    "S3D's step; recall at each lever's ceiling or measured value, summed as if they did not overlap (an upper bound); the "
                    "point moves sx3's -4.29 by recall / 3 only, other panels held",
            "rows": rows, "combos": sums, "bal_expert_ms": round(bal, 3), "slot_iq3ks_ms": round(slot, 3), "ms_per_bpw_slot": round(per_bpw, 4)}


def projection() -> dict:
    """The needed point at other panel sizes, from today's items: per-panel bootstrap variance, scaled by n_old / n_new."""
    names = ("ref", "sx3", "sxa_v", "sxa_all")
    arms = {x: {p: X.vec(json.loads((X.SCORES / f"{x}.json").read_text(encoding="utf-8")), p) for p in JUDGED} for x in names}
    n = {p: len(arms["ref"][p]) for p in JUDGED}
    out = {}
    for x in names[1:]:
        var = {}
        for p in JUDGED:
            rng = np.random.default_rng(X.SEED)
            d = []
            for _ in range(2000):
                idx = {q: (rng.integers(0, n[q], n[q]) if q == p else np.arange(n[q])) for q in JUDGED}
                d.append(X.points(arms[x], idx) - X.points(arms["ref"], idx))
            var[p] = float(np.var(d))
        delta = X.points(arms[x]) - X.points(arms["ref"])

        def need(scale: dict) -> float:
            return round(-BUDGET + 1.96 * float(np.sqrt(sum(var[p] * scale.get(p, 1.0) for p in JUDGED))), 2)
        out[x] = {"delta": round(delta, 2), "var_share_chat": round(var["chat"] / sum(var.values()), 3),
                  "needs_today_normal": need({}), "needs_chat400_gsm500": need({"chat": 40 / 400, "gsm8k": 100 / 500}),
                  "needs_infinite_chat_gsm500": need({"chat": 0.0, "gsm8k": 100 / 500}),
                  "needs_infinite_chat_gsm100": need({"chat": 0.0})}
    return out


def desk() -> dict:
    return {"projection": projection(), "levers": levers()}


# ---------------------------------------------------------------- selftest

def selftest() -> int:
    rng = np.random.default_rng(5)
    size = {"nq": 600, "tqa": 600, "gsm8k": 500, "arc": 600, "mmlu": 570, "chat": 400}
    base = {p: rng.random(k) < 0.6 for p, k in size.items()}

    def drop(v, share, panels):
        out = {}
        for p, x in v.items():
            x = x.copy()
            if p in panels:
                x[(rng.random(len(x)) < share) & x] = False
            out[p] = x
        return out
    cats = [None] * 40 + [f"c{i % 14}" for i in range(360)]
    ok_ctrl = {"shuffle_ok": True}
    cases = []
    # 1: identical arms -> WITHIN SHARE, gate passes, V KEEPS CHAT
    w = {x: {p: v.copy() for p, v in base.items()} for x in ARMS}
    o = judge(w, {x: 0 for x in ARMS}, 900, cats, True, ok_ctrl, LEVER)
    cases += [(o["arms"]["sx3"]["label"], "WITHIN SHARE"), (o["arms"]["sx3"]["chat_ok"], True), (o["v_on_chat"]["line"], "KEEPS CHAT")]
    # 2: V drops 30% of its chat passes (about 18 points) -> COSTS CHAT and fails the gate
    w2 = dict(w, sxa_v=drop(base, 0.30, {"chat"}))
    o2 = judge(w2, {x: 0 for x in ARMS}, 900, cats, True, ok_ctrl, LEVER)
    cases += [(o2["v_on_chat"]["line"], "COSTS CHAT"), (o2["arms"]["sxa_v"]["chat_ok"], False)]
    # 3: the gate is a share: 9 points under ref passes, 11 fails
    for pts, want in ((0.09, True), (0.11, False)):
        v = dict(w["sx3"])
        c = base["chat"].copy()
        k = int(round(pts * 400))
        c[np.flatnonzero(c)[:k]] = False
        v["chat"] = c
        o3 = judge(dict(w, sx3=v), {x: 0 for x in ARMS}, 900, cats, True, ok_ctrl, LEVER)
        cases.append((o3["arms"]["sx3"]["chat_ok"], want))
    # 4: degenerate share: ref 0, arm 19 of 900 (2.1%) passes, 21 fails
    for dn, want in ((19, True), (21, False)):
        o4 = judge(w, dict({x: 0 for x in ARMS}, sx3=dn), 900, cats, True, ok_ctrl, LEVER)
        cases.append((o4["arms"]["sx3"]["chat_ok"], want))
    # 5: an infinite chat panel never needs a lower point than the finite one
    w5 = dict(w, sx3=drop(base, 0.08, set(JUDGED)))
    o5 = judge(w5, {x: 0 for x in ARMS}, 900, cats, True, ok_ctrl, LEVER)
    cases.append((o5["arms"]["sx3"]["point_label_needs_infinite_chat"] <= o5["arms"]["sx3"]["point_label_needs"] + 1e-9, True))
    # 6: VOID propagates
    o6 = judge(w5, {x: 0 for x in ARMS}, 900, cats, False, ok_ctrl, LEVER)
    cases.append((o6["arms"]["sx3"]["label"], "VOID"))
    # 7: the trivial control on the real items: answers naming each item's first keyword pass, scored against another item they must not
    ext = json.loads(EXT.read_text(encoding="utf-8"))["items"]
    keys = [x["must_contain_any"] for x in ext]
    fake = [{"text": ("The answer is " if x["lang"] == "en" else "La risposta è ") + x["must_contain_any"][0] + "."} for x in ext]
    own = np.mean([kw_hit(k, f["text"]) for k, f in zip(keys, fake)])
    cases += [(bool(own == 1.0), True), (shuffled(fake, keys, "chatx") <= SHUFFLE_MAX, True)]
    # 8: planted generic keywords ("the", "la") must be caught by the same control
    generic = [["the", "la"]] * len(keys)
    cases.append((shuffled(fake, generic, "chatx") > SHUFFLE_MAX, True))
    # 9: the items themselves pass the build checks
    v1 = json.loads(V1.read_text(encoding="utf-8"))["items"]
    cases.append((check_items(v1, ext), []))
    bad = [i for i, (got, want) in enumerate(cases) if got != want]
    print("selftest", "PASS" if not bad else f"FAIL {bad}", len(cases))
    return 1 if bad else 0


# ---------------------------------------------------------------- chain

def chain() -> None:
    t0 = time.time()
    while True:
        lines, _ = B.read()
        a, b = B.section(lines, b"OCCUPATO")
        if not [x for x in lines[a:b] if x.strip() and TAG.encode() not in x and b"| si |" in x]:
            break
        if time.time() - t0 > 72 * 3600:
            raise SystemExit("gave up after 72 h: a benchmark holds the machine")
        print(B.stamp(), "waiting: a benchmark is running", flush=True)
        time.sleep(600)
    lines, nl = B.read()
    _, b = B.section(lines, b"OCCUPATO")
    lines.insert(b, ROW.format(pid=os.getpid(), start=time.strftime("%Y-%m-%d %H:%M")).encode("utf-8"))
    B.write(lines, nl)
    outcome = "finita con errore, macchina libera"
    try:
        if S1.check_inputs(INP) != INPUTS_SHA:
            raise SystemExit("stopped: the inputs differ from the registered manifest")
        X.step("benchmarks/stage3/s3f_panels.py", "selftest")
        for x in ARMS:
            if not (SC / f"{x}.json").exists():
                X.step("benchmarks/stage3/s3f_panels.py", "run", "--arm", x)
                X.step("benchmarks/stage3/s3f_panels.py", "score", "--arm", x)
        X.step("benchmarks/stage3/s3f_panels.py", "verdict", "--json", str(R / "s3f_verdict.json"))
        outcome = "finita, macchina libera"
    finally:
        lines, nl = B.read()
        a, b = B.section(lines, b"OCCUPATO")
        lines = lines[:a] + [x for x in lines[a:b] if TAG.encode() not in x] + lines[b:]
        a, _ = B.section(lines, b"Storico (ultime righe)")
        lines.insert(a, f"| {time.strftime('%d-%m')} | {os.getpid()} | SiliconLLM, tappa 3 S3F (s3f_panels.py, pannelli allargati) | {outcome} |".encode("utf-8"))
        B.write(lines, nl)
        print(B.stamp(), "S3F DONE", outcome, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "run", "score", "verdict", "desk", "selftest", "chain"))
    ap.add_argument("--json", type=Path)
    ap.add_argument("--arm", choices=ARMS)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "chain":
        chain()
        return 0
    if a.cmd == "run":
        return run(a.arm)
    if a.cmd == "score":
        r = score(a.arm)
        print(a.arm, "chatx", r["chatx"]["correct"], "/", r["chatx"]["n"], "gsm8kx", r["gsm8kx"]["correct"], "/", r["gsm8kx"]["n"], flush=True)
        return 0
    out = build() if a.cmd == "build" else verdict() if a.cmd == "verdict" else desk()
    a.json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
