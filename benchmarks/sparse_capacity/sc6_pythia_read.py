#!/usr/bin/env python3
# Sparse Capacity, phase 6: the reading of F6_PYTHIA.md §4 on the files of sc6_pythia.py. It applies the rule written
# before the run and chooses nothing: per model, revision and task, the score, its standard error, the reference
# (chance for (c), the floor for (b), 0 for LAMBADA and GSM8K), the margin in SE and whether it is at least 4; next to
# it the margin against the question-less control, the share of the score above chance that the control takes, and the
# step0 score. Then, for each phase 6 core, the four points (the two Pythia models that bracket its active parameters
# without embeddings, the two revisions that bracket its tokens) and each task of (b) and (c): above at all four, at
# some, at none.  -> results/sparse_capacity/f6_pythia_read.json
#   python sc6_pythia_read.py [--dir results/sparse_capacity/pythia] [--selftest]
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DIR = os.path.join(ROOT, "results", "sparse_capacity", "pythia")
OUT = os.path.join(ROOT, "results", "sparse_capacity", "f6_pythia_read.json")
SE_MIN = 4.0
SCORE = {"hellaswag": ("acc_norm", "none"), "arc_easy": ("acc_norm", "none"), "arc_challenge": ("acc_norm", "none"),
         "piqa": ("acc_norm", "none"), "sciq": ("acc_norm", "none"), "openbookqa": ("acc_norm", "none"),
         "winogrande": ("acc", "none"), "lambada_openai": ("acc", "none"), "mmlu": ("acc", "none"),
         "triviaqa": ("exact_match", "remove_whitespace"), "nq_open": ("exact_match", "remove_whitespace"),
         "gsm8k": ("exact_match", "strict-match")}
B_TASKS = ["triviaqa", "nq_open"]
C_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "sciq", "openbookqa"]
READINGS = ["mmlu", "gsm8k"]
# F6_BANK_KERNEL §6 (lever 2) and f6_bank_time.json: tokens per arm, the bankless arm at equal hours, active parameters
CORES = {"D384": dict(active=29_432_928, tokens=2.03e9, bankless_equal_hours=4.72e9),
         "D512": dict(active=60_762_848, tokens=1.24e9, bankless_equal_hours=2.75e9)}


def score(rec, task):
    m, f = SCORE[task]
    r = (rec.get("results") or {}).get(task) or (rec.get("groups") or {}).get(task) or {}
    v, se = r.get(f"{m},{f}"), r.get(f"{m}_stderr,{f}")
    return (None, None) if v is None else (float(v), float(se) if se not in (None, "N/A") else None)


def reference(rec, task):
    c = (rec.get("controls") or {}).get(task) or {}
    if task in B_TASKS:
        return c.get("floor_exact_match"), "floor"
    if task == "winogrande":
        return 0.5, "chance"
    if task in ("lambada_openai", "gsm8k"):
        return 0.0, "zero"
    return c.get("chance"), "chance"


def read_one(rec, step0):
    out = {}
    for task in SCORE:
        v, se = score(rec, task)
        ref, kind = reference(rec, task)
        row = dict(score=v, se=se, reference=ref, reference_kind=kind)
        if v is not None and ref is not None and se:
            row["margin_se"] = (v - ref) / se
            row["above"] = row["margin_se"] >= SE_MIN
        c = (rec.get("controls") or {}).get(task) or {}
        qkey = "question_less_acc_norm" if SCORE[task][0] == "acc_norm" else "question_less_acc"
        if qkey in c and v is not None and se:
            q = c[qkey]; row["question_less"] = q; row["margin_se_question_less"] = (v - q) / se
            if ref is not None and v - ref > 0:
                row["control_share_above_chance"] = max(0.0, q - ref) / (v - ref)
        if step0 is not None:
            row["step0_score"] = score(step0, task)[0]
        out[task] = row
    return out


def bracket(values, x):
    lo = max([v for v in values if v <= x], default=None)
    hi = min([v for v in values if v >= x], default=None)
    return [v for v in dict.fromkeys([lo, hi]) if v is not None]


def read(files):
    recs = {(r["model"], r["step"]): r for r in files}
    models = sorted({m for m, _ in recs}, key=lambda m: recs[(m, min(s for mm, s in recs if mm == m))]["params"]["without_embeddings"])
    table = {}
    for (m, s), r in sorted(recs.items()):
        table[f"{m}|step{s}"] = dict(model=m, step=s, tokens=r["tokens"], params=r["params"], limit=r.get("limit"),
                                     tasks=read_one(r, recs.get((m, 0))))
    cores = {}
    for core, c in CORES.items():
        size = {m: recs[(m, min(s for mm, s in recs if mm == m))]["params"]["without_embeddings"] for m in models}
        pm = bracket(list(size.values()), c["active"]); mods = [m for m in models if size[m] in pm]
        for arm, tok in (("tokens_per_arm", c["tokens"]), ("bankless_equal_hours", c["bankless_equal_hours"])):
            steps = sorted({s for _, s in recs}); toks = {s: s * 2_097_152 for s in steps}
            st = [s for s in steps if toks[s] in bracket(list(toks.values()), tok)]
            points = [(m, s) for m in mods for s in st if (m, s) in recs]
            per = {}
            for task in B_TASKS + C_TASKS + READINGS:
                ab = [table[f"{m}|step{s}"]["tasks"][task].get("above") for m, s in points]
                per[task] = "all" if ab and all(x is True for x in ab) else "none" if all(x is not True for x in ab) else "some"
            cores[f"{core}|{arm}"] = dict(tokens=tok, models=mods, steps=st, points=[f"{m}|step{s}" for m, s in points],
                                          tasks=per, b_above_somewhere=[t for t in B_TASKS if per[t] != "none"],
                                          c_above_somewhere=[t for t in C_TASKS if per[t] != "none"])
    return dict(rule=f"score - reference >= {SE_MIN} SE (F6_PYTHIA §4)", table=table, cores=cores)


def selftest():
    ok = []
    def check(name, cond):
        ok.append(bool(cond)); print(("  ok   " if cond else "  FAIL ") + name)
    def rec(model, step, wo, vals):
        res = {t: {f"{SCORE[t][0]},{SCORE[t][1]}": v, f"{SCORE[t][0]}_stderr,{SCORE[t][1]}": 0.01} for t, v in vals.items()}
        ctl = {t: dict(chance=0.25, question_less_acc=0.25, question_less_acc_norm=0.30) for t in
               ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa", "mmlu"]}
        ctl.update(triviaqa=dict(floor_exact_match=0.01), nq_open=dict(floor_exact_match=0.02))
        return dict(model=model, step=step, tokens=step * 2_097_152, params=dict(without_embeddings=wo), results=res, controls=ctl)
    base = {t: 0.25 for t in SCORE}; base.update(winogrande=0.5, lambada_openai=0.0, triviaqa=0.01, nq_open=0.02, gsm8k=0.0)
    good = dict(base, hellaswag=0.30, triviaqa=0.06, winogrande=0.53, lambada_openai=0.2)
    files = [rec(m, s, wo, base if s == 0 else good) for m, wo in (("p70", 19e6), ("p160", 85e6)) for s in (0, 512, 1000, 2000, 3000)]
    r = read(files)
    t = r["table"]["p70|step1000"]["tasks"]
    check("hellaswag 0.30 against chance 0.25 at SE 0.01: 5 SE, above", abs(t["hellaswag"]["margin_se"] - 5) < 1e-9 and t["hellaswag"]["above"])
    check("question-less acc_norm 0.30 takes the whole margin: share 1.0", abs(t["hellaswag"]["control_share_above_chance"] - 1.0) < 1e-9)
    check("winogrande 0.53 against 0.5: 3 SE, not above", abs(t["winogrande"]["margin_se"] - 3) < 1e-9 and not t["winogrande"]["above"])
    check("triviaqa 0.06 against the floor 0.01: above", t["triviaqa"]["above"])
    check("nq_open at its floor: not above", not t["nq_open"]["above"])
    check("step0 score read next to each task", t["hellaswag"]["step0_score"] == 0.25)
    c = r["cores"]["D384|tokens_per_arm"]
    check("D384 (29.4 M active) bracketed by the 19 M and 85 M models", c["models"] == ["p70", "p160"])
    check("2.03 G bracketed by steps 512 and 1,000", c["steps"] == [512, 1000])
    check("hellaswag above at all four points", c["tasks"]["hellaswag"] == "all")
    check("D384 bankless at equal hours, 4.72 G: steps 2,000 and 3,000", r["cores"]["D384|bankless_equal_hours"]["steps"] == [2000, 3000])
    files2 = [f for f in files if not (f["model"] == "p160" and f["step"] == 1000)] + [rec("p160", 1000, 85e6, base)]
    check("one point at chance: some", read(files2)["cores"]["D384|tokens_per_arm"]["tasks"]["hellaswag"] == "some")
    files3 = [f for f in files if f["step"] == 0] + [rec(m, s, wo, base) for m, wo in (("p70", 19e6), ("p160", 85e6)) for s in (512, 1000, 2000, 3000)]
    check("all at chance: none, and (c) above nowhere", read(files3)["cores"]["D384|tokens_per_arm"]["tasks"]["hellaswag"] == "none"
          and read(files3)["cores"]["D384|tokens_per_arm"]["c_above_somewhere"] == [])
    n = sum(ok); print(f"SELFTEST (sc6_pythia_read) {'PASS' if n == len(ok) else 'FAIL'} ({n}/{len(ok)})")
    return n == len(ok)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=DIR); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    files = [json.load(open(os.path.join(a.dir, f))) for f in sorted(os.listdir(a.dir)) if f.endswith(".json") and "_step" in f]
    r = read(files)
    json.dump(r, open(a.out, "w"), indent=1)
    for k, v in r["cores"].items():
        print(k, "models", v["models"], "steps", v["steps"], "(b) above somewhere", v["b_above_somewhere"], "(c) above somewhere", v["c_above_somewhere"])
        print("   ", {t: x for t, x in v["tasks"].items()})


if __name__ == "__main__":
    main()
