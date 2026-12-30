#!/usr/bin/env python3
# Sparse Capacity, phase 6: the reading of F6_PYTHIA.md §4, with the amendment of §5a, on the files of sc6_pythia.py.
# It applies the rule written before the run and chooses nothing.
#   - Per model, revision and task: the score, its standard error, the reference (the highest of the task's trivial
#     floors: chance, the best constant position, the best constant answer, a random passage word for LAMBADA, 0), the
#     margin in SE and whether it is at least 4. For the tasks with a question-less control, the paired margin against it
#     (per doc, score - control); a task above its reference but not 4 paired SE above the control is "prior only".
#     A task is measurable at a point if it is above and not prior only. The step0 score beside it.
#   - Per phase 6 core and reading: the nearest point of the registered grid (nearest model in log-parameters, nearest
#     revision in log-tokens) and the four corners that bracket it; per task: measurable, not, or missing; the corners
#     all / some / none, incomplete if a corner is missing; one-sided if the core is outside the grid; warmup-sensitive if
#     the task is not measurable at a nearest point within Pythia's warmup and is at step2000 of the same model.
#   - After the scores (not registered): the same reading without the constant-position floor on SciQ, whose gold is
#     always the last choice in lm_eval (doc_to_target: 3), so that floor is 1.0, the ceiling. lm_eval scores each
#     choice as its own continuation, so no model can use a position, except on MMLU, whose choices are the letters.
#     It is written beside the registered reading, under "after_scores", and replaces nothing.
#   -> results/sparse_capacity/f6_pythia_read.json
#   python sc6_pythia_read.py [--dir results/sparse_capacity/pythia] [--selftest]
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DIR = os.path.join(ROOT, "results", "sparse_capacity", "pythia")
OUT = os.path.join(ROOT, "results", "sparse_capacity", "f6_pythia_read.json")
SE_MIN = 4.0
TOK_PER_STEP = 2_097_152
WARMUP_STEPS = 1430          # Pythia configs: "warmup": 0.01 of "train-iters": 143000 (GPT-NeoX: share of the iterations)
SCORE = {"hellaswag": ("acc_norm", "none"), "arc_easy": ("acc_norm", "none"), "arc_challenge": ("acc_norm", "none"),
         "piqa": ("acc_norm", "none"), "sciq": ("acc_norm", "none"), "openbookqa": ("acc_norm", "none"),
         "winogrande": ("acc", "none"), "lambada_openai": ("acc", "none"), "mmlu": ("acc", "none"),
         "triviaqa": ("exact_match", "remove_whitespace"), "nq_open": ("exact_match", "remove_whitespace"),
         "gsm8k": ("exact_match", "strict-match")}
B_TASKS = ["triviaqa", "nq_open"]
C_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "sciq", "openbookqa"]
READINGS = ["mmlu", "gsm8k"]
QL_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa", "mmlu"]   # with a question-less control
# The registered grid: parameters without the two embedding matrices (from the configs, meta device, 2026-12-30), and
# the revisions of each model (sc6_pythia.py PLAN)
MODELS = {"pythia-70m": 18_915_328, "pythia-160m": 85_056_000, "pythia-410m": 302_311_424}
STEPS = {"pythia-70m": [0, 256, 512, 1000, 2000, 3000], "pythia-160m": [0, 256, 512, 1000, 2000, 3000],
         "pythia-410m": [0, 256, 512, 1000]}
# F6_BANK_KERNEL §6 (lever 2) and f6_bank_time.json: tokens per arm, the bankless arm at equal hours, parameters
CORES = {"D384": dict(active=29_432_928, small_bank_total=200_481_888, bankless=28_879_008, tokens=2.03e9,
                      bankless_equal_hours=4.72e9),
         "D512": dict(active=60_762_848, small_bank_total=325_004_000, bankless=59_901_536, tokens=1.24e9,
                      bankless_equal_hours=2.75e9)}
# (reading, tasks, parameters of the core, tokens of the core)
READS = [("b_bank_active", B_TASKS, "active", "tokens"),                    # (b), a dense model of the active parameters
         ("b_bank_total", B_TASKS, "small_bank_total", "tokens"),           # (b), a dense model of the small bank's total
         ("c_bankless", C_TASKS + READINGS, "bankless", "tokens"),          # (c), the bankless arm at equal tokens
         ("c_bankless_equal_hours", C_TASKS + READINGS, "bankless", "bankless_equal_hours")]   # reading


def score(rec, task):
    m, f = SCORE[task]
    r = (rec.get("results") or {}).get(task) or (rec.get("groups") or {}).get(task) or {}
    v, se = r.get(f"{m},{f}"), r.get(f"{m}_stderr,{f}")
    return (None, None) if v is None else (float(v), float(se) if se not in (None, "N/A") else None)


NO_POSITION_AFTER = ("sciq",)     # after the scores: the tasks read without the constant-position floor


def reference(rec, task, no_position=()):
    """The highest of the task's trivial floors, with the name of the one that wins and all of them."""
    c = (rec.get("controls") or {}).get(task) or {}
    cand = {}
    if task in B_TASKS or task == "gsm8k":
        cand["constant_answer"] = c.get("floor_exact_match")
    if task in ("lambada_openai", "gsm8k"):
        cand["zero"] = 0.0
    if task == "lambada_openai":
        cand["random_passage_word"] = c.get("random_context_word"); cand["constant_word"] = c.get("constant_answer_floor")
    if task in C_TASKS + ["mmlu"] and task != "lambada_openai":
        cand["chance"] = c.get("chance", 0.5 if task == "winogrande" else None)
        if task not in no_position:
            cand["constant_position"] = c.get("constant_index_floor")
    cand = {k: float(v) for k, v in cand.items() if v is not None}
    if not cand:
        return None, None, {}
    kind = max(cand, key=cand.get)
    return cand[kind], kind, cand


def paired(rec, task):
    """Mean, SE and n of score_i - control_i over the docs (per-doc files); None if a vector is missing."""
    m, f = SCORE[task]
    sub = ((rec.get("controls") or {}).get(task) or {}).get("per_doc")
    pd = rec.get("per_doc") or {}
    if not sub:
        return None
    qkey = "question_less_acc_norm" if m == "acc_norm" else "question_less_acc"
    d = []
    for name, v in sorted(sub.items()):
        s, q = (pd.get(name) or {}).get(f"{m},{f}"), v.get(qkey)
        if s is None or q is None or len(s) != len(q):
            return None
        d += [int(a) - int(b) for a, b in zip(s, q)]
    n = len(d)
    if n < 2:
        return None
    mean = sum(d) / n; var = sum((x - mean) ** 2 for x in d) / (n - 1)
    return mean, math.sqrt(var / n), n


def read_one(rec, step0, no_position=()):
    out = {}
    for task in SCORE:
        v, se = score(rec, task)
        ref, kind, cand = reference(rec, task, no_position)
        row = dict(score=v, se=se, reference=ref, reference_kind=kind, references=cand)
        if v is not None and ref is not None and se:
            row["margin_se"] = (v - ref) / se
            row["above"] = row["margin_se"] >= SE_MIN
        row["measurable"] = bool(row.get("above"))
        if task in QL_TASKS and v is not None and se:
            c = (rec.get("controls") or {}).get(task) or {}
            q = c.get("question_less_acc_norm" if SCORE[task][0] == "acc_norm" else "question_less_acc")
            p = paired(rec, task)
            if p:
                row.update(question_less=q, margin_question_less=p[0], se_paired=p[1], paired=True,
                           margin_se_question_less=p[0] / p[1] if p[1] > 0 else (math.inf if p[0] > 0 else 0.0))
            elif q is not None:
                row.update(question_less=q, paired=False, margin_se_question_less=(v - q) / se)
            if "margin_se_question_less" in row:
                row["prior_only"] = bool(row.get("above")) and row["margin_se_question_less"] < SE_MIN
                row["measurable"] = bool(row.get("above")) and not row["prior_only"]
                if ref is not None and q is not None and v - ref > 0:
                    row["control_share_above_reference"] = max(0.0, q - ref) / (v - ref)
        if step0 is not None:
            row["step0_score"] = score(step0, task)[0]
        out[task] = row
    return out


def nearest(values, x):
    return min(values, key=lambda v: abs(math.log(v / x)))


def bracket(values, x):
    lo = max([v for v in values if v <= x], default=None)
    hi = min([v for v in values if v >= x], default=None)
    return [v for v in dict.fromkeys([lo, hi]) if v is not None], lo is None or hi is None


def read(files, models=MODELS, steps=STEPS, cores=CORES, no_position=()):
    recs = {(r["model"], r["step"]): r for r in files}
    table = {}
    for (m, s), r in sorted(recs.items()):
        p = (r.get("params") or {}).get("without_embeddings")
        table[f"{m}|step{s}"] = dict(model=m, step=s, tokens=r["tokens"], params=r.get("params"), limit=r.get("limit"),
                                     limits=r.get("limits"), params_match_grid=(p == models.get(m)) if m in models else None,
                                     tasks=read_one(r, recs.get((m, 0)), no_position))

    def status(m, s, task):
        k = f"{m}|step{s}"
        return "missing" if k not in table else "measurable" if table[k]["tasks"][task]["measurable"] else "not"

    out = {}
    for core, c in cores.items():
        for name, tasks, pkey, tkey in READS:
            P, T = c[pkey], c[tkey]
            by_p = {v: m for m, v in models.items()}
            m_near = by_p[nearest(list(by_p), P)]
            s_near = nearest([s for s in steps[m_near] if s > 0], T / TOK_PER_STEP)
            pm, one_p = bracket(list(by_p), P)
            corners = []
            for v in pm:
                m = by_p[v]; st, one_t = bracket([s * TOK_PER_STEP for s in steps[m] if s > 0], T)
                corners += [(m, int(round(x / TOK_PER_STEP))) for x in st]
            _, one_t = bracket([s * TOK_PER_STEP for s in steps[m_near] if s > 0], T)
            per = {}
            for task in tasks:
                st = status(m_near, s_near, task)
                cs = [status(m, s, task) for m, s in corners]
                present = [x for x in cs if x != "missing"]
                summ = "missing" if not present else "all" if all(x == "measurable" for x in present) else \
                       "none" if all(x == "not" for x in present) else "some"
                warm = None
                if st == "not" and s_near <= WARMUP_STEPS and 2000 in steps[m_near]:
                    w = status(m_near, 2000, task); warm = None if w == "missing" else w == "measurable"
                per[task] = dict(nearest=st, corners=summ, corners_incomplete=len(present) < len(cs), warmup_sensitive=warm)
            out[f"{core}|{name}"] = dict(
                parameters=P, tokens=T, nearest=f"{m_near}|step{s_near}", one_sided_parameters=one_p, one_sided_tokens=one_t,
                corners=[f"{m}|step{s}" for m, s in corners], tasks=per,
                measurable_at_nearest=[t for t in tasks if per[t]["nearest"] == "measurable"],
                missing_at_nearest=[t for t in tasks if per[t]["nearest"] == "missing"])
    return dict(rule=f"score - reference >= {SE_MIN} SE, and >= {SE_MIN} paired SE above the question-less control "
                     "where there is one (F6_PYTHIA §4 and §5a)", grid=dict(models=models, steps=steps), table=table, cores=out)


def selftest():
    ok = []

    def check(name, cond):
        ok.append(bool(cond)); print(("  ok   " if cond else "  FAIL ") + name)

    def rec(model, step, wo, vals, ctl_over=None, per_doc=None):
        res = {t: {f"{SCORE[t][0]},{SCORE[t][1]}": v, f"{SCORE[t][0]}_stderr,{SCORE[t][1]}": 0.01} for t, v in vals.items()}
        ctl = {t: dict(chance=0.25, constant_index_floor=0.25, question_less_acc=0.25, question_less_acc_norm=0.25)
               for t in QL_TASKS}
        ctl.update(winogrande=dict(chance=0.5, constant_index_floor=0.5), triviaqa=dict(floor_exact_match=0.01),
                   nq_open=dict(floor_exact_match=0.02), gsm8k=dict(floor_exact_match=0.0),
                   lambada_openai=dict(random_context_word=0.0, constant_answer_floor=0.0))
        for t, d in (ctl_over or {}).items():
            ctl[t] = dict(ctl[t], **d)
        return dict(model=model, step=step, tokens=step * TOK_PER_STEP, params=dict(without_embeddings=wo), results=res,
                    controls=ctl, per_doc=per_doc or {})
    G = {"p70": 19e6, "p160": 85e6, "p410": 302e6}
    S = {"p70": [0, 256, 512, 1000, 2000, 3000], "p160": [0, 256, 512, 1000, 2000, 3000], "p410": [0, 256, 512, 1000]}
    base = {t: 0.25 for t in SCORE}; base.update(winogrande=0.5, lambada_openai=0.0, triviaqa=0.01, nq_open=0.02, gsm8k=0.0)
    good = dict(base, hellaswag=0.30, triviaqa=0.06, winogrande=0.53, lambada_openai=0.2)
    files = [rec(m, s, G[m], base if s == 0 else good) for m in G for s in S[m]]
    r = read(files, G, S)
    t = r["table"]["p70|step1000"]["tasks"]
    check("hellaswag 0.30 against chance 0.25 at SE 0.01: 5 SE, above", abs(t["hellaswag"]["margin_se"] - 5) < 1e-9 and t["hellaswag"]["above"])
    check("question-less 0.25 (unpaired): 5 SE above it, measurable", not t["hellaswag"]["prior_only"] and t["hellaswag"]["measurable"])
    check("winogrande 0.53 against 0.5: 3 SE, not above", abs(t["winogrande"]["margin_se"] - 3) < 1e-9 and not t["winogrande"]["above"])
    check("triviaqa 0.06 against the floor 0.01: above", t["triviaqa"]["above"] and t["triviaqa"]["reference_kind"] == "constant_answer")
    check("nq_open at its floor: not above", not t["nq_open"]["above"])
    check("step0 score read next to each task", t["hellaswag"]["step0_score"] == 0.25)
    c384, c512 = r["cores"]["D384|c_bankless"], r["cores"]["D512|c_bankless"]
    check("D384 bankless (28.9 M, 2.03 G): nearest p70|step1000", c384["nearest"] == "p70|step1000")
    check("D512 bankless (59.9 M, 1.24 G): nearest p160|step512, not the same point", c512["nearest"] == "p160|step512")
    check("D384 corners: 70m and 160m at steps 512 and 1,000", c384["corners"] == ["p70|step512", "p70|step1000", "p160|step512", "p160|step1000"])
    check("D384 equal hours (4.72 G): nearest p70|step2000", r["cores"]["D384|c_bankless_equal_hours"]["nearest"] == "p70|step2000")
    b384, b512 = r["cores"]["D384|b_bank_total"], r["cores"]["D512|b_bank_total"]
    check("D384 small bank total (200 M): nearest p410|step1000", b384["nearest"] == "p410|step1000" and not b384["one_sided_parameters"])
    check("D512 small bank total (325 M): p410|step512, one-sided", b512["nearest"] == "p410|step512" and b512["one_sided_parameters"])
    check("D384 (b) at active parameters: p70|step1000", r["cores"]["D384|b_bank_active"]["nearest"] == "p70|step1000")
    check("hellaswag measurable at all four corners", c384["tasks"]["hellaswag"]["corners"] == "all")
    files2 = [f for f in files if not (f["model"] == "p160" and f["step"] == 512)]
    r2 = read(files2, G, S)["cores"]["D512|c_bankless"]
    check("a point without its file: missing, not 'not'", r2["tasks"]["hellaswag"]["nearest"] == "missing" and "hellaswag" in r2["missing_at_nearest"])
    check("a corner without its file: corners incomplete", r2["tasks"]["hellaswag"]["corners_incomplete"])
    files3 = [f for f in files if f["step"] == 0] + [rec(m, s, G[m], base) for m in G for s in S[m] if s > 0]
    r3 = read(files3, G, S)["cores"]["D384|c_bankless"]
    check("all at chance: none, and nothing measurable", r3["tasks"]["hellaswag"]["corners"] == "none" and r3["measurable_at_nearest"] == [])
    f4 = rec("p70", 1000, 19e6, dict(good, mmlu=0.27), ctl_over=dict(mmlu=dict(constant_index_floor=0.265)))
    t4 = read([f4], G, S)["table"]["p70|step1000"]["tasks"]["mmlu"]
    check("mmlu 0.27 with the best letter at 0.265: reference 0.265, 0.5 SE, not above",
          t4["reference_kind"] == "constant_position" and abs(t4["reference"] - 0.265) < 1e-12 and not t4["above"])
    f5 = rec("p70", 1000, 19e6, good, ctl_over=dict(lambada_openai=dict(random_context_word=0.05, constant_answer_floor=0.01)))
    t5 = read([f5], G, S)["table"]["p70|step1000"]["tasks"]["lambada_openai"]
    check("lambada 0.2 against a random passage word 0.05: that is the reference, 15 SE", t5["reference_kind"] == "random_passage_word" and abs(t5["margin_se"] - 15) < 1e-9)
    same = "0110" * 250
    f6 = rec("p70", 1000, 19e6, good, ctl_over=dict(piqa=dict(per_doc={"piqa": dict(question_less_acc=same, question_less_acc_norm=same)})),
             per_doc={"piqa": {"acc_norm,none": same}})
    f6["results"]["piqa"]["acc_norm,none"] = 0.5
    t6 = read([f6], G, S)["table"]["p70|step1000"]["tasks"]["piqa"]
    check("piqa 0.5 above chance but the same per doc as the control: prior only, not measurable",
          t6["above"] and t6["paired"] and t6["prior_only"] and not t6["measurable"])
    better = "1110" * 250
    f7 = rec("p70", 1000, 19e6, good, ctl_over=dict(piqa=dict(per_doc={"piqa": dict(question_less_acc=same, question_less_acc_norm=same)})),
             per_doc={"piqa": {"acc_norm,none": better}})
    f7["results"]["piqa"]["acc_norm,none"] = 0.75
    t7 = read([f7], G, S)["table"]["p70|step1000"]["tasks"]["piqa"]
    check("piqa right on 250 more docs than the control: paired margin 0.25, measurable",
          abs(t7["margin_question_less"] - 0.25) < 1e-12 and t7["measurable"])
    files8 = [f for f in files if not (f["model"] == "p70" and f["step"] == 1000)] + [rec("p70", 1000, 19e6, base)]
    r8 = read(files8, G, S)["cores"]["D384|c_bankless"]["tasks"]["hellaswag"]
    check("not measurable at p70|step1000 (in warmup) but at p70|step2000: warmup-sensitive", r8["nearest"] == "not" and r8["warmup_sensitive"] is True)
    f9 = rec("p70", 1000, 19e6, dict(good, sciq=0.40), ctl_over=dict(sciq=dict(constant_index_floor=1.0)))
    t9 = read([f9], G, S)["table"]["p70|step1000"]["tasks"]["sciq"]
    check("sciq 0.40 with the gold always last: the registered floor is 1.0, not above", t9["reference"] == 1.0 and not t9["above"])
    t9b = read([f9], G, S, no_position=("sciq",))["table"]["p70|step1000"]["tasks"]["sciq"]
    t9m = read([f9], G, S, no_position=("sciq",))["table"]["p70|step1000"]["tasks"]["mmlu"]
    check("after the scores, sciq against chance 0.25: 15 SE, measurable; mmlu keeps its position floor",
          t9b["reference_kind"] == "chance" and abs(t9b["margin_se"] - 15) < 1e-9 and t9b["measurable"]
          and "constant_position" in t9m["references"])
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
    after = read(files, no_position=NO_POSITION_AFTER)
    r["after_scores"] = dict(
        note="not registered: SciQ without the constant-position floor (its gold is always the last choice in lm_eval, "
             "so the floor is 1.0); every other task as registered",
        no_position=list(NO_POSITION_AFTER), cores=after["cores"],
        table={k: {t: v["tasks"][t] for t in NO_POSITION_AFTER} for k, v in after["table"].items()})
    json.dump(r, open(a.out, "w"), indent=1)
    for k, v in r["cores"].items():
        print(k, "nearest", v["nearest"], "one-sided", v["one_sided_parameters"], v["one_sided_tokens"],
              "measurable", v["measurable_at_nearest"], "missing", v["missing_at_nearest"])
        print("   ", {t: (x["nearest"], x["corners"]) for t, x in v["tasks"].items()})
    print("after the scores:", r["after_scores"]["note"])
    for k, v in r["after_scores"]["cores"].items():
        print(k, "measurable", v["measurable_at_nearest"], "missing", v["missing_at_nearest"])


if __name__ == "__main__":
    main()
