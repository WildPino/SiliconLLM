#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice (F6_CORES_PROTOCOL.md), the D-R reading per core: named aff books "from examples"
# and "from definition". Built on the DR2 books (sc_dr2_books.make_books, same seed, so the examples book is DR2's
# positive book, with the same names, rules, pools and held-out inputs):
#
#   EX     256 functions known only from examples (DR2's positive book): lines  assert f_kqzvw("3 4 9 9") == "2 3 0 9"
#          on pool inputs; asked on held-out digits never seen at their position (DR2's rule).
#   DEMO   256 functions with a definition AND examples on their pool, at EX's exposure: the demonstrated names that
#          teach the use of a defined name (Berglund et al. 2023, Exp. 1b; Balesni et al. 2024: demonstrated vs
#          undemonstrated triplets). DEMO against EX on held digits is the positive gate (reviewer, objection 3): the
#          same examples, plus the definition; if DEMO does not beat EX, the model does not use a definition even where
#          it is demonstrated, and UNDEMO cannot say "no".
#   UNDEMO 256 functions with a definition only: never one example with the name. The reading the protocol asks: keep a
#          procedure by its name and apply it to new inputs.
#   DEMO and UNDEMO are a random split (DEF_SEED) of 512 names of DR2's 1,024 book (objection 13).
#   UNSEEN 1,024 names never trained (DR2's control functions).
# A definition says the name is an alias of the explicit rule the core executes (sc_aff.e_name: lin_a1_b1_..._a4_b4),
# in one of TEMPLATES (16 syntactic paraphrases, some with the alias first and some with the rule first; three write
# the coefficients instead of the rule's name): paraphrases were necessary for out-of-context use in Berglund et al.
# 2023 (section 3.1.3). Definition lines fill their own windows: no window holds a definition and a use (Balesni et
# al. 2024: facts in the same document compose, in separate documents they do not), and no question's context holds a
# definition.
# Readings (F6_CORES_PROTOCOL section 4): apply (name only, new inputs; EX and DEMO on held digits, UNDEMO on held and
# pool inputs, all new for it); the explicit twin (the rule written in the call, same items); recall of template 0 after
# its unique prefix "f_kqzvw = lin_" (no other template continues "f_X = lin_", objection 4), in a context of other
# names' definitions as in training (the label; control: unseen names in the same context; second review B2) and in a
# context of use lines (a reading); in context (the asked name's definition line in the
# context, then the name-only question; control: another name's definition there); the scaffolded chain of thought
# (recall exact and the twin right: a reading, a function of the two, objection 5); controls (UNSEEN names, the best of
# 64 rules applied blind, copy).
#   python benchmarks/sparse_capacity/sc_dr3_def.py --selftest
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_aff as A          # noqa: E402
import sc_dr2_books as NB   # noqa: E402

N_DEF = 256
DEF_SEED, FILL_SEED = 97531, 646464
USE_SHARE_EX = 1 / 2                   # of the use lines: EX, the rest DEMO (the same exposure: the gate DEMO - EX)
TEST_UNDEMO = 8                        # inputs asked per UNDEMO function: its 4 held + its first 4 pool inputs


def rule_name(ab):
    return A.e_name((ab, tuple(range(NB.DIG))), "aff")


def _coef(ab):
    a = ", ".join(str(a) for a, _ in ab); b = ", ".join(str(b) for _, b in ab)
    return a, b


TEMPLATES = (
    lambda n, ab: f"f_{n} = {rule_name(ab)}\n",                      # 0: the recall prompt "f_{n} = "
    lambda n, ab: f"{rule_name(ab)} = f_{n}\n",
    lambda n, ab: f"def f_{n}(x): return {rule_name(ab)}(x)\n",
    lambda n, ab: f"f_{n} = lambda x: {rule_name(ab)}(x)\n",
    lambda n, ab: f"from rules import {rule_name(ab)} as f_{n}\n",
    lambda n, ab: f"assert f_{n} is {rule_name(ab)}\n",
    lambda n, ab: f'ALIAS["f_{n}"] = "{rule_name(ab)}"\n',
    lambda n, ab: f"# f_{n} is {rule_name(ab)}\n",
    lambda n, ab: f"f_{n} = rules.{rule_name(ab)}\n",
    lambda n, ab: f"rules.{rule_name(ab)} = rules.f_{n}\n",
    lambda n, ab: f'register("f_{n}", {rule_name(ab)})\n',
    lambda n, ab: f'globals()["f_{n}"] = {rule_name(ab)}\n',
    lambda n, ab: f'f_{n}.__doc__ = "same as {rule_name(ab)}"\n',
    lambda n, ab: "f_{0}: a = ({1}), b = ({2})\n".format(n, *_coef(ab)),
    lambda n, ab: "f_{0} = Aff(a=[{1}], b=[{2}])\n".format(n, *_coef(ab)),
    lambda n, ab: "# f_{0}: y[i] = a[i] * x[i] + b[i] mod 10, a = ({1}), b = ({2})\n".format(n, *_coef(ab)),
)


def make(forbidden=()):
    """EX, DEMO, UNDEMO books {name: ab}, the unseen control functions, pools and held inputs (DR2's, same seed)."""
    books, unseen, pool, held = NB.make_books(forbidden)
    big = sorted(books[1]); random.Random(DEF_SEED).shuffle(big)             # DR2's 1,024 book, a random split
    demo = {n: books[1][n] for n in big[:N_DEF]}; undemo = {n: books[1][n] for n in big[N_DEF:2 * N_DEF]}
    return dict(ex=books[0], demo=demo, undemo=undemo), unseen, pool, held


def use_stream(bk, pool, seed):
    """Use lines (examples): EX with share USE_SHARE_EX, DEMO with the rest; a function uniformly in its book, an input
    uniformly from its pool. UNDEMO never."""
    rng = random.Random(seed); ex, de = list(bk["ex"].items()), list(bk["demo"].items())
    while True:
        nm, ab = rng.choice(ex if rng.random() < USE_SHARE_EX else de)
        x = rng.choice(pool[nm])
        yield NB.p_prefix(nm, x) + NB.p_answer(NB.apply_rule(ab, x))


def def_stream(bk, seed):
    """Definition lines: a function uniformly over DEMO and UNDEMO, a template uniformly."""
    rng = random.Random(seed); fns = list(bk["demo"].items()) + list(bk["undemo"].items())
    while True:
        nm, ab = rng.choice(fns)
        yield TEMPLATES[rng.randrange(len(TEMPLATES))](nm, ab)


def def_name(line):
    """The function name a definition line defines (selftest and the exposure log)."""
    i = line.index("f_"); j = i + 2
    while j < len(line) and line[j].isalpha():
        j += 1
    return line[i + 2:j]


RECALL_PREFIX = "lin_"


def recall_prompt(nm):
    return f"f_{nm} = " + RECALL_PREFIX


def recall_answer(ab):
    return rule_name(ab)[len(RECALL_PREFIX):] + "\n"


# ------------------------------------------------------------------------------------------------------ evaluation
def _ctx(data, fg, need, nm):
    import sc_rt_train as RT
    return RT.fill(data, fg, need, f"f_{nm}")                                # no line naming the function asked


def _inputs(b, nm, pool, held):
    return held[nm][:NB.TEST_PER_FN] + (pool[nm][:TEST_UNDEMO - NB.TEST_PER_FN] if b == "undemo" else [])


def contexts(data, bk, unseen, pool, held, need, n_fn=N_DEF):
    """Questions with contexts rebuilt from fixed fillers, the same in every arm and call. The use filler (EX and DEMO
    use lines) never holds a definition; the definition filler (DEMO and UNDEMO definitions) holds no line of the asked
    name. Per book: 'apply' items (name only) with their explicit twins; for DEMO and UNDEMO 'recall' (use filler),
    'recall_d' (definition filler), and for UNDEMO 'incontext' (the asked name's definition, template 0, as the last
    line before the question) and 'incontext_w' (the definition of another UNDEMO name there)."""
    fg = use_stream(bk, pool, FILL_SEED); fd = def_stream(bk, FILL_SEED + 1); out = {}
    for b in ("ex", "demo", "undemo"):
        names = sorted(bk[b])[:n_fn]
        rec = dict(names=names, apply=[], explicit=[], recall=[], recall_d=[], incontext=[], incontext_w=[], fn=[])
        for k, nm in enumerate(names):
            ab = bk[b][nm]; other = names[(k + 1) % len(names)]
            for x in _inputs(b, nm, pool, held):
                c = _ctx(data, fg, need, nm); y = data.enc(NB.p_answer(NB.apply_rule(ab, x)))
                q = data.enc(NB.p_prefix(nm, x))
                rec["apply"].append((c + q, y))
                rec["explicit"].append((c + data.enc(A.e_prefix((ab, tuple(range(NB.DIG))), "aff", x)), y))
                rec["fn"].append(nm)
                if b == "undemo":
                    rec["incontext"].append((c + data.enc(TEMPLATES[0](nm, ab)) + q, y))
                    rec["incontext_w"].append((c + data.enc(TEMPLATES[0](other, bk[b][other])) + q, y))
            if b != "ex":
                ans = data.enc(recall_answer(ab))
                rec["recall"].append((_ctx(data, fg, need, nm) + data.enc(recall_prompt(nm)), ans))
                rec["recall_d"].append((_ctx(data, fd, need, nm) + data.enc(recall_prompt(nm)), ans))
        out[b] = rec
    un_names = sorted(unseen)[:n_fn]; un = dict(names=un_names, apply=[], recall=[], recall_d=[])
    for nm in un_names:
        for x in held[nm][:NB.TEST_PER_FN]:
            un["apply"].append((_ctx(data, fg, need, nm) + data.enc(NB.p_prefix(nm, x)), data.enc(NB.p_answer(NB.apply_rule(unseen[nm], x)))))
        un["recall"].append((_ctx(data, fg, need, nm) + data.enc(recall_prompt(nm)), data.enc(recall_answer(unseen[nm]))))
        un["recall_d"].append((_ctx(data, fd, need, nm) + data.enc(recall_prompt(nm)), data.enc(recall_answer(unseen[nm]))))
    out["unseen"] = un
    return out


def per_fn(ok, fns):
    by = {}
    for o, f in zip(ok, fns):
        by.setdefault(f, []).append(o)
    return [sum(v) / len(v) for v in by.values()]


def _stat(ok, tok, fns=None):
    pf = per_fn(ok, fns) if fns else [float(v) for v in ok]
    return dict(acc=sum(ok) / len(ok), se_fn=NB.cluster_se(pf), tok_acc=sum(tok) / len(tok), n=len(ok), items=[int(v) for v in ok])


def _digits(dg):
    return [round(sum(d[i] for d in dg) / len(dg), 4) for i in range(NB.DIG)]


def evaluate(model, data, dev, mb, bk, unseen, pool, held, n_fn=N_DEF, blind_n=NB.BLIND_RULES):
    """Per book: apply (exact, SE over functions, token accuracy, digits, predictions), the explicit twin, recall in the
    two contexts, in context (UNDEMO), and the scaffolded chain of thought (recall exact x twin right, per item).
    Controls: UNSEEN names (apply and recall), copy, and the best of blind_n unseen rules applied to every asked input."""
    import sc2_train as T
    cx = contexts(data, bk, unseen, pool, held, T.SEQ + 1, n_fn); out = {}
    for b in ("ex", "demo", "undemo"):
        r = cx[b]; ok, tok, dg, pd = NB.score_all(model, r["apply"], dev, mb)
        oke, toke, dge, _ = NB.score_all(model, r["explicit"], dev, mb)
        rec = dict(n_fn=len(r["names"]), apply=dict(_stat(ok, tok, r["fn"]), digit=_digits(dg), preds=pd),
                   explicit=dict(_stat(oke, toke, r["fn"]), digit=_digits(dge)), names=r["names"], fn=r["fn"])
        if r["recall"]:
            okr, tokr, _, _ = NB.score_all(model, r["recall"], dev, mb)
            okd, tokd, _, _ = NB.score_all(model, r["recall_d"], dev, mb)
            rec["recall"] = _stat(okr, tokr); rec["recall_d"] = _stat(okd, tokd)
            rmap = dict(zip(r["names"], okr))
            cot = [int(rmap[f] and e) for f, e in zip(r["fn"], oke)]
            rec["cot"] = dict(_stat(cot, [float(v) for v in cot], r["fn"]))
        if r["incontext"]:
            oki, toki, dgi, _ = NB.score_all(model, r["incontext"], dev, mb)
            okw, tokw, dgw, _ = NB.score_all(model, r["incontext_w"], dev, mb)
            rec["incontext"] = dict(_stat(oki, toki, r["fn"]), digit=_digits(dgi))
            rec["incontext_w"] = dict(_stat(okw, tokw, r["fn"]), digit=_digits(dgw))
        out[b] = rec
    u = cx["unseen"]; ok, tok, dg, _ = NB.score_all(model, u["apply"], dev, mb)
    okr, tokr, _, _ = NB.score_all(model, u["recall"], dev, mb)
    okd, tokd, _, _ = NB.score_all(model, u["recall_d"], dev, mb)
    out["unseen"] = dict(apply=dict(acc=sum(ok) / len(ok), tok_acc=sum(tok) / len(tok), n=len(ok), digit=_digits(dg)),
                         recall=dict(acc=sum(okr) / len(okr), tok_acc=sum(tokr) / len(tokr), n=len(okr)),
                         recall_d=dict(acc=sum(okd) / len(okd), tok_acc=sum(tokd) / len(tokd), n=len(okd)))
    blind = random.Random(NB.SEED + 21).sample(sorted(unseen.values()), blind_n)
    for b in ("ex", "demo", "undemo"):
        xs = [x for nm in cx[b]["names"] for x in _inputs(b, nm, pool, held)]
        ys = [NB.apply_rule(bk[b][f], x) for f, x in zip(cx[b]["fn"], xs)]
        best = max(blind, key=lambda ab: sum(NB.apply_rule(ab, x) == y for x, y in zip(xs, ys)))
        out[b]["ctl_blind"] = sum(NB.apply_rule(best, x) == y for x, y in zip(xs, ys)) / len(xs)
        out[b]["ctl_blind_digit"] = sum(NB.apply_rule(best, x)[i] == y[i] for x, y in zip(xs, ys) for i in range(NB.DIG)) / (NB.DIG * len(xs))
        out[b]["ctl_copy"] = sum(x == y for x, y in zip(xs, ys)) / len(xs)
    return out


# ------------------------------------------------------------------------------------------------------ selftest
def selftest(enc=None):
    res = []
    def check(name, c, val=""):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name:<78} {val}")
    bk, unseen, pool, held = make()
    b2, u2, p2, h2 = NB.make_books()
    check("EX is DR2's positive book (names, rules, pools, held)", bk["ex"] == b2[0] and all(pool[n] == p2[n] and held[n] == h2[n] for n in bk["ex"]))
    check("DEMO and UNDEMO: 256 each, disjoint, from DR2's 1,024 book", len(bk["demo"]) == len(bk["undemo"]) == N_DEF
          and not (set(bk["demo"]) & set(bk["undemo"])) and set(bk["demo"]) | set(bk["undemo"]) <= set(b2[1]))
    allr = [ab for b in bk.values() for ab in b.values()] + list(unseen.values())
    check("rules unique over the three books and the unseen names", len(set(allr)) == len(allr))
    us = use_stream(bk, pool, 1); lines = [next(us) for _ in range(20000)]
    nms = [NB.parse(l)[0] for l in lines]
    check("use lines: never an UNDEMO name", not (set(nms) & set(bk["undemo"])))
    sh = sum(n in bk["ex"] for n in nms) / len(nms)
    check("use lines: EX share 1/2 +- 4 SE", abs(sh - USE_SHARE_EX) < 4 * (USE_SHARE_EX * (1 - USE_SHARE_EX) / len(nms)) ** .5, round(sh, 4))
    check("use lines: inputs from the pool, true outputs",
          all(NB.parse(l)[1] in pool[NB.parse(l)[0]] for l in lines[:3000]))
    ds = def_stream(bk, 2); dl = [next(ds) for _ in range(20000)]
    dn = [def_name(l) for l in dl]
    check("definition lines: only DEMO and UNDEMO names", set(dn) <= set(bk["demo"]) | set(bk["undemo"]))
    rul = {**bk["demo"], **bk["undemo"]}
    check("definition lines: each carries its own rule (name or coefficients)",
          all(rule_name(rul[n]) in l or "({}), b = ({})".format(*_coef(rul[n])) in l or "a=[{}], b=[{}]".format(*_coef(rul[n])) in l for n, l in zip(dn, dl)))
    check("definition lines: never an input-output pair", not any('") == "' in l for l in dl))
    check("16 templates, template 0 is the recall form", len(TEMPLATES) == 16 and TEMPLATES[0]("abcde", ((1, 2),) * 4) == recall_prompt("abcde") + recall_answer(((1, 2),) * 4))
    ab0 = ((3, 1),) * 4
    check("the recall prefix 'f_X = lin_' starts template 0 only (objection 4)",
          [k for k, t in enumerate(TEMPLATES) if t("abcde", ab0).startswith(recall_prompt("abcde"))] == [0])
    dm = sorted(bk["demo"]); um = sorted(bk["undemo"])
    check("DEMO / UNDEMO split not alphabetical (objection 13)", dm[0] < um[-1] and um[0] < dm[-1] and not (dm[-1] < um[0]))
    check("held inputs of DEMO never in its pool digits (DR2's halves)",
          all(x[i] not in {p[i] for p in pool[n]} for n in bk["demo"] for x in held[n] for i in range(NB.DIG)))
    if enc is not None:
        bad = sum(enc(recall_prompt(n)) + enc(recall_answer(ab)) != enc(recall_prompt(n) + recall_answer(ab)) for n, ab in list(rul.items())[:500])
        check("recall prompt + answer tokenize as the training line (500 names)", bad == 0, bad)
        short = min(len(enc(recall_answer(ab))) for ab in list(rul.values())[:500])
        check("recall answers have at least 8 tokens (score_all reads positions 1-7)", short >= 8, short)
    print("SELFTEST (DR3 books)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
