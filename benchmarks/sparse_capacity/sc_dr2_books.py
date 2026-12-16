#!/usr/bin/env python3
# Sparse Capacity, D-R at D256, the two-stage test (DR2_PROTOCOL.md): the named aff books of stage 2.
#
# Each function is its own aff rule, y_i = a_i * x_i + b_i (mod 10), a_i in {1, 3, 7, 9}, b_i in 0-9: ~21.3 bits, the
# family the phase-4 core executes when the rule is written in the call (AFF_CALIB2_RESULT.md). No two functions share
# a rule, and no function has the rule of a held-out explicit pair, so a name never points at a shared rule. Lines are
# those of the phase-4 named books and of DR_PROC_BIG:
#     assert f_kqzvw("3 4 9 9") == "2 3 0 9"
# Each function is trained on a fixed pool of POOL inputs; the test asks inputs never used with it (HELD) and pool
# inputs (SEEN). Per function and position, the pool digits come from a random half of the ten digits and the held
# digits from the other half (reviewer, objection 1): no held digit was ever seen at its position with its name, so a
# held answer cannot be put together from remembered (name, position, digit) pairs; it needs the rule. Books: a named
# positive (256 functions) and three large books 2x apart (1,024, 2,048, 4,096; 16,384 replaced by 2,048 on
# 2026-12-16, reviewer objection 4), plus 1,024 unseen control functions. The oracle ceiling: a held-out answer is determined when every (a_i, b_i) consistent
# with the trained lines gives the same digit at every position.
#   python benchmarks/sparse_capacity/sc_dr2_books.py --selftest
import random, string, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sc_aff as A          # noqa: E402

DIG, POOL, TEST_PER_FN = 4, 16, 4
POS_SIZE = 256
BIG_SIZES = (1024, 2048, 4096)
SHARE_POS = 1 / 8                      # of the named lines: the positive book; the rest split evenly over BIG_SIZES
SEED, EVAL_FN, UNSEEN, BLIND_RULES = 86420, 1024, 1024, 64
FILL_SEED = 535353
DIGIT_POS = (1, 3, 5, 7)               # answer tokens: '"' d ' ' d ' ' d ' ' d '"' '\n'
IDENT = ((1, 0),) * DIG
CANDS = [(a, b) for a in A.A_SET for b in range(10)]


def apply_rule(ab, s):
    return "".join(str((a * int(s[i]) + b) % 10) for i, (a, b) in enumerate(ab))


def spaced(x):
    return " ".join(x)


def p_prefix(name, x):
    return f'assert f_{name}("{spaced(x)}") == '


def p_answer(y):
    return f'"{spaced(y)}"\n'


def make_books(forbidden=(), seed=SEED):
    """Books [positive, *BIG_SIZES] of {name: ab}, UNSEEN control functions, and per function a pool of POOL inputs and
    TEST_PER_FN held-out inputs outside the pool. Rules unique over everything, never the identity, never the rule of a
    held-out explicit aff pair. `forbidden`: names to avoid (K's and the phase-4 P names)."""
    rng = random.Random(seed); names = set(forbidden)
    rules = {r[0] for r, _ in A.test_set("aff")[0]} | {IDENT}; books = []
    def new_fn():
        while True:
            nm = "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
            if nm not in names:
                break
        while True:
            ab = A.random_rule(rng, "aff")[0]
            if ab not in rules:
                break
        names.add(nm); rules.add(ab); return nm, ab
    for size in (POS_SIZE,) + BIG_SIZES:
        books.append(dict(new_fn() for _ in range(size)))
    unseen = dict(new_fn() for _ in range(UNSEEN))
    pool, held = {}, {}
    for b in books + [unseen]:
        for nm in b:
            halves = []
            for _ in range(DIG):                                             # per position: pool half, held half
                d = list("0123456789"); rng.shuffle(d); halves.append((d[:5], d[5:]))
            def draw(n, k):
                xs = set()
                while len(xs) < n:
                    xs.add("".join(rng.choice(h[k]) for h in halves))
                xs = sorted(xs); rng.shuffle(xs); return xs
            while True:                                                      # the pool must identify a_i and b_i
                pl = draw(POOL, 0)
                if all(identifies({x[i] for x in pl}) for i in range(DIG)):
                    break
            pool[nm], held[nm] = pl, draw(TEST_PER_FN, 1)
    return books, unseen, pool, held


def identifies(digits):
    """Two input digits fix (a, b) of y = a x + b (mod 10), a in {1, 3, 7, 9}, when they differ by anything but 0 or 5
    (5 a = 5 mod 10 for every odd a): the set of seen digits at a position has such a pair."""
    ds = sorted(int(d) for d in digits)
    return any((v - u) % 5 != 0 for j, u in enumerate(ds) for v in ds[j + 1:])


def table_control(ex, held, names):
    """The "table" control: a reader that holds only the trained (name, position, input digit) -> output pairs, answers
    from the table when the pair is there and uniformly at random otherwise. Expected per-digit and exact accuracy on
    the held items (computed, no model): ~0.1 and ~1e-4 when no held digit was seen at its position."""
    dg, ex_ = [], []
    for nm in names:
        tab = [{x[i]: y[i] for x, y in ex.get(nm, [])} for i in range(DIG)]
        for x in held[nm][:TEST_PER_FN]:
            p = [1.0 if x[i] in tab[i] else 0.1 for i in range(DIG)]        # a table hit is right: outputs are fixed
            dg.append(p); ex_.append(p[0] * p[1] * p[2] * p[3])
    return dict(exact=sum(ex_) / len(ex_), digit=[round(sum(d[i] for d in dg) / len(dg), 4) for i in range(DIG)])


def exclusion_controls(ex, held, names):
    """Second-round objection B1: per-position maps are bijections, so the output of a held digit is never an output
    seen at that position. Two computed readers (no model): guess uniformly among the outputs never seen at the position
    (excl, ~0.2 per digit); the same among those with the parity of x + b, since a is odd and the parity of b follows
    from one seen pair (excl_par, ~0.39). Expected per-digit and exact accuracy on the held items."""
    out = {}
    for kind in ("excl", "excl_par"):
        dg, ex_ = [], []
        for nm in names:
            pairs = [[(int(x[i]), int(y[i])) for x, y in ex.get(nm, [])] for i in range(DIG)]
            for x in held[nm][:TEST_PER_FN]:
                p = []
                for i in range(DIG):
                    seen_out = {o for _, o in pairs[i]}; cand = [o for o in range(10) if o not in seen_out]
                    if kind == "excl_par" and pairs[i]:
                        bpar = (pairs[i][0][1] - pairs[i][0][0]) % 2
                        cand = [o for o in cand if o % 2 == (int(x[i]) + bpar) % 2]
                    p.append(1.0 / len(cand))                                   # the true output is always a candidate
                dg.append(p); ex_.append(p[0] * p[1] * p[2] * p[3])
        out[kind] = dict(exact=sum(ex_) / len(ex_), digit=[round(sum(d[i] for d in dg) / len(dg), 4) for i in range(DIG)])
    return out


def seen_output_share(ex, held, names, preds):
    """Model reading (B1): share of held digits the model answered with an output already seen at that position with that
    name, the signature of a pair memoriser (near 0 for a reader that excludes seen outputs, ~0.5 by chance).
    preds: per held item (same order as held[nm][:TEST_PER_FN] over names) the predicted answer digits ('?' if none)."""
    k = 0; hit = tot = 0
    for nm in names:
        seen_out = [{y[i] for _, y in ex.get(nm, [])} for i in range(DIG)]
        for _ in held[nm][:TEST_PER_FN]:
            pr = preds[k]; k += 1
            for i in range(DIG):
                tot += 1; hit += pr[i] in seen_out[i]
    return hit / tot if tot else None


def lookup_ceiling(ex, held, names):
    """Share of held answers whose every digit was seen at its position with its name in the trained lines: the
    ceiling of a pure (name, position, digit) lookup. 0 by construction (objection 1)."""
    hit = []
    for nm in names:
        seen = [{x[i] for x, _ in ex.get(nm, [])} for i in range(DIG)]
        hit += [all(x[i] in seen[i] for i in range(DIG)) for x in held[nm][:TEST_PER_FN]]
    return sum(hit) / len(hit) if hit else 0.0


def named_stream(books, pool, seed):
    """Endless training lines: the positive book with share SHARE_POS of the lines, the large books evenly with the rest;
    a function uniformly in its book; an input uniformly from its pool."""
    rng = random.Random(seed); lists = [list(b.items()) for b in books]
    w = [SHARE_POS] + [(1 - SHARE_POS) / (len(books) - 1)] * (len(books) - 1)
    while True:
        nm, ab = rng.choice(rng.choices(lists, weights=w)[0])
        x = rng.choice(pool[nm])
        yield p_prefix(nm, x) + p_answer(apply_rule(ab, x))


def parse(line):
    nm = line[len("assert f_"):line.index("(")]
    return nm, line.split('("')[1][:2 * DIG - 1].replace(" ", "")


def eval_sample(book, seed, n=EVAL_FN):
    names = sorted(book)
    names = names if len(names) <= EVAL_FN else random.Random(seed).sample(names, EVAL_FN)
    return names[:n]


def determined(examples, x):
    """True when every (a_i, b_i) consistent with the examples [(input, output)] gives the same digit on x at every
    position: the trained lines pin the answer down."""
    for i in range(DIG):
        outs = {(a * int(x[i]) + b) % 10 for a, b in CANDS
                if all((a * int(xe[i]) + b) % 10 == int(ye[i]) for xe, ye in examples)}
        if len(outs) != 1:
            return False
    return True


def oracle_from_log(books, pool, held, ex):
    """The ceiling from the examples the run trained on (the trainer's log of named lines whole inside a window):
    ex = {name: [(input, output), ...]}. Per book, on the frozen sample."""
    out = {}
    for bi, b in enumerate(books):
        names = eval_sample(b, SEED + 10 + bi)
        det = [determined(ex.get(nm, []), x) for nm in names for x in held[nm][:TEST_PER_FN]]
        cnt = [sum(e[0] == x for e in ex.get(nm, [])) for nm in names for x in pool[nm][:TEST_PER_FN]]
        out[str(len(b))] = dict(ceiling=sum(det) / len(det), held_determined=det, seen_counts=cnt,
                                lines_per_fn=sum(len(ex.get(nm, [])) for nm in names) / len(names),
                                lookup_ceiling=lookup_ceiling(ex, held, names), ctl_table=table_control(ex, held, names),
                                **{"ctl_" + k: v for k, v in exclusion_controls(ex, held, names).items()},
                                pool_identifies=all(identifies({x[i] for x in pool[nm]}) for nm in names for i in range(DIG)))
    return out


def cluster_se(per_fn):
    n = len(per_fn); mu = sum(per_fn) / n
    return (sum((v - mu) ** 2 for v in per_fn) / (n - 1) / n) ** 0.5 if n > 1 else 0.0


def contexts(data, books, unseen, pool, held, need, n_fn=EVAL_FN, kinds=("held", "seen")):
    """Questions with their contexts, rebuilt from a fixed filler seed at every call (the same tokens in every arm and
    call). The context never shows the function asked."""
    import sc_rt_train as RT
    fg = named_stream(books, pool, FILL_SEED); out = []
    for bi, b in enumerate(books):
        names = eval_sample(b, SEED + 10 + bi, n_fn); per = {}
        for kind in kinds:
            src = held if kind == "held" else pool
            per[kind] = [(RT.fill(data, fg, need, f"f_{nm}(") + data.enc(p_prefix(nm, x)), data.enc(p_answer(apply_rule(b[nm], x))))
                         for nm in names for x in src[nm][:TEST_PER_FN]]
        out.append((names, per))
    un = [(RT.fill(data, fg, need) + data.enc(p_prefix(nm, x)), data.enc(p_answer(apply_rule(unseen[nm], x))))
          for nm in sorted(unseen)[:n_fn] for x in held[nm][:TEST_PER_FN]]
    return out, un


def score_all(model, items, dev, mb):
    """One forward per item: exact (all answer tokens greedy), fraction of answer tokens right, and the four digits."""
    import torch, sc2_train as T
    SEQ = T.SEQ; model.eval(); ok, tok, dg, pd = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(items), mb):
            rows, spans = [], []
            for ctx, ans in items[i:i + mb]:
                seq = (ctx + ans)[-(SEQ + 1):]; assert len(seq) == SEQ + 1
                rows.append(seq); spans.append((SEQ + 1 - len(ans), len(ans)))
            xy = torch.tensor(rows, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                lg, _ = model(xy[:, :-1])
            pred = lg.argmax(-1)
            for j, (a0, na) in enumerate(spans):
                hit = (pred[j, a0 - 1:a0 - 1 + na] == xy[j, a0:a0 + na])
                ok.append(bool(hit.all())); tok.append(float(hit.float().mean())); dg.append([bool(hit[p]) for p in DIGIT_POS])
                pt = [int(pred[j, a0 - 1 + p]) - 48 for p in DIGIT_POS]
                pd.append("".join(str(v) if 0 <= v <= 9 else "?" for v in pt))
    model.train()
    return ok, tok, dg, pd


def evaluate(model, data, dev, mb, books, unseen, pool, held, n_fn=EVAL_FN, kinds=("held", "seen")):
    """Per book: exact on held-out and seen items with per-item results (pairing, oracle filter), SE over functions,
    token accuracy and the four digits (readings). Controls: copy, the best of BLIND_RULES unseen rules applied to every
    tested function (name-blind; exact and per digit), and the unseen names (the model on names never trained)."""
    import sc2_train as T
    ctx, un = contexts(data, books, unseen, pool, held, T.SEQ + 1, n_fn, kinds)
    blind = random.Random(SEED + 20).sample(sorted(unseen.values()), BLIND_RULES); out = {}
    for bi, b in enumerate(books):
        names, per = ctx[bi]; rec = dict(size=len(b), n_fn=len(names))
        for kind in kinds:
            ok, tok, dg, pd = score_all(model, per[kind], dev, mb)
            pf = [sum(ok[i:i + TEST_PER_FN]) / TEST_PER_FN for i in range(0, len(ok), TEST_PER_FN)]
            rec[kind] = dict(acc=sum(ok) / len(ok), se_fn=cluster_se(pf), tok_acc=sum(tok) / len(tok), n=len(ok),
                             digit=[round(sum(d[p] for d in dg) / len(dg), 4) for p in range(DIG)], items=[int(v) for v in ok], preds=pd)
        rec["names"] = names
        tests = [(nm, x) for nm in names for x in held[nm][:TEST_PER_FN]]
        rec["ctl_copy"] = sum(x == apply_rule(b[nm], x) for nm, x in tests) / len(tests)
        rec["ctl_blind"] = max(sum(apply_rule(r, x) == apply_rule(b[nm], x) for nm, x in tests) / len(tests) for r in blind)
        rec["ctl_blind_digit"] = max(sum(u == v for nm, x in tests for u, v in zip(apply_rule(r, x), apply_rule(b[nm], x)))
                                     / (DIG * len(tests)) for r in blind)
        out[str(len(b))] = rec
    ok, tok, dg, _ = score_all(model, un, dev, mb)
    out["unseen"] = dict(acc=sum(ok) / len(ok), tok_acc=sum(tok) / len(tok), n=len(ok),
                         digit=[round(sum(d[p] for d in dg) / len(dg), 4) for p in range(DIG)])
    return out


def check_tokens(enc, n=3000):
    """With the phase-2 BPE: prefix and answer tokenize apart as together; the answer digits are tokens 48-57 at
    DIGIT_POS."""
    rng = random.Random(0); bad = 0
    for _ in range(n):
        x, y = A.rand_digits(rng), A.rand_digits(rng)
        nm = "".join(rng.choice(string.ascii_lowercase) for _ in range(5)); pre = p_prefix(nm, x); ans = enc(p_answer(y))
        bad += enc(pre) + ans != enc(pre + p_answer(y))
        bad += [ans[p] for p in DIGIT_POS] != [48 + int(c) for c in y]
    return bad


def selftest(enc=None, forbidden=()):
    res = []
    def check(name, ok, val=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name:<78} {val}")
    check("example: y_i = a_i x_i + b_i", apply_rule(((3, 2), (7, 0), (1, 5), (9, 9)), "7005") == "3054")
    books, unseen, pool, held = make_books(forbidden)
    check("book sizes", [len(b) for b in books] == [POS_SIZE, *BIG_SIZES], [len(b) for b in books])
    names = [n for b in books for n in b] + list(unseen)
    check("names unique, with the unseen controls, none forbidden", len(set(names)) == len(names) and not set(names) & set(forbidden), len(names))
    rules = [v for b in books for v in b.values()] + list(unseen.values())
    check("rules unique over all functions, never the identity", len(set(rules)) == len(rules) and IDENT not in rules, len(rules))
    trules = {r[0] for r, _ in A.test_set("aff")[0]}
    check("no function has the rule of a held-out explicit aff pair", not set(rules) & trules)
    check("held-out inputs never in the pool", all(not set(held[n]) & set(pool[n]) for n in names))
    check("no held digit ever appears at its position in its function's pool (objection 1)",
          all(not ({x[i] for x in pool[n]} & {x[i] for x in held[n]}) for n in names for i in range(DIG)))
    full_all = {n: [(x, apply_rule(b[n], x)) for x in pool[n]] for b in books for n in b}
    det = [determined(full_all[n], x) for n in list(books[2])[:500] for x in held[n]]
    check("oracle with the whole pool: held answers determined (reading)", sum(det) / len(det) > 0.95, round(sum(det) / len(det), 4))
    check("lookup ceiling with the whole pool is 0", lookup_ceiling(full_all, held, list(books[2])[:500]) == 0.0)
    check("every pool identifies a_i and b_i at every position (all functions)",
          all(identifies({x[i] for x in pool[n]}) for n in names for i in range(DIG)))
    tc = table_control(full_all, held, list(books[2])[:500])
    check("table control on held digits: 0.1 per digit, exact 1e-4", tc["digit"] == [0.1] * DIG and abs(tc["exact"] - 1e-4) < 1e-9, tc)
    tcs = table_control(full_all, {n: pool[n] for n in names}, list(books[2])[:500])
    check("table control on pool inputs reads 1 (it does hold the pairs)", tcs["digit"] == [1.0] * DIG, tcs["digit"])
    check("identifies: {0, 5} no, {0, 1} yes, {2, 7, 2} no", not identifies("05") and identifies("01") and not identifies("272"))
    ec = exclusion_controls(full_all, held, list(books[2])[:500])
    check("exclusion controls on held digits: excl 0.18-0.2 (0.2 when the pool shows all 5 digits), excl_par 0.33-0.5",
          all(0.18 <= v <= 0.2 for v in ec["excl"]["digit"])
          and all(0.33 <= v <= 0.5 for v in ec["excl_par"]["digit"]), {k: v["digit"] for k, v in ec.items()})
    nm5 = list(books[2])[:5]; truth = [apply_rule(books[2][n], x) for n in nm5 for x in held[n][:TEST_PER_FN]]
    memo = ["".join(sorted({y[i] for _, y in full_all[n]})[0] for i in range(DIG)) for n in nm5 for _ in held[n][:TEST_PER_FN]]
    check("seen-output share: 0 for the true answers, 1 for a pair memoriser", seen_output_share(full_all, held, nm5, truth) == 0.0
          and seen_output_share(full_all, held, nm5, memo) == 1.0)
    g = named_stream(books, pool, 5); hits, per_book = 0, [0] * len(books)
    where = {n: i for i, b in enumerate(books) for n in b}
    for _ in range(200_000):
        nm, x = parse(next(g)); hits += x not in pool[nm]; per_book[where[nm]] += 1
    check("the stream uses only pool inputs (200k lines)", hits == 0, hits)
    want = [SHARE_POS] + [(1 - SHARE_POS) / len(BIG_SIZES)] * len(BIG_SIZES)
    got = [c / 200_000 for c in per_book]
    check("book shares as registered (within 0.005)", all(abs(a - b) < 0.005 for a, b in zip(got, want)), [round(v, 3) for v in got])
    nm1 = next(iter(books[1])); ab = books[1][nm1]; full = [(x, apply_rule(ab, x)) for x in pool[nm1]]
    check("oracle: 16 pool examples determine the held-out answers", all(determined(full, x) for x in held[nm1]))
    check("oracle: no example determines nothing", not determined([], held[nm1][0]))
    # two inputs fix (a_i, b_i) at a position when their digits differ by anything but 0 or 5 (5a = 5 mod 10 for odd a)
    check("oracle: one example never determines (b unknown up to a)", not determined(full[:1], held[nm1][0]))
    ex2 = [("0000", apply_rule(ab, "0000")), ("1111", apply_rule(ab, "1111"))]
    check("oracle: inputs 0000 and 1111 determine every answer", all(determined(ex2, x) for x in ("2345", "9876", "5050")))
    ex5 = [("0000", apply_rule(ab, "0000")), ("5555", apply_rule(ab, "5555"))]
    check("oracle: inputs 0000 and 5555 do not (a x 5 is 5 for every a)", not determined(ex5, "1234"))
    s1, s2 = eval_sample(books[3], SEED + 13), eval_sample(books[3], SEED + 13)
    check("frozen eval sample", s1 == s2 and len(s1) == EVAL_FN, len(s1))
    if enc is not None:
        check("tokens: answer digits are tokens 48-57 at DIGIT_POS (3000 lines)", check_tokens(enc) == 0)
    print("  example:", (p_prefix("kqzvw", "3499") + p_answer(apply_rule(ab, "3499"))).strip())
    print("SELFTEST (named aff books)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
