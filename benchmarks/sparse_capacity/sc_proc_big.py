#!/usr/bin/env python3
# Sparse Capacity, D-R probe "rubrica di procedure grande". Protocol: docs/research/SPARSE_CAPACITY/DR_PROC_BIG_PROTOCOL.md.
#
# Many named procedures, each its own: a random bijection of the ten digits (sigma) and a random permutation of the
# four positions (pi), y[i] = sigma[x[pi[i]]]. About 26.4 bits per function, like the 8-digit value of a K entry
# (26.6 bits); no two functions of the books share a rule, so a name never points at a shared rule. Lines:
#     assert f_kqzvw("3 8 1 2") == "4 9 2 3"
# Each function is trained on a fixed pool of POOL inputs. The test asks the pool (SEEN: pairs that could be stored as
# facts) and inputs never used with the function (HELD-OUT: the function must be applied). Books: a small named
# positive (512 functions) and five large books 2x apart in size. The explicit book of this family writes the rule in
# the call (sub_3_8_2_0_1_9_4_7_5_6__perm_2_0_3_1): nothing to remember, only to execute (the planted positive).
import itertools, random, string

DIG, POOL, TEST_PER_FN = 4, 16, 4
POS_SIZE = 512
BIG_SIZES = (2048, 4096, 8192, 16384, 32768)
SHARE_POS = 1 / 12                     # of the named share: the positive book; the rest split evenly over BIG_SIZES
SEED, EVAL_FN, UNSEEN, E_TEST, BLIND_RULES = 97531, 1024, 1024, 2048, 64


def random_rule(rng):
    while True:
        sigma = list(range(10)); rng.shuffle(sigma); pi = list(range(DIG)); rng.shuffle(pi)
        if sigma != list(range(10)) or pi != list(range(DIG)):              # never the identity
            return tuple(sigma), tuple(pi)


def apply_rule(rule, s):
    sigma, pi = rule
    return "".join(str(sigma[int(s[pi[i]])]) for i in range(DIG))


def rand_digits(rng):
    return "".join(rng.choice("0123456789") for _ in range(DIG))


def make_books(forbidden=(), seed=SEED):
    """Books [positive, *BIG_SIZES] of {name: rule}, UNSEEN control functions, and per function a training pool of POOL
    inputs and TEST_PER_FN held-out inputs outside the pool. Rules are unique over everything. `forbidden`: names to
    avoid (K's names, the old P names)."""
    rng = random.Random(seed); names = set(forbidden); rules = set(); books = []
    def new_fn():
        while True:
            nm = "".join(rng.choice(string.ascii_lowercase) for _ in range(5))
            if nm not in names:
                break
        while True:
            r = random_rule(rng)
            if r not in rules:
                break
        names.add(nm); rules.add(r); return nm, r
    for size in (POS_SIZE,) + BIG_SIZES:
        books.append(dict(new_fn() for _ in range(size)))
    unseen = dict(new_fn() for _ in range(UNSEEN))
    pool, held = {}, {}
    for b in books + [unseen]:
        for nm in b:
            xs = set()
            while len(xs) < POOL + TEST_PER_FN:
                xs.add(rand_digits(rng))
            xs = sorted(xs); rng.shuffle(xs)
            pool[nm], held[nm] = xs[:POOL], xs[POOL:]
    return books, unseen, pool, held


def spaced(x):
    return " ".join(x)


def p_prefix(name, x):
    return f'assert f_{name}("{spaced(x)}") == '


def p_answer(y):
    return f'"{spaced(y)}"\n'


def e_name(rule):
    sigma, pi = rule
    return "sub_" + "_".join(map(str, sigma)) + "__perm_" + "_".join(map(str, pi))


def e_prefix(rule, x):
    return f'assert {e_name(rule)}("{spaced(x)}") == '


def named_stream(books, pool, seed):
    """Endless training lines: the positive book with share SHARE_POS of the lines, the large books evenly with the rest;
    a function uniformly in its book; an input uniformly from its pool."""
    rng = random.Random(seed); lists = [list(b.items()) for b in books]
    w = [SHARE_POS] + [(1 - SHARE_POS) / (len(books) - 1)] * (len(books) - 1)
    while True:
        nm, rule = rng.choice(rng.choices(lists, weights=w)[0])
        x = rng.choice(pool[nm])
        yield p_prefix(nm, x) + p_answer(apply_rule(rule, x))


def e_test_set(seed=SEED + 1, n=E_TEST):
    rng = random.Random(seed); out, keys = [], set()
    while len(out) < n:
        rule = random_rule(rng); x = rand_digits(rng); k = (e_name(rule), x)
        if k not in keys:
            keys.add(k); out.append((rule, x))
    return out, keys


def e_stream(keys, seed):
    rng = random.Random(seed)
    while True:
        rule = random_rule(rng); x = rand_digits(rng)
        if (e_name(rule), x) not in keys:
            yield e_prefix(rule, x) + p_answer(apply_rule(rule, x))


def eval_sample(book, seed, n=EVAL_FN):
    """The frozen sample of EVAL_FN functions of a book (all of them if the book is smaller), in a fixed random order; a
    curve reading takes its first n."""
    names = sorted(book)
    names = names if len(names) <= EVAL_FN else random.Random(seed).sample(names, EVAL_FN)
    return names[:n]


PERMS = list(itertools.permutations(range(DIG)))


def determined(examples, x):
    """True when every (sigma, pi) consistent with the examples [(input, output)] gives the same answer on x: the data
    pin the answer down. sigma is a bijection, so 9 known digits force the tenth."""
    answers = set()
    for pi in PERMS:
        m, inv, ok = {}, {}, True
        for xi, yi in examples:
            for i in range(DIG):
                d, o = int(xi[pi[i]]), int(yi[i])
                if m.get(d, o) != o or inv.get(o, d) != d:
                    ok = False; break
                m[d] = o; inv[o] = d
            if not ok:
                break
        if not ok:
            continue
        if len(m) == 9:
            m[(set(range(10)) - set(m)).pop()] = (set(range(10)) - set(inv)).pop()
        need = [int(x[pi[i]]) for i in range(DIG)]
        if any(d not in m for d in need):
            return False
        answers.add(tuple(m[d] for d in need))
        if len(answers) > 1:
            return False
    return len(answers) == 1


def replay(books, pool, seed, n_lines, wanted):
    """The training lines a run actually emitted (its named stream, seed and line count): for the functions in `wanted`,
    the list of emitted (input, output) examples."""
    g = named_stream(books, pool, seed); ex = {nm: [] for nm in wanted}
    for _ in range(n_lines):
        line = next(g); nm = line[len("assert f_"):len("assert f_") + 5]
        if nm in ex:
            x = line.split('("')[1][:2 * DIG - 1].replace(" ", ""); y = line.split('== "')[1][:2 * DIG - 1].replace(" ", "")
            ex[nm].append((x, y))
    return ex


def oracle_from_log(books, pool, held, ex):
    """The oracle ceiling from the examples a run actually trained on (the trainer's log of named lines that lay whole
    inside a training window): ex = {name: [(input, output), ...]}. Same output as oracle()."""
    out = {}
    for bi, b in enumerate(books):
        names = eval_sample(b, SEED + 10 + bi)
        det = [determined(ex.get(nm, []), x) for nm in names for x in held[nm][:TEST_PER_FN]]
        cnt = [sum(e[0] == x for e in ex.get(nm, [])) for nm in names for x in pool[nm][:TEST_PER_FN]]
        out[str(len(b))] = dict(ceiling=sum(det) / len(det), held_determined=det, seen_counts=cnt,
                                lines_per_fn=sum(len(ex.get(nm, [])) for nm in names) / len(names))
    return out


def oracle(books, pool, held, seed, n_lines):
    """Per large book, on the frozen sample: the oracle ceiling (share of held-out items the emitted lines determine)
    and, for the seen items, how many times each was emitted. The deciding book needs a ceiling of at least 0.8."""
    samples = [eval_sample(b, SEED + 10 + bi) for bi, b in enumerate(books)]
    ex = replay(books, pool, seed, n_lines, {nm for s in samples for nm in s})
    out = {}
    for bi, b in enumerate(books):
        det = [determined(ex[nm], x) for nm in samples[bi] for x in held[nm][:TEST_PER_FN]]
        cnt = [sum(e[0] == x for e in ex[nm]) for nm in samples[bi] for x in pool[nm][:TEST_PER_FN]]
        out[str(len(b))] = dict(ceiling=sum(det) / len(det), held_determined=det, seen_counts=cnt,
                                lines_per_fn=sum(len(ex[nm]) for nm in samples[bi]) / len(samples[bi]))
    return out


def paired_se(a, b):
    """SE of the mean per-function difference between two arms on the same functions."""
    return cluster_se([u - v for u, v in zip(a, b)])


def cluster_se(per_fn):
    """Standard error of the mean over functions (the 4 answers of one function are not independent)."""
    n = len(per_fn); mu = sum(per_fn) / n
    return (sum((v - mu) ** 2 for v in per_fn) / (n - 1) / n) ** 0.5 if n > 1 else 0.0


FILL_SEED = 424242


def contexts(data, books, unseen, pool, held, need, n_fn=EVAL_FN, kinds=("held", "seen")):
    """The questions with their contexts, rebuilt from a fixed filler seed at every call, so two arms (and two calls)
    see the same tokens: per book (held, seen) lists of (context, answer), and the unseen-name list."""
    import sc_rt_train as RT
    fg = named_stream(books, pool, FILL_SEED); out = []
    for bi, b in enumerate(books):
        names = eval_sample(b, SEED + 10 + bi, n_fn); per = {}
        for kind, src in [(k, held if k == "held" else pool) for k in kinds]:
            per[kind] = [(RT.fill(data, fg, need, f"f_{nm}(") + data.enc(p_prefix(nm, x)), data.enc(p_answer(apply_rule(b[nm], x))))
                         for nm in names for x in src[nm][:TEST_PER_FN]]
        out.append((names, per))
    un = [(RT.fill(data, fg, need) + data.enc(p_prefix(nm, x)), data.enc(p_answer(apply_rule(unseen[nm], x))))
          for nm in sorted(unseen)[:n_fn] for x in held[nm][:TEST_PER_FN]]
    return out, un


def score_both(model, items, dev, mb):
    """One forward per item: exact match of all answer tokens (greedy, as sc2_train.score_items) and the fraction of
    answer tokens right (as sc_rt_train.score_tokens)."""
    import torch, sc2_train as T
    SEQ = T.SEQ; model.eval(); ok, tok = [], []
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
                hit = (pred[j, a0 - 1:a0 - 1 + na] == xy[j, a0:a0 + na]).float()
                ok.append(bool(hit.min() > 0)); tok.append(float(hit.mean()))
    model.train()
    return ok, tok


def eval_explicit(model, data, dev, mb, etest, ekeys, n=None):
    """The explicit book of this family (a reading): exact match on held-out (rule, input) pairs, contexts from the
    explicit stream with a fixed seed; control: copy of the input."""
    import sc2_train as T, sc_rt_train as RT
    tests = etest if n is None else etest[:n]; fg = e_stream(ekeys, FILL_SEED)
    items = [(RT.fill(data, fg, T.SEQ + 1) + data.enc(e_prefix(r, x)), data.enc(p_answer(apply_rule(r, x)))) for r, x in tests]
    ok, tok = score_both(model, items, dev, mb)
    return dict(acc=sum(ok) / len(ok), tok_acc=sum(tok) / len(tok), n=len(ok),
                ctl_copy=sum(x == apply_rule(r, x) for r, x in tests) / len(tests))


def evaluate(model, data, dev, mb, books, unseen, pool, held, n_fn=EVAL_FN, kinds=("held", "seen")):
    """Per book: held-out and seen accuracy (exact, all answer tokens greedy) with per-item results (for the pairing and
    the oracle filter), the SE over functions, token accuracy, and the controls: copy, the best of BLIND_RULES rules of
    the unseen controls applied to every tested function (name-blind), and the unseen names (the model on names it
    never saw, exact and per token: the practical floor)."""
    import sc2_train as T, sc_rt_train as RT
    SEQ = T.SEQ; out = {}
    ctx, un = contexts(data, books, unseen, pool, held, SEQ + 1, n_fn, kinds)
    blind = random.Random(SEED + 20).sample(sorted(unseen.values()), BLIND_RULES)
    def run(items):
        return score_both(model, items, dev, mb)
    for bi, b in enumerate(books):
        names, per = ctx[bi]; size = len(b); rec = dict(size=size, n_fn=len(names))
        for kind in kinds:
            ok, tok = run(per[kind])
            per_fn = [sum(ok[i:i + TEST_PER_FN]) / TEST_PER_FN for i in range(0, len(ok), TEST_PER_FN)]
            rec[kind] = dict(acc=sum(ok) / len(ok), se_fn=cluster_se(per_fn), tok_acc=sum(tok) / len(tok), n=len(ok),
                             items=[int(v) for v in ok])
        tests = [(nm, x) for nm in names for x in held[nm][:TEST_PER_FN]]
        rec["ctl_copy"] = sum(x == apply_rule(b[nm], x) for nm, x in tests) / len(tests)
        rec["ctl_blind"] = max(sum(apply_rule(r, x) == apply_rule(b[nm], x) for nm, x in tests) / len(tests) for r in blind)
        rec["ctl_blind_digit"] = max(sum(a == c for nm, x in tests for a, c in zip(apply_rule(r, x), apply_rule(b[nm], x)))
                                     / (DIG * len(tests)) for r in blind)
        out[str(size)] = rec
    ok, tok = run(un)
    out["unseen"] = dict(acc=sum(ok) / len(ok), tok_acc=sum(tok) / len(tok), n=len(ok))
    return out


def check_tokens(enc, n=3000):
    """With the phase-2 BPE: every digit of the answer, of the input and of the explicit name is its own token."""
    rng = random.Random(0); bad = 0
    for _ in range(n):
        x, y, rule = rand_digits(rng), rand_digits(rng), random_rule(rng)
        for pre in (p_prefix("abcde", x), e_prefix(rule, x)):
            bad += enc(pre) + enc(p_answer(y)) != enc(pre + p_answer(y))
        bad += [i for i in enc(p_answer(y)) if 48 <= i <= 57] != [48 + int(c) for c in y]
        want = [str(d) for d in rule[0]] + [str(d) for d in rule[1]]
        bad += [i for i in enc(e_name(rule)) if 48 <= i <= 57] != [48 + int(c) for c in want]
    return bad


def selftest(enc=None, forbidden=()):
    res = []
    def check(name, ok, val=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name:<78} {val}")
    import itertools
    allin = ["".join(p) for p in itertools.product("0123456789", repeat=DIG)]
    r = random_rule(random.Random(1))
    check("a rule is a bijection on the 10^4 strings", len({apply_rule(r, s) for s in allin}) == len(allin))
    check("example: sigma, pi applied as y[i] = sigma[x[pi[i]]]",
          apply_rule(((9, 8, 7, 6, 5, 4, 3, 2, 1, 0), (3, 2, 1, 0)), "3812") == "7816", apply_rule(((9, 8, 7, 6, 5, 4, 3, 2, 1, 0), (3, 2, 1, 0)), "3812"))
    books, unseen, pool, held = make_books(forbidden)
    check("book sizes", [len(b) for b in books] == [POS_SIZE, *BIG_SIZES], [len(b) for b in books])
    names = [n for b in books for n in b] + list(unseen)
    check("names unique, with the unseen controls, none forbidden", len(set(names)) == len(names) and not set(names) & set(forbidden), len(names))
    rules = [v for b in books for v in b.values()] + list(unseen.values())
    check("rules unique over all functions (no shared rule to point at)", len(set(rules)) == len(rules), len(rules))
    check("held-out inputs never in the pool", all(not set(held[n]) & set(pool[n]) for n in names))
    g = named_stream(books, pool, 5); hits, per_book = 0, [0] * len(books)
    where = {n: i for i, b in enumerate(books) for n in b}
    for _ in range(200_000):
        line = next(g); nm = line[len("assert f_"):len("assert f_") + 5]; x = line.split('("')[1][:2 * DIG - 1].replace(" ", "")
        hits += x in held[nm] or x not in pool[nm]; per_book[where[nm]] += 1
    check("the stream uses only pool inputs (200k lines)", hits == 0, hits)
    want = [SHARE_POS] + [(1 - SHARE_POS) / len(BIG_SIZES)] * len(BIG_SIZES)
    got = [c / 200_000 for c in per_book]
    check("book shares as registered (within 0.005)", all(abs(a - b) < 0.005 for a, b in zip(got, want)), [round(v, 3) for v in got])
    et, ek = e_test_set(); eg = e_stream(ek, 5); leak = 0
    for _ in range(50_000):
        line = next(eg); leak += (line[len("assert "):line.index('("')], line.split('("')[1][:2 * DIG - 1].replace(" ", "")) in ek
    check("explicit stream never generates a held-out (rule, input) pair (50k lines)", leak == 0, leak)
    s1, s2 = eval_sample(books[3], SEED + 13), eval_sample(books[3], SEED + 13)
    check("frozen eval sample", s1 == s2 and len(s1) == EVAL_FN, len(s1))
    nm1 = next(iter(books[1])); r1 = books[1][nm1]; full = [(x, apply_rule(r1, x)) for x in pool[nm1]]
    check("oracle: 16 pool examples determine the held-out answers of a function", all(determined(full, x) for x in held[nm1]))
    check("oracle: no example determines nothing", not determined([], held[nm1][0]))
    if enc is not None:
        class D: pass
        d = D(); d.enc = enc
        sm = [b if i < 2 else dict(list(b.items())[:EVAL_FN]) for i, b in enumerate(books)]
        c1, u1 = contexts(d, sm[:2], dict(list(unseen.items())[:8]), pool, held, 513)
        c2, u2 = contexts(d, sm[:2], dict(list(unseen.items())[:8]), pool, held, 513)
        check("contexts identical across two calls (pairing between arms)", c1 == c2 and u1 == u2)
        o = oracle(books, pool, held, 6000, 400_000)
        check("oracle ceiling on a 400k-line replay, per book (reading)", True, {k: round(v["ceiling"], 3) for k, v in o.items()})
    if enc is not None:
        bad = check_tokens(enc)
        check("tokens: every digit of input, answer and explicit name is its own token (3000 lines)", bad == 0, bad)
    print("  example:", (p_prefix("kqzvw", "3812") + p_answer(apply_rule(r, "3812"))).strip())
    print("  example:", (e_prefix(r, "3812") + p_answer(apply_rule(r, "3812"))).strip())
    print("SELFTEST (large procedure books)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    enc = None
    if len(sys.argv) > 1:                                                   # the phase-2 BPE file, for the token check
        from sc2_train import Bpe
        bpe = Bpe.load(sys.argv[1]); enc = lambda t: bpe.encode(t.encode())
    import sc2_probes as PR, sc_proc as PP
    kb, ku = PR.make_books(); old, oldu, _ = PP.make_pbooks()
    forbidden = {n for b in kb for n in b} | {n for n, _ in ku} | {n for b in old for n in b} | set(oldu)
    sys.exit(0 if selftest(enc, forbidden) else 1)
