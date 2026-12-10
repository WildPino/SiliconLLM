#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: the two procedure families of the explicit calibration (AFF_CALIB_PROTOCOL.md).
#   affperm: y[i] = a_i * x[pi[i]] + b_i (mod 10), a_i in {1, 3, 7, 9}, b_i in 0-9, pi a permutation of the 4 positions:
#            40^4 * 24 functions, ~25.9 bits;
#   aff:     y[i] = a_i * x[i] + b_i (mod 10): 40^4 functions, ~21.3 bits, no position indirection.
# Built from the operations phase 4 already executes (add, mul, perm), with one coefficient pair per position. The
# explicit line writes the rule in the call:
#   assert lin_3_2_7_0_1_5_9_9__perm_1_0_3_2("7 0 0 5") == "2 9 0 9"
#   python benchmarks/sparse_capacity/sc_aff.py --selftest
import argparse, itertools, math, random, sys

DIG, A_SET = 4, (1, 3, 7, 9)
FAMILIES = ("affperm", "aff")
SEED, E_TEST = 24680, 2048
FILL_SEED = 424242


def random_rule(rng, fam):
    ab = tuple((rng.choice(A_SET), rng.randrange(10)) for _ in range(DIG))
    pi = tuple(rng.sample(range(DIG), DIG)) if fam == "affperm" else tuple(range(DIG))
    return ab, pi


def apply_rule(rule, s):
    ab, pi = rule; x = [int(c) for c in s]
    return "".join(str((a * x[pi[i]] + b) % 10) for i, (a, b) in enumerate(ab))


def rand_digits(rng):
    return "".join(rng.choice("0123456789") for _ in range(DIG))


def spaced(x):
    return " ".join(x)


def e_name(rule, fam):
    ab, pi = rule
    n = "lin_" + "_".join(f"{a}_{b}" for a, b in ab)
    return n + ("__perm_" + "_".join(map(str, pi)) if fam == "affperm" else "")


def e_prefix(rule, fam, x):
    return f'assert {e_name(rule, fam)}("{spaced(x)}") == '


def p_answer(y):
    return f'"{spaced(y)}"\n'


def line(rule, fam, x):
    return e_prefix(rule, fam, x) + p_answer(apply_rule(rule, x))


def test_set(fam, n=E_TEST):
    """The held-out (rule, input) pairs of a family; the training streams never emit one of them."""
    rng = random.Random(SEED + FAMILIES.index(fam)); out, keys = [], set()
    while len(out) < n:
        rule, x = random_rule(rng, fam), rand_digits(rng)
        if (rule, x) not in keys:
            keys.add((rule, x)); out.append((rule, x))
    return out, keys


def stream(fam, keys, seed):
    rng = random.Random(seed)
    while True:
        rule, x = random_rule(rng, fam), rand_digits(rng)
        if (rule, x) not in keys:
            yield line(rule, fam, x)


def check_tokens(enc, n=2000):
    """With the phase-2 BPE: prefix and answer tokenize apart as together; every digit of the answer and of the name is
    its own token."""
    rng = random.Random(0); bad = 0
    for _ in range(n):
        for fam in FAMILIES:
            rule, x = random_rule(rng, fam), rand_digits(rng); y = apply_rule(rule, x); pre = e_prefix(rule, fam, x)
            bad += enc(pre) + enc(p_answer(y)) != enc(pre + p_answer(y))
            bad += [i for i in enc(p_answer(y)) if 48 <= i <= 57] != [48 + int(c) for c in y]
            want = [str(v) for ab in rule[0] for v in ab] + ([str(p) for p in rule[1]] if fam == "affperm" else [])
            bad += [i for i in enc(e_name(rule, fam)) if 48 <= i <= 57] != [48 + int(c) for c in want]
    return bad


def selftest(enc=None):
    res = []
    def check(name, ok, val=""):
        res.append(bool(ok)); print(f"  {'ok  ' if ok else 'FAIL'} {name} {val}")
    allin = ["".join(p) for p in itertools.product("0123456789", repeat=DIG)]
    rng = random.Random(1)
    for fam in FAMILIES:
        r = random_rule(rng, fam)
        check(f"{fam}: a rule is a bijection on the 10^4 inputs", len({apply_rule(r, s) for s in allin}) == len(allin))
    r = ((((3, 2), (7, 0), (1, 5), (9, 9))), (1, 0, 3, 2))
    check("worked example", apply_rule(r, "7005") == "2909" and line(r, "affperm", "7005") ==
          'assert lin_3_2_7_0_1_5_9_9__perm_1_0_3_2("7 0 0 5") == "2 9 0 9"\n', line(r, "affperm", "7005").strip())
    check("aff keeps positions", apply_rule((r[0], (0, 1, 2, 3)), "7005") == "3054")
    check("bits per function", True, {f: round(math.log2(40 ** 4 * (24 if f == "affperm" else 1)), 1) for f in FAMILIES})
    for fam in FAMILIES:
        t, keys = test_set(fam); g = stream(fam, keys, 7)
        seen = set()
        for _ in range(50_000):
            ln = next(g); seen.add(ln)
        held = {line(r, fam, x) for r, x in t}
        check(f"{fam}: no test pair in 50k training lines", not (seen & held))
        rules_t = {r for r, _ in t}
        check(f"{fam}: test pairs distinct (rules may repeat by chance; reading)", len({(r, x) for r, x in t}) == len(t), f"distinct rules {len(rules_t)}")
    if enc is not None:
        check("digits one token each with this BPE, prefix and answer tokenize apart", check_tokens(enc) == 0)
    print("SELFTEST (affine families)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    sys.exit(0 if selftest() else 1)
