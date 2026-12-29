"""F6_MIXED section 5: collisions of one head (layer 1, head 0 of each order), weighted by frequency, on the first 60 M training tokens:
the share of the n-gram occurrences that fall in a row where their n-gram is the most frequent (F6_ENGRAM section 2)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc2_train as T
import sc6_engram as EG
DATA = sys.argv[1] if len(sys.argv) > 1 else "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
d = T.Data(DATA, 5000)
canon, Vc = EG.canonical_map(d.bpe.exp_bytes, d.V)
canon = np.asarray(canon, dtype=np.int64)
N = 60_000_000
c = canon[np.asarray(d.ids[:N], dtype=np.int64)]
layer = EG.LAYERS[0]
rng = np.random.default_rng(EG.HASH_SEED + 10007 * layer)
mult = rng.integers(1, 1 << 30, size=max(EG.ORDERS)) * 2 + 1
out = {}
for rows in (EG.ROWS, EG.MIX_ROWS):
    ps = EG.primes_around(rows, len(EG.ORDERS) * EG.HEADS)
    for j, n in enumerate(EG.ORDERS):
        p = ps[j * EG.HEADS]                                   # head 0 of this order
        T_ = len(c) - (n - 1)
        sh = [c[n - 1 - k: n - 1 - k + T_] for k in range(n)]  # sh[k] = token at t - k
        mix = sh[0] * mult[0]
        for k in range(1, n):
            mix = np.bitwise_xor(mix, sh[k] * mult[k])
        key = sh[0].copy()
        for k in range(1, n):
            key = key * Vc + sh[k]                              # exact n-gram id
        uk, inv, cnt = np.unique(key, return_index=True, return_counts=True)
        row = np.remainder(mix[inv], p)
        order = np.lexsort((-cnt, row))                         # by row, then count descending
        r_s, c_s = row[order], cnt[order]
        first = np.r_[True, r_s[1:] != r_s[:-1]]
        share = c_s[first].sum() / cnt.sum()
        out[f"rows{rows}_n{n}"] = dict(prime=int(p), distinct=int(len(uk)), share_top=round(float(share), 4))
        print(rows, n, out[f"rows{rows}_n{n}"], flush=True)
OUT = os.path.join(HERE, "..", "..", "results", "sparse_capacity", "f6m_collisions.json")
out["tokens"] = N
json.dump(out, open(OUT, "w"), indent=1)
print("written", os.path.normpath(OUT))
