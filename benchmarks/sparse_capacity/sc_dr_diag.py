#!/usr/bin/env python3
# Sparse Capacity, D-R: diagnosis of the large-procedure-book probe on the final e2k s0 checkpoint (DR_PROC_BIG_RESULT.md).
# Per answer digit, teacher forced: right, the input digit moved by pi only, substituted by sigma only, copied, other.
#   python benchmarks/sparse_capacity/sc_dr_diag.py > results/sparse_capacity/dr_e2k_s0/diag.txt
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import sc2_train as T, sc4_train as S4, sc_proc_big as PB, sc_rt_train as RT, sc_dr_train as DR

dev = torch.device("cuda")
data = DR.DataDR("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 0)
m, opt, hws = S4.build_arm(DR.ARMS["e2k"], data.V, 0, dev)
ck = torch.load("E:/SiliconLLM_Artifacts/sparse_capacity/dr/dr_e2k_s0/last.pt", map_location="cpu", weights_only=False, mmap=True)
m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); print("step", ck["step"]); del ck
m.eval(); SEQ = T.SEQ


def preds(items, mb=16):
    out = []
    with torch.no_grad():
        for i in range(0, len(items), mb):
            rows, spans = [], []
            for ctx, ans in items[i:i + mb]:
                seq = (ctx + ans)[-(SEQ + 1):]; rows.append(seq); spans.append((SEQ + 1 - len(ans), len(ans)))
            xy = torch.tensor(rows, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(xy[:, :-1])
            pr = lg.argmax(-1)
            for j, (a0, na) in enumerate(spans):
                out.append((pr[j, a0 - 1:a0 - 1 + na].tolist(), xy[j, a0:a0 + na].tolist()))
    return out


def classify(name, items, xr):
    res = preds(items); c = collections.Counter(); pos_ok = collections.Counter(); fmt = [0, 0]
    for (p, a), (x, rule) in zip(res, xr):
        sig, pi = rule; y = PB.apply_rule(rule, x)
        dpos = [k for k, t in enumerate(a) if 48 <= t <= 57]
        for k, t in enumerate(a):
            if k not in dpos:
                fmt[0] += p[k] == t; fmt[1] += 1
        for i, k in enumerate(dpos):
            d = chr(p[k]) if 48 <= p[k] <= 57 else "?"
            tags = []
            if d == y[i]: tags.append("right")
            if d == x[pi[i]]: tags.append("x[pi[i]] (perm, no sub)")
            if d == str(sig[int(x[i])]): tags.append("sig[x[i]] (sub, no perm)")
            if d == x[i]: tags.append("x[i] (copy)")
            if d == "?": tags.append("not a digit")
            c[" + ".join(tags) or "other digit"] += 1; pos_ok[i] += d == y[i]
    n = len(items)
    print(f"\n{name}: {n} items, answer tokens {len(items[0][1])} of which digits {sum(1 for t in items[0][1] if 48 <= t <= 57)}")
    print(f"  format tokens right: {fmt[0] / fmt[1]:.3f}")
    print("  digit right by position:", [round(pos_ok[i] / n, 3) for i in range(4)])
    for k, v in c.most_common():
        print(f"  {v / (4 * n):.3f}  {k}")


# explicit: rule written in the name
tests = data.etest[:512]; fg = PB.e_stream(data.ekeys, PB.FILL_SEED)
items = [(RT.fill(data, fg, SEQ + 1) + data.enc(PB.e_prefix(r, x)), data.enc(PB.p_answer(PB.apply_rule(r, x)))) for r, x in tests]
classify("explicit", items, [(x, r) for r, x in tests])
# named positive (512): seen and held-out inputs
ctx, un = PB.contexts(data, data.books, data.unseen, data.pool, data.held, SEQ + 1, 128, ("held", "seen"))
b = data.books[0]; names = PB.eval_sample(b, PB.SEED + 10, 128)
for kind, src in (("seen", data.pool), ("held", data.held)):
    xr = [(x, b[nm]) for nm in names for x in src[nm][:PB.TEST_PER_FN]]
    classify(f"named 512, {kind}", ctx[0][1][kind], xr)
print("\nexample line:", (PB.p_prefix(names[0], data.pool[names[0]][0]) + PB.p_answer(PB.apply_rule(b[names[0]], data.pool[names[0]][0]))).strip())
print("example explicit:", (PB.e_prefix(tests[0][0], tests[0][1]) + PB.p_answer(PB.apply_rule(*tests[0]))).strip())
