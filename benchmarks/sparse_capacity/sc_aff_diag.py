#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: diagnosis of the explicit calibration on its final checkpoint (AFF_CALIB_RESULT.md).
# Per answer digit (teacher forced), what the model predicts: right (a x + b), only b added (x + b), only a applied
# (a x), the input digit (copy), other. x is x[pi[i]] for affperm and x[i] for aff.
#   python benchmarks/sparse_capacity/sc_aff_diag.py > results/sparse_capacity/aff_calib/diag.txt
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import sc4_train as S4, sc_rt_train as RT, sc_aff as A, sc_aff_calib as C

dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
data = C.DataA("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"); arm = S4.ARMS["e2k"]
m, opt, hws = S4.build_arm(arm, data.d4.V, 0, dev)
ck = torch.load(os.path.join(C.CKPT_DIR, "aff_calib.pt"), map_location="cpu", weights_only=False, mmap=True)
m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); print("step", ck["step"]); del ck
m.eval(); SEQ = C.SEQ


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


for f in A.FAMILIES:
    tests = data.tests[f][0][:512]; fg = A.stream(f, data.tests[f][1], A.FILL_SEED)
    items = [(RT.fill(data.d4, fg, SEQ + 1) + data.d4.enc(A.e_prefix(r, f, x)), data.d4.enc(A.p_answer(A.apply_rule(r, x)))) for r, x in tests]
    res = preds(items); c = collections.Counter(); pos = collections.Counter(); by_a = collections.defaultdict(lambda: [0, 0])
    for (p, a), (rule, x) in zip(res, tests):
        ab, pi = rule; dpos = [k for k, t in enumerate(a) if 48 <= t <= 57]
        for i, k in enumerate(dpos):
            d = int(chr(p[k])) if 48 <= p[k] <= 57 else None; xi = int(x[pi[i]]); aa, bb = ab[i]
            tags = []
            if d == (aa * xi + bb) % 10: tags.append("right")
            if d == (xi + bb) % 10: tags.append("x+b")
            if d == (aa * xi) % 10: tags.append("a*x")
            if d == xi: tags.append("copy")
            if d is None: tags.append("not a digit")
            c[" + ".join(tags) or "other"] += 1; pos[i] += d == (aa * xi + bb) % 10
            by_a[aa][0] += d == (aa * xi + bb) % 10; by_a[aa][1] += 1
    n = len(tests)
    print(f"\n{f}: {n} held-out pairs; digit right by position {[round(pos[i] / n, 3) for i in range(4)]}")
    print("  digit right by a: " + ", ".join(f"a={k}: {v[0] / v[1]:.3f}" for k, v in sorted(by_a.items())))
    for k, v in c.most_common(8):
        print(f"  {v / (4 * n):.3f}  {k}")
