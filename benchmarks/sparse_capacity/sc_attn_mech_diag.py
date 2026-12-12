# Diagnosis (not a measurement): per-token loss of the rope checkpoint by token role in an explicit line.
import sys, math, random
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, torch.nn.functional as F, numpy as np
import sc_attn_mech as M, sc_aff as A
dev = torch.device("cuda")
data = M.Data("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 5)
m, kinds = M.build("rope", data.V, 0); m = m.to(dev)
ck = torch.load("E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/rope.pt", map_location="cpu", weights_only=False)
m.load_state_dict(ck["model"]); m.eval()
rng = random.Random(3)
roles = {}
def add(k, v): roles.setdefault(k, []).append(v)
for f in A.FAMILIES:
    for it in range(64):
        rule, x = A.random_rule(rng, f), A.rand_digits(rng)
        ctx = []
        while len(ctx) < 600:
            ctx += data.enc(next(data.gens[f]))
        pre = data.enc(A.e_prefix(rule, f, x)); ans = data.enc(A.p_answer(A.apply_rule(rule, x)))
        name = data.enc(A.e_name(rule, f))
        seq = (ctx + pre + ans)[-(M.SEQ + 1):]
        xy = torch.tensor([seq], device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(xy[:, :-1])
        nll = F.cross_entropy(lg.float()[0], xy[0, 1:], reduction="none").cpu().numpy()
        L = len(seq); a0 = L - len(ans); p0 = L - len(ans) - len(pre)
        # target index t predicts seq[t]; nll[t-1]
        for j in range(len(ans)):
            add(f"{f} ans tok{j} '{data.d4.dec([ans[j]]) if hasattr(data.d4,'dec') else ans[j]}'", nll[a0 + j - 1])
        for j in range(len(pre)):
            add(f"{f} pre tok{j:02d} id{pre[j]}", nll[p0 + j - 1])
for k in sorted(roles):
    print(f"{k:40s} {np.mean(roles[k]):.3f}")
print("ln10", math.log(10), "ln4", math.log(4))
