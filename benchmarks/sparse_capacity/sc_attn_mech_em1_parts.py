# Diagnosis (not a measurement) of the amendment-1 checkpoints: per part (copy, mul, add, full) exact, per digit, answer
# loss, and how many distinct digits the model predicts at each answer position.
import sys, random, collections
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, torch.nn.functional as F, numpy as np
import sc_attn_mech as M, sc_aff as A
dev = torch.device("cuda")
data = M.Data("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 5)
CK = "E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/em1/"

def rule_of(kind, rng):
    r = A.random_rule(rng, "aff")
    return ((tuple((1, 0) for _ in r[0]), r[1]) if kind == "copy" else M.part_rule(r, kind))

for arm in sys.argv[1:]:
    m, _ = M.build(arm, data.V, 0); m = m.to(dev)
    m.load_state_dict(torch.load(CK + arm + ".pt", map_location="cpu", weights_only=False)["model"]); m.eval()
    for kind in ("copy", "mul", "add", "full"):
        rng = random.Random(7); fill = M.stream_new_rules("aff", data.tests["aff"][0], 99); rows, spans = [], []
        for _ in range(128):
            r = rule_of(kind, rng); x = A.rand_digits(rng); ans = data.enc(A.p_answer(A.apply_rule(r, x))); ctx = []
            while len(ctx) < M.SEQ + 1: ctx += data.enc(next(fill))
            seq = (ctx + data.enc(A.e_prefix(r, "aff", x)) + ans)[-(M.SEQ + 1):]; rows.append(seq); spans.append(M.SEQ + 1 - len(ans))
        ex, dg, nll, pred = [], [], [], collections.defaultdict(collections.Counter)
        with torch.no_grad():
            for i in range(0, 128, 8):
                xy = torch.tensor(rows[i:i + 8], device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg, _ = m(xy[:, :-1])
                lg = lg.float(); pr = lg.argmax(-1)
                for j, a0 in enumerate(spans[i:i + 8]):
                    pos = [a0 + p for p in M.DIGIT_POS]
                    ok = [bool(pr[j, p - 1] == xy[j, p]) for p in pos]; ex.append(all(ok)); dg.append(ok)
                    nll.append([float(F.cross_entropy(lg[j, p - 1][None], xy[j, p][None])) for p in pos])
                    for k, p in enumerate(pos): pred[k][int(pr[j, p - 1])] += 1
        print(f"{arm:5s} {kind:5s} exact {np.mean(ex):.3f} digit {np.round(np.mean(dg, 0), 3).tolist()} nll {np.round(np.mean(nll, 0), 3).tolist()} "
              f"distinct predicted {[len(pred[k]) for k in range(4)]}", flush=True)
    del m; torch.cuda.empty_cache()
