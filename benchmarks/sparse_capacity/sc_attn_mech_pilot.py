# Diagnosis pilots (not a measurement) for the VOID mechanism test: the rope arm on sub-tasks of aff.
#   copy: y = x (a = 1, b = 0)            -> position lookup of x only
#   add:  y = x + b (a = 1)               -> 2-way interaction (b from the name, x from the input)
#   mix:  1/3 add, 1/3 mul (b = 0), 1/3 full aff -> full aff exact on held-out rules
import sys, json, random, time
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, numpy as np
import sc_attn_mech as M, sc_aff as A
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(M.GPU_FRACTION, 0)
TEST = set(r for r, _ in A.test_set("aff")[0])

def rule_of(kind, rng):
    ab, pi = A.random_rule(rng, "aff")
    if kind == "copy": ab = tuple((1, 0) for _ in ab)
    if kind == "add": ab = tuple((1, b) for _, b in ab)
    if kind == "mul": ab = tuple((a, 0) for a, _ in ab)
    return ab, pi

def gen(kinds, seed):
    rng = random.Random(seed)
    while True:
        k = kinds[rng.randrange(len(kinds))]; r = rule_of(k, rng)
        if r in TEST: continue
        yield A.line(r, "aff", A.rand_digits(rng))

class D(M.Data):
    kinds = ("aff",)
    def reset(s, lines_done):
        s.g = gen(s.kinds, s.seed); s.buf = []; s.lines = 0; s.counts = {}
    def _line(s):
        s.lines += 1; return s.enc(next(s.g))

def eval_kind(m, data, kind, n=256):
    rng = random.Random(77); fill = gen(data.kinds, 4242); ex, dg = [], []
    m.eval()
    with torch.no_grad():
        rows, spans = [], []
        for _ in range(n):
            r = rule_of(kind, rng); x = A.rand_digits(rng)
            ans = data.enc(A.p_answer(A.apply_rule(r, x))); ctx = []
            while len(ctx) < M.SEQ + 1: ctx += data.enc(next(fill))
            seq = (ctx + data.enc(A.e_prefix(r, "aff", x)) + ans)[-(M.SEQ + 1):]
            rows.append(seq); spans.append((M.SEQ + 1 - len(ans), len(ans)))
        for i in range(0, n, 16):
            xy = torch.tensor(rows[i:i + 16], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = m(xy[:, :-1])
            pr = lg.argmax(-1)
            for j, (a0, na) in enumerate(spans[i:i + 16]):
                ok = (pr[j, a0 - 1:a0 - 1 + na] == xy[j, a0:a0 + na]).cpu().numpy()
                ex.append(ok.all()); dg.append([ok[p] for p in M.DIGIT_POS])
    m.train()
    return round(float(np.mean(ex)), 3), [round(float(v), 3) for v in np.mean(dg, 0)]

def pilot(name, kinds, steps, reads):
    D.kinds = kinds; M.DECAY_FROM = int(0.9 * steps)
    data = D(DATA, 1000); m, _ = M.build("rope", data.V, 0); m = m.to(dev); opt = M.make_opt(m); t0 = time.time()
    for i in range(steps):
        loss, gn = M.train_step(m, opt, data.batch(M.MB).to(dev), i, steps, 16)
        if (i + 1) % 250 == 0 or i + 1 == steps:
            r = {k: eval_kind(m, data, k) for k in reads}
            print(json.dumps(dict(pilot=name, step=i + 1, loss=round(loss, 4), wall_min=round((time.time() - t0) / 60, 1), **r)), flush=True)
    if "aff" in kinds:
        print(json.dumps(dict(pilot=name, heldout_aff=M.eval_family(m, data, dev, "aff", 512))), flush=True)
    del m, opt; torch.cuda.empty_cache()

which = sys.argv[1:] or ["copy", "add", "mix"]
if "copy" in which: pilot("copy", ("copy",), 750, ("copy",))
if "add" in which: pilot("add", ("add",), 1500, ("add",))
if "mix" in which: pilot("mix", ("add", "mul", "aff"), 3000, ("add", "mul", "aff"))
