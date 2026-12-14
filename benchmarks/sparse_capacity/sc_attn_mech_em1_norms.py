# Diagnosis (not a measurement): per block, residual norm and the norm of what mix and mlp add; SSM dt; for the
# attention layers, the weight a query at the answer digit puts on the matching input digit; at init and at the end.
import sys, random
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, torch.nn.functional as F, numpy as np
import sc_attn_mech as M, sc_aff as A
dev = torch.device("cuda"); torch.manual_seed(0)
data = M.Data("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 5)
CK = "E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/em1/"
M.ARMS["a1r"] = dict(D=256, L=8, H=8, swa=(5,), rope=True, micro=16)
M.ARMS["a2r"] = dict(D=256, L=8, H=8, swa=(1, 5), rope=True, micro=16)
rng = random.Random(7); fill = M.stream_new_rules("aff", data.tests["aff"][0], 99); rows, spans, xpos = [], [], []
for _ in range(32):
    r = A.random_rule(rng, "aff"); x = A.rand_digits(rng); ans = data.enc(A.p_answer(A.apply_rule(r, x))); ctx = []
    while len(ctx) < M.SEQ + 1: ctx += data.enc(next(fill))
    pre = data.enc(A.e_prefix(r, "aff", x)); seq = (ctx + pre + ans)[-(M.SEQ + 1):]; rows.append(seq)
    a0 = M.SEQ + 1 - len(ans); spans.append(a0)
    dpos = [i for i, t in enumerate(seq[:a0]) if 48 <= t <= 57][-4:]   # last four digit tokens before the answer = x
    xpos.append(dpos)
xy = torch.tensor(rows, device=dev)

def probe(m, tag):
    m.eval(); kinds = [type(b.mix).__name__ for b in m.blocks]; out = []
    st = {}
    def hook_mix(i):
        def f(mod, inp, o): st[("mix", i)] = o.detach().float()
        return f
    def hook_mlp(i):
        def f(mod, inp, o): st[("mlp", i)] = o.detach().float()
        return f
    hs = []
    for i, b in enumerate(m.blocks):
        hs.append(b.mix.register_forward_hook(hook_mix(i))); hs.append(b.mlp.register_forward_hook(hook_mlp(i)))
    attw = {}
    for i, b in enumerate(m.blocks):
        if "SWA" in kinds[i]:
            def fa(mod, inp, o, i=i):
                x = inp[0]; B, L, D = x.shape; H, hd = mod.H, mod.hd
                q, k, v = mod.qkv(x).split(D, dim=-1)
                q = q.view(B, L, H, hd).transpose(1, 2).float(); k = k.view(B, L, H, hd).transpose(1, 2).float()
                if "RoPE" in type(mod).__name__:
                    th = 10000.0 ** (-torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd)
                    ang = torch.arange(L, device=x.device, dtype=torch.float32)[:, None] * th[None]; c, sn = ang.cos(), ang.sin()
                    def rot(t):
                        e, o_ = t[..., 0::2], t[..., 1::2]; return torch.stack((e * c - o_ * sn, e * sn + o_ * c), -1).flatten(-2)
                    q, k = rot(q), rot(k)
                att = (q @ k.transpose(-1, -2)) / hd ** .5; idx = torch.arange(L, device=x.device)
                mask = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - mod.win)
                attw[i] = att.masked_fill(~mask, float("-inf")).softmax(-1)
            hs.append(b.mix.register_forward_hook(fa))
    resid = []
    with torch.no_grad():
        x = m.emb(xy[:, :-1]); resid.append(x.float().norm(dim=-1).mean().item())
        for b in m.blocks:
            x = b(x); resid.append(x.float().norm(dim=-1).mean().item())
        lg = m.head(m.norm_f(x)).float()
    for h in hs: h.remove()
    ans_nll = np.mean([float(F.cross_entropy(lg[j, a0 + p - 1][None], xy[j, a0 + p][None])) for j, a0 in enumerate(spans) for p in M.DIGIT_POS])
    print(f"== {tag}  answer nll {ans_nll:.3f}  emb norm {resid[0]:.2f}")
    for i, b in enumerate(m.blocks):
        line = f"  L{i} {kinds[i][:7]:7s} resid {resid[i+1]:7.2f}  |mix| {st[('mix', i)].norm(dim=-1).mean():7.2f}  |mlp| {st[('mlp', i)].norm(dim=-1).mean():7.2f}"
        if hasattr(b.mix, "dt_proj"):
            line += f"  dt_bias softplus mean {F.softplus(b.mix.dt_proj.bias.float()).mean():.3f}"
        if i in attw:   # query = position predicting answer digit k (a0 + DIGIT_POS[k] - 1), key = x_k
            w = attw[i]; vals, top = [], []
            for j, a0 in enumerate(spans):
                for kq, p in enumerate(M.DIGIT_POS):
                    qp = a0 + p - 1; vals.append(w[j, :, qp, xpos[j][kq]].max().item()); top.append(w[j, :, qp].max(-1).values.mean().item())
            line += f"  max-head weight on x_k {np.mean(vals):.3f} (uniform 1/128 = 0.008)  mean top weight {np.mean(top):.3f}"
        print(line, flush=True)

for arm, ck in [("a1", "a1.pt"), ("a2", "a2.pt"), ("a4", "a4.pt"), ("attn", "attn.pt"), ("rope", "rope.pt"), ("a1r", "pilot_a1r.pt"), ("a2r", "pilot_a2r.pt")]:
    m, _ = M.build(arm, data.V, 0); m = m.to(dev); probe(m, arm + " init")
    sd = torch.load(CK + ck, map_location="cpu", weights_only=False); sd = sd.get("model", sd)
    m.load_state_dict(sd); probe(m, arm + " end"); del m; torch.cuda.empty_cache()
