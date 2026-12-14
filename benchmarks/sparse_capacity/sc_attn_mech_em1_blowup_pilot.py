# Diagnosis pilot (not a measurement): a1 from scratch, 400 steps at the constant peak rate, on (aff) the registered
# three-part aff stream, or (mix) half code windows of phase 2's corpus and half the same aff rows. Every 25 steps:
# loss, gradient norm, residual norm after the last block and the largest mixer norm, on a fixed batch of aff rows.
import sys, json, time
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, random
import sc_attn_mech as M
import torch.nn.functional as F
import phase55_ssm as P55
def normed_forward(s, x):   # Mamba-2 (Dao and Gu 2024, section 7.1): RMSNorm right before out_proj, after the gate
    B, L, _ = x.shape
    xz = s.in_proj(x); xx, z = xz.chunk(2, dim=-1)
    xx = s.conv1d(xx.transpose(1, 2))[:, :, :L].transpose(1, 2); xx = F.silu(xx)
    dbl = s.x_proj(xx); dt, Bm, Cm = torch.split(dbl, [s.dt_rank, s.N, s.N], dim=-1); dt = F.softplus(s.dt_proj(dt))
    A = -torch.exp(s.A_log.float())
    with torch.autocast(device_type=x.device.type, enabled=False):
        dA = torch.exp(dt.float().unsqueeze(-1) * A); dBx = dt.float().unsqueeze(-1) * Bm.float().unsqueeze(2) * xx.float().unsqueeze(-1)
        dA_t, dBx_t, C_t = dA.unbind(1), dBx.unbind(1), Cm.float().unbind(1)   # unbind as in phase55: per-step indexing
        h = torch.zeros(B, s.Dn, s.N, device=x.device); ys = []                 # made backward ~40x slower (one full-size
        for t_ in range(L):                                                     # gradient per step)
            h = dA_t[t_] * h + dBx_t[t_]; ys.append((h * C_t[t_].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1) + xx.float() * s.Dskip.float()
    y = (y.to(x.dtype) * F.silu(z)); y = s.onorm(y)
    return s.out_proj(y)
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(M.GPU_FRACTION, 0)
STEPS = 400; M.DECAY_FROM = 10 ** 9
for stream in sys.argv[1:]:
    data = M.Data(DATA, 1000 + M.SEED); probe = data.batch(8).to(dev); rng = random.Random(3)
    m, kinds = M.build("a1", data.V, M.SEED)
    if stream == "norm":
        P55.SSMBlock.forward = normed_forward
        for b in m.blocks:
            if hasattr(b.mix, "A_log"): b.mix.onorm = P55.RMSNorm(b.mix.Dn)
    m = m.to(dev); opt = M.make_opt(m)
    st = {}
    for i, b in enumerate(m.blocks):
        b.register_forward_hook(lambda mod, inp, o, i=i: st.__setitem__(("res", i), o.detach().float().norm(dim=-1).mean().item()))
        b.mix.register_forward_hook(lambda mod, inp, o, i=i: st.__setitem__(("mix", i), o.detach().float().norm(dim=-1).mean().item()))
    print("PILOT", stream, kinds, flush=True); t0 = time.time()
    for i in range(STEPS):
        xy = data.batch(M.MB)
        if stream == "mix":
            for r in range(M.MB):
                if rng.random() < 0.5: xy[r] = torch.from_numpy(data.d4.d.code_seq())
        loss, gn = M.train_step(m, opt, xy.to(dev), i, STEPS, 16)
        if (i + 1) % 25 == 0:
            m.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): m(probe[:, :-1])
            m.train()
            print(json.dumps(dict(stream=stream, step=i + 1, loss=round(loss, 4), gn=round(gn, 3), res_last=round(st[("res", 7)], 1),
                                  mix=[round(st[("mix", j)], 1) for j in range(8)], wall_m=round((time.time() - t0) / 60, 1))), flush=True)
    del m, opt; torch.cuda.empty_cache()
