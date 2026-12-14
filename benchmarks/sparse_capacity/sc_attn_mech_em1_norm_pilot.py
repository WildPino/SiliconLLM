# Diagnosis pilot (not a measurement): a1 with Mamba-2's extra RMSNorm before out_proj in every SSM block,
# on the registered stream (three parts, aff only, same seed), 1,500 steps, WSD decay over the last 10%.
import sys, json, time
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch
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
P55.SSMBlock.forward = normed_forward
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(M.GPU_FRACTION, 0)
STEPS = 1500; M.DECAY_FROM = 1350
for arm in sys.argv[1:]:
    data = M.Data(DATA, 1000 + M.SEED); m, kinds = M.build(arm, data.V, M.SEED)
    for b in m.blocks:
        if hasattr(b.mix, 'A_log'): b.mix.onorm = P55.RMSNorm(b.mix.Dn)
    m = m.to(dev); opt = M.make_opt(m)
    print("PILOT", arm, kinds, flush=True); t0 = time.time()
    for i in range(STEPS):
        loss, gn = M.train_step(m, opt, data.batch(M.MB).to(dev), i, STEPS, 16)
        if (i + 1) % 250 == 0:
            r = M.readings(m, data, dev, M.CURVE_N)["aff"]
            print(json.dumps(dict(arm=arm, step=i + 1, loss=round(loss, 4), acc=r["acc"], digit=r["digit"],
                                  wall_h=round((time.time() - t0) / 3600, 2))), flush=True)
    r = M.eval_family(m, data, dev, "aff", 2048)
    print(json.dumps(dict(arm=arm, final=r)), flush=True)
    torch.save(m.state_dict(), f"E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/em1/pilot_{arm}_norm.pt")
    del m, opt; torch.cuda.empty_cache()
