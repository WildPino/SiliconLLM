# Timing (not a benchmark, machine not reserved): the chunked scan with recompute against the phase-55 loop.
# (1) the scan alone, forward + backward; (2) a full training step of the mechanism test's a1 core (dense D256) at
# 16 x 512 tokens, today's code vs the SSM block with the chunked scan, with and without the per-block checkpoint.
import sys, time, json
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity"); sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/phase55")
import torch, torch.nn.functional as F
import sc_scan_chunk as SC
import phase55_ssm as P55
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
def clock(f, n=5, warm=2):
    for _ in range(warm): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        torch.cuda.reset_peak_memory_stats(); t0 = time.time(); f(); torch.cuda.synchronize(); ts.append(time.time() - t0)
    ts.sort(); return ts[len(ts) // 2], torch.cuda.max_memory_allocated() / 2 ** 30, ts[0], ts[-1]
print("== scan alone, fwd+bwd (median s, peak GiB, min, max)")
for (B, Dn, N) in ((16, 512, 96), (4, 1024, 96)):
    L = 512; torch.manual_seed(0)
    mk = lambda *s: torch.randn(*s, device=dev, requires_grad=True)
    dt = (F.softplus(torch.randn(B, L, Dn, device=dev) - 1)).requires_grad_(); A = (-torch.arange(1, N + 1, device=dev, dtype=torch.float32).repeat(Dn, 1)).requires_grad_()
    Bm, Cm, xx = mk(B, L, N), mk(B, L, N), mk(B, L, Dn); ins = (dt, A, Bm, Cm, xx)
    def ref(): y = SC.scan_ref(*ins); y.sum().backward()
    print(f"B{B} Dn{Dn}: loop", [round(v, 3) for v in clock(ref)], flush=True)
    for T in (8, 16, 32):
        def ch(T=T): y = SC.scan_chunked(*ins, T=T); y.sum().backward()
        print(f"B{B} Dn{Dn}: chunk T{T}", [round(v, 3) for v in clock(ch)], flush=True)
    del ins, dt, A, Bm, Cm, xx; torch.cuda.empty_cache()
orig = P55.SSMBlock.forward
def chunked_forward(s, x, T=16):
    B, L, _ = x.shape
    xz = s.in_proj(x); xx, z = xz.chunk(2, dim=-1)
    xx = s.conv1d(xx.transpose(1, 2))[:, :, :L].transpose(1, 2); xx = F.silu(xx)
    dbl = s.x_proj(xx); dt, Bm, Cm = torch.split(dbl, [s.dt_rank, s.N, s.N], dim=-1); dt = F.softplus(s.dt_proj(dt))
    A = -torch.exp(s.A_log.float())
    with torch.autocast(device_type=x.device.type, enabled=False):
        y = SC.scan_chunked(dt.float(), A, Bm.float(), Cm.float(), xx.float(), T=T) + xx.float() * s.Dskip.float()
    return s.out_proj(y.to(x.dtype) * F.silu(z))
import sc_attn_mech as M
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
data = M.Data(DATA, 1000); xy = data.batch(16).to(dev)
print("== a1 step, 16 x 512 tokens (median s, peak GiB, min, max)")
for name, fwd, blk_ckpt in (("today (loop, block ckpt)", orig, True), ("chunk T16, block ckpt", chunked_forward, True),
                            ("chunk T16, no block ckpt", chunked_forward, False), ("chunk T32, no block ckpt", lambda s, x: chunked_forward(s, x, 32), False)):
    P55.SSMBlock.forward = fwd
    m, _ = M.build("a1", data.V, 0); m = m.to(dev); m.use_ckpt = blk_ckpt; opt = M.make_opt(m)
    try:
        r = clock(lambda: M.train_step(m, opt, xy, 500, 3000, 16), n=5, warm=2)
        print(name, [round(v, 3) for v in r], flush=True)
    except torch.OutOfMemoryError:
        print(name, "OOM", flush=True)
    del m, opt; torch.cuda.empty_cache()
P55.SSMBlock.forward = orig
