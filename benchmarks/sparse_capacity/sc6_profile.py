#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_ARRIVO.md, addition 2): the profile of the bank's training step at
# D384 L10 with e2k and e16k on the host, the hybrid with the fused scan, 16 x 512 tokens, micro-batch 16. A reading, not
# a gate; at an idle PC (the CPU load before and after is printed and a load above LOAD_MAX marks the cell VOID).
#
# Three passes per configuration, each in its own process:
#   A. pipelined: STEPS consecutive steps as in training (the host update of step i overlaps the forward of step i+1);
#      the wall time over the steps / STEPS. This is the rate of a run.
#   B. serial: each step followed by the wait for the host update, as sc6_time measured; the difference A - B is the
#      part of the host update the pipeline hides.
#   C. segmented: serial steps with CUDA-synchronized timers on the bank's parts (the syncs cost a little; the sum of
#      the parts is printed beside B):
#        router (product keys, top-k, load loss), layout (grouping of the pairs by expert), unpack (the bank's ternary
#        codes to fp32 on the GPU, all experts), gate-up and down forward and backward (the batched matmuls over the
#        groups, with their gathers), the rest of the sparse forward (act_q, dReLU, the dense copies of the weights),
#        grad-out (the dense gradient of all experts to pinned host memory, with its norm), bank backward (from the
#        bank's output to its input), host AdamW on the CPU (fused kernel, codes and scales), upload of the codes.
# Random token ids (the time of a step does not depend on the text; the router at init routes near-uniformly, as the
# load loss keeps it in training). -> results/sparse_capacity/f6_profile.json
#
#   python benchmarks/sparse_capacity/sc6_profile.py            (sets PYTHONPATH / CC of the fused scan for its children)
#   python benchmarks/sparse_capacity/sc6_profile.py --one 384 10 2048 --steps 3   (one configuration, short)
import argparse, json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CONFIGS = [(384, 10, 2048), (384, 10, 16384)]
WARM, STEPS, SEG_STEPS = 3, 10, 5
LOAD_MAX = 10.0              # percent of CPU busy before the cell: above it the profile is VOID (not an idle PC)


def one(D, L, E, steps):
    import torch
    sys.path.insert(0, HERE)
    import sc2_train as T, sc4_train as S4, sc4_model as M4, sc4_host as H4, sc6_time as TM, sc_dr_train as DR
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(TM.GPU_FRACTION, 0)
    V = 2048; load0 = S4.cpu_load()
    m, opt, hws, kinds = TM.build("hybrid", D, L, 8, E, 1, 2, dev)
    out = dict(D=D, L=L, E=E, core="hybrid", lever="fused Triton scan", mb=16, cpu_load_before=load0, params=M4.counts(m),
               mixers=kinds)
    xy = lambda: torch.randint(0, V, (16, T.SEQ + 1), device=dev)
    for i in range(WARM):                                                    # warm-up: kernels, allocator, OpenMP pool
        S4.train_step(m, opt, hws, xy(), V, i, 1000, mb=16)
    m.updater.wait()

    # A. pipelined, as a run
    batches = [xy() for _ in range(steps)]
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for i, b in enumerate(batches):
        S4.train_step(m, opt, hws, b, V, WARM + i, 1000, mb=16)
    m.updater.wait(); torch.cuda.synchronize()
    out["step_pipelined_s"] = (time.perf_counter() - t0) / steps

    # B. serial, as sc6_time
    ts = []
    for i in range(steps):
        b = xy(); torch.cuda.synchronize(); t0 = time.perf_counter()
        S4.train_step(m, opt, hws, b, V, 100 + i, 1000, mb=16)
        m.updater.wait(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    out["step_serial_s"] = statistics.median(ts); out["step_serial_range"] = [min(ts), max(ts)]

    # C. segmented
    seg = {}
    def add(k, v):
        seg[k] = seg.get(k, 0.0) + v
    def timed(k, f):
        def g(*a, **kw):
            torch.cuda.synchronize(); t = time.perf_counter()
            r = f(*a, **kw)
            torch.cuda.synchronize(); add(k, time.perf_counter() - t)
            return r
        return g
    M4.PKRouter.forward = timed("router_fwd", M4.PKRouter.forward)
    M4.PKRouter.load = timed("router_load_fwd", M4.PKRouter.load)
    M4.Layout.__init__ = timed("layout_fwd", M4.Layout.__init__)
    H4.HostWeights.unpacked = timed("unpack_fwd", H4.HostWeights.unpacked)
    M4.experts_sparse = timed("experts_sparse_fwd_total", M4.experts_sparse)
    for cls, nm in ((M4._GateUp, "gateup"), (M4._Down, "down")):
        cls.forward = staticmethod(timed(f"{nm}_fwd", cls.forward))
        cls.backward = staticmethod(timed(f"{nm}_bwd", cls.backward))
    mark = {}
    class _Mark(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, which):
            ctx.which = which; return x.view_as(x)
        @staticmethod
        def backward(ctx, g):
            torch.cuda.synchronize(); now = time.perf_counter()
            if ctx.which == "out":
                mark["t"] = now
            else:
                add("bank_bwd_total", now - mark.pop("t"))
            return g, None
    fwd0 = M4.PKBank.forward
    def bank_forward(s, x):
        torch.cuda.synchronize(); t = time.perf_counter()
        y = fwd0(s, _Mark.apply(x, "in"))
        torch.cuda.synchronize(); add("bank_fwd_total", time.perf_counter() - t)
        return _Mark.apply(y, "out")
    M4.PKBank.forward = bank_forward
    tsum, host = [], dict(host_adam=0.0, host_update=0.0, upload_issue=0.0, grad_out=0.0, fwd_bwd=0.0, update_issue=0.0)
    for i in range(SEG_STEPS):
        b = xy(); torch.cuda.synchronize(); t0 = time.perf_counter()
        _, _, t = S4.train_step(m, opt, hws, b, V, 200 + i, 1000, timed=True, mb=16, pipelined=False)
        m.updater.wait(); torch.cuda.synchronize(); tsum.append(time.perf_counter() - t0)
        for k in ("fwd_bwd", "update_issue", "grad_out"):
            host[k] += t[k]
        hu = m.updater.last
        host["host_adam"] += hu.get("host_adam", 0.0); host["host_update"] += hu.get("host_update", 0.0)
        host["upload_issue"] += sum(hw.t["upload"] for hw in hws)
    n = SEG_STEPS
    out["segmented_step_s"] = statistics.median(tsum)
    out["segments_per_step_s"] = {k: v / n for k, v in sorted(seg.items())}
    out["host_per_step_s"] = {k: v / n for k, v in host.items()}
    s, h = out["segments_per_step_s"], out["host_per_step_s"]
    gu = s.get("gateup_fwd", 0) + s.get("down_fwd", 0)
    out["parts_s"] = dict(
        routing=s.get("router_fwd", 0) + s.get("router_load_fwd", 0) + s.get("layout_fwd", 0),
        unpack_gpu=s.get("unpack_fwd", 0),
        sparse_fwd=gu, sparse_fwd_rest=s.get("experts_sparse_fwd_total", 0) - gu - s.get("layout_fwd", 0),
        sparse_bwd=s.get("gateup_bwd", 0) + s.get("down_bwd", 0),
        grad_out_to_host=h["grad_out"],
        bank_bwd_rest=s.get("bank_bwd_total", 0) - s.get("gateup_bwd", 0) - s.get("down_bwd", 0) - h["grad_out"],
        core_and_rest=h["fwd_bwd"] - s.get("bank_fwd_total", 0) - s.get("bank_bwd_total", 0),
        host_adamw_cpu=h["host_adam"], host_update_total=h["host_update"],
        hidden_by_pipeline=out["step_serial_s"] - out["step_pipelined_s"])
    out["host_mem_after"] = DR.proc_mem(); out["cpu_load_after"] = S4.cpu_load()
    out["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["void"] = load0 > LOAD_MAX
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--one", nargs=3, type=int); ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if a.one:
        return one(*a.one, a.steps)
    tw = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"                # triton-windows, isolated (F6_SCAN_KERNEL)
    os.environ["PYTHONPATH"] = tw; os.environ["CC"] = os.path.join(tw, "triton", "runtime", "tcc", "tcc.exe")
    rows = []; path = os.path.join(ROOT, "results", "sparse_capacity", "f6_profile.json")
    for cfg in CONFIGS:
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one"] + [str(v) for v in cfg] + ["--steps", str(a.steps)],
                           capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else dict(cfg=cfg, error=p.stderr[-3000:])
        r["wall_s"] = time.time() - t0; rows.append(r); print(json.dumps(r)[:1500], flush=True)
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), load_max=LOAD_MAX, rows=rows), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
