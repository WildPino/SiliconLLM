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
#
# --kernel (2026-12-31, before the phase 6 protocol): the same step with lever 2 of F6_BANK_KERNEL (bank out of the
# recompute, Triton kernels on the 2-bit codes), the path that phase 6 runs, at D384 L10 and D512 L12, without a bank
# (hybrid_dense, the dense MLP of the active width) and with e2k and e16k on the host -> f6_profile_kernel.json.
# Passes A and B as above, then:
#   D. torch.profiler over PROF_STEPS pipelined steps: the GPU time of every kernel and copy, by family (bank kernels,
#      scan kernels, cuBLAS matmuls, copies, elementwise, ...), the number of kernels, the time the GPU is busy (union of
#      its intervals) against the step of pass A, and the CUDA runtime calls of the CPU (launches and waits). The
#      profiler slows the CPU side; the kernel times are the GPU's own.
#   C. segmented, serial, with CUDA-synchronized timers: every mixer (m1, swa) and MLP (bank or dense) forward, its
#      recompute in the backward (the checkpointed blocks) and its backward (from the gradient of its output to the
#      gradient of its input, minus the recompute that ran inside); in the bank: router, load loss, sort of the pairs,
#      act_q, each Triton kernel, the gradient to the host; the clip, the GPU AdamW, the host update; the rest
#      (embedding, norms, residuals, head and loss) is what remains of the forward and backward; the host gradient's
#      zeroing inside the host update.
#   E. with a bank: one layer's host update in parts (zeroing, the fused AdamW at 4, 6, 8, 12 threads, the upload).
#   python benchmarks/sparse_capacity/sc6_profile.py --kernel [--name f6_profile_kernel_levers.json]
# From 2026-12-31 the host update runs with levers 1-3 of F6_PROFILE_KERNEL (sc4_host: no zeroing of the host gradient,
# 8 threads, the gradient copy on a second stream); f6_profile_kernel.json was measured without them.
#   python benchmarks/sparse_capacity/sc6_profile.py --one-kernel hybrid 384 10 2048 --steps 3   (one configuration)
import argparse, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CONFIGS = [(384, 10, 2048), (384, 10, 16384)]
CONFIGS_KERNEL = [(c, D, L, E) for D, L in ((384, 10), (512, 12)) for c, E in (("hybrid_dense", 1024), ("hybrid", 2048),
                                                                               ("hybrid", 16384))]
WARM, STEPS, SEG_STEPS, PROF_STEPS = 3, 10, 5, 3
LOAD_MAX = 10.0              # percent of CPU busy before the cell: above it the profile is VOID (not an idle PC)
KERNEL_FAMILIES = [          # (family, regex on the kernel name), first match wins
    ("bank kernels (Triton)", r"^_(gateup_fwd|down_fwd|down_bwd_a|gateup_bwd_x|wgrad_gu|wgrad_d)$"),
    ("scan kernels (Triton)", r"^_(fwd|bwd)$"),
    ("matmul (cuBLAS)", r"gemm|gemv|splitK|xmma|cutlass|Kernel2"),
    ("copy host <-> GPU", r"^Memcpy (HtoD|DtoH)"),
    ("copy GPU -> GPU", r"^Memcpy"),
    ("memset", r"^Memset"),
    ("optimizer, foreach", r"multi_tensor|foreach|Foreach|fused_adam|FusedAdam"),
    ("sort, top-k, cub", r"[Rr]adix|[Ss]ort|[Tt]op[Kk]|cub|bitonic|[Hh]istogram|[Ss]can"),
    ("softmax, norms, reductions", r"[Ss]oft[Mm]ax|reduce_kernel|[Rr]educe|[Nn]orm"),
    ("index, gather, scatter, embedding", r"[Ii]ndex|[Gg]ather|[Ss]catter|[Ee]mbedding"),
    ("elementwise, copies, cat", r"elementwise|[Ee]lementwise|unrolled|CatArray|copy|[Ff]ill|where|clamp"),
    ("other", r".")]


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


def family(name):
    return next(f for f, rx in KERNEL_FAMILIES if re.search(rx, name))


def one_kernel(core, D, L, E, steps):
    """--kernel: one configuration of the lever-2 path (core "hybrid", bank on the host) or without a bank
    ("hybrid_dense")."""
    import torch
    from torch.profiler import profile, ProfilerActivity
    sys.path.insert(0, HERE)
    import sc2_train as T, sc4_train as S4, sc4_model as M4, sc4_host as H4, sc6_time as TM, sc6_cores as C6
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(TM.GPU_FRACTION, 0)
    bank = core == "hybrid"
    V = 2048; load0 = TM.cpu_load()
    m, opt, hws, kinds = TM.build(core, D, L, 8, E, int(bank), 2, dev, bank=2 if bank else 0)
    out = dict(core=core, D=D, L=L, E=E if bank else None, lever="fused Triton scan",
               bank_lever="2: bank out of the recompute, Triton kernels on the 2-bit codes" if bank else None, mb=16,
               cpu_load_before=load0, gpu_after_build=TM.gpu_state(), mixers=kinds,
               host_levers=dict(zero_skip=H4.ZERO_SKIP, threads=hws[0].nthreads, copy_stream=H4.COPY_STREAM) if bank else None,
               params=M4.counts(m) if bank else dict(total=sum(p.numel() for p in m.parameters())))
    xy = lambda: torch.randint(0, V, (16, T.SEQ + 1), device=dev)
    for i in range(WARM):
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

    # D. kernels, pipelined steps under the profiler
    batches = [xy() for _ in range(PROF_STEPS)]
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for i, b in enumerate(batches):
            S4.train_step(m, opt, hws, b, V, 150 + i, 1000, mb=16)
        m.updater.wait(); torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    gpu, runtime, iv = {}, {}, []
    for e in prof.profiler.kineto_results.events():
        if str(e.device_type()) == "DeviceType.CUDA":
            nm, d = e.name(), e.duration_ns() / 1e9
            g = gpu.setdefault(nm, [0.0, 0]); g[0] += d; g[1] += 1
            iv.append((e.start_ns(), e.start_ns() + e.duration_ns()))
        elif e.name().startswith("cuda"):
            r = runtime.setdefault(e.name(), [0.0, 0]); r[0] += e.duration_ns() / 1e9; r[1] += 1
    iv.sort(); busy, cur = 0, None                                           # union of the GPU's intervals
    for a, z in iv:
        if cur is None or a > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [a, z]
        else:
            cur[1] = max(cur[1], z)
    if cur:
        busy += cur[1] - cur[0]
    n = PROF_STEPS; fam = {}
    for nm, (d, c) in gpu.items():
        f = fam.setdefault(family(nm), [0.0, 0]); f[0] += d / n; f[1] += c / n
    out["kernels"] = dict(
        profiled_steps=n, wall_per_step_profiled_s=wall / n,
        gpu_time_per_step_s=sum(d for d, _ in gpu.values()) / n, gpu_busy_per_step_s=busy / 1e9 / n,
        gpu_busy_share_of_pipelined_step=busy / 1e9 / n / out["step_pipelined_s"],
        kernels_per_step=sum(c for _, c in gpu.values()) / n,
        families_per_step=dict(sorted(((f, dict(s=d, count=c)) for f, (d, c) in fam.items()), key=lambda x: -x[1]["s"])),
        top_kernels_per_step=[dict(name=nm[:160], family=family(nm), s=d / n, count=c / n)
                              for nm, (d, c) in sorted(gpu.items(), key=lambda x: -x[1][0])[:30]],
        cuda_runtime_per_step=dict(sorted(((k, dict(s=d / n, count=c / n)) for k, (d, c) in runtime.items()),
                                          key=lambda x: -x[1]["s"])[:12]))
    del prof

    # C. segmented
    seg = {}; rec = dict(t=0.0); phase = dict(p="fwd"); opened = {}
    def add(k, v):
        seg[k] = seg.get(k, 0.0) + v
    def now():
        torch.cuda.synchronize(); return time.perf_counter()
    def timed(k, f, leaf=False, tag=True):
        # tag: the key gets _fwd, or _recompute when it runs after the model's forward (the checkpointed blocks in the
        # backward); leaf: a mixer or an MLP, whose recompute is taken out of the backward interval that holds it
        def g(*a, **kw):
            t = now()
            try:
                return f(*a, **kw)
            finally:                                                         # the recompute of a checkpoint stops
                dt = now() - t; rc = phase["p"] == "bwd"                     # early with an exception: still timed
                add(f"{k}_{'recompute' if rc else 'fwd'}" if tag else k, dt)
                if leaf and rc:
                    rec["t"] += dt
        return g
    class _Mark(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, key, uid, which):
            ctx.key, ctx.uid, ctx.which = key, uid, which; return x.view_as(x)
        @staticmethod
        def backward(ctx, g):
            t = now()
            if ctx.which == "out":
                opened[ctx.uid] = (t, rec["t"])
            elif ctx.uid in opened:
                t0, r0 = opened.pop(ctx.uid); add(f"{ctx.key}_bwd", (t - t0) - (rec["t"] - r0))
            return g, None, None, None
    def wrap_mod(mod, key, uid):
        f = timed(key, mod.forward, leaf=True)
        def g(x):
            return _Mark.apply(f(_Mark.apply(x, key, uid, "in")), key, uid, "out")
        mod.forward = g
    for li, b in enumerate(m.blocks):
        wrap_mod(b.mix, "mixer_" + C6.kind(b.mix), f"mix{li}")
        wrap_mod(b.mlp, "bank" if bank else "dense_mlp", f"mlp{li}")
    f0 = m.forward
    def model_forward(idx):
        phase["p"] = "fwd"; t = now(); r = f0(idx); add("model_fwd", now() - t); phase["p"] = "bwd"
        return r
    m.forward = model_forward
    if bank:
        import sc6_bank_kernel as BK
        class _KT:                                                            # a Triton kernel, timed at its launch
            def __init__(s, k, key):
                s.k, s.key = k, key
            def __getitem__(s, grid):
                launch = s.k[grid]
                def g(*a, **kw):
                    t = now(); r = launch(*a, **kw); add(s.key, now() - t); return r
                return g
        M4.PKRouter.forward = timed("router", M4.PKRouter.forward)
        M4.PKRouter.load = timed("router_load", M4.PKRouter.load)
        BK.sort_pairs = timed("sort_pairs", BK.sort_pairs)
        BK._quant = timed("act_q", BK._quant)
        BK._BankExperts.forward = staticmethod(timed("experts", BK._BankExperts.forward))
        BK._BankExperts.backward = staticmethod(timed("experts_bwd", BK._BankExperts.backward, tag=False))
        for nm in ("_gateup_fwd", "_down_fwd", "_down_bwd_a", "_gateup_bwd_x", "_wgrad_gu", "_wgrad_d"):
            setattr(BK, nm, _KT(getattr(BK, nm), "kernel" + nm))
        H4.clip_ = timed("clip", H4.clip_, tag=False)
    else:
        torch.nn.utils.clip_grad_norm_ = timed("clip", torch.nn.utils.clip_grad_norm_, tag=False)
    opt.step = timed("gpu_adamw", opt.step, tag=False)
    zg = dict(t=0.0)
    if bank:
        zg0 = H4.HostWeights.zero_grad
        def zero_grad(hw):
            t = time.perf_counter(); zg0(hw); zg["t"] += time.perf_counter() - t
        H4.HostWeights.zero_grad = zero_grad
    tsum, host = [], dict(host_adam=0.0, host_update=0.0, grad_out=0.0, fwd_bwd=0.0, update_issue=0.0)
    for i in range(SEG_STEPS):
        b = xy(); torch.cuda.synchronize(); t0 = time.perf_counter()
        _, _, t = S4.train_step(m, opt, hws, b, V, 200 + i, 1000, timed=True, mb=16, pipelined=False)
        m.updater.wait(); torch.cuda.synchronize(); tsum.append(time.perf_counter() - t0)
        for k in ("fwd_bwd", "update_issue"):
            host[k] += t[k]
        host["grad_out"] += t.get("grad_out", 0.0)
        hu = m.updater.last
        host["host_adam"] += hu.get("host_adam", 0.0); host["host_update"] += hu.get("host_update", 0.0)
    n = SEG_STEPS
    out["segmented_step_s"] = statistics.median(tsum)
    s = out["segments_per_step_s"] = {k: v / n for k, v in sorted(seg.items())}
    h = out["host_per_step_s"] = {k: v / n for k, v in host.items()}
    g = lambda k: s.get(k, 0.0)
    mods = [k for k in s if k.startswith(("mixer_", "bank_", "dense_mlp_"))]
    modsum = sum(s[k] for k in mods)
    parts = {k: s[k] for k in sorted(mods)}
    # the rest of the forward and backward: embedding, norms, residuals, head, loss, and the clip (inside fwd_bwd)
    parts["rest_of_fwd_bwd_without_clip"] = h["fwd_bwd"] - modsum - g("clip")
    parts["clip"] = g("clip")
    parts["gpu_adamw"] = g("gpu_adamw")
    parts["host_update_total"] = h["host_update"]
    parts["host_adamw_cpu"] = h["host_adam"]
    parts["host_zero_grad"] = zg["t"] / n
    parts["update_issue_other"] = h["update_issue"] - g("gpu_adamw") - h["host_update"]
    parts["sum_fwd_bwd_and_update"] = h["fwd_bwd"] + h["update_issue"]
    parts["hidden_by_pipeline"] = out["step_serial_s"] - out["step_pipelined_s"]
    if bank:
        kern = {k: s[k] for k in s if k.startswith("kernel_")}
        parts["bank_inside"] = dict(
            router_fwd=g("router_fwd"), load_loss_fwd=g("router_load_fwd"), sort_pairs_fwd=g("sort_pairs_fwd"),
            act_q_fwd=g("act_q_fwd"), **kern,
            experts_fwd_other=g("experts_fwd") - g("sort_pairs_fwd") - g("act_q_fwd") - g("kernel_gateup_fwd") - g("kernel_down_fwd"),
            experts_bwd_total=g("experts_bwd"), grad_out_to_host=h["grad_out"],
            experts_bwd_other=g("experts_bwd") - h["grad_out"] - sum(g("kernel" + k) for k in ("_down_bwd_a", "_gateup_bwd_x", "_wgrad_gu", "_wgrad_d")),
            bank_fwd_other=g("bank_fwd") - g("router_fwd") - g("router_load_fwd") - g("experts_fwd"),
            bank_bwd_other=g("bank_bwd") - g("experts_bwd"))
    out["parts_s"] = parts

    # E. the host update of one layer, in the main thread: the gradient's zeroing (the first micro-batch of a step
    # overwrites the host gradient, grads_out), the fused AdamW at 4-12 threads (the runs use 6), the upload
    if bank:
        import sc4_adamw as KA
        hw = hws[0]
        def med(f, reps=3):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            return statistics.median(ts)
        hp = dict(layers=len(hws), layer_params=sum(hw.p[k].numel() for k in H4.NAMES), torch_threads=torch.get_num_threads(),
                  run_threads=hw.nthreads, zero_grad_layer_s=med(lambda: zg0(hw)))
        for nt in (4, 6, 8, 12):
            def st(nt=nt):
                for k in H4.NAMES:
                    KA.step(hw.p[k], hw.g[k], hw.m[k], hw.v[k], 1000, 1e-4, hw.codes_h[k], hw.scale_h[k], nt, T.BETAS,
                            T.WD, KA.EPS, 1.0)
            hp[f"adamw_layer_s_threads{nt}"] = med(st)
        def up():
            hw.upload(); torch.cuda.synchronize()
        hp["upload_layer_s"] = med(up)
        out["host_parts"] = hp
    out["host_mem_after"] = TM.host_mem(); out["cpu_load_after"] = TM.cpu_load()
    out["gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["void"] = load0 > LOAD_MAX
    if bank:
        seen = sorted({getattr(b.mlp, "path", "not reported") for b in m.blocks})
        out["bank_path_seen"] = seen
        if seen != ["kernel"]:
            out["error"] = f"REFUSED: lever 2 asked, the banks ran {seen}"
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--one", nargs=3, type=int); ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--kernel", action="store_true", help="the lever-2 path, with and without a bank -> f6_profile_kernel.json")
    ap.add_argument("--one-kernel", nargs=4, help="core D L E (core hybrid or hybrid_dense)")
    ap.add_argument("--name", help="the result's file name in results/sparse_capacity (default f6_profile_kernel.json)")
    a = ap.parse_args()
    if a.one:
        return one(*a.one, a.steps)
    if a.one_kernel:
        c, *r = a.one_kernel
        assert c in ("hybrid", "hybrid_dense"), c
        return one_kernel(c, *map(int, r), a.steps)
    tw = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"                # triton-windows, isolated (F6_SCAN_KERNEL)
    os.environ["PYTHONPATH"] = tw; os.environ["CC"] = os.path.join(tw, "triton", "runtime", "tcc", "tcc.exe")
    rows = []; path = os.path.join(ROOT, "results", "sparse_capacity", (a.name or "f6_profile_kernel.json") if a.kernel else "f6_profile.json")
    for cfg in (CONFIGS_KERNEL if a.kernel else CONFIGS):
        t0 = time.time()
        cmd = ["--one-kernel"] if a.kernel else ["--one"]
        p = subprocess.run([sys.executable, os.path.abspath(__file__)] + cmd + [str(v) for v in cfg] + ["--steps", str(a.steps)],
                           capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else dict(cfg=cfg, error=p.stderr[-3000:])
        r["wall_s"] = time.time() - t0; rows.append(r); print(json.dumps(r)[:1500], flush=True)
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), load_max=LOAD_MAX, rows=rows), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
