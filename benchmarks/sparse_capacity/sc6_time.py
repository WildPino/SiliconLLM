#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice (F6_CORES_PROTOCOL.md): the time cell, not a benchmark (the user's PC may be in
# use; CPU load recorded). For each core (sc6_cores) the phase-4 training step of 16 x 512 tokens with random ids (the
# time of a step does not depend on the text), in the largest micro-batch that fits in the physical GPU memory,
# accumulated:
#   D256 L8 e2k, bank on the GPU as phase 4's e2k (the comparison's size): hybrid, hybrid with the scan lever, attn, m2h
#   D512 L12 e2k, bank on the host as the size cells (the draft's phase-6 size): the same four
#   --e16k: D512 L12 e16k on the host (the draft's large bank, 2.4 G): the same four -> f6_cores_time_e16k.json
#   --bank: the bank levers of F6_BANK_KERNEL.md (an 8th value of --one: 0 today, 1 the bank out of the recompute with
#           its weights rebuilt in the backward, 2 the same with the Triton kernels of sc6_bank_kernel), the hybrid with
#           the fused scan at D384 L10 and D512 L12, e2k and e16k on the host -> f6_bank_time.json
# Each configuration runs in its own process. -> results/sparse_capacity/f6_cores_time.json
#
#   python benchmarks/sparse_capacity/sc6_time.py
#   python benchmarks/sparse_capacity/sc6_time.py --one hybrid 256 8 8 2048 0 0
import argparse, json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CONFIGS = [(c, 256, 8, 8, 2048, 0, lv) for c, lv in (("hybrid", 0), ("hybrid", 1), ("attn", 0), ("m2h", 0))] + \
          [(c, 512, 12, 8, 2048, 1, lv) for c, lv in (("hybrid", 0), ("hybrid", 1), ("attn", 0), ("m2h", 0))]
CONFIGS_ATTNW = [("attn", 256, 8, 8, 2048, 0, 0), ("attn", 512, 12, 8, 2048, 1, 0), ("attn", 512, 12, 8, 16384, 1, 0)]
CONFIGS_E16K = [(c, 512, 12, 8, 16384, 1, lv) for c, lv in (("hybrid", 0), ("hybrid", 1), ("attn", 0), ("m2h", 0))]
# --kernel (F6_SCAN_KERNEL.md): lever 2 = the fused Triton scan (sc6_scan_triton), 3 = torch.compile of the mixers (the
# hybrid's scan compiled per chunk of LEVER_T steps); the three sizes of the draft
CONFIGS_KERNEL = [(c, D, L, 8, E, h, lv) for (D, L, E, h) in ((256, 8, 2048, 0), (512, 12, 2048, 1), (512, 12, 16384, 1))
                  for c, lv in (("hybrid", 2), ("hybrid", 3), ("attn", 3), ("m2h", 3))]
# --sizes (the finish-line page): the hybrid with the fused scan at the other core sizes of the draft (F6_BOZZA), small and
# large bank on the host
CONFIGS_SIZES = [("hybrid", 384, 10, 8, 2048, 1, 2), ("hybrid", 384, 10, 8, 16384, 1, 2),
                 ("hybrid", 768, 16, 8, 1024, 1, 2), ("hybrid", 768, 16, 8, 8192, 1, 2)]
# --dense (the finish-line page, prediction c): the same core without a bank (sc2_model.DenseMLP of the active width
# 4 D, as hybrid_dense of F6_ENGRAM), fused scan, at the four core sizes
CONFIGS_DENSE = [("hybrid_dense", D, L, 8, 1024, 0, 2) for D, L in ((256, 8), (384, 10), (512, 12), (768, 16))]
LEVERS = {0: "today", 1: "chunked loop under checkpoint", 2: "fused Triton scan", 3: "torch.compile of the mixers",
          4: "mamba_ssm selective_scan_fn (Linux)"}
CONFIGS_BANK = [("hybrid_dense", D, L, 8, 1024, 0, 2) for D, L in ((384, 10), (512, 12))] + \
               [("hybrid", D, L, 8, E, 1, 2, bl) for (D, L) in ((384, 10), (512, 12)) for E in (2048, 16384) for bl in (0, 1, 2)]
# (the two bankless rows first: the reference of the same session, beside the one of f6_cores_time_dense.json)
BANK_LEVERS = {0: "today", 1: "bank out of the recompute, weights rebuilt in the backward",
               2: "bank out of the recompute, Triton kernels on the 2-bit codes"}
BANK_PATH = {0: "today", 1: "rebuild", 2: "kernel"}                         # what PKBank.forward reports it ran
WARM, TIMED, MBS = 3, 12, (16, 8, 4, 2, 1)
LEVER_T = 64
GPU_FRACTION = 0.97
# F6_LINUX amendment 1 (2026-12-30): every row also records the card's state after the build (gpu_after_build: what
# other processes and the context hold) and at each OOM (mbN_oom, with the message); a row where every micro-batch is
# OOM carries an error, so that the runners measure it again; host memory and CPU load are read from /proc on Linux


def build(core, D, L, H, E, host, lever, dev, seed=0, bank=0):
    sys.path.insert(0, HERE)
    import torch
    import sc2_model as SM, sc2_train as T, sc4_train as S4, sc6_cores as C6, phase55_ssm as P55
    if os.name != "nt":                                                      # Linux (F6_LINUX.md): the host AdamW kernel
        import sc4_adamw as KA                                               # built apart from Windows' .dll, under $HOME:
        KA.BUILD = os.path.join(os.path.expanduser("~"), ".cache", "sc6_build")   # nothing written on the common disk
    SM.S0.update(D=D, L=L, H=H); SM.ACTIVE = 4 * D
    m, opt, hws = S4.build_arm(dict(E=E, host=bool(host), mb=16), 2048, seed, dev)
    kinds = C6.swap_core(m, "hybrid" if core == "hybrid_dense" else core, seed)
    if core == "hybrid_dense":                                               # no bank: the dense MLP of the active width
        for b in m.blocks:
            b.mlp = SM.DenseMLP(D, SM.ACTIVE)
    m.to(dev)
    if lever == 1:
        P55.SSMBlock.forward = lambda s, x: C6.m1_forward_chunked(s, x, LEVER_T)
    elif lever == 2:
        import sc6_scan_triton as ST
        ST.enable_fused()
    elif lever == 4:
        import sc6_scan_triton as ST
        ST.enable_mamba()
    elif lever == 3:
        C6._m1_chunk = torch.compile(C6._m1_chunk, dynamic=False)
        P55.SSMBlock.forward = lambda s, x: C6.m1_forward_chunked(s, x, LEVER_T)
        for b in m.blocks:
            if type(b.mix).__name__ != "SSMBlock":
                b.mix.forward = torch.compile(b.mix.forward, dynamic=False)
    if bank:                                                                 # F6_BANK_KERNEL.md: host banks only
        assert host and core != "hybrid_dense", "the bank levers are for banks on the host"
        m.bank_out_of_ckpt = True
        for b in m.blocks:
            b.mlp.rebuild_weights = bank == 1; b.mlp.bank_kernel = bank == 2
    opt = torch.optim.AdamW(m.parameters(), lr=T.LR, betas=T.BETAS, weight_decay=T.WD, fused=True)
    m.updater = S4.H4.Updater(hws); m._opt = opt
    return m, opt, hws, kinds


def linux_proc_mem(status="/proc/self/status"):
    """F6_LINUX amendment 1: the host memory of this process on Linux, from /proc (the Windows counters of sc4_memprof
    use kernel32). VmRSS ~ working set, VmHWM its peak, RssAnon the anonymous (private) part, VmPin the pinned pages."""
    kb = {}
    for line in open(status):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM", "RssAnon", "VmSwap", "VmLck", "VmPin"):
            kb[k] = int(v.split()[0])
        elif k == "Threads":
            kb[k] = int(v.split()[0])
    g = lambda k: kb[k] / 1024 ** 2 if k in kb else None
    return dict(ws_gb=g("VmRSS"), peak_ws_gb=g("VmHWM"), private_gb=g("RssAnon"), swap_gb=g("VmSwap"), locked_gb=g("VmLck"),
                pinned_gb=g("VmPin"), threads=kb.get("Threads"))


def linux_cpu_load(stat="/proc/stat", dt=1.0):
    """The busy share of all CPUs over dt seconds, in percent (as Win32_Processor.LoadPercentage on Windows)."""
    def read():
        f = [int(x) for x in open(stat).readline().split()[1:]]
        idle = f[3] + (f[4] if len(f) > 4 else 0)
        return sum(f), idle
    t0, i0 = read(); time.sleep(dt); t1, i1 = read()
    return round(100 * (1 - (i1 - i0) / max(t1 - t0, 1)))


def host_mem():
    if os.name == "nt":
        import sc_dr_train as DR
        return DR.proc_mem()
    try:
        return linux_proc_mem()
    except Exception as e:
        return dict(error=str(e))


def cpu_load():
    if os.name == "nt":
        import sc4_train as S4
        return S4.cpu_load()
    try:
        return linux_cpu_load()
    except Exception:
        return None


def gpu_state():
    """What the card holds at this moment (F6_LINUX amendment 1): free and total from the driver, this process' allocator
    (reserved, allocated), and what neither explains: the CUDA context and every other process on the card."""
    import torch
    free, total = torch.cuda.mem_get_info()
    res, alloc = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    return dict(free_gb=free / 1e9, total_gb=total / 1e9, reserved_gb=res / 1e9, allocated_gb=alloc / 1e9,
                other_gb=(total - free - res) / 1e9)


def one(core, D, L, H, E, host, lever, bank=0):
    import torch
    sys.path.insert(0, HERE)
    import sc2_train as T, sc4_train as S4, sc4_model as M4, sc6_cores as C6
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    V = 2048; load0 = cpu_load()
    m, opt, hws, kinds = build(core, D, L, H, E, host, lever, dev, bank=bank)
    out = dict(core=core, D=D, L=L, H=H, E=E, bank_on_host=bool(host), lever=lever, lever_name=LEVERS[lever], lever_T=LEVER_T if lever in (1, 3) else None,
               bank_lever=bank, bank_lever_name=BANK_LEVERS[bank],
               mixers=kinds, mixer_params=C6.mixer_params(m), cpu_load_before=load0, gpu_after_build=gpu_state(),
               params=dict(total=sum(p.numel() for p in m.parameters())) if core == "hybrid_dense" else M4.counts(m))
    for mb in MBS:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); times = []
            for i in range(WARM + TIMED):
                xy = torch.randint(0, V, (16, T.SEQ + 1), device=dev)
                torch.cuda.synchronize(); ts = time.perf_counter()
                S4.train_step(m, opt, hws, xy, V, i, 1000, mb=mb)
                m.updater.wait(); torch.cuda.synchronize()
                if i >= WARM:
                    times.append(time.perf_counter() - ts)
            med = statistics.median(times)
            out[f"mb{mb}"] = dict(step_s_median=med, step_s_min=min(times), step_s_max=max(times), tok_s=16 * T.SEQ / med,
                                  accum=16 // mb, gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                                  gpu_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
            out["best_mb"] = mb
            break
        except torch.cuda.OutOfMemoryError as e:
            out[f"mb{mb}"] = "OOM"; out[f"mb{mb}_oom"] = dict(gpu_state(), message=str(e)[:700])
            m.updater.wait(); opt.zero_grad(set_to_none=True)
    if not out.get("best_mb"):                                               # a row with no measure is not a done row:
        out["error"] = "OOM at every micro-batch"                            # the runners redo rows with an error
    out["host_mem_after"] = host_mem(); out["cpu_load_after"] = cpu_load()
    if core != "hybrid_dense":                                               # the path each bank ran, as it reports it
        seen = sorted({getattr(b.mlp, "path", "not reported") for b in m.blocks})
        out["bank_path_seen"] = seen
        if seen != [BANK_PATH[bank]]:
            out["error"] = f"REFUSED: bank lever {bank} asked, the banks ran {seen}"
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--one", nargs="+", help="core D L H E host lever [bank lever]")
    ap.add_argument("--e16k", action="store_true", help="the large bank of the draft at D512 -> f6_cores_time_e16k.json")
    ap.add_argument("--kernel", action="store_true", help="fused scan and torch.compile -> f6_cores_time_kernel.json")
    ap.add_argument("--attnw", action="store_true", help="the parameter-matched attention (13 D / 8) -> f6_cores_time_attnw.json")
    ap.add_argument("--dense", action="store_true", help="the core without a bank at D256-D768 -> f6_cores_time_dense.json")
    ap.add_argument("--sizes", action="store_true", help="the hybrid, fused scan, at D384 and D768 -> f6_cores_time_sizes.json")
    ap.add_argument("--bank", action="store_true", help="the bank levers at D384 and D512, e2k and e16k -> f6_bank_time.json")
    a = ap.parse_args()
    if a.one:
        c, *r = a.one
        assert len(r) in (6, 7), a.one
        return one(c, *map(int, r))
    name = ("f6_bank_time.json" if a.bank else "f6_cores_time_dense.json" if a.dense else "f6_cores_time_sizes.json" if a.sizes else "f6_cores_time_kernel.json" if a.kernel else "f6_cores_time_attnw.json" if a.attnw else
            "f6_cores_time_e16k.json" if a.e16k else "f6_cores_time.json")
    rows = []; path = os.path.join(ROOT, "results", "sparse_capacity", name)
    for cfg in (CONFIGS_BANK if a.bank else CONFIGS_DENSE if a.dense else CONFIGS_SIZES if a.sizes else CONFIGS_KERNEL if a.kernel else CONFIGS_ATTNW if a.attnw else CONFIGS_E16K if a.e16k else CONFIGS):
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one"] + [str(v) for v in cfg],
                           capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else dict(cfg=cfg, error=p.stderr[-2000:])
        r["wall_s"] = time.time() - t0; rows.append(r); print(json.dumps(r)[:600], flush=True)
        note = ("timing on an idle PC, no other job on the machine; CPU load recorded" if a.bank else
                "not a benchmark: the user's PC may be in use; CPU load recorded")
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), note=note,
                       rows=rows), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
