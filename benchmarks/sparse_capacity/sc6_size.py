#!/usr/bin/env python3
# Sparse Capacity, phase 6 draft (F6_BOZZA.md, section 4, step 1): the size cell. For each candidate core (D384 L10,
# D512 L12, D768 L16) and its small and large bank, both on the host as in the draft: the phase-4 training step on 16
# sequences of 512 tokens, or the largest micro-batch that fits in the physical GPU memory (a host bank cannot
# accumulate: a smaller micro-batch is a smaller step), with random ids (the time of a step does not depend on the
# text): its wall time, the GPU peak and the host memory. The allocator is capped at the physical memory: on Windows
# the driver would otherwise spill to host RAM and the time would not mean anything. Each configuration runs in its
# own process, so the host bank of one does not stay resident in the next. It prints numbers; the choice of the core is the user's, after the cell.
# Second cell (--full-step, after the two levers of the draft: the sparse computation in token chunks, sc4_model.n_chunks,
# and gradient accumulation with the host banks): every step is the phase-4 step of 16 sequences of 512 tokens, in the
# largest micro-batch that fits, accumulated -> results/sparse_capacity/f6_size_v2.json.
#
#   python benchmarks/sparse_capacity/sc6_size.py                 (all configurations -> results/sparse_capacity/f6_size.json)
#   python benchmarks/sparse_capacity/sc6_size.py --one 512 12 8 16384
import argparse, json, os, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CONFIGS = [(384, 10, 8, 2048), (384, 10, 8, 16384), (512, 12, 8, 2048), (512, 12, 8, 16384),
           (768, 16, 12, 1024), (768, 16, 12, 8192)]
WARM, TIMED, MBS = 3, 12, (16, 8, 4, 2)
GPU_FRACTION = 0.97          # of the physical 12 GB: past it torch raises OOM instead of the driver spilling to host RAM


def one(D, L, H, E, full_step=False):
    sys.path.insert(0, HERE)
    import torch
    import sc2_model as SM, sc2_train as T, sc4_train as S4, sc4_model as M4, sc_dr_train as DR
    SM.S0.update(D=D, L=L, H=H); SM.ACTIVE = 4 * D
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
    V = 2048; load0 = S4.cpu_load(); t0 = time.time()
    m, opt, hws = S4.build_arm(dict(E=E, host=True, mb=16), V, 0, dev)
    build_s = time.time() - t0; cnt = M4.counts(m); mem_built = DR.proc_mem()
    out = dict(D=D, L=L, H=H, E=E, k=SM.ACTIVE // SM.H_EXP, params=cnt, build_s=build_s, host_mem_built=mem_built,
               host_state_gb=sum(hw.nbytes()["host"] for hw in hws) / 1e9, cpu_load_before=load0)
    for mb in (MBS + (1,) if full_step else MBS):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); times = []
            for i in range(WARM + TIMED):
                xy = torch.randint(0, V, (16 if full_step else mb, T.SEQ + 1), device=dev)
                torch.cuda.synchronize(); ts = time.perf_counter()
                S4.train_step(m, opt, hws, xy, V, i, 1000, mb=mb)
                m.updater.wait(); torch.cuda.synchronize()
                if i >= WARM:
                    times.append(time.perf_counter() - ts)
            med = statistics.median(times)
            out[f"mb{mb}"] = dict(step_s_median=med, step_s_min=min(times), step_s_max=max(times),
                                  tok_s=(16 if full_step else mb) * T.SEQ / med, accum=16 // mb if full_step else 1,
                                  pair_chunks=M4.n_chunks(mb * T.SEQ, SM.ACTIVE // SM.H_EXP, D), gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                                  gpu_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
            break                                                             # the largest micro-batch that fits
        except torch.cuda.OutOfMemoryError:
            out[f"mb{mb}"] = "OOM"; m.updater.wait(); opt.zero_grad(set_to_none=True)
    out["host_mem_after"] = DR.proc_mem(); out["cpu_load_after"] = S4.cpu_load()
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--one", nargs=4, type=int); ap.add_argument("--full-step", action="store_true")
    a = ap.parse_args()
    if a.one:
        return one(*a.one, full_step=a.full_step)
    rows = []
    for D, L, H, E in CONFIGS:
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", str(D), str(L), str(H), str(E)]
                           + (["--full-step"] if a.full_step else []),
                           capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else dict(D=D, L=L, H=H, E=E, error=p.stderr[-2000:])
        r["wall_s"] = time.time() - t0; rows.append(r); print(json.dumps(r)[:400], flush=True)
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), note="not a benchmark: the user's PC may be in use; CPU load recorded",
                       full_step=a.full_step, rows=rows),
                  open(os.path.join(ROOT, "results", "sparse_capacity", "f6_size_v2.json" if a.full_step else "f6_size.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
