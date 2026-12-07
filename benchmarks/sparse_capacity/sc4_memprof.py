#!/usr/bin/env python3
# Sparse Capacity, phase 5 (D-M), first item: where the host RAM of the e32k arm goes. In the phase-4 run the trainer
# held far more than the 25.8 GB of bank state it was sized for. This diagnostic rebuilds e32k exactly as sc4_train
# does, loads its final checkpoint and runs a few hundred training steps, a curve evaluation and a checkpoint save (to a
# scratch path, never over the run's checkpoint), recording at each stage:
#   - the process counters (Windows GetProcessMemoryInfo: private commit, working set, peaks);
#   - the committed address space, region by region (VirtualQuery): private / mapped / image, the large regions, and
#     the regions that are new since the previous snapshot, by size;
#   - torch's pinned host allocator statistics and the GPU allocator.
# It changes nothing in the run's files. It is a diagnostic, not a gate. --no-load starts from the init instead.
#
#   python benchmarks/sparse_capacity/sc4_memprof.py --data-dir <m0> [--steps 300] [--more 100]
import argparse, ctypes, ctypes.wintypes as W, json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc4_train as S4     # noqa: E402
import sc2_train as T      # noqa: E402
import sc4_adamw as KA     # noqa: E402

GB = 1e9
SCRATCH = "E:/SiliconLLM_Artifacts/sparse_capacity/f5_memprof"


class PMC(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]


class MBI(ctypes.Structure):
    _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p), ("AllocationProtect", W.DWORD),
                ("PartitionId", W.WORD), ("RegionSize", ctypes.c_size_t), ("State", W.DWORD), ("Protect", W.DWORD),
                ("Type", W.DWORD)]


K32 = ctypes.WinDLL("kernel32", use_last_error=True)
K32.GetCurrentProcess.restype = W.HANDLE
K32.K32GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD]
K32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]; K32.VirtualQuery.restype = ctypes.c_size_t
MEM_COMMIT, MEM_PRIVATE, MEM_MAPPED, MEM_IMAGE = 0x1000, 0x20000, 0x40000, 0x1000000
TYPES = {MEM_PRIVATE: "private", MEM_MAPPED: "mapped", MEM_IMAGE: "image"}


class TE32(ctypes.Structure):
    _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD), ("th32ThreadID", W.DWORD), ("th32OwnerProcessID", W.DWORD),
                ("tpBasePri", ctypes.c_long), ("tpDeltaPri", ctypes.c_long), ("dwFlags", W.DWORD)]


K32.CreateToolhelp32Snapshot.restype = W.HANDLE; K32.CreateToolhelp32Snapshot.argtypes = [W.DWORD, W.DWORD]
K32.Thread32First.argtypes = [W.HANDLE, ctypes.c_void_p]; K32.Thread32Next.argtypes = [W.HANDLE, ctypes.c_void_p]
K32.CloseHandle.argtypes = [W.HANDLE]


def nthreads():
    """Threads of this process (Toolhelp snapshot)."""
    h = K32.CreateToolhelp32Snapshot(0x4, 0); e = TE32(); e.dwSize = ctypes.sizeof(TE32); n = 0; me = os.getpid()
    ok = K32.Thread32First(h, ctypes.byref(e))
    while ok:
        n += e.th32OwnerProcessID == me
        ok = K32.Thread32Next(h, ctypes.byref(e))
    K32.CloseHandle(h)
    return n


def counters():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    assert K32.K32GetProcessMemoryInfo(K32.GetCurrentProcess(), ctypes.byref(c), c.cb), ctypes.get_last_error()
    return dict(threads=nthreads(), private_gb=c.PrivateUsage / GB, ws_gb=c.WorkingSetSize / GB, peak_ws_gb=c.PeakWorkingSetSize / GB,
                peak_private_gb=c.PeakPagefileUsage / GB)


def regions():
    """Committed regions of this process, grouped by allocation (AllocationBase): {base: (bytes, type)}."""
    out, addr, m = {}, 0, MBI()
    while K32.VirtualQuery(ctypes.c_void_p(addr), ctypes.byref(m), ctypes.sizeof(m)):
        if m.State == MEM_COMMIT:
            b = m.AllocationBase or 0
            sz, ty = out.get(b, (0, TYPES.get(m.Type, str(m.Type))))
            out[b] = (sz + m.RegionSize, ty)
        addr = (m.BaseAddress or 0) + m.RegionSize
        if addr >= 0x7FFFFFFFFFFF:
            break
    return out


def bucket(n):
    for lim, name in ((1 << 20, "<1MB"), (64 << 20, "1-64MB"), (256 << 20, "64-256MB"), (1 << 30, "256MB-1GB")):
        if n < lim:
            return name
    return ">=1GB"


def summary(reg, prev=None):
    s = {}
    for b, (sz, ty) in reg.items():
        s[ty] = s.get(ty, 0) + sz
    big = sorted(((sz, ty) for sz, ty in reg.values() if sz >= (64 << 20)), reverse=True)
    hist = {}
    for sz, ty in big:
        k = f"{ty} {sz / 2**20:.0f}MiB"; hist[k] = hist.get(k, 0) + 1
    out = dict(committed_gb={k: v / GB for k, v in s.items()}, big_allocs=hist)
    if prev is not None:
        new = {b: v for b, v in reg.items() if b not in prev or prev[b][0] != v[0]}
        gone = {b: v for b, v in prev.items() if b not in reg}
        nb = {}
        for sz, ty in new.values():
            k = f"{ty} {bucket(sz)}"; nb[k] = nb.get(k, [0, 0]); nb[k][0] += 1; nb[k][1] += sz
        out["new_or_grown"] = {k: dict(n=v[0], gb=v[1] / GB) for k, v in nb.items()}
        out["freed_gb"] = sum(v[0] for v in gone.values()) / GB
        out["net_new_gb"] = (sum(v[0] for v in reg.values()) - sum(v[0] for v in prev.values())) / GB
    return out


def host_stats():
    try:
        st = torch.cuda.host_memory_stats()
        return {k: v for k, v in st.items() if k.startswith(("allocated_bytes.current", "reserved_bytes.current",
                                                              "allocations.current", "num_host_alloc", "num_host_free"))}
    except Exception as e:
        return dict(error=str(e))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--steps", type=int, default=300); ap.add_argument("--more", type=int, default=100)
    ap.add_argument("--no-save", action="store_true"); ap.add_argument("--no-load", action="store_true");
    ap.add_argument("--legacy-updater", action="store_true", help="phase 4's updater (a new thread per step)"); ap.add_argument("--arm", default="e32k")
    ap.add_argument("--out", default=os.path.join(S4.ROOT, "results", "sparse_capacity", "f5_memprof.jsonl"))
    a = ap.parse_args()
    dev = torch.device("cuda"); arm = S4.ARMS[a.arm]
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    log = open(a.out, "a"); prev = [None]
    head = T.git("rev-parse", "HEAD"); dirty = T.git("status", "--porcelain", "--", "benchmarks/sparse_capacity")
    def snap(stage, full=True, **kw):
        rec = dict(stage=stage, time=time.time(), **counters(), host_alloc=host_stats(),
                   gpu_alloc_gb=torch.cuda.memory_allocated() / GB if torch.cuda.is_initialized() else 0.0,
                   gpu_reserved_gb=torch.cuda.memory_reserved() / GB if torch.cuda.is_initialized() else 0.0, **kw)
        if full:
            reg = regions(); rec.update(summary(reg, prev[0])); prev[0] = reg
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(stage, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                      if k in ("threads", "private_gb", "ws_gb", "gpu_reserved_gb", "net_new_gb", "committed_gb", "new_or_grown")}, flush=True)
    snap("start", git_head=head, dirty=dirty.splitlines(), arm=a.arm, legacy_updater=a.legacy_updater, steps=a.steps,
         more=a.more, load=not a.no_load)
    torch.zeros(1, device=dev); snap("cuda_init")
    data = S4.Data4(a.data_dir, 0); snap("data")
    m, opt, hws = S4.build_arm(arm, data.V, 0, dev)
    if a.legacy_updater:
        import sc4_host as H4
        m.updater = H4.UpdaterPerStep(hws)
    expect = dict(state_gb=sum(hw.nbytes()["host"] for hw in hws) / GB,
                  codes_scales_host_gb=sum(t.numel() * t.element_size() for hw in hws for d in (hw.codes_h, hw.scale_h)
                                           for t in d.values()) / GB)
    snap("build", expected=expect)
    ck = os.path.join(S4.CKPT_ROOT, f"f4_{a.arm}_s0", "last.pt")
    if not a.no_load:
        S4.load_ckpt(ck, m, opt, hws, data, dev); snap("load_ckpt (result dropped)")
    import gc; gc.collect(); snap("after gc")
    steps = S4.TOKENS // (S4.SEQ * S4.MB); i0 = 20_000                       # a mid-run learning rate
    m.train(); torch.manual_seed(9000)
    def train(n, tag, skip=None):
        for j in range(n):
            tot, gn, _ = S4.train_step(m, opt, hws, data.batch(S4.MB).to(dev, non_blocking=True), data.V, i0 + j, steps,
                                       mb=arm["mb"], skip_host_layer=skip)
            full = j in (0, 1, 2, 5, 10, 25, 50, 100, 200) or j == n - 1
            snap(f"{tag} step {j}", full=full, loss=tot)
        m.updater.wait(); snap(f"{tag} end (update joined)")
    train(a.steps, "train")
    val = data.ids[data.ntr:data.ntr + T.VAL_TOK + 1]; curve_val = val[:T.VAL_CURVE_TOK + 1]
    te = time.time()
    us_ = T.expert_usage(m, val, dev, arm["mb"], S4.EFF_TOK); snap("curve: expert_usage")
    T.eval_stream(m, curve_val, data.el, dev, arm["mb"]); snap("curve: eval_stream")
    S4.readings(m, data, dev, False, arm["mb"]); snap("curve: readings", curve_s=time.time() - te)
    m.train()
    if not a.no_save:
        os.makedirs(SCRATCH, exist_ok=True); p = os.path.join(SCRATCH, "scratch.pt")
        t1 = time.time(); S4.save_ckpt(p, m, opt, hws, 0, data, ["memprof"], 0.0); snap("save_ckpt", save_s=time.time() - t1)
        os.remove(p); gc.collect(); snap("save_ckpt: file removed, gc")
    train(a.more, "train2")
    train(a.more, "train3 host skipped", skip="all")
    log.close()


if __name__ == "__main__":
    main()
