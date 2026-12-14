"""S3G: the trainer's GPU memory measured on its real path (held-out evaluation ON), 8 steps of m2v then 8 of codes at LC 3e-3.
Logs allocated/reserved after the pre-training empty_cache and at every step's guard read. Guard off. Writes one JSON."""
import json, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM/benchmarks/stage3")
import torch
import s3g_train as S
S.GPU_MAX_GB = 1e9
G = 2 ** 30
trace = []
_reset, _maxres = torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_reserved
def reset(*a, **k):
    _reset(*a, **k)
    e = {"at": "reset", "alloc": torch.cuda.memory_allocated() / G, "reserved": torch.cuda.memory_reserved() / G}
    trace.append(e); print("MEM", json.dumps(e), flush=True)
def maxres(*a, **k):
    v = _maxres(*a, **k)
    e = {"at": "step", "alloc": torch.cuda.memory_allocated() / G, "reserved": torch.cuda.memory_reserved() / G,
         "peak_alloc": torch.cuda.max_memory_allocated() / G, "peak_reserved": v / G}
    trace.append(e); print("MEM", json.dumps(e), flush=True)
    return v
torch.cuda.reset_peak_memory_stats, torch.cuda.max_memory_reserved = reset, maxres
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "vram_gb": torch.cuda.get_device_properties(0).total_memory / G, "eval": "real"}
for arm, lc in (("m2v", 0.0), ("codes", 3e-3)):
    d = out / ("real_" + arm)
    if (d / "state.pt").exists():
        (d / "state.pt").unlink()
    d.mkdir(exist_ok=True)
    trace.clear()
    t0 = time.time()
    r = S.train(arm, lc, 8 * 3300, d, dev, print)
    res[arm] = {"steps": r["steps"], "positions": r["positions"], "train_seconds": r["seconds"], "s_per_step": r["seconds"] / r["steps"],
                "trace": list(trace), "wall_with_load_s": time.time() - t0}
    print(arm, json.dumps({k: v for k, v in res[arm].items() if k != "trace"}), flush=True)
    del r
    torch.cuda.empty_cache()
(out / "memdiag_real.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print("MEMDIAG DONE", flush=True)
