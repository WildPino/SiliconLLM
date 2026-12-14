"""S3G: the trainer's GPU memory and step time, measured (3 steps of m2v, then 3 of codes at LC 3e-3); held-out evaluation stubbed out.
The peak counter starts after torch.cuda.empty_cache(), so it reads training only.  Writes one JSON."""
import json, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM/benchmarks/stage3")
import torch
import s3g_train as S
S.GPU_MAX_GB = 1e9
S.T.evaluate = lambda model, docs, dev: {"mean_top1": 0.0, "stub": True}
_reset = torch.cuda.reset_peak_memory_stats
def reset(*a, **k):
    torch.cuda.synchronize(); torch.cuda.empty_cache(); _reset(*a, **k)
torch.cuda.reset_peak_memory_stats = reset
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
res = {"gpu": torch.cuda.get_device_name(0), "vram_gb": torch.cuda.get_device_properties(0).total_memory / 2**30}
for arm, lc in (("m2v", 0.0), ("codes", 3e-3)):
    d = out / arm
    if (d / "state.pt").exists():
        (d / "state.pt").unlink()
    d.mkdir(exist_ok=True)
    t0 = time.time()
    r = S.train(arm, lc, 3 * 3300, d, dev, print)
    res[arm] = {"steps": r["steps"], "positions": r["positions"], "train_seconds": r["seconds"], "s_per_step": r["seconds"] / r["steps"],
                "peak_reserved_gb": r["gpu_peak_reserved_gb"], "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
                "wall_with_load_s": time.time() - t0}
    print(arm, json.dumps(res[arm]), flush=True)
    del r
    torch.cuda.empty_cache()
(out / "memdiag.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
print("MEMDIAG DONE", json.dumps(res), flush=True)
