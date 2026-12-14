# Diagnosis pilots (not a measurement) after amendment 1: the hybrids a1 and a2 with RoPE in their attention layers,
# on the registered stream (three parts, aff only, same seed), 1,500 steps, WSD decay over the last 10%.
import sys, json, time
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch
import sc_attn_mech as M
DATA = "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data"
dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = False
torch.cuda.set_per_process_memory_fraction(M.GPU_FRACTION, 0)
M.ARMS["a1r"] = dict(D=256, L=8, H=8, swa=(5,), rope=True, micro=16)
M.ARMS["a2r"] = dict(D=256, L=8, H=8, swa=(1, 5), rope=True, micro=16)
STEPS = 1500; M.DECAY_FROM = 1350
for arm in sys.argv[1:]:
    data = M.Data(DATA, 1000 + M.SEED); m, kinds = M.build(arm, data.V, M.SEED); m = m.to(dev); opt = M.make_opt(m)
    print("PILOT", arm, kinds, flush=True); t0 = time.time()
    for i in range(STEPS):
        loss, gn = M.train_step(m, opt, data.batch(M.MB).to(dev), i, STEPS, 16)
        if (i + 1) % 250 == 0:
            r = M.readings(m, data, dev, M.CURVE_N)["aff"]
            print(json.dumps(dict(arm=arm, step=i + 1, loss=round(loss, 4), acc=r["acc"], digit=r["digit"],
                                  wall_h=round((time.time() - t0) / 3600, 2))), flush=True)
    r = M.eval_family(m, data, dev, "aff", 2048)
    print(json.dumps(dict(arm=arm, final=r)), flush=True)
    torch.save(m.state_dict(), f"E:/SiliconLLM_Artifacts/sparse_capacity/attn_mech/em1/pilot_{arm}.pt")
    del m, opt; torch.cuda.empty_cache()
