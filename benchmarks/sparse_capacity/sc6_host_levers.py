#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_PROFILE_KERNEL.md §4): levers 1-3 of the host update (sc4_host
# ZERO_SKIP, HOST_THREADS, COPY_STREAM) against the update without them (no skip, 6 threads, the copy on the compute
# stream), bit for bit. The hybrid with the fused scan and bank lever 2 at D384 L10, banks on the host, real data
# (sc4_train.Data4, seed 0); each arm in its own process, from the same init and batches. Per step the loss and the
# gradient norm (hex); at the end one digest of the GPU parameters, the GPU AdamW's state and the host's masters, moments,
# codes and scales (not the host gradient: without the zeroing it holds the last step's gradient, by design).
#   cells  e2k, one micro-batch of 16, 3 steps:   off, on, planted (on, and the first micro-batch adds to the stale host
#                                                 gradient: the fault lever 1 would bring if the overwrite failed; it
#                                                 must differ)
#          e2k, two micro-batches of 8, 3 steps:  off, on (the first micro-batch writes, the second adds)
#          e16k, one micro-batch, 30 steps:       off, off again (the reference repeats itself), on
#          e16k, two micro-batches, 30 steps:     off, on (the second stream with the accumulation's wait)
# Numbers only; the reading is in the page. Not a timing. -> results/sparse_capacity/f6_host_levers_parity.json
#   python benchmarks/sparse_capacity/sc6_host_levers.py
#   python benchmarks/sparse_capacity/sc6_host_levers.py --arm 2048 16 3 on <out.json>     (one arm)
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "results", "sparse_capacity", "f6_host_levers_parity.json")
D, L, H = 384, 10, 8
CELLS = [(2048, 16, 3, ("off", "on", "planted")), (2048, 8, 3, ("off", "on")),
         (16384, 16, 30, ("off", "off", "on")), (16384, 8, 30, ("off", "on"))]
DATA = os.environ.get("SC_DATA", "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data")


def run_arm(E, mb, steps, mode, path):
    import torch
    sys.path.insert(0, HERE)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    import sc4_host as H4, sc6_time as TM, sc4_train as S4
    if mode == "off":
        H4.ZERO_SKIP, H4.HOST_THREADS, H4.COPY_STREAM = False, 6, False
    elif mode == "planted":
        H4.PLANT_STALE = True
    else:
        assert mode == "on", mode
    m, opt, hws, kinds = TM.build("hybrid", D, L, H, E, 1, 2, dev, seed=0, bank=2)
    data = S4.Data4(DATA, 0)
    losses, gns = [], []
    t0 = time.time()
    for i in range(steps):
        xy = data.batch(16).to(dev)
        loss, gn, _ = S4.train_step(m, opt, hws, xy, 2048, i, steps, mb=mb)
        losses.append(float(loss)); gns.append(float(gn))
    m.updater.wait(); torch.cuda.synchronize()
    h = hashlib.sha256()
    for n, p in sorted(m.named_parameters()):
        h.update(n.encode()); h.update(p.detach().cpu().contiguous().numpy())
        st = opt.state.get(p, {})
        for k in sorted(st):
            if torch.is_tensor(st[k]):
                h.update(k.encode()); h.update(st[k].detach().cpu().contiguous().reshape(-1).numpy())
    for hw in hws:
        for d in (hw.p, hw.m, hw.v, hw.codes_h, hw.scale_h):
            for k in sorted(d):
                h.update(d[k].contiguous().numpy())
    out = dict(E=E, mb=mb, accum=16 // mb, steps=steps, mode=mode, mixers=kinds, wall_s=time.time() - t0,
               levers=dict(zero_skip=H4.ZERO_SKIP, host_threads=hws[0].nthreads, copy_stream=H4.COPY_STREAM,
                           plant_stale=H4.PLANT_STALE),
               losses=losses, losses_hex=[x.hex() for x in losses], gn_hex=[x.hex() for x in gns], digest=h.hexdigest(),
               bank_path_seen=sorted({getattr(b.mlp, "path", "not reported") for b in m.blocks}),
               gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    json.dump(out, open(path, "w"), indent=1)


def same(a, b):
    return all(k in a and k in b for k in ("digest", "losses_hex", "gn_hex")) and \
        a["digest"] == b["digest"] and a["losses_hex"] == b["losses_hex"] and a["gn_hex"] == b["gn_hex"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", nargs=5)
    a = ap.parse_args()
    if a.arm:
        E, mb, steps, mode, path = a.arm
        return run_arm(int(E), int(mb), int(steps), mode, path)
    tw = "E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1"                # triton-windows, isolated (F6_SCAN_KERNEL)
    os.environ["PYTHONPATH"] = tw; os.environ["CC"] = os.path.join(tw, "triton", "runtime", "tcc", "tcc.exe")
    res = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), size=dict(D=D, L=L, host=True, scan="fused Triton", bank_lever=2),
               note="not a timing; real data (sc4_train.Data4, seed 0)", cells=[])
    for E, mb, steps, modes in CELLS:
        cell = dict(E=E, mb=mb, steps=steps, arms=[])
        res["cells"].append(cell)
        for j, mode in enumerate(modes):
            p = os.path.join(ROOT, "results", "sparse_capacity", f".hl_{E}_{mb}_{mode}_{j}.json")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--arm", str(E), str(mb), str(steps), mode, p],
                               cwd=ROOT, capture_output=True, text=True)
            arm = json.load(open(p)) if (r.returncode == 0 and os.path.exists(p)) else dict(mode=mode, error=r.stderr[-2000:])
            if os.path.exists(p):
                os.remove(p)
            cell["arms"].append(arm)
            print(f"E={E} mb={mb} steps={steps} {mode}: digest {arm.get('digest', 'ERROR')[:16]} losses "
                  f"{[round(x, 5) for x in arm.get('losses', [])][:3]} levers {arm.get('levers')} wall {arm.get('wall_s', 0):.0f} s",
                  flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
        arms = cell["arms"]; off = arms[0]
        cell["on_equal_to_off"] = same(off, next(x for x in arms if x.get("mode") == "on"))
        if "planted" in modes:
            cell["planted_differs"] = not same(off, next(x for x in arms if x.get("mode") == "planted"))
        if modes.count("off") == 2:
            cell["off_repeats"] = same(off, arms[1])
        print(f"E={E} mb={mb}: " + ", ".join(f"{k} {v}" for k, v in cell.items() if isinstance(v, bool)), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
