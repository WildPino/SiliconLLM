#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_BANK_KERNEL.md §3, test 2): the bank levers against today's path at
# D384 L10 e2k on the host, the hybrid with the fused scan, 16 x 512 tokens of real data (sc4_train.Data4, seed 0).
#   bitwise  lever 1 against today's: BIT_STEPS steps from the same init and batches, each arm in its own process; the
#            digest of the losses, gradient norms, GPU parameters and the host's masters, moments, codes and scales
#   grads    lever 2 against today's: one step's forward and backward from the same weights and batch, in one process;
#            the loss, and the relative error of the gradient of every GPU parameter and of the host's straight-through
#            gradients of every layer
#   ab       lever 2 against today's: AB_STEPS steps from the same init and batches, each arm in its own process; the loss
#            of every step, then BPB and top-1 on the first EVAL_TOK tokens of the held-out stream (p62)
#   topk     (on request) the cause of the gradient error growing with depth, in one forward of the grads batch: per
#            layer, the relative difference of the bank's input between today's path and lever 2, the share of tokens
#            whose set of k experts differs, and the share of (token, expert) pairs that differ
# Numbers only: the reading against the rule of the page (A/B apart by more than 0.005 BPB) is written in the page.
# Not a timing. -> results/sparse_capacity/f6_bank_parity.json
#   python benchmarks/sparse_capacity/sc6_bank_parity.py            (the three parts)
#   python benchmarks/sparse_capacity/sc6_bank_parity.py --part grads
#   python benchmarks/sparse_capacity/sc6_bank_parity.py --part topk
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "results", "sparse_capacity", "f6_bank_parity.json")
D, L, H, E = 384, 10, 8, 2048
BIT_STEPS, AB_STEPS, EVAL_TOK = 3, 300, 262_144
DATA = os.environ.get("SC_DATA", "E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data")


def _setup():
    import torch
    sys.path.insert(0, HERE)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda")


def set_bank(m, bank):
    """The flags of sc6_time.build for bank lever 0, 1 or 2, on a built model."""
    m.bank_out_of_ckpt = bank > 0
    for b in m.blocks:
        b.mlp.rebuild_weights = bank == 1; b.mlp.bank_kernel = bank == 2


def run_arm(bank, steps, path):
    import torch
    dev = _setup()
    import sc6_time as TM, sc4_train as S4, sc2_train as T
    m, opt, hws, kinds = TM.build("hybrid", D, L, H, E, 1, 2, dev, seed=0, bank=bank)
    data = S4.Data4(DATA, 0)
    losses, gns = [], []
    t0 = time.time()
    for i in range(steps):
        xy = data.batch(16).to(dev)
        loss, gn, _ = S4.train_step(m, opt, hws, xy, 2048, i, steps, mb=16)
        losses.append(float(loss)); gns.append(float(gn))
    m.updater.wait(); torch.cuda.synchronize()
    out = dict(bank=bank, steps=steps, mixers=kinds, wall_s=time.time() - t0, losses=losses, losses_hex=[x.hex() for x in losses],
               gn=gns, bank_path_seen=sorted({getattr(b.mlp, "path", "not reported") for b in m.blocks}),
               gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    if steps == BIT_STEPS:
        h = hashlib.sha256()
        for x in out["losses_hex"] + [g.hex() for g in gns]:
            h.update(x.encode())
        for n, p in sorted(m.named_parameters()):
            h.update(n.encode()); h.update(p.detach().cpu().numpy().tobytes())
        for hw in hws:
            for d in (hw.p, hw.m, hw.v, hw.codes_h, hw.scale_h):
                for k in sorted(d):
                    h.update(d[k].numpy().tobytes())
        out["digest"] = h.hexdigest()
    else:
        out["eval"] = T.eval_stream(m, data.p62[:EVAL_TOK + 1], data.el, dev, 16)
    json.dump(out, open(path, "w"), indent=1)


def grads():
    import torch, torch.nn.functional as F
    dev = _setup()
    import sc6_time as TM, sc4_train as S4, sc4_host as H4
    m, opt, hws, kinds = TM.build("hybrid", D, L, H, E, 1, 2, dev, seed=0)
    xy = S4.Data4(DATA, 0).batch(16).to(dev)
    got = {}
    for bank in (0, 2):
        set_bank(m, bank)
        for hw in hws:
            hw.acc_c = 0
        m.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            lg, aux = m(xy[:, :-1])
            loss = F.cross_entropy(lg.float().reshape(-1, 2048), xy[:, 1:].reshape(-1))
        (loss + aux).backward(); torch.cuda.synchronize()
        got[bank] = dict(loss=float(loss), path=sorted({getattr(b.mlp, "path", "not reported") for b in m.blocks}),
                         gpu={n: p.grad.detach().float().cpu().clone() for n, p in m.named_parameters() if p.grad is not None},
                         host=[{n: hw.g[n].clone() for n in H4.NAMES} for hw in hws])
    rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-30))
    a, b = got[0], got[2]
    gpu = {n: rel(a["gpu"][n], b["gpu"][n]) for n in a["gpu"]}
    whole = rel(torch.cat([a["gpu"][n].reshape(-1) for n in sorted(a["gpu"])]), torch.cat([b["gpu"][n].reshape(-1) for n in sorted(a["gpu"])]))
    host = [{n: rel(x[n], y[n]) for n in H4.NAMES} for x, y in zip(a["host"], b["host"])]
    return dict(loss_today=a["loss"], loss_kernel=b["loss"], loss_diff=b["loss"] - a["loss"], path_today=a["path"], path_kernel=b["path"],
                gpu_grad_rel_whole=whole, gpu_grad_rel_max=max(gpu.values()), gpu_grad_rel_max_param=max(gpu, key=gpu.get),
                gpu_grad_rel=gpu, host_grad_rel=host, host_grad_rel_max=max(v for d in host for v in d.values()))


def topk():
    import torch
    dev = _setup()
    import sc6_time as TM, sc4_train as S4, sc4_model as M4
    orig = M4.PKRouter.forward
    def fwd(s, xf, k):                                                       # keep each layer's choices and bank input
        out = orig(s, xf, k); s._topi = out[0].detach().clone(); s._xin = xf.detach().clone(); return out
    M4.PKRouter.forward = fwd
    m, opt, hws, kinds = TM.build("hybrid", D, L, H, E, 1, 2, dev, seed=0)
    xy = S4.Data4(DATA, 0).batch(16).to(dev)
    got = {}
    with torch.no_grad():
        for bank in (0, 2):
            set_bank(m, bank)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                m(xy[:, :-1])
            got[bank] = [(b.mlp.router._topi, b.mlp.router._xin) for b in m.blocks]
    M4.PKRouter.forward = orig
    rows = []
    for li, ((t0, x0), (t2, x2)) in enumerate(zip(got[0], got[2])):
        a = torch.zeros(t0.shape[0], E, dtype=torch.bool, device=dev); b = torch.zeros_like(a)
        a.scatter_(1, t0, True); b.scatter_(1, t2, True)
        rows.append(dict(layer=li, bank_input_rel_diff=float((x0 - x2).norm() / x0.norm()),
                         tokens_other_set=float((a != b).any(1).float().mean()), pairs_changed=float((a ^ b).sum() / 2 / t0.numel())))
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), layers=rows)


def _child(bank, steps, name):
    p = os.path.join(ROOT, "results", "sparse_capacity", f".{name}.json")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--arm", str(bank), str(steps), p], cwd=ROOT)
    if r.returncode or not os.path.exists(p):
        return dict(error=f"rc {r.returncode}")
    out = json.load(open(p)); os.remove(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["bitwise", "grads", "ab"])
    ap.add_argument("--arm", nargs=3)
    a = ap.parse_args()
    if a.arm:
        return run_arm(int(a.arm[0]), int(a.arm[1]), a.arm[2])
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S")); res.update(size=dict(D=D, L=L, E=E, host=True, scan="fused Triton"),
               note="not a timing; real data (sc4_train.Data4, seed 0)")
    if "bitwise" in a.part:
        x, y = _child(0, BIT_STEPS, "bit0"), _child(1, BIT_STEPS, "bit1")
        res["bitwise"] = dict(today=x, lever1=y, digests_equal=x.get("digest") is not None and x.get("digest") == y.get("digest"))
        print("bitwise: digests", x.get("digest"), y.get("digest"), "paths", x.get("bank_path_seen"), y.get("bank_path_seen"), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "grads" in a.part:
        res["grads"] = grads()
        g = res["grads"]
        print("grads: loss", g["loss_today"], g["loss_kernel"], "GPU grad rel whole", g["gpu_grad_rel_whole"], "max", g["gpu_grad_rel_max"],
              g["gpu_grad_rel_max_param"], "host max", g["host_grad_rel_max"], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "topk" in a.part:
        res["topk"] = topk()
        for r in res["topk"]["layers"]:
            print("topk: layer", r["layer"], "bank input rel diff", r["bank_input_rel_diff"], "tokens with another set",
                  r["tokens_other_set"], "pairs changed", r["pairs_changed"], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    if "ab" in a.part:
        x, y = _child(0, AB_STEPS, "ab0"), _child(2, AB_STEPS, "ab2")
        ab = dict(today=x, kernel=y)
        if "eval" in x and "eval" in y:
            import statistics
            tail = lambda r: statistics.mean(r["losses"][-50:])
            ab.update(bpb_diff=y["eval"]["bpb"] - x["eval"]["bpb"], top1_diff=y["eval"]["top1"] - x["eval"]["top1"],
                      loss_last50_diff=tail(y) - tail(x), loss_max_abs_step_diff=max(abs(u - v) for u, v in zip(x["losses"], y["losses"])))
            print("ab: BPB", x["eval"]["bpb"], y["eval"]["bpb"], "diff", ab["bpb_diff"], "top-1 diff", ab["top1_diff"],
                  "loss last 50 diff", ab["loss_last50_diff"], flush=True)
        res["ab"] = ab
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
