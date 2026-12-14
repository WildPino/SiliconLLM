# Diagnosis (not a measurement): residual norm per block and the norm each mixer adds, on phase 4's e2k s0 checkpoint
# and on the AFF calibration's checkpoint, on code windows, explicit lines and the mechanism test's aff rows.
import sys
sys.path.insert(0, "D:/_THINGS/Progetti/SiliconLLM_sparse/benchmarks/sparse_capacity")
import torch, numpy as np
import sc4_train as S4, sc_attn_mech as MM
dev = torch.device("cuda")
data = S4.Data4("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 0)
m, opt, hws = S4.build_arm(S4.ARMS["e2k"], data.V, 0, dev)
def probe(tag):
    m.eval(); st = {}; hs = []
    for i, b in enumerate(m.blocks):
        hs.append(b.register_forward_hook(lambda mod, inp, o, i=i: st.__setitem__(("res", i), (o[0] if isinstance(o, tuple) else o).detach().float())))
        hs.append(b.mix.register_forward_hook(lambda mod, inp, o, i=i: st.__setitem__(("mix", i), o.detach().float())))
    for name, rows in (("code", [data.d.code_seq() for _ in range(8)]), ("explicit", [data._lines(data.egen, "en") for _ in range(8)]), ("aff", list(MM.Data("E:/SiliconLLM_Artifacts/workspace/kaggle_rung1/main_run/data", 77).batch(8).numpy()))):
        xy = torch.from_numpy(np.stack(rows)).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m(xy[:, :-1])
        print(f"== {tag} {name}: " + "  ".join(f"L{i}{'a' if not hasattr(b.mix, 'A_log') else 's'} res {st[('res', i)].norm(dim=-1).mean():.3g} mix {st[('mix', i)].norm(dim=-1).mean():.3g}" for i, b in enumerate(m.blocks)), flush=True)
        # by position: residual after the last block at positions 0-15, 100, 500
        r = st[("res", len(m.blocks) - 1)].norm(dim=-1).mean(0)
        print(f"   last residual by position: 0:{r[0]:.3g} 8:{r[8]:.3g} 64:{r[64]:.3g} 256:{r[256]:.3g} 511:{r[511]:.3g}")
    for h in hs: h.remove()

for ckp in ("E:/SiliconLLM_Artifacts/sparse_capacity/f4/f4_e2k_s0/last.pt", "E:/SiliconLLM_Artifacts/sparse_capacity/aff_calib/aff_calib.pt"):
    ck = torch.load(ckp, map_location="cpu", weights_only=False, mmap=True)
    m.load_state_dict({k: v.to(dev) for k, v in ck["model"].items()}); step = ck.get("step"); del ck
    probe(ckp.split("/")[-2] + f" step {step}")
