#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_PROTOCOL.md, amendment 1): the projection of rule (c) before the launch. Four of the ten
# Pythia 70m seeds of sc6_seedfloor.py (step1000) stand for the four arms: equal skill, with real doc and seed noise.
# e16k is then given a true loss L: each correct answer flipped to wrong with the same chance in every draw,
# f = L x (mean skill above the references) / (mean summed accuracy), both over the ten seeds, so the seed noise stays
# (third review, item 2). SciQ's control is pythia-70m's for every arm. The bootstrap at 2,000 resamples.
# The four seeds are drawn as independent arms; in the run none, e2k s0 and e16k share seed 0 (third review, item 8).
#   python benchmarks/sparse_capacity/sc6_c_power.py [draws, default 150]   -> results/sparse_capacity/f6/c_power.json
import json, os, random, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, '..', '..')); sys.path.insert(0, HERE)
import sc6_f6verdict as V
V.B = 2000
D = 'results/sparse_capacity/f6/seed_floor/'
floor = json.load(open('results/sparse_capacity/f6/seed_floor.json'))
ms, T = floor['models'], list(V.C_TASKS)
rows = {m: {t: V.bits(json.load(open(D + f'{m}_step1000.json'))['per_doc'][t]).astype(float) for t in T} for m in ms}
g = json.load(open('results/sparse_capacity/pythia/pythia-70m_step1000.json'))
ctl = V.bits(g['controls']['sciq']['per_doc']['sciq']['question_less_acc_norm']).astype(float)
refs = {"lambada_openai": V.C_TASKS["lambada_openai"]["ref"], "sciq": max(0.25, ctl.mean())}
ABAR = float(np.mean([sum(rows[m][t].mean() for t in T) for m in ms]))
SBAR = float(np.mean([sum(rows[m][t].mean() - refs[t] for t in T) for m in ms]))
res = {}


def run(loss, n, seed):
    random.seed(seed); rng = np.random.default_rng(seed); out = []
    f = loss * SBAR / ABAR
    for _ in range(n):
        a = random.sample(ms, 4)
        docs = {t: [rows[m][t].copy() for m in a] for t in T}
        if loss:
            for t in T:
                y = docs[t][3]; y[rng.random(len(y)) < f] = 0.0
        s = {t: {nm: dict(docs=docs[t][i].tolist(), **({"control": ctl.tolist()} if t == "sciq" else {}))
                 for i, nm in enumerate(("none_s0", "e2k_s0", "e2k_s1", "e16k_s0"))} for t in T}
        out.append(V.c_rule(s))
    fr = lambda arm, d: sum(o["verdict"][arm] == d for o in out) / n
    e16 = np.array([o['e16k']['delta'] for o in out]); h16 = np.array([o['e16k']['half_width'] for o in out])
    e2 = np.array([o['e2k']['delta'] for o in out]); h2 = np.array([o['e2k']['half_width'] for o in out])
    res[f"{loss:.2f}"] = dict(
        flip_share=f, e16k_pass=fr('e16k', 'PASS'), e16k_fail=fr('e16k', 'FAIL'), e2k_pass=fr('e2k', 'PASS'),
        e2k_fail=fr('e2k', 'FAIL'), whole_pass=fr('as_a_whole', 'PASS'),
        planted_fail=sum(o["planted"]["decision"] == "FAIL" for o in out) / n,
        planted_delta=float(np.mean([o['planted']['delta'] for o in out])),
        seed_gap_ok=sum(o["seed"]["ok"] for o in out) / n,
        floor_used=sum(o["seed"]["var_used"] == o["seed"]["var_floor"] for o in out) / n,
        half_width_e16k=float(np.median(h16)), half_width_e2k=float(np.median(h2)),
        e16k_delta_mean=float(e16.mean()), e16k_delta_sd=float(e16.std(ddof=1)),
        e16k_covered=float(np.mean(np.abs(e16 + loss) <= h16)), e2k_covered=float(np.mean(np.abs(e2) <= h2)))
    r = res[f"{loss:.2f}"]
    print(f"e16k true loss {loss:.2f}: e16k PASS {r['e16k_pass']:.3f} FAIL {r['e16k_fail']:.3f} | e2k PASS {r['e2k_pass']:.3f}"
          f" FAIL {r['e2k_fail']:.3f} | whole PASS {r['whole_pass']:.3f} | h16 {r['half_width_e16k']:.3f} h2 {r['half_width_e2k']:.3f}"
          f" | e16k delta {r['e16k_delta_mean']:+.3f} sd {r['e16k_delta_sd']:.3f} covered {r['e16k_covered']:.3f}"
          f" | planted {r['planted_delta']:+.3f} FAIL {r['planted_fail']:.2f}", flush=True)


n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
for loss in (0.0, 0.2, 0.35, 0.5, 0.8):
    run(loss, n, 1)
json.dump(dict(draws=n, bootstrap=V.B, seed_floor_var_sum=floor['var_sum'], mean_summed_acc=ABAR, mean_skill=SBAR,
               injection="fixed rate over the ten seeds' means", by_true_loss=res),
          open('results/sparse_capacity/f6/c_power.json', 'w'), indent=1)
