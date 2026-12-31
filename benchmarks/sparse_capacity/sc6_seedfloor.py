#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_PROTOCOL.md section 5, rule (c)): the floor of the seed term. The tasks of (c) (LAMBADA,
# acc; SciQ, acc_norm: sc6_f6verdict.C_TASKS) on the ten Pythia 70m runs that differ only in their seed (pythia-70m and
# pythia-70m-seed1..9 of PolyPythias, van der Wal et al. 2025, section 2: the seed sets the initialization and the batch
# composition) at step1000 (2.1 G tokens, the nearest checkpoint to the arms' T), with sc6_pythia's library and
# settings, on the CPU. The across-seed variance of the summed accuracy is the floor of one arm's seed variance in (c).
#   python benchmarks/sparse_capacity/sc6_seedfloor.py [--limit 20 --out DIR]      (--limit: a smoke test, not the floor)
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc6_pythia as P                     # noqa: E402  (per_doc, the pins, the batch)
import sc6_f6verdict as V                  # noqa: E402  (C_TASKS)

MODELS = ["pythia-70m"] + [f"pythia-70m-seed{i}" for i in range(1, 10)]
REV = "step1000"
THREADS = 6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); ap.add_argument("--out")
    a = ap.parse_args()
    import torch, lm_eval
    from importlib.metadata import version
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    torch.set_num_threads(THREADS)
    out_dir = a.out or os.path.join(V.RESULTS, "seed_floor")
    os.makedirs(out_dir, exist_ok=True); tm = TaskManager(); tasks = list(V.C_TASKS)
    rows = {}
    for name in MODELS:
        path = os.path.join(out_dir, f"{name}_{REV}.json")
        if os.path.exists(path):
            rows[name] = json.load(open(path)); print("done already:", path, flush=True); continue
        t0 = time.time()
        lm = HFLM(pretrained=f"EleutherAI/{name}", revision=REV, dtype="float32", device="cpu", batch_size=P.LL_BATCH)
        r = lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=a.limit, task_manager=tm, log_samples=True)
        pd = P.per_doc(r.get("samples"))
        acc = {t: r["results"][t][f"{V.C_TASKS[t]['metric']},none"] for t in tasks}
        rec = dict(model=name, revision=REV, limit=a.limit, acc=acc, per_doc={t: pd[t][f"{V.C_TASKS[t]['metric']},none"] for t in tasks},
                   n={t: len(pd[t][f"{V.C_TASKS[t]['metric']},none"]) for t in tasks}, wall_s=time.time() - t0,
                   libs={p: version(p) for p in ("lm_eval", "transformers", "datasets", "torch")}, threads=THREADS)
        json.dump(rec, open(path, "w"), indent=1); rows[name] = rec
        print("RESULT", name, json.dumps(acc), f"{rec['wall_s']:.0f} s", flush=True)
        del lm
    sums = np.array([sum(rows[m]["acc"][t] for t in tasks) for m in MODELS])
    res = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), git_head=P.subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
               text=True, cwd=HERE).stdout.strip(), revision=REV, models=MODELS, tasks=tasks, limit=a.limit,
               acc={m: rows[m]["acc"] for m in MODELS}, sum=sums.tolist(), var_sum=float(sums.var(ddof=1)),
               sd={t: float(np.std([rows[m]["acc"][t] for m in MODELS], ddof=1)) for t in tasks},
               sd_sum=float(sums.std(ddof=1)), n_seeds=len(MODELS))
    gpu = os.path.join(os.path.dirname(V.RESULTS), "pythia", f"pythia-70m_{REV}.json")
    if os.path.exists(gpu) and not a.limit:                                  # the same model on the GPU (F6_PYTHIA)
        g = json.load(open(gpu))
        res["check_pythia_70m_gpu"] = {t: g["results"][t][f"{V.C_TASKS[t]['metric']},none"] for t in tasks}
    print("NUMBERS", json.dumps({k: v for k, v in res.items() if k != "acc"}), flush=True)
    if a.limit:
        print("SMOKE TEST (--limit): not written as the floor"); return
    json.dump(res, open(V.SEED_FLOOR, "w"), indent=1)


if __name__ == "__main__":
    main()
