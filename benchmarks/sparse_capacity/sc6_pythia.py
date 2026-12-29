#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_PYTHIA.md; F6_ARRIVO.md addition 3): the suite of F6_ARRIVO §2 on
# Pythia at the checkpoints near the phase 6 tokens. Per model and revision:
#   - lm-evaluation-harness with the library's defaults (shots, prompts, splits), fp32;
#   - the trivial controls: for multiple choice (WinoGrande apart, its choices are contexts), the choice with the highest
#     likelihood with an empty context, raw and divided by the choice's length as lm_eval's acc_norm, and the chance of
#     the docs (mean of 1 / choices); for TriviaQA and NQ-open, the best constant answer (the gold answer most common
#     over the docs, normalized); revision step0 of each model is the untrained control of every task;
#   - the parameters of the model, total and without the two embedding matrices.
# Numbers only: the reading against the rule of the page is done by sc6_pythia_read.py.
#   local:  python sc6_pythia.py --model pythia-70m --revisions step0 step512 --limit 8 --device cpu --out DIR
#   Kaggle: python sc6_pythia.py --push        (one kernel per model and account, after the commit is pushed)
#           python sc6_pythia.py --status | --pull
import argparse, json, os, re, string, subprocess, sys, time

KAGGLE_MODEL = None                                                          # set in the copy pushed to Kaggle
COMMIT = None                                                                # likewise: the pushed commit
PINS = ["lm_eval==0.4.9", "transformers==4.57.6", "datasets==3.6.0", "huggingface_hub==0.36.2", "accelerate==1.16.0"]
TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "sciq", "openbookqa",
         "triviaqa", "nq_open", "mmlu", "gsm8k"]
MC_CONTROL = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa", "mmlu"]
FLOOR = ["triviaqa", "nq_open"]
REVISIONS = ["step0", "step256", "step512", "step1000", "step2000", "step3000"]
TOK_PER_STEP = 2_097_152                                                     # 1,024 sequences x 2,048 tokens
PLAN = [("acct1", "pythia-410m"), ("acct2", "pythia-160m"), ("acct3", "pythia-70m")]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KDIR = os.environ.get("SC_PYTHIA_KERNELS", "E:/SiliconLLM_Artifacts/sparse_capacity/pythia_kernels")
RESULTS = os.path.join(ROOT, "results", "sparse_capacity", "pythia")


def leaves(d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from leaves(v)
        else:
            yield v


def norm_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def controls(lm, tm, limit):
    """The trivial controls of the multiple-choice tasks and the floor of TriviaQA and NQ-open."""
    import numpy as np
    from lm_eval.tasks import get_task_dict
    from lm_eval.api.instance import Instance
    out = {}
    for name in MC_CONTROL:
        tasks = list(leaves(get_task_dict([name], tm)))
        n_all, acc, accn, chance = 0, 0.0, 0.0, 0.0
        for t in tasks:
            docs = list(t.eval_docs)[:limit] if limit else list(t.eval_docs)
            reqs, spans = [], []
            for doc in docs:
                ch = t.doc_to_choice(doc); tg = t.doc_to_target(doc)
                tg = ch.index(tg) if isinstance(tg, str) else (tg[0] if isinstance(tg, list) else int(tg))
                spans.append((len(reqs), len(ch), tg, [float(len(c)) for c in ch]))
                for c in ch:
                    reqs.append(Instance(request_type="loglikelihood", doc=doc, arguments=("", t.config.target_delimiter + c), idx=0))
            ll = [r[0] for r in lm.loglikelihood(reqs, disable_tqdm=True)]
            for s, k, tg, ln in spans:
                x = np.array(ll[s:s + k])
                acc += float(np.argmax(x) == tg); accn += float(np.argmax(x / np.array(ln)) == tg); chance += 1.0 / k
            n_all += len(docs)
        out[name] = dict(n=n_all, question_less_acc=acc / n_all, question_less_acc_norm=accn / n_all, chance=chance / n_all)
    for name in FLOOR:
        t = list(leaves(get_task_dict([name], tm)))[0]
        docs = list(t.eval_docs)[:limit] if limit else list(t.eval_docs)
        sets = []
        for doc in docs:
            tg = t.doc_to_target(doc); tg = tg if isinstance(tg, list) else [tg]
            sets.append({norm_answer(a) for a in tg})
        count = {}
        for s in sets:
            for a in s:
                count[a] = count.get(a, 0) + 1
        best = max(count, key=count.get)
        out[name] = dict(n=len(docs), best_constant_answer=best, floor_exact_match=count[best] / len(docs))
    return out


def evaluate(model, revisions, out_dir, limit, device, batch):
    import torch, lm_eval
    from importlib.metadata import version
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    os.makedirs(out_dir, exist_ok=True); tm = TaskManager()
    for rev in revisions:
        path = os.path.join(out_dir, f"{model}_{rev}.json")
        if os.path.exists(path):
            print("done already:", path, flush=True); continue
        t0 = time.time()
        lm = HFLM(pretrained=f"EleutherAI/{model}", revision=rev, dtype="float32", device=device, batch_size=batch)
        params = dict(total=sum(p.numel() for p in lm.model.parameters()),
                      without_embeddings=sum(p.numel() for n, p in lm.model.named_parameters() if "embed" not in n))
        res = lm_eval.simple_evaluate(model=lm, tasks=TASKS, limit=limit, task_manager=tm, log_samples=False)
        ctl = controls(lm, tm, limit)
        step = int(rev.replace("step", ""))
        rec = dict(model=model, revision=rev, step=step, tokens=step * TOK_PER_STEP, params=params, limit=limit,
                   results=res["results"], groups=res.get("groups"), n_shot=res.get("n-shot"), n_samples=res.get("n-samples"),
                   versions=res.get("versions"), controls=ctl, commit=COMMIT, wall_s=time.time() - t0,
                   device=torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != "cpu" else "cpu",
                   libs={p: version(p) for p in ("lm_eval", "transformers", "datasets", "torch")})
        json.dump(rec, open(path, "w"), indent=1, default=str)
        print("RESULT", model, rev, f"{rec['wall_s']:.0f} s", flush=True)
        del lm; torch.cuda.empty_cache() if torch.cuda.is_available() else None


# --------------------------------------------------------------------------------------------------- Kaggle driver
def _ops(account, *args):
    P = sys.executable
    return subprocess.run([P, os.path.join(ROOT, "scripts", "kaggle_ops.py"), "raw", account, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _user(account):
    return json.load(open(os.path.join(os.path.expanduser("~"), ".kaggle_accounts", account, "kaggle.json")))["username"]


def _slug(model):
    return "sc6-" + model.replace(".", "-")


def push():
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    remote = subprocess.run(["git", "branch", "-r", "--contains", head], capture_output=True, text=True, cwd=ROOT).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", os.path.abspath(__file__)], capture_output=True, text=True, cwd=ROOT).stdout
    if not remote.strip() or dirty.strip():
        sys.exit(f"refused: HEAD {head[:7]} not pushed or this script dirty")
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    for account, model in PLAN:
        d = os.path.join(KDIR, model); os.makedirs(d, exist_ok=True)
        body = src.replace('KAGGLE_MODEL = None ', f'KAGGLE_MODEL = "{model}"', 1).replace('COMMIT = None ', f'COMMIT = "{head}"', 1)
        assert f'KAGGLE_MODEL = "{model}"' in body and f'COMMIT = "{head}"' in body
        open(os.path.join(d, "sc6_pythia.py"), "w", encoding="utf-8", newline="\n").write(body)
        meta = dict(id=f"{_user(account)}/{_slug(model)}", title=_slug(model), code_file="sc6_pythia.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
                    dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        r = _ops(account, "kernels", "push", "-p", d)
        print(account, model, r.returncode, (r.stdout + r.stderr).strip()[-300:], flush=True)


def status():
    for account, model in PLAN:
        r = _ops(account, "kernels", "status", f"{_user(account)}/{_slug(model)}")
        print(account, model, (r.stdout + r.stderr).strip()[-200:], flush=True)


def pull():
    for account, model in PLAN:
        d = os.path.join(KDIR, model, "output"); os.makedirs(d, exist_ok=True)
        r = _ops(account, "kernels", "output", f"{_user(account)}/{_slug(model)}", "-p", d)
        print(account, model, r.returncode, (r.stdout + r.stderr).strip()[-200:], flush=True)
        os.makedirs(RESULTS, exist_ok=True)
        for root, _, files in os.walk(d):
            for f in files:
                if f.startswith(model + "_step") and f.endswith(".json"):
                    open(os.path.join(RESULTS, f), "wb").write(open(os.path.join(root, f), "rb").read())
                if f.endswith(".log"):
                    open(os.path.join(RESULTS, f"{model}_kaggle.log"), "wb").write(open(os.path.join(root, f), "rb").read())


def main():
    if KAGGLE_MODEL:                                                         # the copy running on Kaggle
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PINS, check=True)
        print("CONFIG", json.dumps(dict(model=KAGGLE_MODEL, revisions=REVISIONS, tasks=TASKS, commit=COMMIT, pins=PINS)), flush=True)
        return evaluate(KAGGLE_MODEL, REVISIONS, "/kaggle/working/pythia", None, "cuda", 32)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--revisions", nargs="+", default=REVISIONS); ap.add_argument("--out")
    ap.add_argument("--limit", type=int); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", default=32)
    ap.add_argument("--push", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--pull", action="store_true")
    a = ap.parse_args()
    if a.push:
        return push()
    if a.status:
        return status()
    if a.pull:
        return pull()
    print("CONFIG", json.dumps(dict(model=a.model, revisions=a.revisions, tasks=TASKS, limit=a.limit, device=a.device)), flush=True)
    evaluate(a.model, a.revisions, a.out, a.limit, a.device, int(a.batch) if str(a.batch).isdigit() else a.batch)


if __name__ == "__main__":
    main()
