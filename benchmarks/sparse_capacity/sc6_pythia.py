#!/usr/bin/env python3
# Sparse Capacity, phase 6, before the protocol (F6_PYTHIA.md; F6_ARRIVO.md addition 3): the suite of F6_ARRIVO §2 on
# Pythia at the checkpoints near the phase 6 tokens. Per model and revision:
#   - lm-evaluation-harness with the library's defaults (shots, prompts, splits, recorded with the task configs), fp32;
#     loglikelihood tasks first at batch 8, then the generation tasks at batch 32 (amendment of 2026-12-30, §5a); the
#     per-doc 0/1 of every metric is kept, for the paired readings;
#   - the trivial controls, from the docs or from the model:
#     multiple choice: the choice with the highest likelihood with an empty context (not WinoGrande, whose choices are
#     contexts), raw and divided by the choice's length as lm_eval's acc_norm, per doc; the chance of the docs (mean of
#     1 / choices); the best constant position (the gold index most common over the docs);
#     TriviaQA, NQ-open, GSM8K: the best constant answer, with the normalization of each task's own exact match;
#     LAMBADA: a word drawn at random from the passage (expected accuracy) and the best constant word;
#     revision step0 of each model is the untrained control of every task (its generation tasks on 500 docs);
#   - the parameters of the model, total and without the two embedding matrices.
# Numbers only: the reading against the rule of the page is done by sc6_pythia_read.py.
#   local:  python sc6_pythia.py --model pythia-70m --revisions step0 step512 --limit 8 --device cpu --out DIR
#   Kaggle: python sc6_pythia.py --push [--only SLUG ...]   (the kernels of PLAN, after the commit is pushed)
#           python sc6_pythia.py --status | --pull [--only SLUG ...]
import argparse, json, os, re, string, subprocess, sys, time

KAGGLE_MODEL = None                                                          # set in the copy pushed to Kaggle
KAGGLE_REVISIONS = None                                                      # likewise: the revisions of that kernel
COMMIT = None                                                                # likewise: the pushed commit
PINS = ["lm_eval==0.4.9", "transformers==4.57.6", "datasets==3.6.0", "huggingface_hub==0.36.2", "accelerate==1.16.0"]
TASKS = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "lambada_openai", "sciq", "openbookqa",
         "triviaqa", "nq_open", "mmlu", "gsm8k"]
MC_CONTROL = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "sciq", "openbookqa", "mmlu"]
FLOOR = ["triviaqa", "nq_open"]
REVISIONS = ["step0", "step256", "step512", "step1000", "step2000", "step3000"]
TOK_PER_STEP = 2_097_152                                                     # 1,024 sequences x 2,048 tokens
GEN_TASKS = ["triviaqa", "nq_open", "gsm8k"]                                 # generate_until; the others are loglikelihood
LL_BATCH = 8                                # amendment of 2026-12-30: at 32 the first (longest) loglikelihood batch ran out of memory
STEP0_GEN_LIMIT = 500                       # amendment: step0's generation tasks on their first 500 docs
GUARD_S = 11 * 3600                         # a kernel stops before a revision that would cross 11 h (Kaggle stops at 12 h)
REV_410 = ["step0", "step256", "step512", "step1000"]                       # amendment: the 410m only for (b) at total parameters
# (account, model, revisions, kernel slug)
PLAN = [("acct1", "pythia-410m", REV_410[:2], "sc6-pythia-410m"),
        ("acct2", "pythia-160m", REVISIONS, "sc6-pythia-160m"),
        ("acct3", "pythia-70m", REVISIONS, "sc6-pythia-70m"),
        ("acct3", "pythia-410m", REV_410[2:], "sc6-pythia-410m-b")]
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


def _bits(xs):
    return "".join("1" if x else "0" for x in xs)


def _em_norm(task, s):
    """The normalization of the task's own exact_match (lm_eval api/metrics.py, exact_match_hf_evaluate), in its order."""
    kw = task._metric_fn_kwargs.get("exact_match", {})
    for rx in kw.get("regexes_to_ignore") or []:
        s = re.sub(rx, "", s)
    if kw.get("ignore_case"):
        s = s.lower()
    if kw.get("ignore_punctuation"):
        s = s.translate(str.maketrans("", "", string.punctuation))
    return s


def per_doc(samples):
    """Per task and per 'metric,filter', the per-doc values of every 0/1 metric as a string of 0 and 1, in doc_id order."""
    out = {}
    for task, rows in (samples or {}).items():
        d = {}
        for x in sorted(rows, key=lambda x: x["doc_id"]):
            for m in x.get("metrics", []):
                d.setdefault(f"{m},{x['filter']}", []).append(x.get(m))
        out[task] = {k: _bits(v) for k, v in d.items() if all(hasattr(z, "__float__") and float(z) in (0.0, 1.0) for z in v)}
    return out


def controls(lm, tm, limit):
    """The trivial controls of §3 and of the amendment (§5a)."""
    import numpy as np
    from lm_eval.tasks import get_task_dict
    from lm_eval.api.instance import Instance
    out = {}
    for name in MC_CONTROL + ["winogrande"]:
        n_all, chance, gold_idx, qa, qn, sub = 0, 0.0, {}, 0, 0, {}
        for t in leaves(get_task_dict([name], tm)):
            docs = list(t.eval_docs)[:limit] if limit else list(t.eval_docs)
            reqs, spans = [], []
            for doc in docs:
                ch = t.doc_to_choice(doc)                                    # gold as lm_eval's process_results (api/task.py)
                tg = t.doc_to_text(doc) if getattr(t, "multiple_input", 0) else t.doc_to_target(doc)
                tg = ch.index(tg) if isinstance(tg, str) else (tg[0] if isinstance(tg, list) else int(tg))
                gold_idx[tg] = gold_idx.get(tg, 0) + 1; chance += 1.0 / len(ch)
                if name != "winogrande":                                     # its choices are contexts
                    spans.append((len(reqs), len(ch), tg, [float(len(c)) for c in ch]))
                    for c in ch:
                        reqs.append(Instance(request_type="loglikelihood", doc=doc, arguments=("", t.config.target_delimiter + c), idx=0))
            if reqs:
                ll = [r[0] for r in lm.loglikelihood(reqs, disable_tqdm=True)]
                a_t, n_t = [], []
                for s0, k, tg, ln in spans:
                    x = np.array(ll[s0:s0 + k])
                    a_t.append(int(np.argmax(x) == tg)); n_t.append(int(np.argmax(x / np.array(ln)) == tg))
                qa += sum(a_t); qn += sum(n_t)
                sub[t.config.task] = dict(question_less_acc=_bits(a_t), question_less_acc_norm=_bits(n_t))
            n_all += len(docs)
        best = max(gold_idx, key=gold_idx.get)
        rec = dict(n=n_all, chance=chance / n_all, constant_index=best, constant_index_floor=gold_idx[best] / n_all)
        if sub:
            rec.update(question_less_acc=qa / n_all, question_less_acc_norm=qn / n_all, per_doc=sub)
        out[name] = rec
    for name in FLOOR + ["gsm8k"]:
        t = list(leaves(get_task_dict([name], tm)))[0]
        docs = list(t.eval_docs)[:limit] if limit else list(t.eval_docs)
        count = {}
        for doc in docs:
            tg = t.doc_to_target(doc); tg = tg if isinstance(tg, list) else [tg]
            for a in {_em_norm(t, str(a)) for a in tg}:
                count[a] = count.get(a, 0) + 1
        best = max(count, key=count.get)
        out[name] = dict(n=len(docs), best_constant_answer=best, floor_exact_match=count[best] / len(docs),
                         normalization=t._metric_fn_kwargs.get("exact_match", {}))
    t = list(leaves(get_task_dict(["lambada_openai"], tm)))[0]
    docs = list(t.eval_docs)[:limit] if limit else list(t.eval_docs)
    strip = str.maketrans("", "", string.punctuation); rnd, count = 0.0, {}
    for doc in docs:
        target = t.doc_to_target(doc).strip().translate(strip)
        words = [w.translate(strip) for w in t.doc_to_text(doc).split(" ") if w]
        rnd += sum(w == target for w in words) / max(1, len(words)); count[target] = count.get(target, 0) + 1
    best = max(count, key=count.get)
    out["lambada_openai"] = dict(n=len(docs), random_context_word=rnd / len(docs), best_constant_answer=best,
                                 constant_answer_floor=count[best] / len(docs))
    return out


def evaluate(model, revisions, out_dir, limit, device, batch, ll_batch=LL_BATCH):
    """Loglikelihood tasks and the controls at `ll_batch`, then the generation tasks at `batch` (the batch changes the
    padding only); on out of memory a part is run again at half its batch. Each part is also written as it ends."""
    import torch, lm_eval
    from importlib.metadata import version
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    os.makedirs(out_dir, exist_ok=True); tm = TaskManager(); start, walls = time.time(), []
    for rev in revisions:
        path = os.path.join(out_dir, f"{model}_{rev}.json")
        if os.path.exists(path):
            print("done already:", path, flush=True); continue
        if walls and time.time() - start + 1.25 * max(walls) > GUARD_S:
            print("TIME GUARD: stop before", rev, f"elapsed {time.time() - start:.0f} s", flush=True); break
        t0 = time.time()
        lm = HFLM(pretrained=f"EleutherAI/{model}", revision=rev, dtype="float32", device=device, batch_size=batch)
        params = dict(total=sum(p.numel() for p in lm.model.parameters()),
                      without_embeddings=sum(p.numel() for n, p in lm.model.named_parameters() if "embed" not in n))
        gen_limit = min(limit or STEP0_GEN_LIMIT, STEP0_GEN_LIMIT) if rev == "step0" else limit
        res, wall, used, docs, ctl = {}, {}, {}, {}, None
        for part, tasks, b, lim in (("loglikelihood", [t for t in TASKS if t not in GEN_TASKS], ll_batch, limit),
                                    ("generate_until", [t for t in TASKS if t in GEN_TASKS], batch, gen_limit)):
            t1 = time.time()
            while True:
                lm.batch_size_per_gpu = b                                    # HFLM reads it at each call (lm_eval 0.4.9)
                try:
                    r = lm_eval.simple_evaluate(model=lm, tasks=tasks, limit=lim, task_manager=tm, log_samples=True); break
                except torch.cuda.OutOfMemoryError:
                    if b <= 1:
                        raise
                    b = max(1, b // 2); torch.cuda.empty_cache(); print("OUT OF MEMORY", model, rev, part, "batch ->", b, flush=True)
            wall[part] = time.time() - t1; used[part] = b
            for k in ("results", "groups", "n-shot", "n-samples", "versions", "configs"):
                res.setdefault(k, {}).update(r.get(k) or {})
            pd = per_doc(r.get("samples")); docs.update(pd); del r
            if part == "loglikelihood":
                t1 = time.time(); ctl = controls(lm, tm, limit); wall["controls"] = time.time() - t1
            json.dump(dict(model=model, revision=rev, part=part, batch=b, limit=lim, wall_s=wall, results=res["results"],
                           per_doc=pd, controls=ctl), open(os.path.join(out_dir, f"{model}_{rev}.{part}.partial"), "w"), default=str)
            print("PART", model, rev, part, f"batch {b}", f"{wall[part]:.0f} s", flush=True)
        step = int(rev.replace("step", ""))
        rec = dict(model=model, revision=rev, step=step, tokens=step * TOK_PER_STEP, params=params, limit=limit,
                   limits=dict(loglikelihood=limit, generate_until=gen_limit),
                   results=res["results"], groups=res.get("groups"), n_shot=res.get("n-shot"), n_samples=res.get("n-samples"),
                   versions=res.get("versions"), configs=res.get("configs"), controls=ctl, per_doc=docs, commit=COMMIT,
                   wall_s=time.time() - t0, wall_parts_s=wall, batch=used,
                   device=torch.cuda.get_device_name(0) if torch.cuda.is_available() and device != "cpu" else "cpu",
                   libs={p: version(p) for p in ("lm_eval", "transformers", "datasets", "torch")})
        json.dump(rec, open(path, "w"), indent=1, default=str)
        walls.append(rec["wall_s"]); print("RESULT", model, rev, f"{rec['wall_s']:.0f} s", flush=True)
        del lm; torch.cuda.empty_cache() if torch.cuda.is_available() else None


# --------------------------------------------------------------------------------------------------- Kaggle driver
def _ops(account, *args):
    P = sys.executable
    return subprocess.run([P, os.path.join(ROOT, "scripts", "kaggle_ops.py"), "raw", account, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _user(account):
    return json.load(open(os.path.join(os.path.expanduser("~"), ".kaggle_accounts", account, "kaggle.json")))["username"]


def _rows(only):
    return [r for r in PLAN if not only or r[3] in only]


def _commit_of(slug):
    """The commit written into the copy pushed for that kernel, to name its log."""
    try:
        m = re.search(r'^COMMIT = "([0-9a-f]+)"', open(os.path.join(KDIR, slug, "sc6_pythia.py"), encoding="utf-8").read(), re.M)
        return m.group(1)[:7] if m else "unknown"
    except OSError:
        return "unknown"


def push(only):
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    remote = subprocess.run(["git", "branch", "-r", "--contains", head], capture_output=True, text=True, cwd=ROOT).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--", os.path.abspath(__file__)], capture_output=True, text=True, cwd=ROOT).stdout
    if not remote.strip() or dirty.strip():
        sys.exit(f"refused: HEAD {head[:7]} not pushed or this script dirty")
    src = open(os.path.abspath(__file__), encoding="utf-8").read()
    for account, model, revs, slug in _rows(only):
        d = os.path.join(KDIR, slug); os.makedirs(d, exist_ok=True)
        body = (src.replace('KAGGLE_MODEL = None ', f'KAGGLE_MODEL = "{model}"', 1)
                   .replace('KAGGLE_REVISIONS = None ', f'KAGGLE_REVISIONS = {json.dumps(revs)}', 1)
                   .replace('COMMIT = None ', f'COMMIT = "{head}"', 1))
        assert f'KAGGLE_MODEL = "{model}"' in body and f'KAGGLE_REVISIONS = {json.dumps(revs)}' in body and f'COMMIT = "{head}"' in body
        open(os.path.join(d, "sc6_pythia.py"), "w", encoding="utf-8", newline="\n").write(body)
        meta = dict(id=f"{_user(account)}/{slug}", title=slug, code_file="sc6_pythia.py", language="python",
                    kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
                    dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        r = _ops(account, "kernels", "push", "-p", d)
        print(account, slug, revs, r.returncode, (r.stdout + r.stderr).strip()[-300:], flush=True)


def status(only):
    for account, model, revs, slug in _rows(only):
        r = _ops(account, "kernels", "status", f"{_user(account)}/{slug}")
        print(account, slug, (r.stdout + r.stderr).strip()[-200:], flush=True)


def pull(only):
    os.makedirs(RESULTS, exist_ok=True)
    for account, model, revs, slug in _rows(only):
        d = os.path.join(KDIR, slug, "output"); os.makedirs(d, exist_ok=True)
        r = _ops(account, "kernels", "output", f"{_user(account)}/{slug}", "-p", d)
        print(account, slug, r.returncode, (r.stdout + r.stderr).strip()[-200:], flush=True)
        for root, _, files in os.walk(d):
            for f in files:
                if f.startswith(model + "_step") and f.endswith(".json"):
                    open(os.path.join(RESULTS, f), "wb").write(open(os.path.join(root, f), "rb").read())
                if f.endswith(".log"):
                    open(os.path.join(RESULTS, f"{slug}_{_commit_of(slug)}.log"), "wb").write(open(os.path.join(root, f), "rb").read())


def main():
    if KAGGLE_MODEL:                                                         # the copy running on Kaggle
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PINS, check=True)
        print("CONFIG", json.dumps(dict(model=KAGGLE_MODEL, revisions=KAGGLE_REVISIONS, tasks=TASKS, commit=COMMIT, pins=PINS,
                                        batch=dict(generate_until=32, loglikelihood=LL_BATCH))), flush=True)
        return evaluate(KAGGLE_MODEL, KAGGLE_REVISIONS, "/kaggle/working/pythia", None, "cuda", 32)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--revisions", nargs="+", default=REVISIONS); ap.add_argument("--out")
    ap.add_argument("--limit", type=int); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", default=32)
    ap.add_argument("--push", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--pull", action="store_true")
    ap.add_argument("--only", nargs="+", help="kernel slugs of PLAN for --push, --status, --pull")
    ap.add_argument("--ll-batch", type=int, default=LL_BATCH)
    a = ap.parse_args()
    if a.push:
        return push(a.only)
    if a.status:
        return status(a.only)
    if a.pull:
        return pull(a.only)
    print("CONFIG", json.dumps(dict(model=a.model, revisions=a.revisions, tasks=TASKS, limit=a.limit, device=a.device)), flush=True)
    evaluate(a.model, a.revisions, a.out, a.limit, a.device, int(a.batch) if str(a.batch).isdigit() else a.batch, a.ll_batch)


if __name__ == "__main__":
    main()
