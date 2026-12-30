# F6_PYTHIA: the suite on Pythia at the tokens of phase 6 (before the protocol)

2026-12-29. Addition 3 of [F6_ARRIVO](F6_ARRIVO.md): which tasks of the suite are above chance at the tokens of
phase 6, so that the protocol chooses the size knowing what it can measure. It is a reading for sizing. Nothing is
trained, and the 3060 is not used (F6_ARRIVO §2): three Kaggle kernels on T4, one per model and account.

**Result:** [F6_PYTHIA_RESULT](F6_PYTHIA_RESULT.md).

**Amended on 2026-12-30, before any score:** §5a changes the batch, the controls, the reading of §4 and the 410m's
revisions; §7 is the review.

**Line on the thesis.** No outcome brings the thesis closer by itself. It says whether predictions (b) and (c) can be
measured at the size that fits in 4 weeks, before those weeks are spent.

## 1. What runs

- **Models:** `EleutherAI/pythia-70m`, `-160m` and `-410m` (Biderman et al. 2023), the standard runs.
- **Revisions:** step0, 256, 512, 1,000, 2,000 and 3,000, at 2,097,152 tokens per step: 0, 0.54, 1.07, 2.10, 4.19 and
  6.29 G tokens.
- **Phase 6 with lever 2** ([F6_BANK_KERNEL](F6_BANK_KERNEL.md) §6):
  - 2.03 G tokens per arm at D384 and 1.24 G at D512;
  - the bankless arm at equal hours, 4.72 and 2.75 G.
- **Active parameters:** 29.4 M at D384 and 60.8 M at D512, with V = 2,048 (`f6_bank_time.json`). The script records
  each Pythia model's parameters, total and without the two embedding matrices.
- **Harness:**
  - lm-evaluation-harness 0.4.9 (transformers 4.57.6, datasets 3.6.0), fp32, batch 32;
  - the library's defaults for shots, prompts and splits, recorded per task in the output;
  - the twelve tasks of F6_ARRIVO §2.
- **Script:** `benchmarks/sparse_capacity/sc6_pythia.py`. The output goes to `results/sparse_capacity/pythia/`, one
  JSON per model and revision.

## 2. The score of each task, registered

| Tasks | Score |
|---|---|
| HellaSwag, ARC-E, ARC-C, PIQA, SciQ, OBQA | `acc_norm` |
| WinoGrande, LAMBADA (OpenAI), MMLU (the group) | `acc` |
| TriviaQA, NQ-open | `exact_match` (filter `remove_whitespace`) |
| GSM8K | `exact_match` (filter `strict-match`) |

The standard error is the library's.

## 3. Trivial controls (rule 3)

- **Untrained:** step0 of each model, on every task.
- **Multiple choice without the question:** the choice with the highest likelihood with an empty context, raw and
  divided by the choice's length (as `acc_norm`). It applies to HellaSwag, ARC-E, ARC-C, PIQA, SciQ, OBQA and MMLU.
  - WinoGrande has none: its choices are contexts. Its chance is 0.5.
  - For these tasks, chance is computed over the docs as the mean of 1 / number of choices.
- **TriviaQA and NQ-open:** the floor of F6_ARRIVO, the best constant answer. It is the gold answer most common over
  the docs, after lowercasing and removing punctuation, articles and extra spaces. Its exact match is the floor.
- **LAMBADA and GSM8K:** chance 0; step0 is the control.

## 4. The reading, written before the run

A separate script (`sc6_pythia_read.py`) applies the rule; it does not choose anything.

- **Above chance:** score − reference ≥ 4 standard errors of the score. The reference depends on the task:
  - chance for (c);
  - the floor for (b);
  - 0 for LAMBADA and GSM8K.
  This is the rule with which F6_ARRIVO §1 lets a task count.
- **Readings next to it, with no threshold:**
  - the same margin with the question-less control as the reference;
  - the share of the score above chance that this control takes;
  - the step0 score.
- **For each phase 6 core** (replaced by §5a):
  - two models: the Pythia models whose parameters without embeddings bracket its active parameters;
  - two revisions: those that bracket its tokens per arm, and also those of the bankless arm at equal hours;
  - each task of (b) and (c) is reported as above chance at all four points, at some of them, or at none.
- **The tokens:** our tokenizer is not Pythia's. Until the protocol fixes the vocabulary, the reading is at equal
  tokens. Then the protocol reads the same files again at equal bytes; the six revisions cover that range.

**Prediction:**
- MMLU and GSM8K are at chance at every revision (F6_ARRIVO §1).
- The risk is (b): TriviaQA and NQ-open may not clear the floor by 4 SE at ~2 G tokens for the two smaller models.

**What changes:**
- If no task of (b) is above the floor at the size, the protocol says before the run that (b) rests on the K phone
  books alone at that size.
- If no task of (c) is above chance, (c) cannot be measured at that size, as F6_ARRIVO §2 requires saying.
- The size that fits in 4 weeks does not change. The protocol may lower the size, which gives more tokens per arm, if
  that is what puts a task above chance.

## 5. Cost

Three kernels in parallel on Kaggle T4, one per account (410m on the first, 160m on the second, 70m on the third). The
estimate from the request counts is 1-3 h per kernel, against 30 h per account per week; the result page gives the
hours. §5a gives the cost after the first launch.

**Dry run (2026-12-29, CPU, 4 docs per task, pythia-70m step0 and step512):**
- both files were written, with the twelve tasks, the controls and the parameters (70,426,624 in total, 18,915,328
  without embeddings);
- the shots are the library's: 5 for GSM8K, 0 for the other tasks;
- `sc6_pythia_read.py` reads both files; its selftest passes 12/12.

## 5a. Amendment, 2026-12-30, before any score

**What happened.** The three kernels of `c1521f5` ran out of GPU memory on the first loglikelihood batch of step0.
lm_eval sorts those requests longest first, so it was the largest batch. Generation had ended: 37 min for the 70m,
65 min for the 160m, 2.5 h for the 410m. No file was written; the logs are `results/sparse_capacity/pythia/*_c1521f5.log`.

**Run:**
- Loglikelihood tasks and the controls go first, at batch 8. The generation tasks follow at batch 32, as they ran.
  - The batch changes only the padding: loglikelihood pads on the right under a causal mask.
  - On out of memory, a part runs again at half its batch, and the batch used is recorded.
- Step0's generation tasks run on their first 500 docs. An untrained model reaches the 256-token cap on every request,
  so step0 is the longest revision, and its score is only the untrained control.
- The 410m runs at step0, 256, 512 and 1,000, in two kernels; the 70m and 160m at all six revisions. A kernel stops
  before a revision that would cross 11 h.
- Each file keeps the per-doc 0/1 of every metric and the task configs (prompts, splits, shots).

**Controls added, from the docs (no GPU):**
- **Multiple choice, WinoGrande included:** the best constant position, the gold index most common over the docs.
- **TriviaQA, NQ-open, GSM8K:** the best constant answer, with the normalization of each task's own exact match. It
  replaces the normalization of §3. NQ-open drops articles, TriviaQA does not, and GSM8K keeps the number after `####`.
- **LAMBADA:** a word drawn at random from the passage (its expected accuracy), and the best constant word.

**Reading (it replaces the points of §4):**
- **Reference:** the highest of the task's floors (chance, constant position, constant answer, random passage word,
  0).
- **Prior only:** a task with a question-less control counts only if it is also 4 SE above that control, with the SE
  of the per-doc difference. Otherwise it is "prior only": above chance on what both arms share, so non-inferiority on
  it says nothing.
- **Per core:** the nearest point of the grid, in log-parameters and log-tokens.
  - The four corners that bracket it are a reading.
  - A missing file reads "missing", never "none".
  - A core outside the grid is flagged one-sided.
- **(b) is read at two points:**
  - a dense model of the active parameters, a pessimistic bound;
  - a dense model of the small bank's total parameters (200.5 M at D384, 325.0 M at D512), an optimistic bound, since
    a dense model uses all its parameters on every token.

| Reading | D384 | D512 |
|---|---|---|
| (b), active parameters (29.4 / 60.8 M) | 70m, step1000 | 160m, step512 |
| (b), small bank's total (200.5 / 325.0 M) | 410m, step1000 | 410m, step512 (one-sided) |
| (c), bankless at equal tokens (28.9 / 59.9 M) | 70m, step1000 | 160m, step512 |
| (c), bankless at equal hours (4.72 / 2.75 G) | 70m, step2000 | 160m, step1000 |

The parameters without embeddings, counted from the configs, are 18,915,328, 85,056,000 and 302,311,424.

**The stand-in has biases of both signs:**
- **Pessimistic:**
  - A Pythia step has 2,097,152 tokens and ours 8,192, so at ~2 G tokens Pythia has made ~1,000 updates and we make
    ~248,000.
  - Its learning rate is still in warmup, and not annealed: `"warmup": 0.01` of `"train-iters": 143000` in the
    configs, which is 1,430 steps (GPT-NeoX defines `warmup` as a share of the iterations).
- **Optimistic:** its 50k vocabulary puts more bytes in each token. The equal-bytes reading of §4 covers this.
- **Consequence:** a verdict near 4 SE does not size anything by itself. A task is flagged "warmup-sensitive" if it is
  not measurable at a nearest point within warmup but is measurable at step2000 of the same model. That flag alone
  does not justify lowering the size.

**Dry run (2026-12-30, CPU, 4 docs per task, pythia-70m step0 and step512):**
- both files were written, with the per-doc data of every task and filter, the 68 task configs and the new controls;
- `sc6_pythia_read.py` reads them, and the points without a file read "missing"; its selftest passes 22/22.

**Cost, again.** No revision generates longer than step0 did, so step0's times bound generation in every revision.
The loglikelihood part has not been timed yet; it is estimated from its token count at under 0.5 h per revision for
the 410m. The bounds per kernel:

| Kernel | Bound |
|---|---|
| 410m, step0-256 | ~4 h |
| 410m, step512-1000 | ~6 h |
| 160m | ~8 h |
| 70m | ~4.5 h |

That is ~22 h at most, ~27 h with the 4.6 h already spent. It is over 10 GPU hours, so §7 has the review of rule 6.

## 6. What it removes

| Element | Here | Why |
|---|---|---|
| BPB on our held-out text (F6_ARRIVO §2) | no | the English data and tokenizer are fixed by the protocol; the BPB is compared in phase 6 |
| Pythia deduped | no | F6_ARRIVO names the standard runs |
| Shots other than the library's | no | the protocol fixes the shots of phase 6; the check uses one setting, recorded |
| A question-less control for WinoGrande, LAMBADA, GSM8K | no | WinoGrande's choices are contexts; LAMBADA and GSM8K are not multiple choice; step0 covers all three |
| The 1B and larger Pythia models | no | their parameters without embeddings are far above our 29-61 M active |
| The 3060 | no | F6_ARRIVO §2: evaluation on Kaggle or on the CPU |
| The 410m at steps 2,000 and 3,000 (§5a) | no | they serve only the bankless arm at equal hours, which is dense and maps to the 70m and 160m; they run if the protocol considers a core whose points need them |
| Step0's generation on all docs (§5a) | 500 docs | step0 is the untrained control, near 0; on all docs it cost 4.2 of the 4.6 h of the first launch |

## 7. Review (rule 6), 2026-12-30

A fresh reviewer read the design, this page and the code before the relaunch. Its objections, most serious first,
and what was done:

1. **The size could not be chosen.** The registered bracket gave D384 and D512 the same four points and left the 410m
   in no bracket. → The nearest point per core (§5a); the corners are a reading.
2. **(b) at active parameters is a pessimistic bound** for a bank that holds 200-325 M parameters. → (b) is also read
   at the small bank's total parameters, where the 410m counts. Its revisions are cut to those points.
3. **Pythia's early checkpoints have biases of both signs.** → Stated in §5a, with the warmup-sensitive flag.
4. **Trivial strategies beat some references:** an imbalance of MMLU's gold letters, LAMBADA and GSM8K against 0, and
   the answer-only prior on (c). → The constant position, the constant answers and the random passage word are
   floors; the paired margin against the question-less control decides "prior only".
5. **No paired SE was possible,** because the per-doc data were not kept. → They are kept.
6. **Prompts and splits were said to be recorded, and were not.** → The task configs are kept.
7. **Hours were lost on step0's generation,** and generation ran before the part that failed. → Step0's generation
   runs on 500 docs, loglikelihood goes first, and each part is written as it ends.
8. **The reader wrote "none" for a missing point** and did not flag a one-sided bracket. → It writes "missing" and
   flags "one-sided".

**Checked and found fine:**
- The batch split cannot change a score beyond fp32 rounding.
- The merge keeps every task and the MMLU group.
- `acc_norm` divides by the choice's length in characters, as the control does.
- The floor of §3 stripped articles, which TriviaQA's metric keeps; it now uses the metric's own normalization.
