# F6_PYTHIA: the suite on Pythia at the tokens of phase 6 (before the protocol)

2026-12-29. Addition 3 of [F6_ARRIVO](F6_ARRIVO.md): which tasks of the suite are above chance at the tokens of
phase 6, so that the protocol chooses the size knowing what it can measure. It is a reading for sizing. Nothing is
trained, and the 3060 is not used (F6_ARRIVO §2): three Kaggle kernels on T4, one per model and account.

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
- **For each phase 6 core:**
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
hours.

**Dry run (2026-12-29, CPU, 4 docs per task, pythia-70m step0 and step512):**
- both files were written, with the twelve tasks, the controls and the parameters (70,426,624 in total, 18,915,328
  without embeddings);
- the shots are the library's: 5 for GSM8K, 0 for the other tasks;
- `sc6_pythia_read.py` reads both files; its selftest passes 12/12.

## 6. What it removes

| Element | Here | Why |
|---|---|---|
| BPB on our held-out text (F6_ARRIVO §2) | no | the English data and tokenizer are fixed by the protocol; the BPB is compared in phase 6 |
| Pythia deduped | no | F6_ARRIVO names the standard runs |
| Shots other than the library's | no | the protocol fixes the shots of phase 6; the check uses one setting, recorded |
| A question-less control for WinoGrande, LAMBADA, GSM8K | no | WinoGrande's choices are contexts; LAMBADA and GSM8K are not multiple choice; step0 covers all three |
| The 1B and larger Pythia models | no | their parameters without embeddings are far above our 29-61 M active |
| The 3060 | no | F6_ARRIVO §2: evaluation on Kaggle or on the CPU |
