# RT: the new R probe, variable tracking without training, the calibration on m1

2026-11-27. Before phase 4 of the [plan](PLAN.md), question **D-R**. Code `benchmarks/sparse_capacity/sc_trace.py`;
numbers in `results/sparse_capacity/rt_tune_20261127_101157.json` and `rt_tune_planted_m1s0.txt`.

**Rule of this test** (given by the user): the probe is calibrated and registered looking **only at m1 s0 and s1**. The
other eight checkpoints of phase 2 were not loaded (the `--tune` mode does not open them). If m1 is not measurable, a
probe to be trained is proposed.

**Outcome: m1 NOT MEASURABLE.** m1 does not bind even one variable: in all 56 combinations of cell and format it sits
at chance. The proposal of a trained probe follows (§3).

## 1. The probe

- **The program:** m chains of assignments, each d deep (`q = 7`, then `k = q`, ...), shuffled at random while keeping
  the order inside the chain. The question is about the last variable of a chain. The format comes from Wu, Geiger,
  Milliere (arXiv 2505.20896): `var = const | var = var` with distractor chains. The reading of RULER (arXiv 2404.06654)
  is the same, in chain form.
- **Against the known shortcuts.** Wu et al. find that during training the model goes through a position heuristic: it
  takes the literal of the first line, in over 90% of those cases. Here all chains have the same depth, so by symmetry
  the first, the last or any literal is the answer with probability 1/m. The selftest checks it on 6,000 programs:
  deviation below 0.02.
- **Cells:** m ∈ {2, 3, 4} for d ∈ {1, 2, 3, 4}, plus two cells with a trap. In the trap the root is reassigned after
  use, and whoever resolves the names with the final value is always wrong.
- **Formats:** `assert k == ` and doctest (`>>> k`).
- **Context:** 512 tokens before the question, taken from real code of the val or from solved programs of the same
  cell (examples in the context).
- **Answer:** a literal chosen among the 29 that the BPE writes with a single token (2-20, 24, 25, 30, 32, 50, 60, 64,
  99, 100, 200).
  - **Metric:** the greedy top-1 over the whole vocabulary.
  - **Reading:** the choice among the literals of the program (multiple choice), where chance is 1/m.
- **Model-free controls:** first literal, last literal, nearest literal before the asked line, one hop by name, chance,
  resolution with the final value (only in the trap).
- **Quantity:** 400 programs per cell, 14 cells, 2 formats, 2 contexts, 2 seeds.

## 2. What m1 says

| Format, context | top-1, max over 14 cells (s0 / s1) | multiple choice minus 1/m, mean (s0 / s1) | max |
|---|---|---|---|
| assert, code | 0.020 / 0.107 | +0.024 / +0.011 | +0.093 |
| assert, examples | 0.035 / 0.045 | +0.006 / +0.005 | +0.047 |
| doctest, code | 0.000 / 0.000 | +0.002 / 0.000 | +0.047 |
| doctest, examples | 0.007 / 0.010 | +0.016 / −0.009 | +0.069 |

- **Even the easiest cell is at chance:** m2 d1, that is a single line `x = 17` before the question. The multiple
  choice gives 0.59 / 0.56 against chance 0.55. The max +0.093 comes from 56 comparisons with 400 programs each
  (error 0.025): it is selection, not signal.
- **The instrument works** (`rt_tune_planted_m1s0.txt`):
  - with the line repeated three times (`assert q == 17`), m1 answers 17 with probability 0.63;
  - on the trained format of phase 2 it reads the graph (`[`, then `1,` at 0.98);
  - the token of the answer in the context is the same as the isolated one (checked from 2 to 39).
- **So m1 lacks the capacity; it is not a format problem.** The model copies a repeated line, but it does not bind a
  name to a value. This is consistent with the scale: 11 M active parameters and 60 M tokens. Wu et al. reach 99% by
  training only on these programs.

## 3. Proposal: the same probe, trained

**One recommendation:** resume the training of the final checkpoints of phase 2 with the programs of this probe in the
stream, and measure D-R on that. It starts with a calibration on m1 s0 and s1 only.

- **Stream:**
  - 76% code, taken at new positions of the same package;
  - 4% K phone book, to read knowledge separately;
  - 20% programs;
  - the R graph of phase 2 is dropped.

  The training programs are always new and do not touch the test ones (same keys excluded, as in R). Training and
  evaluation use the `assert` format.
- **Recipe:** 15 M tokens (a quarter of phase 2), constant lr at the phase 2 floor (3e-4) after 100 warmup steps. It
  restarts from the AdamW state saved in `last.pt`. Same tokens and same batches for every arm.
- **Calibration (first, only m1 s0 and s1, ~3.5 h of 3060):**
  - the primary cells are fixed among m ∈ {2..6} and d ∈ {1..8}: the hardest ones that pass the rule below;
  - **measurable** = in both seeds, top-1 above the strongest trivial control by at least 0.10 and by at least 4
    standard errors, top-1 at most 0.85 (there is room to rise), and the gap between the seeds at most half of that
    margin;
  - the between-seed variance measured there sets the threshold for the other arms. It is registered and pushed, then
    the other eight (~26 h);
  - if m1 does not pass even when trained, the work stops and is written up.
- **Outcomes for D-R** (to be registered with the calibration): RISES if m64 − m1 ≥ 2 σ of the difference (mean of the
  seeds, same programs); PIATTA (flat) if below 1 σ; readings: K beside it, the two dense ones, the out-of-distribution
  cells (d and m beyond training: procedure against fragments).
- **Prediction:** PIATTA. The phase 0 literature says that reasoning follows the active parameters.
  - **The decision that changes:** with PIATTA, D-R at this scale says "knowledge only". Phase 4 brings no arms for
    D-R and deals only with the method (D-M). With RISES, phase 4 brings them.
- **Total cost:** about 30 h of GPU. It spends more than 10 h and there is a new primary metric, so the independent
  reviewer is needed before the push.
- **Line on the thesis.** It is a test on an algorithmic task at the scale of the cell (11-28 M active). A RISES would
  be the first sign that micro-experts help to learn a procedure, not only to remember. It says nothing about the scale
  of the 100B.

**What would refute it:** if trained m1 stays at chance even in the cells with d = 1. In that case the task is out of
reach at this scale, and a larger core is needed before any R probe.
