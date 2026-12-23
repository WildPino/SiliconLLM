# D-R at D256: the calibration of the explicit probe v2 (three-part stream), the result

2026-12-16. Question **D-R** of the [plan](PLAN.md). Protocol: [AFF_CALIB2_PROTOCOL.md](AFF_CALIB2_PROTOCOL.md)
(registered `64124d3`). Numbers: `results/sparse_capacity/aff_calib2/` (`result.json`, `train.jsonl`, `chain_logs/`), dry in
`aff_calib2_dry/`, verdict in `results/sparse_capacity/aff_calib2_verdict.txt`.

## 1. Verdict: EXECUTES, D-R at D256 closed for the stream, not for the core

| Reading | Value | Rule |
|---|---|---|
| Dry, 300 steps: phase 4 explicit probe | 0.869 | > 0.7: the chain continues |
| Steps, hours | 5,500 of 5,500, 9.56 h (11 h ceiling not reached) | - |
| Control: phase 4 explicit probe (2,048 pairs) | **0.956** | > 0.7: the instrument reads |
| aff, exact on 2,048 never-trained pairs | **0.566** | ≥ 0.5: executes |
| aff, exact on the 1,914 pairs whose rule the stream never emitted | 0.568 | reading |
| Wrong names (rule of another pair) | 0.000 | reading |
| Pairs with y = x | 0.0005 | reading |

- **Per digit:** 0.992 / 0.756 / 0.756 / 0.992; with the wrong name 0.114 / 0.108 / 0.104 / 0.104, that is chance.
  The exact matches are about the product of the four digits (0.56).
- The never-emitted rules are worth as much as the others: the core applies the written rule, it does not remember it.
- Compared with the first calibration: exact from 0.007 to 0.566. Digits 2-3 go from ~0.21 to 0.756, and the first digit
  is now right too.

## 2. The curve (256 pairs every 500 steps)

| Step | 500-2,500 | 3,000 | 3,500 | 4,000 | 4,500 | 5,000 | end (2,048) |
|---|---|---|---|---|---|---|---|
| aff, exact | 0.004-0.008 | 0.023 | 0.031 | 0.090 | 0.246 | 0.527 | 0.566 |
| phase 4 explicit probe | 0.865-0.938 | 0.918 | 0.941 | 0.943 | 0.957 | 0.951 | 0.956 |

- **The execution arrives late.** It is flat up to step 2,500 and rises mostly between 4,000 and 5,000. At the end it is
  still rising: the middle digits are not saturated.
- With 1,000 fewer steps the verdict would have been NOT YET. Every test that starts from phase 4 must count in full
  the time needed to learn the execution.

## 3. Side readings

- **The rest of phase 4 stays as in the first calibration** (replay at 37.5%):
  - K256 0.988, K2048 0.728 (before 0.754), K16384 0.0015;
  - validation BPB 0.9555 (before 0.9546), top-1 0.638.
- **The stream:** 572 k aff rows, one third per part (mul 190 k, add 191 k, full 191 k); 22.5 M aff tokens, ~7.5 M
  on the full rows.
- **Conduct:** the watcher waited for S3G and launched the chain on 15-12 at 17:15. The dry finished at 18:14,
  the run on 16-12 at 04:18. No pauses; GPU peak in the dry 11.0 GB.

## 4. What it says

- **On D-R.** The phase 4 D256 core executes a unique procedure, of ~21.3 bits, written in the call, on never-seen
  pairs. What it lacked was the easy parts of the stream, not the capacity. The closure of D-R at D256 becomes "closed
  for the stream, not for the core", as registered.
- **Scope:** a single rule in the name, without permutation of the positions, with lr 3e-4 and 45 M tokens from the e2k
  checkpoint. The PASSES changes three things together (the parts, aff from 25% to 50%, no affperm): the test that
  follows reproduces them.
- **For the thesis:** it is the condition that was missing. Without execution, a large procedure phone book does not
  measure the bank ([DR_PROC_BIG_RESULT](DR_PROC_BIG_RESULT.md) §3). Now a named phone book of this family can measure it.
- **For phase 6:** the signal the per-position calibration was looking for (the second position lighting up) is there:
  all four positions. The share of the easy parts goes into the recipe of every candidate core.

## 5. Recommendation (one): the cheap D-R test, in two stages

**The question** stays that of [DR_PROC_BIG_PROTOCOL](DR_PROC_BIG_PROTOCOL.md) §1: with a fixed core, does a larger
bank hold more named procedures and apply them to new inputs?

- **Stage 1, the v2 recipe on e32k.** The same run as today's from the final phase 4 e32k checkpoint: same
  stream, same seeds, 5,500 steps. For e2k it already exists: it is today's checkpoint. Rule: the explicit probe of e32k
  must reach ≥ 0.5 like that of e2k, otherwise the chain stops (the two arms would not be paired).
- **Stage 2, the named phone books,** from the two stage 1 checkpoints, same stream for the two arms, 5,500 steps:
  - explicit aff in three parts 25% (keeps the execution), named rows 25%, phase 4 explicit probe 12.5%, replay 37.5%;
  - the named functions are aff maps unique per name, y_i = a_i x_i + b_i (~21.3 bits), with a fixed pool of inputs
    per function and questions on new inputs, as in DR_PROC_BIG;
  - a small named positive (256 functions, ~100 exposures) and phone books of 1,024, 4,096 and 16,384 (~60, ~16, ~4
    exposures; the phase 4 K16384 had 14 and separated e2k 0.006 from e32k 0.160);
  - rules and controls of DR_PROC_BIG §2-4: oracle ceiling on the trained rows, deciding phone book chosen by
    e2k, measurability on the positive, gain of e32k over e2k of at least 0.05 and 4 standard errors.
- **Order and conduct rules:**
  1. e2k stage 2, ~10 h: if the named positive does not pass, or no phone book decides, it stops (not measurable);
  2. e32k stage 1, ~14 h (8.85 s per step in phase 4), with its rule;
  3. e32k stage 2, ~14 h;
  4. e2k stage 2 with seed 1, ~10 h, only if the gain passes the first two thresholds: it serves the third (2 |s0 − s1|).
- **Cost:** ~38 h of GPU, ~48 h with seed 1, against the ~195 h of DR_PROC_BIG. If the first step stops, ~10 h.
  RAM: e32k holds ~32 GB resident, the machine has 80. Before the launch: the stage 2 code (phone books, ceiling,
  readings), the dry and the reviewer (more than 10 h).
- **What it removes:** the permutation of the positions (the core has not shown that it executes it, and it is the error
  of DR_PROC_BIG); e8k (the monotonicity condition cannot be read); a second seed of stage 1.
- **Prediction:** uncertain. The named positive should pass: in phase 4 the names of the 361 shared rules
  reached 1.000. Whether e32k beats e2k on ~21-bit procedures is the question.
- **What a FAIL decides** (rule 5): if e2k does not measure, D-R at D256 is closed even with the execution and goes to
  phase 6 with this family; if e32k does not beat e2k, D-R at D256 is "no signal with a measurable probe", the first
  outcome of D-R that does not depend on the core.
- **What would refute the recommendation:** if in the stage 2 dry the explicit aff of e2k drops below 0.5, half
  the share is not enough to keep the execution next to the names, and the stream must be redone before spending the 38 h.
