# RT: the trained R probes, second calibration on m1

2026-11-28. Rule registered before the run: [`RT_PROC_PROTOCOL.md`](RT_PROC_PROTOCOL.md) §5 (commit `0bc4eb1`).
- Run: `results/sparse_capacity/rt2_m1_s0/` and `rt2_m1_s1/`, on commit `a58aa5b` (probe code equal to
  `0bc4eb1`; in between only the kernel timings). CONFIG verified: pushed, no modified file, stage 0.
- The first calibration is in [`RT_PROC_CALIB_RESULT.md`](RT_PROC_CALIB_RESULT.md).

**Outcome: the explicit phone book DOES NOT PASS in m1. By the registered rule D-R closes as "not measurable at core
D256".** No m64, no other arms. The recommendation for phase 4 is in §4.

## 1. Numbers (m1, end of the 15 M-token continued training; s0 / s1)

**Explicit phone book** (planted positive, 2,048 pairs never trained). The rule required, in both seeds, a
margin of at least 0.10 and of at least 4 standard errors over the strongest control.

| | s0 | s1 |
|---|---|---|
| exact | 0.063 | 0.038 |
| strongest control: most frequent rule of the test | 0.043 | 0.043 |
| name of another rule in the call | 0.022 | 0.020 |
| copy of the input | 0.014 | 0.014 |
| margin (standard errors) | +0.020 (4.3) | −0.005 (−1.2) |
| correct tokens | 0.754 | 0.746 |
| curve (every ~2 M tokens, from step 0) | 0 → 0.004 → 0.004 → 0.010 → 0.027 → 0.031 → 0.023 → 0.031 → 0.059 | 0 → 0 → 0.004 → 0.012 → 0.014 → 0.037 → 0.027 → 0.027 → 0.041 |

**Named phone books** (reading: nothing is asked of m1). Exact, s0 / s1.

| N | exposures per function | exact | most frequent rule | never-seen functions |
|---|---|---|---|---|
| 64 | 323 | 0.109 / 0.055 | 0.090 | 0.029 / 0.032 |
| 512 | 40 | 0.039 / 0.031 | 0.047 | |
| 4,096 | 5 | 0.031 / 0.029 | 0.040 | |

- **The rest holds:** K256 0.996 / 0.988; K2048 0.094 / 0.071. Val BPB 1.033 / 1.036, top-1 0.614 / 0.612: the
  same as in the first calibration.
- **T (reading):** with 4% of the stream instead of 10%, s0 still learns one hop (m2 d1 0.78); s1 less (0.48). From
  d = 2 up, both are at chance.

## 2. What it says

- **With separated digits the core begins to execute, but too little.**
  - In s0 the explicit probe rises to 0.063 and beats the control by 4.3 standard errors; it reads the name a little
    (0.063 against 0.022 with the wrong name).
  - In s1 it stays below the most frequent rule.
  - The required margin was 0.10: s0 makes a fifth of it. In 15 M tokens the D256 core does not reliably execute
    rules of 1-2 operations written out in full.
- **Without execution, named P cannot measure D-R.** A good score requires both the memory (which rule) and the
  execution. A larger bank could improve the memory alone, but an outcome of named P would not separate the
  two.
- **The curves are still rising at the end,** both the explicit probe and named P64 (0 → 0.09 / 0.05). The limit is
  one of tokens more than of form. With many more tokens the same probe could pass; in this continued training, no.
- **Named P64 above the never-seen functions** (0.109 / 0.055 against 0.03): the model binds something to the name. But
  it sits at the level of the name-blind control (0.09), which in the 64 phone book is high because one rule covers
  7.8% of the functions.

## 3. Conduct

- Two runs, no resume, no non-finite value; 2.49 h and 2.25 h.
- Measured shares of the stream: 1,174 / 1,165 explicit sequences out of 29,296 (4.0%), 3,478 / 3,430 named (11.8%).
- The rule was applied as it was written in §5 of the protocol, on the score at the end of the continued training.

## 4. Recommendation for phase 4

**Phase 4 goes ahead for D-M, with the lever "the bank travels ternary" and a target of 20 GB. In its stream
remain, as readings, K, the explicit phone book and named P of 64 and 512, with separated digits.** Phase 4 sees many
more tokens, and the curves were still rising. The reading costs only a share of the stream and a few minutes of
evaluation per curve.

- The fused AdamW + ternary kernel costs 1.31 ns per bank parameter (`a58aa5b`), against 3.34 with torch.
- The phase 4 protocol puts this reading in "What it removes from the design": D-R is not a question of phase 4,
  which has no gate on D-R.
- **D-R reopens only if,** in the phase 4 run, the explicit phone book beats the rule registered here (margin of
  at least 0.10 and at least 4 standard errors). Only then is named P a measurement and different banks are compared.

**What would refute it:**
- if the curves of the explicit probe flatten below the margin in the phase 4 run, execution is out of reach at
  core D256 and the P reading must be removed;
- if the explicit probe passes but named P stays at the control, the memory of procedures is not there at this scale.
