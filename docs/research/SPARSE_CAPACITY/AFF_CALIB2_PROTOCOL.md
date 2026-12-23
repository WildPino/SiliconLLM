# D-R at D256: the calibration of the explicit probe v2 (three-part stream), the protocol

2026-12-14. Question **D-R** of the [plan](PLAN.md). It is the experiment that is missing before closing D-R at the
D256 core.

- The AFF calibration ([AFF_CALIB_RESULT](AFF_CALIB_RESULT.md)) ended DOES NOT KNOW; D-R at D256 was closed.
- The mechanism test ([ATTN_MECH_RESULT](ATTN_MECH_RESULT.md)) found why aff is not learned from full rules alone:
  y = a·x + b is uniform given every subset without x and b together (parity structure). With rows in three
  parts (b = 0, a = 1, full) the rope control passed at 1.000 ([ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)).
- The same diagnosis holds for the AFF calibration: the drop at D256 may come from the stream and not from the core.
  The mechanism test did not separate it, because the hybrids from scratch did not learn even to copy (registered
  INCOMPLETE). The phase 4 core is healthy: residual below ~150 at every layer.

Code:
- `benchmarks/sparse_capacity/sc_aff_calib2.py`: the run, selftest PASS (10/10 families + 10/10 runs);
- `sc_aff_verdict2.py`: the rule, selftest 9/9.

**Status: REGISTERED** on 2026-12-14 (commit with `REGISTERED = True`), after the reviewer (§4). It is launched once
S3G frees the GPU: 300-step dry run, run, verdict.

**Question.** With the easy parts in the stream, does the phase 4 D256 core execute aff, written out in full in the
call?

**Line on the thesis.** It is a mechanism test, with the budget of the first calibration (≤ 11 h). It decides whether
D-R at D256 is closed because of the core or because of the stream.

## 1. What changes with respect to the AFF calibration

| Item | AFF calibration | v2 |
|---|---|---|
| aff rows | full rules only | per row, at random: b = 0 (y = a·x), a = 1 (y = x + b), full |
| Families | affperm 25%, aff 25% | aff 50% (the two affperm rows out of 8 go to aff) |
| aff tokens | 11.3 M, all full | 22.5 M, ~7.5 M full |
| Readings | exact, token, wrong name, copy, K, BPB | the same, plus the exact per digit (also with the wrong name) |

- **The rest is the same:**
  - start from e2k s0 of phase 4 (step 29,296, weights and AdamW);
  - 5,500 steps of 16 × 512 tokens (45 M);
  - explicit probe of phase 4 at 12.5% and stream of phase 4 at 37.5% as replay, in exact shares per group of 8 rows;
  - constant learning rate at 3e-4;
  - the same 2,048 aff test pairs (full rule, input), never emitted by the stream, excluded also after the
    transformation into a part;
  - curves every 500 steps on the first 256 pairs and on the explicit probe of phase 4 (512 pairs).
- **Ceiling: 11 h** of wall clock (the first calibration did 5,500 steps in 9.92 h). At the ceiling the run stops and
  does the final readings where it got to.
- **Why only aff:**
  - with affperm the full aff rows would be half, ~3.75 M tokens: it is the blocking objection of the reviewer of the
    mechanism test;
  - the drop to understand is that of aff. In the first calibration aff and affperm were equal (0.007); the last digit
    was always right, the others ~0.21.

## 2. The rule (written before)

- **Positive control:** the explicit probe of phase 4, at the end of the run, above 0.7. Otherwise **VOID**: the
  instrument does not read and the run decides nothing.
- **Executes** if aff scores exact ≥ 0.5 on the 2,048 never-trained pairs (exact = every token of the answer, as in
  the first calibration).
- **Before the run, a 300-step dry run** (not a measurement): if the phase 4 explicit probe on its 512 pairs does not
  stay above 0.7, the chain stops before the run.
- **If it does not pass, the shape of the curve counts**, with the rule of the first calibration (amendment of
  2026-12-11):
  - y¾ = exact at the last curve within 3/4 of the steps done (step 4,000), on the first 256 pairs; y_fine = final
    exact on the 2,048; Δ = y_fine − y¾;
  - margin M = max(0.02; 3 · √(y¾(1 − y¾)/256 + y_fine(1 − y_fine)/2,048); 3 · s_e4), with s_e4 the standard deviation
    of the phase 4 explicit probe at the curves from step 2,500 to 5,000;
  - **in addition (v2):** the mean of digits 1-3, with the same y¾, y_fine and the same margin (standard error per
    item, 256 and 2,048). The exact is roughly the product of the digits: digits 1-3 going from 0.21 to 0.33 move it
    by ~0.027, below the margin of the first calibration;
  - **"Not yet"** if the exact or the mean of digits 1-3 rises by at least its margin; **"Does not know"** if neither
    of the two rises.
- **Outcomes for D-R** (printed by `sc_aff_verdict2.py`):
  - **executes:** the closing of D-R at D256 becomes "closed because of the stream, not because of the core". A cheap
    D-R test from the e2k and e32k checkpoints of phase 4 is proposed to the user, with the easy parts in the stream,
    with the hours. No run without the go-ahead;
  - **does not know:** D-R at D256 stays closed, even with the three-part stream; D-R goes to phase 6;
  - **not yet:** D-R at D256 is not decided; the cost of an extension is proposed, with its own rule written
    beforehand;
  - **VOID:** decides nothing.
- **Readings, not conditions:**
  - exact per digit, also with the wrong name;
  - exact on the test pairs whose rule the stream never emitted (with another input this happens to ~7% of the
    rules);
  - token, wrong name, K, validation BPB; the share of test pairs with y = x (not a reading of the model).
- **Scope of a DOES NOT PASS:** constant lr 3e-4, 45 M tokens, resume from e2k. **Scope of a PASSES:** three things
  change together (the parts, aff from 25% to 50%, no affperm); the D-R test that follows reproduces all three, or
  says why not.

## 3. What it removes

| Element | Here | Why |
|---|---|---|
| affperm | no | It would halve the full aff rows (§1). If aff executes, the indirection is tested in the D-R test that follows |
| Second seed | no | Mechanism test; a threshold of 0.5 against the 0.007 of the first calibration does not depend on the seed |
| e32k | no | Execution belongs to the core, the same in the two arms |
| Pilot on the digits | no | In its place the 300-step dry run on the control (§2). The digits 1-3 rule reads the progress at the end of the run |
| Rows in parts in the test | no | The test stays on full rules only, as in the first calibration |

**Prediction: uncertain.**
- **For:** in the first calibration the last digit was already at 1.000 and the others ~0.21, above chance. With
  b = 0 the gradient has a low term to start from, as in the rope pilot (0.969).
- **Against:** the arm of the mechanism test closest to the attention of the core (attn: no position encoding, same
  three-part stream) did 0.007, ~0.27 per digit. Only the arm with RoPE executed.
- **What a DOES NOT KNOW decides** (rule 5): D-R at D256 stays closed even with the corrected stream, and D-R goes to
  phase 6. At the choice of the phase 6 core it is proposed to read aff, with the three-part stream, on every core of
  the text comparison, and to test attention with position encoding.

## 4. Reviewer (fresh sub-agent, 2026-12-14)

| # | Objection | Answer |
|---|---|---|
| 1 | **Blocking.** The curve rule can close while the core is learning: the exact is roughly the product of the digits (0.21³ ≈ 0.009 against 0.007 read), and digits 1-3 going from 0.21 to 0.33 move it by ~0.027 < M = 0.033 | Accepted: "not yet" also if the mean of digits 1-3 rises by its margin (§2), with two cases in the selftest |
| 2 | **Blocking** (rule 5). The "passes" prediction comes from the rope pilot; the attn arm (no position, like the attention of the core) did 0.007; DOES NOT PASS leaves everything as it is | Accepted: uncertain prediction, and a DOES NOT KNOW now brings a proposal for phase 6 (§3). The 1.8 h pilot was not taken: the digits rule reads the same progress at the end of the run |
| 3 | Three changes together (parts, aff share, no affperm); DOES NOT PASS holds only for lr 3e-4 and 45 M tokens | Accepted: scopes in §2 |
| 4 | The exposure (~7.5 M full tokens) is not a flaw: rope used ~3.4 M; removing affperm is consistent with the first calibration | No change |
| 5 | The exclusion is per pair, not per rule (~7% of the test rules appear with another input); `ctl_copy` is a share of the test, not a control | Accepted: reading of the exact on the rules never emitted; `ctl_copy` renamed `base_y_eq_x` |
| 6 | The control has no pilot; the test contexts have only full rules | Accepted: 300-step dry run with threshold 0.7 on the control before the run (§2) |
| 7 | Code: shares, parts, exclusion, restore, DIGIT_POS, exact, thresholds, paths and REGISTERED correct | No change |
