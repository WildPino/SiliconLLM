# Mechanism test of the attentions: run VOID, recipe fixed

2026-12-12. Protocol: [ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md). Run of 2026-12-11 on commit aaefd1a.

## 1. What the run says

- **VOID by rule:** the positive control (rope, RoPE in all 8 layers) does not execute aff. The chain stopped after
  rope (0.29 h); the hybrids did not start.

| Reading (rope, step 3,000) | aff | affperm |
|---|---|---|
| Exact on 2,048 test pairs | 0.000 | 0.000 |
| Per digit | 0.105 / 0.102 / 0.106 / 0.107 | 0.105 / 0.096 / 0.104 / 0.104 |
| Name of another rule | 0.000 | 0.000 |

- **Loss flat at 0.78 from step 100.** Loss per token from the final checkpoint (`diag_token_loss.txt`):
  - the answer digits sit at **2.303 = ln 10**: the model gives the digit frequencies and ignores rule and input;
  - the format part is known (0.000);
  - the permutation digits go down ln 4 → ln 3 → ln 2 → 0: in-context retrieval is something the model can do.

## 2. Why: no part of the computation lowers the loss by itself

- With a and b uniform, y = a·x + b (mod 10) is uniform given any subset of (a, x, b) that does not contain x and b
  together. Reading x_i, a_i or b_i alone does not reduce the loss: at least the interaction (x, b) is needed, and it
  is the structure of parities.
- **Literature** (read on 2026-12-12):
  - Barak et al. 2022 (arXiv 2207.08799): SGD learns k-sparse parities with a sudden jump after ~n^O(k) iterations,
    "progress invisible to the loss and to the error" (abstract); among the architectures tried there are Transformers
    (Sec. 1.1);
  - Abbe et al. 2023 (arXiv 2306.16921): simpler examples in the same distribution shorten the learning of parities
    (Thm. 1-2).
- **Why the phase 4 explicit probe was learned:** its operations have a single parameter for all the digits (for
  example y_i = x_i + c). aff has one per digit.

## 3. Diagnostic pilots (rope arm, not measurements: `diag_pilots.log`)

| Pilot | Training rows | Steps | Exact |
|---|---|---|---|
| copy | y = x | 750 | 1.000 from step 250 |
| add | y = x + b (a = 1) | 1,500 | 0.000, digits ~0.10: flat like aff |
| mix | 1/3 b = 0, 1/3 a = 1, 1/3 full rule | 3,000 | full aff 0.93 at step 1,250, **0.969 on 512 test pairs**, wrong name 0.000 |

- The sum alone also stays flat: y = x + b has the same structure. With b = 0, instead, y = a·x already depends on x
  alone (parity, 0 and 5 fixed). It is the low term from which the gradient starts, then a and b come.

## 4. Recommendation

**Relaunch the test with amendment 1:**
- every training row is, at random, one of the three parts of a new rule: b = 0, a = 1, or full;
- aff only, as in the pilot (with affperm the full rows would be half), for all the arms;
- test, threshold, arms, order, ceilings and decision rule stay those registered, and the test stays on the full rules
  never seen only. Text and answers of the reviewer in ATTN_MECH_PROTOCOL §9.
- The rope control should pass the gate: in the pilot it executes at step 1,250 of 3,000.
- Cost: as before, ~7.2 h for the D256 arms, +14 h if big1 is needed.

**What would refute it:**
- **rope does not execute in the registered run:** the pilot does not repeat with the seed and the stream of the run;
- **all the arms execute, a1 included:** with the mixture the task becomes easy even for a single attention, and the
  test does not separate the arms. The verdict would give 2 attentions (a2 executes) with the note "one would be enough
  at this scale", and it would not say where the calibration's drop comes from (only the last pair).

## 5. Files

- VOID run: `results/sparse_capacity/attn_mech/` (`rope/`, `mech.log`) and `attn_mech_verdict.txt`.
- Diagnosis:
  - `benchmarks/sparse_capacity/sc_attn_mech_diag.py`, with the outcome in `diag_token_loss.txt`;
  - `benchmarks/sparse_capacity/sc_attn_mech_pilot.py`, with the outcome in `diag_pilots.log`.
