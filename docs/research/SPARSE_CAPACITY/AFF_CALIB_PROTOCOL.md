# D-R at D256: the calibration of the explicit probe, the protocol

2026-12-10. Question **D-R** of the [plan](PLAN.md). It is the only check, at a fixed ceiling, before closing D-R at
core D256 ([`DR_PROC_BIG_RESULT.md`](DR_PROC_BIG_RESULT.md) §4, correction of 2026-12-10). It applies the rule of PLAN
§6: before every D-R probe, a short calibration of the explicit probe.

Code:
- `benchmarks/sparse_capacity/sc_aff.py` (families, selftest 10/10 with the BPE);
- `sc_aff_calib.py` (the run, selftest PASS);
- `sc_aff_verdict.py` (the rule).

**Status: REGISTERED** on 2026-12-10 (commit with `REGISTERED = True`), after two pilots (§2).

**Question.** Can the D256 core execute a family of functions unique by name when the procedure is written in the
call? If not, no probe of unique procedures can measure D-R on this core.

**Line on the thesis.** It is a mechanism test, with a mechanism-test budget (≤ 11 h). By itself it does not get closer
to the thesis: it decides whether D-R at D256 still deserves a run.

## 1. The two variants, at equal share

| Variant | Function | Functions | Bits |
|---|---|---|---|
| affperm | y[i] = a_i · x[π[i]] + b_i (mod 10) | 40^4 × 24 | ~25.9 |
| aff | y[i] = a_i · x[i] + b_i (mod 10) | 40^4 | ~21.3 |

- a_i in {1, 3, 7, 9}, b_i in 0-9, π a permutation of the 4 positions. Example row:
  `assert lin_3_2_7_0_1_5_9_9__perm_1_0_3_2("7 0 0 5") == "2 9 0 9"`.
- They are the operations that phase 4 already executes (sum, multiplication, permutation; explicit probe of e2k
  0.876), with one pair of coefficients per position.
- aff removes the position indirection, on which D256 dropped with σ∘π.
- **Why aff is enough for D-R:** for D-R what matters is functions unique by name and a total phone book information
  above the capacity of the small bank, not the bits per name. 32k names × 21.3 bits = ~0.70 Mbit, above K16384 (16k ×
  26.6 = ~0.44 Mbit), which discriminated (e2k 0.006, e32k 0.160).

## 2. The run

| Item | Value |
|---|---|
| Start | e2k s0 of phase 4, final checkpoint (step 29,296): weights and AdamW state |
| Steps | 5,500 of 16 × 512 tokens: 45 M tokens |
| Stream | affperm 25%, aff 25%, phase 4 explicit probe 12.5%, phase 4 stream 37.5% (code, K, P, explicit, with its shares). Exact shares: in every group of 8 rows, 2 + 2 + 1 + 3 |
| Rows per variant | ~11.3 M tokens each. Phase 4 had 9.6 M tokens of explicit probe and started from scratch |
| Learning rate | constant, 3e-4 (the final value of phase 4) |
| Test pairs | 2,048 per variant, (rule, input) never emitted by the stream (selftest); at every curve the first 256 |
| Curves | every 500 steps: the two variants and the phase 4 explicit probe (512 pairs) |
| Ceiling | **11 h** of wall clock. At the ceiling the run stops and does the final readings where it got to |

- **The ceiling compared to the 8 h proposed:** with two variants the share of each one halves, from 50% to 25%. 5,500
  steps at the phase 4 pace (6.27 s per step) are ~9.6 h. The ceiling of 11 h covers the curves and contention on the
  machine. With less than 25% per variant the phase 4 tokens of explicit probe would not be reached.
- **Two pilots before the registration** (200 steps; the phase 4 explicit probe on the 512 curve pairs, which at the end
  of phase 4 was worth 0.887):

  | Design | Step 50 | 100 | 150 | 200 |
  |---|---|---|---|---|
  | Rewarm to 1e-3 and cosine, replay 50% | 0.803 | 0.727 | 0.625 | 0.633 |
  | 3e-4 constant, replay 50% | 0.838 | 0.857 | 0.779 | 0.730 |
  | **3e-4 constant, phase 4 explicit probe at 12.5%** | 0.861 | 0.906 | 0.869 | 0.885 |

  - With the first two the control would have dropped below 0.7: the run would have been VOID for a known cause
    (rule 5).
  - The registered design is the third.
  - Rewarming the learning rate helps adapt to the new data but increases the loss of what the model knew, and replay
    reduces it (Ibrahim et al. 2024, arXiv 2403.08763). Here the loss was on the phase 4 explicit probe, and the cure
    was its replay.
  - The pilots do not read the two variants: at 200 steps both were at 0.

## 3. The rule (written beforehand)

- **Positive control:** the phase 4 explicit probe, at the end of the run, above 0.7. Otherwise the run is **VOID** (the
  instrument does not read) and decides nothing.
- **A variant passes** if it scores exact ≥ 0.5 on the 2,048 never-trained pairs.
- **The richest variant that passes is adopted:** affperm if it passes, otherwise aff.
- **If none passes, the shape of the curves counts** (amendment of 2026-12-11, registered and pushed with the run at
  step ~450 of 5,500, before any reading beyond step 0):
  - y¾ is the exact of the variant at the last curve within 3/4 of the steps done: step 4,000 if the run reaches 5,500.
    It is read on the first 256 test pairs. y_fine is the final exact on the 2,048 pairs. Δ = y_fine − y¾.
  - The margin is M = max(0.02; 3 · √(y¾(1 − y¾)/256 + y_fine(1 − y_fine)/2,048); 3 · s_e4):
    - the second term is the sampling error of the two readings;
    - s_e4 is the standard deviation of the phase 4 explicit probe at the curves from step 2,500 to 5,000 (6 readings
      of 512 pairs). It is the measured dispersion between readings of a skill that no longer grows: it includes the
      noise of the reading and that of training between one curve and the next.
  - **"Not yet"** if for at least one variant Δ ≥ M. D-R at D256 is not closed, and the cost of an extension is
    proposed to the user. The extension resumes from the run's checkpoint and has its own rule, written beforehand.
  - **"Does not know"** if for both variants Δ < M (flat curves). D-R at D256 is closed: no more probes on this core.
  - It is applied by `sc_aff_verdict.py`, which reads the curves from `train.jsonl`.
- **If one passes:** a D-R test is proposed to the user as a resume of the e2k and e32k checkpoints of phase 4, with
  large phone books of that variant and the rules of `DR_PROC_BIG`, with the hours. No run without the go-ahead.
- **Readings, not conditions:**
  - per token;
  - wrong name (the name of another rule, against the true answer: does it read the name?);
  - copy;
  - K;
  - validation BPB.

## 4. What it removes

| Element | Here | Why |
|---|---|---|
| Phone books with names | no | The only question is whether the core executes the written procedure. Memory is measured afterwards, if it passes |
| Second seed | no | A mechanism test. A threshold of 0.5 against a control near 0 does not depend on the seed |
| e32k | no | Execution belongs to the core, and the core is the same in the two arms |

**Reviewer** (rule 6): not required. Less than 10 h of GPU; the metric is the phase 4 explicit probe (exact on
never-trained pairs) on two new families.

**Prediction:** aff passes (the per-position operations are those of phase 4, without indirection). affperm is
uncertain: the position indirection is what made σ∘π drop, but here the permutation is written out in full as in the
`perm` operations of phase 4.
