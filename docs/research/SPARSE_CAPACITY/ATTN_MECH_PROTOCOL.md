# Mechanism test: how many attentions the core needs to execute the explicit probe

2026-12-11. **Status:** run VOID (rope does not execute, [ATTN_MECH_RESULT](ATTN_MECH_RESULT.md)); **amendment 1
REGISTERED** (§9, 2026-12-12, with the go-ahead); amendment 1 **INCOMPLETE** (2026-12-14,
[ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)): it does not separate one or two attentions, and it does not change the
core. Phase 6, before the
protocol; question D-R (can the core execute a written procedure with functions unique by name?). Code:
`benchmarks/sparse_capacity/sc_attn_mech.py`, verdict `sc_attn_mech_verdict.py`.

**Mechanism test** (rule 4): it does not measure D-R. It decides the architecture of the phase 6 core (how many
attentions and where) before choosing its size.

## 1. Where it comes from

- **The diagnosis of [AFF_CALIB_RESULT](AFF_CALIB_RESULT.md):** the phase 4 core always gets the last digit of the
  answer right (1.00, even with the permutation) and the others at ~0.21. It retrieves only the last pair (a, b) of the
  call.
- **Hypothesis:** it is the profile of in-context associative recall, weak without attention. The core has a single
  attention (SWA, window 128, layer 5 of 8, without position encoding).
- **Tokenization verified:** in the name `lin_a_b_...` every digit and every `_` is a token, as in the answers.
- **Literature read before the push** (2026-12-11):
  - **Zoology** (Arora et al. 2023, arXiv 2312.04927):
    - with two layers, gated convolutions solve MQAR only with dimension ≥ sequence length; attention solves it at
      dimension 64 (Sec. 4.3, Claim 1, Fig. 2);
    - 82% of the gap on the Pile comes from recall (abstract);
    - hybrids with 3 attentions beat the Transformer at 360 M (Sec. 5).
  - **Induction heads** (Olsson et al. 2022, arXiv 2209.11895; Elhage et al. 2021):
    - two heads in different layers, the first copies the previous token;
    - "they do not appear in 1-layer models";
    - they form in a sudden jump during training.
  - **H3** (Fu et al. 2022, arXiv 2212.14052):
    - shift SSM + diagonal SSM + product solve induction and recall at 2 layers (Tab. 2: 100.0 and 99.8);
    - the hybrid keeps 2 attentions, "in the second layer and at the middle (2 + N/2)" (Sec. 3.3).
  - **RoPE** (Su et al. 2021, arXiv 2104.09864): pairwise rotations of q and k by angle mθ_i, θ_i =
    10000^(−2(i−1)/d), with the product depending only on m − n (eq. 14-16).
  - **WSD** (Hu et al. 2024, arXiv 2404.06395):
    - warm-up, constant learning rate, then decay (Sec. 4.2);
    - "a decay of 10% of the tokens is enough, 2.5% is not enough" (Sec. 4.3);
    - from the checkpoint before the decay one can continue at a high learning rate (Sec. 4.3).
- **Differences from our case:**
  1. **The SSMs of the core have a causal convolution of width 4**, that is the shift of H3: they can give the only
     attention the previous token. This goes against the hypothesis: for H3 a single attention can be enough.
  2. **The key is the ordinal position, not the content:** digit i wants pair i of the name. Attention without position
     encoding does not see positions beyond the first window, so the ordinal must reach it from the SSMs.
  - The Zoology bound does not bind here: call of 40-51 tokens, D 256.

## 2. Arms

From scratch, seed 0, the same batches in all the arms. In place of the bank there is a dense ternary MLP with hidden 4D
(the active hidden of the bank): the question is about the mixer. The rest is the phase 4 core (SSM Mamba-1 N 96,
dt_rank 16, x_proj rank 26, SWA window 128, phase 2 quantization).

| Arm | Core | Attentions (layer, from 0) | Parameters | Role |
|---|---|---|---|---|
| rope | D256 L8 | all, with RoPE | 9.4 M | **positive control and gate:** if it fails, the run is VOID |
| attn | D256 L8 | all, without position encoding | 9.4 M | reading: is attention alone enough? |
| a2 | D256 L8 | 1 and 5 | 10.7 M | the H3 position |
| a1 | D256 L8 | 5 | 10.9 M | the phase 4 core |
| a4 | D256 L8 | 1, 3, 5, 7 | 10.3 M | more than 2 attentions, in the same run |
| big1 | D512 L12 | 7 | 59.9 M | **only if no D256 hybrid executes:** larger with a single attention |

## 3. Data and training

| Item | Value |
|---|---|
| Stream | explicit rows only, aff and affperm at 50%. **No test rule appears in training, with any input** (selftest: 0 out of 20,000 rows; the calibration stream shows 11 of them) |
| Sequences | 512 tokens, like phase 4: beyond position 128 the attention sees a full window and the causal mask no longer gives it the position |
| Step | 16 sequences, 8,192 tokens. Micro-batch 16; big1 4, with accumulation |
| Steps, tokens | 3,000 steps, 24.6 M tokens per arm (~12.3 M per family) |
| Learning rate | WSD: warm-up of 200 steps to 3e-3, constant up to step 2,700, linear down to 0.1x in the last 300 (10%). AdamW (0.9; 0.95), wd 0.1, clip 1 |
| big1 | first a pilot of 300 steps at 3e-3 and at 1.5e-3: the lowest mean loss over the last 50 steps wins |
| Measured times (PC in use) | per step: rope 0.29 s, attn 0.27, a2 2.43, a1 2.80, a4 1.71, big1 13.4 |
| Expected hours | D256 ~7.2 h with the readings. If big1 is needed, +14 h (pilot 2.2 h and run 12.2 h) |
| Ceiling | per arm, ~1.5 times the expected: rope 0.6 h, attn 0.6, a2 3.5, a1 4, a4 2.5, big1 18. At the ceiling the arm stops and reads where it is |
| Order | rope, attn, a2, a1, a4, then big1 if the rule asks for it. If rope does not execute, the chain stops |

## 4. The rule (written beforehand)

- **Readings:**
  - exact (all the answer tokens right, greedy) on 2,048 test pairs per family, at the end of the arm;
  - the call is at the end of a 512-token row, preceded by rows of both families;
  - curves every 250 steps and at step 2,700, on 256 pairs;
  - beside them, the exact per digit (4 positions) and the control with the name of another rule.
- **An arm executes a family** if it scores exact ≥ 0.5.
- **"Not yet":** below 0.5, but over the last 700 steps of the stable phase (curve at 2,700 against curve at 2,000)
  the exact rises, or the mean of digits 1-3 does. The digits read a progress that the exact, which is a product, does
  not show yet.
  - Margin: max(0.03; 3 standard errors), with 256 readings for the exact and 768 for the digits.
  - A "not yet" arm suspends the row in which it decides. An extension from the step 2,700 checkpoint is proposed, at
    constant learning rate, with its cost.
- **Decision** (on aff; affperm is read and reported):

  | Outcome | Phase 6 core |
  |---|---|
  | rope does not execute | **VOID:** recipe or budget do not learn the task; the recipe is fixed, no return to today's core |
  | a2 executes | **2 attentions**, H3 position, even if a1 executes: an attention on a 128 window costs 128 · D of cache per layer in the engine, and the literature on hybrids uses 2-3 of them. If a1 executes, the result says so: "one would be enough at this scale" |
  | a1 executes, a2 does not | 1 attention |
  | a4 executes, a1 and a2 do not | 4 attentions (1, 3, 5, 7) |
  | no D256 hybrid, big1 executes | 1 attention, but the size is needed (D512) |
  | none, rope yes | NONE: a result with one recommendation (rule 7) |

- **What is not deduced from a1:** if a1 executes from scratch, the calibration's drop is not attributed to the resume.
  Learning rate, data and MLP change too.

## 5. What it removes from the design

| Element | Here | Why |
|---|---|---|
| Expert bank | no, dense MLP with the same active hidden | The question is about the mixer |
| Natural text and rest of the stream | no | The easiest case. If it passes here, the phase 6 calibration repeats it in the real stream |
| Second seed | no | Mechanism test. A phase jump can depend on the seed: "not yet" covers it in part |
| big1 at the same depth | no, L12 | It is the draft's candidate. If big1 decides, the cell does not separate width and depth, and the result says so |
| big1 always | no, only if no D256 hybrid executes | If a2 executes, phase 6 takes 2 attentions anyway. big1 would cost 14 h to separate "more attention" from "larger" without changing the decision |
| Position encoding in the core | no (only in the control) | The core does not have it. The control uses it to be a known positive |

## 6. What it says for the thesis

- No outcome measures D-R or gets closer to the thesis scale: it decides how the core that will measure it is built.
- The cost of one more attention is read in the engine, not in the trainer: a window of 128 tokens means 128 · D values
  of K and V per layer in decoding, against the fixed state of the SSMs.

## 7. Prediction

- **rope executes aff.** The fixed-offset lookup is the easy case of position encoding.
- **Among the hybrids, a4 is the most likely, then a2, then a1.** The shift of the SSMs (H3) can be enough for the only
  attention, but the calibration dropped.
- **attn without position encoding can fail at 512:** beyond the window it does not have the ordinal.
- None of these is against the goal (rule 5): every outcome picks a core.

## 8. Reviewer (2026-12-11) and answers

| # | Objection | Answer |
|---|---|---|
| 1 | **Blocking.** At 128 tokens the window covers the whole sequence: an attention without position encoding derives the absolute position from the causal mask, which at 512 is not there | Accepted: 512-token sequences and call at the end |
| 2 | **Blocking.** attn without position encoding is not a known positive, and the fallback "today's core" goes in the wrong direction | Accepted: rope control; if it fails, VOID and the recipe is fixed |
| 3 | a1 against a2 does not change the decision; "a1 executes" does not show the resume is to blame; a1 "not yet" suspended even with a2 executing | a1 stays (the user's question) as a reading; a2 decides 2 attentions anyway; inference removed; a4 added; verdict fixed |
| 4 | big1 takes 60% of the budget, counts in a single row, learning rate not tuned | big1 only if no D256 hybrid executes, with a learning rate pilot |
| 5 | "Not yet" lags (the exact is a product); sparse curves; the cosine kills a late jump | Digits 1-3 in the rule, curves every 250 steps, WSD with a checkpoint before the decay |
| 6 | 10% of the aff test rules appear in training with another input | Accepted: test rules excluded from the stream (selftest with planted control) |
| 7 | A single call position in evaluation | With 512 the call sits beyond the window, in the phase 6 regime; other positions are not needed for the decision |
| 8 | Standard error with correlated readings; context of a single family; the log is not cut at the resume | Mixed context; the log is cut at the checkpoint; the independent standard error is conservative (wider margin) |
| 9 | The cost of attention must be argued from the engine, not from the trainer | Accepted: §6 |

## 9. Amendment 1 (2026-12-12, after the VOID run; registered with the go-ahead)

- **Why:** in the VOID run the answer digits stay at ln 10 for 3,000 steps. With a and b uniform, y = a·x + b is
  uniform given any subset of (a, x, b) that does not contain x and b together. The smallest piece that informs is the
  interaction (x, b), and the pilot of the sum alone does not learn it. It is the structure of parities (Barak et al.
  2022; Abbe et al. 2023). Diagnosis and pilots in [ATTN_MECH_RESULT](ATTN_MECH_RESULT.md).
- **What changes:**
  - **three-part stream:** every row is, at random with 1/3 each, a new rule with b = 0, with a = 1, or full. With
    b = 0, y = a·x already depends on x alone: it is the low term from which the gradient starts;
  - **aff only, in training and in the readings**, as in the pilot. With affperm at 50% the full aff rows would be
    1/6, half of those the pilot validated. The decision was already on aff;
  - the test rules stay excluded in all three parts (selftest 21/21, with the thirds within 4 standard deviations and
    the parts keeping the a or the b of the drawn rule);
  - `result.json` logs the rows per part; the readings add the wrong-name control per digit.
- **What does not change:** the test (2,048 full aff rules never seen), the threshold, the arms, the order, the steps,
  the ceilings, the rule. The results go in `results/sparse_capacity/attn_mech_em1/`.
- **Tokens:** 24.6 M per arm, all of aff; ~8.2 M of full rows.
- **Pilot (rope, not a measurement):** full aff 0.35 at step 1,000, 0.93 at 1,250, 0.969 at the end on 512 test pairs.
  The hybrids have ~2.2 times those steps left before 2,700.
- **Rule on D-R at D256** (added with the go-ahead; the script prints it under the verdict). The parity structure also
  holds for σ∘π and for the AFF calibration: the two drops at D256 could come from the stream and not from the core.
  - **a1 executes aff:** the closure of D-R at D256 becomes "closed for the stream, not for the core". Before phase 6
    a cheap D-R test from the e2k and e32k checkpoints of phase 4 is proposed, with the easy parts in the stream and its
    hours.
  - **a1 does not execute:** the closure stays. If a2 executes, phase 6 takes 2 attentions (§4).
  - **a1 "not yet":** D-R at D256 stays undecided, with the extension of §4.
- **What is deduced if a1 executes:** the calibration's drop did not come from the number of attentions but from what
  the stream made unlearnable. One more attention would not solve D-R by itself.
- **What it removes from the design:** the real stream does not have its easy parts beside each rule. The
  single-parameter operations of phase 4 give low terms (y_i = x_i + c), but not per digit. Prediction: without
  per-digit parts in the stream, the phase 6 calibration risks dropping for the same cause, whatever the architecture.
  The phase 6 protocol will have to put the per-digit parts in the stream, or say which decision changes (rule 5).

### Reviewer of the amendment (2026-12-12)

| # | Objection | Answer |
|---|---|---|
| 1 | **Blocking.** The pilot was aff only; with affperm at 50% the full aff rows are half, and a slow hybrid reads "no" and triggers big1 | Accepted: aff only in training and in the readings |
| 2 | The sentence "independent of any subset" is false: (x, b) gives the parity of y | Accepted: fixed here, in the result and in the code |
| 3 | If a1 executes, what is deduced; does the real stream give low terms? | Accepted: two rows above, with the prediction for phase 6 |
| 4 | The gate stays a known positive; the success need not be RoPE's specifically | No change |
| 5 | No leakage: each digit depends only on its (a, b, x), "rule never seen" is a combination never seen as before | Added the wrong-name control per digit |
| 6 | affperm never tried in the pilot | Removed from the run (objection 1) |
| 7 | Weak check of the thirds, no count per part | Accepted: 4 standard deviations, both families, parts verified; counts in `result.json` |
| 8 | §3 does not state the tokens of full rows | Accepted: "Tokens" row above |
