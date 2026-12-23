# D-R at D256: the two-stage test (named aff phone books), the protocol

2026-12-16. Question **D-R** of the [plan](PLAN.md). Proposed in [AFF_CALIB2_RESULT](AFF_CALIB2_RESULT.md) §5, with the
go-ahead of 2026-12-16, two additions (§1 and §3) and, after the first reviewer, phone books 1,024 / 2,048 / 4,096 and
questions on digits never seen (§2).

Code:
- `benchmarks/sparse_capacity/sc_aff_calib2.py --arm e32k`: stage 1 (the v2 recipe on e32k, with the extension);
- `sc_dr2_books.py`: the named phone books, the oracle ceiling and the computed controls, selftest 23/23;
- `sc_dr2_named.py`: stage 2, selftest PASS (11 checks);
- `sc_dr2_verdict.py`: the rules, selftest 24/24;
- `sc_dr2_chain.py`: the order and the stops.

**Status: REGISTERED** on 2026-12-16 (commit with `REGISTERED = True` in `sc_dr2_named.py` and `REGISTERED_E32K = True` in
`sc_aff_calib2.py`), after two reviewer rounds (§7). Chain: dry, then the runs in the order of §4.

**Why.** The AFF v2 calibration showed that the phase 4 D256 core executes a unique ~21.3-bit rule written in the call
(0.566). DR_PROC_BIG ([result](DR_PROC_BIG_RESULT.md)) could not measure the bank, because the core did not execute its
family even when written. With a family that the core executes, a named phone book can measure it.

**The question** (as in [DR_PROC_BIG_PROTOCOL](DR_PROC_BIG_PROTOCOL.md) §1): with a fixed core, does a larger bank hold
more named procedures and apply them to new inputs?

**Line on the thesis.** A signal says that, at D256 and with ~25-100 exposures per name, the 1.6 G-parameter bank learns
more maps with a key (~21 bits each) than the 0.1 G one, and that the core applies them to digits never seen with that
name. 4,096 functions are ~86 kbit, far below the capacity of the two banks: the cell measures how much each bank learns
from few exposures, like K16384 in phase 4, not its ceiling. It says nothing about multi-step reasoning, nor about the
scale of the thesis.

**Literature.** Jelassi et al. 2024, "Mixture of Parrots: Experts improve memorization more than reasoning" (arXiv
2410.19034), abstract read: "as we increase the number of experts (while fixing the number of active parameters), the
memorization performance consistently increases while the reasoning capabilities saturate". The failure mode that
follows: a gain of the large bank on a procedure probe can be memory of pairs and not application. This is why the
questions are on digits never seen (§2).

## 1. Stage 1: the v2 recipe on e32k

- **e2k already has it:** it is the final checkpoint of the v2 calibration (5,500 steps, explicit aff 0.566).
- **e32k:** the same run from the final checkpoint of phase 4 e32k s0 (step 29,296, weights, AdamW and bank on the host):
  - same stream, same seeds, same 2,048 test pairs, same readings, 5,500 steps, constant lr 3e-4;
  - the AdamW step of the bank on the host continues from 29,296 (the bias correction does not restart from 1);
  - wall-clock ceiling 24 h (8.85 s per step in phase 4: ~14 h; the PC is used in the meantime).
- **Rule:** the one of the v2 calibration ([AFF_CALIB2_PROTOCOL](AFF_CALIB2_PROTOCOL.md) §2,
  `sc_aff_verdict2.decide`), with the curves without duplicates after a resume:
  - control (phase 4 explicit probe) above 0.7, otherwise STOP;
  - aff exact matches ≥ 0.5 at 5,500 steps: continue;
  - **addition 1:** below 0.5 but NOT YET (the curve rises by the registered margin, on the exact matches or on the mean
    of digits 1-3), **a single extension up to 8,000 steps**, wall-clock ceiling of 34 h in total. At 8,000 steps the
    threshold and the control count: exact matches ≥ 0.5 with the control above 0.7: it continues, otherwise the chain
    stops;
  - below 0.5 with a flat curve, or a run stopped by the ceiling: STOP. The two arms would not be paired.
- **If the extension is used,** the two arms reach stage 2 with different steps: the verdict always prints, beside the
  gain, the explicit aff of each arm and the steps of its stage 1 (§3).

## 2. Stage 2: the named phone books

- **Where it starts:** the two stage 1 checkpoints, with weights, AdamW and, for e32k, the bank (host AdamW step from
  29,296 + the steps of stage 1). 5,500 steps of 16 × 512 tokens, constant lr 3e-4, ceiling 16 h (e2k) and 24 h (e32k).
- **The stream,** in exact shares per group of 8 rows, the same for the two arms:
  - 25% explicit aff in three parts (the v2 stream, new seed, same test pairs excluded): keeps the execution;
  - 25% named rows;
  - 12.5% phase 4 explicit probe;
  - 37.5% phase 4 stream as replay (new seed).
- **The named functions** (`sc_dr2_books.py`):
  - each function is an aff rule of its own, y_i = a_i·x_i + b_i (mod 10), a_i in {1, 3, 7, 9}, b_i in 0-9, ~21.3 bits;
  - no rule is shared between two names, none is the identity, none is the rule of an aff test pair;
  - 5-letter names, different from those of K and of the phase 4 P phone books;
  - row: `assert f_kqzvw("3 4 9 9") == "8 4 6 3"`, the form of P and of DR_PROC_BIG.
- **Seen digits and new digits** (after the reviewer, objection 1). With a per-position map, on a digit that already
  appeared in that position with that name, "remembering the pair" and "applying the rule" give the same answer. The rule
  can be read only on the digits never seen. So, for each function and position:
  - the ten digits are split at random into two halves;
  - the **pool** (16 inputs, fixed) takes its digits from one half. The code checks that the pool digits identify a_i
    and b_i uniquely: two digits that differ by something other than 0 or 5 (5·a = 5 mod 10 for every odd a);
  - the **new questions** (4 per function) take all their digits from the other half: no digit asked has ever appeared
    in that position with that name;
  - the **seen questions** are 4 inputs of the pool (reading).
- **Table control:** whoever holds only the pairs (name, position, digit) → output of the trained rows, and guesses at
  random where the pair is missing. On the new questions it is worth 0.1 per digit and ~1e-4 exact; on the seen ones 1.
  It is computed from the log of the trained rows, without a model. The "table-only ceiling" (questions with every digit
  already seen) is 0 by construction (selftest).
- **Exclusion controls** (second round, B1). Each per-position map is a bijection, so the output of a new digit is never
  an output already seen in that position. Two computed readers, without a model:
  - whoever picks at random among the outputs never seen: ~0.195 per digit, ~0.0015 exact;
  - the same with the parity of x + b (a is odd, the parity of b comes from one row): ~0.39 per digit, ~0.023 exact.
  The second enters the strongest control. The contamination it leaves on the gain is bounded at ~0.02, below 0.05.
- **Memorizer signature** (reading): the share of new digits to which the model answers with an output already seen in
  that position for that name. Whoever applies the rule sits at 0; whoever holds only the pairs sits high.
- **Phone books,** with the projected exposures (16.2 whole named rows per window, measured with the BPE in the selftest)
  and the oracle ceiling simulated on the run's stream:

  | Phone book | Functions | Share of the named rows | Exposures per function | Simulated ceiling |
  |---|---|---|---|---|
  | named positive | 256 | 1/8 | ~174 | 1.00 |
  | large | 1,024, 2,048, 4,096 | 7/24 each | ~101, ~51, ~25 | 1.00 / 1.00 / 1.00 |

  - The 16,384 phone book of the proposal (~6 exposures) is replaced by 2,048 (go-ahead of 2026-12-16): with K16384 at
    14 exposures e2k was at 0.006, so it could not fall in the band.
  - For comparison, in the phase 4 K: K2048 with 111 exposures (e2k 0.92), K16384 with 14 (e2k 0.006, e32k 0.160).
- **The oracle ceiling:** the trainer records every whole named row in a training window. A new question is determined
  if every (a_i, b_i) consistent with those rows gives the same digit at every position.
- **Controls,** as in DR_PROC_BIG §2, plus the table: copy of the input; the best of 64 rules of the never-seen
  functions, applied to all the tested functions (blind to the name); 1,024 never-seen names.
- **Final readings:** per phone book, a fixed sample of 1,024 functions (256 for the positive), new and seen, exact with
  the standard error over the functions, per token and **per digit**; the explicit aff on the 2,048 pairs, per digit;
  phase 4 explicit probe, K, BPB. Contexts rebuilt from a fixed seed, the same in the arms; the context never shows the
  function asked. At the curves (every 1,000 steps): new on the first 128 functions per phone book, 256 aff pairs, 512
  of phase 4.

## 3. The rule (written beforehand)

**Measurability, on e2k s0 at the end of stage 2** (the verdict prints the cause):
- **CAPPED:** the stage 2 run stopped by the cap before 5,500 steps. It is resumed or relaunched, it is not an
  outcome;
- **EXECUTION:** the explicit aff of e2k below 0.5: the core lost the execution next to the names;
- **POSITIVE:** the named positive is not above its strongest control (maximum among copy, blind rule, never-seen
  names, table and exclusion with parity) by at least 0.10 and 4 standard errors;
- **GRID:** no large phone book with ceiling ≥ 0.8 and e2k on the new questions between 0.05 and 0.5·c, where c is the
  explicit aff of e2k at the end of stage 2 (with c = 0.566: between 0.05 and 0.28). The exact matches have a ceiling
  near c even with perfect recall, which is why the band is in units of c (reviewer, objection 3);
- otherwise the phone book with e2k closest to 0.25·c decides. The others are readings.
- Every NO stops the chain before e32k.

**Signal,** on the deciding phone book, new questions, e32k against e2k s0:
1. e32k above its strongest control by at least 0.10 and 4 standard errors;
2. gain over e2k s0 of at least the largest of 0.05, 4 standard errors of the paired per-function difference and,
   with seed 1, 2 |s0 − s1|.
- **Not comparable** if a stage 2 run is stopped by the ceiling, or if the explicit aff of e32k at the end of stage 2 is
  below 0.5.
- **Execution** (reviewer, objection 2, starting from addition 1): if the explicit aff of e32k exceeds that of e2k by
  more than 2 standard errors of the difference, the gain is reread at e2k's ceiling: exact of e32k × c_e2k / c_e32k
  − exact of e2k. If below the same threshold: **SIGNAL NOT SEPARATED FROM EXECUTION**.
- If 1 or 2 do not pass without seed 1: **NO D-R SIGNAL**. Seed 1 can only raise the threshold.
- If they pass: e2k s1 is trained (same stage 1 checkpoint, seed 1 of the stage 2 stream). With the three thresholds:
  **D-R SIGNAL REGISTERED** or **NO D-R SIGNAL**.
- **Scope, printed with the verdict:** the cores of e2k and e32k come from two independent runs of phase 4; s0 − s1
  measures only the order of the stage 2 stream. There is no intermediate arm: monotonicity cannot be read.

**Beside the gain** (readings, not conditions):
- **addition 1:** the explicit aff of each arm at the end of stage 2 and the steps of its stage 1;
- **addition 2:** the per-digit readings on the deciding phone book, per arm and as a difference, beside the computed
  baselines (table 0.1, exclusion ~0.195, exclusion with parity ~0.39). All the digits asked are never seen: a right
  digit above those baselines comes from the rule, or from a part of the rule (b alone reaches ~0.40). They are not
  a gate;
- the memorizer signature per arm; seen against new, by number of emissions; never-seen names; K; BPB;
- `acc_unseen_rule` of stage 2 counts only the explicit rules not emitted in stage 2, not in stage 1: it is a reading
  with no weight.

## 4. Conduct and cost

| Step | What | Hours | Stop |
|---|---|---|---|
| 0 | dry: e2k stage 2 (300 steps; below the threshold, a dry of 600); e32k stage 1 (20 steps); e32k stage 2 from the phase 4 checkpoint (20 steps) | ~2 (+1) | e2k: explicit aff on the 2,048 pairs below 0.5 even at 600 steps = the stream must be redone |
| 1 | e2k stage 2, s0 | ~10.5 | NOT MEASURABLE, with the cause |
| 2 | e32k stage 1 (5,500 steps), with the extension to 8,000 if NOT YET | ~15 (+6.5) | §1 |
| 3 | e32k stage 2, s0 | ~15.5 | NO SIGNAL without s1 |
| 4 | e2k stage 2, s1, only if 1 and 2 pass | ~10.5 | - |

- **Hours:** ~45 h, ~52 h with the extension, ~62 h at most with seed 1. If step 1 does not measure, ~13 h. The hours
  count curves and final readings (~1.7 h per arm: ~30 k named questions); the proposal (~38 h) did not count them.
- **Disk:** each e32k checkpoint weighs ~19 GB; E: has 3.2 TB free.
- **RAM:** e32k holds ~32 GB resident (phase 5); the machine has 80.
- **Chain:** a run that exits with STOP or REFUSED stops it; every other error resumes from the checkpoint, at most
  twice (also within the extension). Row in PRENOTAZIONI with the PID of the chain. Stage 1 of e32k has its own
  registration flag: it does not start before this protocol.

## 5. What it removes

| Element | Here | Why |
|---|---|---|
| Permutation of the positions (affperm) | no | The core has not shown that it executes it; it is the error of DR_PROC_BIG |
| Questions on digits already seen | reading only | There, remembering the pairs and applying the rule coincide (§2) |
| e8k | no | Cost; monotonicity cannot be read |
| Second seed of stage 1, second seed of e32k | no | Cost; the threshold uses the spread between the seeds of e2k, and the scope says so |
| The 2,048 to 32,768 phone books of DR_PROC_BIG | replaced | Exposures inside the zone where e2k can fall in the band |
| Phase 4 recipe (240 M tokens from scratch) | no | Stage 1 from e2k is already done; the price is a stream different from phase 4, BPB and K are not compared |

## 6. Prediction and rule 5

- **Prediction: uncertain, and on the positive closer to failure** (reviewer, B4). In the stream nothing rewards the
  rule over a table of ~20 pairs per name, and with this bank the table costs little. The phase 4 precedent does not
  transfer: there the rules were shared and seen on all the digits. Whether e32k beats e2k is the question; on K16384
  e32k beat e2k by 0.15, and Jelassi et al. predict a gain on memory, not on reasoning.
- **What each outcome decides:**
  - **e32k does not execute at stage 1** (STOP): the bank changes the execution, which should not depend on it. D-R at
    D256 stays without a measure and goes to phase 6; the data point enters the choice of the core;
  - **NOT MEASURABLE (EXECUTION or POSITIVE):** at D256, named maps learned from examples on half of the digits per
    position, with no signal on the other half, are not applied to the new digits, even when the core executes the
    written rule. D-R at D256 is closed in this scope and goes to phase 6 with this family. Seen against new and the
    memorizer signature say whether it learned the pairs without generalizing or learned nothing;
  - **NOT MEASURABLE (GRID):** it is not a closure. Stage 2 of e2k is proposed with the phone books shifted by 4x in the
    missed direction, from the same checkpoint (~11 h), before e32k;
  - **NO SIGNAL:** D-R at D256 is "no signal with a measurable probe", the first outcome of D-R that does not depend on
    the core; phase 6 inherits it as a baseline;
  - **SIGNAL NOT SEPARATED FROM EXECUTION:** the gain may come from the steps of stage 1; D-R at D256 stays without a
    clean signal and a stage 1 of e2k extended to the same steps as e32k is proposed;
  - **SIGNAL:** the bank carries named maps applied to new digits, not only facts, with a fixed core; phase 6 measures
    D-R with this family from the start.

## 7. Reviewer

**First round** (fresh sub-agent, 2026-12-16): 14 objections, 4 blocking, all accepted.

| # | Objection | Answer |
|---|---|---|
| 1, blocking | With the pool of 16 inputs, 74-82% of the digits of the new questions had already appeared in that position with that name. A table of pairs reached 0.30-0.45 exact on the phone books up to 4,096 | Pool and questions from disjoint halves of the digits per position; the pool identifies a and b (verified); table control; table-only ceiling 0 (§2) |
| 2, blocking | An execution advantage of e32k passes as a signal even without the extension | Reread at e2k's ceiling and outcome SIGNAL NOT SEPARATED FROM EXECUTION (§3) |
| 3, blocking | Absolute band 0.05-0.50 with a ceiling of the exact matches near 0.57 | Band and target in units of e2k's explicit aff (§3) |
| 4, blocking | NOT MEASURABLE mixes two causes; the 16,384 phone book (~6 exposures) cannot decide | Separate causes with different outcomes (§3, §6); 16,384 replaced by 2,048, with the go-ahead |
| 5 | The bias correction of the AdamW of the bank on the host restarted from 1 (e32k only: updates up to 2.2x in the first steps) | The step continues from 29,296 (+ stage 1) |
| 6 | A resume within the extension was refused | Accepted between 5,500 and 8,000 |
| 7 | A run stopped by the ceiling was treated inconsistently | Ceiling = STOP at stage 1, not comparable at stage 2 |
| 8 | Tight ceilings with the PC in use | 24 h (e32k), 34 h with the extension, 16 h (e2k at stage 2) |
| 9 | Duplicate curves after a resume | One per step, the last |
| 10 | The round trip of the host checkpoint compared only Wd | Wg, Wu and Wd, weights and moments |
| 11 | Scope: variance between runs of phase 4; the line on the thesis said "holds" | Scope printed with the verdict; line rewritten |
| 12 | STOP outcome of stage 1 without a decision; shared registration flag; literature | Outcome in §6; flag for e32k; Jelassi et al. read in the abstract and cited |
| 13 | Dry gate fragile at 300 steps, no check on the execution at the end of the run | 600-step dry before redoing the stream; threshold 0.5 on the explicit aff at the end of stage 2 |
| 14 | Docstring with the wrong section | Corrected |

**Second round** (fresh sub-agent, 2026-12-16): the 14 corrections verified in the protocol and in the code (number 4
without the CAPPED outcome, 6 and 12 in part); 5 new objections, 1 blocking, all accepted.

| # | Objection | Answer |
|---|---|---|
| B1 | Whoever picks among the never-seen outputs reaches ~0.195 per digit, ~0.39 with parity: the digit baseline is not 0.1 | Exclusion controls computed, the one with parity in the strongest control; memorizer signature; sentence of addition 2 corrected (§2, §3) |
| B2, blocking | Resuming an already finished stage 1 run reported step 5,501 (false STOP after ~14 h); at 8,000 the resume was refused | Step corrected (`i = start - 1`), resume accepted also at 8,000 |
| B3 | The chain could read an old verdict in the same log | The logs of verdicts and dry runs are rewritten at every call |
| B4 | The prediction on the positive was not supported and the scope of the closure was wide | Prediction and scope rewritten (§6) |
| B5 | Text of the extension without the control; the check of the 3060 on e32k is missing; `registered` always printed true; `acc_unseen_rule`; disk | Aligned; GPU check; per-arm flag in the CONFIG; reading with no weight; 3.2 TB free |
| 4 (remainder) | The CAPPED outcome of e2k was not in the protocol | Added (§3) |
