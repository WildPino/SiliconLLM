# F6: the choice of the core, the result

2026-12-22. Protocol: [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md) (`a4dc0f9`).
- **Chain:** from 17-12 16:19 to 22-12 08:49, ~112 h, no VOID step.
- **Rows:** `results/sparse_capacity/f6c_chain.jsonl`.
- **Verdicts:** `f6c_logs/pilot_verdict.log`, `text_verdict.log`, `dr_verdict.log`.

**Registered verdict.**
- **Core: m2h.** It ties with the hybrid within δ on BPB, and wins on the phase 6 hours (~327 against ~535). attn is
  outside the ties, so no attn conflict.
- **Work on the engine:** the Mamba-2-style decode step, beside the windowed attention, with logit parity.
- **D-R:** row 3 (HOLDS). The definitions are held and not used; the phone books from examples are measurable with
  the hybrid.

## Text (D256 e2k, 240 M tokens, lr 3e-3 for all from the pilots)

| Core | BPB | top-1 | K256 | K2048 | K16384 | explicit probe phase 4 | run hours |
|---|---|---|---|---|---|---|---|
| hybrid (f6 recipe, lever) | 0.9215 | 0.6449 | 1.000 | 0.923 | 0.006 | 0.868 | 41.5 |
| attn (13 D/8) | 0.9462 | 0.6400 | 1.000 | 0.938 | 0.005 | 0.949 | 15.4 |
| m2h | **0.9154** | **0.6455** | 0.996 | 0.955 | 0.011 | 0.887 | 15.4 |

- **Pilots:** 3e-3 wins for all three cores (mean loss of steps 900-999):
  - hybrid 2.294 against 2.328;
  - attn 2.605 against 2.653;
  - m2h 2.311 against 2.373.
- **Temperature control:** the estimated temperature is 1.0 for all three, so the calibration takes nothing.
- **m2h against the hybrid:** −0.0061 BPB, below δ = 0.010, and +0.0006 of top-1. A tie.
- **attn against m2h:** +0.031 BPB, outside both δ and 2 δ, and −0.0055 of top-1.
- **The decay flaw was real but did not weigh on the text.** With the f6 recipe `A_log` stays at its start (3.60 and
  3.67 on average in layers 0 and 7), and the hybrid goes down from 0.9230 (phase 4) to 0.9215. The difference,
  −0.0015, is within the spread between seeds (0.003).

## D-R per core (stage 1 from the v2 recipe, then stage 2 of 5,500 steps)

| Reading (exact; for EX and DEMO on digits never seen per position) | hybrid | attn | m2h | control |
|---|---|---|---|---|
| explicit aff at the end of stage 2 (2,048 pairs) | 0.973 | 1.000 | 0.987 | threshold 0.5 |
| **EX, from examples** (348 uses per name) | **0.161** (8.8 SE) | 0.051 (2.9 SE) | 0.001 | 0.023 (exclusion with parity) |
| EX digits | 0.59-0.64 | 0.38-0.46 | 0.18-0.21 | 0.39 (exclusion) |
| outputs already seen, share (EX) | 0.23 | 0.43 | 0.57 | |
| DEMO, examples and definition | 0.189 | 0.045 | 0.000 | 0.023 |
| gate DEMO minus EX | +0.028 (1.3 SE): no | −0.006: no | −0.001: no | ≥ 0.10 and 4 SE |
| UNDEMO, the name only | 0.000 (NOT MEASURABLE) | 0.000 (NOT MEASURABLE) | 0.000 (NOT MEASURABLE) | |
| **UNDEMO recall** (definitions, as in training) | **0.992** | **0.996** | **0.996** | never-seen names 0.000 |
| UNDEMO recall among usage rows (reading) | 0.957 | 0.004 | 0.898 | 0.000 |
| UNDEMO in context (definition right before; reading) | 0.000 | 0.000 | 0.000 | |
| UNDEMO explicit twin (reading) | 0.999 | 0.970 | 0.968 | |
| UNDEMO written chain = recall x twin (reading) | 0.956 | 0.004 | 0.870 | |

Labels: hybrid INDUCES and HOLDS; attn HOLDS; m2h HOLDS.

## What it says

1. **The three cores hold the definition with the name** (~0.99 exact recall of the 8 digits) and execute the written
   rule (~0.97-1.00), but none applies the name. Application by name 0.000, digits at chance (~0.10). The result
   stays 0.000 even with the definition in the row right before the question.
   - It is the shape of the two-hop curse of Balesni et al.: the two facts are there, the latent composition is not,
     the written one is (0.87-0.96 for hybrid and m2h).
   - The USES DEFINITIONS gate does not pass in any core, so "does not know how to apply by name" is NOT MEASURABLE
     and not a no.
2. **The recall of attn depends on the context:** 0.996 among definitions, 0.004 among usage rows. The two SSMs hold
   it out of context too (0.96 and 0.90).
3. **Only the hybrid induces: it is the first signal from examples of the track.**
   - 0.161 exact on digits never seen in that position, against 0.023 for the exclusion with parity.
   - Digits 0.59-0.64 against 0.39, and fewer outputs already seen (0.23 against 0.57 for m2h).
   - In DR2 the same core, with the phase 4 recipe and 172 uses per name, gave 0.001. Two things changed together,
     the decay on `A_log` removed and the uses doubled, and this test does not separate them.
   - It is a single seed.
4. **m2h wins the text on hours, but it is the core that induces least** (0.001, with 57% of outputs already seen: it
   remembers the pairs). The registered rule does not see it as a conflict: the conflict looks at the row of the table
   (HOLDS, which m2h has), not at the extra row on the phone books from examples.

## Against the thesis

- **D-R at D256.** The bank can hold named procedures only as facts: no core applies them by name. D-R from
  examples becomes measurable only with the hybrid.
- **Phase 6.** With m2h the D-R test of phase 6 reduces to the recall of facts. With the hybrid one can also measure
  the gain of the bank on induced rules. It costs ~208 h more on the draft (535 against 327).

## Recommendation

**Before choosing, a second seed of stage 2 of the hybrid.**
- **What:** from the same stage 1 checkpoint (`--seed 1`; today `sc_dr3_named.py` accepts only seed 0, a one-line
  amendment is needed), with the same phone books and the same thresholds. About 9 h of
  GPU.
- **If INDUCES holds** (EX above the control by at least 0.10 and 4 SE): phase 6 is done with the hybrid, because it is
  the only core with which D-R from examples is measured, at the price of ~208 h.
- **If it does not hold:** m2h, as per the verdict, and D-R of phase 6 on recall.

**What would refute it:** an s1 of the hybrid below the threshold, or a reason why phase 6 would not use the phone
books from examples even with the hybrid. 9 h are few against the ~208 h that the choice moves.
