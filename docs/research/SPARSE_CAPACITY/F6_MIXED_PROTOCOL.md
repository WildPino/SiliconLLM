# F6: core, bank and table together at D256 (protocol)

2026-12-23, **registered 2026-12-27.** The equal-bytes cell gave AGAINST AT EQUAL BYTES
([F6_ENGRAM_EM1_RESULT](F6_ENGRAM_EM1_RESULT.md)) and the user gave the go. Phase 6, prediction (d) of the
[finish line](F6_ARRIVO.md), widened. The question: at 24.6% of the sparse parameters, is a table plus a bank better
than either alone?

**Line on the thesis.** It is a comparison test at D256, on code, with V = 2,048: 105.6 M total parameters, ~11.8 M
active, 240 M tokens. It says whether at the first rung a mix of bank and table uses the same parameters better than
either alone. It measures quality, and the CPU reading of §3 measures the table's read; the C engine has no table path.

Reads per token, as codes at 2 bits:

| | At D256 | At the phase 6 size (D384 L10, e16k) |
|---|---|---|
| Bank | 1,024 expert blocks of 1.5 KB (1.57 MB) from a 25 MB bank | 1,280 blocks of 2.3 KB (2.95 MB) from a ~380 MB bank |
| Table | 32 rows of 8 B (32 cache lines) from 23.5 MB, plus the dense MLP (1.57 MB, the same for every token) | 32 rows, plus a dense MLP of 2.95 MB |
| Mix | the bank's 1,024 blocks from 18.9 MB, plus 32 rows from 6.2 MB | the bank's blocks, plus 32 rows |

The mix reads the most per token. Budget: ~30 h of GPU and ~1 h of CPU, so it goes to a reviewer (§8).

## 1. Literature read

- **Engram, §3.1** (arXiv 2601.07372, read for [F6_ENGRAM](F6_ENGRAM_PROTOCOL.md) §1; [LITERATURE](LITERATURE.md)):
  - at a fixed sparse budget the curve is U-shaped: memory at ~20-25% of the sparse parameters, the rest MoE, beats
    both extremes;
  - beyond that share, memory "cannot replace computation".
  - I read the shape of the U, not a depth that transfers to D256. Its points are above 1 G parameters, with tables of
    millions of rows per head (F6_ENGRAM §1, §7).
- **Known failure modes:** those of F6_ENGRAM §1: hash collisions and polysemy, lower gate precision in the early
  layers, and the multiple branches, which are missing here. In addition:
  - at 24,068 rows per head each row holds ~4 times the n-grams it holds at 92 thousand rows;
  - the two endpoints already tie on text at D256 (0.0047, [F6_ENGRAM_RESULT](F6_ENGRAM_RESULT.md)).

## 2. The arms

| Arm | What | Total parameters | Active | Step |
|---|---|---|---|---|
| **mixed** (`hybrid_mixed`, new) | the bank with 1,536 experts per layer instead of 2,048 (k = 128, h = 8), plus the two Engram-style modules of F6_ENGRAM at blocks 1 and 4, 24,068 rows per head | 105,592,800 (−0.007%) | 11.75 M | 2.07 s (dry) |
| **bank** | `f6c_hybrid_e2k_s0`, already done | 105,600,480 | 11.23 M | 2.03 s |
| **table** | the 2-bit table of EM1 (`hybrid_engram2`), already done | 105,585,376 | 11.44 M | 0.40 s |
| **bankless** (new, `hybrid_dense`) | the D256 hybrid with the dense ternary MLP and no module | 10,916,576 | 10.92 M | 0.38 s (dry) |

- **The share:** the table holds 24,638,080 of the 100.1 M sparse parameters (24.60%; the rows are primes near
  24,068); the bank holds 75,497,472.
- **Bytes of the sparse codes and scales** (2-bit form, `sc6_engram.bytes_mixed`, printed by the CONFIG):
  - codes 18.87 + 6.16 = 25.03 MB, against the bank arm's 25.17 MB;
  - scales 3,342,336 + 769,940 = 4,112,276, against 4,456,448.
  - The module's 524,288 full-precision projection weights (1.05 MB at fp16) are outside this count; the CONFIG
    prints them.
- **The form of the table:** 2 bits (the launch condition held: the 2-bit table is not INERT).
- **Everything else as in the arms of F6_ENGRAM:** the data and their order, lr 3e-3, seed 0, the f6 recipe, the
  fused scan, the init generators.
- **Its own pilot** of the table multiplier (rule 2, 1 and 5): each row is shared by ~4 times the n-grams, beside a
  bank.
- **The bankless arm** gives the effect of the module's 0.53 M active parameters with no memory: BPB(bankless) minus
  that of the empty table (0.9659). It also serves (c) of the finish line.
- **The code to write:**
  - the product-key router at E = 1,536 (n1 x n2 = 48 x 32); its selftest against brute force at k = 128 and also at
    k = 16 (at k = 128 the candidates cover all the experts, so that test alone is trivial);
  - a search of the host bank, the engine and the sizing code for the assumption that E is a power of two;
  - the forward of `hybrid_mixed`, which keeps the bank's load term. `sc6_engram.attach` returns aux = 0 and is not
    reused as it is. Selftest: with the table output at zero, the logits and the aux equal those of the E = 1,536 bank
    model. The CONFIG prints the aux.

## 3. Chain and costs

Chain `sc6_mixed_chain.py` (steps 0 and 2-8); step 1 runs after it.

| Step | What | Hours |
|---|---|---|
| 0 | selftests: router, total, bytes, the forward with the table at zero, the planted controls of the module | 0.2 |
| 1 | CPU reading of the table on the 3600X (bench, no GPU, after the chain on an idle machine): 32 random 2-bit rows per token, the table at 24.6% and at 100% of D384 e16k, 1 and 6 threads, with and without prefetch from the token ids, beside the bank's share of the token time | ~1 (CPU) |
| 2 | stages 1 and 2 of the D-R readings for the 2-bit table, as for the FP8 one | ~1.5 |
| 3 | the bankless arm: dry and text run | ~3.1 |
| 4 | pilot of the multiplier on the mix, 1 and 5, 1,000 steps each | ~1.1 |
| 5 | mix: dry and text run (240 M tokens) | ~17 |
| 6 | fused/lever parity on its final checkpoint (F6_ENGRAM, rule 1c) | 0.1 |
| 7 | stages 1 and 2 for the mix, as in F6_CORES, with their dry runs | ~7 |
| 8 | `sc6_verdict --mixed` | - |

- **Total ~30 h of GPU.** Stages 1 and 2 of the mix take the bank's hours (8.1 and 8.2 h with the block lever at
  ~5.3 s per step), scaled to the fused scan's ~2.1 s.
- **If lever 1 of the [profile](F6_PROFILE_RESULT.md) is used:** it is used only after its bitwise one-step parity on
  the bank checkpoint, and the CONFIG prints the path. This chain does not use it.
- **Before the launch (2026-12-27, outside the results):**
  - selftests: `sc4_model` 48/48 (the router at E = 1,536 at k = 128 and 16), `sc6_engram` 26/26, `sc6_verdict`
    54/54, `sc6_cores` 14/14;
  - with the table at zero, the mix's logits and aux equal those of the E = 1,536 bank model bitwise;
  - dry of the mix: 2.07 s per step, 0.909 of the rows moved, aux 0.174 at init, 3.4 GB of GPU, exact checkpoint
    round trip. Dry of the bankless arm: 0.38 s per step;
  - the dries of the four stages and the parity on the mix pass from checkpoints built for the test (stage 1 of the
    2-bit table from its own run);
  - `--engram` and `--engram-bytes` give the verdicts already written.

## 4. Rules (`sc6_verdict --mixed`, file `f6m_verdict.json`)

Every label carries the scope "D256, code, at 24.6%".

- **Text:** MIXED if the mix is below both arms by the margin, with the temperature on half B and the top-1 guard
  of F6_ENGRAM §4:
  - BPB(mixed) ≤ BPB(table) − δ, with δ = 0.010;
  - BPB(mixed) ≤ BPB(bank) − δ − the effect of the module (§2), when that effect is positive.
  - TIE otherwise; a mix above the bank by δ goes to the consistency row of §6.
- **Memory:** a K book counts only where each of the three arms is between 0.05 and 0.95. Today none qualifies
  (K2048 of the 2-bit table is 0.996, K16384 of the bank is 0.0063).
  - On such a book, the mix against each of the two by the K rule (0.05 and 4 SE).
- **BETTER THAN BOTH:** MIXED on text against both, or no text comparison against the mix and the mix ahead of both
  on every K book that counts (at least one); and no book that counts goes against the mix.
- **BETTER THAN THE TABLE ONLY:** not BETTER THAN BOTH; MIXED on text against the table, or a TIE against it and
  ahead of it on every K book that counts (at least one), and no book that counts goes against the mix in that
  comparison.
- **Table inert in the mix:** with the table output at zero, the mix loses less than 0.006 BPB and no book that
  counts falls by the K rule (the trainer reads K with the table off, `k_table_off`).
- **Parity (rule 1c)** on the mixed checkpoint; without it, NOT DECIDED.
- **Readings, not gates:**
  - top-1, K256, the explicit probe of phase 4;
  - EX of stage 2, mixed against bank and against the 2-bit table, with the standard error;
  - the gate, the expert usage of the bank, the bytes, the hours;
  - the CPU reading of step 1.
- **Equal hours (reading, from the curves already logged):** the mix at the table's 3.4 h (~step 6,000) against the
  table at 240 M tokens, and the table's own gain from ~49 M to 240 M tokens. The proposals of §6 report it.

## 5. Trivial and planted controls

- **BPB:** the temperature estimated on half A and read on half B.
- **K:** the never-seen names, which must stay at ~0.
- **EX:** the exclusion with parity of `sc_dr3_named`.
- **Planted:** the controls of the module (`sc6_engram` selftest); the router at E = 1,536 against brute force at
  k = 16.
- **In the trainer:**
  - the CONFIG prints E, n1 x n2, the rows, the storage, the share, the aux and the projections' bytes;
  - it refuses a total more than 0.1% away from the bank arm's;
  - the dry refuses if the rows do not move;
  - the expert-usage stop rule of the bank applies (eff_min).
- **Collisions** at 24,068 rows per head, measured as in §2 of F6_ENGRAM. The prediction: below the 86% (2-grams) and
  51% (3-grams) of 92 thousand rows.

## 6. Predictions and what changes

- **What changes:** after EM1 AGAINST the user chooses between the bank and the table in phase 6. The cell adds the
  mix and tests it: with BETTER THAN BOTH the bank stays beside a table, otherwise the mix leaves the choice.
- **Predictions:**
  - text: TIE against `best`;
  - memory: no book may count (saturation);
  - BETTER THAN BOTH ~1 in 5: it needs δ on text over both, and the endpoints tie at 0.0047.
- **The actions are proposals to the user** to revise the finish line, because (a)-(c) and D-M assume a bank. Each
  proposal lists what it removes:
  - phase 6 with the mix keeps the bank, D-M and (a)-(c), and adds a table path to the engine;
  - phase 6 with the table removes the bank on the host (a table of the phase 6 size fits in VRAM, so D-M is not
    exercised) and (a) as it is written, and it needs a table path in the engine.

| Outcome | Action |
|---|---|
| **BETTER THAN BOTH (at 24.6%)** | proposal: phase 6 with the mix at this share, with the equal-hours reading and the CPU reading beside it |
| **BETTER THAN THE TABLE ONLY** | the choice goes back to the user, with the readings: the registered actions cover only the mix better than both and the mix equal to the table |
| **EQUAL TO THE TABLE OR WORSE** (none of the above, table not inert) | proposal: phase 6 with the table, with the same readings |
| **Mix worse than the bank** (BPB(mixed) ≥ BPB(bank) + δ) | consistency check first: aux, router, gate and pilot are inspected for a defect before any reading |
| **TABLE INERT IN THE MIX** | NOT DECIDED: the mix was not tested |
| **NOT DECIDED** (parity) or **VOID** (a stop for expert usage, a non-finite loss, a crash without resume) | the cause is fixed and the step repeated; no reading |

## 7. What it removes from the design

| Element | Here | Why |
|---|---|---|
| The sweep of the share (the U is a curve) | one point, 24.6% | The point is inside the band that the paper gives as best; each further point costs ~17 h. A negative result holds only "at 24.6%" |
| Memory and MoE on separate layers | no: fewer experts in every layer | As in the paper: the memory takes parameters from the experts, not from layers |
| The paper's MoE (its expert shape and count) | the bank: 1,536 ternary micro-experts per layer, k = 128 | The bank is what is compared |
| Multiple branches (mHC) | one gate | As in F6_ENGRAM §7 |
| Muon | AdamW, the f6 recipe | As in F6_ENGRAM §7 |
| A control "bank plus empty module" | no: the bankless arm with and without the module | It gives the module's no-memory effect for 3.1 h instead of ~17 h |
| Equal hours as a gate | a reading | The arms are compared at equal tokens, like those of F6_ENGRAM; the hours go beside the proposals |
| A second seed | no | δ = 0.010 covers 3 seed spreads of BPB; for K there is no seed spread at D256, so K counts only away from the ends |
| The CPU speed of the mix in the engine | a CPU reading of the table read | The engine has no table path |

## 8. Reviewer (fresh sub-agent, 2026-12-23)

| # | Objection | Answer |
|---|---|---|
| 1, blocking | The predicted outcomes all lead to "phase 6 with the table", which after EM1 already goes back to the user; "1 in 4" contradicts the predictions | Partly accepted. The decision that changes is written (§6): the mix enters the choice or leaves it. The prior is now ~1 in 5, from the 0.0047 tie of the endpoints. The tie-break on EX is not added: the outcome-action rows are fixed, and EX stays a reading, now with a comparator (§3, step 2) |
| 2, blocking | "MIXED against both" can come from text against one and memory against the other, by inheritance plus noise; the K books are saturated | Accepted: on text the mix is judged against the better of the two, and a K book counts only away from both ends, for all three arms (§4) |
| 3, major | Phase 6 with the table or the mix cannot rest on this cell: nothing on the CPU, the engine has no table path, (a)-(c) and D-M assume a bank | Accepted: the actions are proposals to revise the finish line, each with what it removes (§6); CPU reading of the table read (§3, step 1); reads per token in the line on the thesis |
| 4, major | At equal tokens only, while training is the wall: the table's step is 5 times shorter | Accepted as a reading: the mix at the table's hours and the table's own gain, from the curves (§4) |
| 5, major | No row for a table inert in the mix, for VOID, for a mix worse than the bank; `attach` drops the bank's aux | Accepted: three rows added (§6); a forward that keeps the aux, with its selftest and the aux in the CONFIG (§2) |
| 6, major | The mix has 0.53 M more active parameters than the bank, in full precision | Accepted: the bankless arm gives the module's no-memory effect, and it is added to the margin against the bank (§2, §4) |
| 7, major | ~7 h of EX readings with no comparator: EM1 has no stages for the 2-bit table | Accepted: stages 1 and 2 for the 2-bit table (§3, step 2). EX stays a reading |
| 8, major | The share comes from the paper's scale; a negative result must carry "at 24.6%" | Accepted: the scope is in every label (§4); collisions with their prediction (§5); scale of the U in §1 |
| 9, minor | The lr multiplier borrowed from another arm | Accepted: its own pilot (§3, step 4) |
| 10, minor | The FP8 branch is undefined | Accepted: its comparator and its scope are written (§2) |
| 11, minor | The equal-bytes claim leaves out the projections | Accepted: scope "sparse codes and scales", the projections in the CONFIG (§2) |
| 12, minor | Scan paths; the router test is trivial at k = 128 | Accepted: lever 1 only after its bitwise parity, with the path in the CONFIG; router test at k = 16; search for the power-of-two assumption (§2, §3) |
