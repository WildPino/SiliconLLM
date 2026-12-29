# F6: core, bank and table together at D256 (result)

2026-12-29. Protocol: [F6_MIXED_PROTOCOL](F6_MIXED_PROTOCOL.md). Chain `sc6_mixed_chain.py`, 2026-12-28 00:39 to
2026-12-29 06:09, without stops (`results/sparse_capacity/f6m_chain.jsonl`). Verdict: `sc6_verdict --mixed`
(`f6m_verdict.json`).

**Outcome: BETTER THAN THE TABLE ONLY (D256, code, at 24.6%).** The mix beats the 2-bit table on text by 0.018 BPB.
Against the bank it is 0.0108 ahead, 0.0004 short of its margin: a TIE. No K book counts. By §6 of the protocol the
choice goes back to the user.

## 1. The arms

| Arm | BPB | Top-1 | K256 | K2048 | K16384 | Explicit | Hours |
|---|---|---|---|---|---|---|---|
| bank (e2k, F6_CORES) | 0.9215 | 0.6449 | 1.000 | 0.923 | 0.0063 | 0.868 | 41.5 (~16.5 with the fused scan) |
| 2-bit table (EM1) | 0.9290 | 0.6443 | 1.000 | 0.996 | 0.0364 | 0.874 | 3.4 |
| **mix** (`hybrid_mixed`) | **0.9107** | **0.6487** | 1.000 | 0.984 | 0.0107 | 0.928 | 15.5 |
| empty table (no memory) | 0.9659 | 0.6324 | 1.000 | 0.905 | 0.0017 | 0.764 | 3.3 |
| bankless (`hybrid_dense`) | 0.9671 | 0.6320 | 1.000 | 0.909 | 0.0012 | 0.769 | 3.3 |

- **The mix:**
  - 105,592,800 parameters; codes 25.03 MB and 4,112,276 scales, against the bank's 25.17 MB and 4,456,448;
  - 1.90 s per step, with the in-run readings;
  - expert usage eff_min 0.957 (the bank 0.940).

## 2. Rules

| Rule | Measured | Outcome |
|---|---|---|
| Parity (1c) | mix: BPB −0.000051, gradient cosine 0.99980 (bank and table as in EM1) | PASS |
| Pilot of the multiplier | mean loss over steps 900-999: 2.2345 at 1, 2.2042 at 5 | 5 |
| Effect of the module | bankless − empty table +0.0012 BPB: the margin against the bank is 0.0112 | - |
| Text against the table | mix − table −0.0183 BPB (fitted, half B −0.0177); top-1 +0.0044 | MIXED |
| Text against the bank | mix − bank −0.0108 BPB (fitted, half B −0.0123), margin 0.0112; top-1 +0.0038 | TIE |
| Memory | K2048: the table at 0.996, above 0.95. K16384: the bank at 0.0063 and the mix at 0.0107, under 0.05 | no book counts |
| Inert | table output at zero in the mix: BPB 3.0094 (+2.0987), every K book at 0 | works |
| Verdict | MIXED against the table, TIE against the bank | **BETTER THAN THE TABLE ONLY** |

## 3. Readings

**D-R stage 2.** The three arms ran stage 2 with the same settings, 5,500 steps each.

| | Bank | 2-bit table | Mix |
|---|---|---|---|
| EX: apply a function known only from examples, on held-out digits | 0.161 | 0.073 | **0.002** |
| DEMO: apply a function given by a definition and examples | 0.189 | 0.083 | 0.001 |
| Recall of the definition among definitions, as in training (the label), DEMO / UNDEMO | 1.000 / 0.992 | 0.996 / 0.988 | 0.973 / 0.977 |
| Recall of the definition among use lines (a reading), DEMO / UNDEMO | 0.934 / 0.957 | **0.184 / 0.164** | 0.922 / 0.938 |
| Explicit twin (the rule written in the call) | 0.999 | 0.989 | 0.998 |
| Seen-output share, EX (about 0.5 by chance) | 0.232 | 0.287 | **0.633** |
| BPB after stage 2 | 0.9595 | 0.9642 | 0.9444 |

- **EX:** mix − bank −0.159 (−10.1 SE); mix − table −0.071 (−6.6 SE).
- **The EX of the mix is 0.000 at every curve point of stage 2** (steps 0 to 5,000). Its digits stay at 0.09-0.22,
  while the bank's rise to 0.57-0.71.
- **The seen-output share** above chance is the instrument's signature of a pair memoriser (`sc_dr2_books`): on the
  held-out inputs, the mix answers with digits already seen with that name at that position.
- **Stage 1 (affine):** bank 0.975, table 0.980, mix 0.981.

**Other readings:**
- **Equal hours:**
  - the mix at step 6,000 (~3.4 h) has a curve BPB of 1.0330, against the table's 0.8584 at the end of its 3.4 h;
  - from step 6,000 to the end, the table gains 0.1756.
- **Bank against no bank:** bankless − bank +0.0456 BPB, top-1 −0.0129, at the same active parameters and tokens.
  This is a reading for (c) of the [finish line](F6_ARRIVO.md), not a rule.
- **The gate:**
  - in the mix, module 1 mean 0.152 (0.3% of the positions above 0.5) and module 4 mean 0.190 (2.3%);
  - in the table arm, 0.238 and 0.306.
- **Collisions at 24,068 rows** (`sc6_collisions.py`, one head, the first 60 M tokens):
  - 72% of the 2-gram occurrences and 36% of the 3-gram ones fall in a row where their n-gram is the most frequent;
  - at 92 thousand rows, 86% and 51%; the same script reproduces them;
  - lower, as predicted (§5).
- **The CPU read of the table:** not measured yet. It is §3 step 1 of the protocol and needs an idle PC.

## 4. What it says and what it does not

- **It says:**
  - at D256 and 24.6%, the mix is the best of the three on text: it clears the margin against the table and stays
    inside it against the bank;
  - all three arms recall the definitions by name among definitions, as in training (0.97-1.00);
  - the mix keeps the bank's recall among use lines and loses the bank's application from examples, with the signature
    of a pair memoriser;
  - the table alone induces less than the bank (EX 0.073 against 0.161, −4.6 SE) and recalls among use lines at 0.18;
  - the bank is the only arm that keeps the text, the application from examples and the recall in both contexts.
- **The predictions of §6:**
  - text TIE against the better arm: held;
  - no K book counts: held;
  - BETTER THAN BOTH, about 1 in 5: not this outcome.
- **It does not say:**
  - anything across seeds or shares: one seed per arm, and one point of the U;
  - why the mix memorises: the reading gives the signature, not the cause;
  - anything on the CPU or at the phase 6 size;
  - anything on memory: the K books are saturated at D256.

## 5. Action (protocol §6) and recommendation

- **The choice goes back to the user.** The registered actions cover only BETTER THAN BOTH and EQUAL TO THE TABLE.
- **Recommendation: phase 6 with the bank alone, as the finish line is written.**
  - On text, the mix's lead over the bank is inside the margin, and the mix loses EX (0.002 against 0.161).
  - The table alone induces less (EX 0.073 against 0.161) and recalls among use lines at 0.18 against 0.93.
  - The bank keeps (a)-(c) and D-M as written, and the engine needs no table path.
- **What it gives up:**
  - the table's 5 times shorter step (at equal hours the table leads by 0.17 in curve BPB);
  - the table's lead on the K books, which here do not count.
- **Decision, 2026-12-29: phase 6 with the bank alone.** Seed 1 of stage 2 for the table and the mix:
  [F6_MIXED_EM1](F6_MIXED_EM1.md).
- **What would refute it:** in the D-R stages at the phase 6 size, the bank's EX and its recall among use lines
  falling to the table's level. Then the bank would keep nothing over the table and would cost 5 times its step.

**Correction, 2026-12-29.** The first version of this page (`ddf7258`) gave the recall among use lines as "the recall
of the definition by name". The label of F6_CORES §4 is the recall among definitions, as in training: there the three
arms are at 0.97-1.00. The table's 0.18 is the recall among use lines.
