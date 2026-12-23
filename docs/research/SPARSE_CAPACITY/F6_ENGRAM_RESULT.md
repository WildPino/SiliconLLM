# F6: the bank against an Engram-style table at D256 (result)

2026-12-23. Protocol [F6_ENGRAM_PROTOCOL](F6_ENGRAM_PROTOCOL.md), prediction (d) of the [finish line](F6_ARRIVO.md).
Chain `sc6_engram_chain.py` at `9244af7`; the empty table ran at `44ae949`, which changes only documents and
`scripts/make_bank_chart.py` (no hashed source). Verdict `sc6_verdict.py --engram`, in
`results/sparse_capacity/f6e_verdict.json`. Scope: D256, code, V = 2,048, pure table.

**Outcome: AGAINST.** On text the two arms are tied (R1 TIE). On memory the table wins on both phone books (R2
TABLE). The table works (rule 5) and the parity holds (rule 1). The table stores 8 bits per value against the bank's 2
bits per weight: at equal parameters it takes ~3.8 times the bytes. By §6 of the protocol the next step is the
equal-bytes cell.

## 1. The three arms

Same core (hybrid), same 240 M tokens, seed 0. BPB and top-1 on the val (1,999,872 tokens).

| Arm | BPB | Top-1 | K256 | K2048 | K16384 | Explicit (phase 4) | Step (dry) | Train hours |
|---|---|---|---|---|---|---|---|---|
| bank (e2k, F6_CORES) | 0.9215 | 0.6449 | 1.000 | 0.923 | 0.0063 | 0.868 | 2.03 s | 41.5 |
| table (FP8) | 0.9263 | 0.6452 | 1.000 | 1.000 | 0.0774 | 0.864 | 0.40 s | 3.4 |
| empty table | 0.9659 | 0.6324 | 1.000 | 0.905 | 0.0017 | 0.764 | ~0.40 s | 3.3 |

- **The bank's 41.5 h** were measured with the block lever. At the 2.03 s step of the fused scan the same run would
  take ~16.5 h (29,296 steps; estimate from the dry).
- **The empty table** is the bankless model with the module's 0.53 M extra active parameters.

## 2. The rules

- **Rule 1, parity of the fused scan.**
  - The check: +0.0027 BPB at step 2,000 and +0.0002 at 4,000; on the paired losses a mean of −0.0040 and a drift
    of +0.0011.
  - On the final checkpoints: bank BPB −0.000012 with gradient cosine 0.99958; table −0.000001 with 0.99978.
  - PASS.
- **Rule 2, pilot:** multiplier 5 (mean loss of steps 900-999: 2.1907 against 2.2167 for 1). The table run had no
  loss spike.
- **R1, text:** table − bank = +0.0047 BPB, below δ = 0.010. TIE.
  - The fitted temperature is 1.0 for every arm; on half B the gap is +0.0028.
  - Top-1, bank − table: −0.0003.
- **R2, memory:** bank − table = −0.0771 on K2048 (−13.1 SE) and −0.0710 on K16384 (−16.3 SE). Both count, both
  for the table. TABLE.
- **Rule 5, does the table work:** over the empty table, +0.0397 BPB, K2048 +0.0947 (14.6 SE), K16384 +0.0757
  (17.9 SE). It works.
- **Verdict:** R1 is TIE, so R2 decides: **AGAINST.** Bits per parameter: bank 2 bits stored per weight (~25 MB);
  table 8 bits per value plus a scale per row (~94 MB).

## 3. Readings (not gates)

- **The table read in ternary:** BPB 1.0109, against 0.9263 in FP8 (+0.085). **With its output at zero:** 2.1341.
  The trained model leans on the table, and the table needs its bits after training.
- **The gate:** block 1 mean 0.187, share above 0.5 of 0.1%; block 4 mean 0.274, share 5.7%. The empty table: 0.180
  and 0.215, share 0.
- **Gain over the bankless model (empty table):** bank +0.0444 BPB, table +0.0397.
- **Stage 2 (D-R), with the labels of `dr_core`:**

| | Explicit aff | EX on new digits | EX, margin over the control | Recall in use lines | Definitions held |
|---|---|---|---|---|---|
| bank | 0.973 | 0.161 | +0.138 (8.8 SE): yes | 0.957 | 0.992 |
| table | 0.989 | 0.061 | +0.037 (4.2 SE): no | 0.766 | 0.988 |

  - EX, bank − table: +0.101 (5.6 SE). The bank induces from examples; the table does not.
  - In both arms the application of a named definition is NOT MEASURABLE (the DEMO gate fails), as in F6_CORES.

## 4. What it says

- At D256 on code, at equal parameters, a pure Engram-style table that takes all the sparse capacity ties with the
  bank on text. It remembers more phone-book entries: K2048 1.000 against 0.923, K16384 0.077 against 0.006.
- Its training step on the GPU is ~5 times shorter (0.40 s against 2.03 s).
- It does this with ~3.8 times the bytes: read in ternary after training, it loses 0.085 BPB.
- The bank keeps the induction from examples (EX 0.161 against 0.061). This is a reading, not a gate.
- **It does not say anything about:**
  - equal bytes;
  - the scale of the thesis, English text or a larger vocabulary;
  - a bank plus table mix (the U of the paper, §3.1);
  - the CPU speed of the table.

## 5. Recommendation

**The equal-bytes cell (§6 of the protocol), before the phase 6 protocol.** Its first form is the one in the
2026-12-23 additions of [LITERATURE](LITERATURE.md): the same table with the same rows, trained at 2 bits per value as
the bank is trained (ternary codes with the straight-through gradient). Its codes take ~23.5 MB against the bank's
~25 MB; the page of the cell fixes the scales so that the bytes, scales included, do not exceed the bank's.

- **The cell:** one text run with the phone books, ~3.5 h, against the same bank run, under the rules of §4 of the
  protocol. The stages of D-R are not repeated: D-R is a reading (PLAN, phase 6).
- **If the bank wins against it,** the FP8 table with ~25 M parameters of the protocol's §6 follows, ~3.5 h.
- **What changes:**
  - the bank wins against both forms: (d) SHOWN, with the scope "equal bytes";
  - TIE or AGAINST in either form: (d) is written as against in the finish line, with its scope, and the use of a
    table in phase 6 goes back to the user.
- **What would refute the recommendation:** a 2-bit table that is INERT by rule 5 (less than 0.006 BPB over the empty
  table and no phone book up). The 2-bit form would then not be a working table, and the FP8 form with ~25 M
  parameters would be the only equal-bytes form.
