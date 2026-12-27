# F6_ENGRAM, amendment 1: the equal-bytes cell (result)

2026-12-27. Protocol: [F6_ENGRAM_EM1](F6_ENGRAM_EM1.md). Chain `sc6_bytes_chain.py`, 2026-12-23 21:52 to 2026-12-24
01:37, without stops (`results/sparse_capacity/f6b_chain.jsonl`). Verdict: `sc6_verdict --engram-bytes`
(`f6e_bytes_verdict.json`).

**Outcome: AGAINST AT EQUAL BYTES.** At D256, on code, with V = 2,048, a table trained at 2 bits holds no more bytes
than the bank, ties it on text and beats it on the 2,048-entry phone book.

## 1. The arms

| Arm | BPB | Top-1 | K256 | K2048 | K16384 | Explicit | Step | Hours |
|---|---|---|---|---|---|---|---|---|
| bank (e2k, F6_CORES) | 0.9215 | 0.6449 | 1.000 | 0.923 | 0.0063 | 0.868 | 2.03 s | 41.5 |
| **2-bit table** (`hybrid_engram2`) | 0.9290 | 0.6443 | 1.000 | 0.996 | 0.0364 | 0.874 | 0.40 s | 3.4 |
| FP8 table (F6_ENGRAM, reading) | 0.9263 | 0.6452 | 1.000 | 1.000 | 0.0774 | 0.864 | 0.40 s | 3.4 |
| empty table (no memory) | 0.9659 | 0.6324 | 1.000 | 0.905 | 0.0017 | 0.764 | ~0.40 s | 3.3 |

- **Bytes as stored:** the 2-bit table has 23.54 MB of codes and 2,941,888 scales. The bank has 25.17 MB of codes and
  4,456,448 scales.
- **The bank's 41.5 h** were run with the scan lever. With the fused scan the same run takes ~16.5 h
  ([F6_ENGRAM_RESULT](F6_ENGRAM_RESULT.md) §1).

## 2. Rules

| Rule | Measured | Outcome |
|---|---|---|
| 1c, parity on the checkpoints | bank: BPB −0.000012, gradient cosine 0.99958. 2-bit table: −0.000023, 0.99970 | PASS |
| 2, pilot of the multiplier | mean loss over steps 900-999: 2.2221 at 1, 2.1933 at 5 | 5 |
| R1, text | table − bank +0.0075 BPB (fitted, half B +0.0054); top-1 bank − table +0.0006 | TIE |
| R2, memory | K2048 bank − table −0.0732 (−12.1 SE), counts. K16384 −0.0300 (−9.4 SE), under 0.05 | TABLE |
| 5, inert | over the empty table: K2048 +0.0908 (13.7 SE), K16384 +0.0347 (11.6 SE); BPB +0.0369 (the bank +0.0444) | works |
| 6, verdict | R1 TIE, R2 TABLE | **AGAINST AT EQUAL BYTES** |

## 3. Readings

- **The table read at zero:** BPB 1.9611. The model leans on the table.
- **The gate:** module 1 mean 0.238 (0.6% of the positions above 0.5), module 4 mean 0.306 (8.0%).
- **2 bits against FP8:** BPB +0.0027, K2048 0.996 against 1.000, K16384 0.036 against 0.077. Training at 2 bits keeps
  the text and the 2,048 book and halves the 16,384 book. The FP8 table read in ternary after training had lost
  0.085 BPB.

## 4. What it says and what it does not

- **It says:** at D256 the prediction (d) of the finish line is against at equal parameters and at equal bytes. The
  table stores fewer bytes than the bank, ties it on text and holds more facts. Its step is 5 times shorter.
- **It does not say:**
  - anything on the CPU: the table reads 32 scattered rows per token, and the C engine has no table path;
  - anything on reasoning or at the phase 6 sizes;
  - anything on induction from examples: EM1 ran no D-R stages for the 2-bit table. The bank induced
    (EX 0.161 against 0.061 for the FP8 table, F6_ENGRAM_RESULT §2);
  - anything across seeds: one seed per arm.

## 5. Action (EM1 §5)

- **(d)** is written as against in the [finish line](F6_ARRIVO.md), with its scope: D256, code, V = 2,048, equal
  parameters and equal bytes.
- **The page of the mixed cell** ([F6_MIXED_PROTOCOL](F6_MIXED_PROTOCOL.md)) went to the user and was given the go on
  2026-12-27. It asks whether a bank plus a table at 24.6% of the sparse parameters beats both alone. It runs the D-R
  stages for the 2-bit table, so EX gets its comparator.
