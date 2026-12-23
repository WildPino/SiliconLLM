# F6_ENGRAM, amendment 1: the equal-bytes cell (protocol)

2026-12-23. The action of §6 of the [protocol](F6_ENGRAM_PROTOCOL.md) after the result AGAINST at equal parameters
([F6_ENGRAM_RESULT](F6_ENGRAM_RESULT.md) §5): the same cell at equal bytes, before the phase 6 protocol. This is the
first form named in the 2026-12-23 additions of [LITERATURE](LITERATURE.md): the same table, trained at 2 bits.

**Line on the thesis.** The same as the protocol: a comparison test at D256, on code, with V = 2,048. It says whether
the bank holds against a table that stores no more bytes than the bank. Budget: ~4 h of GPU. That is under 10 h, with
no new metric, so there is no reviewer.

## 1. The arm

- **`hybrid_engram2`:** the table arm of F6_ENGRAM, with the rows trained in ternary.
  - It uses the bank's quantizer (`sc2_model.w_q`): an absmean scale per row and the straight-through gradient. Here
    a row is 32 values.
  - The rest is unchanged: 91,948 rows per head, the projections, the gate, the convolution, the blocks (1 and 4), the
    init, the data and their order, lr 3e-3, seed 0, 240 M tokens.
- **Bytes as stored** (`sc6_engram.bytes_equal`, selftest):

| | Code bits | Scales |
|---|---|---|
| 2-bit table | 94,140,416 values x 2 bits = 23.54 MB | 2,941,888, one per row of 32 |
| e2k bank | 100,663,296 weights x 2 bits = 25.17 MB | 4,456,448: per row of D for gate and up, per row of h = 8 for down |

  With the same scale format, the table stores fewer bytes on both counts.
- **Why it trains in that format:** the FP8 table read in ternary after training lost 0.085 BPB (result §3).
- **The dry** (2026-12-23, outside the results): step 0.40 s, rows moved 0.52 of the first table, the storage printed
  by the CONFIG from the model.

## 2. Chain (`sc6_bytes_chain.py`) and costs

| Step | What | Hours |
|---|---|---|
| 0 | selftests: `sc6_engram` 19/19, with the planted control of the 2-bit table; `sc6_verdict` 40/40 | 0.1 |
| 1 | pilot of the table multiplier, 1 and 5, 1,000 steps each (rule 2) | 0.3 |
| 2 | dry (30 steps; it refuses if the rows do not move) and text run; a loss spike reruns it once at the other multiplier (`_fb`) | 3.4 |
| 3 | fused/lever parity on its final checkpoint (rule 1c) | 0.1 |
| 4 | `sc6_verdict --engram-bytes` | - |

- **Reused from F6_ENGRAM:** the bank run, the empty table and the parity of the bank's checkpoint.
- **Not repeated:** rules 1a and 1b, the check of the fused scan (PASS, result §2). The scan code has not changed.

## 3. Rules

They are those of §4 of the protocol, unchanged, with the 2-bit table in place of the FP8 one:
- rule 1c, the parity on its checkpoint;
- rule 2, the pilot;
- R1, text: δ = 0.010, the temperature on half B, the top-1 guard;
- R2, memory: K2048 and K16384;
- rule 5, inert against the same empty table;
- rule 6, the verdict; R1 decides when R1 and R2 disagree.

The labels are SHOWN IN THE 2-BIT FORM, AGAINST AT EQUAL BYTES, TIE AT EQUAL BYTES and NOT DECIDED.

**Readings:** top-1, K256, the explicit probe, the table output at zero, the gate, the hours and the step.

## 4. Controls

- **Planted (selftest):** with the 2-bit table the module learns the trigram rule (1.000), as it does in FP8.
- **In the trainer:**
  - the storage printed from the model (`CONFIG engram.storage`);
  - the lr multiplier of the table group checked at the first step;
  - the dry that refuses if the rows do not move.
- **Regression:** `sc6_verdict --engram` on the F6_ENGRAM results gives the same verdict after the changes.

## 5. Predictions and what changes

- **R1:** TIE. **R2:** I cannot predict it; the 2-bit table should lose part of its lead on K. **INERT:** ~1 in 5.

| Outcome | Action |
|---|---|
| **SHOWN IN THE 2-BIT FORM** | the FP8 table with ~25 M parameters (§6 of the protocol), ~3.5 h. If the bank wins that too, (d) is SHOWN with the scope "equal bytes" |
| **AGAINST AT EQUAL BYTES** | (d) is written as against in the finish line, with its scope. The page of the mixed cell (core, bank and table) goes to the user; it runs only with the user's go |
| **TIE AT EQUAL BYTES** | (d) is written as a tie at equal bytes; the mixed cell does not run |
| **NOT DECIDED** (inert 2-bit table) | the FP8 table with ~25 M parameters is the equal-bytes form, ~3.5 h |

## 6. What it removes

| Element | Here | Why |
|---|---|---|
| Stages 1 and 2 of D-R for the 2-bit table | no | D-R is a reading (PLAN, phase 6); R1 and R2 come from the text run |
| A table with 4 levels in 2 bits | ternary in 2 bits | The bank's format: the same quantizer and the same stored bits per value. With 4 levels the table would hold more per byte than the bank's codes |
| The check of the fused scan (rules 1a, 1b) | not repeated | PASS in F6_ENGRAM, with the same code; the scan does not touch the table |
| A new empty table | no | The control carries no n-gram information: the format of its single row per head does not change what it controls |
| The scale format | counted, not chosen | The cell trains; the bytes are compared on the stored format, counted the same way for the bank |
| A second seed | no | As in the protocol |
