# Stage 3, first test (S3A): sx19 with the exact slot read from a 3-bit copy. RESULT

2026-11-29. Protocol: `S3A_SLOT_COPY_3BIT_PROTOCOL_20261128.md` (`7eaa9dd`). CPU only.

Records:
- `benchmarks/stage3/results/s3a_export.json`, `s3a_run.json` and `s3a_verdict.json`;
- the residual's weight-level gate in `s3a_residual_gate.json`.

## Outcome

The cell is **valid**:
- **Export:** every control passed.
  - The imatrix arrived.
  - Every block of 32 holds at most 8 values.
  - The container's error is at most 0.12% of the copy's own.
  - The selftest passed 17 of 17, including both planted controls on the real files.
- **Panels:** all COMPLETE, and every MIX line confirms the slot in 19 layers read from the copy.

| Arm | Δ vs ref [CI95] | Label | Recall vs ref | Chat (ref 28) | nq | tqa | gsm8k | arc | mmlu |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ref | | | | 28 | 29.0 | 48.7 | 81.0 | 53.2 | 49.3 |
| e2e_rowx | −5.16 [−8.61, −1.77] | UNDECIDED | −12.83 | 28 | 16.3 | 35.7 | 77.0 | 54.5 | 46.7 |
| sx19, stored copy | −2.48 [−6.10, +1.20] | UNDECIDED | −7.58 | 26 | 22.8 | 39.7 | 85.0 | 55.5 | 48.2 |
| **sx3, IQ3_KS copy** | **−4.29 [−7.81, −0.78]** | **UNDECIDED** | **−9.25** | **25** | 21.2 | 38.0 | 81.0 | 55.3 | 47.4 |

- **The slot kept,** sx3 − sx19 on recall: −1.67 [−3.17, −0.17], **NOT SHOWN** against −2.63. On all panels it is −1.81 [−4.44, +0.70].
- **The slot on the stack,** sx3 − e2e_rowx on recall: +3.58 [+1.83, +5.33], **PAYS**. That is 68% of the stored copy's +5.25.
- **sx3:** UNDECIDED, with the chat gate passing (25, no degenerate answers). On flash's desk it is 66.50 GB and 44.47 ms (22.49 tok/s), 3.98 ms over the line.
- **The copy's weight error,** relative to BF16: IQ3_KS 0.0235, against P0's 0.0045 (5.3 times).
- **Predictions:**

  | Prediction | Outcome |
  | --- | --- |
  | Slot kept: KEEPS 50% | miss: NOT SHOWN (35%) |
  | sx3 − sx19 on recall, −2.5 to 0 | hit (−1.67) |
  | Slot on the stack PAYS 75% | hit |
  | sx3 Δ −2.5 to −5.5, UNDECIDED 75% | hit |
  | IQ3_KS's error 3 to 6 times P0's | hit (5.3) |

**What it says.**
- **The 3-bit copy keeps two thirds of the slot's recall.** It costs the rest with confidence: the upper end is −0.17.
- **Per ms of slot it is the most efficient form measured:** 2.52 recall points per ms, against sx19's 1.34.
- **sx3 against e2e_rowx:** it beats e2e_rowx by 0.87 points overall and 3.58 on recall, for 1.42 ms, and it fits the machine's RAM.

## The registered next step: the residual copy, and its weight-level gate

The registered row is NOT SHOWN, so the residual copy comes before any fallback. Its gate compares imatrix-weighted weight error on mini's routed experts: 8 per tensor, all 57 tensors of layers 1-19, the same seed for every form (`s3a_residual_gate.py`).

| Copy the slot reads | Bits read per weight | Weighted error | Unweighted | Gate (below IQ3_KS) |
| --- | ---: | ---: | ---: | --- |
| Parent alone (e2e_rowx's bal) | 2.00 | 0.1310 | 0.1265 | |
| P0, stored Q4_K_M | 4.83 | 0.0018 | 0.0044 | |
| IQ3_KS (this cell) | 3.19 | 0.0191 | 0.0236 | |
| R-add-256: bal + 2-bit residual, scale per 256 | 4.06 | 0.0192 | 0.0198 | fails |
| R-add-32: bal + 2-bit residual, scale per 32 | 4.50 | 0.0137 | 0.0165 | passes |
| **R-split: bal + 2 bits splitting each level per row (Any-Precision's form)** | **4.25** | **0.0090** | **0.0105** | **passes** |

- **R-split halves IQ3_KS's weighted error, with fewer bits read than R-add-32.**
- **Failures 2 and 3 of the protocol showed.** The additive residual with one scale per 256 does no better than IQ3_KS. R-split gives every parent level of every row its own centroids, as Any-Precision does, and it does best.
- **0.11% of the parent's weights sit in bal's zero or exception blocks.** They keep their own code as the bin.

**R-split on flash's desk** (rows of 4,096 and 1,024, so the table costs 0.125 bpw):
- the residual is 2.125 bpw, 26.53 GB, for a total of **53.21 GB**;
- the slot costs **3.24 ms**, so the sx19 form is 46.29 ms, 5.80 over the line.

It buys RAM, not speed: 1.82 ms more than IQ3_KS. Reading bal plus R-split's table needs a kernel nobody has written, and stage 1 decided on no kernel of our own. Its adoption would reopen that decision. A quality cell does not need the kernel, since a Q8_0 container holds its values.

## Recommendation

**Run the registered residual cell with R-split (S3B):** sx19 with the slot read from bal plus R-split, on the same panels and lines as S3A, CPU only. The question is whether halving the copy's error brings back the third of the slot's recall IQ3_KS lost.

If it KEEPS, the recipe has to choose between two copies:
- R-split: more recall, 53.2 GB and 3.24 ms, plus a kernel of our own;
- IQ3_KS: 68% of the recall, 66.5 GB and 1.42 ms, on ik's kernels.

**What would refute it:** R-split not KEEPS. Then no copy form tried keeps the slot's recall below stored bytes.

The fallback is then sx3, not e2e_rowx as registered: sx3 did not exist when the protocol was written, and it beats e2e_rowx on the panels and fits in RAM for 1.42 ms.
