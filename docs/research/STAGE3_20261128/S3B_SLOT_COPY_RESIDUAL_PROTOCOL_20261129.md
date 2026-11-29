# Stage 3, second test (S3B): sx19 with the exact slot read from bal plus an R-split residual. PROTOCOL

2026-11-29. This is S3A's registered next step for NOT SHOWN (`S3A_SLOT_COPY_3BIT_RESULT_20261129.md`). S3A's protocol (`7eaa9dd`) holds the literature (Any-Precision, Matryoshka, BitStack), the four failure modes and the desk. The weight-level gate passed, and R-split was the best form. CPU only, no training, Ling-mini.

## Arm (`benchmarks/stage3/s3b_split.py`)

**sxr** is e2e_rowx's file unchanged, with the top slot exact in layers 1-19. The slot reads a copy whose values are e2e_rowx's own bal codes refined by R-split.
- **How R-split refines:** for every row and every parent level, 4 centroids in units of the parent block's d, fitted by imatrix-weighted 1-D k-means.
- **What it costs:** an fp16 table of 16 values per row, and 2 more bits per weight.
- **Where the values sit:** in a Q8_0 container on the SSD, written over a copy of S3A's container, so names, shapes and types are the same.
- **Panels and slot:** as sx19 and sx3.

**Export controls** (all must pass, or the cell is VOID before any panel):
- **Same as the gate:** the export's faster k-means, which assigns by midpoints of the sorted centroids, equals the gate's `r_split` on 8 experts (≤ 1e-6 of the scale). It measured 0 difference, at 1.6 s per expert against 4.0.
- **The gate reproduced:** on the gate's sample and seed, the container's weighted error is within 2% of the gate's 0.00902.
- **Structure:** every bal block of 32 holds at most 16 values. bal's zero and exception blocks (0.11%) keep their own codes as bins.
- **The container:** Q8_0's error is at most 1% of R-split's own.
- **Untouched:** every other tensor equals S3A's container byte for byte.
- **Planted:**
  - the BF16 source must fail the structure check;
  - S3A's IQ3_KS values must fail "the gate reproduced".

## Lines (`s3b_split.py verdict`; paired bootstrap, stage 1's seed and draws)

- **The slot kept,** sxr − sx19 on recall, against half the slot's gain (5.25 / 2):
  - **KEEPS** if the lower end is ≥ −2.63;
  - **LOSES** if the upper end is < −2.63;
  - **NOT SHOWN** otherwise.
- **The slot on the stack,** sxr − e2e_rowx on recall: PAYS, COSTS, or NOT SHOWN.
- **Reported:**
  - sxr − sx3 on recall and on all panels, which says what halving the copy's error buys;
  - sxr's stage-1 label and chat gate.
- **Desk (flash):** 53.21 GB and 46.29 ms (slot 3.24 ms, 5.80 over the line).
- **VOID:** as S3A.
- **Selftest:** PASS, 8 cases. They cover:
  - the kept labels and VOID;
  - the slot on the stack;
  - the chat gate;
  - the desk;
  - the fast k-means against the gate's.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| KEEPS | The recipe has two copies to choose from, and the choice is the user's. R-split gives more recall at 53.2 GB and 3.24 ms, plus a kernel of our own (stage 1's "no kernel of ours" reopened). IQ3_KS gives 68% of the recall at 66.5 GB and 1.42 ms, on ik's kernels. |
| NOT SHOWN or LOSES | No copy form tried keeps the slot's recall below stored bytes. The recipe's slot copy is IQ3_KS (sx3: −4.29, PAYS +3.58, 1.42 ms), and the work goes to speed: ik's attention in the engine. |

## Predictions

| Line | Prediction |
| --- | --- |
| The slot kept | KEEPS 55%, NOT SHOWN 35%, LOSES 10%; sxr − sx19 on recall −1.5 to +0.5 |
| sxr − sx3 on recall | +0 to +2 |
| sxr | Δ −2.5 to −5; UNDECIDED 75% |

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| Kernel | R-split's values in a Q8_0 container | No kernel reads bal plus a per-row table. A quality cell does not need one, and the container's error is checked. |
| R-add-32 | Not run | It passed the gate, but with 1.5 times R-split's error at more bits (4.50 against 4.25). |
| Refit of the parent | None | The parent is e2e_rowx's trained bal, fixed. That is the design as asked: the correction sits over the codes already in RAM. |
| Seeds, model | One, mini | As S3A. |

**Cost:**
- export about 1.5 h (R-split on 14,592 experts in 6 processes, then the controls);
- panels about 4.5 h of CPU;
- no GPU.

**Code:** `benchmarks/stage3/s3b_split.py` (`python -I benchmarks/stage3/s3b_split.py chain`).

**Fix during the run (2026-11-29).**
- **What happened:** the export wrote all 57 tensors and flushed them, then stopped on the last rename. The GGUF reader's memory maps still held the file open, which Windows refuses.
- **The fix:** the code now drops those references before the rename. The completed file was moved into place by hand, and the chain resumes at the controls.
- **Why that is safe:** "the gate reproduced" samples every tensor, so a tensor not written would fail it. No line, arm or control changes.

**VOID, first export (2026-11-29), kept in `s3b_export_void1.json`.**
- **What failed:** "same as the gate". The faster k-means differed from the gate's by up to 9.6% of the scale. Every other control passed: the gate reproduced at 0.00905 against 0.00902, with structure, container and untouched all good.
- **The cause:** in 2-5 rows of 2,048 in `ffn_down`, some imatrix columns weigh zero, so a centroid can sit empty. Sorting the centroids then reached a different, equally valid solution.
- **The fix:** the export's k-means now keeps the gate's unsorted centroids and its first-index nearest assignment, and only computes the weighted masks once per level. It equals the gate bit for bit on the seven experts that differed, and the selftest now asks for exact equality.
- **The run:** the copy is rebuilt from scratch. No line, arm or threshold changes.
