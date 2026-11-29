# Stage 3, second test (S3B): sx19 with the exact slot read from bal plus an R-split residual. RESULT

2026-11-29. Protocol: `S3B_SLOT_COPY_RESIDUAL_PROTOCOL_20261129.md` (`73e97e3`, fixes `94ec416` and `2d1c0fa`). CPU only.

Records:
- `benchmarks/stage3/results/s3b_export.json`, with the first, VOID export kept in `s3b_export_void1.json`;
- `s3b_run.json` and `s3b_verdict.json`.

## Outcome

The cell is **valid**:
- **Export:** every control passed on the rebuilt copy.
  - It equals the gate's k-means bit for bit.
  - The gate reproduced at 0.00905 against 0.00902.
  - Every bal block of 32 holds at most 16 values.
  - The container's error is 0.27% of R-split's own.
  - Every other tensor is untouched.
  - Both planted controls failed as they should.
- **Panels:** all COMPLETE, and every MIX line confirms the slot in 19 layers read from the copy.

| Arm | Δ vs ref [CI95] | Label | Recall vs ref | Chat (ref 28) | nq | tqa | gsm8k | arc | mmlu | Flash desk |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ref | | | | 28 | 29.0 | 48.7 | 81.0 | 53.2 | 49.3 | |
| e2e_rowx | −5.16 [−8.61, −1.77] | UNDECIDED | −12.83 | 28 | 16.3 | 35.7 | 77.0 | 54.5 | 46.7 | 26.7 GB, 43.05 ms |
| sx19, stored copy | −2.48 [−6.10, +1.20] | UNDECIDED | −7.58 | 26 | 22.8 | 39.7 | 85.0 | 55.5 | 48.2 | 87.0 GB, 46.97 ms |
| sx3, IQ3_KS copy | −4.29 [−7.81, −0.78] | UNDECIDED | −9.25 | 25 | 21.2 | 38.0 | 81.0 | 55.3 | 47.4 | 66.5 GB, 44.47 ms |
| **sxr, bal + R-split** | **−5.25 [−8.78, −1.74]** | **UNDECIDED, chat gate fails** | **−8.67** | **23** | 21.5 | 38.8 | 77.0 | 56.0 | 48.8 | 53.2 GB, 46.29 ms |

- **The slot kept,** sxr − sx19 on recall: −1.08 [−2.50, +0.33], **KEEPS** against −2.63. On all panels it is −2.77 [−5.59, +0.02].
- **The slot on the stack,** sxr − e2e_rowx on recall: +4.17 [+2.42, +5.92], **PAYS**. That is 79% of the stored copy's +5.25.
- **Over sx3,** reported: recall +0.58 [−0.83, +2.08], and all panels −0.96 [−3.48, +1.51].
- **sxr:** UNDECIDED. Its chat falls to 23 passes, under the gate's 24.
- **Predictions:**

  | Prediction | Outcome |
  | --- | --- |
  | KEEPS 55% | hit |
  | sxr − sx19 on recall, −1.5 to +0.5 | hit (−1.08) |
  | sxr − sx3 on recall, 0 to +2 | hit (+0.58) |
  | sxr Δ −2.5 to −5 | miss by 0.25, worse |
  | UNDECIDED 75% | hit |

**What it says.**
- **Recall:** halving the copy's weight error (0.0090 against IQ3_KS's 0.0191) buys about half a recall point over sx3, inside the noise. It also clears the kept line, where sx3 fell 0.54 short.
- **Everything else:** it buys nothing, and the point estimates go the other way: gsm8k 77 against 81, and chat 23 against 25. Neither difference is separated from noise. The chat panel has 40 items, and the seed gap is 1.9 points.
- **The weight metric:** weight error ranked the copies correctly on recall, but did not predict the panels. A lower weight error does not order these copies on quality.

**The registered row is KEEPS:** the recipe chooses between the two copies.

| | sx3, IQ3_KS | sxr, bal + R-split |
| --- | --- | --- |
| Quality on mini | −4.29, chat 25 (gate passes) | −5.25, chat 23 (gate fails) |
| Recall vs ref | −9.25 | −8.67 |
| RAM on flash | 66.5 GB | 53.2 GB |
| ms on flash's desk | 44.47 (slot 1.42) | 46.29 (slot 3.24) |
| Kernel | ik's IQ3_KS | none exists: bal plus a per-row table, ours |

## Recommendation

**The slot's copy is IQ3_KS (sx3), and stage 3 moves to speed: ik's flash attention ported into the engine and timed there.**
- **What R-split adds:** 0.58 recall points, inside the noise. It fails the chat gate.
- **What it costs:** 1.82 ms more per token, and a kernel of our own that stage 1 ruled out.
- **Where it wins:** RAM, 53.2 GB against 66.5, and both fit in 72.
- **The gap left to the line:** 3.98 ms, against 5.80 with R-split.

**What would refute it:** a seed or a larger chat panel showing sxr's chat at or above sx3's while its recall lead holds. Then R-split's recall would come at no visible quality cost, and its 1.82 ms and its kernel would be the only price.
