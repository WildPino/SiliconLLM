# Stage 3, third test (S3C): ik's flash attention inside the engine. RESULT

2026-12-07. Protocol: `S3C_IK_ATTENTION_IN_ENGINE_PROTOCOL_20261129.md` (`e53b3f2`), amendment 1 (`99ea11d`), queued run (`2d8f9b5`).

Records:
- `benchmarks/stage3/results/s3c_cells.json` and `s3c_verdict.json`;
- `s3c_parity.json`, with the first parity, VOID, kept in `s3c_parity_void1.json`.

## Outcome

**The cell is valid.**
- **The run:**
  - it queued behind the Sparse Capacity chain and started on an empty booking table, 2026-12-07 16:30;
  - pre-flight was admissible;
  - all 12 processes were OK, with foreign load 1.5-3.1%.
- **The checks:**
  - the engine's own attention: rel_err 0.000000;
  - ik's in the engine: 0.0027;
  - wrong KV head: 1.42.
- **Context:** the time moves with it, 1.41 ms at 512 against 5.57 at 2048.
- **Mini's parity, amendment 1** (documents 7-12, 13,725 positions): top-1 disagreement 3.12% against A3's 8.20%, mean NLL +0.0014 nats.

| Arm | ms, median of 3 rounds | min..max |
| --- | ---: | --- |
| **eng_ik:** ik's kernel in the engine's pool | **5.57** | 5.43..5.61 |
| ggml_ik: ik's kernel in ggml's pool (the desk's 5.95) | 5.85 | 5.79..5.90 |
| eng_own: the engine's own attention, corrected | 14.38 | 14.31..14.43 |
| eng_ik at context 512 | 1.41 | 1.38..1.44 |

- **PORT HOLDS:** eng_ik / ggml_ik = **0.95**, against 1.10. In the engine's pool, ik's kernel is 5% faster than in ggml's.
- **The desk's row moves:** 5.95 → 5.57, so −0.38 ms. **sx3's form on flash's desk: 44.08 ms (22.68 tok/s), 3.59 ms over the 40.49 line,** against 44.47 and 3.98.
- **The engine's own attention:**
  - corrected, it takes 14.38 ms at flash's shape, 2.58 times ik's;
  - stage 2's 11.67 was timed on the code that overflowed;
  - the engine now takes ik's path for a q8_0 cache.
- **Predictions:**

  | Prediction | Outcome |
  | --- | --- |
  | eng_ik 5.5-7.0 | hit (5.57) |
  | HOLDS 70% | hit |
  | eng_own 9-13 | miss (14.38) |
  | Parity: top-1 ≥ 0.99 | miss, 0.969, under amendment 1's line |
  | Parity: NLL within 0.003 | hit (+0.0014) |

**What it says.**
- **The first desk row is measured in the engine, and it held.** ggml's thread pool was not where ik's speed came from.
- **The kernel's numerics differ from the engine's f32 attention** by about as much as llama.cpp differs from itself between builds. Mean NLL is unchanged.
- **The gap to the line is 3.59 ms,** and most of the 44.08 ms is still a sum of desk rows. The largest is the routed experts at 13.77 ms. No 2-bit layout of bal has run yet; the panels read bal's values in a Q4_0 container.

## Recommendation

**Stage 3's next approved step: expert reuse between tokens and the cost of a two-token step, for speculative decoding.**
- **Reuse:** from mini's routing at k = 4, the share of a token's experts already read for the token before. This needs CPU only.
- **The two-token step:** the engine's forward on two tokens at flash's shape against one. That needs an idle machine.
- **What they decide:** together they set the acceptance a draft must reach (`s2_close_desk.json`, MTP rows), which says whether speculation can pay for the 3.59 ms.

**What would refute it:** reuse near the random level and a two-token step near twice one. Speculation on a CPU MoE would then cost what it saves. The remaining ms would have to come from the desk rows themselves, starting with the routed experts' 2-bit layout.
