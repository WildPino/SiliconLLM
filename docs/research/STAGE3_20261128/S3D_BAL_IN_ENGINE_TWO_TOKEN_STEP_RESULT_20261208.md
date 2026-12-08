# Stage 3, fourth test (S3D): bal in the engine, reuse, the two-token step. RESULT

2026-12-08. Protocol: `S3D_BAL_IN_ENGINE_TWO_TOKEN_STEP_PROTOCOL_20261207.md` (`d3b7f6d`).

Records in `benchmarks/stage3/results/`:
- part 1: `s3d_convert_{q8,tq2}.json`, `s3d_parity.json`, `s3d_parity_planted.json`;
- part 2: `s3d_reuse.json`, `s3d_reuse_run.json`;
- part 3: `s3d_cells.json` and `s3d_verdict.json`;
- the four VOID sessions: `s3d_cells_void{1..4}.json` and `s3d_verdict_void{1..4}.json`;
- the valid session's first verdict, VOID on a naming bug: `s3d_verdict_namebug.json`.

## Outcome: ROW HOLDS; SPECULATION CAN REACH THE LINE

**Part 1, bal in the engine: PASS.**
- **Parity:** mini against its 8-bit reference, 13,838 positions. Top-1 disagreement is 2.54% against A3's 8.20%, and the NLL difference is +0.0012 nats.
- **The planted control fails, as it must.** Without the per-group correction (`--bal-nocorr`), top-1 agreement is 0.0 and NLL rises by +14.24.

**Part 2, reuse at sx3's form, k = 4.** 29,921 positions, documents 1-12, 19 MoE layers.

| Reading | Measured | Predicted |
| --- | ---: | --- |
| ρ, adjacent tokens | **0.421** | 0.15-0.35, miss |
| ρ, 64 apart (the trivial control) | 0.185 | 0.02-0.05, miss |
| ρ, random | 0.016 | |
| top slot repeated | 0.295 | |
| union over three positions | 8.32 of 12 | |
| the trace's 4,096 pairs, on flash's 31 layers | 0.417 | |

- The control takes 44% of the adjacent value. Almost half the reuse comes from experts that are popular within a document, not from adjacency.
- The two-token step uses the overlap itself, whatever its cause, through the trace.

**Part 3, the timing session.**
- **The run:** 2026-12-08 10:55-11:18 on an idle machine.
  - Pre-flight read 1.09%.
  - All 42 processes were OK, with foreign load 0.86-4.19% against the 4.39% bar.
- **Checks:**
  - every matrix has rel_err ≤ 0.0076, while a wrong row reads ≥ 1.38;
  - two columns match one exactly;
  - attention with two queries matches two calls to 8.3e-7;
  - each arm's distinct experts per layer were as set: 4, 8, 6, 4; the trace read 6.30.
- **Context:** the time moves with it. A1_512 / A1 = 0.26.

| Arm | ms, median of 3 | min..max | Desk | Predicted |
| --- | ---: | --- | ---: | --- |
| **E1**, bal-TQ2_0, one token | **10.61** | 10.57..10.62 | 14.02 | 14.5-17, miss |
| E1_bn, IQ2_BN through `iqk_mul_mat` | 10.04 | 9.96..10.05 | 13.77 | 13-15, miss |
| **E1s**, sx3's experts (3 bal + the IQ3_KS slot) | **12.33** | 12.32..12.43 | 15.44 | |
| E2_0 / E2_2 / E2_4, two tokens sharing 0 / 2 / 4 | 24.61 / 19.13 / 14.47 | | | |
| **E2_tr**, two tokens, the trace's pairs | **21.65** | 21.54..21.85 | | |
| O1 / O2, organs at IQ2_KS | 12.11 / 16.73 | | 15.25 | O1 14-17, miss |
| H1 / H2, the head's preview | 4.02 / 4.09 | | 4.14 | H1 4-5, hit |
| A1 / A2, ik's attention, context 2048 | 5.60 / 21.51 | | 5.57 | |
| A1_512 | 1.44 | | | |

| Ratio | Measured | Predicted |
| --- | ---: | --- |
| E2_4 / E1s | 1.17 | 1.3-1.6, miss |
| E2_0 / E1s | 2.00 | 1.85-2.0, hit at the edge |
| E2_tr / E1s | 1.76 | |
| O2 / O1 | 1.38 | 1.05-1.3, miss |
| H2 / H1 | 1.02 | 1.05-1.3, miss |
| A2 / A1 | **3.84** | 1.1-1.5, miss |

**The lines.**
- **ROW HOLDS:** E1 = 10.61 ms against 15.42, so 3.41 ms under the desk's 14.02.
  - E1 − E1_bn = +0.57 ms: the correction costs 5% over the desk's own format in the same dispatch.
  - This was predicted at 45%.
- **sx3's form, every row measured:** T1 = E1s + O1 + H1 + A1 + 3.70 = **37.77 ms, 26.5 tok/s, 2.72 ms under the 40.49 line.** S3C put it on the desk at 44.08, 3.59 over.
- **Speculation:**
  - T2 = 71.39 and T2_0 = 74.35;
  - **α_line = 0.814 ≤ 0.85: CAN REACH** (predicted 0.55-0.80 and 60%);
  - α_be = 0.935.

**What it says.**
- **The desk was pessimistic on every byte-bound row,** by 3.1-3.7 ms each on the experts and the organs, and close on the head and attention.
  - On the desk the gap to the line was 3.59 ms over; measured, it is 2.72 ms under.
  - The 3.70 ms of small rows still come from stage 2's cells, not from this session.
  - These are cells with random weights at flash's shapes, not a forward of flash.
- **The label is true, but it is not the useful reading.** Plain decode already sits under the line. Against plain decode, as registered, speculation pays only above α_be = 0.935.
  - At DeepSeek-V3's 0.85, the two-token step comes to 39.64 ms per token against T1's 37.77. Speculation would slow the step down.
- **The cost sits in A2, the one-call two-query attention, which is the registered arm.**
  - ik's kernel takes 3.8× one query when it is given two rows. That is unexplained here: the check shows the values are right.
  - Two separate calls would cost at most 2 × A1 = 11.21 ms (desk, not timed). Then T2 = 61.09, T2_0 = 64.05, α_line = 0.58, α_be = 0.68, and the step at 0.85 comes to 34.07 ms.
- **Experts at two tokens:** sharing 4 costs 1.17×, disjoint 2.00×, and the trace's overlap 1.76×. Reuse saves what part 2 predicts and no more.
- **The organs at two tokens cost 1.38×, not ~1.1×.** IQ2_KS's second column is not free in `iqk_mul_mat` at these shapes.

## Conduct

- **Four sessions were VOID on the occupancy bar, which stayed at 4.39%. Each fix came before the next run:**
  1. Sub-second processes read 10-20%. Round 0 also showed the contiguous row split loading the slot's IQ3_KS rows and the two-column rows on one or two threads (E2_2 30.5 > E2_0 29.1). Since then every thread takes its slice of every segment, the arms take more steps, and template rows are cached.
  2. An unbooked job on one thread: 10.7% at pre-flight. The session was queued behind it.
  3. E1_bn's 2 s processes read 4.6-5.7%. Since then each arm times 6-30 s, there is a 15 s settle between processes, and the CONFIG check covers the steps.
  4. HWiNFO64 and Task Manager took 1.85% under load. The chain now waits until named processes are closed (`--wait-closed`).
- **The engine's own `mv_worker` splits a job's rows contiguously.** sx3's mixed formats need the per-segment split there too.
- **The units check** (distinct experts per layer) was added after the protocol's push, before the valid run.
- **The valid session's first verdict was VOID on a naming bug, not on a measurement** (`s3d_verdict_namebug.json`).
  - The runner let the cell's RESULT line overwrite its arm name: E2_0 became E2, O1 became O.
  - The verdict now names each process from its command line, which the runner had checked against CONFIG. A selftest case covers it (15/15), and the runner keeps its own name.
  - The cells were not re-run.

## Recommendation

**The draft head's desk page, as the decision table registers for CAN REACH, judged against α_be and not α_line.** Plain decode already sits under the line on measured rows.

Before the page prices a head, the attention at two queries gets one idle-machine row of ~2 min: A2 as two calls, and as ik's multi-row path with the reason it costs 3.8×.

**What would refute it:** if A2 as two calls still leaves α_be above 0.85, a post-hoc head (necessary, not sufficient) cannot beat plain decode. Speculation then leaves the recipe, and the third item is dropped.
