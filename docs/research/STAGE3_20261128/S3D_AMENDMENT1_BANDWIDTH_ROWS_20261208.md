# Stage 3, S3D amendment 1: are the byte-bound rows real?

2026-12-08. Amends `S3D_BAL_IN_ENGINE_TWO_TOKEN_STEP_PROTOCOL_20261207.md` after its result (`e0bc82b`). A mechanism check: it decides whether S3D's measured step, 37.77 ms (2.72 under the 40.49 line), stands, before any of the margin is spent on quality.

## Why

S3D's byte-bound rows read above the box's measured bandwidth. The bytes per step are counted by the cell itself (rows × row bytes, bal's flag bits included) and match the desk count to the byte.

| Row | MB per step | ms (S3D) | GB/s |
| --- | ---: | ---: | ---: |
| E1, bal | 403.3 | 10.61 | 38.0 |
| E1_bn | 393.1 | 10.04 | 39.1 |
| E1s, 3 bal + the IQ3_KS slot | 458.3 | 12.33 | 37.2 |
| O1, organs at IQ2_KS | 468.9 | 12.11 | 38.7 |
| H1, the head's preview | 161.6 | 4.02 | 40.2 |

**The box's ceiling:**
- E30, a read-only stream over buffers ≥ 1 GB at 6 threads, measured a median of 36.30 GB/s, best 40.81;
- the stage-0 kernels at mini's shapes read 35.4-40.7;
- the theoretical peak is 51.2.

Every row is above E30's median, by 2.5-10.7%, and below its best.

**The working sets are already cold.**
- S3D's experts take 16.4 GB, the organs 469 MB and the head 162 MB, against an L3 of 2 × 16 MB.
- A byte is next read one full step later, after at least 162 MB.

So the question is not cache residency by construction. It is whether the rows move the bytes they are charged with, and whether a 64-expert table behaves like flash's 256.

## The session (`s3d_bw.py`; idle machine, 3 rounds, rotated; occupancy, pre-flight, settle and replacements as S3D part 3)

| Arm | What |
| --- | --- |
| E1, E1_bn, E1s, O1, H1 | S3D's rows, re-timed |
| X_rd for each | the same jobs, split and bytes, read with AVX2 loads and no dot (`--read`): the least time those bytes take in this pool |
| E1_256, E1_256_rd | bal's experts at flash's 256 per layer (25.8 GB), read cold |
| H_hot_rd, planted | the head cut to 4,096 rows (4.2 MB, inside L3), read only: it must read above the peak |
| E30 | E30's instrument, `e30_bandwidth.c` unchanged, 6 threads, 5 repetitions: today's ceiling |

**The D-R run pauses for the session through its PAUSE file,** as its booking row offers. The chain removes the file in every case.

## Lines (`s3d_bw_verdict.py`)

**VOID** if:
- the run is not complete, or an arm has no OK process;
- a row and its read arm cover different bytes;
- the planted control does not read above 51.2 GB/s.

**Per row X** (medians of the rounds' medians):
- **CACHED** if X or X_rd reads above 51.2 GB/s;
- **OVER** if X reads above 1.03 × max(X_rd, today's best E30 ceiling): the dot moves its bytes faster than reading them does, so it moves fewer bytes than counted;
- otherwise **REAL**.

**Footprint.** **FOOTPRINT HOLDS** if E1_256 ≤ 1.10 × E1. Otherwise **FOOTPRINT COSTS**, and sx3's experts take E1s × E1_256 / E1.

**Labels:**
- **ROWS HOLD:** every row is REAL and the footprint holds;
- **ROWS COST:** every row is REAL and the footprint costs;
- **ROWS DO NOT HOLD:** otherwise. The named rows go back to the desk.

**The step and its margin.** T1 = E1s' + O1 + H1 + A1 + 3.70, with A1 = 5.604 from S3D's session. The margin is 40.49 − T1. The session's own rows are used, and S3D's are reported beside them.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| ROWS HOLD | The 2.72 ms margin (or this session's) goes to quality. The order between the organ-code cell and the cheap attention forms is proposed against it. |
| ROWS COST | The same, with the smaller margin. If the margin falls below zero, quality has none to spend, and the next step is the experts' footprint. |
| ROWS DO NOT HOLD | The named rows return to their desk values, and S3D's step is re-stated. Nothing is spent until a row is measured right. |

**Predictions:**
- dot / read 1.00-1.06 for each row;
- E30 today 35-38 median, 38-42 best;
- E1_256 / E1 1.00-1.08;
- ROWS HOLD 75%.

**What it takes from S3D (rule 1).**
- The rows' weights are still random, and attention and the 3.70 ms of small rows are not re-timed.
- E1s keeps the slot's copy at 64 experts per layer. Only bal's table is taken to 256, which is the larger share of the bytes.

**Thesis line.** HOLD keeps sx3 at about 26.5 tok/s on cells, and buys time for quality inside the line. Any other outcome moves the line back toward the desk.
