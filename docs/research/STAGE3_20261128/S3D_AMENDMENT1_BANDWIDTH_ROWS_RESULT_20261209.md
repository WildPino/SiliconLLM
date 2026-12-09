# Stage 3, S3D amendment 1 result: ROWS HOLD; the margin is 3.35 ms

2026-12-09. Protocol: `S3D_AMENDMENT1_BANDWIDTH_ROWS_20261208.md` (`1adfa79`, amendment 1b `317b21b`).

Records:
- `benchmarks/stage3/results/s3d_bw.json`;
- `s3d_bw_verdict.json`;
- the VOID first session, `s3d_bw_void_foreign256.json`.

## The session

The session ran 14:30-14:53, with the D-R run paused through its PAUSE file. Pre-flight occupancy was 0.90%.
- **Processes:** 44. 42 are OK, one H1_rd was replaced (4.77% against 4.39%), and the planted spinner was VOID as required.
- **Planted controls:**
  - the 4.2 MB head read 484-490 GB/s, above the 51.2 peak, so the L3 control fires;
  - the spinner beside E1_256 read 8.89% named occupancy and was refused.

## The rows (medians of 3 rounds)

| Row | ms | S3D's ms | GB/s | Read arm, GB/s | dot / read | Line |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| E1, bal, 64 experts | 10.491 | 10.613 | 38.44 | 39.68 | 1.032 | REAL |
| E1_256, bal, 256 experts | 10.502 | | 38.40 | 39.63 | 1.032 | |
| E1_bn | 9.951 | 10.043 | 39.51 | 39.78 | 1.007 | REAL |
| E1s, 3 bal + IQ3_KS slot | 11.891 | 12.328 | 38.54 | 39.65 | 1.029 | REAL |
| O1, organs | 11.980 | 12.114 | 39.14 | 40.34 | 1.031 | REAL |
| H1, head preview | 3.964 | 4.021 | 40.76 | 40.93 | 1.004 | REAL |

- **The rows are real.** Every dot is slower than reading its own bytes in the same pool, by 0.4-3.2%. None moves fewer bytes than it is charged with.
- **The footprint holds.** E1_256 / E1 = 1.001: a 25.8 GB table at flash's 256 experts per layer costs what the 16.4 GB one does.
- **The spread is small.** The range across rounds is at most 0.094 ms (H1).
- **Today's rows are 0.06-0.44 ms faster than S3D's.** E1s gains the most.

## E30 today: the prediction missed, and the line does not depend on it

**E30's instrument read a median of 27.76 GB/s and a best of 28.49.** The prediction was 35-38 median and 38-42 best, and 36.30 is on record for the instrument. All three rounds agree within 0.6 GB/s.

**It reads 30% below the pool's own read arms** (39.6-40.9 GB/s, 77-80% of the peak). So as built for this amendment, it is not a ceiling for this pool. Why it reads lower is not measured.

**The OVER line takes the higher of the read arm and E30**, so every row was judged against its read arm.

**Answer to the question asked:** the rows read 38.4-40.8 GB/s, against 39.6-40.9 for the same bytes read alone on this machine. Their working sets are 162 MB to 25.8 GB, against a 32 MB L3.

## The first session's load did not recur

In this session, the 256 arms read:

| Measure | Reading | What it means |
| --- | --- | --- |
| Kernel time no readable process owns | 0.7-1.5% | |
| Occupancy as the old meter counts it | 1.37-2.53% | they would have passed the old gate |
| The 5 s windows before and after | 0.4-1.1% | |

**Amendment 1b attributed the first session's 6.6-8.0% to the table, and that is not supported.** The same table here carries no such load.

**The first session's E1_256 ran within minutes of the D-R run pausing; its cause is not known.** The change of gate did not change this result.

## The step

**T1 = E1s 11.891 + O1 11.980 + H1 3.964 + A1 5.604 + 3.70 = 37.139 ms, or 26.9 tok/s.**
- The margin under the 40.49 line is **3.35 ms**.
- With S3D's own rows, it is 2.72 ms.
- Attention (A1) and the 3.70 ms of small rows are S3D's, not re-timed here.

## Predictions

| Prediction | Result |
| --- | --- |
| dot / read 1.00-1.06 | 1.004-1.032, hit |
| E30 today 35-38 median, 38-42 best | 27.76 / 28.49, missed |
| E1_256 / E1 1.00-1.08 | 1.001, hit |
| ROWS HOLD 75% | ROWS HOLD |

## What it decides

**The margin goes to quality:** 2.72 ms on S3D's rows, 3.35 on today's.

The cheap attention forms cost the following of it. The desk figures assume 32 GB/s; the second column rescales them to O1's measured 39.1 GB/s.

| Form | ms at 32 GB/s (desk) | ms at 39.1 GB/s (measured) |
| --- | ---: | ---: |
| Stored V only | 0.85 | 0.70 |
| Stored K and V | 1.70 | 1.39 |
| Stored on 4 of 32 layers | 1.92 | 1.57 |

The organ-code cell spends 0 ms.
