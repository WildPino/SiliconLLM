# F6_MIXED, amendment 1: seed 1 of stage 2 for the 2-bit table and the mix

2026-12-29. Amendment of [F6_MIXED_PROTOCOL](F6_MIXED_PROTOCOL.md), after [F6_MIXED_RESULT](F6_MIXED_RESULT.md), with
the go-ahead of 2026-12-29. It is a reading for question D-R, with no rule.

**What.** Stage 2 of `hybrid_engram2` and `hybrid_mixed` is repeated with `--seed 1` (tags `f6c_t2_<core>_s1`), as
[F6_CORES_EM1](F6_CORES_EM1.md) did for the hybrid. Everything else stays the same:
- the starting checkpoints `f6c_t1_hybrid_engram2.pt` and `f6c_t1_hybrid_mixed.pt`;
- the EX, DEMO and UNDEMO phone books, with the pools, the held-out digits, the never-seen names and the contexts of
  the readings: they depend on fixed seeds, not on the seed of the run;
- the recipe: 5,500 steps, constant lr 3e-4 (the tables at multiplier 1), the shares of the stream, the ceilings of 8
  and 14 h.

Only the order of the data changes: the five streams of F6_CORES_EM1, each at its seed + 1. The bank's seed 1 is the
one of F6_CORES_EM1 (`f6c_t2_hybrid_s1`).

**Code:**
- `sc_dr3_named.py`: seed 1 is valid for `hybrid`, `hybrid_engram2` and `hybrid_mixed`;
- `sc6_verdict.py --stage2-seeds`: the readings of the three arms at both seeds, written to `f6m_stage2_seeds.json`
  (selftest 55/55);
- chain `sc6_mixed_s1_chain.py`.

**Readings,** per arm and seed, with s1 − s0 and the differences between arms at each seed:
- EX, DEMO and UNDEMO apply, and the explicit twin;
- the recall of the definition among definitions, as in training (the label of F6_CORES §4), and among use lines;
- the seen-output share, the BPB and the top-1 after stage 2.

**What changes.** These are the readings that F6_MIXED_RESULT gives with one seed:
- the mix's EX at 0.002, with the signature of a pair memoriser;
- the table's recall among use lines at 0.18.

If a seed 1 value differs from its seed 0 value by more than 4 SE, the result page says that the reading does not
repeat. The choice of phase 6 (the bank alone) does not depend on it.

**Prediction:** both readings repeat. The mix's EX stays below 0.02 and its seen-output share above 0.5. The table's
recall among use lines stays below 0.3.

**Conduct.**
- For each core, the 20-step dry, then the run and the reading, with the line in PRENOTAZIONI.
- About 0.8 h for the table and 3.4 h for the mix, dries included: ~4.5 h of GPU.

**What it removes.** Stage 1 and the text runs are not repeated. The seed covers only the order of the stage 2 data,
as in F6_CORES_EM1.

## Result (2026-12-29)

The chain ran from 12:20 to 17:00 without stops: both dries and both runs at rc 0, 5,500 steps each. Configs: seed 1,
the stage 1 checkpoints, pushed, no dirty sources. The table ran at `d3fd036` and the mix at `d749a9b`, which changed
no training source. Source: `results/sparse_capacity/f6m_stage2_seeds.json` (`sc6_verdict --stage2-seeds`); the bank's
seed 1 is that of F6_CORES_EM1.

| Reading | Bank s0 / s1 | 2-bit table s0 / s1 | Mix s0 / s1 |
|---|---|---|---|
| EX apply | 0.161 / 0.160 | 0.073 / 0.100 | 0.002 / 0.002 |
| DEMO apply | 0.189 / 0.138 | 0.083 / 0.095 | 0.001 / 0.001 |
| UNDEMO apply | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| Explicit twin | 0.999 / 0.998 | 0.989 / 0.983 | 0.998 / 0.995 |
| Recall among definitions, as in training (the label), DEMO | 1.000 / 0.988 | 0.996 / 0.980 | 0.973 / 0.969 |
| Same, UNDEMO | 0.992 / 0.996 | 0.988 / 0.984 | 0.977 / 0.965 |
| Recall among use lines (a reading), DEMO | 0.934 / 0.934 | 0.184 / 0.223 | 0.922 / 0.938 |
| Same, UNDEMO | 0.957 / 0.945 | 0.164 / 0.227 | 0.938 / 0.934 |
| Seen-output share, EX | 0.232 / 0.232 | 0.287 / 0.278 | 0.633 / 0.630 |
| BPB after stage 2 | 0.9595 / 0.9615 | 0.9642 / 0.9637 | 0.9444 / 0.9452 |
| Top-1 after stage 2 | 0.6365 / 0.6363 | 0.6370 / 0.6366 | 0.6419 / 0.6413 |

- **Seed 1 against seed 0:**
  - EX moves by −0.001 for the bank (0.0 SE), +0.026 for the table (+1.6 SE) and 0.000 for the mix;
  - the table's recall among use lines moves by +0.039 for DEMO (+1.1 SE) and +0.063 for UNDEMO (+1.8 SE; 256 names
    each).
  - No reading moves by more than 4 SE: both readings repeat.
- **Between arms, EX:**

  | | Seed 0 | Seed 1 |
  |---|---|---|
  | Mix − bank | −0.159 (−10.1 SE) | −0.158 (−10.1 SE) |
  | Mix − table | −0.071 (−6.6 SE) | −0.098 (−7.5 SE) |
  | Table − bank | −0.088 (−4.6 SE) | −0.061 (−3.0 SE) |

- **The prediction holds:**
  - the mix's EX stays below 0.02 (0.002) and its seen-output share above 0.5 (0.630);
  - the table's recall among use lines stays below 0.3 (0.223 and 0.227).
- **What it says:**
  - The mix's pair-memoriser signature repeats with another order of the data.
  - The table induces less than the bank at both seeds. At seed 1 the gap is 3.0 SE, below the 4 used for labels.
    Over the two seeds the means are 0.086 against 0.161.
  - Among definitions the three arms stay at 0.97-1.00.
