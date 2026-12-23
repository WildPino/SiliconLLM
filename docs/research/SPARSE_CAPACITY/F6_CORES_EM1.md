# F6, amendment 1: seed 1 of stage 2 of the hybrid

2026-12-22. Amendment of [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md), after [F6_CORES_RESULT](F6_CORES_RESULT.md), with
the go-ahead of 2026-12-22. It is a reading for the choice of the core of phase 6, for question D-R.

**What.** Stage 2 of the hybrid is repeated with `--seed 1`, tag `f6c_t2_hybrid_s1`. Everything else stays the same:
- the starting checkpoint `f6c_t1_hybrid.pt`;
- the EX, DEMO and UNDEMO phone books, with the pools, the held-out digits, the never-seen names and the contexts of
  the readings: they depend on fixed seeds, not on the seed of the run;
- the recipe, 5,500 steps, constant lr 3e-4, and the shares of the stream;
- the ceiling of 14 h.

Only the order of the data changes: the phase 4 stream (60 + seed), the aff stream (7400 + seed), the uses (6100 +
seed), the definitions (6200 + seed) and the draw of the shares (8400 + seed).

**Code:**
- `sc_dr3_named.py`: `--seed` accepts 0 or 1, and seed 1 is valid only for the hybrid;
- `sc6_verdict.py --induce_s1`: the same INDUCES rule as the protocol. EX on the never-seen digits must lie above the
  highest of its controls (copy, 64 blind rules, never-seen names, exclusion with parity) by at least 0.10 and 4 SE
  per function, with explicit aff >= 0.5. Selftest 21/21.

**Reading.** The verdict prints HOLDS or DOES NOT HOLD and all the per-core readings of the protocol, beside s0
(0.161 against 0.023).

**Choice rule (changes §4 of the protocol).** The line "if INDUCES holds, hybrid" does not apply by itself. The choice
of the phase 6 core goes back to the user, and waits for two things:
- this seed;
- the page on the step levers (fused scan kernel, unlocking of the tensor cores, `torch.compile`), on Windows and on
  Linux.

If seed 1 holds and the levers do not close the gap in hours between hybrid and m2h, the choice is presented with the
hours of phase 6 and the tokens per month that each core would give to the final model.

**Conduct.** First the stage 2 dry (20 steps), then the run and the verdict, with the line in PRENOTAZIONI. About 9 h of
GPU. The GPU stays with hybrid s1 for the whole run; the timings of the levers page come after.

**What it removes.** Only one extra seed, and only for the hybrid: m2h (0.001, with 57% of outputs already seen) and
attn (0.051) are not repeated. The s1 does not separate the two possible causes (decay on `A_log` removed, uses doubled
with respect to DR2). It only measures whether the signal holds under another order of the data.

## Result (2026-12-22)

**INDUCES HOLDS.** Verdict in `results/sparse_capacity/f6c_logs/induce_s1_verdict.log`; run in
`results/sparse_capacity/f6c_t2_hybrid_s1/` (5,500 steps, 8.35 h, not at the ceiling).

| Reading | s0 | s1 | control |
|---|---|---|---|
| explicit aff (2,048 pairs) | 0.973 | 0.958 | threshold 0.5 |
| **EX, never-seen digits** | **0.161** (8.8 SE) | **0.160** (8.8 SE) | 0.023 (exclusion with parity) |
| digits of EX | 0.59-0.64 | 0.59-0.64 | 0.39 |
| outputs already seen (EX) | 0.23 | 0.23 | |
| DEMO minus EX | +0.028 (1.3 SE) | −0.022 (−1.0 SE) | gate ≥ 0.10 and 4 SE: no |
| UNDEMO recall | 0.992 | 0.996 | 0.000 |
| UNDEMO name only | 0.000 | 0.000 | |

The induction of the hybrid repeats under another order of the data with the same value. The choice of the core goes
back to the user, as registered.
