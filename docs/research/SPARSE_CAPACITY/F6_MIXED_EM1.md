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
