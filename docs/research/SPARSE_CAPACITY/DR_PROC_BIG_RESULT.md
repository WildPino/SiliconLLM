# D-R: the large procedure phone book, the result

2026-12-10. Question **D-R** of the [plan](PLAN.md). Protocol: [`DR_PROC_BIG_PROTOCOL.md`](DR_PROC_BIG_PROTOCOL.md)
(run registered in `d6e1143`). Numbers: `results/sparse_capacity/dr_e2k_s0/` (`result.json`, `train.jsonl`,
`diag.txt`), `dr_verdict_measurable.txt`, `dr_chain.jsonl`.

**Outcome: the probe IS NOT MEASURABLE.** After e2k s0 the named positive (512 functions, ~149 trained rows per
function) is worth 0.000 exact, against 0.003 for the control. The conduct rule stopped the chain: e2k s1 and e32k
did not start. ~50 h of GPU were spent instead of ~195.

## 1. What happened

| Final reading, e2k s0 | Exact | Per token |
|---|---|---|
| Named positive 512, seen inputs | 0.000 | 0.642 |
| Named positive 512, new inputs | 0.000 | 0.642 |
| Large phone books 2k-32k, new inputs | 0.000-0.0002 | 0.639-0.642 |
| Never-seen names (control) | 0.0002 | 0.641 |
| Explicit (σ and π written in the name) | 0.000 | 0.639 |

- **Oracle ceiling:** 1.00 for the phone books up to 4,096, then 0.997, 0.917, 0.580. The trained rows were enough to
  fix the answers.
- **The run is healthy:**
  - validation BPB 0.9233;
  - K256 1.00, K2048 0.917, K16384 0.005;
  - the memory of facts works in the same run. Per the protocol these numbers are not compared with phase 4,
    because the stream is different.
- **The curves** are flat from step 2,000 to the end: exact 0 and per token ~0.64 at every reading.
- **Conduct:** four pauses, all resumed from the checkpoint:
  - two for the timing cells, on 8-12;
  - two on 9-12, 14:05-14:12 and 14:29-14:53.

## 2. Diagnosis (`sc_dr_diag.py`, on the final checkpoint)

The answer is 10 tokens long: 6 of format (quotes, spaces, end of line) and 4 digits. It is read one digit at a time,
with the right answer forced in the input:

| e2k s0 | Right format | Right digit, per position | Only π applied | Only σ applied | Copy |
|---|---|---|---|---|---|
| Explicit | 1.000 | 0.096 / 0.088 / 0.094 / 0.109 | 0.054 | 0.059 | 0.059 |
| Named 512, seen | 1.000 | 0.094 / 0.109 / 0.094 / 0.115 | 0.052 | 0.068 | 0.047 |
| Named 512, new | 1.000 | 0.123 / 0.109 / 0.098 / 0.107 | 0.060 | 0.057 | 0.059 |

- **The digits are at chance** (1/10) in all three readings. The format is perfect: that is where the 0.64 per
  token comes from (6/10 + 4/10 × 0.1).
- **The model learned neither σ nor π,** not even when they are written in the call. The seen pairs, ~9 times
  each, were not memorized as facts. It is consistent with K: with ~14 exposures K16384 is at 0.005.
- **The difference from phase 4 lies in the family of procedures.** In phase 4 they were compositions of 1-2 uniform
  operations on the digits (addition, rotation, reversal, permutation), and the explicit probe reached 0.924. Here each
  function is an arbitrary substitution of the 10 digits, taken in a permutation of the positions: each digit needs two
  addressings. The D256 core, with 240 M tokens, does not learn it.

## 3. What it says

- **On D-R.** With the D256 core the procedures fall in two cases:
  - those the core can execute are shared between the names and saturate (phase 4: 8.5 bits per name);
  - the unique ~26-bit ones are not executed even when written.
  In both cases the bank is not what limits. At a D256 core D-R stays **not measurable**: it is not closed,
  and there is no signal.
- **Design defect, registered.** The oracle ceiling checked that the rows contained the information, not that the core
  could execute the procedure. Only one thing could have seen it before the run: the explicit probe of this
  family on a short run. The reviewer had flagged it as risky (protocol §7, objection 3), it became a
  reading. The named positive did its job and stopped the chain at the first arm.

## 4. Recommendation

**Close D-R at the D256 core as "not measurable", without a third probe on this core.** D-R moves to the larger
core, as the plan already foresees.
- Every new probe at D256 would measure first of all what the core can execute, not the capacity of the bank.
- It would cost at least ~50 h of GPU just for e2k s0.

**What would refute it:** a family of functions unique per name that the D256 core already executes when they are
written (explicit probe above 0.5 on a short run) and that does not saturate with e2k.
- **Correction of 2026-12-10:** the first version pointed to the 3-operation compositions of phase 4, with ~15 bits per
  name. That is wrong. The phase 4 operations are affine maps equal on every digit (40) and permutations of the
  positions (24), and the two commute. With 3 operations there are therefore only 960 distinct functions, ~9.9 bits,
  that is again a shared pointer (exhaustive count: 36, 362 and 960 functions with 1, 2 and 3 operations).
- **The right family for this refutation** is the per-position affine maps after a permutation:
  y[i] = a_i · x[π[i]] + b_i (mod 10), with a_i in {1, 3, 7, 9} and b_i in 0-9. They are 40^4 × 24 functions, ~25.9 bits like
  σ∘π and K. They use the same operations as phase 4 (addition, multiplication, permutation), but with a different
  coefficient per position.
