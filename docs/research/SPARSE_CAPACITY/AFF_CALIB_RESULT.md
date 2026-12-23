# Calibration of the explicit probe at D256: result

2026-12-11. Protocol: [AFF_CALIB_PROTOCOL.md](AFF_CALIB_PROTOCOL.md) (registered 07c0f5b, amendment c55ee91).
Numbers: `results/sparse_capacity/aff_calib/` (`result.json`, `train.jsonl`, `diag.txt`), verdict in
`results/sparse_capacity/aff_calib_verdict.txt`. Phase 5 of the PLAN, question D-R.

## 1. Verdict: DOES NOT KNOW, D-R at D256 closed

| Reading | Value | Rule |
|---|---|---|
| Steps, hours | 5,500 of 5,500, 9.92 h (11 h ceiling not reached) | - |
| Control: explicit probe of phase 4 (2,048 pairs) | **0.958** | > 0.7: the instrument reads |
| affperm, exact on 2,048 never-trained pairs | **0.007** | ≥ 0.5: does not pass |
| aff, exact on 2,048 never-trained pairs | **0.007** | ≥ 0.5: does not pass |
| Curves, last quarter (y at 4,000 → end) | affperm 0.000 → 0.007, aff 0.000 → 0.007 | Δ +0.007 < M = 0.033: flat |

- M is 3 times the standard deviation of the phase 4 explicit probe across the curves 2,500-5,000 (0.011). The 0.02
  floor and the 3 standard errors (0.005) are smaller.
- The exact matches are flat from step 1,500 on: between 0 and 0.02 at every 256-pair curve, for both variants.
- Wrong names and copy stay at 0.000: there is no shortcut.
- **By the registered rule: no more D-R probes on this core.**

## 2. What the core can do (diagnosis, not condition)

`sc_aff_diag.py`, on the final checkpoint, 512 test pairs per variant, digits read one by one (teacher forcing):

| Digit of the answer | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| affperm, right digit | 0.207 | 0.219 | 0.207 | **1.000** |
| aff, right digit | 0.203 | 0.205 | 0.227 | **1.000** |

- **The last digit is always right, even with the permutation.** The core executes a·x[π(i)] + b on the never-seen
  pairs, but only for the last position of the answer.
- On the first three chance is 0.1. The core is at ~0.21 and often adds b without multiplying by a (~22% of the digits
  are compatible with x + b).
- Example (aff): `lin_7_0_7_4_7_7_7_6("3 4 9 9")`, true "1 2 0 9", predicted "9 8 8 9".
- **Reading:** the difficulty is not the arithmetic, nor the position indirection, nor the length of the name. It is
  binding the right pair (a_i, b_i) to digit i when there are four of them. The core does it for one position only.
  It is a description of the numbers, not a verified mechanism.

## 3. Side readings

- **The per-token reading** rises from 0.63 to 0.76: 6 of the 10 tokens of the answer are format, and the last digit
  is worth another 0.1. That is why the primary metric is the exact, not the tokens.
- **The rest of phase 4 loses a little**, because the replay is at 37.5%:
  - K2048 from 0.917 to 0.754, K16384 0.002;
  - validation BPB from 0.923 to 0.955 (top-1 0.637).

  It does not enter the rule.

## 4. What it says for the thesis

- D-R cannot be measured at D256: the 4.6 M core does not execute a procedure written with functions unique to each
  name.
- Without this execution, a large phone book does not measure the memory of the bank. That is the lesson of PLAN §6.
- Phase 6 (larger core, D-R from the start) remains the road to D-R.
- From this run its calibration takes two things:
  - it reads the exact matches per position, not only per answer;
  - the signal to look for is the second position lighting up, not the last one.

## 5. Recommendation (one)

- **Proposal:** before the phase 6 protocol, the two engineering levers of the draft:
  - the backward of the sparse compute without the per-pair buffer, deterministic, with the bit-for-bit selftest of
    phase 4;
  - gradient accumulation with the bank on the host.

  Then a second size cell (~2 h) from which the true hours come out, and only then the protocol with the
  per-position calibration.
- **What would refute it:** if with the levers D512 L12 with the large bank stays below ~350 tok/s, the three-arm
  phase 6 exceeds ~30 days. In that case D384 L10 is proposed, which with the levers is measured in the same cell.
