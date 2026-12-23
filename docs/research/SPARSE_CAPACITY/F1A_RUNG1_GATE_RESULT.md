# F1a: gate 1 of rung-1, the result

2026-11-18. Phase 1a of the [plan](PLAN.md), question **D-0**. Protocol [`F1A_RUNG1_GATE_PROTOCOL.md`](F1A_RUNG1_GATE_PROTOCOL.md)
(cab3e1c), run `results/sparse_capacity/f1a_20261118_181303/` (`config.json`, `stages.jsonl`, `verdict.txt`).

**Outcome: RED FLAG, as predicted.** On P62 the stage with the bank (E) is worse than the dense one (D) by 0.016 BPB
(+3.2σ).

## 1. The numbers

| Stage | Step | Parameters | Internal val (recorded / recomputed) | P62 BPB | Top-1 | Chosen T | P62 half B, T = 1 / chosen T |
|---|---|---|---|---|---|---|---|
| D | 137,328 | 10.92 M | 0.90371 / 0.90371 | 1.02803 | 0.5929 | 1.00 | 1.04827 / 1.04827 |
| E | 173,949 | 29.99 M | 0.91770 / 0.91770 | 1.04412 | 0.5903 | 1.00 | 1.06453 / 1.06453 |
| F | 183,104 | 29.99 M | 0.80851 / 0.80851 | 0.92766 | 0.6230 | 1.00 | 0.94796 / 0.94796 |

- **E − D:** +0.0161 BPB (+3.2σ), top-1 −0.0026. On half B at the chosen T, +0.0163. Prediction: from +0.01 to +0.02.
- **F − D (reading):** −0.100 BPB, top-1 +0.030. Prediction: about −0.08. F has the lr decay, D does not.
- **Validity:** the internal val matches to the fifth decimal in all three stages. The P62 bytes match (1,499,998
  counted plus 2 of the first token). F recovers the already known P62 of the main run (0.9277).
- **Trivial control:** the temperature picks T = 1 in all three stages, so it takes nothing. The E − D gap is not a
  calibration problem.

## 2. What it says

- At the same lr, rung-1 with the bank does not beat its dense version. It has 2.7 times the parameters and 36,621 more
  steps, and it is worse both in BPB and in top-1.
- F's gain comes from the lr decay, which D did not have. It is not an argument for the bank.
- The comparison has four differences at once: upcycle from an already trained dense model, recall slots, sequences of
  2,048, and more steps. The result does not say which of the four costs.
- Nor does it say whether a bank trained from scratch loses against a dense model with the same tokens. That is the
  question D-0, and phase 2 measures it with the m1 baseline.

## 3. Recommendation

**Start phase 2 as registered (F2_BANK_PROTOCOL, 9c4baf4), without changes.**

- Phase 2 removes the four differences of 1a:
  - bank trained from scratch, without upcycle and without recall;
  - same window for all arms;
  - m1 sees the same tokens and has the same precision as the banks.
- The red flag raises the probability of a D-0 FAIL, but it does not change the design: the phase 2 gate already stands
  against m1, not against a poorer dense model.
- An unfavorable outcome is already foreseen by the plan. If m4-m64 do not go below m1 by at least 4σ, D-0 is FAIL and
  the program stops as written.
- **Cost:** about 122 h of 3060, after the S2N GPU chain.

**What would refute it.** A reason to believe that phase 2 inherits the cause of 1a. For example, a defect that hits
every bank trained with the rung-1 recipe and not the dense model. In that case all the banks would lose, m1 included,
and the phase 2 baseline would not tell capacity from recipe. The phase 2 `dense` arm (ternary, same tokens) measures
exactly this: if m1 sits above `dense` by more than 2σ, the D-0 reading must also be done against `dense`, and this is
written in the result.
