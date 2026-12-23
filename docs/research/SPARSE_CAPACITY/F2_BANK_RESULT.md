# F2: the bank over E, the result

2026-11-26. Phase 2 of the [plan](PLAN.md), questions **D-0** and **D-R**. Protocol
[`F2_BANK_PROTOCOL.md`](F2_BANK_PROTOCOL.md) (rules of §6, futility rule of §10, commit 05cd90f). Runs in
`results/sparse_capacity/f2_<braccio>_s<seed>/`, verdict in `f2_verdict.txt`, chain log in `f2_chain.jsonl`.

**Outcome: D-0 PASS, D-R NOT MEASURABLE.** From m1 to m64 the bank lowers the code BPB by 0.041 (8.1σ),
monotonically, and the gain stays the same after temperature. The reasoning probe is below its strongest control in
all arms.

**Line on the thesis.** At fixed core (4.6 M), 60 M tokens and fixed expert compute, a bank 64 times the MLP
lowers the BPB. Phases 3 and 4 are justified. The result says nothing about banks beyond VRAM, nor about
reasoning.

## 1. The numbers (mean of the two seeds; dense and dense-fp one seed)

| Arm | Active (router included) | BPB val | Top-1 | P62 BPB | K 2,048 | Primary R | Effective experts (min) | Hours |
|---|---|---|---|---|---|---|---|---|
| m1 | 11.2 M | 1.0392 | 0.6115 | 1.0835 | 0.028 | 0.062 | 1.00 | 6.8 |
| m4 | 12.0 M | 1.0191 | 0.6173 | 1.0630 | 0.039 | 0.026 | 0.99 | 9.3 |
| m16 | 15.1 M | 1.0029 | 0.6221 | 1.0496 | 0.062 | 0.128 | 0.96 | 12.4 |
| m64 | 27.8 M | 0.9987 | 0.6229 | 1.0448 | 0.072 | 0.190 | 0.91 | 24.1 |
| dense | 10.9 M | 1.0409 | 0.6117 | 1.0835 | 0.050 | 0.250 | - | 6.0 |
| dense-fp | 10.9 M | 1.0274 | 0.6156 | 1.0702 | 0.052 | 0.224 | - | 5.9 |

- **σ_BPB:** measured 0.0019 between the seeds, used 0.005 (the R1 floor).
- **D-0:** gain m1 → m64 +0.0406 BPB (8.1σ), no step that goes up. On half B at the chosen T, +0.0437 (8.7σ): the
  temperature chooses T = 1, so it takes nothing. Top-1 +0.011. On P62 (reading) −0.039 BPB, top-1 +0.011.
- **Futility rule:** after m1 s0 and m64 s0 it gave CONTINUE, without printing numbers.
- **K, the planted positive:** rises by +0.015 (5.1σ), so the bank memorizes and the verdict on R is readable. But
  only the 2,048-entry phone book discriminates: the 256 one is saturated (≥ 0.99) and the 16,384 one is at zero in all
  arms.
- **R:** the primary cells lie between 0.03 and 0.25. The strongest control, the local rule, scores 0.583. The seeds
  are very far apart: m16 scores 0.308 and 0.002 on n9 L3, m1 0.162 and 0.010. σ_R = 0.10. The n12 L5 cell is at zero.

## 2. Predictions (§7) against outcomes

| Prediction | Outcome |
|---|---|
| D-0 PASS, gain 0.03-0.08, beyond 6σ | **right**: 0.041, 8.1σ |
| K rises a lot, above all at 2,048 entries | right in the direction and in the phone book, wrong in the size: from 0.028 to 0.072 |
| D-R PIATTA (flat); declared risk: R at the level of the local rule, outcome NOT MEASURABLE | the risk came true, and worse: R is below the local rule |
| dense-fp below dense by 0.02-0.05 BPB | **wrong**: 0.0135. Ternary weights and 63-level activations cost less than predicted |
| dense and m1 within 0.02 | right: m1 below dense by 0.0017 (val), level on P62 |

## 3. What it says, and what not

- **The bank works on this architecture.** The gain is monotone in E, and almost all of it arrives already at m16
  (−0.036 of the −0.041).
- **But it is flattening.** Every step multiplies the bank by 4 and weighs less than the previous one: −0.020, −0.016,
  −0.004. The last one, m16 → m64, is below 1σ.
  - The phase 4 gate asks "the BPB still falls with log E, without early saturation". This is the first signal
    against, at 60 M tokens.
  - With more tokens per expert the curve may reopen: m64 sees 0.94 M tokens per expert, m16 3.7 M. It is not measured.
- **Reading of the curves (not a gate, added after the verdict).** The BPB on the val of the curves is used (262k
  tokens, every 1,000 steps), with the mean of the two seeds:

  | Step | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 7,324 |
  |---|---|---|---|---|---|---|---|---|
  | m4 − m16 | −0.0195 | −0.0001 | +0.0050 | +0.0096 | +0.0131 | +0.0129 | +0.0146 | +0.0152 |
  | m16 − m64 | −0.0698 | −0.0085 | +0.0005 | +0.0016 | +0.0021 | +0.0044 | +0.0052 | +0.0055 |

  - The gaps grow over the whole run, in both seeds (m16 − m64 at the end: 0.0051 and 0.0059), and had not
    stopped at step 7,324.
  - So the flattening may be token scarcity: the larger banks start slower and at 60 M tokens have not yet
    finished pulling away.
  - It does not prove it. The lr decays on a cosine toward the end, and part of the growth may come from the recipe.
  - To know it, many more tokens per expert are needed: the phase 4 sketch in the plan says so.
- **Bank plus router, not the bank alone** (§8). From m1 to m64 the active parameters go from 11.2 to 27.8 M, and 16.8 M
  are the router. An arm with a frozen router is missing, so the part of the router in the gain is not separated.
- **The red flag of 1a** was a hint against the bank after the upcycle. Trained from scratch, against a base with
  the same tokens, the bank wins: the cause of 1a lies in the recipe of rung-1, not in the bank. This is
  compatible with the upcycle as the cause, but does not prove it. The condition written in 1a does not fire: m1 is not
  above dense.
- **R does not measure reasoning at this scale.** It is below the local rule, and one seed can stay at zero while
  the other reaches 0.3. So D-R stays open. The dense arms are above the banks (0.25 against 0.06-0.19), but with
  σ_R = 0.10 and a single seed it is not a reading.
- **The pace is clean.** No other work on the CPU during the runs (`s2n_cpu_running` always false). In all 122 h
  from start to end, against the 122 predicted. m64 costs 3.5 times m1 because the compute is dense over E (§8).

## 4. Conduct

- **m1 s0 starts twice.** At 09:11 on 21-11 a first start, then interrupted, died after 3 minutes, with no
  checkpoint. At 09:14 the run restarted from zero with the same seed (same loss at step 0). `train.jsonl` keeps
  the two `start` lines; the valid run is the second.
- All runs come from the same commit, pushed and without modifications, and run 7,324 steps.
- Final weights outside git: `E:/SiliconLLM_Artifacts/sparse_capacity/f2/f2_<braccio>_s<seed>/final_model.pt`, with
  the SHA-256 in the `done` line of every `train.jsonl`.

## 5. Decision (PLAN, phase 2)

D-0 PASS and R not measurable: **phase 3 (the method) can start; before phase 4 a new R probe is needed**
(protocol, §6).
- Phase 3 is a sketch in the plan. The detail is to be written at the end of the phase, with the user's go-ahead
  (PLAN §6).
- **Proposal for phase 3.** The trainer with the bank in RAM in streaming (1b) redoes m16 s0 of phase 2. The gates
  are those of the plan: BPB within 2σ, overlapping curves, pace at least at 50% of GPU-only. m16 is the cheapest arm
  that already brings most of the gain.
- **For the new R probe,** what this result teaches: the cells must start above the local rule by
  construction, and the variance between seeds must be measured before fixing the threshold.
