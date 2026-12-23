# F1b: warehouse versus workshop, the result

2026-11-18. Phase 1b of the [plan](PLAN.md), question **D-M**. Rules in the [protocol](F1B_CROSSOVER_PROTOCOL.md),
registered and pushed before the run (`256a52d`). Data in `results/sparse_capacity/f1b_20261118_091040/`, verdict of
`sc1b_verdict.py` in `verdict.txt` in the same folder.

**Verdict: GRIGIO (grey).** In no cell of the gate does the CPU beat ideal streaming. But against measured streaming
the CPU still wins at small r, so it is not full STREAMING.

**Line on the thesis (D-M).** To keep the bank in RAM on this PC the method is streaming (OOM), without a per-expert
place on the CPU. D-M becomes engineering, and the strong question remains D-R.

## 1. Validity

- **Apparatus:**
  - selftest: 710 checks passed;
  - CONFIG: HEAD `256a52d` pushed, no modified files, CPU busy at 1%;
  - cells timed from 09:10 to 10:03, plus the selftest. The estimate was 2-2.5 h.
- **Checks at the start:**
  - RAM: read 40.9 GB/s, read-modify-write 36.5 (34.3 at the end);
  - PCIe gen 4 x16: 26.2 GB/s outbound, 26.3 on the return, 13.1 per direction with both directions together.
- **Planted:** P-cpu 1.23 (band 0.8-1.5), P-str 1.17 (band 0.8-1.3).
- **FMA:** 4.11 GHz at the start, 4.06-4.11 in the 9 mid-run probes, 4.08 at the end. The drift is at most 1.2%,
  below the 10% threshold.
- **Cells:** 12 samples per cell, no non-finite weight, no cell below the floor.
- **Measured density:** 0.46-0.47 at h128 and h8, 0.996-0.998 at h1, 0.055 for the low-density arms.

## 2. The gate

r\* in tokens per expert per step: median, interval [lo, hi], and lo computed with measured streaming alone.

| Pair | h8: med [lo, hi] · lo measured | h1: med [lo, hi] · lo measured |
|---|---|---|
| fp32 + Adam (C4/S1) | 1.6 [< 1, 4.2] · < 1 | < 1 [< 1, < 1] · < 1 |
| fp32 + per-row Adagrad (C3/S2) | 5.0 [< 1, 7.4] · **4.3** | < 1 [< 1, 1.4] · < 1 |
| bf16 + per-row Adagrad (C5/S3) | 3.0 [< 1, 5.8] · **2.4** | 2.4 [< 1, 2.6] · < 1 |
| ternary (C6/S4) | 1.0 [< 1, 2.1] · < 1 | < 1 [< 1, < 1] · < 1 |

- **ANGOLO CPU (CPU corner)** requires lo ≥ 2: no cell reaches it.
- **STREAMING** requires hi < 1 everywhere: it does not hold (fp32 + per-row Adagrad at h8 has hi 7.4).
- **The outcome is therefore GRIGIO.**
- **Why lo comes out < 1.** At r = 1 ideal streaming is below the CPU at its worst in every cell.
  - At h8, in ns per parameter, CPU at its worst · measured streaming at its best · ideal:
    - Adam 2.01 · 2.01 · 0.86;
    - per-row Adagrad 0.35 · 0.47 · 0.26;
    - bf16 0.39 · 0.55 · 0.15;
    - ternary 0.52 · 0.46 · 0.17.
- **The corner against the streaming written here.** Against streaming in plain PyTorch, at h8 the CPU wins below
  r ≈ 4 (per-row Adagrad) and r ≈ 2.4 (bf16). It is the corner the reviewer had asked not to count (objections 2-3).
  - S3 and S4 at h8 have the GPU busy for 50-74% of the step.
  - They are therefore limited by their kernels on the GPU, not by PCIe.

## 3. Prediction against measurement

- **The predicted verdict was ANGOLO CPU at h8, and it is wrong.**
  - Desk 2, with the measured bandwidths, gave against ideal streaming at h8: Adam 3.7, per-row Adagrad 3.3, bf16 1.0,
    ternary 1.9.
  - Measured: lo < 1 in all four pairs.
- **The error is in the CPU model, not in the bandwidths.** At h8 and r = 1 the CPU arms are slower than bytes plus
  FLOP:
  - C4 (Adam) 1.99 against 0.80, i.e. 2.5 times;
  - C3 (per-row Adagrad) 0.31 against 0.25, i.e. 1.2 times;
  - C5 (bf16) 0.32 against 0.15, i.e. 2.1 times;
  - C6 (ternary) 0.47 against 0.18, i.e. 2.6 times.
  - Ideal streaming instead uses the peak bandwidths.
- **Asymmetry of the reference, for Adam.**
  - Ideal streaming charges the Adam update on the CPU at peak bandwidth: 0.86 ns per parameter.
  - The two measured arms spend about 2 ns in that same update. S1 has the GPU busy for 6-15% of the step and is
    worth as much as C4.
  - For the Adam pair, lo < 1 comes from here, not from PCIe. The verdict does not change: the other three pairs give
    lo < 1 anyway.
- **Gain on the step.** It is computed against measured streaming, with uniform routing and T = 16k.
  - Predicted: ≤ 1.8% at h8.
  - Measured at h8: per-row Adagrad 0.3%, **bf16 7.9%**, ternary 0, Adam 0.
  - Measured at h1: bf16 1.9%, the other pairs 0.
  - At T = 128k: 0 everywhere.
  - At h128, which is not part of the gate: per-row Adagrad 24.8%, bf16 12.2%.
  - The 7.9% of bf16 is against S3 as it is written, limited by the GPU. Against ideal streaming it is 0.

## 4. Readings that are not gates

- **With Adam the step is the update on the CPU.**
  - C4 and S1 are worth about 2.0 ns per parameter at h128 and h8 for every r ≤ 16, i.e. 0.4 s per step for the
    201 M slice.
  - S1 at h128 has the GPU busy for 7% of the step.
  - In practice 28 bytes per parameter pass at about 14 GB/s, against the 36.5 measured for read-modify-write.
  - Per-row Adagrad (S2) costs 0.48-0.67 ns, 3 to 4 times less.
  - In OOM's method with Adam, on this PC the bottleneck is the optimizer pass on the CPU, not PCIe.
- **Format.** In streaming, at h8 and at the regime r (from 3 to 10):
  - S2 is worth 0.65-0.67, S3 0.58-0.60 and S4 0.64-0.67: per parameter they are similar.
  - As they are written, bf16 and ternary do not speed up the step, but they triple the bank that fits in RAM:
    2 bytes per parameter with the state against 6.
  - The quality gate (b), per-row Adagrad against Adam, comes first: it is worth 3 times in speed.
  - The (c), bf16, matters for capacity.
- **h8 against h1.** At r = 8-16, h1 costs per parameter 1.9-2.7 times h8 in streaming (S2: 1.26 and 1.85 against
  0.67 and 0.69) and 3-4 times on the CPU. In micro-experts the activations dominate. The figure serves the
  granularity choice postponed by the plan.
- **Density.**
  - At 0.065 the CPU wins much further out against measured streaming: r\* 9.2 at h8 and 34 at h128.
  - At density 1 the margin narrows: 4.6 at h8.
  - The lo against ideal streaming stays < 1 here too.
- **Streaming and r.** At h128 streaming is flat: S2 stays between 0.64 and 0.67 from r = 4 to r = 128. At h8 it
  rises from r = 32 up.

## 5. What it decides, and the recommendation

**Registered rule (§6).** GRIGIO counts as STREAMING:
- the method is streaming (OOM), and D-M becomes engineering;
- it is decided whether the program continues for D-R;
- the curves remain for phase 3.

**Recommendation.** The program continues for D-R, with the bank in RAM in streaming and without a per-expert CPU
path. The engineering of D-M lies in two points, to be measured in phase 3:
- **the optimizer pass on the CPU:** Adam does 2 ns per parameter. Per-row Adagrad costs 3 to 4 times less, but only
  if it passes its quality gate;
- **the streaming kernels at h8:** S3 and S4 are limited by the GPU.

**What would refute it.** Two things together would bring back the place on the CPU:
- a well-written streaming that stays above ~0.35 ns per parameter at h8 and r = 1 (the measured C3 at its worst);
- a real router that leaves many experts at r ≤ 2.

In that case phase 3 already has the curves to do the calculation.
