# F1b: warehouse versus workshop, the protocol

2026-11-17. Phase 1 of the [plan](PLAN.md), test 1b, question **D-M**. Code in `benchmarks/sparse_capacity/`. The runner
prints only numbers; the verdict is computed by `sc1b_verdict.py` with the rules of §6, written here before the run.

**The question.** On the 3600X with the 3060, below how many tokens per expert per step (r\*) is it cheaper to train an
expert on the CPU (forward, backward and update) than to bring its weights to the GPU and bring its gradient back?

**Line on the thesis.** The measurement is at the scale of the D-M thesis: this PC; a 201 M-parameter slice (805 MB in
fp32, 25 times the L3) of the bank of one layer; steps of 16k tokens. It is not a mechanism test. But the prediction
(§3) is that, even if r\* comes out ≥ 2, at the intended scale the gain on the step is small:
- **the bank:** 3-30 G parameters in 60 GB;
- **the mean r:** from 3 to 24 with uniform routing, which leaves few experts below r\*;
- **the gain on the step:** ≤ 2% at h8 and zero at h1.

The value of the measurement lies elsewhere:
- **the curves,** which phase 3 composes for the real, unbalanced routing, where the cold experts are more numerous;
- **the possibility of closing D-M,** if the CPU loses everywhere.

## 1. What is timed

One training step of the bank slice: E experts, each with exactly r tokens. The time divided by the parameters of the
slice gives the ns per parameter per step.
- **Expert:** gated dReLU, `relu(Wg·x) * relu(Wu·x)`, then the down; D = 256, h ∈ {128, 8, 1}.
- **Fixed slice and active units:** 201,326,592 parameters, hence E = 2,048, 32,768 and 262,144. The active units per
  token are fixed at k·h = 1,024 as in rung-1.
- **Tokens:** the E·r assignments draw from a step of T = max(16,384, E·r·h/1,024) tokens, rounded to the power of
  2. The tokens of an expert are distinct and scattered, and the token rows sit in DRAM as in the regime.
- **Fixed costs of the layer:** transfer of the activations, zeroing and reduction of the per-thread accumulators. They
  are timed separately and charged to the slice in proportion to its assignments: f = E·r·h / (T·1,024). The raw time
  is recorded alongside.
- **CPU path** (C arms):
  - x and dy go from the GPU to the host, y and dx come back (bf16);
  - one forward pass, then one backward pass with update;
  - 6 threads, one per physical core, pinned; the torch pool is at 1 thread, `OMP_WAIT_POLICY=PASSIVE`.
- **Streaming path** (S arms):
  - bf16 weights from the host to the GPU in 32 MiB blocks on three CUDA streams, with four slots;
  - forward and backward in bf16 on the GPU;
  - bf16 gradient back and update on the CPU, overlapped with the following blocks. The exception is S3, which
    updates on the GPU and brings the master back.
  - **The weights cross the PCIe twice,** once in the forward and once in the backward. The bank does not fit in
    VRAM, so nothing stays between the two passes.
  - The GPU busy time is recorded per pass with CUDA events.
- **Optimizer state:** only pairs with the **same format, the same state and the same density** are compared. Every
  update is timed on both sides.

| Arm | Path | Weights | Optimizer | Notes |
|---|---|---|---|---|
| C1 | CPU | fp32 | SGD | like autograd: dense gradient written, then one update pass |
| C2 | CPU | fp32 | SGD | (a) fused backward and update |
| C3, C3s, C3d | CPU | fp32 | row-wise Adagrad, fused | (b) one float of state per row; primary density / 0.065 / 1 |
| C4 | CPU | fp32 | dense Adam, fused | the OOM state (fp32 master and moments) |
| C5 | CPU | bf16 + stochastic rounding | row-wise Adagrad, fused | (c) |
| C6 | CPU | ternary (engine codes) + fp32 latent | row-wise Adagrad, fused | (c) 63-level activations; forward with the pshufb LUT of `engine.c` at h128, scalar LUT at h8 and h1 (§8) |
| S1 / S2, S2s, S2d / S3 / S4 | streaming | as C4 / C3 / C5 / C6 | same | pairs of §4 |

**Density.** A hidden unit with no active tokens (g > 0 and u > 0) has zero gradient.
- SGD and row-wise Adagrad skip it exactly, and so do C and S2/S4 in the update on the CPU.
- Dense Adam does not: its moments move anyway.
- **Primary density:** 0.5 at h128 and h8; **1 at h1**, because a routed micro-expert is on for its tokens (a
  PEER neuron never has zero gradient). 0.065 is the one measured on the trained dense rung (E3,
  `docs/ENGINE_PLAN.md`).
- **How it is set:** with an offset on column 0 of the gate and up weights (x₀ = 1). For the ternary arms it is set
  from the token (x₀ = |MU|·√(0.69·255)), because the absmean quantizer squashes the offset to a scale.
- **It is measured** in every cell and reported. In the shakedown the ternary arms give 0.49 and 0.998, equal in C6 and
  S4.

## 2. Literature of the arms, with the known failure modes

- **(a) Fusion.** LOMO (arXiv 2306.09782, §3.2): "update the parameter immediately when its gradient is computed".
  - Failure mode (§3.3.1): "cannot directly compute the gradient norm". Norm clipping costs a second backward, and
    LOMO uses plain SGD.
  - FBGEMM TBE (documentation): "The backward operator is fused with optimizer".
- **(b) Compact state.** FBGEMM's `EXACT_ROWWISE_ADAGRAD` keeps `momentum1 (rowwise)`.
  - Adafactor (arXiv 1804.04235) factors the second moment in O(n+m).
  - Failure mode (§5-6): instability without warmup with high β2, cured by update clipping.
  - Sparse or "lazy" Adam is not included: it changes the semantics of the moments.
- **(c) bf16.** Zamirai et al. (arXiv 2010.06192, §3.1): round-to-nearest "cancels small model updates"; stochastic
  rounding "is not a silver bullet".
- **(c) Ternary.** Latent weights and STE (BitNet b1.58, arXiv 2402.17764); engine semantics in
  [`F0_QUANT_AUDIT.md`](F0_QUANT_AUDIT.md).
- **Streaming.** OOM (arXiv 2611.11364, §4.1, §7.1): fp32 master and moments on the host, bf16 weights to the GPU,
  AdamW on the CPU.
  - How many times the weights cross the PCIe in a step is not written: the "twice" of §1 is derived, not read.
  - It does not treat the per-expert CPU/GPU choice.
- **The quality of (b) and (c) is not measured here.** If phase 3 adopts them, their quality gates are needed first.

## 3. Bytes per parameter, and the desk prediction

**The bytes.** Bytes per parameter per step, weights only, density 0.5, with a(r) = 1 − 0.5^r active units.
- **CPU side, r = 1 / r = 8:** C1 21.3 / 24; C2 and C3 7.3 / 12; C4 27.3 / 28; C5 3.7 / 6; C6 4.7 / 9.
- **Streaming side:**
  - PCIe outbound 2+2 (forward, backward) and return 2; for S4 0.5+0.5 and 2.
  - RAM: S1 34; S2 12 / 18; S3 6; S4 8.3 / 13.5.
- **The naive count of LITERATURE §3 changes for three reasons:**
  - streaming also pays the update on the CPU: for S1 that is 32 bytes of RAM against 6 of PCIe;
  - the weights go to the GPU twice;
  - the CPU skips the units that are off.
- **Micro-experts pay for the activations.** Every (expert, token) pair moves about 7 D-vectors on the CPU, i.e.
  9.3/h bytes per parameter per token: at h1 that is more than the weights already at r = 1.
- **The ideal streaming** (reference of the gate, §4): measured peak bandwidths, no compute on the GPU, and in the
  backward only the active rows in both directions (dense Adam excluded).

**The prediction (registered).**
- **Assumptions:**
  - RAM 30 GB/s, CPU 200 effective GFLOP/s, (4 + 14·density)/3 FLOP per parameter per token;
  - "add" = memory + compute, "ovl" = the maximum of the two;
  - PCIe 4.0 at 25 GB/s per direction, 20 in both directions together.
- **Desk 2:** the runner repeats the table with the bandwidths measured before the arms. In the shakedown: RAM 31,
  PCIe 26 per direction and 13 in both directions together, link gen 4 x16.

| Pair (r\* add · against the ideal streaming · ovl) | h128 | h8 | h1 (density 1) |
|---|---|---|---|
| fp32 + Adam (C4/S1) | 10 · 10 · 55 | **3.8 · 3.8** · 20 | < 1 · < 1 · 3.4 |
| fp32 + row-wise Adagrad (C3/S2) | 10 · 10 · 30 | **3.6 · 3.3** · 11 | < 1 · < 1 · 1.8 |
| bf16 + row-wise Adagrad (C5/S3) | 2.2 · 1.1 · 10 | 1.3 · < 1 · 3.7 | < 1 |
| ternary (C6/S4) | 7.4 · 7.3 · 22 | **2.5 · 2.1** · 7.9 | < 1 · < 1 · 1.3 |

- **With PCIe 3.0** (12 and 10) the "add" r\* rise to 14 / 5.3 / < 1 (Adam), 8.1 / 3.2 / < 1 (bf16) and 8.4 / 2.9 / < 1
  (ternary).
- **Predicted verdict: ANGOLO CPU (CPU corner), only at h8.** At h1 the CPU already loses at r = 1: moving the
  activations costs more than the weights.
- **Predicted gain on the step** (reading, §4), with the mean r of the regime and uniform routing:
  - h8: 0.1% (fp32 + row-wise Adagrad), 1.8% (bf16), 0.1% (ternary), 0 (Adam);
  - h1: 0;
  - at 128k tokens per step: 0 everywhere.

**The r of the regime.** A bank that fits in 60 GB, 8 layers, uniform routing: r = T · 3AD / parameters per layer. It
does not depend on h.

| Format (bytes per parameter with the state) | Parameters | T = 16k | T = 128k |
|---|---|---|---|
| fp32 + Adam (14) | 4.3 G | 24 | 192 |
| fp32 + row-wise Adagrad (6) | 10 G | 10 | 82 |
| bf16 + row-wise Adagrad (2) | 30 G | 3.4 | 28 |
| ternary, fp32 latent (4.5) | 13 G | 7.7 | 62 |

## 4. The metric

- **r\*(pair, h):** the smallest r at which the median of the C arm exceeds that of the S arm, interpolated in log r
  on the grid r ∈ {1, 2, 4, …, 128}.
  - It is "< 1" if the CPU already loses at r = 1, "> 128" if it wins everywhere.
- **Interval [lo, hi]:**
  - lo: the CPU at its worst (the maximum of the 12 samples) against the streaming at its best, i.e. the smaller of
    the measured minimum and the ideal streaming of §3 computed with the measured density;
  - hi: the CPU at its best against the measured streaming at its worst.
  - lo with the measured streaming alone is also reported.
- **Pairs:**
  - gate pairs: fp32-adam, fp32-rowada, bf16-rowada, tern-rowada;
  - sensitivity pairs: rowada at density 0.065 and 1 (at h1 density 1 is already the primary).
- **Full curves:** for every arm, h and r, the median, the minimum, the maximum and the times of forward, backward,
  fixed costs and GPU busy are reported.
- **Reading, not a gate:** the gain on the step of the bank, computed by `sc1b_verdict.py`:
  - every expert receives a Poisson r with the mean of the regime (§3, T = 16k and 128k);
  - it goes where it costs less;
  - the gain is one minus the cost so obtained divided by the all-streaming cost.
  - Phase 3 redoes the same calculation with the distribution of the real router.

## 5. Controls

- **Trivial (at the start, and RAM and FMA also at the end):**
  - RAM at 6 threads: read, non-temporal write, write, read-modify-write;
  - PCIe with pinned memory: outbound, return, both directions together, and pageable as the reference;
  - link generation and width read **during** a copy.
- **Floor:** a time below 0.9 times the weight bytes divided by the measured peak bandwidth is a wrong measurement,
  and the cell becomes VOID.
  - It fires on a known positive: in the dry run the 12 MB bank fits in the L3 and makes it fire.
  - It has no compute or activation terms, and streaming uses it at zero density: it catches gross timing errors, not
    a broken arm. For that, the planted controls and the selftest are needed.
- **Planted:** they are the precondition; the runner stops if they fall outside the band.
  - (P-cpu) the real C2 arm with no active unit. It must read the gate and up rows once (8/3 bytes per
    parameter) and nothing else, so the expected time is derived from the RAM read control. Band 0.8-1.5.
    - In the full-size shakedown: 1.21-1.39 over 5 calls. The band 0.8-1.25 written before the shakedown would
      have fired at random.
  - (P-str) streaming with no compute or update: between 0.8 and 1.3 times what the PCIe control predicts (1.01
    in the shakedown).
  - FMA at 6 threads: implied frequency between 2.8 and 4.7 GHz. It is repeated before every group (round, h): a drift
    beyond 10% from the start, even mid-run, makes the run VOID.
- **Correctness (selftest, at the start of the run):** every C and S arm against an fp64 reference (y, dx and
  the update), plus the LUT kernel bit for bit against the integer product. 710 checks. It covers:
  - h ∈ {128, 32, 8, 1} and r ∈ {1, 2, 3, 4, 9};
  - tokens drawn from a pool and a partial last streaming block;
  - a second step for the fp32 arms, for the Adagrad accumulation and the Adam correction;
  - for the ternary arm also the rewritten codes.
- **Non-finite weights:** they stop the run (PLAN §3).

## 6. Outcomes and what they decide

The gate reads the four gate pairs at h ∈ {8, 1}, with lo computed against the ideal streaming (§4).

| Outcome | Condition | Decision |
|---|---|---|
| VOID | a control out of band, a cell below the floor, missing samples, non-finite weights | it is fixed and repeated; no reading |
| **ANGOLO CPU** | in at least one pair and one micro h, r\*_lo ≥ 2 | phase 3 chooses the place per expert with these curves. Before building it, its protocol computes the gain on the step with the r distribution of the real router, and it goes ahead only if the gain exceeds the dispersion |
| **STREAMING** | in all pairs at h8 and h1, the CPU at its best loses against the measured streaming at its worst already at r = 1 | the method is streaming (OOM); D-M becomes engineering and it is decided whether the program continues for D-R |
| GRIGIO (grey) | otherwise | as STREAMING; the curves remain for phase 3 |

**Readings that are not gates:**
- h128;
- the sensitivity to density;
- the gain on the step;
- the share of GPU busy time in streaming;
- which format wins: it decides which quality gate (b or c) must precede phase 3;
- h8 against h1: it enters the granularity choice deferred by the plan.

## 7. Dispersion

- **Repetitions:** 3 rounds; in every round, per cell, 1 warm-up step and 4 timed. That is 12 samples per
  cell, reported as median and minimum-maximum.
- **Order:** within a pair, C and S alternate cell by cell, and the order is reversed at every r and at every round, so
  the two halves of a comparison are a few seconds apart. The order of the groups rotates at every round.
- **Bank and tokens:** same initial weights and same tokens for the two arms of a pair at every (h, r).

## 8. What it removes from the design

| Element | Here | Why, and in which direction it can be wrong |
|---|---|---|
| Core, router and attention on the GPU | not timed | equal in the two paths |
| CPU and GPU in parallel during the step | each path is timed alone | in a real step the CPU works while the GPU does the core (in favor of the CPU), but the two paths share the RAM (against). The cost of the mixed system belongs to phase 3 |
| Unbalanced routing | every expert has exactly r tokens | the curves per r are needed; the composition belongs to phase 3 |
| Fixed CPU costs in a mixed system | charged in proportion to the assignments | if only the cold tail goes to the CPU, the activations of all the tokens that touch it cost more per expert. The raw time is recorded |
| dReLU density of a real model | set, three levels; 1 at h1 | 0.5 is an assumption; 0.065 comes from a dense model |
| Routing weight | not applied | it is a product by a scalar |
| PEER expert (a neuron u·σ(v·x), 2D parameters, product keys) | gated dReLU at h1 (3D parameters), without product keys | the same family as the h128 and h8 arms; density 1 covers its never-zero gradient |
| Ternary: forward with the engine's pshufb LUT at every h | pshufb LUT only at h128; at h8 and h1 scalar LUT, one per token, 2 KB | the engine's 32-row blocks do not exist below h32 (F0 §3). It penalizes C6 precisely at h8 and h1: the CPU ternary is a lower bound |
| Ternary: down with the LUT and per-output scale | down row unpacked into fp32, per-row scale of WdT | the bytes read stay 0.5 per parameter |
| S4 with quantized activations | x in bf16 on the GPU | it counts the bytes, not the numerics |
| Well-written streaming | plain PyTorch (gather, bmm, index_add, SR in several passes) | it penalizes streaming, above all S3, S4 and h1. That is why the gate reads it against the ideal streaming |
| Sparse Adam, 8-bit Adam | excluded | they change the semantics or the quality; they are added only with a quality gate |
| Global norm clipping with the fused update | absent | LOMO: a second backward is needed. Cost for phase 3 |
| Experts resident in VRAM (OOM) | absent | they count the same for the two paths |
| Clock and temperature per sample | no (Windows, without tools) | replaced by the FMA probe before every group |

## 9. Independent reviewer

A fresh sub-agent read the thesis, the plan, the literature, the protocol and the code. Ten objections,
four blocking. All four could have given a false ANGOLO CPU.

| # | Objection | Answer |
|---|---|---|
| 1 (B) | The gate cells had 256-512 tokens: activations and accumulators sat in cache, not in the 16k regime | fixed: tokens from a step of ≥ 16k (§1), fixed costs separate and charged in proportion |
| 2 (B) | Hand-written AVX2 against plain PyTorch, and no check that the streaming is at the transfer limit | GPU busy recorded per pass; the gate reads lo against the ideal streaming |
| 3 (B) | Only the CPU skips the units that are off; streaming moves every row in the backward | the ideal streaming moves only the active rows; the gate uses it |
| 4 (B) | h1 read at density 0.5, which does not hold for PEER experts | h1 at density 1 for all the gate pairs; for the ternary arms via x₀ (verified: 0.998) |
| 5 | The outcomes change little: at the r of the regime the corner is worth less than 1% | accepted as a reading: the gain on the step is computed and predicted (§3-4). GRIGIO leads to the same question on D-R. Moving the gate from r\* to the gain would change the plan: proposed, not applied |
| 6 | C6 at h8 and h1 does not use the pshufb kernel | declared (§8): the CPU ternary is a lower bound |
| 7 | The P-cpu could not fail (same kernels as the RAM control) | replaced by the real C2 arm at zero density |
| 8 | The selftest left r = 2 and ≥ 4, the second step and the partial block uncovered | added (§5) |
| 9 | Thermal drift: C and S of a pair minutes apart; FMA only at start and end; two OpenMP runtimes | C and S alternated cell by cell; FMA before every group; torch at 1 thread and passive wait, printed in the CONFIG |
| 10 | The floor never fires in the real run | declared (§5) |

## 10. Execution

- **Where and how:** from the root of the worktree, on an idle machine:
  - `python benchmarks/sparse_capacity/sc1b.py --run`
  - it refuses if the apparatus has uncommitted changes, if HEAD is not pushed, if the CPU is busy beyond 15%,
    if the threads do not pin, if the GPU is not the 3060, if the selftest fails or if a planted control goes out of
    band.
- **After a halt:** `--run --resume <cartella>`.
- **Verdict:** `python benchmarks/sparse_capacity/sc1b_verdict.py <cartella>`.
- **Duration:** desk estimate 1.9 h plus the probes, hence 2-2.5 h; cap 3.5 h.
  - The heaviest cell (h1, r = 128, CPU) takes about 9 s per step, in line with the desk estimate.
- **Artifacts:** `results/sparse_capacity/f1b_<data>/`, i.e. `config.json`, `controls.jsonl` and `cells.jsonl`. They
  are small and are committed with the result.
