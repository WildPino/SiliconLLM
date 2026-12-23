# F4: beyond the VRAM, the protocol

2026-11-28. Phase 4 of the [plan](PLAN.md), question **D-M** and phase gate on log E. Code in
`benchmarks/sparse_capacity/`: `sc4_model.py` (router and sparse computation), `sc4_host.py` (bank on the host),
`csrc/adamw_tern.c` and `sc4_adamw.py` (the kernel), `sc4_train.py` (the trainer). The verdict is computed by
`sc4_verdict.py` with the rules of §4, written here before the runs.

**Status: REGISTERED** on 2026-11-28, after the reviewer (§9). The numbers of §5 are contended estimates: the pace cell
on an idle machine is the first step of the runs.

**The questions.**
- **D-M:** on this PC, can a bank of micro-experts that does not fit in the GPU be trained, with the same math as
  GPU-only training, at a usable pace?
- **Phase gate:** does the bigger bank still lower the BPB, at equal router and tokens?

**Line on the thesis.** The bank has 1.61 G parameters: 25.8 GB on the host, counting the masters, the two AdamW
moments and the gradient. A PASS of D-M is the minimum result of the plan (§2): a measured method that trains beyond the
VRAM, within the noise of GPU-only and at least at half its pace. The cost on the host grows linearly with the bank
(§5), so it also tells how much it would cost at 40 GB. It says nothing about reasoning (D-R, §6).

## 1. What is trained

| Arm | E per layer | Bank (8 layers) | Master and AdamW | Micro-batch | Tokens | Tokens per expert |
|---|---|---|---|---|---|---|
| e2k | 2,048 | 101 M | GPU | 16 | 240 M | 15.0 M |
| e8k | 8,192 | 403 M | GPU | 8, accumulation 2 | 240 M | 3.75 M |
| e32k | 32,768 | 1,611 M | host | 16 | 240 M | 0.94 M |
| e2k-h | 2,048 | 101 M | host | 16 | the first 32.8 M of e2k (4,000 steps) | (equivalence, G0) |

- **Same for all arms:**
  - the phase 2 core (rung-1 S0: D256, N96, H8, L8, SWA at layer 5);
  - experts h8, k = 128 active, active hidden 1,024;
  - ternary weights and engine activations as in phase 2 (F2 §3);
  - the phase 2 recipe: AdamW (0.9, 0.95), weight decay 0.1, lr 3e-3, 200 warmup steps and cosine down to 10%
    over 29,296 steps, clip 1;
  - seed 0 and same batches.
- **The product-key router** (§7):
  - q = Wq x with dk = 128; two sets of subkeys, n1 × n2 = E;
  - exact top-k, softmax over the k chosen, times k (the gating formula of phase 2);
  - the phase 2 balance loss, computed exactly (weight 0.01).
- **The expert computation** uses only the chosen (token, expert) pairs, grouped by expert: it is the math
  of phase 2 (§3).
- **The data stream:** 80% code, 4% K, 12% named P (phone books of 64 and 512), 4% explicit phone book; digits
  separated by spaces. They are readings (§6).
- **The method (e32k, e2k-h):**
  - fp32 master, gradient and AdamW moments in the host RAM;
  - the fused kernel does AdamW (with the clip coefficient) and recomputes the packed ternaries: bit-identical to
    torch's AdamW, codes equal to `w_q`;
  - the 2-bit codes and the per-row scales (0.43 bytes per weight) go to the GPU once per step; they stay there for the
    forward and the backward;
  - the backward sends to RAM, layer by layer, the straight-through gradient g/s in fp32, with its norm for the
    clip;
  - the host update runs layer by layer in a thread: layer l arrives on the GPU while the forward of the
    next step works on the layers before l. Same operations in the same order (§3).

## 2. Why four arms

- **The gate on log E is read at equal router and tokens** (PLAN, phase 4). e2k and e8k fit in the GPU with the
  same router and the same tokens as e32k: three points at steps of 4 times, as in phase 2. With two points one sees
  only a difference, not the saturation.
- **e2k-h** is the method at a size that also fits in the GPU: e2k-h against e2k measures the equivalence over 4,000
  steps (G0), with the code of e32k.
- e2k and e8k are also the GPU-only reference for the pace (G1).

## 3. Checks done before registration

| Check | Outcome |
|---|---|
| Kernel: AdamW fused with the clip coefficient, against torch's clip and fused AdamW | bit-identical; 20/20 |
| Router: product-key top-k against the top-k over all E (E = 128, 2,048, 32,768) | identical |
| Router: weights and balance loss against the phase 2 formulas on the full softmax | ≤ 3e-7 relative |
| Sparse computation against the dense one of phase 2: integer sums of gate and up | bit-identical |
| The same: forward, gradients of x and of the weights | ≤ 4e-7 relative |
| Determinism: two forwards and backwards, router included | bit-identical; 29/29 |
| Host against GPU-only from the same init, the same batches and lr 3e-3 from the first step: E = 2,048; forced clip (0.05); E = 32,768 on layer 0 | §3.1 |
| Pipelined update against the synchronous one, 30 steps; resume from saved state | bit-identical (losses, masters, moments, core) |
| Dry at true sizes (e32k): GPU peak; 18 GB checkpoint saved and reread, masters and moments included | 10.1 GB; 2 min, identical |

**3.1. The 20-step equivalence.** The two paths differ only in rounding: the kernel's per-row scale
sums |w| in a different order from torch (up to 2.7e-7 relative), and AdamW runs on the CPU instead of on CUDA.
- The meter is a null twin: the GPU-only path with all the scales multiplied by (1 + 2.4e-7).
- Rule: the host stays within 3 times the deviation of the null twin, on the loss and on the gradient norm; a
  planted negative (a host layer never updated) lies outside by at least 10 times.
- **Outcomes** (`--equiv`, 13/13), maximum deviation of the loss:

  | Case | Steps | Null twin | Host | Planted negative (first 6 steps) |
  |---|---|---|---|---|
  | E = 2,048, lr 3e-3 | 20 | 7.4e-3 | 7.3e-3 | 2.7e-2 (host 9.6e-4) |
  | E = 2,048, clip 0.05 (coefficient ≤ 0.09 at every step) | 12 | 2.6e-3 | 1.4e-3 | 2.7e-2 (host 3.9e-4) |
  | E = 32,768 on layer 0 | 10 | 8.8e-4 | 1.1e-3 | 1.6e-1 (host 1.1e-3) |

  The gradient norms stay within 0.1-0.4 times the threshold. At step 0 (forward only) the host deviates by
  3.1e-5 against 9.5e-7 for the null, but the codes are identical: the null changes all the scales by the same factor,
  which the A2 quantization (by maximum) absorbs. With a different ulp row by row, as in the kernel, the null gives
  1.1e-5. The uniform null is therefore the stricter meter.
- **Correction of the rule, declared.** In the first test at lr 3e-3 the planted negative was read on the maximum of
  the 20 steps. The null twin too drifts by 7.3e-3 (the host by 7.3e-3, the planted one by 2.7e-2): at that lr
  rounding grows fast. A skipped update instead shows at once, so the planted negative is read on the first 6 steps.
  The rule on the host (within 3 times the null on all steps) does not change.
- Phase 3 had already shown the equivalence of the streaming bank over 7,324 steps (ΔBPB −0.0005), but with different
  code; that is why there is G0.

## 4. Gates (registered before the runs)

- **G0, long equivalence.** e2k-h against e2k, same seed, schedule and batches: the BPB of the curves at steps 2,000
  and 4,000 differs by at most 0.010, the tolerance of the phase 3 curves.
- **G1, pace.** Tokens/s of e32k divided by the tokens/s of the faster of e2k and e8k: at least 0.5.
  - It is measured in the pace cell (`sc4_train.py --time`): 200 steps after 20 of warm-up, the batches made inside
    the stopwatch as in the run, idle machine, registered code. The file reports the CPU load and the other
    Python processes.
  - **Beside it, readings:** the pace against m1 of phase 2, measured in the same cell; the exposed host cost (the
    e32k step minus the same step with the host update skipped); the pace at mid-run, from a checkpoint and
    from the windows of the run (§9, objections 1 and 5).
  - **Reading of the projected pace** (added on 2026-11-28, before the runs): the pace if the sparse computation cost
    as much as the dense bank of m1. It is the m1 step, plus what the sparse routing adds to the router scan of
    m1, plus the exposed host cost, compared with m1. It serves to know how much the host will weigh when the sparse
    computation has a kernel of its own.
    - The sparse routing (product-key router, balance loss and grouping by expert) against the
      m1 scan is measured in the `--time-parts` cell. Forward, backward and the forward again (checkpointing),
      per layer, at the shapes of the run. Dry: 82 ms against 3.5 ms per layer, i.e. 0.63 s per step.
    - The bound with the whole host update exposed is also reported: with a shorter forward the pipeline
      hides less.
  - The cell runs before the long runs: if G1 fails, the runs do not start.
- **D-M PASS = G0 and G1.** Conduct: G0 is read after e2k; if it fails, e32k and e8k do not start and the
  result is written.
- **G2, log E (phase gate).** On the phase 2 val (2 M tokens):
  - the BPB falls monotonically, e2k > e8k > e32k;
  - the last step, BPB(e8k) − BPB(e32k), is at least 0.005, the σ floor of phase 2 (R1);
  - trivial control: the same gain on half B of the val, at the temperature chosen on half A, at least 0.005;
  - beside it, the top-1 and the use of the experts.
  - **What a single seed can say.** With σ across seeds of 0.0019 (phase 2), the difference between two arms has
    σ ≈ 0.0027. With a true gain of zero, G2 passes by chance about 3 times in 100. With a true gain of 0.005 it passes
    once in two, with 0.010 almost always (97%).
- **If G2 fails, the reading of the curves decides the recommendation (registered).** The gap
  e8k − e32k is compared in the curves at the end of the run and at step 14,000:
  - if it has grown by at least 0.002, more tokens are recommended;
  - otherwise the gain closes at this core.
- **Stop rules (run VOID, no verdict on G2):**
  - a non-finite value;
  - a spike: from step 2,000, the mean loss over 500 steps exceeds the best previous mean by 0.10;
  - a dead bank: at a curve from step 2,000, exp(entropy of the load)/E below 0.5 in a layer (measured on
    262 k val tokens; m64 of phase 2 had 0.91).
  - **Registered remedy:** after a spike or a dead bank the run is relaunched with BatchNorm on the query (the PKM
    remedy, §7), with no other changes.
- **Predictions:**
  - G0 PASS, within 0.005;
  - G1 PASS, with a pace between 0.6 and 0.8 against e2k. Against m1, between 0.35 and 0.45;
  - G2 uncertain. In phase 2, m16 → m64 (the same tokens per expert as e8k → e32k) gained 0.004, but the
    gap was still growing at the end of the run, and here the core sees 4 times the tokens. Estimate 0.003-0.012. It is
    not a prediction against the purpose: with a FAIL the decision on phase 5 changes (more tokens, or the closing of
    the gain at this core).

## 5. Costs

- **Estimates from the dry pace cell, contended** (another job was running on the CPU, load 54-85%):

  | Arm | Step | Tokens/s | Notes |
  |---|---|---|---|
  | m1 (phase 2) | 3.32 s | 2,470 | dense reference, E = 128 |
  | e2k | 6.10-6.75 s | 1,214-1,343 | GPU peak 11.0 GB |
  | e8k | ~9.5 s | ~860 | from the dry; peak 10.8 GB |
  | e32k | 9.15 s (min 8.01, max 9.25) | 895 | peak 10.1 GB; host update 2.47 s, partly hidden by the pipeline (without pipeline: 11.4 s). Measured with the CPU at 5-14% |

  - Where the extra time of e2k over m1 goes: the sparse computation costs 142 ms per layer (forward and backward)
    against 20 ms for the dense bank of m1. It is memory-bound: each pair carries the vector of its token with it, and
    the per-pair tensors are 1 M × 256 (about 1 GB each).
  - Host AdamW on an idle machine: 1.31 ns per parameter (`a58aa5b`), 2.1 s per step. It grows linearly with the bank.
- **The budget**, from these contended measurements, which are a ceiling: about 50 h for e2k, 77 for e8k, 75 for e32k
  and 7 for e2k-h. Add 15 curves of about 7 minutes per arm and the checkpoints (e32k: 18 GB, 2 minutes every 3 hours).
  In all **~220 h of GPU**, about 9 days. The pace cell on an idle machine will give the true numbers.
- **Host RAM for e32k:** 25.8 GB (6.4 GB of gradient in pinned memory).
- **Order** (`sc4_chain.py`): the pace cells (m1, e2k, e8k, e32k, e32k without host) and the routing cell on an
  idle machine; the pace verdict; then e2k-h, e2k, the G0 verdict, e32k, e8k. The long runs are not benchmarks: they can
  coexist with jobs on the CPU, at the cost of getting longer.

## 6. Readings (not gates)

- P62, K, named P (64 and 512), explicit phone book, use of the experts and KL from uniform, gradient norm, curves
  every 2,000 steps (BPB, use and probes), method times and tokens/s per window.
- **Fallback for D-R** (PLAN, phase 4): the rule of the explicit phone book (margin of at least 0.10 and 4 standard
  errors over the strongest control) applies to the e32k run. If it does not pass, after phase 4 a D-R phase opens with
  a larger core.
- **If the explicit probe passes in e32k, the rule on named P** (registered on 2026-11-28, before the runs; reading, not
  a gate of D-M):
  - for each named phone book (64 and 512), on the final readings;
  - P of e32k lies above its strongest control (the maximum of copy, most frequent rule and never-seen functions)
    by at least 0.10 and by at least 4 binomial standard errors;
  - and P of e32k lies above P of e2k by at least 0.05 and by at least 4 standard errors of the difference,
    √(p₁(1−p₁)/n + p₂(1−p₂)/n). With n = 256 (P64) about 0.16 is needed, with n = 2,048 (P512) about 0.06;
  - **D-R signal registered** if both conditions hold in at least one phone book. Both phone books are reported, with
    e8k beside them. If the explicit probe does not pass, the rule is not read.

## 7. Literature and known failure modes

In [`LITERATURE.md`](LITERATURE.md), additions of 2026-11-27 and 2026-11-28.
- **Product keys** (PKM, arXiv 1907.05242; PEER, arXiv 2407.04153; Memory Layers at Scale, arXiv 2412.09764). The
  search is exact (PKM sec. 3.1).
  - **Key usage that collapses** with large memories. In PKM without BatchNorm the usage is 98.97% at 65k keys and
    25.8% at 1M (tab. 2). Here E = 32,768, there is the phase 2 balance loss and there is the dead-bank rule (§4).
  - **Instability** with large memories on small cores (Memory Layers sec. 3.1.4, which uses the qk-norm "when
    needed"): spike rule (§4).
- **Quantized weights in the transfer:** the closest precedent is the float8 all-gather of FSDP2. Here the math
  does not change (additions of 2026-11-27).

## 8. What it removes from the design

| Element | Here | Why |
|---|---|---|
| Many more tokens per expert than phase 2 (PLAN) | e32k has 0.94 M, as many as m64 in phase 2; e8k 3.75 M; e2k 15 M | The 20 GB fix E; four times m64 at e32k would want 960 M tokens, 4 times this budget. At the scale of the thesis the question remains open: the curves tell whether the gap is still growing (§4) |
| The pace against the m1 step (proposed at the end of phase 3) | m1 is a reading; G1 uses the same code on the GPU | In phase 3 m1 and the streaming arm were the same model. Not here: a bank of 32 k experts requires a sparse computation on any GPU (dense, it would cost 16 to 256 times the FLOPs). That cost belongs to the model, not to the method. The pace against m1 is reported, with the exposed host cost (§9, objection 1) |
| A fused gather and GEMM kernel for the sparse computation (like ScatterMoE or MegaBlocks, not read) | sparse computation in PyTorch | On this machine there is neither Triton nor nvcc. `torch.sparse` does not help: SpMM is not deterministic, SDDMM is slow (48 ms per layer) |
| A GPU-only twin of e32k | does not exist: it does not fit | Equivalence at 2,048 over 4,000 steps (G0) and at 32,768 on one layer (§3) |
| Two seeds per arm | one seed | Cost: e8k s1 would cost ~77 h. σ from phase 2; statistical power declared in §4 |
| Multiple heads, BatchNorm on the query, qk-norm (PKM, PEER, Memory Layers) | one head, top-128, balance loss | Keeps the gating formula of phase 2; BatchNorm is the registered remedy (§4) |
| Higher lr for the values (PKM) | single lr | The phase 2 recipe |
| The T probe (binding) in the stream | removed | The chosen readings are K, explicit and named P |
| Gradient in bf16 on the bus, per-row Adagrad | no | They change the math; only if G1 is not enough |
| Same micro-batch for all | e8k at 8 with accumulation 2 | At 16 the peak is 15.5 GB out of 12. The mean cross-entropy is the same; the balance loss is computed on each half batch (weight 0.01) |

## 9. Independent reviewer (rule 6): objections and answers

Review of 2026-11-28, on the protocol, on the plan and on the code.
1. **The G1 reference had changed without saying so** (phase 3 had proposed m1; against m1 the estimate is 0.34).
   Partly accepted: the change is declared in §8 with the reason. The pace against m1 is measured in the same cell and
   reported; the exposed host cost is also reported, so that a slow denominator does not hide the host. The profile
   of the sparse computation is in §5.
2. **D-M had no quality gate for this code** (phase 3 tested different code, 20 steps are few).
   Accepted: G0, e2k-h against e2k over 4,000 steps (~7 h); D-M = G0 and G1.
3. **G2 does not decide the saturation with one seed; the FAIL branch had no rule.** Partly accepted: separate
   verdict (D-M does not depend on G2), statistical power declared, numerical rule on the curves. The second seed is
   not added (cost, §8).
4. **The 20-step equivalence was weak** (low lr, clip never active, no norms, pipeline tested on one step).
   Accepted: lr 3e-3 from the first step, forced clip, gradient norms, E = 32,768 on one layer, pipeline against
   synchronous over 30 steps (§3).
5. **The pace cell is not the run** (batches made before the stopwatch, only the warmup, no dispersion).
   Accepted: batches inside the stopwatch, min, median and max of the step, CPU load; the pace at mid-run and from
   the windows of the run is a reading.
6. **The product-key router is not the phase 2 router, and its failure modes were only readings.** Accepted:
   stop rules for the dead bank and for the spikes, with a registered remedy. "Identical gating" corrected to "the
   gating formula of phase 2".
7. **Minor.** Balance loss with accumulation: declared in §8. The verdict checks registration, push and
   completed steps. The readings restart from fresh streams at every curve, so they do not depend on a resume. The
   count of the use in training counts twice (checkpointing): the use is read only in eval.
