# F6: where the time of the step goes with the bank kernel (profile, reading)

2026-12-31, before the phase 6 protocol. It measures the step on lever 2 of [F6_BANK_KERNEL](F6_BANK_KERNEL.md), the
path that phase 6 runs, at D384 L10 and D512 L12: without a bank, with e2k and with e16k on the host. Hybrid core with
the fused scan, 16 x 512 tokens, micro-batch 16. Script `sc6_profile.py --kernel` (`2c8964c`); result
`results/sparse_capacity/f6_profile_kernel.json` and its log, 10:30-10:41 on an idle PC (CPU load 0-4% before each
row, 1-6% after: not VOID). A reading, not a gate.
- The parts come from the serial step with synchronized timers; they sum to the serial step within 1.6%.
- The GPU times come from torch.profiler. The rate of a run is the pipelined step.

## 1. The step

| | D384, no bank | D384 e2k | D384 e16k | D512, no bank | D512 e2k | D512 e16k |
|---|---|---|---|---|---|---|
| In a run (pipelined) | 0.753 s | 1.557 s | 4.093 s | 1.323 s | 2.591 s | 6.546 s |
| Serial, as `sc6_time` | 0.752 s | 1.763 s | 4.608 s | 1.327 s | 2.936 s | 7.387 s |
| F6_BANK_KERNEL §6 (serial) | 0.755 s | 1.757 s | 4.49 s | 1.323 s | 2.949 s | 7.197 s |
| GPU busy, share of the run's step | 99% | 95% | 54% | 100% | 95% | 55% |
| Kernels per step | 3,034 | 4,545 | 7,055 | 3,589 | 5,447 | 8,591 |

- **Without a bank and at e2k the GPU is busy 95-100% of the step.** At e16k it is busy 54-55%: there the step waits
  for the host.
- **The serial e16k rows are 2.6% slower than in §6** (4.61 against 4.49 s, 7.39 against 7.20 s). The other rows are
  within 0.5%. The difference is not explained.
- **The tokens of §6 came from serial steps; a run goes at the pipelined rate.** One set of arms is 3 steps of the
  small bank plus 1 of the large: 8.76 s at D384 and 14.32 s at D512. In 4 weeks that gives 2.26 G tokens per arm at
  D384 and 1.38 G at D512; §6's serial steps gave 2.03 G and 1.24 G.

## 2. Where it goes at D384

| Part, seconds per serial step | e2k | e16k |
|---|---|---|
| Core: the nine Mamba layers (forward, recompute, backward) | 0.431 | 0.459 |
| of which the scan's backward kernel (profiler) | 0.254 | 0.255 |
| Core: the attention layer | 0.018 | 0.018 |
| Bank forward: router and load loss | 0.055 | 0.231 |
| Bank forward: the two Triton kernels | 0.121 | 0.166 |
| Bank forward: sort of the pairs, act_q, elementwise and gathers | 0.130 | 0.163 |
| Bank backward: the four Triton kernels | 0.436 | 0.460 |
| Bank backward: elementwise in the experts | 0.120 | 0.152 |
| Bank backward: router, act_q and the rest | 0.113 | 0.279 |
| Bank backward: the gradient's copy to the host | 0.040 | 0.290 |
| Embedding, norms, head, loss, clip, GPU AdamW | 0.043 | 0.045 |
| Host update: fused AdamW on the CPU | 0.237 | 1.926 |
| Host update: zeroing of the host gradient | 0.046 | 0.415 |
| **Sum** (upload issue 0.002 included) | **1.792** | **4.606** |
| Hidden by the pipeline in a run | 0.206 | 0.515 |

**e2k, 1.76 s:**
- the bank on the GPU takes 1.01 s (57%): its six Triton kernels 0.56 s, the work around them 0.42 s, the gradient to
  the host 0.04 s;
- the core takes 0.45 s (25%);
- the host update takes 0.29 s (16%), and a run hides 0.21 s of it.

**e16k, 4.49 s (4.61 s here):**
- the host update takes 2.34 s (51%);
- the bank on the GPU takes 1.74 s (38%): kernels 0.63 s, router forward 0.23 s, the gradient's copy 0.29 s;
- the core takes 0.48 s (10%).

**In a run at e16k, the step is the host update plus the backward.**
- At D384 e16k: 4.09 = 2.34 + 1.59 + 0.16 s, the last term being the forward of the last layers and the head.
- At D512 e16k: 6.55 = 3.69 + 2.65 + 0.21 s.
- The forward hides under the update, which sets its pace layer by layer. As long as the update stays longer than
  the forward (0.67 s and 1.04 s), a second saved on the update is a second saved on the step.

**Without a bank (0.75 s):**
- the scan kernels take 0.31 s (41%). One backward call of the scan takes 9.5 times one forward call.
- the dense MLP takes 0.29 s, forward, recompute and backward.
- the cuBLAS matmuls take 0.18 s, of which 0.14 s in fp32 (`sgemm`: the dense MLP's exact ternary products, TF32 off)
  and 0.02 s in bf16. The unlock of [F6_LINUX](F6_LINUX.md) speeds up bf16 only (FP32 9.5 TFLOPS both), which is
  consistent with it moving no step.

## 3. Levers

These are desk estimates from these numbers. A set is one set of arms, as in §1.

| Lever | Arithmetic | D384 e16k | D512 e16k | e2k | A set of arms |
|---|---|---|---|---|---|
| 1. No zeroing of the host gradient | bitwise | −0.42 s (−10%) | −0.64 s (−10%) | ≤ 0.05 s, hidden | −5% |
| 2. Host AdamW at 8 threads instead of 6 | bitwise | −0.30 s (−7%) | −0.52 s (−8%) | hidden | −3.5% |
| 3. The gradient's copy on a second stream | bitwise | up to −0.29 s (−7%) | up to −0.46 s (−7%) | ≤ 0.04 s | up to −3% |
| 1 + 2 + 3 | bitwise | ~3.1 s (−24%) | ~4.9 s (−25%) | ~0 | −11%: 2.55 and 1.56 G per arm |
| 4. One-step delayed update of the bank, with 1 and 2 | changes: the bank one step stale | ~2.3 s (−44%) | ~3.75 s (−43%) | ≤ −3% | −21%: 2.89 and 1.75 G per arm |

- **Lever 1:** the first micro-batch of each step overwrites the host gradient: `grads_out` copies, it does not add.
  The zeroing pass in `HostWeights.step` therefore writes 6 GB (D384 e16k) to 9.7 GB (D512 e16k) per step for
  nothing. A per-layer flag, set by `grads_out`, keeps the zeroing for a layer without a backward.
- **Lever 2:**
  - Pass E, per layer: −15% at D384 e16k, −17% at D512 e16k. At 12 threads it gives −18% and −24%. The fused
    kernel splits rows across threads, and each row's operations are unchanged.
  - It was measured with the main thread idle. In a run, the main thread launches 4,500-8,600 kernels per step
    (under the profiler, the launch calls take 0.9-1.7 s of CPU time at e16k), so the gain has to be measured in a
    run.
- **Lever 3:** at e16k the copy runs in the backward, which is on the critical path.
- **Lever 4** is ZeRO-Offload's delayed parameter update (DPU). Read in Ren et al., USENIX ATC 2021, §5.2 and §6.2.4:
  - **How it works:** from step N, the forward and backward of step i+1 use the parameters updated with the gradients
    of step i−1, and the CPU step of step i runs beside them.
  - **When it starts:** the first N−1 steps run without it, "to avoid destabilizing the training during the early
    stages"; in their runs N = 40.
  - **Throughput:** 1.12-1.59x on GPT-2 at micro-batch 8 (Figure 9).
  - **Loss:** over 100K iterations of GPT-2 it "converges slightly slower at the very beginning ... and quickly catches
    up after 5K iterations" (Figure 12). On BERT-large fine-tuned on SQuAD, the F1 is the same, 92.8.
  - **Not covered by the paper:** a model with a fresh GPU part and a stale bank, ternary codes, and gradient clipping
    (not stated).
  - **What it needs here:**
    - two copies of the GPU codes and of the host gradient, +9.7 GB pinned at D512 e16k, ~66 GB of host memory;
    - an A/B like lever 2's.
- **The small bank's levers are on the GPU:**
  - the work around the bank kernels, 0.42 s at D384 e2k (27% of the run's step);
  - the scan's backward, 0.25 s. It writes every state to a global scratch and reads two back.
  - Neither is estimated, because each needs a kernel. On Linux, mamba_ssm's scan gave −1.3% of a step
    ([F6_LINUX](F6_LINUX.md)).

## 4. Recommendation

**Levers 1, 2 and 3, before the protocol.**
- **Why these:** they are bitwise. A digest of 3 steps equal to today's is enough, then the step in a run on an idle PC
  at the four bank sizes (~20 min).
- **Expected:**
  - the e16k step −24%;
  - one set of arms −11%;
  - 2.55 G tokens per arm at D384 and 1.56 G at D512, against 2.26 and 1.38 G in a run today.
- **Lever 4 stays out:**
  - it changes the training's maths;
  - the paper covers neither a half-stale model nor the clip;
  - at e2k it gives at most −3%.
- **What would refute it:** a digest that differs, or an e16k step in a run that falls by less than 10%.

## 5. Levers 1-3: parity (2026-12-31)

Levers 1-3 were approved, the delayed update was not. Code `82bf7d2` (`sc4_host`: `ZERO_SKIP`, `HOST_THREADS` 8,
`COPY_STREAM`); test `sc6_host_levers.py`; result `results/sparse_capacity/f6_host_levers_parity.json` and its log,
10:58-11:11.
- **The comparison:** the levers on against off (no skip, 6 threads, the copy on the compute stream), at D384 lever 2 on
  real data. Each arm runs in its own process from the same init and batches.
- **What must be equal:** every step's loss and gradient norm (hex), and one digest of the GPU parameters, the GPU
  AdamW's state and the host's masters, moments, codes and scales.

| Cell | Arms | Result |
|---|---|---|
| e2k, one micro-batch, 3 steps | off, on, planted | on = off; planted differs from step 3's loss |
| e2k, two micro-batches of 8, 3 steps | off, on | on = off (the first writes, the second adds) |
| e16k, one micro-batch, 30 steps | off, off, on | off = off; on = off |
| e16k, two micro-batches, 30 steps | off, on | on = off (the second stream with the accumulation's wait) |

- **The planted arm** has the levers on, and its first micro-batch adds to the stale host gradient. That is the fault
  lever 1 would bring if the overwrite failed, and the test sees it.
- **The GPU peak** does not change with the second stream (5.74 GB at e16k).
- **The 30-step walls** go from 128-129 s to 99 s at one micro-batch, and from 157 to 119 s at two. This is not a
  timing: the step in a run is measured on an idle PC with `sc6_profile.py --kernel --name f6_profile_kernel_levers.json`.

## 6. Levers 1-3: the step in a run (2026-12-31)

`sc6_profile.py --kernel --name f6_profile_kernel_levers.json`, code `8e09129`, idle PC 11:13-11:22. CPU load 1-7%
before each row, 1-6% after: not VOID. Against the same script without the levers (§1):

| Size | In a run, without → with | Serial | Host update | GPU busy |
|---|---|---|---|---|
| D384 e2k | 1.557 → 1.499 s (−3.7%) | 1.763 → 1.634 s | 0.285 → 0.196 s | 95 → 96% |
| D384 e16k | 4.093 → **2.985 s (−27%)** | 4.608 → 3.355 s | 2.343 → 1.505 s | 54 → 63% |
| D512 e2k | 2.591 → 2.493 s (−3.8%) | 2.936 → 2.739 s | 0.457 → 0.313 s | 95 → 97% |
| D512 e16k | 6.546 → **4.892 s (−25%)** | 7.387 → 5.696 s | 3.687 → 2.418 s | 55 → 65% |

- **The rows without a bank do not move** (0.755 and 1.320 s), and neither does the GPU peak.
- **Inside the host update at D384 e16k:**
  - the zeroing goes from 0.415 s to 0;
  - the AdamW at 8 threads goes from 1.926 to 1.503 s (−22%). In pass E it was −15%; here the main thread waits for
    the codes during the update.
- **One set of arms** goes from 8.76 to 7.48 s at D384 (−15%) and from 14.32 to 12.37 s at D512 (−14%). In 4 weeks
  that is **2.65 G tokens per arm at D384 and 1.60 G at D512** (2.26 and 1.38 G without the levers in a run; 2.03 and
  1.24 G in F6_BANK_KERNEL §6, from serial steps).
- **Against §4:** the e16k step falls by 25-27%, more than the 10% that would refute the levers, and more than the
  desk's 24%. Not refuted.
- **For the size:** at 1.60 G the nearest Pythia point of D512 at equal tokens becomes 160m step1000 (0.50 G away,
  against 0.53 G for step512). There [F6_PYTHIA_RESULT](F6_PYTHIA_RESULT.md) reads LAMBADA (its row at equal hours).
  At D384, 2.65 G stays nearest to step1000.
- **Still waiting on the CPU:** at e16k the GPU works 63-65% of the step. The host update, 1.5 s and 2.4 s, is still
  on the critical path.
