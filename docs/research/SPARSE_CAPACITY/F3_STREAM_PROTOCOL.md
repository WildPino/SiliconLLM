# F3: the method, the bank in RAM by streaming, the protocol

2026-11-26. Phase 3 of the [plan](PLAN.md), question **D-M** (the method). Code in `benchmarks/sparse_capacity/`
(`sc3_stream.py`, `sc3_train.py`); the verdict is computed by `sc3_verdict.py` with the rules of §5, written here before
the run.

**Question.** Does the trainer that keeps the bank in RAM and brings it to the GPU at every step train like the GPU-only
trainer of phase 2, and how much does it cost per bank parameter?

**Line on the thesis.** It is a mechanism test. The m16 bank (101 M parameters, 1.6 GB with the state) fits in VRAM:
here that is needed, because the gate asks for a GPU-only reference. A PASS says that the method is right, on the path
that will be needed beyond VRAM, and measures its cost per parameter. It does not show a bank beyond VRAM: that is
phase 4. Mechanism-test budget: one run.

## 1. The method

Sources, already read in [`LITERATURE.md`](LITERATURE.md): OOM (fp32 master and Adam moments on the host, weights brought
to the GPU, AdamW on the CPU), ZeRO-Offload (gradients and optimizer step on the CPU), ES-MoE (experts and state on the
host, brought to the GPU in a pipeline).

- **What lives where:**
  - **host (RAM):** the expert weights in fp32 (Wg, Wu, Wd), their gradients and the two AdamW moments;
  - **GPU:** core, router, embedding and head, with their AdamW, as in phase 2.
- **One step:**
  1. in each layer the router runs on the GPU and picks the top-128 per token;
  2. the union U of the experts picked in the batch is gathered on the host into a pinned buffer (a single one, as large
     as the bank of one layer) and copied to the GPU;
  3. the bank math runs only on U. The ternary scales are per expert row, so restricting to U changes nothing. Only the
     small inputs stay on the GPU, not the weights;
  4. in the backward the weights of U are fetched again from the host, the bank is recomputed, and the gradients of U go
     back to the host. With the activation checkpointing of phase 2 the weights pass three times per step: forward,
     recompute, backward;
  5. the norm clip counts the GPU gradients and those of U, in the same order and with the same formula as
     `clip_grad_norm_`;
  6. AdamW on the GPU for the rest, AdamW on the host (fused, 6 threads) for the whole bank.
- **Synchronous.** No delayed update: ZeRO-Offload uses a one-step one, but it changes the math.
- **Known failure modes:**
  - the Adam step on the CPU: ES-MoE finds it "31x slower", 1b 2 ns per parameter. PyTorch's fused AdamW for the CPU
    does 1.08 ns per parameter on 101 M (measured with the GPU busy with another job);
  - the delayed update: there is none here;
  - weights out of sync between host and GPU: the controls of §3 look for them.

## 2. What is compared

- **Reference:** `f2_m16_s0`, already trained and committed. Val BPB 1.0039, top-1 0.6217, 12.23 h (1,363 tokens/s).
- **Run:** the same arm with the same seed. Same code for data, batch order, schedule, evaluation and probes
  (`sc2_train`); same initialization (the model is built on the host as in phase 2, then the experts stay there). The
  runner refuses if the phase 2 code, torch or the data are not those of the reference.
- **Only one thing changes:** where the experts live and how they are updated.
- **U.** Usually U = E (512 tokens per expert per step), but not always: in the reference 12 logged steps out of 148
  have less than 100% of the experts used (at the minimum 99.4%). The run logs the minimum and the maximum of U.

## 3. Planted and trivial controls

- **Selftest** (14 checks, plus the 15 of phase 2):
  - the streaming bank against the phase 2 one, with U smaller than E: identical forward and gradients, zero gradient
    outside U, weights fetched twice (forward and backward) and not kept;
  - checkpointing on and off give the same gradients;
  - **one step from the same state:** the reference does 3 steps, its model and its moments are copied into the
    streaming model, then both do one step. Loss, norm before the clip, bank and rest match within 1e-6 relative (on
    the CPU they match exactly);
  - **planted negative:** the same step with a bank left frozen is off by more than 1e-3 (it is off by 7e-2);
  - **resume:** a checkpoint written and read with the run's code, then the next step, matches exactly;
  - the final weights load into the phase 2 model and give the same logits.
- **Dry at the real shapes, on the real data, from the trained state of the reference** (its `last.pt` at step 7,324,
  with the moments): three steps from the same state, the planted negative, the resume and the timings. The numbers are
  in `results/sparse_capacity/f3_dry_20261126_155517.json` (§8).
- **In the run, step 0:** loss and gradient norm before the clip must be those of the reference (7.7810078 and
  0.71231025) within 1e-6 relative. Otherwise the run stops at once: VOID. A whole different bank moves the loss at
  step 0 by about 0.002 (m4 and m64 against m16), so a tolerance of 1e-3 would not be enough (reviewer, objection 1).
- **Why not a comparison over many steps.** The ternary weights flip on differences of 1e-7, and two correct
  trajectories separate after a few steps: on the CPU, before aligning the clip order, 1e-3 of loss in 6 steps. This is
  why correctness is judged from the same state, and the run on seed noise.
- **The plan's gate alone does not tell another seed apart.** Tried with `f2_m16_s1` in place of the run: it passes
  (−0.0021, curve at worst 0.0073). This is why there is also the strict condition of §5, and exactness is given by the
  controls above.
- **Trivial control of the BPB:** the temperature chosen on the first half of the val, as in phase 2. Beside the BPB,
  always the top-1.

## 4. Measurements

- BPB and top-1 on the val (2 M tokens), the curves every 1,000 steps, P62, K and R: the same code as phase 2.
- **Pace:** run tokens divided by training hours, curve evaluations included, as for the reference.
- **Step timings** every 50 steps, with synchronization: forward and backward, gathering and copying of the experts (and
  how many per layer), return of the gradients, AdamW on the GPU, AdamW on the host, minimum and maximum of U.

## 5. Outcomes (registered)

σ = 0.005, the R1 floor and the plan's gate. σ between seeds measured in phase 2: 0.0019.

| Outcome | Condition | Decision |
|---|---|---|
| VOID | run not pushed or with changes, steps other than 7,324, non-finite value, step 0 different from the reference (§3), phase 2 code, torch or data different from the reference, curve points different | fix and repeat |
| **PASS** | three conditions together: (1) plan: \|BPB(stream) − BPB(ref.)\| ≤ 2σ = 0.010 and every curve point within 0.010; (2) strict: BPB(stream) − BPB(ref.) ≤ 2·√2·0.0019 = 0.0054 (two deviations of the difference between two runs, one-sided: a subtle error makes it worse); (3) pace ≥ 0.5 of the reference's | phase 4 is detailed (PLAN) |
| FAIL | one of the three is missing | a page with one recommendation (rule 7) |

**Readings, not gates:**
- the step timings and the method's cost per bank parameter (gathering, return, AdamW on the host);
- **the projection for phase 4,** linear: cost at 20 and 40 GB of bank with the state, if every expert is touched, and
  the pace against the m1 step of phase 2 (3.62 s, the active compute). It is a lower bound on the cost: no pressure on
  VRAM, no per-expert kernel;
- P62, K, R and the top-1 difference;
- the CPU load from other jobs (from the machine bookings).

## 6. Prediction (registered)

- **PASS.** |ΔBPB| ≤ 0.005: an equal seed is not an equal trajectory (§3), so the gap is at the level of seed noise.
- **Pace 0.93-0.99 against the reference.** From the dry, 1,341 tokens/s without the evaluations against 1,363 with the
  evaluations: the method costs about 5% of the step (§8).
- **The pace gate cannot fail at m16** (reviewer, objection 4). The reference spends almost the whole step in the dense
  product over all the E·h, which the method redoes the same. The number that matters is the cost per parameter.
- **Prediction against the goal, for phase 4 (rule 5).** With the dry's cost (3.1 ns per parameter), at 20-40 GB of
  bank the step grows by 3.9-7.9 s. Against the active compute of m1 the pace drops to 0.48-0.32, **below the plan's
  0.5** (§8). So phase 4, as it stands, would fail its pace.
  - **The decision that changes:** the phase 4 protocol must remove at least half of the cost per parameter, with one
    or more levers already measured: per-row Adagrad on the host (3-4 times less than Adam in 1b, with its quality
    gate), bf16 weights on the bus, overlapping transfers and compute, removing the third pass of the weights.
  - **The "GPU-only" pace beyond VRAM** has no trained reference. The m1 step is proposed (same core, same k, same
    active compute, all on the GPU): to be decided at the end of the phase with the plan.

## 7. What it removes from the design

| Element | Here | Why, and in which direction it can be wrong |
|---|---|---|
| Bank beyond VRAM (the method's thesis) | m16, 1.6 GB with the state | the gate asks for a GPU-only reference, which beyond VRAM does not exist. Phase 4 takes it beyond |
| Bringing only the picked experts | implemented (U); at m16 U is almost always E | the U < E case is tried by the selftest and by the few steps of the run. The measured transfer is almost full: an upper bound |
| Per-expert kernel (grouped GEMM) | no: dense product over the U·h, like the reference | needed for exact equivalence. Beyond VRAM, with U ≫ k, it costs U/k times the active compute and sums in another order: phase 4 must change it, and that kernel is not certified here |
| Overlapping transfers and compute | no: synchronous gathering layer by layer | the measured cost is an upper bound |
| Weights fetched three times per step | yes (forward, checkpoint recompute, backward) | the minimum is two. The measured cost counts all three |
| Pinned buffer | a single one, as large as the bank of one layer (4 bytes per parameter / L) | beyond VRAM it must be split into pieces if a layer exceeds the pinnable memory. Windows limits large pinned allocations: not tried beyond 50 MB per name |
| AdamW only on the touched experts | no: dense AdamW on the whole bank, like the reference | a sparse one changes the math (moments and weight decay of those not picked). Beyond VRAM it costs as much as the whole bank: it is the item the projection multiplies |
| bf16 weights on the bus (OOM) | fp32 | needed for exact equivalence. bf16 halves the bytes of the transfer |
| Per-row Adagrad (1b: 3 to 4 times faster on the host) | AdamW | its quality gate (b) is needed first |
| Gradient accumulation | no, one micro-batch per step (m16 already has it) | m64 used accumulation 4: it must be added for phase 4 |
| One slot per expert on the CPU | no | 1b (GRIGIO (grey)) says streaming |
| Dedicated machine | no | the pace has a wide gate. The load from the other jobs is read from the bookings |

## 8. Independent reviewer and dry

A reviewer without the conversation read the thesis, the plan, the results of 1b and of phase 2, this protocol and the
code, and raised 9 objections.

| # | Objection | Answer |
|---|---|---|
| 1 | Blocking: step 0 at 1e-3 does not tell a wrong bank apart (a whole different bank moves the loss by 0.002) and does not stop the run | Fixed: loss and norm before the clip within 1e-6 relative of the reference values, and the run stops at once |
| 2 | Trained state and resume never tried | Fixed: dry from the reference state at step 7,324, with the moments; resume tried in the selftest and in the dry |
| 3 | The gate at 2σ = 0.010 is 5 times the measured gap between seeds | Added the strict condition, one-sided: ≤ 0.0054 (§5) |
| 4 | The pace cannot fail at m16, and the denominator is inflated by the dense product | Declared (§6); projection for phase 4 against the m1 step and prediction against the goal with the decision that changes |
| 5 | The certified code is not the phase 4 one (weights kept on the GPU, buffer as large as the whole bank) | Fixed: the weights are fetched again in the backward and the buffer is one, as large as one layer. The per-expert kernel stays out, declared (§7) |
| 6 | Wrong facts: U = E always; top-1 of the reference | Fixed (§2) |
| 7 | The runner does not check that the reference is the same code, torch and data | Fixed: it refuses, and the verdict gives VOID |
| 8 | The dry is not logged | Fixed: `f3_dry_<data>.json` committed before the push |
| 9 | The estimate for phase 4 is optimistic | Labeled as a lower bound on the cost (§5) |

**Dry** (`results/sparse_capacity/f3_dry_20261126_155517.json`, commit `3e568b2`): real shapes, real data, from the
reference state at step 7,324, lr of step 7,000.
- **One step from the same state,** three times: loss, norm before the clip and rest identical (0); bank within 1.3e-7
  relative, that is AdamW on the GPU against AdamW on the host.
- **Planted negative** (bank of layer 0 frozen): 6.1e-4 on the bank, 4,700 times the gap of the correct method.
- **Resume:** loss and parameters identical.
- **U:** 2,048 experts out of 2,048 in every layer; weights fetched 3 times per step.
- **Step timings** (median, s): 6.11 in all; inside forward and backward, gathering 0.167 and return of the gradients
  0.060; AdamW on the host 0.089, on the GPU 0.002. That is 1,341 tokens/s without the evaluations, against the 1,363
  of the reference with the evaluations.
- **Cost of the method:** 0.316 s per step, 3.1 ns per bank parameter (5% of the step at m16).
- **Projection for phase 4** (lower bound on the cost): at 20 GB of bank with the state +3.9 s per step, pace against
  m1 at most 0.48; at 40 GB +7.9 s, at most 0.32. Below the plan's 0.5 in both cases (§6).
- **Memory:** the dry holds the reference and the streaming model together, and reaches 11.0 GB of VRAM; the run holds
  only one.

## 9. Execution

- **Where:** on the 3060, with the CPU free for the host AdamW (6 threads). The run is queued in the machine bookings
  and starts by itself when the GPU and the CPU are free.
- **Command:** `python benchmarks/sparse_capacity/sc3_train.py --run --data-dir <pacchetto m0> --ckpt-dir <E:>`.
  - The runner refuses if the apparatus has uncommitted changes, if HEAD is not pushed, if the GPU is not the 3060, if
    the reference is missing or different (code, torch, data), or if one of the selftests fails. It prints and saves the
    CONFIG.
  - It stops on a non-finite value and on a different step 0. It saves every 30 minutes (host weights and moments
    included); after a crash it restarts with `--resume`.
- **Duration:** about 12.5 h (from the dry: the step like the reference, plus the evaluations).
- **Verdict:** `python benchmarks/sparse_capacity/sc3_verdict.py`.
- **Artifacts:** `results/sparse_capacity/f3_stream_m16_s0/` (`config.json`, `train.jsonl`, `result.json`). The final
  weights, in the phase 2 model format, stay out of git, with the SHA-256 in the log.
