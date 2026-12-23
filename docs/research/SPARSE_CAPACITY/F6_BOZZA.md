# F6: larger core with D-R from the start, the draft

2026-12-10. **Status: DRAFT.** Go-ahead given on 2026-12-10 for steps 1 and 2 of §4 (size cell and calibration). The long run is still to
be approved after the protocol. Phases 0-5 of the [plan](PLAN.md) are
finished: D-0 and D-M PASS, D-R not measurable at core D256 ([`DR_PROC_BIG_RESULT.md`](DR_PROC_BIG_RESULT.md)).

**Why.** At D256 the procedures that the core can execute saturate, and the unique ones are not executed. The bank
instead discriminates on memory (K16384: e2k 0.005, e32k 0.160). D-R asks whether the bank also helps procedures: it
needs a core that can execute them.

**Line on the thesis.** A ~20 M core stays far from the 100B. A PASS would say that, with a core that can execute the
procedures, the capacity of the bank buys procedures and not only facts. A FAIL with the explicit probe passing would
say that the bank, at this scale, holds only facts.

## 1. Size

Constraints of the machine:
- **RAM:** state of the bank on the host ≤ ~40 GB. Phase 4 used 16 bytes per parameter (25.8 GB for 1.61 G), hence
  ≤ ~2.5 G parameters. The measured resident memory was ~1.25 times the state (F5_RAM_E32K).
- **GPU (12 GB):** core and Adam (16 bytes per parameter), 2-bit codes of the bank, activations with the checkpointing
  already on. With the micro-batch that fits, plus accumulation steps.

Parameters counted with the code of the model (`sc2_model.Student`, active = 4D, experts of 8):

| Core | Core without MLP | Bank per 1k experts | Large bank (≤ 2.5 G) | Small bank (1/8) |
|---|---|---|---|---|
| D256 L8 (phases 2-5) | 4.6 M | 49 M | e32k 1.61 G | e2k (1/16) |
| D384 L10 | 11.2 M | 92 M | e24k 2.2 G | e3k |
| **D512 L12** | **22.2 M** | **147 M** | **e16k 2.36 G (37.7 GB)** | **e2k 0.29 G** |
| D768 L16 | 62.0 M | 295 M | e8k 2.36 G | e1k |

- **Proposal: D512 L12,** about 5 times the current core, with e2k against e16k. The ratio is 8 and not 16, because the
  RAM is not enough. D768 leaves a bank of only 8k experts; D384 is the fallback if D512 is too slow.
- **Both banks on the host,** so the two arms take the same code path (in phase 4 e2k was on the
  GPU).
- **The active experts go from 128 to 256** (active = 4D). The product-key router stays the one of phase 4.

## 2. Tokens and hours

- **240 M tokens per arm,** as in phase 4. The exposures of K and of the phone books stay the ones already calibrated.
  For a 22 M core that is ~11 tokens per parameter: the core is under-trained, but D-R compares arms with the same
  tokens.
- **Arms:** e2k s0, e2k s1 (the second seed that the D-R rule asks for), e16k s0. e8k only with a signal.
- **Hours measured by the size cell** (2026-12-10, `results/sparse_capacity/f6_size.json`; banks on the host,
  allocator limited to physical memory, PC in use with load 1-16%):

  | Core | Bank | Micro-batch that fits | tok/s | Hours per 240 M tokens | Private RAM of the host |
  |---|---|---|---|---|---|
  | D384 L10 | e2k | 4 (16 and 8 OOM) | 562 | 119 | 18 GB |
  | D384 L10 | e16k (1.51 G) | 4 | 291 | 229 | 45 GB |
  | D512 L12 | e2k | 4 | 358 | 186 | 19 GB |
  | D512 L12 | e16k (2.42 G) | 4 | 189 | 353 | 55 GB |
  | D768 L16 | e1k | 2 (16, 8, 4 OOM) | 134 | 498 | 22 GB |
  | D768 L16 | e8k (2.42 G) | none, not even 2 | - | - | 63 GB |

  - **Three arms** (small bank s0 and s1, large bank): D384 ~466 h (~19 days), D512 ~725 h (~30 days). D768 does not
    fit with the large bank.
  - **The VRAM limit is mostly the SSM scan, not the bank** (correction of 2026-12-11).
    - The scan holds fp32 tensors of B · L · 2D · N (N = 96) per layer.
    - Measurement: the dense D256 L8 core without a bank, at 8,192 tokens per micro-batch, reaches a peak of 10.1 GB;
      the same core with attention only, 0.86 GB (`results/sparse_capacity/attn_mech/time.json`).
    - The bank adds a transient buffer of N · k · D in fp32, which grows with D² (~4 GB per layer at D512 with 16
      sequences).
    - The first version of this draft gave the whole limit to the bank: that was wrong.
  - **The cost of the host is per step, not per token.** With steps of 2,048 tokens the update of the large bank is
    paid four times more per token: it is the difference between e2k and e16k (5.7 against 10.8 s per step at D512).
- **Two engineering levers, done on 2026-12-11** (go-ahead given; neither changes the math):
  1. **Sparse computation in blocks of tokens** (`sc4_model.n_chunks`): the buffer per pair stays below 512 MB.
     - Selftest: equal to the computation in one piece within 5e-7 relative. It is not bit for bit, because the batched
       product rounds differently with groups of different shape.
     - Deterministic: two runs are equal bit for bit.
  2. **Gradient accumulation with the bank on the host** (`sc4_host.grads_out`): the sum comes back from the host and
     is added on the GPU, in micro-batch order.
     - Equivalence with the bank on the GPU with 4 x 4 accumulation within the margin of the null twin.
     - The planted negative (overwriting instead of adding) falls outside.
  - The true hours are given by the second size cell (`sc6_size.py --full-step`, full steps of 8,192 tokens).
  - If the scan stays the limit, the missing lever is a scan that does not materialize the B · L · 2D · N tensors: to
    be proposed with the numbers of the cell.
- **Second size cell, with the levers** (2026-12-11, `results/sparse_capacity/f6_size_v2.json`; full steps of
  8,192 tokens with accumulation, PC in use with load 1-9%):

  | Core | Bank | Micro-batch x accumulation | tok/s (before) | Hours per 240 M tokens | Private RAM of the host |
  |---|---|---|---|---|---|
  | D384 L10 | e2k | 8 x 2 | 795 (562) | 84 | 19 GB |
  | D384 L10 | e16k | 4 x 4 | 334 (291) | 200 | 45 GB |
  | D512 L12 | e2k | 8 x 2 | 478 (358) | 139 | 24 GB |
  | D512 L12 | e16k | 4 x 4 | 216 (189) | 309 | 56 GB |
  | D768 L16 | e1k | 4 x 4 | 183 (134) | 364 | 22 GB |
  | D768 L16 | e8k | none, not even 1 | - | - | 64 GB |

  - **Three arms** (small bank s0 and s1, large bank): D384 ~370 h (~15 days), D512 ~590 h (~24 days).
  - **The levers give +14-42% of tok/s**, and the step stays at 8,192 tokens as in phase 4.
  - **D768 with the large bank does not fit even at micro-batch 1.** The cause is not isolated: it must be measured in
    a clean process, because after a memory error the process can retain tensors.
  - **The SSM scan stays the limit**, in memory and in time: the dense D256 core takes 2.8 s per 8,192 tokens against
    0.29 s for the attention-only core (`attn_mech/time.json`).
- **Recommendation for now:** D512 L12 stays the candidate, D384 L10 the fallback. The architecture of the core (how
  many attentions) is decided first by the mechanism test ([ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md)).

## 3. What it measures

- **D-R, primary:** the rules of `DR_PROC_BIG` (named positive, phone book decided by e2k in the band 0.05-0.50,
  ceiling of the oracle, second seed). The family of functions is the one that passes the calibration of step 2.
- **Readings:**
  - K;
  - the explicit probe;
  - validation BPB and top-1;
  - D-M at the new size: pace of the trainer, RAM of the host, tok/s and RAM of the C engine, with parity against
    PyTorch.
- **What it removes** (to be written in full in the protocol):
  - no dense arm, so D-0 is not measured again;
  - no intermediate bank, so monotonicity is not read;
  - a single seed of the large bank;
  - 240 M tokens, not an optimal training of the core.

## 4. Order, before any long run

1. **Size cell** (~2 h of GPU, go-ahead given on 2026-12-10, `sc6_size.py`): time of a step, VRAM peak and host RAM
   for D384 L10, D512 L12 and D768 L16, each with the small and the large bank on the host. From here the true hours
   and the choice of the core.
   - **First number, from the test run of the cell:** at D384 L10 only a micro-batch of 4 sequences fits (2,048 tokens,
     ~600 tok/s). The limit is mostly the SSM scan (see §2).
   - Accumulation with the bank on the host added on 2026-12-11: the steps stay at 8,192 tokens.
2. **Calibration of the explicit probe** (the rule of the PLAN, §6): a short run from scratch on the chosen core, with
   a high explicit share, threshold 0.5 and cap on hours written beforehand. The phase starts only if a family passes
   with functions unique per name, which allows a phone book with total information above the capacity of the small
   bank.
   The exact scores are also read per position: at D256 the last digit was always right and the others at ~0.21
   ([AFF_CALIB_RESULT](AFF_CALIB_RESULT.md)).
3. **Protocol,** with reviewer (rule 6: more than 10 h of GPU).
4. **The user's go-ahead.**
5. The run, in a chain with the stop after e2k s0 as in the D-R run.

**Cost before the decision on the run:** ~2 h for the cell and the cap of the calibration (to be set, in the order of
10-20 h).
