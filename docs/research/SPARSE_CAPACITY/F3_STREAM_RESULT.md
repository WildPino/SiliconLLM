# F3: the method, the bank in RAM in streaming, the result

2026-11-27. Phase 3 of the [plan](PLAN.md), question **D-M**. Protocol: [`F3_STREAM_PROTOCOL.md`](F3_STREAM_PROTOCOL.md)
(registered before the run, `f91e0b4`). Verdict of `sc3_verdict.py`, copied into
`results/sparse_capacity/f3_verdict.txt`. Run: `results/sparse_capacity/f3_stream_m16_s0/`, commit `130a22b`, from
26-11 18:31 to 27-11 07:34, 12.62 h, without resumptions.

**Outcome: PASS.** The trainer with the bank in RAM trains like the GPU-only one of phase 2, at 97% of its pace.

**Line on the thesis.** It is a mechanism test, as declared. It says that the method is right on the path that will be
needed beyond the VRAM (weights fetched again in the backward, a buffer as large as one layer) and how much it costs:
3.3 ns per parameter of the bank. It does not show a bank beyond the VRAM: that is phase 4.

## 1. Gate

| Condition | Measurement | Threshold | Outcome |
|---|---|---|---|
| Step 0 equal to the reference | loss 7.7810078 and norm 0.71231025, relative difference 0 and 0 | ≤ 1e-6 | ok |
| Equivalence of the plan | ΔBPB val −0.0005 (−0.1σ); curve at worst 0.0042 (step 2,000) | ≤ 0.010 | PASS |
| Strict equivalence, one-sided | ΔBPB −0.0005 | ≤ 0.0054 | PASS |
| Pace | 1,321 against 1,363 tokens/s: 0.969 | ≥ 0.5 | PASS |

- **BPB and top-1:** stream 1.0034 against 1.0039; top-1 0.6222 against 0.6217 (+0.0005).
- **Trivial control (temperature on the first half of val):** 1.0257 against 1.0265. The same gap: the temperature
  does not move the comparison.
- **Curves** (stream − reference, every 1,000 steps): +0.0009, −0.0042, −0.0034, −0.0015, +0.0006, −0.0006, −0.0020,
  −0.0018. They stay within the gap between the two seeds of phase 2 (at most 0.0073).
- **The prediction** (PASS, |ΔBPB| ≤ 0.005, pace 0.93-0.99) is right.

## 2. Readings (not gates)

- **Step times** (median, s): 6.19 in total; gathering of the experts 0.176 (3 per layer), return of the gradients
  0.060, AdamW on the host 0.093, AdamW on the GPU 0.002.
- **Cost of the method:** 0.330 s per step, 3.27 ns per parameter of the bank (dry: 3.14). It is 5% of the step at m16.
- **U:** between 2,035 and 2,048 experts per layer out of 2,048. The transfer is almost full, as predicted.
- **P62:** 1.0501 against 1.0499. **K:** 0.349 against 0.350.
- **R:** 0.008 against 0.254. It is not a signal of the method: R is bimodal across seeds already in phase 2 (m16 s1: 0.001) and
  D-R was declared not measurable with this probe.
- **Projection for phase 4** (linear, lower bound of the cost): at 20 GB of bank with the state +4.1 s per step,
  pace against the step of m1 (3.62 s) at most 0.47; at 40 GB +8.2 s, at most 0.31.

## 3. What it says

- **The method is right.** Step 0 is identical and a step from the same state is identical (dry, protocol §8). After
  7,324 steps the BPB is 0.0005 from the reference, within the seed noise.
- **The cost is not the transfer on the bus but the work per parameter:** gathering and copy (53%), AdamW on the host
  (28%), return of the gradients (18%). Everything scales with the bank, not with the active compute.
- **The prediction against the goal holds up:** at 20-40 GB the pace drops below the 0.5 of the plan. Phase 4, as it is,
  would fail its pace gate.

## 4. Recommendation

**The new R probe, as per the plan, and then the phase 4 protocol with two more things.**
- Remove at least half of the cost per parameter with the levers already known:
  - weights in bf16 on the bus;
  - two passes of the weights per step instead of three;
  - transfers overlapped with compute;
  - Adagrad per row on the host, with its quality gate.
- A dry run that measures it before the run.
- **The "GPU-only" pace of phase 4** is measured against the step of m1, which has the same active compute all on the
  GPU. To be registered in the plan.

**What would refute it:** if at 20 GB the measured cost, with the levers, stayed above 3.6 s per step.
