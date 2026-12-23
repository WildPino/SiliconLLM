# F4: beyond VRAM, the result

2026-12-07. Phase 4 of the [plan](PLAN.md), question **D-M** and phase gate on log E. Protocol:
[`F4_BEYOND_VRAM_PROTOCOL.md`](F4_BEYOND_VRAM_PROTOCOL.md) (registered `e0d50f3`, readings added before the runs
`4325d82`). Verdict of `sc4_verdict.py`, in `results/sparse_capacity/f4_verdict.txt`. Chain `sc4_chain.py` from 28-11
14:17 to 07-12 16:20, all runs at commit `4325d82`, no stop rule triggered.
- e2k was resumed twice from the checkpoint of step 11,282, after a restart and a shutdown of the machine.
- The resume is identical bit for bit (§3 of the protocol). In the e2k log steps 11,282-11,600 appear twice.

**Outcome: D-M PASS (G0 and G1); phase gate G2 PASS, on the threshold.** A bank of 1.61 G parameters, with 25.8 GB of
state on the host, trains on this PC with the math of the GPU-only run, at 71% of the pace of the same code on the GPU.
The BPB still goes down from 8 k to 32 k experts, by 0.0052 against a threshold of 0.005.

**Line on the thesis.** It is the minimum result of the plan (§2): a measured method that trains beyond VRAM on a
consumer PC. The cost of the host grows linearly with the bank. On reasoning (D-R) it brings no signal (§3).

## 1. Gates

| Gate | Measurement | Threshold | Outcome |
|---|---|---|---|
| G0, long equivalence (e2k-h − e2k, BPB of the curves) | step 2,000 +0.0053; step 4,000 −0.0008 | ≤ 0.010 | PASS |
| G1, pace (e32k / the fastest of e2k and e8k) | 926 / 1,306 tokens/s = 0.709 | ≥ 0.5 | PASS |
| G2, monotonicity of the val BPB | e2k 0.9230 > e8k 0.9139 > e32k 0.9087 | monotone | yes |
| G2, last step e8k → e32k | +0.0052 | ≥ 0.005 | yes |
| G2, trivial control: half B of val at the temperature of half A | +0.0062 (temperature chosen 1.0) | ≥ 0.005 | yes |

- **Top-1 on val:** 0.6442, 0.6472, 0.6494. It rises with E like the BPB.
- **What a single seed supports.** The gain e8k → e32k is 1.9 σ of the difference (σ ≈ 0.0027). With a true gain of
  zero, G2 passes about 3 times in 100; with a true gain of 0.005, once in two (protocol §4).
- **The e8k − e32k gap in the curves:** +0.0032 at step 14,000 and +0.0039 at the end, i.e. +0.0007 against the 0.002
  of the rule. It no longer grows: with these tokens the gain from 8 k to 32 k experts is the one measured. Between e2k
  and e8k the gap still grows (+0.0035 → +0.0088).
- **Predictions:**
  - G1 (0.6-0.8; against m1 0.35-0.45) and G2 (0.003-0.012) were right;
  - G0 was "within 0.005" and came out at 0.0053 at step 2,000.

## 2. Readings (not gates)

- **The pace:**
  - against m1 of phase 2 it is 0.374. Already e2k, all on the GPU, does 0.528: a good part of the distance from m1 is
    paid by the sparse compute;
  - the exposed host cost is 0.81 s on a step of 8.85 s;
  - **projected pace** with the sparse compute at the cost of the dense bank of m1: 3.31 + 0.61 (routing) + 0.81 (host) =
    4.73 s per step, i.e. **0.70 of m1**. The bound, with the whole host update exposed (2.39 s), is 0.52;
  - in the run, median of the windows: e32k 921, e2k 1,310 tokens/s, i.e. 0.70. The pace cell holds for the whole run.
- **Run hours:** e2k 55.8, e8k 65.5, e32k 75.4, e2k-h ~6.5. In all about 205 h against the ~220 estimated.
- **Host RAM of e32k:** during the run the trainer occupied much more than the 25.8 GB of estimated state. The cause is
  looked for at the start of phase 5; the numbers are reported when they are explained. The run finished without errors.
- **Use of the experts** (final eff_min): 0.940, 0.847, 0.694. In e32k it stayed between 0.69 and 0.74 for the whole run,
  above the floor of 0.5. The maximum load over the mean: 2.5, 4.1, 8.3.
- **K, the phone book** (memorization; phone books of 256, 2,048 and 16,384 entries):

  | Arm | K256 | K2048 | K16384 | Primary K |
  |---|---|---|---|---|
  | e2k | 1.000 | 0.921 | 0.006 | 0.642 |
  | e8k | 1.000 | 0.953 | 0.054 | 0.669 |
  | e32k | 1.000 | 0.964 | 0.160 | 0.708 |

  K16384 is read on 4,096 entries, with a standard error of about 0.006: the large bank memorizes much more. The
  BPB measures a small gain, K a large one.
- **Exposures per entry** (recounted on 2026-12-23 from `results/sparse_capacity/f4_e32k_s0/result.json`, `counts.k` =
  18,889 K windows of 513 tokens, ~18.8 tokens per entry, phone book chosen at random among three): K16384 ~10.5, K2048
  ~84, K256 ~670. DR2 and DR_PROC_BIG report 14 and 111, about a third more.
- **P62** (BPB, top-1): e2k 0.9696 and 0.6105; e8k 0.9623 and 0.6134; e32k 0.9614 and 0.6144.

## 3. D-R

- **The registered fallback:** the explicit phone book in e32k is at 0.924, against 0.043 for the strongest control,
  with a margin of 0.881 (195 standard errors). It passes: **D-R is measurable at core D256** and the dedicated phase
  with a larger core does not open.
  - The explicit probe passes also in e2k (0.876) and in e8k (0.850), against +0.020 in m1 in the second calibration.
    What makes it measurable is the new regime (product-key router, 4 times the tokens of phase 2), not the large bank.
- **The rule on named P:** NO SIGNAL.

  | Phone book | e2k | e8k | e32k | Strongest control | e32k − e2k |
  |---|---|---|---|---|---|
  | P64 (n 256) | 1.000 | 1.000 | 1.000 | 0.090 | 0.000 |
  | P512 (n 2,048) | 0.998 | 0.999 | 0.977 | 0.047 | −0.021 (−6.2 standard errors) |

  - **P64 is saturated** in all arms: with these phone books the rule could not show a gain on P64.
  - On P512 e32k is below e2k by 0.021, i.e. by 6.2 standard errors.
  - The registered signal is absent. Phone books that the arms all learn do not distinguish the banks.

## 4. What it says

- **The method holds at the size of phase 4.**
  - Equivalence over 4,000 steps within the tolerance of the curves.
  - A pace at 71% of the same code on the GPU.
  - The host costs 0.81 s exposed per step.
  - With a sparse compute as fast as the dense bank, the pace would stay at 0.52-0.70 of m1.
- **log E still pays, a little on the BPB and a lot on memory.**
  - e8k → e32k is worth 0.0052 on the BPB, with a single seed, and the gap no longer grows.
  - On the 16,384-entry K phone book the large bank is almost 3 times e8k (0.160 against 0.054).
  - It is the picture of the MoE literature (§4 of the plan): the bank brings knowledge.
- **On reasoning nothing is seen.** The named probes are saturated or against the large bank.

## 5. Recommendation

**Phase 5 of the plan, in the engine, with e8k and e32k as the two bank sizes.**
- Export of the two final checkpoints into the C engine, logit parity with PyTorch, tok/s in inference.
- The two banks are already trained, with the same core and the same tokens. The final checkpoints (step 29,296) are in
  `E:/SiliconLLM_Artifacts/sparse_capacity/f4/<braccio>/last.pt`, with this SHA-256:
  - e2k: `677fe0a7d27f341cf1bcdfa307931441e9cb45d043a9e465d9daf229f21ccdb4` (1.27 GB);
  - e8k: `7902950768aa8b0760c0d4f9cef3ab017b81ce5919421fcbcf9f1061846480be` (4.89 GB);
  - e32k: `d61083d2b7a87730574818f0ffad1932e6a64a808bced317629507cb917a6389` (19.4 GB).
- D-R stays "not shown" at this scale: the readings of this phase are registered. A reasoning probe that does not
  saturate must be designed, but it does not block phase 5.

**What would refute it:** a second seed of e8k and e32k giving a gain below 0.005. But K16384 (0.054 → 0.160) is far
outside the noise and points in the same direction.
