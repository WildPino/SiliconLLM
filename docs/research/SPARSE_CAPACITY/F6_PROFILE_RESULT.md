# F6: where the time of the bank step goes at D384 (profile, reading)

2026-12-23. Addition 2 of the [finish line](F6_ARRIVO.md). It measures the bank step at D384 L10 with e2k and e16k on
the host. Hybrid core with the fused scan, 16 x 512 tokens, micro-batch 16. The script is `sc6_profile.py` and the
result is in `results/sparse_capacity/f6_profile.json`. The PC was idle: CPU load 3% before both cells, 5% and 3% after
(not VOID). This is a reading, not a gate.

## 1. The step

| | e2k (200 M total) | e16k (1.52 G total) |
|---|---|---|
| Pipelined: the rate of a run | 4.63 s | 9.16 s |
| Serial, as `sc6_time` measures | 4.85 s (4.77-4.94) | 10.96 s (10.74-11.21) |
| In F6_ARRIVO §4 (`sc6_time`) | 4.82 s | 11.04 s |
| GPU peak | 3.0 GB | 5.1 GB |
| Host private memory | 11.2 GB | 39.1 GB |

- **The serial times of F6_ARRIVO §4 are 4% (e2k) and 17% (e16k) slower than a run.** The pipeline hides most of
  the host update.
- **Tokens per arm at D384:** with the pipelined times, the tokens per arm in 4 weeks go from 0.78 G to 0.86 G. One
  set is 3 x 4.63 + 9.16 = 23.04 s.

## 2. Where it goes

The blocks are checkpointed (`sc2_model.Student.forward`), so in the backward the forward of each block runs again,
bank included. The timers show it: the sparse forward is counted twice (1.98 s at e2k, against 1.06 s for one bank
forward).

| Part, seconds per step | e2k | e16k |
|---|---|---|
| Core, forward and backward (its recompute is in the last bank row) | 0.41 | 0.43 |
| Bank forward: router, layout, unpack, gate-up, down, act_q | 1.06 | 2.22 |
| Bank forward again, in the recompute (taken equal to the first) | 1.06 | 2.22 |
| Gate-up and down backward | 1.75 | 3.01 |
| Gradient to the host | 0.04 | 0.29 |
| Rest of the bank backward: router, act_q, elementwise, recompute of the mixer | 0.29 | 0.56 |
| **Sum = GPU forward and backward** | **4.62** | **8.74** |
| Host AdamW on the CPU (of which hidden by the pipeline) | 0.24 (0.22) | 1.91 (1.80) |

- **Inside one bank forward at e2k:**
  - layout 0.18 s, gate-up 0.17 s, down 0.52 s;
  - router 0.05 s, unpack 0.02 s;
  - the rest 0.12 s.
- **The down forward costs 3 times the gate-up** (0.52 s against 0.17 s; 1.03 s against 0.28 s at e16k), and it does
  half the multiply-adds.
  - It writes the product of every pair in fp32 and then sums over the 128 slots: pairs x D = 403 M values, 1.6 GB
    per layer at e2k, in 3 chunks.
  - Its matmul runs in fp32 with an inner dimension of 8.
  - The gate-up backward has a buffer of the same size (`dpair`).

## 3. Levers

1. **The bank out of the recompute.**
   - The bank's forward is paid twice: ~1.06 s of the 4.63 s at e2k (23%) and ~2.22 s of the 9.16 s at e16k (24%).
   - The arithmetic does not change, because the recompute is deterministic: the parity is bitwise.
   - The cost is GPU memory for the bank's saved tensors. It has to be measured; the peak is now 3.0 and 5.1 GB of 12.
   - Desk estimate: one set at D384 becomes 3 x ~3.56 + ~6.94 = ~17.6 s, which is ~1.12 G tokens per arm in 4 weeks.
2. **The pair buffers of the down and of the gate-up backward.** This needs a kernel that sums the pairs of each
   token without the pairs x D buffer. Not estimated: it needs the kernel and its literature.

**Recommendation:** lever 1, before the phase 6 protocol.
- The steps: the code; the bitwise parity of one step; the GPU memory at D384 e16k and D512 e16k; the step on an idle
  PC (~30 min).
- Lever 2 comes after it, as a test with its own page.
- **What would refute it:** saved tensors that do not fit at D512 e16k, or a step that falls by less than 10% at D384
  e2k.
