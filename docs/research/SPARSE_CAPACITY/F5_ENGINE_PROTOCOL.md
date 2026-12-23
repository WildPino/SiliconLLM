# F5: in the engine, the protocol

2026-12-07. Phase 5 of the [plan](PLAN.md), question **D-M** (the method reaches inference). First part, already done:
the RAM of e32k ([`F5_RAM_E32K.md`](F5_RAM_E32K.md)).

**Status: REGISTERED** on 2026-12-08, before the parity cells on e8k and e32k and
before the timing cell (`sc5_time.py`).

**Why.** The banks of phase 4 are trained. The engine of phase 60 has its shape fixed in the code (6 layers, 32 experts
of 128 with a dense router). The banks of this track instead have:
- 8 layers;
- a product-key router;
- 2,048-32,768 experts of 8 neurons per layer, 128 active;
- x_proj at rank 26.

A new engine is needed, `benchmarks/sparse_capacity/sc5_engine.c`, which reads the shape from the file.

**Line on the thesis.** The thesis wants models with many more parameters than the active RAM, fast on a normal PC.
This phase measures two things on the real model, not on a kernel:
- how much a token costs when the bank grows 4 times at fixed active parameters;
- how much RAM the bank takes in the engine (2-bit codes plus the scales).

A PASS says nothing about quality at a larger scale, nor about speed with a larger core.

## 1. What is built

- **The engine** (`sc5_engine.c`), one token at a time, with the state carried forward:
  - **Core in fp32,** as in training:
    - SSM scan and causal conv;
    - SWA ring of 128;
    - RMSNorm;
    - head.
  - **Router:**
    - q = Wq x;
    - s1 = K1 q1 + b1, s2 = K2 q2 + b2;
    - exact top-128 of s1_i + s2_j, among the top-k1 × top-k2, merged with a heap;
    - weights softmax(chosen) × k. x is not quantized.
  - **Experts:**
    - A1 on x;
    - gate and up as integer products with the packed ternary rows (4 trits per byte), with the AVX2 sign
      trick;
    - dReLU with the gate, times the router weight;
    - A2 per expert;
    - down with the scales per (expert, output), through a per-byte table;
    - the 128 outputs summed in slot order.
  - **Determinism:** the threads split only independent outputs. Every sum has a fixed order, so the logits do not
    depend on the number of threads.
- **The export** (`sc5_export.py`), from the final checkpoint of phase 4:
  - codes and scales as `sc2_model.w_q` of the fp32 masters;
  - for e32k it counts the bytes of the codes that differ from those of the kernel the run was trained with.
- **The reference** (`sc5_parity.py`):
  - the phase 4 model in fp32 on the GPU, without autocast and without TF32;
  - it reads the checkpoint, not the engine file: a layout error in the export shows up as a failed parity.

**Development on e2k.** The engine is written and debugged on e2k, which is therefore the development arm. The cells
that decide are on e8k and e32k, never passed through the engine before the registration.
- An error found on e2k: the token offset read at 32 bits (`long` on Windows). The first two tokens matched by
  chance.
- After the fix, the parity on e2k passes with the thresholds of §3.

## 2. Cells

| Cell | What | Machine |
|---|---|---|
| P, parity | e8k and e32k (e2k as a reading). 65,536 validation positions: 128 windows of 512, state reset at every window. Logits of the engine at 1 and at 6 threads, of the reference, of the null twin and of the planted control | Any (it is not a timing) |
| T, timing | e2k, e8k, e32k, at 1 and at 6 threads. 4,096 validation tokens one at a time, 5 repetitions after 64 warmup tokens | Idle: the D-R run paused |

- **The null twin:**
  - it is the reference with every `nn.Linear` summed in two halves of the input, that is a legitimate reordering of
    the sums in fp32;
  - it measures how far two correct fp32 implementations drift apart on this model, including the flips of the A1 and
    A2 quantizers at the boundary of a rounding.
- **The planted control:** the engine with A2 skipped (the hidden layer goes to down without quantization). It is a
  plausible error, which the parity must see.

## 3. Gates

**G-P, parity**, for e8k and for e32k:
1. The top-1 of the engine diverges from that of the reference on at most max(3 × that of the null twin; 0.1%) of the
   positions.
2. |BPB of the engine − BPB of the reference| ≤ max(3 × that of the null twin; 0.00002).
3. The logits at 1 and at 6 threads are bit-for-bit equal.

- **Trivial control:** the planted control must fail 1 or 2 with the same thresholds, otherwise the gate is VOID (it
  does not see a known error).
- Beside it the top-1 against the true token is reported, for the engine and for the reference.
- **The two floors are calibrated on e2k,** the development arm (`results/sparse_capacity/f5_parity_e2k.json`):

  | e2k | Top-1 different | ΔBPB |
  |---|---|---|
  | Null twin | 0.058% | 0.000008 |
  | Engine, 1 and 6 threads (bit-for-bit equal) | 0.085% | 0.000011 |
  | Planted (A2 skipped) | 0.565% | 0.000050 |
  | Threshold | 0.174% | 0.000023 |

  - The planted control fails both criteria.
  - With the floors of the draft (0.2% and 0.001) the BPB criterion did not see it.

**G-T, the cost of a token does not depend on the bank**, at 1 thread:
- the median tok/s of e32k is at least 0.8 of that of e8k;
- the worst case too (the minimum of e32k over the maximum of e8k) stays above 0.75.
- The same ratio at 6 threads is a reading.
- **Trivial control:** e2k against itself in two series of 5, that is the dispersion of the ratio.

**D-M, phase 5: PASS if G-P and G-T pass.**

**Readings:**
- absolute tok/s per arm and per thread;
- resident RAM of the engine against the file size: codes, scales and core;
- BPB of the engine against the phase 4 validation BPB, which was in bf16;
- bytes of the codes that differ between the export and the kernel for e32k.

## 4. What it removes from the design

| Element | Here | Why |
|---|---|---|
| Block prefill, batch | no: one token at a time | It is the use case of a PC; prefill does not change the cost of the bank per token |
| Fast exp (polynomial, E3.5 of phase 60) | no: `expf` from libm | Correctness first; it is added only with its parity |
| Reuse of experts across tokens, speculation | no | Outside this phase |
| Ternary core | no: the core is in fp32, as in training | The design quantizes only the bank |
| AVX-512, VNNI | no: AVX2 and FMA | Portability across the x86-64-v3 class; the 3600X is the floor |
| Sampled generation | no: forced validation tokens | Same cost per token, and it is comparable with the reference |

## 5. Literature and known failure modes

- **Product keys** (Lample et al. 2019, arXiv 1907.05242, §3.1): the top-k over the Cartesian product is exact among
  the top-k of the two halves. The engine uses it as training does, without approximations.
  - Known failure mode: an approximate top-k changes the experts. Here the heap is exact, and the parity checks it.
- **Ternary products on CPU** (T-MAC, bitnet.cpp, already cited in [`LITERATURE.md`](LITERATURE.md)): per-byte tables
  and the sign trick are known.
  - Known failure mode: an accumulator that overflows. Here |x| ≤ 63, with sums in int16 in pairs and int32 after.
- **Quantizers at the boundary:** a reordering of the sums in fp32 changes a rounding and flips an A1 or A2
  activation. That is why the parity threshold is measured on the null twin and is not zero.

## 6. Predictions and conduct

- **Predictions:**
  - G-P passes for both arms;
  - G-T between 0.85 and 1.0. The bank of e32k (~690 MB) does not fit in the cache like that of e8k (~170 MB), but per
    token ~200 KB per layer are read in both;
  - tok/s at 1 thread between 60 and 200.
- **Order:**
  1. export of e8k and e32k and the references, on the GPU (minutes, even with the D-R run going, because it is not a
     timing);
  2. dump of the engine and parity verdict;
  3. the T cell, with the D-R run paused (`PAUSE` file), a booking and the machine idle;
  4. the pause removed.
- **Reviewer** (rule 6): not required, because no cell spends more than 10 h of GPU and the metrics are those of
  phases 60-63 (parity against a reference, tok/s with the dispersion).
