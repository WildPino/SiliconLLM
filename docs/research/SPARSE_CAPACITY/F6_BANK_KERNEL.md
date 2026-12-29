# F6: the bank kernel, before the phase 6 protocol (levers 1 and 2)

2026-12-29. Before the protocol of phase 6, which runs with the bank alone (decision of 2026-12-29, [PLAN](PLAN.md)
§5). It follows §3 of the [profile](F6_PROFILE_RESULT.md). It is a test of mechanism on the step. Lever 1 does not
change the model; lever 2 changes only the rounding of the gradients.

**The reference** is the step of the bankless model at the same active parameters: 0.756 s at D384 L10 and 1.324 s at
D512 L12 (`f6_cores_time_dense.json`). Today the bank step is 4.63 s at D384 e2k, in a run, and 9.16 s at e16k
(`f6_profile.json`): 16% and 8% of the reference. Each lever is given as this fraction.

## 1. Literature read (rule 2)

Read on 2026-12-29, on the arXiv HTML text.

- **ScatterMoE** (Tan et al. 2024, arXiv 2403.08245):
  - it sorts the indices, not the data, and pads the indices (§3.1);
  - `scatter2scatter` fuses the grouped GEMM with scattered reads and writes, and so skips the group-and-copy step
    (§3.2);
  - in ParallelLinear (Algorithm 1) the (T·k, d) output is written and then reduced with a bmm: the sum over the k
    experts is not fused. The gradient to the input comes out per (token, expert), and the text does not say how the k
    copies are summed;
  - weight gradients: grouping, then `groupXTY`; "we tested scatterXTY and found it to be slower than a grouping
    operation followed by groupXTY" (footnote 5);
  - measured with 8 to 64 experts and k up to 30, on A100s: 38.1% faster than Megablocks on a 1.5 B Mixtral-style
    model, 66.2% of its memory in training (§4). Nothing on the precision; no kernel for decoding (§5).
- **Memory Layers at Scale** (Berges et al. 2024, arXiv 2412.09764, §3.1.4):
  - the lookup is an EmbeddingBag. Their CUDA kernels reach 3 TB/s of an H100's 3.35 in the forward, against less
    than 400 GB/s for PyTorch's;
  - the backward is the hard part, because several output gradients go to the same weight row:
    - "atomics" is up to 5 times faster than PyTorch;
    - "lock" and "reverse_indices" (no atomics, with the token-to-row mapping inverted first) are faster above an
      embedding dimension of 128, when the rows are balanced;
    - end to end, 6 times faster;
  - the known failure mode, training instability for a large memory on a small base model, concerns the model, not
    the kernel.
- **PEER** (He 2024, arXiv 2407.04153, §2):
  - single-neuron experts, gathered from two embedding tables and combined with an einsum (Algorithm 1);
  - "an efficient implementation may require specialized hardware kernels to accelerate embedding lookup and fusion
    with the einsum operations". No kernel is given.

**What follows for the bank:**
- Our experts sit between PEER (h = 1) and ScatterMoE's large experts: h = 8, k = 128, and between ~64 (e16k) and ~512
  (e2k) pairs per expert per step.
- The sum over the k experts of a token is the step that ScatterMoE leaves unfused and Memory Layers gives to atomics.
- Here it is done per token, as with reverse indices, because each token knows its k experts. The slots are summed in
  a fixed order and without atomics, so two runs stay bitwise equal.

## 2. Lever 1: the bank out of the recompute

- **What:**
  - only the mixer half of each block is checkpointed (`sc2_model.Student`, `bank_out_of_ckpt`), and the bank runs
    once;
  - its saved tensors stay until its backward. The two largest are the unpacked weights, W = cat(qg, qu) and
    wdf = qd·sd: 403 and 201 MB per layer at D384 e16k;
  - these two are not saved. The backward makes them again from the ternary codes on the GPU
    (`HostWeights.rebuild`), with the same operations.
- **The arithmetic does not change.** A test outside the results (2026-12-29: D256 L3 e1k on the host, 3 steps)
  compared the repository's modules with the changed ones, lever off and lever on. All three gave the same digest of
  the losses, the gradient norms, the GPU parameters, and the host's masters, moments, codes and scales.
- **The expert counts** are added once per micro-batch instead of twice, because the recompute added them again. The
  usage readings divide them by their sum, so they do not change.
- **To measure:**
  - the bitwise parity at D384 L10 e2k;
  - the GPU peak at D384 e16k and at D512 L12 e16k;
  - the step on an idle PC at D384 e2k and e16k.

## 3. Lever 2: the sums of the pairs without the pairs × D buffers

**Today:**
- the down forward writes the product of every pair in fp32 (pairs × D: 1.6 GB per layer at D384, in chunks of
  0.5 GB), then sums the 128 slots;
- the gate-up backward has a buffer of the same size (`dpair`);
- the down backward gathers dy for every pair, which is a third buffer of that size.

**What.** Triton kernels in a new file, `sc6_bank_kernel.py`, inside one autograd function with a written backward.
They read the expert's 2-bit codes and fp32 scales on the GPU, without the unpack of the whole bank.

| Kernel | Order | Arithmetic | Buffer removed |
|---|---|---|---|
| Down forward, y[n] = Σ over slots of sh · sd ⊙ (qd · qh) | per token, slots in order | integer inner sum, then the two fp32 scales (the engine's order) | pairs × D product |
| Down backward to the activations, da = (dy ⊙ sd) · qd | per token | fp32 | dy gathered per pair |
| Gate-up backward to the input, dqx[n] = Σ over slots of dG · Wq | per token | fp32 | `dpair` |
| Weight gradients of the gate-up and of the down | per expert, over its pairs sorted (stable) | dy and dG in bf16, qx exact in bf16, `tl.dot` with fp32 accumulation | x and dy gathered per pair |
| Gate-up forward | per expert | qx and the ternary weights exact in bf16, fp32 accumulation: exact integers, as today | x copied per pair |

- **The tensor cores** run the per-expert products in bf16 with fp32 accumulation, so they take the unlock of
  [F6_LINUX](F6_LINUX.md).
- **The per-token sums** are bound by memory and do not use the tensor cores. Each token's program reads 128 experts'
  codes and scales, 1.5-2.3 KB each at D384.
- **The layout** becomes one sort of the pairs by expert, instead of today's classes and padding (0.18 s in the
  ten layers' forward at D384 e2k, profile §2).
- **What changes in the numbers:**
  - the weight gradients get bf16 operands (relative error ~2⁻⁹ per operand, accumulated in fp32);
  - the down forward follows the engine's order of operations. The forward stays equal to today's up to fp32
    rounding.

**Tests:**
1. **Selftest against a dense reference in fp64** on small banks, for y, dx, dtopw, dWg, dWu and dWd:
   - forward and dx below 1e-5 relative;
   - the weight gradients below 1e-2 relative (bf16 operands);
   - two runs bitwise equal.
2. **Against today's path, at D384 L10 e2k:**
   - one step: the loss and the relative error of every gradient;
   - a 300-step A/B of the loss curves from the same init and batches.
3. **The step on an idle PC** at D384 e2k and e16k, and at D512 L12 e2k and e16k, with levers 1 and 2. The GPU peak and
   the fraction of the reference are reported.

## 4. Predictions and what changes

- **What changes:** the hours of the phase 6 arms, so the tokens per arm in 4 weeks and the size that the protocol
  chooses after Pythia ([F6_ARRIVO](F6_ARRIVO.md) §4).
- **Lever 1 (desk, profile §3):** D384 e2k from 4.63 to ~3.6 s (21% of the reference), e16k to ~6.9 s (11%).
- **Lever 2 (desk):**
  - per layer, the bank's kernels total ~25 ms forward and backward, at the 3060's 360 GB/s;
  - D384 e2k would go to ~1.2-1.6 s, which is 47-63% of the reference;
  - the uncertainty is large: the per-token sums depend on how much of the codes the L2 cache holds.
- **What would refute it:**
  - lever 1: saved tensors that do not fit at D512 e16k, or a step that falls by less than 10% at D384 e2k;
  - lever 2: the A/B of test 2 apart by more than the seed spread of BPB (0.005), or a step above 2.5 s at D384 e2k.

## 5. What it removes

| Element | Here | Why |
|---|---|---|
| Atomics in the backward (Memory Layers' fastest) | no: per-token sums and per-expert sums, in order | two runs stay bitwise equal; at h = 8 the per-token sum needs no inversion step |
| fp16 weights or scales | no: 2-bit codes and fp32 scales, as the engine reads them | the forward stays the engine's maths |
| `torch.compile` of the bank | no | a written kernel fixes the order of the sums; on the mixers compile gave 1-7% ([F6_SCAN_KERNEL](F6_SCAN_KERNEL.md)) |
| The GPU-master banks of D256 | lever 2 only for the banks on the host | phase 6 has its banks on the host |

## 6. Result (2026-12-29)

Sources: `results/sparse_capacity/f6_bank_parity.json` (17:07-17:41, topk at 18:19) and `f6_bank_time.json`
(`sc6_time --bank` at `1c9032e`, idle PC, 17:42-18:19, 14 rows), commit `6f99eed`.

**Test 2, parity at D384 L10 e2k on real data:**
- **Lever 1:** the digests of 3 steps are equal: bitwise, as at D256.
- **Lever 2, one step:**
  - the loss moves by +3.8e-6;
  - the GPU gradients are at 1.4e-3 relative over all parameters, 1.5e-2 at most (`blocks.9.norm2.w`);
  - the host gradients go from 1.6e-3 at layers 0-2 to 6.6e-3 at layer 5 and 1.5e-2 at layer 9.
- **The growth with depth** (`--part topk`):
  - the bank's input is equal at layer 0, 4.3e-6 apart at layer 1 and 2.2e-3 at layer 9;
  - the share of tokens that choose another set of k experts is 0 up to layer 1, 3.0% at layer 5 and 19.7% at layer
    9, while only 0.12% of the (token, expert) pairs change at layer 9.
  - The forward differences at fp32 rounding grow through the bf16 core and move top-k choices at the boundary. The
    bf16 operands alone give the 1.6e-3 of the first layers.
- **A/B over 300 steps:**
  - BPB 1.9230 today and 1.9201 with lever 2 (−0.0029);
  - top-1 0.3343 and 0.3316 (−0.0027);
  - mean loss over the last 50 steps +2.4e-5.
  - The gap is inside the 0.005 of §4 and the two readings go opposite ways: not refuted.

**Test 3, the step on an idle PC** (median of 12 steps at micro-batch 16; fraction of the bankless step):

| Size | Today | Lever 1 | Lever 2 | GPU peak today / lever 1 / lever 2 |
|---|---|---|---|---|
| D384 L10 e2k | 4.81 s (16%) | 3.87 s (20%) | **1.76 s (43%)** | 3.0 / 6.3 / 3.9 GB |
| D384 L10 e16k | 10.99 s (6.9%) | 9.63 s (7.8%) | **4.49 s (17%)** | 5.1 / 8.3 / 5.7 GB |
| D512 L12 e2k | 9.18 s (14%) | 7.57 s (17%) | **2.95 s (45%)** | 4.1 / 9.7 / 6.0 GB |
| D512 L12 e16k | 22.08 s (6.0%) | out of memory down to micro-batch 2; 44.2 s at 1 | **7.20 s (18%)** | 6.9 / 11.7 / 8.6 GB |

- **The bankless step in the same session** is 0.755 s at D384 and 1.323 s at D512, against the reference's 0.756 and
  1.324 s. Today's rows are within 1% of F6_ARRIVO §4 (4.82, 11.04, 9.28, 22.15 s).
- **Each row's min..max** is within 3% of its median.
- **The CPU load** around the rows is 0-12%, except after the bankless D384 row (21%), around D512 e2k lever 2 (21% and
  25%; its steps 2.94-2.96 s) and before D512 e16k today (20%).

**Against §4:**
- **Lever 1** takes D384 e2k from 4.81 to 3.87 s (−20%; the desk said ~3.6 s). Its saved tensors do not fit at D512
  e16k: refuted by its first clause. It is not used alone.
- **Lever 2** is at 1.76 s at D384 e2k: above the desk's 1.2-1.6 s, below the 2.5 s that would refute it. It fits at
  D512 e16k. Not refuted.

**What changes** ([F6_ARRIVO](F6_ARRIVO.md) §4, one set of arms = 3 steps of the small bank plus one of the large, 4
weeks):

| Core | Tokens per arm, today | Tokens per arm, lever 2 | Bankless at equal hours, lever 2 |
|---|---|---|---|
| D384 L10 | 0.78 G | **2.03 G** | 4.72 G |
| D512 L12 | 0.40 G | **1.24 G** | 2.75 G |

- 2.03 G sits at Pythia's step 1,000 (2.10 G); 1.24 G between steps 512 (1.07 G) and 1,000. These are the checkpoints
  that the Pythia check reads before the protocol chooses the size.
- The Linux sessions of [F6_LINUX](F6_LINUX.md) measure the same step with and without the unlock (stage `time6`).
