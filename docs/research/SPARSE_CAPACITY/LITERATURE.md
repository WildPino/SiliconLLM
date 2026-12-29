# Sparse Capacity: the literature read before measuring

2026-11-17. Phase 0 of the [plan](PLAN.md), questions D-M and D-R.

**Questions.**
- **D-M:** is there already a method that keeps the expert bank in the host RAM, computes and updates it on the
  CPU, and trains the core on the GPU? Where is there free space left?
- **D-R:** does a large bank make up for a small core? On which tasks?

**How to read the sources.** Every number comes from the text of the paper. Next to each source is how it was read:
- **[read]:** text of the paper;
- **[abstract]:** the abstract only;
- **[summary]:** automatic summary of parts not read verbatim, to be rechecked before citing it outside;
- **[doc]:** project documentation, not a paper.

## 1. In brief

- **The "core on GPU, experts on CPU" space is already taken** for fine-tuning large MoEs, on server machines:
  KTransformers-FineTune (2026), OOM (November 2026), ES-MoE (2024), ZeRO-Offload (2021).
- **The failure mode is already measured:** computing the experts on the CPU loses against bringing their weights to
  the GPU. OOM says so, and it is confirmed by a desk calculation (§3), which refutes the premise "the activations
  move, not the weights".
- **A narrow but real corner remains free:**
  - **where:** pre-training of extreme-grain banks, on a single consumer GPU and an AVX2 CPU without AMX;
  - **how:** the CPU or GPU choice is made per expert, based on how many tokens each one receives in the step;
  - **also:** sparse updates as in recommenders.

  It is a systems contribution, not a new paradigm.
- **D-R:** the literature says that a large bank gives mostly **knowledge**, while **reasoning** follows the active
  parameters.
  - It also helps reasoning, but indirectly: Engram frees the first layers and does BBH +5.0.
  - But it does not replace the core: beyond a certain share reasoning saturates.
  - For micro-expert banks the question on reasoning is not measured by anyone (§5).

## 2. Who takes the space

| Work | What it does | What it leaves free |
|---|---|---|
| **KTransformers-FineTune** (Li et al. 2026, authors' preprint) [doc + cited by OOM] | Attention on the GPU, routed experts computed on the CPU (forward and backward) with AMX kernels; LoRA and full parameters; DeepSeek-V3 671B in LoRA at 40.35 tok/s with ~1.2-1.3 TB of RAM | Requires AMX (Xeon); only fine-tuning of existing models; large experts |
| **OOM** (arXiv 2611.11364, Nov. 2026) [read in part + summary] | Keeps FP32 masters and Adam moments on the host, brings BF16 weights to the GPU, AdamW on the CPU for the streamed parts; 4090 and H100; Qwen3.6-35B-A3B (256 experts, top-8) | No pre-training from scratch, no small experts, no low bits ("no quantization"), synchronous updates |
| **ES-MoE** (ICML 2024) [read] | Expert parameters and optimizer state on the host, experts brought to the GPU in a pipeline, optimizer on the CPU per expert; notes that Adam on CPU is "31x slower" | Compute always on GPU; large experts |
| **ZeRO-Offload** (2021) [read] | Gradients, states and optimizer step on the CPU, forward and backward on the GPU; ">13 billion parameters on a single GPU"; update delayed by one step with no final loss | Dense models, no sparsity |
| **Recommender** (HugeCTR ETC, Persia, ScratchPipe) [summary of the search] | Huge embedding tables in the host RAM, updated sparsely while the GPU trains the rest | Embeddings, not experts with non-linearities, and no LM |
| **Memory Layers at Scale** (Berges 2024) [read] | Product-key memories up to 128B parameters, values "sharded across the embedding dimension" on the GPUs | Everything in VRAM on several GPUs; no host |
| **Engram** (DeepSeek, arXiv 2601.07372) [read] | N-gram table to look up: in training "sharded across available GPUs"; in inference 100B parameters on the host with a 2.8% loss (Tab. 4) | Training with the table on the host |
| **PEER** (He 2024) [read] | 1024² single-neuron experts, product keys, 8 heads x top-16; at equal FLOPs it beats dense, MoE and PKM (Tab. 1: 20.63 against 23.84 for the dense at 6e18) | Everything on GPU |
| **SLIDE** (MLSys 2020) [read] | Sparse training on CPU (LSH on the neurons, Hogwild-style updates); 44 cores "3.5 times" faster than TF on V100, on extreme classification | It is not an LM; comparison with the TF of 2019, not with an optimized GPU |
| **Hogwild!** (2011) [read] | Asynchronous lock-free updates, with near-optimal convergence if the updates are sparse | Theory, useful for the sparsity of the bank |
| **Ternary with LUT kernels in the backward** | No source found: LUTs are only in inference (bitnet.cpp, T-MAC) | Not found does not mean it does not exist |

## 3. The closest work and the failure mode

**The closest works are KT-FT and OOM.** OOM compares them on the same machine (§7.2, [read]):
- KT-FT does 659-803 tok/s, OOM is "26-60x" faster;
- "even on a 48-core AMX Xeon, KT-FT's CPU expert path takes 70% of its exposed step time at batch 32, against 4% for
  the FP32 optimizer update".

**The reason, in a desk calculation** (assumptions not measured on this machine):
- **Cost on the CPU:** forward and backward of an expert cost about 6 FLOP per parameter for each token it receives.
  At 200 GFLOP/s (an estimate, not a measurement) that is 0.03 ns per parameter per token.
- **Cost of streaming:** bringing the weight in BF16 to the GPU and bringing its gradient back costs 4 bytes per
  parameter. With PCIe at 25 GB/s that is 0.16 ns per parameter, only once per step.
- **The break-even:** it is reached when each expert receives about **5 tokens per step** (about 11 with PCIe at
  12 GB/s). Above that, it pays to bring the weights to the GPU; below, the CPU pays.
- **The candidate configurations are all above.** With 128k tokens per step:
  - h128 with E = 12,700 gives about 83 tokens per expert;
  - h8 with E = 8,192 about 2,000;
  - PEER with 1M experts about 16.
- **An example:** a PEER-style bank of 4.3 G parameters costs about 0.7 s per step in streaming, against about 2 s of
  compute on CPU.
- **When the CPU wins:** only with small steps (PEER at 16k tokens per step gives about 2 tokens per expert) or with
  much larger banks.

**So the premise "the activations move" falls in the training regime.** Moving tens of GB per step costs 1-2 s on
PCIe, and it is the road that OOM measured as the best.

## 4. The free space

**No source found does these four things together.** Every single piece has a precedent.
1. **Pre-training from scratch** of an LM with a fine- or extreme-grain bank larger than the VRAM. All the others
   do fine-tuning, or keep the bank on several GPUs.
2. **A single consumer GPU and a CPU with neither AMX nor AVX-512.** KT-FT requires AMX, OOM and ES-MoE run on Xeon.
3. **The place of each expert chosen based on the tokens it receives in the step.** The heavily used experts go in
   streaming to the GPU, the little-used ones are computed on the CPU, with the sparse update of the recommenders.
   - OOM separates resident experts from streamed ones, but computes everything on the GPU.
   - KT-FT computes everything on the CPU.
   - For inference there are systems that choose CPU or GPU per expert, not read in this search.
4. **Ternary weights with LUT kernels in the CPU path,** exportable to the engine without retraining.

**The merit that would come from it:** a measured and reproducible method to train on a PC banks that do not fit in
the VRAM. It has value, but it is engineering on known ideas.

## 5. D-R: does a large bank make up for a small core?

**On knowledge yes, on reasoning no.**
- **Mixture of Parrots** (arXiv 2410.19034) [read in part + summary]: "the memorization performance consistently
  increases while the reasoning capabilities saturate". Knowledge follows the total parameters, reasoning the active
  ones (§4.2-4.3). There is also a theoretical limit: beyond (log N)² experts the sparse model does not solve a graph
  task that the dense one solves (§3.2).
- **Engram** [read]: the curve is U-shaped. It pays to give the memory about 20-25% of the sparse parameters; beyond
  that, memory "cannot replace computation". With 3.8B active it also gives gains in reasoning (BBH 50.9 -> 55.9,
  Tab. 1), so some memory helps there too.
- **Memory Layers** [read]: at a 1.3B base NQ rises from 7.76 to 13.68, TQA from 32.64 to 42.89 (Tab. 1). At 8B code
  is mixed: MBPP drops from 44.20 to 42.20 (Tab. 2). For large banks it reports instability, "especially for small
  base models".
- **Clark 2022** [summary]: the gain of the experts decreases as the base model grows, and the number of experts
  saturates (E_max estimated between about 300 and 480).
- **Krajewski 2024** [read in part]: fine grain helps, but the returns "converging to a positive constant"; at G = 16
  "the routing cost dominates gains". It concerns the h8 experts.

**What remains open.** The evidence on reasoning comes from classic MoEs (Parrots: top-2, at most 64 experts) and from
memories looked up by index (Engram, Memory Layers). No source found measures reasoning with micro-expert banks at
equal core, nor with a small core that thinks longer by spending the speed margin (`docs/PHASE64_BUDGET.md` §4). It is
the only point where the program could give more than a method; the estimate is that the probability is low.

**What it means for the program.** The D-0 test judged on BPB alone would almost certainly pass, because BPB also
rewards knowledge. But it would not answer "the model becomes intelligent" (rule 3). It must also report two separate
measures, one of knowledge and one of reasoning.

## 6. What follows for the plan

- **The premise changes:** "the activations move, not the weights" does not hold in training. Measurement 1b of the
  plan finds the threshold r* on the 3600X with the 3060.
- **The probes:** phase 2 measures knowledge and reasoning separately, in addition to BPB.
- **What would refute the free corner of §4:**
  - the CPU loses even with about 1 token per expert per step;
  - or a published work already does points 1-3 of §4.

## Sources

- KTransformers-FineTune: technical notes, https://kvcache-ai.github.io/ktransformers/en/SFT/KTransformers-Fine-Tuning_Developer-Technical-Notes.html ;
  preprint `paper-ktft-v1.1` in the kvcache-ai/ktransformers repo (not read).
- OOM, arXiv 2611.11364. ES-MoE, ICML 2024 (PMLR 235:24342). ZeRO-Offload, arXiv 2101.06840. SlideFormer, arXiv
  2603.16428 (only the summary of the search).
- SLIDE, MLSys 2020. Hogwild!, arXiv 1106.5730. HugeCTR ETC (NVIDIA Merlin documentation), ScratchPipe (ISCA 2022) and
  Persia (cited in arXiv 2208.05321) only from the summary of the search.
- PEER, arXiv 2407.04153. Memory Layers at Scale, arXiv 2412.09764. Engram, arXiv 2601.07372. UltraMem, arXiv 2411.12364
  (abstract only). Product Key Memory, arXiv 1907.05242 (abstract only).
- Mixture of Parrots, arXiv 2410.19034. Krajewski, arXiv 2402.07871. Clark, arXiv 2202.01169.

**Not read, to be read before a protocol:**
- the KT-FT preprint;
- MoP (Nguyen 2026), LazyTrain and MegaTrain, cited by OOM;
- the inference systems that choose CPU or GPU per expert;
- the body of UltraMem and the final part of Clark.

## Additions of 2026-11-27

**For the new R probe (variable tracking).** Text read on the arXiv HTML. The parts marked [summary] must be
rechecked before citing them outside.
- **Wu, Geiger, Milliere,** "How Do Transformers Learn Variable Binding in Symbolic Programs?", arXiv 2505.20896 (ICML
  2025). Programs of 17 lines `var = const | var = var`, chains of up to 4 hops with distractor chains.
  - In training it goes through a position heuristic: the literal of the first line, "over 90%" of the cases where it
    is right.
  - The heuristic works because the generator puts the roots of the long chains at the top.
  - Accuracy: from chance (~12%) to 56%, then 99%.
  - The probe format comes from here, and the chains are all of the same depth precisely against that heuristic.
- **RULER** (Hsieh et al.), arXiv 2404.06654: variable tracking task (chains `VAR X2 = X1`). Failure modes: copying
  from the context, variables of the other chain [summary].
- **Kim and Schuster,** "Entity Tracking in Language Models", arXiv 2305.02363: the trivial cases (initial state
  unchanged, 62.7% in an earlier dataset) inflate the score. Kim, Schuster, Toshniwal, arXiv 2405.21068: training
  on code improves tracking, with models from 7B up.
- **Zaremba and Sutskever,** "Learning to Execute", arXiv 1410.4615. Two failure modes: memorization (sec. 8) and
  teacher forcing, which inflates accuracy (sec. 6).
- **CRUXEval,** arXiv 2401.03065: output prediction for functions of 3-13 lines. Phi-1 (1.3B) does about 23%
  [summary, table 2].

**For phase 4 (quantized weights in the transfer):**
- **ZeRO++,** arXiv 2306.10209, qwZ: weights from FP16 to blockwise INT8 in the all-gather, with a loss of accuracy if
  the quantization is not blockwise (sec. 3.1).
- **QSDP,** arXiv 2302.02390: 8-bit weights and gradients, "biased estimators of the gradients, taken over quantized
  weights" (sec. 1).
- **OOM,** arXiv 2611.11364: no quantization in the transfer, the weights travel in BF16 [summary, sec. 7.6].
- In all three the quantization in the transfer **changes** the math. Not here: the GPU already uses only the
  ternary and the per-row scale (`w_q`, straight-through gradient g/s with s detached). Sending those two is the same
  math.
- **The closest precedent:** float8 all-gather in FSDP2 (PyTorch dev-discuss, 7 August 2024, weifengpy and others;
  torchao `float8/fsdp_utils.py`).
  - Same principle: the forward already uses the cast weight, so casting it before the communication is "almost a
    'free lunch'".
  - The scale is computed after the optimizer step (`precompute_float8_dynamic_scale_for_fsdp`). It saves "50%
    bandwidth (vs bfloat16)".
  - Numerics "on-par": they are curves, not bit-for-bit equality.
  - The per-row scale is "highly exploratory", because of the transposed backward.
  - Here the difference is narrow: 2-bit ternary with one scale per row, from the host to the GPU (offload, not
    all-gather), and the quantization fused into the host AdamW, bit-for-bit equal to torch's (`sc4_adamw.py`).
  - The transposed backward is not a problem here: the straight-through gradient is g/s, with s per row, and the GPU
    already has q and s.
- **Ternary Backpropagation** (2026 preprint on alphaxiv, only the search page, not read): it removes the fp32
  masters. It is another road, which changes the math.
- Search closed for phase 4: no work sends packed ternary weights from the host to the GPU while keeping masters and
  AdamW on the host.

## Additions of 2026-11-28: the product-key router (phase 4)

Read on the full text (ar5iv for PKM, arXiv HTML for PEER and Memory Layers). The numbers come from the cited
tables.
- **Product Key Memory** (Lample et al., arXiv 1907.05242).
  - The search: the query is split into two halves; top-k on each of the two sets of sub-keys, then top-k among the k²
    combinations. "We are guaranteed that the k most similar keys in K are of the form..." (sec. 3.1): the search is
    exact, because the score is a sum of the two halves.
  - The weights: softmax over only the k chosen scores (eq. 2).
  - **Known failure mode:** key usage collapses with large memories. Remedy: BatchNorm on the query (sec. 3.1).
    Table 2: without BN usage is 98.97% at 65k keys, 64.4% at 262k and 25.8% at 1M; with BN 99.99%, 97.9% and 80.3%.
    Metrics (sec. 4.2): the fraction of keys used, and the KL between the load and the uniform.
  - Multiple heads (sec. 3.3) and a higher lr for the values, 1e-3 against 2.5e-4 (sec. 4.3).
- **PEER** (He, arXiv 2407.04153): 1024² single-neuron experts, 8 heads of top-16, BatchNorm on the query, no
  balancing loss. Table 2: even without BN usage stays above 99.8% up to 1M experts; BN lowers the KL from the uniform
  (1.52 → 1.06 at 1M). No instability reported.
- **Memory Layers at Scale** (Berges et al., arXiv 2412.09764): softmax over the top-k (eq. 1), key dimension half of
  that of the model, no balancing loss.
  - **Known failure mode:** "for large memory layers, training can become unstable, especially for small base
    models" (sec. 3.1.4). Remedy: qk-norm "when needed", without saying when.
  - The bottleneck is memory bandwidth (sec. 1); their CUDA kernels are 6 times faster than PyTorch.
- **What follows for phase 4:**
  - the product-key router computes exactly the gating of phase 2 (softmax over all E, renormalized top-k), because
    the softmax of a sum factorizes; the balancing loss is also computed exactly;
  - at E = 32,768 (256 × 128) PKM's table 2, without BN, is above 98%. Here there is in addition the balancing loss
    of phase 2: no BN, and usage and KL are read in every arm;
  - the instability of Memory Layers concerns precisely a small core with a large memory: the gradient norm is read,
    and a non-finite value stops the run.

## Additions of 2026-12-23: who compared Engram with a key memory

Search of 2026-12-23 on the works published after Engram (arXiv 2601.07372, January 2026), with the search terms
"Engram" together with product key memory, PEER, UltraMem, Memory Layers and learned keys. The 12 works found were read
in the arXiv HTML text. Of each one, about the first 40 thousand characters were read in full; the rest (often from §4
or §5 onward) went through an excerpt. The question: in the experiments, not in the related work, is there a PKM,
PEER, UltraMem, Memory Layers arm or another memory with learned keys next to Engram?

| Work (arXiv, v1) | Against Engram in the experiments | Learned keys in the experiments | Smallest size |
|---|---|---|---|
| Hot-tier for Engram (2601.16531, Jan.) | variants of hash tables, at equal parameters (313.6 M) | no; PKM only in §2.1 | core ~185 M + 128 M of table, ~82-100 M tokens |
| MeKi (2602.03359, 03-02) | yes, Tab. 2: 0.6B 53.7 against MeKi 55.5 | no | 0.6B, 50 G tokens |
| Memory Grafting (2605.20948, 20-05) | yes, Tab. 1-2 | no; PKM and UltraMem only in §2.1 | 0.92B (0.29B active), 50 G tokens |
| Tensorizing Engram (2606.08347, 06-06) | yes, Tab. 1 | no | 9 layers, d 512, ~3 G tokens (estimated from the steps) |
| Memory for LLMs, survey (2607.25380, 28-07) | no experiments | no comparison cited in the text read | - |
| Frozen Memory Is Not Enough (2608.17050) | Engram memory against RAG, kNN-LM, LoRA | no; Lample and Berges only in §2.2 | Pythia-160M |
| Memory Is Not Always Needed (2608.23982, 25-08) | Engram against MeKi in SFT | no | Qwen2.5-7B, SFT |
| MoME (2609.15126, 14-09) | yes, Tab. 16 (excerpt) | no | 135 M, ~3.3 G tokens |
| FactorEngram (2609.35578, 28-09) | yes, Tab. 1 | no | 340 M + 1B of table, 30 G tokens |
| Writability and the Pathway (2610.21553, 15-10) | no (polynomial addresses) | no | frozen GPT-2 |
| N-Gram Memories at Two Bits (2610.21810) | released models, no arm | no; PKM only in §6 | LongCat-Flash-Lite |
| Many Sites, Rich Gates (2612.13575, 08-12) | yes, Tab. 3-6, at equal total parameters | no in the text read; PKM, PEER, UltraMem and Memory Layers in §8 (excerpt) | 299 M, 84 G tokens |

**Outcome:** in none of the 12 works read is there an arm with learned keys next to Engram. The comparisons are with
MoE, with the dense model or with other hash tables. Below 1B, Engram was trained at most with a ~185 M core and
~0.1 G tokens (hot-tier), never at equal parameters against an expert bank.

**What can be written:** "I did not find a comparison", with the date of the search and these 12 works; not "nobody
has done it". The parts read only from the excerpt and the works outside arXiv may contain one.

**What F6_ENGRAM needs:**
- **N-Gram Memories at Two Bits,** Tab. 1, quantization after training:
  - DeepSeek: score 79.8 in the original, 79.7 at 2 bits with round-to-nearest;
  - LongCat: from 68.2 to 66.7.
  - Large tables hold up at 2 bits. If the equal-bytes cell of §6 of F6_ENGRAM is reached, the first form to try is
    the full table at 2 bits, before a table with fewer rows in FP8. The ternary reading of §4.7 is already close to
    that form.
- **Many Sites, Rich Gates,** §6 (excerpt, not verified): the tables are kept in FP8, as in F6_ENGRAM.

## Additions of 2026-12-29: kernels for sparse expert banks (F6_BANK_KERNEL)

Read on the arXiv HTML text, for [F6_BANK_KERNEL](F6_BANK_KERNEL.md) §1.

- **ScatterMoE** (Tan et al., arXiv 2403.08245):
  - it sorts the indices instead of padding the data, and fuses the grouped GEMM with scattered reads and writes
    (`scatter2scatter`);
  - the sum over the k experts of a token is a separate bmm (Algorithm 1);
  - weight gradients: grouping, then `groupXTY` ("scatterXTY ... slower", footnote 5);
  - 38.1% faster than Megablocks and 66.2% of its memory, on a 1.5 B model and A100s. Precision not stated.
- **Memory Layers at Scale** (Berges et al., arXiv 2412.09764, §3.1.4):
  - custom EmbeddingBag: 3 TB/s forward on an H100, against less than 400 GB/s for PyTorch's;
  - backward with atomics up to 5 times PyTorch;
  - "lock" and "reverse_indices" are faster above dimension 128 if balanced; 6 times end to end.
- **PEER** (He, arXiv 2407.04153): gathers and einsum only; "an efficient implementation may require specialized
  hardware kernels".
