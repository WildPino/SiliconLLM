# Stage 3, first test (S3A): sx19 with the exact slot read from a 3-bit copy. PROTOCOL

2026-11-28. Stage 3 asks whether sx19's form reaches 24.7 tok/s on flash, on this machine. Stage 2 closed in `S2_CLOSING_20261128.md` (`56f8b10`). CPU only, no training, Ling-mini.

## Why this cell first

sx19's form needs 87.0 GB on flash, because the slot reads a stored copy of every routed expert. The machine has 80 GB, and 72 are usable.

An IQ3_KS copy brings the total to 66.5 GB. It also lowers the slot from 3.92 to 1.42 ms on the desk, so sx19 goes to 44.47 ms (22.49 tok/s), 3.98 ms over the line. sx19's recall gain from the slot (+5.25) was measured with the stored Q4_K_M copy. This cell asks whether a 3-bit copy keeps it.

## Arm (`benchmarks/stage3/s3a_slot3.py`)

**sx3** is e2e_rowx's file unchanged, with the top slot exact in layers 1-19, as in sx19. The slot reads an IQ3_KS copy of mini's routed experts instead of P0.
- **The copy:** ik_llama.cpp's quantizer, from mini's BF16 file, with the fit24 imatrix averaged per expert (S2M's `imatrix-all.dat`, the one that made IQ2_KS's experts). The other tensors are written Q8_0 and are not used.
- **The container:** the hook's tools are mainline llama.cpp, which has no IQ3_KS. The copy's values are held in a Q8_0 file on the SSD, as S2M held IQ2_KS's.
- **Panels:** sx19's commands through `s2n_exact.py`. Generation runs at k = 4 (mass 16, decode only), and arc, mmlu and docs are scored at k = 8.

### Export controls (all must pass, or the cell is VOID before any panel)

- **The imatrix arrived:** the log loads 176 entries and names no expert tensor without weights.
- **3 bits:** every block of 32 expert weights holds at most 8 values, checked on the first 2^20 blocks of each tensor.
- **The container:** per tensor, Q8_0's squared error against the BF16 values is at most 1% of IQ3_KS's own error.
- **Planted:**
  - mini's BF16 file passed as the copy must fail the 3-bit check;
  - the same file passed as the container must fail the container check.
- **Reported per tensor:** IQ3_KS's and P0's relative squared error against BF16.

## Lines (`s3a_slot3.py verdict`; paired bootstrap, stage 1's seed and draws)

- **The slot kept,** sx3 − sx19 on recall (mean of nq and tqa), against half the slot's gain on the stack (5.25 / 2):
  - **KEEPS** if the CI's lower end is ≥ −2.63;
  - **LOSES** if the upper end is < −2.63;
  - **NOT SHOWN** otherwise.

  All panels are reported beside.
- **The slot on the stack,** sx3 − e2e_rowx on recall: PAYS, COSTS, or NOT SHOWN.
- **sx3:** stage 1's label with the chat gate.
- **Desk (flash):** 66.50 GB and 44.47 ms (`s2_close_desk.json`).
- **VOID** if:
  - an export control fails;
  - the model or the copy differs from its pin;
  - a panel is not COMPLETE;
  - a CONFIG or MIX line does not confirm the slot, its layers and the copy's path.
- **Selftest:** PASS, 15 cases, and 17 once the files exist. They cover:
  - the three kept labels and VOID;
  - the slot on the stack;
  - the chat gate;
  - the desk row;
  - the log check, with an expert tensor missing;
  - the 3-bit check on 8 and 32 values;
  - the residual desk;
  - and, once the files exist, the two planted controls.

## Thesis line (rule 4)

A KEEPS makes sx19's form fit this machine's 80 GB, and brings it to 44.47 ms. That is the first recipe row within 4 ms of the line with a measured quality point. It leaves 3.98 ms for stage 3's speed work, against 6.48 today.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| KEEPS | IQ3_KS is the recipe's slot copy: 66.5 GB, 1.42 ms. Next: ik's attention ported into the engine and timed there. |
| NOT SHOWN or LOSES | **Before falling back to e2e_rowx, the residual copy** (below): about 2 bits of correction over the bal codes already in RAM, which the slot reads with them. It gets its own protocol, after the weight-level gate below. Only if it fails too does the recipe fall back to e2e_rowx (−5.16, 43.05 ms) plus speed. |

## The residual copy: literature, desk and modes of failure (written before any residual cell)

**What it is.** The slot reads the top expert's bal codes, which are already in RAM for the 2-bit path, plus about 2 bits per weight of correction. That is about 4 effective bits for about 25 GB more RAM, instead of 60.

**Literature, read in the papers:**
- **Any-Precision LLM** (Park et al., ICML 2024, arXiv 2402.10517).
  - **How it nests:** a 3-bit seed model; each extra bit splits every cluster of the parent into two (§4.1-4.2, weighted k-means). The codes are shared, and each width has its own centroid table (§5.2).
  - **Where it works:** from a non-uniform parent (SqueezeLLM), the upscaled children are within 0.1 perplexity of dedicated quantizations, except in two cases (§6.1, Table 3).
  - **Where it fails:** upscaling uniform-quantized parents (GPTQ, AWQ) "consistently underperform[s] the independently quantized models" (§4.2, Table 2).
  - **Kernel:** a bit-plane layout, on GPU only.
- **Matryoshka Quantization** (Nair et al., arXiv 2502.06786).
  - **How it nests:** int8, int4 and int2 by slicing the most significant bits, trained jointly (QAT or OmniQuant, §3.2).
  - **Where it fails:** slicing an int8 model trained alone collapses: Mistral 7B at int4 reads 38.51 against 73.62 for a dedicated int4 (Table 1). "the nested structure of int8 is not well utilized."
  - **Instability:** int2 and int3 are reported unstable when FFN and attention are quantized.
- **BitStack** (Wang et al., ICLR 2025, arXiv 2410.23918). An additive, training-free residual stack over a 1-bit sign base. It is the only additive residual of the three, and it is low-rank, not a 2-bit code.
- **Scope of all three:** dense models only, kernels on GPU. None covers a fixed 2-bit parent plus a separate residual code, or MoE experts.

**Modes of failure for ours:**
1. **The parent was not built for a child.** Our parent is bal with e2e_rowx's trained scales, fitted to the stack's loss and then fixed. That is the condition under which both papers' nesting fails: Any-Precision's uniform parents, and Matryoshka's int8 trained alone.
2. **Tails in the outer bins.** bal's outer levels (±1.5) take the weight distribution's unbounded tails. The residual is therefore heavy-tailed in those bins, and a uniform 2-bit residual with one scale per block clips them.
3. **Off-centre bins.** The trained scales moved bal's levels away from the nearest-rounding grid. The residual is then not centred within each bin.
4. **No kernel.** No existing kernel reads a code plus its residual. Stage 1 decided on no kernel of our own, so a residual slot needs that decision taken again, explicitly.

**Two forms, both to be compared on weights first:**
- **R-add:** an additive residual. W − bal(W) is coded at 2 bits with a scale per block (BitStack's family). It answers failure 1, and it is exposed to failure 2.
- **R-split:** Any-Precision's own form. Every bal level of every row is split into 4 centroids, fitted by imatrix-weighted k-means, with 2 more bits per weight. It answers failures 2 and 3, since every bin gets its own centroids. Its table holds 16 values per row.

**Gate before any residual cell.** This is weight-level, minutes of CPU, on mini's experts. The imatrix-weighted error of R-add and R-split against BF16 must be below IQ3_KS's error from this cell's export; otherwise neither can do better than the copy that failed. Q4_K_M's error (P0) is reported beside.

**Desk** (`s3a_slot3.py desk`, `results/s3a_desk.json`). The rule is the stage's: residual bytes at 32 GB/s, on top of the bal slot's measured rate, since the bal read stays.

| Copy | RAM total, flash | Slot ms | sx19 form, ms | Over the line |
| --- | ---: | ---: | ---: | ---: |
| Stored (Q4_K_M), today | 87.01, does not fit | 3.92 | 46.97 | 6.48 |
| **IQ3_KS (this cell)** | **66.50** | **1.42** | **44.47** | **3.98** |
| Residual, 2 bits + fp16 scale per 256 | 52.43 | 3.14 | 46.19 | 5.70 |
| Residual, 2 bits + fp16 scale per 32 | 57.90 | 3.81 | 46.86 | 6.37 |

**The residual buys RAM, not speed.** Its slot still reads the 2-bit codes plus the correction. It costs 1.7-2.4 ms more than IQ3_KS and saves only 0.1-0.8 ms against the stored copy. Its kernel cost (two decodes per weight) is not counted.

## Predictions

| Line | Prediction |
| --- | --- |
| The slot kept | KEEPS 50%, NOT SHOWN 35%, LOSES 15%; sx3 − sx19 on recall −2.5 to 0 |
| The slot on the stack | PAYS 75% |
| sx3 | Δ −2.5 to −5.5; UNDECIDED 75% |
| IQ3_KS's expert error | 3 to 6 times P0's |

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| Kernel | IQ3_KS's values in a Q8_0 container, with Q8_0 activations in the slot's products | The hook's tools have no IQ3_KS. The container's error is checked at ≤ 1% of the copy's. ik's own kernel and its Q8_K activations are not what runs. |
| Other 3-bit types | IQ3_K (3.44 bpw, 69.6 GB, 1.80 ms) not run | One arm. IQ3_K is the fallback only if IQ3_KS is NOT SHOWN by a small margin, and that would be a reported arm. |
| imatrix | fit24, fitted at k = 8 | As S2M. Not refitted at k = 4. |
| Seeds | One | The 1.9-point seed gap is quoted beside every margin. |
| Model | mini | The RAM and ms are flash's desk numbers, and quality at flash's scale is not measured. |

**Literature:** the slot is test 3b's (HOBBIT, arXiv 2411.01433, §3.2). IQ3_KS is ik_llama.cpp's type (3.19 bpw, its quantize table). It has no paper, so its error is measured here.

**Cost:**
- export about 1 h (quantize, two requantizations, checks);
- panels about 4.5 h of CPU (sx19's took 4.6 h on a shared PC);
- no GPU.

It is under 10 h with no new primary metric, so no reviewer. The time guard is 24 h.

**Code:** `benchmarks/stage3/s3a_slot3.py`, which holds the export, verdict, desk, selftest and chain (`python -I benchmarks/stage3/s3a_slot3.py chain`).
