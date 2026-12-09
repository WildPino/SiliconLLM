# Stage 3, S3E: attention's cheap forms on sx3, Ling-mini. PROTOCOL

2026-12-09. Decided after S3D amendment 1's result (`1928ccb`): the rows hold, and the margin goes to quality. This cell comes first, and the organ-code cell (`S3_CODE_TRAINING_DESK_20261129.md`) follows it. CPU only, no training.

## Why

sx3 is at −4.29 [−7.81, −0.78] with recall at −9.25. About 4.75 of those recall points sit on the organs beyond k = 4. Amendment 5 found they are not in the FFN, so by elimination they sit in attention. No arm has read attention directly.

Stored attention costs 11.1 ms on flash, which is 7.8 over the line. The cheap forms below cost less than the 3.35 ms margin. This cell asks whether any of them buys back recall.

## Arms (`benchmarks/stage3/s3e_attn.py`)

**Every arm is sx3** (e2e_rowx's file, with the slot read from S3A's IQ3_KS copy), with part of attention replaced by P0's values. P0 is the stored file: QKV at Q6_K and output at Q4_K. The values are dequantized and held in BF16. Mini's QKV is fused, in the row order [Q 2048 | K 512 | V 512].

| Arm | What is stored | Flash: ms at 39.1 GB/s (desk 32) | Margin left: today / S3D's rows on the desk |
| --- | --- | ---: | ---: |
| sxa_v | V rows, every layer | 0.72 (0.88) | **2.64 / 1.85** |
| sxa_kv | K and V rows, every layer | 1.43 (1.75) | **1.92 / 0.97** |
| sxa_l3 | QKV and output in 3 of mini's 20 layers: 14, 16, 17 | 1.74 (2.12) as 5 of 32; 1.39 (1.70) as 4 of 32 | **1.61 / 0.60**; as 4 of 32, 1.96 / 1.02 |
| sxa_all, control | all of attention, every layer | 11.12 (13.60) | −7.76 / −10.87: does not fit |
| codes (next cell) | none | 0 | 3.35 / 2.72 |

**How the ms are counted** (`s3e_desk.json`). Each figure is the bytes the stored rows add over IQ2_KS on flash. Flash's QKV is Q6_K on 16 layers and Q4_K on 16, and its output is Q4_K.
- The first figure reads those bytes at the organs' measured rate, 39.143 GB/s, against today's step of 37.139 ms.
- The figure in brackets uses the desk's 32 GB/s, against S3D's step of 37.767 ms.

**Why 3 layers on mini.** Flash's 4 of 32 is 12.5% of its layers. On mini's 20 layers that is 2.5, so the arm stores 3 (15%), the nearest share from above. On flash the same share is 5 layers, and the 4 asked for are reported beside.

**Which 3 layers** (fixed before any panel):
1. Restrict to layers 10-18. Geva et al. place attribute extraction in the upper attention sublayers; their GPT-2 head mappings sit in layers 24-45 of 48, which is mini's 10-18.
2. Among those, take the 3 whose attention in e2e_rowx's file is furthest from P0, by relative squared error over QKV and output together.

That picks layers **14, 16 and 17**, with errors 0.116, 0.117 and 0.119 (`s3e_export.json`).

The errors in layers 10-18 span only 0.109-0.119, so the rule selects little beyond the window. The choice rests mainly on Geva et al.'s placement.

**Export controls** (all must pass before any panel, or the cell is VOID):
- every patched row equals bf16(dequant(P0));
- every other row and tensor is byte-equal to e2e_rowx's;
- each patched block's cosine with e2e_rowx's own rows is ≥ 0.8.

**Planted controls** (the selftest, on the real files):
- K rows written where V belongs must be caught;
- a shuffled block must be caught.

## Lines (`s3e_attn.py verdict`; paired bootstrap, stage 1's seed and draws)

**Per arm**, arm − sx3 on recall (mean of nq and tqa): **BUYS RECALL** if the lower end > 0, **COSTS RECALL** if the upper end < 0, **NOT SHOWN** otherwise.

Reported beside each arm:
- all panels against sx3;
- stage 1's label and chat gate;
- recall points per ms;
- the ms and the margin left.

**The control.** sxa_all BUYS RECALL confirms amendment 5's elimination with a direct reading. Its gain is the most any form of attention's values can give.

**VOID** if:
- an export does not read back;
- a pin differs;
- a panel is not COMPLETE;
- a CONFIG or MIX line does not confirm the arm's file, the slot in layers 1-19 and the copy.

**Selftest:** 17 cases. They cover:
- the three labels and VOID;
- the chat gate;
- the desk;
- the layer rule;
- the plans;
- the two planted controls on real exports.

## Thesis line (rule 4): the best point all the levers can reach

**What the label needs.** Stage 1's label is WITHIN BUDGET when the CI's lower end is ≥ −5.
- The panels' lower half-width is 3.44-3.62 today: sx3 3.52, e2e_rowx 3.45, sx19 3.62, sxf 3.44.
- So the label needs a point of about **−1.48**, within −1.56 to −1.38.
- sx3 is at −4.29, **2.81 points short**.

**What all the levers can give, at most.** The 6 panels count equally, and recall is 2 of them, so a recall point is worth a third of an overall point.

| Source | Ceiling | Overall |
| --- | --- | ---: |
| Attention's recall (both attention forms and organ codes act on it, so together they give it back once) | 4.75 recall points | +1.58 |
| The experts' codes (codes desk) | +0.5 recall | +0.17 |
| **Recall route, total** | | **+1.75: point −2.54, 1.06 short of −1.48** |
| sx3's chat back to the reference's (25 to 28 of 40, a 7.5-point panel gap) | | +1.25 |
| sx3's mmlu back | | +0.32 |
| **Everything sx3 loses on organs, all panels: the most stored attention could return** | 4.40 (rowx_org −3.43 against top4dm16 +0.97) | **+4.40: point +0.11** |

So:
- **Recall alone cannot reach the label.** Every lever that acts on recall together gives at most +1.75, and that leaves sx3 at −2.54.
- **The label is reachable only if the levers also bring back other panels,** chat above all: 3 chat answers are worth 1.25 points.
- **A cheap form with the codes on top** would need to return at least 2.81 points, which is 64% of everything the organs lose, from at most 15% of attention's bytes.
- **The verdict prints the count for each arm:** its point plus the codes' desk at its top (+0.83), against the point its own CI width needs.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| A cheap arm BUYS RECALL | The cheapest such arm enters the recipe, at its ms. The codes cell runs on top of it. |
| The control BUYS, no cheap arm does | The recall sits in attention, but not in V or K, nor in 3 layers. No form inside the margin buys it. The codes cell runs on sx3, and the rest of attention stays as named debt for flash. |
| The control NOT SHOWN or COSTS | The elimination of amendment 5 fails: stored values under trained IQ2_KS scales do not return the organs' recall. The attention debt closes, and the codes cell runs on sx3. |
| No arm, the control included, reaches the label's point | Quality on mini cannot close inside the speed line with these levers. That is measured here, not inferred, and it is a decision on the stage's targets. |

## Predictions

| Line | Prediction |
| --- | --- |
| sxa_all, control | BUYS RECALL 65%, +2 to +5 recall; all panels +1 to +4; reaches the label's point 35% |
| sxa_v | BUYS 20%, 0 to +1.5 |
| sxa_kv | BUYS 30%, 0 to +2 |
| sxa_l3 | BUYS 25%, 0 to +2 |
| Any cheap arm, with the codes' top, reaches the label's point | 10% |

## Literature (rule 2, read in the sources)

- **Geva, Bastings, Filippova and Globerson, "Dissecting Recall of Factual Associations in Auto-Regressive Language Models"** (arXiv 2304.14767; GPT-2 1.5B and GPT-J 6B).
  - Recall runs in two steps. "the early MLP sublayers are the primary source for subject enrichment" (§1). The "attribute extraction operation [is] carried out by the upper MHSA sublayers" (§1), "typically done via attention heads, which often encode subject-attribute mappings in their parameters" (abstract).
  - Blocking attention to the subject "in the middle-upper layers causes a dramatic decrease in the prediction probability of up to 60%" (§5, Fig. 2).
  - **Failure mode for us:** the mappings sit in heads' parameters, which V rows hold only in part. They need not sit in our 3 layers.
- **llama.cpp's own recipe** (`src/llama-quant.cpp`, `llama_tensor_get_type_impl`).
  - At its 1-2 bit types it gives attn_v Q4_K when `n_gqa() >= 4 || n_expert >= 4`. Ling has both.
  - A fused QKV takes attn_v's branch.
  - Q4_K_M gives attn_v Q6_K on `use_more_bits` layers: the first and last eighth, and every third between.
  - The code states no reason for these rules: they are a heuristic, not a measurement.
- **APTQ** (arXiv 2402.14866, LLaMA-7B and 13B).
  - It keeps the layers with the largest Hessian trace at 4 bits and quantizes the rest to 2 bits.
  - Zero-shot average 68.56 at FP16, 67.02 with 75% of layers at 4 bits, 60.48 with 50% (Table 2).
  - It reports no assignment per projection (Q, K, V, O).
  - **Failure mode for us:** a few layers at more bits, with the rest at 2, still loses much of the accuracy.

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| Stored values | P0's, held in BF16 | Mini's QKV is Q6_K in every layer, while flash's is Q6_K in half. Mini's stored V is 6.56 bits against flash's average 5.53, so the arm is generous. The ms are counted at flash's types. |
| Scales | Not retrained | Attention's neighbours were trained beside IQ2_KS attention. Amendment 5 saw exact FFN values lean worse under them. The control shows this too. |
| Fused QKV on flash | V or K rows stored inside a fused tensor | ik's kernels read one type per tensor, so on flash the rows need a split tensor and a second mat-vec per layer. The dispatch cost is not counted. |
| Kernel | No Q4_K or Q6_K attention kernel timed in the engine | The ms are bytes at IQ2_KS's measured rate. The higher-bit kernels' rate per byte is not measured. |
| Layers | 3 of 20, chosen by a rule | The ms are counted as 5 of flash's 32, with 4 reported. |
| Seeds | One data order | The 1.9-point seed gap is quoted beside every margin. |
| Model | mini | The ms are flash's desk numbers. Quality at flash's scale is not measured. |

## Cost

- Exports: about 15 min (4 files of 9.7 GB on E:).
- Panels: about 3.6 h of CPU per arm, which is sx3's 12,866 s, so about 14.3 h alone. It runs beside the D-R run, so it may take longer.
- No GPU, and no new primary metric, so no reviewer. The time guard is 24 h per process.
- **Booking:** an OCCUPATO row, 6 threads, about 30 GB, not a benchmark. The chain waits while a benchmark row holds the machine.

**Code:** `benchmarks/stage3/s3e_attn.py`, which holds the export, desk, verdict, selftest and chain (`python -I benchmarks/stage3/s3e_attn.py chain`).

**Next:** the organ-code cell, as the codes desk page describes it. Its protocol goes to a reviewer before it runs, since it passes 10 h of GPU, and the GPU is held by the D-R run.
