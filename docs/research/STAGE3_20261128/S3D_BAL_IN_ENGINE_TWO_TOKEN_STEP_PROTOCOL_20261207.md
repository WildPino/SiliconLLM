# Stage 3, fourth test (S3D): bal's 2 bits in the engine, and the step at one token and at two. PROTOCOL

2026-12-07. Stage 3's second speed step, after S3C (`S3C_IK_ATTENTION_IN_ENGINE_RESULT_20261207.md`, PORT HOLDS).
- **The step:** expert reuse between tokens and the cost of a two-token step, for speculative decoding.
- **Decided with it:**
  - the two-token cost is measured on the experts' real format, bal at 2 bits at flash's shapes;
  - the routed experts' desk row (13.77 ms, plus 0.25 for bal's correction) is measured in the same idle session, for one token and for two;
  - the engine does not read bal yet, so porting it is the first step.

**Why it matters.**
- sx3's form on flash's desk is 44.08 ms, 3.59 over the 40.49 line. Of that, 34.81 ms are rows never run in the engine:
  - experts and slot, 15.44;
  - organs at IQ2_KS, 15.25;
  - the head's ternary preview, 4.14.
- The routed row was IQ2_BN's rate in ggml's `mul_mat_id` (stage 1: 113.34 G weights/s). bal has a scale per 256 weights, which IQ2_BN cannot hold. No 2-bit layout of bal has run in a kernel (`S2_CLOSING_20261128.md`).
- Speculation was sized on the desk with an assumed reuse (0, 0.36, 0.5) and an assumed two-token overhead (0, 0.3) (`s2_close_desk.json`, MTP rows).

## Part 1: the ports (`benchmarks/chatbot50/c50_engine.c`; CPU, no idle machine)

**bal as TQ2_0 with four codes.**
- **The fit.** TQ2_0 (mainline llama.cpp) holds 2 bits per weight and one fp16 scale per 256: bal's own layout, at 2.06 bits.
  - Its dot computes d·Σ(q − 1)·y for q in 0..3. Code 3 is never written by a ternary quantizer, but the kernel reads it as +2.
  - Its 16-bit sums cannot overflow with code 3: 8 products of 3 × 128 per lane, 6,144 at most.
- **The four-level grid.** bal's grid s·(q − 1.5) is that value minus 0.5·s·Σy per group. The engine adds this correction per row: −0.5 · Σ over groups of d_g · Y_g.
  - Y_g is the activation's own Q8_K sum over the group (d_y times the 16 bsums). It is computed once per activation and is shared by every row.
  - Outlier groups keep the ternary grid (`s1t_train.py`, `Bal`) and get no correction. A bit per group (`…_exps.bal_flat`, one byte per 8 groups) marks them.
  - Values are exact: the Q4_0 container the panels read held d = s/2 at fp16, and d = s here has the same mantissa.
- **The kernel is mainline's.** `ggml_vec_dot_tq2_0_q8_K` (llama.cpp 5b335f4, AVX2) is transcribed into the engine, as its other dots are (`c50_kquants_a3.h`). The selftest checks it bit for bit against the compiled mainline function.
- **Why not another format:**
  - IQ2_BN holds one scale per row, and bal at a scale per row is a quality change never measured.
  - Q2_K holds bal exactly with no correction, at 2.625 bits: 31.8 GB of experts, 73.3 GB in all, over 72. Stage 1 also read it 22% slower than IQ2_BN.

**ik's matrix kernels in the engine's pool.**
- `iqk_mul_mat` is linked from the same ik_llama.cpp library S3C used. Each engine thread calls it on its own rows, for:
  - IQ2_KS (organs);
  - IQ3_KS (the slot's copy);
  - IQ2_BN (the head's preview; the desk's format for the routed row).
- **Activations are quantized by ik's own functions** into the types ik declares:
  - Q8_K for IQ2_KS and IQ3_KS. ik's Q8_K block carries an extra sum, so it is not the engine's mainline Q8_K.
  - Q8_K64 for IQ2_BN.
- It is one call per thread and segment, with no barrier of ours; nothing of ik is copied.

**Checks** (`--selftest` and the cells' `--check`; any failure makes the cell VOID).
- TQ2_0's dot equals mainline's bit for bit on random rows that use all four codes.
- Every kernel path against a double product on the dequantized rows: rel_err < 0.02. The same product on the wrong rows: rel_err > 0.5.
- With two activations, each column equals its one-activation result to 1e-5 relative.

**Mini, end to end (planted and judged).**
- **The file.** rowx_exp's file (bal experts with e2e_rowx's scales in Q4_0, organs exact from P0) is converted without loss two ways:
  - experts as bal-TQ2_0, **judged**;
  - experts as Q8_0, the reference. Q8_0 holds Q4_0's fields exactly, and the engine already reads Q8_0 with Q8_0 activations, as llama.cpp's Q4_0 path does.
- **Conversion check:** both conversions are checked against the Q4_0 file's own dequantized values, bit for bit.
- **The scoring.** The engine scores A4's documents 13-18, which no parity has read, with both files at k = 8.
- **The line is S3C's:**
  - top-1 disagreement ≤ 0.0820 (A3's tolerance, twice llama.cpp's own floor);
  - |mean NLL difference| ≤ 0.01 nats.
- **Planted:** the judged file with the correction switched off (`--bal-nocorr`) must fail that line.

## Part 2: reuse on mini (CPU, no idle machine)

- **The form is sx3's own,** with e2e_rowx's file and the IQ3_KS slot. It runs S3A's command at k = 4, mass 16, on A4's documents 1-12, the 29,921 positions S3C's parity read.
- **The dump.** The hook writes the kept expert ids per position and MoE layer (`--moe-dump`, new); the slot is the first.
- **Reported:**
  - **ρ:** the mean over layers and adjacent positions of |S_t ∩ S_t+1| / 4;
  - the top slot repeated;
  - ρ per layer;
  - the union over three positions.
- **Trivial control (rule 3):** the same measure on pairs 64 positions apart in the same document. Random is 4/256 = 0.016.
- **The trace.** Pairs of adjacent positions are kept as a trace for part 3, which maps flash's layer i to mini's layer round(i × 19 / 31), as cell F did.

## Part 3: the timing session (`s3d_cells.py`; idle machine, 3 rounds, rotated; occupancy, pre-flight and replacements as S3C)

**The setup.**
- All arms run in one binary, `s3d_step.c`. It includes the engine with `C50_FLASH_SHAPES`, as `s3c_attn.c` does, and runs in the engine's pool with its jobs and barriers. Weights are random, since the rate does not depend on the values (E45).
- **Experts:** 31 MoE layers, k = 4, 64 experts per layer for bal and 64 for the slot's copy, distinct per layer.
  - That is 16.4 GB, against a 32 MB L3. A token's experts in a layer were last touched 30 layers earlier.
  - Selections are random. In the trace arm, each pair's ids map to distinct experts, so overlap is kept exactly.
- **Two tokens:**
  - a shared expert's rows are dotted with both activations while the row is hot;
  - ik's kernels take two columns in one call.

| Arm | What | Desk |
| --- | --- | ---: |
| **E1** | routed experts, bal-TQ2_0 with the correction, one token | **14.02** |
| E1_bn | the same at IQ2_BN through `iqk_mul_mat`: the desk's own format, the same dispatch | 13.77 |
| **E1s** | sx3's experts: 3 bal slots + the top slot from the IQ3_KS copy, one token | 15.44 |
| E2_0, E2_2, E2_4 | sx3's experts at two tokens, sharing 0, 2 and 4 experts | |
| **E2_tr** | sx3's experts at two tokens, the pairs from part 2's trace | |
| O1, O2 | organs at IQ2_KS: QKV 5120 × 4096 and O 4096², shared expert, dense layer 0 (32 layers), one and two tokens | 15.25 |
| H1, H2 | the head's preview, IQ2_BN 157,184 × 4096, one and two tokens | 4.14 |
| A1, A2 | ik's attention in the engine, q8_0, context 2048, one query and two | 5.57 |
| A1_512 | control: the time moves with context | |

**Not timed here:** the fixed term (2.41), router (0.88), selection (0.37) and small rows (0.04), 3.70 ms in all, from stage 2's cells at one token. At two tokens they are charged twice, an upper bound. One token is reported beside.

## Lines (`s3d_verdict.py`; the cells print numbers only)

**VOID** if:
- a check fails;
- A1_512 ≥ 0.6 × A1;
- mini's parity fails, or the planted parity passes;
- an arm has no OK process.

**The row (the question as asked).**
- **ROW HOLDS** if E1 ≤ 1.10 × 14.02 = 15.42 ms; otherwise **ROW COSTS**.
- E1 against E1_bn splits format from dispatch.
- Reported:
  - E1s, O1 and H1 against their desk rows;
  - **sx3's form with every measured row** (E1s + O1 + H1 + A1 + 3.70);
  - its distance from the 40.49 line.

**Speculation, one draft token per step (D = 1, as DeepSeek-V3).**
- **The two steps:**
  - T1 = E1s + O1 + H1 + A1 + 3.70;
  - T2 = E2_tr + O2 + H2 + A2 + 7.40, when the draft is right;
  - T2_0, the same with E2_0, when it is wrong: a wrong draft's experts are charged as disjoint.
- **The draft costs 1.5 ms,** the desk's own value.
- **The acceptance the line needs:** α_line = (T2_0 + 1.5 − 40.49) / (40.49 + T2_0 − T2). Plain decode is matched at α_be = (T2_0 + 1.5 − T1) / (T1 + T2_0 − T2).
- **SPECULATION CAN REACH THE LINE** if α_line ≤ 0.85; otherwise **SPECULATION CANNOT REACH THE LINE**.
  - 0.85 is the low end of DeepSeek-V3's MTP, a head trained with the model: "between 85% and 90%" (arXiv 2412.19437, §5.4.3).
  - A head added to a frozen flash should do no better, so CAN REACH is necessary, not sufficient.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| ROW HOLDS | bal-TQ2_0 is the experts' format in the engine. The routed row is measured. |
| ROW COSTS | The gap grows by E1 − 14.02. E1 − E1_bn says whether the format or the engine's dispatch pays. A kernel of ours stays excluded: the next step is ik's fused up-gate path on IQ2_BN-shaped rows, as stage 1 noted. |
| CAN REACH | Stage 3's third item, a draft head for flash, gets its desk page: the post-hoc head's expected acceptance, read in the literature, against α_line, and its hours within the ~360. |
| CANNOT REACH | The third item is dropped, and speculation leaves the recipe. The remaining ms come from the measured rows, largest first. |

**Predictions:**
- **The rows:**
  - E1 14.5-17.0 ms, ROW HOLDS 45%;
  - E1_bn 13-15;
  - O1 14-17;
  - H1 4-5.
- **Two tokens over one:**
  - E2_4 / E1s 1.3-1.6, since mainline's dot takes one column per call;
  - E2_0 / E1s 1.85-2.0;
  - O2 / O1 and H2 / H1 1.05-1.3;
  - A2 / A1 1.1-1.5.
- **Reuse:**
  - ρ adjacent 0.15-0.35 (Mixtral, Table 5: first choice repeats 14-28% of the time, against 12.5% at random);
  - ρ 64 apart 0.02-0.05.
- **The label:**
  - α_line 0.55-0.80;
  - CAN REACH 60%.

**Thesis line (rule 4).**
- The step's rows move from desk to measured at flash's shapes: 34.81 of 44.08 ms.
- ROW HOLDS keeps sx3 near 44 ms. ROW COSTS moves it away from the line.
- CAN REACH is the only outcome that keeps a route to 24.7 tok/s with no further quality work.

## Literature (rule 2, read in the papers)

| Source | What it gives | Known ways to fail |
| --- | --- | --- |
| DeepSeek-V3, arXiv 2412.19437, §2.2, §4.2, §5.4.3 | MTP depth 1; second-token acceptance 85-90%; 1.8× TPS | the head is trained with the model, not added after |
| Cascade, arXiv 2506.20675, abstract and §2.2-2.3 | verifying drafts on a MoE activates more experts: data movement and verification 2-3×, slowdowns up to 1.5× | measured on GPUs at batch sizes; the CPU is byte-bound, but this is the failure the reuse arm measures |
| Mixtral, arXiv 2401.04088, §5, Table 5 | consecutive tokens repeat their first expert 14-28% of the time, against 12.5% at random; layer 0 is near random | 8 experts, k = 2; Ling has 256 and k = 4 |

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| The routed row's format | TQ2_0 with four codes, a correction and a flag; not IQ2_BN | bal's scales are per 256; per row is an unmeasured quality change |
| "No kernel of ours" | mainline's TQ2_0 dot, transcribed, checked bit for bit; ik's kernels linked | the engine transcribes its other dots the same way; the correction is 16 sums per row, outside the kernel |
| The slot's copy | IQ3_KS through ik's kernel | sx3's own format |
| The step, whole | measured rows summed; 3.70 ms from stage 2's cells | no flash model is converted; the head's stored rows and the fixed term are not timed |
| Flash's routing | mini's, at sx3's form, mapped by layer | flash has not been run with our forms |
| Two tokens | the experts' cost when the draft is right (the next real token) and when it is wrong (disjoint) | a wrong draft's own routing is not read |
| 256 experts per layer | 64 for bal and 64 for the slot | RAM; a token's experts are read from DRAM either way |
| Reviewer (rule 6) | none | no GPU, and no new primary metric: the acceptance formula is the desk's MTP rows with measured inputs |

**Cost:**
- part 1 is about a day of code plus about 1 h of CPU for parity;
- part 2 is about 1 h of CPU;
- part 3 is about 30 min of an idle machine. It needs the user's go, or a free table: it books itself like S3C.

**Code:**
- `benchmarks/chatbot50/c50_engine.c` (TQ2_0 with the correction, `iqk_mul_mat`);
- `benchmarks/stage3/`: `s3d_convert.py`, `s3d_step.c`, `s3d_build.sh`, `s3d_reuse.py`, `s3d_cells.py`, `s3d_verdict.py`;
- the hook's `--moe-dump` (`benchmarks/stage1/s1_moe_hook.h`).
