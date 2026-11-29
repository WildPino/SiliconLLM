# Stage 3: training the stack's codes as well as its scales. DESK PAGE

2026-11-29. No cell runs from this page. It records what the literature says about training 2-bit codes, what recall the recipe can expect from it, and the hours on flash, so the cell is ready for when the machine is not needed for timings.

**The lever.** Today's recipe trains the scales only, end to end (M2 per row, e2e_rowx's method). The codes stay as they started:
- the experts' bal codes from one block-by-block pass (M1) at 1.5 M positions;
- the organs' IQ2_KS codes post hoc, never trained.

This lever trains the codes block by block (M1, straight-through estimator for the codes, LSQ for the scales), then retrains the scales with M2. The trained codes stay in the same grids: bal's four levels, and IQ2_KS's at most 4 values per block of 32. ik's kernels read both, so **the lever costs no ms**. The checks that already exist (values per block) enforce the grids.

## What the literature says (read in the papers)

| Source | What it measured | Numbers, as printed |
| --- | --- | --- |
| EfficientQAT, 2407.11062, Tables 4, 5, 7 | Block-AP (codes and scales, block by block, STE) then E2E-QP (scales only, codes frozen). **This is our M1 then M2.** | Llama-2-7B, 2 bits, group 64, zero-shot average. Block-AP training only the scales: 55.20. Codes too: 58.99. Then E2E-QP: 60.14. FP16: 64.86 (Table 1). Llama-2-70B: Block-AP 26.6 h plus E2E-QP 14.3 h on one A100, with 4,096 × 2,048 samples for 2 epochs and 4,096 × 4,096. |
| PV-Tuning, 2405.14852, Table 1 | Codes trained end to end, against continuous parameters only | Llama-2-7B, AQLM 2.01 bits, zero-shot average. Calibration only 53.2. Continuous only 56.57. With codes: STE 57.04, PV 57.81, PV + STE 58.19. |
| ParetoQ, 2502.02631, Fig. 3, §2.2 | Accuracy against QAT tokens at 1-4 bits | 2-bit QAT saturates at about 30 B tokens. At 2 bits and below the weights move about 40% from their start, against 10-20% at 3-4 bits ("reconstruction" against "compensation"). |
| LLM-KICK, 2310.01382 | Factoid QA under GPTQ, 8 and 4 bits, post hoc | Knowledge questions are where compression shows first. No trained 2-bit codes. |

- **Codes add to scales:**
  - Block by block, training the codes closes 39% of the gap that scales alone leave: (58.99 − 55.20) / (64.86 − 55.20).
  - End to end, codes add between 14% (STE) and 48% (PV + STE) to what the continuous parameters gained over calibration.
- **No paper measures closed-book recall (NQ, TriviaQA) under trained 2-bit codes.**
  - Every gain above is perplexity or a commonsense average.
  - EfficientQAT's only knowledge number is MMLU on Alpaca-tuned Llama-1 (Table 3: 7B 34.6 FP16, 32.6 at 2 bits).
  - **So the recall expected below is ours, not the literature's.**

**Known ways to fail, and where each touches this recipe.**
1. **A block loss is blind to the stack.**
   - What we have seen: every organ training of stage 2 was M1 and lost to IQ2_KS post hoc, and block loss did not see the gap (`S2_DELIVERY_20261105.md`). Those trainings started from other grids with one scale per row, not from IQ2_KS's values with a scale per 32.
   - The guard: start from IQ2_KS's values and judge on the panels, with IQ2_KS post hoc as the zero. M5 (the loss 4 blocks downstream) is the fallback.
2. **Overfitting with few samples.** In EfficientQAT, more Block-AP samples cut the train-validation gap from 1.07 to 0.06 and raised accuracy from 57.14 to 58.99 (§4.3, text; the sample counts are only in Fig. 3). Mini's 1.5 M positions are below their 8.4 M; flash's 16.8 M match their two epochs.
3. **STE instability.**
   - PV-Tuning reports STE diverging on heavily quantized models (§2, §3.2).
   - Bal's M1 on mini did not diverge: block loss fell on every layer.
   - PV-Tuning's own V step chooses which codes to change by the size of each weight's Adam update, so it needs Adam's state for every weight. On flash that state does not fit: full QAT already needs 412 GB, `s2f_feasibility.json`.
4. **Too few tokens for 2 bits.**
   - 16.8 M positions is about 1/1,800 of ParetoQ's saturation point.
   - With that few, codes can only adjust between neighbouring levels. They cannot rebuild what quantization lost, so the gain has a low ceiling.
5. **Scales trained on old codes.** M2's scales are trained on frozen codes. They must be retrained after M1, as in EfficientQAT, so the hours below count both.

## How much recall the recipe can expect (desk)

sx3's recall is −9.25 against the reference. Here is where it sits, from S2N amendment 4 and S3A:

| Part | Recall points | Do codes touch it? |
| --- | ---: | --- |
| k = 4 | 1.58 | no |
| Organs beyond k = 4 (by elimination attention, amendment 5) | ~4.75 | yes: IQ2_KS's codes, never trained |
| Experts outside the slot | ~1.25 | yes: bal's codes, trained once at 1.5 M |
| The slot's IQ3_KS copy | 1.67 | no: it comes from BF16 |

**Ceiling: about 6.0 of the 9.25 recall points.**

**The expectation:**
- **Organs:** apply EfficientQAT's 39% to the organs and PV's 14-48% range around it: +0.7 to +2.3 recall points, central +1.8.
- **Experts:** their codes are trained already, and more positions moved EfficientQAT's accuracy by about a fifth of its gap: +0.2 to +0.5.
- **Sum:** **+1 to +2.5 recall points.** Recall is 2 of the label's 6 panels, so that is **+0.3 to +0.8 overall:** sx3's −4.29 would land near −3.5 to −4.0.
- **What that means:** the lever is real but small. It does not bring sx3 inside the budget alone, which needs a point near −1.5 for the CI's lower end to reach −5. It costs no ms and adds to the other levers.

## Hours on flash (RTX 3060, the budget is ~360 h)

| Step | Hours | Source |
| --- | ---: | --- |
| M1, the experts' bal codes, 16.8 M positions | 86.4 | measured rate, S2E test 4 |
| M1, the organs' codes (attention, shared expert, dense FFN), 16.8 M | ~43 | desk: per layer the organs hold about half the routed experts' active weights at k = 8 |
| M2 per row, 16.8 M (e2e_rowx's method) | 80.6 | measured, S2N cell F |
| **Total** | **~210** | |

- **Against today's recipe:** bal's codes on flash need at least the 1.5 M pass, 7.7 h. Today's recipe therefore has 88.3 h of training. The lever adds about 122 h and leaves about 150 h of the ~360 h free.
- **With M5 instead of M1 for the experts:** 124 h, about 248 h in total, which still fits.
- **Not measured:** M1 at 16.8 M streams about 550 GB of activations (`s2f_feasibility.json`), against 80 GB of host RAM. They go to disk: D: has 678 GB free. The disk's rate has not been read. The teacher's 205.8 GB of BF16 is read once per pass.

## What to launch when the machine is free

**One cell on mini, organs first: the stack's organ codes trained by M1 from IQ2_KS's values (1.5 M positions), then the scales by M2 as e2e_rowx, read in sx3's form.**
- **Why the organs:** they hold the largest share that codes can reach, and their codes have never been trained.
- **The experts:** they keep e2e_rowx's codes, so a difference belongs to the organs.
- **Lines:**
  - recall against sx3, with the stage-1 label and the chat gate;
  - IQ2_KS post hoc, that is sx3 itself, is the zero;
  - every block of 32 must hold at most 4 values.
- **Cost (desk):** about 6 h of GPU for the organs' M1, measured on nothing yet, plus 4.2 h for M2 (e2e_rowx's measured 15,110 s) and about 5 h of CPU panels.
- **Before it runs:** a reviewer, since the cell may pass 10 h of GPU.
- **If it pays on recall:** the experts' second pass and flash's hours follow.
- **What would refute this page:** a recall gain of 0 or less with the grids held, which would close codes as a recall lever at these token counts.
