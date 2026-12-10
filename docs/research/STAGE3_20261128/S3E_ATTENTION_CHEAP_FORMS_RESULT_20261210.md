# Stage 3, S3E: attention's cheap forms on sx3, Ling-mini. RESULT

2026-12-10. Protocol: `S3E_ATTENTION_CHEAP_FORMS_PROTOCOL_20261209.md` (`8bd4356`). Chain 2026-12-09 21:14 to 2026-12-10 11:15, CPU only, beside the D-R run. Verdict `benchmarks/stage3/results/s3e_verdict.json`: **valid**. All four exports read back (cosine 0.938-0.944 with e2e_rowx's own rows), selftest 17/17, all 7 panels COMPLETE per arm, and every CONFIG confirms the arm's file, the copy and the slot in layers 1-19.

**Outcome: V BUYS RECALL; NO ARM INSIDE THE MARGIN REACHES THE LABEL'S POINT.** Storing V alone gives back as much recall as storing all of attention. No form that fits the 3.35 ms margin reaches stage 1's label, even with the organ codes at their desk top.

## Lines

Against sx3 (recall = mean of nq and tqa; paired bootstrap, stage 1's seed and draws):

| Arm | Recall gain [CI95] | Recall line | All panels vs sx3 [CI95] | vs ref [CI95] | Label | Chat (ref 28) | ms on flash | Margin left |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| sxa_v | **+2.75** [+1.00, +4.50] | **BUYS** | −1.33 [−4.56, +1.78] | −5.63 [−9.29, −1.86] | UNDECIDED | 22: **gate fails** | 0.72 | 2.64 |
| sxa_kv | +2.08 [+0.50, +3.75] | BUYS | −1.05 [−4.22, +2.03] | −5.35 [−8.67, −1.98] | UNDECIDED | 21: gate fails | 1.43 | 1.92 |
| sxa_l3 (14, 16, 17) | +1.00 [−0.50, +2.50] | NOT SHOWN | +0.00 [−2.20, +2.18] | −4.29 [−8.01, −0.50] | UNDECIDED | 25 | 1.74 | 1.61 |
| sxa_all, control | +2.58 [+0.67, +4.50] | BUYS | +1.13 [−2.40, +4.61] | −3.17 [−5.40, −0.96] | UNDECIDED | 27 | 11.12 | −7.76 |

sx3 is at −4.29 with recall −9.25 and chat 25. Degenerate answers are 0-1 everywhere, within the gate.

Per panel, points against the reference:

| Panel (items) | sx3 | sxa_v | sxa_kv | sxa_l3 | sxa_all |
| --- | ---: | ---: | ---: | ---: | ---: |
| nq (600) | −7.83 | −5.00 | −5.33 | −6.33 | −5.50 |
| tqa (600) | −10.67 | −8.00 | −9.00 | −10.17 | −7.83 |
| gsm8k (100) | 0.00 | −5.00 | +1.00 | −1.00 | −2.00 |
| arc (600) | +2.17 | +1.33 | +0.50 | +0.83 | −1.17 |
| mmlu (570) | −1.93 | −2.11 | −1.75 | −1.58 | 0.00 |
| chat (40) | −7.50 | −15.00 | −17.50 | −7.50 | −2.50 |

## What the result says

1. **The organs' recall in attention sits in V.**
   - V alone returns +2.75 recall, and all of attention returns +2.58. The two are inside each other's noise.
   - Adding K returns less (+2.08), not more.
   - This is the direct reading that amendment 5 lacked. The elimination holds, but the size is about half the 4.75 points the desk counted: the control brings recall to −6.67, while top4dm16 is at −1.58.
2. **V's overall loss comes from two small panels.**
   - sxa_v loses 1.33 overall against sx3, from chat (−7.5) and gsm8k (−5.0), the 40- and 100-item panels.
   - On chat, against sx3, V gains 4 answers and loses 7. A 4-against-7 split is well inside chance. Still, 22 is under the gate's 24, and the gate is the registered line.
3. **The label's width is the chat panel.**
   - Resampling one panel at a time, chat alone gives a spread of 1.60 points on sx3's overall delta, against 1.76 for all panels together. That is 83% of the variance (0.93 of 1.13 for the control).
   - This is why the label needs a point near −1.5: the 40 chat items set the CI's width.
   - This split was computed after the verdict. It is not a registered line.

## Thesis count (the protocol's rule-4 line)

Each arm's point plus the organ codes at their desk top (+0.83), against the point its own CI width needs:

| Arm | Point with codes at top | Label needs | Reaches | Fits the margin |
| --- | ---: | ---: | --- | --- |
| sxa_v | −4.80 | −1.34 | no | yes |
| sxa_kv | −4.51 | −1.68 | no | yes |
| sxa_l3 | −3.46 | −1.28 | no | yes |
| sxa_all | −2.33 | −2.77 | **yes** | **no**, 7.76 ms over |

**Only all of stored attention plus the codes at their top reaches the label, and it does not fit under the line.** Every arm that fits stays 2.2 to 3.5 points short. Under the protocol's fourth row, this is measured, not inferred: **with these levers, quality on mini does not close inside the speed line.** That is a decision on the stage's targets.

## Decisions (as registered)

- **A cheap arm BUYS RECALL:** sxa_v, the cheapest, enters the recipe at 0.72 ms (margin left 2.64, or 1.85 against S3D's rows on the desk). The codes cell runs on top of it.
- Its chat gate fails on 4 answers gained against 7 lost. The codes cell will report sx3+V's chat beside sx3's.
- **No arm reaches the label's point inside the margin:** the stage's quality target goes to a decision.

## Predictions, scored

| Line | Predicted | Read |
| --- | --- | --- |
| sxa_all | BUYS 65%, +2 to +5; all panels +1 to +4; reaches the label 35% | BUYS +2.58, in range; +1.13, in range; reaches only with the codes at their top |
| sxa_v | BUYS 20%, 0 to +1.5 | **BUYS +2.75, above the range**: V was underrated |
| sxa_kv | BUYS 30%, 0 to +2 | BUYS +2.08, at the edge |
| sxa_l3 | BUYS 25%, 0 to +2 | NOT SHOWN, +1.00 |
| A cheap arm with the codes reaches the label | 10% | no |

**Literature, read against the result.**
- llama.cpp's heuristic gives attn_v more bits at the low types, and this is the first measurement here that supports it.
- Geva et al.'s upper layers did not show (sxa_l3 NOT SHOWN). Their failure mode, that the mappings sit in head parameters beyond 3 layers, fits this.

## Limits

- One data order: the 1.9-point seed gap applies to every overall figure.
- The ms are bytes at IQ2_KS's measured rate. A split V tensor on flash needs a second mat-vec per layer, which is not timed.
- The stored values are mini's Q6_K. Flash's QKV is Q6_K in only half its layers.

## One recommendation

**Before deciding the quality target, widen the chat panel, which today sets 83% of the label's width.**
- It is CPU only, so it can run while D-R holds the GPU.
- It would tell whether V's chat cost (−3 answers) is real.
- It would tell whether the point the label needs is near −1.5 because of quality, or because chat has 40 items.

**What would disprove it:** a widened panel that leaves the needed point above the best fitting arm with the codes (−3.46). Then the target decision stands as it reads today.

The organ-code cell stays next on the GPU, with V in the base.
