# Stage 3, S3F: stage 1's chat and gsm8k panels widened, Ling-mini. RESULT

2026-12-12. Protocol: `S3F_WIDENED_CHAT_GSM8K_PANELS_PROTOCOL_20261212.md` (`8eec2fd`). The chain ran from 2026-12-12 10:54 to 21:49 on CPU only, beside the sparse runs.

The verdict is in `benchmarks/stage3/results/s3f_verdict.json` and is **valid**:
- the inputs manifest is aab7f996;
- the selftest passed 15/15;
- all 8 new panels are COMPLETE;
- every CONFIG, MIX and MOE line confirms the arm's file, the slot copy, k = 4 and the stop IDs;
- the trivial control passes: ref's answers scored against another item's keywords pass 1.4% on chat and 2.0% on gsm8k, against the 5% limit.

**Outcome: V KEEPS CHAT. sx3+V is WITHIN BUDGET on the widened panels, at the edge.** S3E read V's chat cost and the label's distance from the 40-item panel. Neither holds at 400 items.

## Lines

Paired bootstrap against ref with stage 1's seed and draws, on chat 400 and gsm8k 500. Recall panels are unchanged.

| Arm | Δ vs ref [CI95] | Label | Label needs | Needs, chat infinite | Chat pass (gate ≥ 78.25) | Clustered CI95 (beside) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| sx3 | −4.21 [−5.55, −2.85] | UNDECIDED | −3.66 | −3.80 | 83.25 | [−5.64, −2.82] UNDECIDED |
| **sxa_v** | **−3.60 [−4.90, −2.27]** | **WITHIN BUDGET** | −3.70 | −3.82 | 83.00 | [−5.006, −2.24] UNDECIDED |
| sxa_all (control, does not fit) | −3.07 [−4.33, −1.79] | WITHIN BUDGET | −3.74 | −3.89 | 84.50 | [−4.47, −1.68] WITHIN BUDGET |

- ref's chat rate is 88.25.
- Degenerate answers are 0-1 of 900 per arm, against ref's 0, so the degenerate gate passes.
- **V on chat (sxa_v − sx3):** −0.25 points [−3.50, +3.00], so the line is **KEEPS CHAT**. On the new items, V gains 17 answers and loses 15.
- **V on gsm8k:** −0.60 [−4.20, +3.00], so the line is **NOT SHOWN**. It gains 33 and loses 31.

Per panel, points against ref (chat and gsm8k widened, the other panels from S3E):

| Panel (items) | sx3 | sxa_v | sxa_all |
| --- | ---: | ---: | ---: |
| nq (600) | −7.83 | −5.00 | −5.50 |
| tqa (600) | −10.67 | −8.00 | −7.83 |
| gsm8k (500) | −2.00 | −2.60 | −0.20 |
| arc (600) | +2.17 | +1.33 | −1.17 |
| mmlu (570) | −1.93 | −2.11 | 0.00 |
| chat (400) | −5.00 | −5.25 | −3.75 |

## What the result says

1. **V's loss was the small panels.**
   - On the old panels, sxa_v lost 1.33 overall against sx3. On the widened ones it gains 0.61.
   - Its chat moved from −15 to −5.25 against ref, and its gsm8k from −5 to −2.6.
   - The 4-against-7 split on S3E's 40 items was chance, as its result said it could be.
2. **The label's distance was mostly the panel's width.**
   - The point the label needs moved from −1.27 to −3.70 for sxa_v. The desk predicted −3.42 at these widths and −3.83 with chat infinite. The read infinite-chat figures, −3.80 to −3.89, match the desk.
   - Widening chat further could move the needed point by 0.12 more at most.
3. **sxa_v's label is at the edge.**
   - Its point is 0.10 above what the label needs.
   - With chat resampled by cluster, the lower end is −5.006, 0.006 past the line. That reading is reported beside the label, not as a line, but it says the margin is nothing.
   - The codes' desk top (+0.83) would give the margin.

## The new items are easier than the old (reported beside; the split was computed after the verdict)

- **ref passes 90.3% of the new chat items, against 70% of the old 40.** The prediction was 65-85%, so it missed.
  - The English half is near the ceiling: ref passes 172 of 180, against 153 of 180 in Italian.
- **The arms' failures relative to ref did not shrink on the new items.**
  - On the new items: sx3 fails 52 to ref's 35 (1.49×), sxa_v 50 (1.43×), sxa_all 49 (1.40×).
  - On the old 40: 15, 18 and 13 against ref's 12 (1.25×, 1.50×, 1.08×).
  - So the easier items lower the gap in points, but not by hiding the arms' errors.
- A chat panel whose English half sits at 95% has less room to show a loss. That is the limit of this reading, and the last point under Limits.

## Thesis count (the protocol's rule-4 line)

| | Point | Needs | Reaches |
| --- | ---: | ---: | --- |
| sxa_v, widened | −3.60 | −3.70 | yes, by 0.10 |
| + codes at their desk top (+0.83) | −2.77 | −3.70 | yes, by 0.93 |
| + IQ3_K copy ceiling (+0.56) | −2.21 | −3.70 | yes, by 1.49 |

**Both rows reach the needed point, so stage 1's label is reachable inside the speed line on mini.** Without the codes, it rests on a 0.10 margin that the clustered reading does not keep. S3E's reading, that quality does not close inside the line, came from the 40-item panel.

## Decisions (as registered, rule-5 table)

- **V KEEPS CHAT and the gate passes, so V stays.** The codes cell runs on sx3+V, as decided.
- **sxa_v plus the codes' top reaches its needed point.** The label is reachable inside the line on the condition that the codes deliver, so the codes cell decides it.
- **Two arms are WITHIN BUDGET on the widened panels.** The widened panels are therefore proposed as stage 1's panels from now on, which is the user's decision.

## Predictions, scored

| Line | Predicted | Read |
| --- | --- | --- |
| Trivial control ≤ 5% | 95% | 1.4% and 2.0% |
| ref on the new chat items | 65-85% | **90.3%, missed** |
| sx3's needed point, chat infinite | −3.5 to −4.1 | −3.80 |
| V on chat | KEEPS 35% | KEEPS |
| V on gsm8k COSTS | 20% | NOT SHOWN |
| WITHIN BUDGET | sx3 25%, sxa_v 20%, sxa_all 50% | sx3 no, sxa_v yes, sxa_all yes |
| sx3+V plus the codes' top reaches | 40% | yes |

## Limits

- **One author wrote the 360 chat items, and they came out easier than the old ones.** A fresh chat set from another source could put the gap back.
- **One data order.** The 1.9-point seed gap applies to every overall figure, and it is larger than sxa_v's 0.10 margin.
- nq and tqa were not re-read, and they carry the recall deficit.

## One recommendation

**Adopt the widened panels (chat 400, gsm8k 500) as stage 1's panels from now on. Judge the organ-codes cell, next on the GPU, on sx3+V against them.**
- With 400 items, chat no longer sets the label's width: a wider panel could move the needed point by 0.12 at most.
- sx3+V needs the codes for a margin that survives the clustered reading.

**What would disprove it:** the codes cell's own re-read of sx3+V on these panels falling under its needed point. Or a chat set from another source in which sx3+V's gap to ref returns toward the old 40's −15 points; then the widened panel is too easy to judge chat.
