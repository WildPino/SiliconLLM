# Stage 3, S3F: stage 1's chat and gsm8k panels widened, Ling-mini. PROTOCOL

2026-12-12. Decided after S3E's result (`S3E_ATTENTION_CHEAP_FORMS_RESULT_20261210.md`), before the stage's quality target is decided. CPU only, beside the sparse runs. The organ-code cell stays next on the GPU, with V in its base. The recall levers that fit the margin are counted on the desk in `S3_RECALL_LEVERS_DESK_20261212.md`.

## Why

S3E found that resampling the 40-item chat panel alone gives 83% of the variance of sx3's overall delta (`s3f_desk.json`: 80% by the projection's own count).
- That is why the label needs a point near −1.5 today.
- V's overall loss (−1.33 against sx3) sat on the two small panels, chat (−7.5) and gsm8k (−5.0).

This cell asks two questions:
- Is the label far because of quality, or because chat has 40 items?
- Is V's cost on chat and gsm8k real?

## Panels (`benchmarks/stage3/s3f_panels.py`)

| Panel | Today | Widened | New items |
| --- | ---: | ---: | --- |
| chat | 40 | **400** | 360 written for this cell (`a4_chat_panel_v2_ext.json`) |
| gsm8k | 100 | **500** | GSM8K test items 100-499, in file order |
| nq, tqa, arc, mmlu | 600, 600, 600, 570 | unchanged | none |

**How the new chat items were chosen.**
- All 360 were written before any arm ran on them, and no arm's answer was read.
- There are 180 in Italian and 180 in English, in 7 categories: capitals, geography, science, history, culture, arithmetic, words.
- The countries, facts and numbers differ between the two languages, so an Italian item is not the translation of an English one.
- Each prompt asks for a full sentence, so the language rule has words to read.
- The pass rule is v1's: a keyword (whole word, case- and accent-insensitive), the language by the stop-word rule, and an end on a stop ID within 256 tokens.
- No item is removed after the run, whatever any arm answers.

**gsm8k** takes the next 400 items in file order, chosen by position alone.

**Build controls** (`s3f_inputs.json`, all passed):
- A4's renderer reproduces A4's own first and last chat and gsm8k lines.
- No id or prompt repeats.
- No keyword appears in its own prompt. One did (156 ÷ 12 was 144 ÷ 12, whose answer is in the prompt) and was rewritten before the hash.
- The inputs manifest's sha256 is **aab7f996…c414a**, and the chain refuses any other.

**Only the new items run.** The old items' outputs and scores are stage 1's and S3E's: same binaries, settings and files.

**The four arms**, each exactly as in its own cell:
- **ref:** stage 1's reference, P0 with no hook mode;
- **sx3;**
- **sxa_v:** sx3 with P0's V rows;
- **sxa_all:** sx3 with all of P0's attention.

## Lines (`s3f_panels.py verdict`; paired bootstrap, stage 1's seed and draws, on the widened panels)

**Per arm:** stage 1's label, with the gates re-registered as shares before the run:
- **Chat gate:** the pass rate is at least ref's minus 10 points. That is the old 4 of 40.
- **Degenerate gate:** the share of degenerate answers is at most ref's plus 3 in 140. Today it is counted over the 140 chat and gsm8k outputs; after the cell, over 900.

**The point the label needs,** −5 + (Δ − CI lower), is computed two ways:
- at the arm's own width;
- **with the chat panel held fixed in the bootstrap, as if it were infinite.** That is the most any widening of chat can give.

**V on chat:** sxa_v − sx3 on the chat pass rate.
- **COSTS CHAT** if the upper end < 0.
- **KEEPS CHAT** if the lower end > −10 points, the gate's width.
- **NOT SHOWN** otherwise.

**V on gsm8k:** **COSTS GSM8K** if the upper end < 0, otherwise **NOT SHOWN**.

**Thesis count.** sxa_v's widened point plus the codes at their desk top (+0.83), and plus the IQ3_K copy's ceiling (+0.56), against the point sxa_v's own CI needs.

**Trivial control** (rule 3): each of ref's new responses is scored against the keywords (gsm8k: the answer) of the item 180 (200) places away. It must pass ≤ 5%, or the cell is VOID: a check that passes on another item's answer is not item-specific.
- The selftest checks this on the real items: synthetic answers naming each item's first keyword pass 100% on their own items and ≤ 5% shifted.
- Planted generic keywords ("the", "la") are caught.

**Reported beside, not a line:**
- the label with chat resampled by cluster (each old item alone; new items by language and category);
- ref's pass rate on the new items against the old.

**VOID** if:
- a pin or the manifest differs;
- a panel is not COMPLETE;
- a CONFIG, MIX or MOE line does not confirm the arm's model, the slot copy, k = 4 and the stop IDs;
- the trivial control fails.

**Selftest:** 15 cases, all passing.

## Desk prediction for the infinite-chat line (registered; `s3f_desk.json`, today's items only)

Per-panel bootstrap variances are scaled by n_old / n_new (normal approximation). Today's normal-approximation figure, −1.47, matches the bootstrap's −1.48.

| Arm | Δ today | Needs today | Chat 400, gsm8k 500 | **Infinite chat, gsm8k 500** | Infinite chat, gsm8k 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sx3 | −4.29 | −1.47 | −3.45 | **−3.81** | −3.44 |
| sxa_v | −5.63 | −1.27 | −3.42 | **−3.83** | −3.44 |
| sxa_all | −3.17 | −2.79 | −3.80 | **−3.94** | −3.73 |

**So widening can move the needed point by about 2.3 points at most, from −1.5 to about −3.8.** At 400 items, chat gives 2.0 of that.
- sx3 at today's point (−4.29) would still miss by 0.5-0.8.
- sxa_all at today's point (−3.17) would be inside the budget.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| V COSTS CHAT and fails the gate | V leaves the recipe. The margin goes to the slot copy (IQ3_K, desk page), and the codes cell runs on sx3. |
| V KEEPS CHAT, or NOT SHOWN with the gate passing | V stays. The codes cell runs on sx3+V, as decided. |
| sxa_v's widened point plus the codes' top is under its own needed point | The target decision stands as S3E read it: with these levers, quality on mini does not close inside the line. |
| sxa_v plus the codes' top reaches its needed point | The label is reachable inside the line on the condition that the codes deliver, so the codes cell decides it. |
| Any arm is WITHIN BUDGET on the widened panels | The widened panels are proposed as stage 1's panels from now on. Moving to them is the user's decision. |

## Predictions

| Line | Prediction |
| --- | --- |
| Trivial control ≤ 5% | 95% |
| ref's pass rate on the new chat items | 65-85% (70% on the old 40) |
| sx3's needed point, infinite chat | −3.5 to −4.1 |
| V on chat | COSTS 30%, KEEPS 35%, NOT SHOWN 35% |
| V on gsm8k | COSTS 20% |
| WITHIN BUDGET on the widened panels | sx3 25%, sxa_v 20%, sxa_all 50% |
| sx3+V plus the codes' top reaches its needed point | 40% |

## Literature (rule 2, read in the source)

**Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"** (arXiv 2411.00640).
- **Clustering.** When questions come in groups, "a key assumption of the Central Limit Theorem (or a bootstrap) is violated" (§2.2). In his reading-comprehension evals, "clustered standard errors can be over 3X larger than naive standard errors" (Table 4).
- **Pairing.** Paired differences on the same questions give "a 'free' reduction in estimator variance when comparing two models", but only when the models' scores are correlated (§4.2).
- **Panel size.** His power analysis (§5, eq. 9) concludes that "new evals should contain at least 1,000 questions".
- **Failure modes for us.**
  - Our new items come in 14 language-by-category groups. The label keeps stage 1's item bootstrap, and the clustered label is reported beside it. If the two differ, the result says so.
  - 400 chat items are below his 1,000. The infinite-chat line bounds what more items could give.

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| Chat items | Written by one author, not sampled from a population | No IT/EN short-answer set with stage 1's checks exists. The clustered reading is reported beside. |
| gsm8k | 500 of 1,319 | All 1,319 would take about 9 h more per arm, and the desk gives that 0.1 point or less. |
| Arms | 4 | e2e_rowx, sx19, sxa_kv and top4dm16 keep their 40/100-item labels. |
| Old items | Not re-run | The settings and binaries are the same, so the outputs are reused. |
| Recall panels | Not re-read | nq and tqa have 600 items each and carry about 5% of the variance. |
| Chat gate | A share, at the same 10 points | The old gate was a count on 40 items. |

## Cost

- **Per hooked arm:** 360 chat × ~11 s plus 400 gsm8k × ~27 s, about 4.1 h (S3E's per-item times).
- **ref:** about 3 h.
- **Total:** about 15-18 h of CPU, beside the sparse runs.
- No GPU and no new primary metric, so no reviewer. The time guard is 24 h per process.
- **Booking:** an OCCUPATO row, 6 threads, about 30 GB, not a benchmark.

**Code:** `benchmarks/stage3/s3f_panels.py`, with build, run, score, verdict, desk, selftest and chain (`python -I benchmarks/stage3/s3f_panels.py chain`).
