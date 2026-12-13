# Stage 3, S3G: the organs' codes trained on sx3+V, and a chat panel at the original difficulty, Ling-mini. PROTOCOL

2026-12-13. Decided after S3F's result (`S3F_WIDENED_CHAT_GSM8K_PANELS_RESULT_20261212.md`):
- V is in the recipe;
- the organ-codes cell runs on sx3+V;
- the widened panels are kept.

Stage 1's label is not declared until it is also read on a chat panel at the original panel's difficulty. This cell adds that panel, CPU only, tuned on the reference alone. Objections from the independent reviewer and how they were answered are at the end.

## Part 1: a new chat panel at the original difficulty (`benchmarks/stage3/s3g_chat.py`)

**Why.** S3F's 360 new items came out easier than the original 40: ref passes 90.3% of them against 70.0%. A panel at 90% has little room to show a loss.

Before choosing a target, the original 40 were run again on today's reference. All 40 generations are byte-identical to stage 1's, so the 70% is the model's own rate and not a pipeline change. The failures are easy facts answered wrong ("Il Colosseo si trova a Parigi"), plus two answers too short for the language rule.

**Source.** Mintaka (Sen et al., COLING 2022):
- 20,000 questions written by crowd workers, with professional translations in 8 languages, Italian included (§4.4);
- answers linked to Wikidata with labels per language;
- 8 categories, and 9 complexity types that include "generic" (§3).

All three splits are pinned by sha256 (train c417cdb0, dev 2970c155, test d2c94a73). No split was ever run here, and none is known to be in the reference's training data.

Wikidata's English and Italian labels and aliases for the 5,580 answer entities were fetched once (16,153 aliases, sha 102e0694).

**Item rule, fixed in code before any run** (nothing is removed after it):

| Step | Rule |
| --- | --- |
| Keep | Entity answers with exactly one entity that has both an English and an Italian label in Mintaka; numerical answers with one integer; date answers, with the year as keyword. Boolean, string, zero-answer and multi-answer items are out. |
| Language | Each question is used once. A seeded shuffle makes half Italian (Mintaka's translation) and half English. |
| Prompt | The question plus the widened panel's suffix ("Rispondi con una frase completa." / "Answer in a full sentence."). |
| Keywords | **Entity:** Mintaka's label plus Wikidata's label and aliases, English for EN items and Italian plus English for IT items. An alias needs ≥ 3 letters or digits and must not be a stop word. **Number:** the digits; from 1,000 up also the grouped forms (1,500 / 1.500 / 1 500); the word for 0-20, unless it is also a common word (one, uno, una, sei). Stage 1's chat check, unchanged. |
| Out | Any item with a keyword inside its own prompt (a comparative question names its answer). |
| Halves | A second seeded shuffle splits the 14,291 kept items: **A, 7,145 items, tunes; B, 7,146, judges.** |
| Cells | Category (8) × generic or complex: 16 cells, with 206 to 751 items each in A. Half A holds 4,960 entity, 1,541 numerical and 644 date items. |

**Tuning rule (the reference only, half A only, cells and never items).**
- **Target:** T = 70.0%, the reference on stage 1's chat (28 of 40). **Band: [62.5%, 77.5%],** about one standard error of the original panel (7.2 points).
- Cells are sorted by ref's rate on A:
  - from the easiest if all of A is under T;
  - from the hardest otherwise.
- The chosen set is the prefix whose pooled rate on A is nearest T, and that rate must lie inside the band.
- **Fallback:** if it does not, the cells become category × complexity type, and the rule runs once more. Only cells with ≥ 100 items in A (43 of 65) are eligible, so a small cell's lucky rate cannot lead the ranking. If that fails too, the source cannot reach the band: there is no new panel, and no stage-1 label is declared.
- The tuning runs once and writes `s3g_chat_calibration.json`. A second run is refused.

**Judging half.**
- B's items in the chosen cells form the panel. If there are more than 1,000, a seeded draw of 1,000 is taken by position alone (Miller's 1,000-question floor).
- The reference runs on them once. **Its rate must lie inside the band, or the new panel is VOID.** Nothing is re-tuned on B.
- **Trivial control:** ref's B answers scored against another item's keywords must pass ≤ 5%. This holds overall and within each answer type of ≥ 50 items: numbers are paired with numbers, years with years.
- Only after both checks do the arms run on it.
- The B check tests that the tuned rate reproduces (SE about 1.5 points at 1,000 items). It does not test that the difficulty is the original panel's in kind: Mintaka is factual QA, and the 40 items are mixed.

**Expected reference rate (registered):**
- On all of A: 45-60%. T5-XL fine-tuned closed-book reads 41% on generic and 9-44% on the complex types (Table 9). Our check accepts any keyword or alias, which is looser than hits@1.
- On B: 64-72%, slightly under A's chosen rate, because cells chosen on A regress.

## Part 2: the organs' codes, trained end to end on sx3+V (`s3g_codes.py`, `s3g_train.py`)

**The grid** (`s3g_codes.py grid`, already run, `s3g_grid.json`).
- ik's quantizer wrote the organs in IQ2_KS again, with S2L's command, imatrix and rules.
- Every block of 32 was decoded to its 4 levels and 2-bit codes.
- **Control passed:** all 301 M organ weights, decoded and rounded to BF16, equal ks_stk4's bytes. The grid is exactly the one sx3 reads.
- The nearest level of each original BF16 weight equals ik's code for 99.86-99.91% of weights.

**Three arms, all S2N's e2e_rowx run again.** Same teacher, data, forms and held-out sets, 1.5 M positions, scales exp(τ+θ) at 3e-3 by a cosine to 0.

| Arm | What changes from e2e_rowx | Why |
| --- | --- | --- |
| **m2v** | The V rows hold P0's values (read from sxa_v's file); every row multiplier trains. | The control: sx3+V with its scales trained with V in place. |
| **m2v2** | m2v with the second data order (seed + 1, as e2e_row2). Only its recall panels run. | Measures how far two data orders land apart on recall. |
| **codes** | m2v, plus every other organ weight (attention Q, K and output, layer 0's FFN, the shared expert) is a latent fp32 weight read through the nearest of its block's 4 levels, with the gradient passed straight through (STE). | The lever. The levels never move, so each block keeps ≤ 4 values: the file stays IQ2_KS's, at 0 ms. |

**How the codes arm trains.**
- **Latent start:** the original BF16 weight. Where that is not ik's nearest level (0.09-0.14%), the latent starts on ik's level, so the step-0 codes are sx3's (checked).
- **Optimizer:** Adafactor in a group of its own, at LC by a cosine to 0. A step moves a latent by about LC × its tensor's RMS.

**Steps, in order (each gates the next).**
1. **The pick.** LC ∈ {1e-3, 3e-3, 1e-2}, plus m2v as the baseline, each run to 150 k positions and read on held-out 'pick' top-1 (S2N's lrs and length).
   - If no LC beats m2v there, codes does not train, and its line reads **CODES DO NOT PAY AT THE PICK**.
2. **Planted control** (rule 3), at the picked LC with the arm's cosine and its scales training, for 300 k positions.
   - **Setup:** in the shared expert's down projection of layers 5-14, two seeded 5% sets of weights start at the same distance from a midpoint:
     - **planted** latents start 0.05 of a level gap past the midpoint, on a neighbour level drawn at random up or down, so their code is wrong;
     - **decoy** latents start 0.05 of a gap short of the same midpoint, so their code is right.
   - **PASS:** the share of planted weights back on their code is ≥ 2× the share of decoys pushed off theirs, and at least 0.10 above it.
   - **If it fails:** codes does not train, and its lines read NOT MEASURED.
3. **codes, m2v, m2v2** at 1.5 M positions.

**Export** (s2n_export's rule):
- organ values are bf16(level[code]) times the row multiplier; experts' d are multiplied by theirs; V rows come from sxa_v;
- every byte is read back against the expected bytes, and every other tensor against ks_stk4;
- every organ block outside V must hold ≤ 4 values;
- **re-encoding check:** every organ value outside V must equal its block's IQ2_KS level at its code times the row multiplier, within two BF16 roundings (2^-7 + 2^-14 relative). That is IQ2_KS with a new row d' = d × multiplier, whose fp16 rounding adds at most 2^-11. In the smoke test the worst value read 2^-8 at multiplier 1 and 0.0066 at 1.01;
- the export check: the file, read as it is, must keep ≥ 0.8 of the training's held-out top-1 gain.

**CPU smoke test before the push (passed, 2026-12-13):**
- the codes arm loads 100 latents, and at step 0 every code is ik's;
- non-V rows equal ks_stk4, and V rows equal sxa_v;
- one step on 128 tokens gives nonzero gradients to all 100 latents and all 314 scale tensors;
- at ik's codes and multipliers of 1, the exports of codes and m2v are the same file, with V equal to sxa_v and the rest equal to ks_stk4.

## Lines (`s3g_cell.py verdict`, paired bootstrap, stage 1's seed and draws)

Arms: sxa_v (sx3+V as measured in S3E/S3F), m2v, codes. All run with sx3's slot from S3A's IQ3_KS copy.

**Three chat panels:** **wide** (S3F's 400), **new** (Mintaka's judging panel), and **both** (the two together). The other five panels are stage 1's (gsm8k at 500) in all three readings.

Per arm and per chat panel:
- stage 1's label;
- the chat gate as a share: rate ≥ ref's − 10 points, and degenerate share ≤ ref's + 3/140 on that panel's own outputs;
- the point the label needs;
- **beside it, the error ratio:** the arm's failures over ref's failures on that chat panel, with its CI95;
- also beside it: the chat loss normalised to T, (ratio − 1) × 30 points. This is what the loss would be at exactly 70%, so the band's landing point does not move the reading. On new, a CI with the panel resampled by fine cell is reported as well.

**An arm's stage-1 label is the lowest of its three readings.** It is declared only if the new panel is valid.

**Codes on recall:** codes − m2v on the mean of nq and tqa.
- **BUYS RECALL** if the lower end > 0 **and** the difference exceeds the data-order spread |m2v2 − m2v| on recall;
- **COSTS RECALL** if the upper end < 0 and the difference is below minus that spread;
- **NOT SHOWN** otherwise.
- Item resampling does not include training noise; the spread is how that noise enters.
- Beside it: codes − m2v on held-out top-1 and KL, with m2v2 − m2v as their spread; all panels; m2v − sxa_v; codes − sxa_v.

**VOID if:**
- the grid does not match;
- an export does not read back, or its re-encoding check or its export check fails;
- a pin differs;
- a panel is not COMPLETE;
- a CONFIG or MIX line does not confirm model, slot and copy.

The new panel's own failure (band or trivial control on B) voids only the new and both readings. sxa_v's reading on the new panel arrives before the GPU phase: it cannot stop or change the chain.

## Desk forecast (rule 5): what the new panel will most likely say

S3F's numbers give a forecast. sxa_v's five other panels sum to −16.37 against ref. At a fixed error ratio r, a chat panel where ref passes 70% loses (r − 1) × 30 points:

- **r = 1.43** (sxa_v on S3F's new items; 1.50 on the old 40): chat −12.9, overall −4.88, and the chat gate fails (57% against 60%). The CI reaches below −5, so the reading is **UNDECIDED, gate failing**.
- With the codes at their desk top (+0.83 overall): −4.05, still not inside.
- **The label holds on new only if r ≤ 1.20.**

**The registered expectation is "WITHIN BUDGET on wide, not on new."** The run is still worth launching, because each outcome changes a decision:
- the user made this reading a condition for stage 1's label;
- the error ratio on factual QA in two languages has never been measured;
- if r on new stays near 1.4-1.5, the chat gap is real at the original difficulty, and closing it becomes the stage's next work before flash.

The GPU phase is not justified by the label. It is justified by the codes' recall line, with the order spread.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| No valid new panel (band missed on A or on B) | Stage 1's label stays undeclared. A second source is proposed with this rule unchanged. |
| sxa_v or codes WITHIN BUDGET on all three panels, chat gate passing | Stage 1's label is declared on mini for that arm inside the speed line. The next step is flash's recipe. |
| WITHIN BUDGET on wide but not on new (expected) | The label is not declared. The error ratio on new decides the next work: ≥ 1.3 means the chat gap is real, and a lever aimed at it (not at recall) comes before flash. |
| codes BUYS RECALL | The codes enter the recipe at 0 ms. Flash's code training (about 122 h of the desk's 210) goes into the stage's plan. |
| codes NOT SHOWN | Undecided at 1.5 M positions, not closed. It is closed only if the point is ≤ 0 (the desk page's refutation). |
| codes COSTS, or CODES DO NOT PAY AT THE PICK | Codes close as a recall lever on the organs. The recall levers left are the IQ3_K copy (desk). |

## Predictions

| Line | Prediction |
| --- | --- |
| Some LC beats m2v at the pick | 70% |
| The pick's LC | 3e-3 40%, 1e-2 35%, 1e-3 25% |
| Planted control PASS, given the pick | 60% |
| Codes changed by the training | 0.5-5% of organ weights |
| ref on A, all cells | 45-60% |
| The tuning reaches the band on A | 16 cells 50%; fine cells, if needed, 25% more |
| ref on B inside the band, given A | 75% |
| Recall spread, m2v2 vs m2v | 0.5-2.0 points |
| codes on recall vs m2v | BUYS 20%, NOT SHOWN 70%, COSTS 10%; point +0.5 to +1.5 |
| Error ratio on new (sxa_v) | 1.25-1.6 |
| sxa_v WITHIN BUDGET: wide / new / both | 60% / 15% / 30% |
| codes WITHIN BUDGET on all three | 10% |

## Thesis line (rule 4)

The codes cost 0 ms and 0 GB on flash. Their price is training: about 122 h on flash's RTX 3060 (code-training desk page). If codes BUY RECALL on mini at 1.5 M positions, past the order spread, flash's codes at 16.8 M are the same method at the token count the desk counted.

A label declared on all three panels inside the line would be the first quality result on mini that holds at the original difficulty. Stage 1's label then moves to flash. If no arm holds on the new panel, the speed line keeps its margin, but quality on mini is not shown, and the error ratio says how far it is.

**The charter's "the panel is fixed and registered before the first conversion"** is bent here for the third time: 40 → 400 items → plus a tuned panel, each time after arm results were seen. Two things limit the damage:
- the stage-1 label is the lowest of the three readings, so a new panel can only lower it;
- the tuning sees the reference alone.

The proposal at the end of the stage: register one chat panel per family before its first conversion, at a fixed reference rate.

## Literature (rule 2, read in the source)

**Mintaka**, Sen, Aji and Saffari, COLING 2022.
- Workers wrote questions per topic. The "generic" questions are "simpler fact lookups" (§3).
- Professional translators made the translations, because MTurk translations "had poor results" (§4.4).
- Questions come from U.S. workers, "so the questions may have a U.S. bias" (§3).
- Answers are linked to Wikidata, without a guarantee that every one is current (§4.2).
- Closed-book T5-XL fine-tuned reads 38% hits@1 in English and 32% in Italian with translation (Tables 5, 6). By type: generic 0.41, count 0.09, intersection 0.44 (Table 9).
- **Failure modes for us:**
  - a stale or ambiguous gold answer counts against the reference and the arms alike, so it enters the paired difference as noise, not bias, but it shrinks ref's rate;
  - U.S.-centred entities make the Italian half a translation test of U.S. facts, unlike the original 40;
  - count questions are near the floor and will drop out at tuning.

**STE and code training:** Bengio et al. 2013; EfficientQAT, 2407.11062 (Tables 4, 5, 7); PV-Tuning, 2405.14852 (Table 1, §2, §3.2); ParetoQ, 2502.02631. These were read in the code-training desk page (`S3_CODE_TRAINING_DESK_20261129.md`). What this cell uses from them:
- PV-Tuning's end-to-end STE row: codes add 14% (STE) to 48% (PV + STE) of what continuous parameters gained;
- their failure mode of STE instability on heavily quantized models;
- ParetoQ's 30 B-token saturation at 2 bits: at 1.5 M positions, codes can only move between neighbouring levels.

**Miller**, 2411.00640, §5: at least 1,000 questions. That is the judging panel's cap.

## What this takes from the design (rule 1)

| Element of the desk page | Here | Why |
| --- | --- | --- |
| M1 block by block (Block-AP), then M2 | Codes and scales together, end to end, one run | The desk's first failure mode: every block-wise organ training of stage 2 lost to IQ2_KS post hoc, and block loss did not see the gap. End-to-end STE is PV-Tuning's measured row, and it reuses e2e_rowx's loop. |
| LSQ on the scales during M1 | Row multipliers train, block scales do not | IQ2_KS's block scales are integers −16..15. Training them would leave the grid or need requantizing. Row scales are exact in IQ2_KS (the re-encoding check). |
| The experts' codes | Not trained | The desk puts most of what codes can reach in the organs; a difference here belongs to the organs. |
| m2v | Added | Without it, a gain could come from retraining the scales with V in place, not from the codes. |
| V's row multipliers | Trained | e2e_rowx trains every row; V stored on flash takes a row scale at no ms. |
| 16.8 M positions | 1.5 M | e2e_rowx's count on mini. Flash's count is the thesis line's question. |
| Two data orders for codes | One for codes, two for m2v | The spread is measured on the control. It costs 4.2 h of GPU and the recall panels only. |

## Cost and order

The chain (`python -I benchmarks/stage3/s3g_cell.py chain`) runs in three phases:

1. **CPU, now:** ref on all of A (7,145 items, about 6-9 h), the tuning, ref on B (≤ 1,000 items, about 1 h), then sxa_v on the new panel (about 1 h).
2. **GPU, when the sparse session frees it:** the pick (four runs to 150 k, about 2 h), the planted control (about 1 h), codes (about 5 h), m2v and m2v2 (4.2 h each), then the exports and their checks. **About 17 h of GPU.**
3. **CPU:** m2v's and codes' panels (stage 1's, S3F's widened and the new one, about 9 h each), plus m2v2's recall panels (about 1 h).

In total about 17 h of GPU and 28-31 h of CPU. Bookings are kept by the chain, with the GPU taken only when no other row holds it.

## Reviewer's objections and answers (rule 6)

A fresh sub-agent read the thesis, the desk page, this protocol and the code, 2026-12-13. Eleven objections:

| # | Objection | Answer |
| --- | --- | --- |
| 1 (blocking) | codes − m2v on recall cannot resolve +0.5 to +1.5: the 1.9-point data-order noise is not in an item bootstrap, and NOT SHOWN was read as "closed". | m2v2 added. BUYS and COSTS must also pass the measured spread. NOT SHOWN now reads undecided, and it closes only at ≤ 0. Held-out top-1 and KL beside, with m2v2 − m2v as their spread. |
| 2 (blocking, rule 5) | The new panel's outcome is predictable from S3F (r = 1.43 → −4.88, gate failing), and the predictions contradicted it. | Desk forecast registered above, with the predictions changed to match. The run stays: the user made this reading a condition, and r on factual QA decides the next work. The GPU is justified by the recall line alone. |
| 3 | The label depends on where in the band ref lands (r = 1.43 gives 9.7-16.1 points across it). | The chat loss normalised to T is reported beside every new-panel label. |
| 4 | Single-label keywords miss right answers ("Stati Uniti" vs "Stati Uniti d'America", "1,500"). | Wikidata aliases and digit-grouping forms are now in the item rule, fixed before any run. A hand check of ref's failures is not added: it would be a reading of single items, and the tuning must not see items. |
| 5 | Number words (one, uno, sei) pass trivially, and an n/2 control dominated by entities cannot see it. | Those words are dropped. The trivial control runs within each answer type. |
| 6 | The plant is not discriminating: a full gap off, at the largest LC, constant lr, scales frozen, neighbour always c + 1. | It now runs at the picked LC with the cosine and the scales training, 0.05 of a gap past the midpoint, with the neighbour's side drawn at random, for 300 k positions. |
| 7 | The pick has no baseline and no "none". | m2v at 150 k is the baseline. If no LC beats it, codes does not train. The held-out reading at 150 k is kept in every long run. |
| 8 | The fallback to fine cells reselects on noise. | Fine cells need ≥ 100 items in A. The B check is stated as a reproduction check, not a difficulty-match check. |
| 9 | The panel is defined by ref's strongest topics, and an item bootstrap understates that. | A CI with the new panel resampled by fine cell is reported. Arms are not run on B's unchosen cells: that would cost CPU for a reading that judges nothing. |
| 10 | Charter conflict: the panel changes for the third time after arm results. | Stated in the thesis line, with the proposal for the end of the stage. sxa_v's new reading cannot stop the chain. |
| 11 | Degenerate share ignores the new panel; ≤ 4 values does not imply IQ2_KS; "not trained on" cannot be verified. | Degenerate share is computed per chat panel; the re-encoding check is added; the wording is now "not known to be in its training data". |
