# F6_PYTHIA: what the suite can measure at the tokens of phase 6 (result)

2026-12-30. Protocol: [F6_PYTHIA](F6_PYTHIA.md), reading of §4 as amended in §5a, review in §7. Four Kaggle kernels
at `8b417af`, from 03:20 to about 09:50. Files: `results/sparse_capacity/pythia/` (16 JSON and the logs). Reading:
`sc6_pythia_read.py` → `results/sparse_capacity/f6_pythia_read.json`.

**Outcome:**
- **(b)** is not measurable at either size: TriviaQA and NQ-open are under their floors at every point, also at the
  small bank's total parameters.
- **(c)** at equal tokens: LAMBADA at D384 and no task at D512. The misses at D512 are warmup-sensitive.
- **MMLU and GSM8K** are at chance, as predicted.

**Line on the thesis.** Nothing here brings it closer. It says what phase 6 can measure before it spends 4 weeks.

## 1. What ran

| Kernel | Revisions | Hours | Bound (§5a) |
|---|---|---|---|
| 70m | 0, 256, 512, 1,000, 2,000, 3,000 | 3.17 | ~4.5 |
| 160m | the same six | 6.55 | ~8 |
| 410m a | 0, 256 | 3.93 | ~4 |
| 410m b | 512, 1,000 | 5.56 | ~6 |

- **Hours:** 19.2 h, 23.8 h with the 4.6 h of the first launch, against the bound of ~27 h.
- **No failures:** no out of memory, no batch halved, no time guard.
- **The files:** all 16 are written, and their parameters match the grid. Step0's generation ran on 500 docs.
- **One estimate missed:** the 410m's loglikelihood took 0.50-0.58 h per revision, against "under 0.5 h".

## 2. The reading, as registered

| Reading | D384: point | measurable | D512: point | measurable |
|---|---|---|---|---|
| (b), active parameters | 70m step1000 | none | 160m step512 | none |
| (b), small bank's total | 410m step1000 | none | 410m step512 (one-sided) | none |
| (c), bankless at equal tokens | 70m step1000 | LAMBADA | 160m step512 | none |
| (c), bankless at equal hours | 70m step2000 | ARC-E, LAMBADA | 160m step1000 | LAMBADA |

The score at each nearest point of (c), with the margin in SE over the reference and, after the semicolon, in paired SE
over the question-less control. **M** marks measurable, P prior only:

| Task | Reference | 70m step1000 | 160m step512 | 70m step2000 | 160m step1000 |
|---|---|---|---|---|---|
| HellaSwag | 0.257 (position) | 0.259 (+0.4; +3.5) | 0.255 (−0.6; +2.3) | 0.267 (+2.3; +4.7) | 0.265 (+1.7; +3.5) |
| ARC-E | 0.266 (position) | 0.301 (+3.6; +3.3) | 0.290 (+2.5; +1.4) | 0.315 (+5.1; +4.1) **M** | 0.285 (+2.0; +0.4) |
| ARC-C | 0.265 (position) | 0.211 (−4.6; −3.2) | 0.234 (−2.6; −0.7) | 0.222 (−3.6; −3.1) | 0.213 (−4.3; −3.9) |
| PIQA | 0.505 (position) | 0.540 (+3.0; +0.9) | 0.523 (+1.5; −0.4) | 0.581 (+6.6; +3.3) P | 0.550 (+3.8; +1.5) |
| WinoGrande | 0.504 (position) | 0.507 (+0.2) | 0.493 (−0.8) | 0.499 (−0.4) | 0.511 (+0.5) |
| LAMBADA | 0.014 (passage word) | 0.050 (+12.0) **M** | 0.000 | 0.137 (+25.8) **M** | 0.065 (+14.9) **M** |
| SciQ | 1.000 (position, §3) | 0.423 (−36.9; +9.9) | 0.267 (−52.4; +1.8) | 0.479 (−33.0; +14.0) | 0.421 (−37.1; +11.2) |
| OBQA | 0.276 (position) | 0.246 (−1.6; −3.1) | 0.272 (−0.2; +0.6) | 0.262 (−0.7; −3.3) | 0.248 (−1.4; −2.5) |
| MMLU | 0.269 (position) | 0.230 (−10.9; +2.1) | 0.230 (−11.0; +1.3) | 0.229 (−11.2; −0.8) | 0.230 (−10.9; −2.8) |
| GSM8K | 0.030 (constant answer) | 0.000 | 0.000 | 0.000 | 0.002 (−26.9) |

- **(b):**
  - Over all 16 files, TriviaQA reaches 0.0009 at most against a floor of 0.0026 (the best constant answer), and
    NQ-open 0.0008 against 0.0055.
  - The 410m at step1000 scores 0.0000 and 0.0008.
- **The prediction holds:**
  - MMLU stays at 0.229-0.268 against its best letter, 0.269;
  - GSM8K stays at 0.0015 at most against the best constant answer ("5"), 0.030.
- **PIQA** is 5.8-6.9 SE above its reference at steps 2,000-3,000 of the 70m and the 160m, but only 0.7-3.3 paired SE
  above its question-less control, so it is prior only.
- **Never measurable:** ARC-C, which from step 1,000 on sits 3.5-4.6 SE under its reference in every model,
  WinoGrande and OBQA. HellaSwag is measurable only at 160m step3000.
- **In warmup the step decides, not the model:**
  - at step 512, LAMBADA is 0.000 in all three models;
  - at step 1,000 it is 0.050, 0.065 and 0.038 for the 70m, 160m and 410m, and SciQ is 0.423, 0.421 and 0.411.

## 3. A defect found after the scores

- **The defect:** SciQ's constant-position floor is 1.0, because lm_eval's `sciq.yaml` puts the gold last in every
  doc (`doc_to_target: 3`). Under §5a SciQ cannot pass.
- **Why the floor is wrong for SciQ:** lm_eval scores each choice as its own continuation of the same context, so a
  model cannot use the position. MMLU is the exception, because its choices are the letters A-D.
- **The second reading:** the reader writes it beside the registered one, under `after_scores`. It differs in one
  thing: SciQ is read against chance and its question-less control.
  - It adds SciQ at D384 at equal tokens: 11.1 SE above chance and 9.9 paired SE above the control.
  - It adds SciQ at both cores at equal hours.
  - D512 at equal tokens stays empty: SciQ is 1.2 SE above chance there.
- **What stays:** the verdict is the registered reading. On the other text-choice tasks the position floor is within
  2.6 points of chance (OBQA) and is kept, which is the strict side.
- **Selftest:** it passes 24/24.

## 4. What it changes (§4, "What changes")

- **(b):**
  - no task is above its floor at either size or bound, nor at any revision of the grid (up to 6.29 G tokens for the
    70m and the 160m);
  - the protocol therefore states before the run that (b) rests on the K phone books alone, at D384 and at D512.
- **(c) at D512:**
  - no task is measurable at equal tokens, so F6_ARRIVO §2 requires the protocol to state this before the run;
  - its two misses against D384, LAMBADA and ARC-E, carry the warmup-sensitive flag. Pythia's step 512 is 512
    updates, within its 1,430 steps of warmup, while phase 6 makes ~151,000 at D512 (1.24 G at 8,192 per step).
- **(c) at D384:** LAMBADA as registered, and SciQ in the reading of §3.
- **MMLU and GSM8K** stay readings (F6_ARRIVO §1).

## 5. Recommendation

**The protocol of phase 6 does not choose the size on this reading.**
- **Why:**
  - Between D384 and D512 this reading differs only in tasks that carry the warmup flag, and §5a says that flag alone
    does not justify lowering the size.
  - At equal steps the three models score nearly the same, so the gap is Pythia's update count in warmup. Phase 6
    does not share that count.
- **What the protocol registers at either size:**
  - (b) rests on the K phone books alone;
  - (c) keeps F6_ARRIVO's own rule, that our bankless arm must be 4 SE above chance;
  - beside that rule, the tasks the stand-in expects: LAMBADA and SciQ at D384, none at D512.
- **What would refute it:** our bankless arm at D512, read with the wrapper of F6_ARRIVO §2, clearing no task of (c)
  at its checkpoint at equal tokens (1.24 G). That would mean the misses are not warmup, and the size question
  reopens toward D384. If the bankless arm runs first, this answer comes before the bank arms spend their hours.
