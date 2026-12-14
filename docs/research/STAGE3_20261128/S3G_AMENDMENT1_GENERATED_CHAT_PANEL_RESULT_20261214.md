# Stage 3, S3G amendment 1: the generated chat panel. RESULT: SOURCE CANNOT REACH THE BAND

Date: 2026-12-14. Protocol: `S3G_AMENDMENT1_GENERATED_CHAT_PANEL_PROTOCOL_20261214.md` (`35bbd52`). Numbers:
`benchmarks/stage3/results/s3g_chatw_calibration.json`, run record `s3g_chat_run.json` (`ref/chatwA`).

**Stage 1's label stays NOT DECLARED.** As registered, this was the last attempt at the panel. S3G goes on with the wide panel and the codes;
half B never ran and sx3+V does not run on chatw.

## What ran

- The chain was relaunched on `35bbd52` at 13:08 (PID 7276). Both selftests passed (29/29, 11/11).
- ref ran once on half A: 1,909 items, COMPLETE in 2,565 s (1.34 s per item).
- Calibrate ran once. The outcome follows.

## The tuning

ref on all of A: **41.3%**. The predicted panel rate rises with the knob, slowly:

| q | 0 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| predicted rate | 51.2 | 51.9 | 53.0 | 54.5 | 56.1 | 57.3 | **58.6** |
| SE of A | 1.09 | 1.11 | 1.15 | 1.20 | 1.24 | 1.29 | 1.34 |

- Above q = 0.60 no category can fill its quota: science runs short.
- The window at q = 0.60 is 70 ± 2.95, so [67.0, 73.0]. The best prediction, 58.6, is 8.4 points short of it and 3.9 short of the band itself.
- The registered outcome is **SOURCE CANNOT REACH THE BAND**.

Per category on A (all q):

| | capitals | science | arithmetic | culture | history | words | geography |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IT | 44.9 | 26.4 | 58.5 | 5.1 | 32.4 | 92.0 | 39.2 |
| EN | 57.6 | 58.1 | 43.9 | 18.4 | 43.3 | 96.0 | 72.1 |

**The knob moves:** from the lower to the upper 40% of percentiles, ref's rate rises in:
- capitals of subdivisions, 15 to 54;
- battles, 18 to 52;
- operas, 7 to 38;
- moons, 36 to 64.

It does not move enough where the panel needs it:
- **culture stays at 5-18%:** films are 0/60 in Italian and 2/60 in English across all percentiles;
- **Italian items read 4-33 points under English ones** in six of seven categories (arithmetic is the exception).

A film at its template's 60th percentile has 12 sitelinks, and one at the 90th has 27 (books 12 and 29, paintings 10 and 19). This is the risk the protocol named ("a film at its template's 60th
percentile is still obscure"), and the prediction gave it two chances in five.

## Two defects of the generator, and whether they decide

Reading A's failures (after the outcome) found two defects of this panel's items, separate from difficulty:

- **The language rule on English sums.** "What is 24 plus 95?" gets "24 plus 95 equals 119." The keyword is right, but the sentence holds none
  of the language rule's English stop words, so 15 of 15 English sums fail. Stage 1's hand-written arithmetic prompts did not draw such bare
  answers.
- **Number words above 20.** "Five times eight is forty." The number forms (S3G's) carry words only for 0-20.

The Italian products that ref reads as a division ("2 per 3 fa 0,666") are ref's own errors and stay.

**Upper bound, computed after the verdict.** It waives the language rule on every item and accepts English number words up to 199, which is
more than fixing both defects would give. ref on A then reads 43.9%, and the best prediction at q = 0.60 is **64.2%**. That is still under the
window's lower edge, 66.9. **The outcome does not depend on the defects.**

## What the result says

Wikidata's popularity (sitelinks within a template) cannot bring a panel in stage 1's form to 70% for this reference. The source's head is too
thin in culture and in Italian:
- the most popular 40% of films, paintings and books are still facts ref does not hold;
- Italian labels of foreign works and places lower the Italian items further.

To reach 70%, the knowledge part would need head facts like stage 1's (the capital of Portugal, the Gioconda). Those are exactly the items the
panels already hold or that the wide-panel exclusion removes.

## Consequence (decided before the run)

- **Stage 1's label:** NOT DECLARED for sx3+V and for sx3+V+codes, as registered for this outcome.
- **S3G continues unchanged:** the wide panel (S3F's chat 400 and gsm8k 500) and the organ codes on recall, on the GPU when it is free.
- **Mintaka and chatw stay on record as VOID.** No third panel is proposed: the protocol declared this one the last.

The upper bound reads 64.2% against a window of [66.9, 73.1]. Fixing the generator alone would not turn this outcome.
