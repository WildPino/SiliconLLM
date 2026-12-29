# Phase 6: the finish line

2026-12-23. Phase 6 of the [plan](PLAN.md): the model to show. This page fixes what one wants to be able to say at the
end and how it is measured. The protocol of phase 6 comes after and is sized on this page.

**Approved on 2026-12-23,** with a budget of 4 weeks and four additions:
1. **Reading at equal hours.** The bankless arm saves the checkpoint at equal tokens, for (c), then continues up to the
   hours of the small bank. The suite runs on both checkpoints. It is a reading, without a threshold. The cost is in §4.
2. **Profile of the bank step, before the protocol.** At D384 with e2k and e16k, on an idle PC, the step is split into
   routing, sparse compute forward and backward, host and AdamW on the CPU. If a lever can reduce the step a lot, it is
   written and measured before the protocol, like the fused scan.
3. **The size is chosen by the protocol,** after the Pythia check: which tasks are above chance at those tokens.
4. **Before a post** saying that nobody has compared Engram with a product-key memory, the 2026 works published after
   Engram are searched and the outcome goes into [LITERATURE](LITERATURE.md).

## 1. The claim: four predictions to measure

A model with a small core and a bank of micro-experts in RAM, trained on this PC:

| | Prediction | Measurement | Rule (to be registered in the protocol) |
|---|---|---|---|
| **a** | The speed on the CPU does not change with the size of the bank | C engine, 1 and 6 threads, two bank sizes on the same core; in addition the share of the bank in the time of one token, which phase 5 did not measure | tok/s large bank / small ≥ 0.9, with the large bank at least 8 times the small one. Trivial control: the small one against itself (G-T of phase 5) |
| **b** | Knowledge rises with the bank | TriviaQA and NQ-open closed-book (exact match) and the K phone books, small bank against large, same core and tokens | large − small ≥ 4 standard errors. A task counts only if the small bank is above the floor (most common answer) by 4 SE |
| **c** | Reasoning does not fall below a model without a bank with the same active parameters and tokens | The suite: HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, LAMBADA, SciQ, OBQA. Reading alongside: the same bankless arm at equal hours | Non-inferiority: mean(bank) − mean(no bank) ≥ −margin, with the margin calibrated on the spread between two seeds. A task counts only if the model without a bank is above chance by 4 SE: a task at chance would pass by itself |
| **d** | The bank does better than an Engram-style table at equal parameters | [F6_ENGRAM](F6_ENGRAM_PROTOCOL.md) at D256, code, V = 2,048 | The rules of F6_ENGRAM, with its outcome-action table (§6): SHOWN, (d) with that scope and no table arm in phase 6; TIE or AGAINST, first the equal-bytes cell; NOT DECIDED, a table arm in phase 6 |

- **Outcome of (d), 2026-12-27: AGAINST** at D256, code, V = 2,048, at equal parameters ([F6_ENGRAM_RESULT](F6_ENGRAM_RESULT.md))
  and at equal bytes ([F6_ENGRAM_EM1_RESULT](F6_ENGRAM_EM1_RESULT.md)): the table ties the bank on text and holds more
  in the K phone books. The mixed cell gave BETTER THAN THE TABLE ONLY ([F6_MIXED_RESULT](F6_MIXED_RESULT.md)):
  **phase 6 with the bank alone** (decision of 2026-12-29).
- **EX and the seen-output share** are read in both bank arms of phase 6. They are a reading, not a gate. Before
  the run the protocol writes the prediction: the large bank, which recalls more, may induce less than the small one.
- **MMLU and GSM8K** are readings: at these sizes they are at chance.
- **Next to each task:** the BPB and the top-1 on our held-out text, the chance level and a trivial control. For
  multiple choice, the answer with the highest likelihood without the question; for the questions, the most common
  answer.
- **What it does not say:**
  - the suite mixes knowledge and reasoning, and at this scale it does not separate them: (c) says "not worse", not
    "reasons better";
  - no chat and no instruction tuning (plan §2).

## 2. What it is measured with

- **lm-evaluation-harness** (EleutherAI), with a wrapper of our model: a subclass of `lm_eval.api.model.LM`
  with `loglikelihood`, `loglikelihood_rolling` and `generate_until`. The tasks have their names in the library
  (`hellaswag`, `arc_easy`, `arc_challenge`, `piqa`, `winogrande`, `lambada_openai`, `sciq`, `openbookqa`, `triviaqa`,
  `nq_open`, `mmlu`, `gsm8k`). The wrapper is written and tested on the phase 4 checkpoints before the protocol.
- **Against whom:**
  - **Pythia** (Biderman et al. 2023; 70M, 160M, 410M) at the checkpoint closest to our tokens. The checkpoints are at
    steps 1, 2, 4 … 512 and then every 1,000, with 2,097,152 tokens per step, so 0.54 G at step 256, 1.07 G at 512,
    2.1 G at 1,000.
    - Evaluation only, on Kaggle or on the CPU, without the 3060.
    - The BPB is compared (it is in bytes); the top-1 is not, because the tokenizer is different.
    - Pythia has seen the Pile, which also contains code.
    - **Before the protocol:** the suite on Pythia at the right checkpoint says which tasks are above chance with
      those tokens. If no task of (b) or of (c) is, the prediction cannot be measured at that size and this must be
      said before.
  - **For (c), our bankless control,** same active parameters and tokens; then, as a reading, the same arm
    at the equal hours of the small bank (addition 1). The cost is in the table (§4).
  - **For (d), the Engram-style table** (F6_ENGRAM).
  - **For the speed,** the public model with the same quality on the suite (chosen after the evaluation), with
    llama.cpp on this 3600X at the same context, at 1 and 6 threads.

## 3. Data

- **The rule of the plan (§3):** public text written by people, with a license; no text generated by LLMs.
- **Candidate:** The Common Pile v0.1 (Kandpal et al. 2025, arXiv 2506.05209): 8 TB of public-domain or openly licensed
  text, from 30 sources, with a filtered mix (that of Comma v0.1).
  - To be read in the text before the protocol: the licenses admitted, how it treats LLM-generated text, how much
    Italian there is. The pages read so far contain none of the three things.
- **English.** Italian is a bonus if it costs little (Wikipedia IT, CC BY-SA). The true cost is the tokenizer: it is
  trained here, and today's vocabulary (2,048) is made for code.
  - The protocol fixes the vocabulary: a larger one costs head and time on the CPU, a smaller one costs BPB per token.

## 4. Size: what fits in 4 weeks

Hybrid with the fused scan, step of 16 x 512 tokens, bank on the host from D384 up
(`results/sparse_capacity/f6_cores_time_kernel.json`, `f6_cores_time_sizes.json`, `f6_cores_time_dense.json`).
Four weeks of the PC on day and night; the protocol measures everything again on an idle PC and after the profile
(addition 2).

**The arms:**
- small bank s0 and s1;
- large bank;
- bankless: at equal tokens for (c), then up to the hours of the small bank (addition 1), so it costs as much as one
  small-bank arm.

One set costs 3 steps of the small bank plus one of the large.

| Core | Small bank (total parameters), step | Large bank, step | Bankless, step | Tokens per arm in 4 weeks | Bankless at equal hours |
|---|---|---|---|---|---|
| D256 L8 | e2k (106 M), 1.86 s | not measured with the fused scan | 0.38 s | 3.55 G (without large bank) | 17.3 G |
| D384 L10 | e2k (200 M), 4.82 s | e16k (1.52 G), 11.04 s | 0.76 s | 0.78 G | 4.96 G |
| D512 L12 | e2k (325 M), 9.28 s | e16k (2.44 G), 22.15 s | 1.32 s | 0.40 G | 2.78 G |
| D768 L16 | e1k (366 M), 23.98 s | e8k (2.48 G), 45.15 s | 2.95 s | 0.17 G | 1.38 G |

- **Against Pythia:**
  - 0.78 G sits between the checkpoints of steps 256 (0.54 G) and 512 (1.07 G); 0.40 G between 128 (0.27 G) and 256;
  - at equal hours, 4.96 G sits between steps 2,000 (4.19 G) and 3,000 (6.29 G).
  - The Pythia check is done at those checkpoints (addition 3).
- **The cost is the bank.** At D512 the step with the small bank is 7 times the one without a bank: sparse compute plus
  bank on the host. Already in [F4](F4_BEYOND_VRAM_RESULT.md) §2 the sparse compute paid a good part of the distance
  from m1. The profile of addition 2 says where the time goes.
- **D768 with the large bank now fits at micro-batch 16:** with the loop scan it did not fit even at 1
  ([F6_BOZZA](F6_BOZZA.md) §2). The private RAM of the host, however, reaches 62 GB, at the limit: D768 e8k must be
  measured again on an idle PC before choosing it. D384 e16k sits at 39 GB.
- **The table arm for (d)** is needed only if F6_ENGRAM does not decide. Its step is close to the bankless one: trained
  at equal tokens with the other arms, it lowers the tokens per arm by about 3%.
