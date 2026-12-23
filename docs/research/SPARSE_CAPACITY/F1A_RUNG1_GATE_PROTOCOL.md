# F1a: gate 1 of the rung-1, the protocol

2026-11-18. Phase 1a of the [plan](PLAN.md), question **D-0**, CPU only. Runner `benchmarks/sparse_capacity/sc1a.py`,
verdict `sc1a_verdict.py` with the rules of §3, written here before reading P62.

**Question.** On the P62 code-val text, does the rung-1 with the bank beat its dense version?

**Line on the thesis.** It is a hint on D-0, not the answer (PLAN §5): the three points come from the same curriculum, at
different tokens. The clean answer is phase 2.

## 1. What is compared

The end-of-stage checkpoints of the main run of the rung-1 (`D:/_ktmp/mainrun_final/stages_main_V2048_r26_CE/`):

| Stage | Step | What it is | lr |
|---|---|---|---|
| D | 137,328 | dense, ternary MLP (full QAT) | 1.5e-3 constant |
| E | 173,949 | D plus the upcycle to E32 × h128 top-8 and the recall slot, sequences of 2,048 | 1.5e-3 constant |
| F | 183,104 | E with lr × 0.1 for the last 5% | 3e-4 |

- **Primary comparison: E against D.** They are the only two at the same lr. F is a reading: the lr decay at the end of
  the run lowers the BPB by itself, and D did not have it.
- **Already seen, and declared:** the checkpoints contain the end-of-stage BPB on the internal val (200k tokens). E is
  at 0.9177, D at 0.9037 (E worse by 0.014) and F at 0.8085. P62 has never been read on D and E.

## 2. Measurements and controls

- **P62:** the whole file (549,473 tokens, 1,500,000 bytes), windows of 512 as in the trainer, each byte once. The
  byte count must come out exact. Next to it, the top-1 accuracy.
- **Planted control:** the runner recomputes the internal val and must find the registered number again within 0.002.
  Test done before the push: D 0.90371, E 0.91770 and F 0.80851, all equal to the registered ones.
- **Trivial control, the temperature:** T chosen on the first half of the P62 windows, BPB on the second at T = 1 and at T.
- **σ** = 0.005 (R1 calibration); with a single seed there is nothing else.

## 3. Outcomes (registered)

| Outcome | Condition | Decision |
|---|---|---|
| VOID | the internal val does not come back within 0.002, or the P62 bytes do not add up | the runner is fixed |
| **RED FLAG** | P62(E) − P62(D) > +2σ (+0.010) | before phase 2, a page with a recommendation to the user (PLAN, phase 1a) |
| TIE | within ±2σ | phase 2 starts |
| GREEN | P62(E) − P62(D) < −2σ | phase 2 starts |

**Prediction.** RED FLAG, with E above D by 0.01-0.02 as on the internal val, and F below D by about 0.08 because of
the lr decay. It is the prediction against the purpose (rule 5): it changes only when phase 2 starts, not whether it
starts. The most likely cause is the cost of the upcycle, and phase 2 starts from scratch without upcycle.

## 4. What it removes from the design

| Element | Here | Why |
|---|---|---|
| A dense with the same tokens as E | does not exist: the `dense_paired` arm was never trained | phase 2 does it (m1 against m64) |
| Same lr for F and D | no | F stays a reading |
| A single variable between D and E | upcycle, recall, sequences of 2,048 and 36,621 more steps | it is a hint, not a gate on D-0 |
| fp16 on T4 (training) | fp32 on CPU | the planted control reproduces the val to the fifth decimal |
| Seeds | one | σ comes from R1 |

## 5. Execution

`python benchmarks/sparse_capacity/sc1a.py --run`, then `python benchmarks/sparse_capacity/sc1a_verdict.py <cartella>`.
- **Resources:** CPU only, 4 threads, about 50 minutes. The GPU stays with S2N.
- **Refusals:** the runner does not start if the protocol and the code are not committed and pushed.
- **Artifacts:** `results/sparse_capacity/f1a_<data>/` (`config.json`, `stages.jsonl`), with the SHA-256 of P62 and of the
  three checkpoints.
