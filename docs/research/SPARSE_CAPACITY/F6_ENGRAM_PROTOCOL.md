# F6: the bank against an Engram-style table at D256 (protocol)

2026-12-23. Phase 6 of the [plan](PLAN.md), before its protocol (direction of 2026-12-22). It serves prediction (d)
of the [finish line](F6_ARRIVO.md): the bank does better than an Engram-style table at equal parameters. The question
is D-0 widened: the capacity of the bank against a simpler memory, with the same parameters and the same tokens.

**Line on the thesis.** It is a comparison test at D256: 105.6 M total parameters, 11 M active, 240 M code tokens,
V = 2,048. It does not give the answer at the scale of the thesis, nor on English text with a larger vocabulary. It
says whether at the first rung, at equal parameters, the bank brings more than a table that takes all the sparse
capacity. Budget: ~14 h of GPU.

## 1. Literature read

- **Cheng et al. 2026, Engram** (arXiv 2601.07372, read §2, §3, §4.1, §6.2, §7, and the code `engram_demo_v1.py` of
  github.com/deepseek-ai/Engram). From the paper are taken:
  - the tokenizer compression, with NFKC, lowercase and whitespace (§2.2);
  - the n-grams of order 2 and 3, K = 8 heads per order, the multiplicative-XOR hash and the prime-sized tables (§2.2,
    §4.1);
  - the keys and the values projected from the concatenated embeddings (eq. 2-3);
  - the gate σ(RMSNorm(h)ᵀ RMSNorm(k) / √d) (eq. 4), with the signed square root of the official code;
  - the per-channel causal convolution, kernel 4, dilation 3, initialized at zero (eq. 5), and the sum to the residual
    before the block (§2.3);
  - the modules early in the network: in the 12-layer ablation the best single one is layer 2, and the reference
    configuration uses 2 and 6 (§6.2);
  - Adam on the tables with lr x 5 and without weight decay (§4.1).
- **Comparisons in the paper:** PKM, PEER, UltraMem and Memory Layers are cited only in §7, without experiments. The
  only comparison is with OverEncoding (§3.2), at 3 G parameters and 100 G tokens. No experiment below 1 G parameters.
- **DeepSeek-V4.1-Flash** (arXiv 2609.19969, §2.1): 552 G backbone parameters and 196 G of Engram. The report has
  neither Engram ablations nor comparisons with key memories. I read the configuration of the modules only from a
  summary and it is not used here.
- **"Let the Gate Decide"** (arXiv 2610.35985, §1-§3): DeepSeek's tables are in FP8 (§1); the gate has the signed
  square root (eq. 3), as in the code.
- **Known failure modes:**
  - hash collisions and polysemy (§2.3);
  - less gate precision in the early layers (§2.2);
  - the ablation puts the multiple branches among the three parts that weigh the most (§6.2), and here they are
    missing (§7);
  - the paper does not separate reasoning from knowledge.

**The user's question** ("do the paper or the report already have the comparison with product-key memories at our
scale?"): no. The comparison at D256 does not exist.

## 2. The arms

All with the chosen hybrid core ([F6_SCAN_KERNEL](F6_SCAN_KERNEL.md)), the f6 recipe, lr 3e-3 (pilots of F6_CORES),
seed 0, the same data, the same order and 240 M tokens (29,296 steps of 16 x 512).

| Arm | What | Total parameters | Active | Step (dry, D256) |
|---|---|---|---|---|
| **bank** | the e2k run of the F6_CORES hybrid (block lever), already done. Ternary experts, 2 bits per weight | 105,600,480 | 11.23 M | 2.03 s (fused scan) |
| **table** (`hybrid_engram`) | the 8 banks replaced by the dense ternary MLP of the active width (1,024 = 128 experts x 8), plus two Engram-style modules at blocks 1 and 4; rows read in FP8 | 105,585,376 | 11.44 M | 0.40 s |
| **empty table** (`hybrid_empty`) | the same module with one row per head: no information on the n-grams, same active parameters | 11,445,984 | 11.44 M | ~0.40 s |

- **The table:** 16 heads per module (2 orders x 8), 91,948 rows per head (nearest primes, half below and half above),
  32 values per row.
  - That is 94.1 M parameters against the 100.7 M of the bank; the difference goes into the projections.
  - The rows are read in FP8 e4m3 with one scale per row and the straight-through gradient: the format of DeepSeek's
    tables.
  - In memory they take ~94 MB against the ~25 MB of the bank: **equal parameters, not equal bytes.**
- **The empty table** has the same projections, the same gate and the same convolution. It separates the contribution
  of the memory from that of the 0.53 M extra active parameters of the module.
- **The code** is in `sc6_engram.py`; selftest 15/15, with the planted controls of §5.
- **The compression** brings the 2,048 tokens to 1,846 canonical ids (−10%; in the paper −23% on 128 k tokens).
- **Collisions,** measured on the first 60 M tokens:
  - 531 thousand distinct 2-grams and 5.4 M distinct 3-grams, against 92 thousand rows per head;
  - weighting by frequency, 86% of the 2-gram occurrences and 51% of the 3-gram ones fall in a row where their n-gram
    is the most frequent. This is one head: the 8 heads use different hashes.
- **The scan.** The new arms use the fused scan, which has never trained a model. The checks of §4 (rule 1) pair it
  with the lever of the bank arm. The dry of the same run with the fused scan starts the same as that of F6_CORES:
  loss at step 0 7.781209 against 7.781207.
- **Stages 1 and 2 of the D-R readings** (table only): constant lr 3e-4, with the tables at 3e-4 x the multiplier.

## 3. Chain (`sc6_engram_chain.py`) and costs

| Step | What | Estimated hours |
|---|---|---|
| 0 | selftest of `sc6_engram` (planted controls included) and of `sc6_verdict` | 0.1 |
| 1 | check of the fused scan: the first 4,000 steps of the bank run with the fused scan; fused/lever parity on the final checkpoint of the bank | 2.5 |
| 2 | pilot of the table multiplier, 1 and 5, 1,000 steps each | 0.3 |
| 3 | table: dry and text run, fused/lever parity on its final checkpoint, stage 1 and stage 2 of the D-R readings as in F6_CORES | 3.7 + 1.2 + 1.5 |
| 4 | empty table: dry and text run, with the same multiplier | 3.6 |
| 5 | `sc6_verdict --engram` | - |

**Conduct:**
- a crash with neither STOP nor REFUSED is retried (twice with `--resume`);
- a loss spike in the table run redoes it once with the other multiplier (tag `_fb`, which stages 1 and 2 pick up by
  themselves);
- **if the check of step 1 fails, the chain stops** and the choice goes back to the user;
- **no extra D-R probe:** the empty table does only the text.

## 4. Rules (`sc6_verdict.py --engram-check`, `--engram-pilot`, `--engram`; selftest 35/35)

1. **Pairing of the fused scan:**
   - (a) the BPB of the curves is within 0.010 of the bank run at step 2,000 and within 0.004 at step 4,000;
   - (b) on the paired training losses of steps 2,000-4,000 (one every 50), the mean of the differences and the
     drift (second half minus first) are within 0.010;
   - (c) on the final checkpoints of the bank and of the table, the fused scan and the lever give BPB within 5e-4 and
     gradients with cosine ≥ 0.999.
   - (a) and (b) stop the chain; without (c) the verdict is NOT DECIDED.
2. **Pilot:** the multiplier with the lowest mean loss over steps 900-999 wins.
3. **R1, text (primary):** d = BPB(table) − BPB(bank).
   - BANK if d ≥ δ = 0.010 (3 times the seed-to-seed spread, 0.003), TABLE if d ≤ −δ, otherwise TIE.
   - **Temperature:** estimated on half A of the val and read on half B. If in the direction of d the gap falls below
     δ/2, it is TIE.
   - **Top-1:** if it goes in the opposite direction by more than 0.005, it is TIE.
4. **R2, memory (decides only if R1 is TIE):** K2048 and K16384, bank minus table, count with at least 0.05 and 4
   standard errors (binomial, n = 2,048 and 4,096). If the two go in opposite directions, it is TIE.
5. **Does the table work?** It is compared with the empty table.
   - It is INERT if it gains less than 0.006 BPB (two seed-to-seed spreads) and raises neither K2048 nor K16384 by at
     least 0.05 and 4 SE.
6. **Verdict on (d), with the scope "D256, code, V = 2,048, pure table":**
   - NOT DECIDED with the inert table or without parity (c);
   - otherwise SHOWN (bank), AGAINST (table) or TIE;
   - if R1 and R2 go in opposite directions, R1 decides and the conflict is reported.
   - Every verdict reports the bits per parameter of the two arms.
7. **Readings, not gates:**
   - top-1, K256, the explicit probe of phase 4;
   - the table read in ternary and with the output at zero: how much the trained model uses the table, and how much it
     loses at 2 bits;
   - the gate of the table (mean and share above 0.5), the training hours;
   - stage 2: explicit aff and EX (with the labels of `dr_core`), EX bank minus table with the standard error.

## 5. Trivial and planted controls

- **BPB:** the temperature estimated on half A and read on half B (R1).
- **K:** the never-seen names, which must stay at ~0.
- **EX:** the exclusion with parity of `sc_dr3_named`.
- **The module, planted controls (selftest).** On a stream where the token depends on the two previous ones,
  embedding plus module plus head learns the rule (1.000); embedding plus head, i.e. a bigram, stops at 0.205. With
  three previous tokens: 1.000 against 0.155.
- **In the trainer:** the dry refuses if the read rows of the table do not move; at the first step it is checked that
  the table group runs at lr x multiplier (also after a resume); `lr_mult` is printed in the CONFIG.
- **The equal parts:** at step 0 the fused scan gives the same loss as the lever; table and empty table have the same
  initialization of the MLP (generator 30000 + seed).

## 6. Predictions and what changes

- **Gain over the empty table:** table 0.005-0.02 BPB. Probability that it is inert: ~1 in 3.
- **R1:** BANK or TIE; I cannot predict it better. **R2:** BANK on K2048, weak as a prediction.
- **Every asymmetry favors the table:** more bits per parameter and no quantizer on the activations of the
  module. A SHOWN holds; a TIE or an AGAINST is not enough to remove the bank.

| Outcome | Action |
|---|---|
| **SHOWN** | (d) enters the finish line with the scope "D256, code, V = 2,048, pure table"; in phase 6 no table arm |
| **TIE or AGAINST** | before the phase 6 protocol, the same cell at equal bytes: table of ~25 MB in FP8 (~25 M parameters), ~8 h |
| **NOT DECIDED** | (d) is measured in phase 6 with a table arm, at the cost of §4 of the finish line |

## 7. What it removes from the Engram design

| Element | Here | Why |
|---|---|---|
| Multiple branches (mHC, M = 4) with one gate per branch | a single gate | The core has no hyper-connections, neither here nor at the scale of the thesis. The paper puts them among the three parts that weigh the most: the table may come out weaker than real Engram. The verdict says "pure Engram-style table" |
| Muon for the backbone | AdamW for everything, the f6 recipe | It is the recipe of the bank arm: changing it would remove the pairing |
| Memory at ~20-25% of the sparse parameters, the rest MoE (the U of §3.1) | table at 100% against bank at 100% | (d) is "at equal parameters". The bank plus table mix is another question and is not tested here |
| Order 4 (V4.1-Flash) | orders 2 and 3 | As in the paper; I did not read the V4.1 configuration in the text |
| Rows per head 2.26-7.24 M (27 G and 40 G) | 92 thousand | The size is fixed by the e2k budget; the collisions are measured (§2) |
| Prefetch from the host | tables on the GPU | The cell compares the quality, not the host path |
| Equal bytes | equal parameters, as asked | The table in FP8 takes ~3.8 times the bank. If it loses at equal parameters it would also lose at equal bytes; if it ties or wins, the equal-bytes cell is the action (§6) |
| Gate without square root (eq. 4 of the paper) | with the signed square root | As the official code and "Let the Gate Decide" eq. 3 |
| Initialization of the tables (not written) | N(0, 1/32) | The code leaves that of `nn.Embedding`, N(0, 1), too large for D256 |
| One seed per arm | one seed | Seed-to-seed spread 0.003 (F6_CORES): δ = 0.010 covers it 3 times |
| Base lr re-piloted for the dense MLP | no: 3e-3 | In F6_CORES 3e-3 won for all three cores; the lr is common to the arms |
| The bank arm with the fused scan | no: the F6_CORES run with the lever | Redoing it would cost ~17 h; rule 1 pairs the two paths |
| D-R for the empty table | no | The plan: no extra arms for D-R |

## 8. Reviewer (fresh sub-agent, 2026-12-23)

| # | Objection | Answer |
|---|---|---|
| 1, blocking | fp table against ternary bank: the precision can decide R1 (dense against dense-fp in F2: 0.0135 > δ). TIE or AGAINST led to "revising the bank" | Accepted: rows in FP8 (the format of the released tables), reading in ternary. TIE or AGAINST lead only to the equal-bytes cell; the bits per parameter are in every verdict (§4.6, §6) |
| 2, major | The 4,000-step check with tolerance 0.010 = δ covers 14% of the run | Accepted: 0.004 at step 4,000, paired losses 2,000-4,000, fused/lever parity on the two final checkpoints, without which they give NOT DECIDED (rule 1) |
| 3, major | The control without memory differs from the table by the 0.53 M active parameters of the module, not only by the table | Accepted: the control is the same module with one row per head; reading with the output at zero |
| 4, major | Outcome and action inconsistent between the two pages; "a fifth of the cost" is the GPU, not the CPU; the scope of (d) | Accepted: a single outcome-action table, the same in the finish line; scope "D256, code, V = 2,048"; the cost argument removed |
| 5, minor | The claim is wider than the test: table at 100% with one gate | Accepted: "pure Engram-style table that takes all the sparse capacity" |
| 6, minor | K16384 votes only TABLE; the two K in disagreement; inert only on K2048; the mechanism "the table does not see the name" is wrong | Accepted: disagreement = TIE and reported; inert on both K; the mechanism removed |
| 7, minor | Sign of the temperature; half A or B; no guard on the top-1 | Accepted: sign in the direction of d, A estimates and B reads, top-1 guard at 0.005 |
| 8, minor | `lr_mult` neither printed nor checked; the `_fb` fallback in stages 1 and 2; planted control only on the 2-grams and outside the trainer | Accepted: print and check, 3-gram control, dry that refuses if the table does not move. The `_fb` fallback was already handled by `sc_aff_calib2` |
| 9, minor | A 1,000-step pilot pushes the large multiplier; 3e-3 at the edge of the grid | No change: 5 is the value of the paper and the lr is common |
| 10, minor | EX bank minus table mixes several differences | It stays a reading |
