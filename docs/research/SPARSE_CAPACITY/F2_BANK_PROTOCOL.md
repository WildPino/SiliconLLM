# F2: the bank on E, the protocol

2026-11-18. Phase 2 of the [plan](PLAN.md), questions **D-0** and **D-R**, GPU only. Code in `benchmarks/sparse_capacity/`
(`sc2_model.py`, `sc2_probes.py`, `sc2_train.py`). The verdict is computed by `sc2_verdict.py` with the rules of §6,
written here before the runs.

**The questions.**
- **D-0:** at a fixed core, fixed expert compute and fixed tokens, does a larger bank of experts lower the BPB?
- **D-R:** does the bank raise only knowledge, or reasoning too?

**Line on the thesis.** It is a small test, not at the scale of the thesis:
- **the thesis of D-M and D-R:** banks beyond VRAM, of billions of parameters;
- **here:** a 4.6 M core, a bank up to 403 M (64 times the dense MLP), 60 M tokens per run.

A D-0 PASS says that on this architecture the bank does work, and it justifies phases 3 and 4. A D-R ALIVE would be the
first signal, not a proof: phases 3 and 4 measure it again at larger banks. A D-R PIATTA (flat) is the prediction (§7),
and at this scale it means "not shown": the question stays open, and K and R remain as readings in phases 3 and 4.

## 1. What is trained

| Arm | MLP of each layer | Total | Active | Seed | Role |
|---|---|---|---|---|---|
| m1 | bank of 128 h8 experts, all active (E = k) | 11.2 M | 11.2 M | 0, 1 | gate baseline |
| m4 | 512 h8 experts, top-128 | 30.8 M | 12.0 M | 0, 1 | gate |
| m16 | 2,048 h8 experts, top-128 | 109.5 M | 15.1 M | 0, 1 | gate |
| m64 | 8,192 h8 experts, top-128 | 424.1 M | 27.8 M | 0, 1 | gate |
| dense | gated dReLU, hidden 1,024 (the rung-1 MLP before the upcycle) | 10.9 M | 10.9 M | 0 | reading |
| dense-fp | like dense, without quantization | 10.9 M | 10.9 M | 0 | reading on precision (§3) |

- **Core:** the rung-1 shape, unchanged: D256, N96, H8, L8, SWA at layer 5, dt_rank 16, x_proj at rank 26. The
  count of the dense arm matches the rung-1 `stage_D` (10,916,576).
- **Gate baseline, m1:** it has the quantization, the weighted gating and the router of the bank, but no extra capacity.
  - So the difference m1 → m64 is only the size of the bank (with its router).
  - The dense arm quantizes the hidden over 1,024 values instead of 8: as a baseline it would not be fair (reviewer,
    objection 2).
- **Compute:** the active hidden per token is 1,024 in all arms. The router grows with E and is 1/24 of the parameters
  of the bank. The "active" figures of the table count it: 2.1 M per layer at m64.
- **Router:** softmax over all E in fp32, renormalized top-k, the rung-1 balancing loss (weight 0.01).
- **Down of the bank:** initialized at the dense scale (±1/32). The factor k of the renormalized weights sits on the
  gating weights, not on the down, and the A2 scale absorbs it (reviewer, objection 3).
- **Data:** the rung-1 `m0` package:
  - Python code from The Stack, permissive licenses, decontaminated against P62;
  - 2.3 G tokens, BPE V = 2,048 trained here;
  - files `ts_m0.u16`, `meta_m0.json`, `bpe2048_ts.bin`, `p62_m0.u16`, on E: or in the rung-1 Kaggle dataset.
  - 512-token windows drawn at random from the training part. 10% of the sequences are the probes of §4.
- **Recipe, the same for all:**
  - AdamW (0.9, 0.95), weight decay 0.1, lr 3e-3 with 200 warmup steps and cosine down to 10%, clip 1.0;
  - 8,192 tokens per step, 7,324 steps, 60 M tokens;
  - bf16 in the core; micro-batch 16, except m64 at 4 with accumulation 4 (at 8 it does not fit in 12 GB).
- **Compute of the bank:**
  - gate and up in a single dense product over all units, then the k chosen experts are kept;
  - the elementwise operations only on the selection;
  - the down as a dense product of the selection mapped back to (N, E·h).
  - The math is the "active only" one: an expert that is not chosen has exactly zero gradient (selftest). The cost in
    FLOPs is E/k times the active one, but only on the GPU (§8).

## 2. Granularity: h8, not h1

The choice is made with the data of 1b ([`F1B_CROSSOVER_RESULT.md`](F1B_CROSSOVER_RESULT.md)), of the audit and of the
literature.
- **Cost in the method.** At the r of the regime, in streaming, h1 costs per bank parameter:
  - from 1.9 to 2.7 times h8 with per-row Adagrad (S2 h1 1.26 and 1.85 against S2d h8 0.67 and 0.68 ns, at r = 8 and 16,
    same density);
  - from 1.2 to 1.8 times with Adam.
  - On the CPU the ratio rises to 3-4 times. At equal bank and equal tokens the r per expert does not depend on h, so the
    ratio holds for the whole bank step.
  - The cause is the activations: each (expert, token) pair moves D values for h parameters.
- **Router.** With the same full-scan router, at m64 h1 would want E = 65,536: 16.8 M multiplications per token and
  per layer, 21 times the active experts (h8: 2.1 M, 2.7 times).
  - For h1 the product keys of PEER (arXiv 2407.04153) are needed, a new mechanism that the plan postpones (H5).
- **Engine.** Below h32 the engine has no path ([`F0_QUANT_AUDIT.md`](F0_QUANT_AUDIT.md) §3).
  - At h1 the down has one scale per weight: about 4.5 bytes per weight instead of 0.5.
  - At h8 the scales of the down cost 0.5 bytes per weight.
- **What is lost.** PEER (Tab. 1) beats dense and MoE at equal FLOPs with one-neuron experts. Krajewski (arXiv
  2402.07871) finds returns of fine granularity that converge to a constant, with the cost of routing already dominating
  at G = 16.
  - Here h8 is G = 128 relative to the dense MLP.
  - The quality of h1 at equal parameters is not measured.
- **What would refute the choice:** a D-0 FAIL at h8.
  - The only positive evidence so far is at h128 top-8 (Probe-4, rung-1). Before closing the program, the FAIL brings an
    h128 top-8 arm at the size of m64 (E = 512, one seed, about 25 h).
  - The report says that h1 with product keys has not been tried.

## 3. Precision, from the phase 0 audit

- **Bank and MLP:** ternary weights with a per-row scale (absmean) and engine activations (`act_quant=engine`, F0 §4):
  - integers in [-63, 63], one absmax scale per group, round half to even;
  - groups: x per token over D, the same for all the experts of the token (A1); the weighted hidden per (token, expert)
    over h (A2); for the dense MLP the hidden per token over 1,024 (A3);
  - integer product first, scales after, in fp32 (W1). The products run in full fp32 with TF32 off, so the sum
    of integers is exact. On the 3060 it costs as much as TF32.
- **Router and core:** the router reads x unquantized, as in `engine.c:289`. The core stays in floating point (bf16).
- **From the first step:** all arms start from scratch already ternary, like BitNet b1.58 (arXiv 2402.17764). No
  alpha ramp, so the W2 check of the export is not needed: alpha is always 1.
- **Selftest:** the dense layer and the bank match a numpy replica of `quant_i8` and of the integer product (for the
  bank, a per-token loop over the chosen experts), within 4e-7 relative.
- **Readings on precision:**
  - dense-fp against dense: how much ternary weights plus 63-level activations cost. The audit asked for it before
    choosing the precision, and no source read measures it;
  - dense against m1: how much the grain of the A2 scale weighs relative to A3.

## 4. The probes: knowledge and reasoning

From the tasks of Mixture of Parrots (arXiv 2410.19034 v2, §4.1): the phone book (memorization) and the shortest path on
random directed graphs (reasoning). They are written as Python lines and mixed into the code: 4% of the sequences for K
and 6% for R.

- **K, the phone book.**
  - Three fixed phone books of 256, 2,048 and 16,384 entries, with the same share of tokens each. The exposures per
    entry are about 222, 28 and 3.5, so at least one phone book falls in the range that discriminates.
  - Line: `tel["kqzvw"] = 48213907`, with 5-letter names and 8-digit numbers, all unique.
  - Score: the 8 correct digits given the prefix, on training entries (memorization is the task). The entries
    evaluated are 256, 2,048 and 4,096 (a fixed sample of the third phone book).
  - **Primary K** = mean of the three accuracies.
- **R, the shortest path.**
  - New graphs at each use, with 6 or 9 vertices and edge probability 2.8/n.
  - The question has a unique shortest path, of length L ∈ {1, 2, 3, 4}. Text: `g = {0: [3, 5], ...}`, then
    `assert path(g, 4, 7) == [4, 2, 7]`.
  - Test: 500 instances per cell (n, L), excluded from training by construction.
  - Score: the exact path, i.e. every token as argmax given the prefix (equivalent to greedy decoding).
  - **Primary R** = the cells n9 L3 and n9 L4 (1,000 items): the only ones that a local rule does not solve almost always
    (reviewer, objection 6). The other cells are reported.
  - **Never-trained cell,** n12 L5 (500 items): a learned procedure extends to it, memorized fragments do not. It is a
    reading, not a gate.
- **Context in evaluation:** as in training. The window is filled with lines of the same probe (for K, of all three
  phone books), without padding: the scorer refuses a context shorter than the window (selftest).
- **Known failure modes** (Parrots):
  - the link between memorization and reasoning is called "suggestive";
  - it is tested only with top-2 routing;
  - the synthetic tasks are trained alone, not mixed.
  - Here the mix is our choice (§8).
  - The core is small, so R can stay at the level of local rules: this is why there is the "R not measurable"
    condition (§6).

## 5. Metrics and trivial controls

- **BPB:** on the first 2 M tokens of the held-out part of the corpus, each byte counted once; next to it the top-1
  accuracy is always reported. P62 is a reading, if the file is there.
- **Trivial control of the BPB, the temperature:** a scalar temperature chosen on the first half of val, BPB on the
  second. If the D-0 gain survives only at T = 1, the BPB does not decide alone.
- **K:**
  - acts as a **planted positive**: with the bank it must rise (Parrots, Fig. 4a). If it does not rise, the bank does
    not memorize and the D-R reading is not valid;
  - 2,048 never-seen names serve only as a check of the scorer (guessing 8 digits has probability 1e-8), not as a
    control.
- **Controls of R,** on the primary cells (n9 L3 and L4, from the 500 test items per cell):
  - the same questions with the edge list of another instance (swapped graph), scored on the true path;
  - three rules without a model:
    - first edge in the list: 0.14 and 0.08;
    - random walk without returns: 0.35 and 0.27;
    - the strongest local rule, which goes to t if it is adjacent, otherwise to a neighbor adjacent to t: 0.61 and 0.52.
- **Bank used:** on 262k val tokens, per layer, the effective number of experts (exponential of the entropy of the
  load) divided by E.

## 6. Outcomes and what they decide

- **σ_BPB:** the deviation between the two seeds, pooled over the four gate arms, never below 0.005 (the
  R1 calibration).
- **σ_K and σ_R:** the deviation between seeds, never below the standard error of the paired difference on the same
  items, nor below the binomial one of one arm.

| Outcome | Condition | Decision (PLAN §5) |
|---|---|---|
| VOID | a run missing, from different commits, not pushed or with modifications; non-finite values; in a layer of m4, m16 or m64 the effective experts are fewer than 25% of E; the K scorer check above 1% | fix and repeat |
| **D-0 PASS** | the mean BPB goes down from m1 to m64 (no step rises by more than 1σ), the gain m1 → m64 is ≥ 4σ, and stays ≥ 4σ after the temperature | go ahead |
| STOPPED FOR FUTILITY | after m1 s0 and m64 s0, BPB(m64) > BPB(m1) − 0.005 (§10) | the result is written; the decision of D-0 FAIL applies |
| D-0 FAIL | otherwise | before closing, an h128 top-8 arm at m64 (§2); then the report |
| **D-R ALIVE** | K rises (m64 − m1 > 2σ_K), R is measurable, and R(m64) − R(m1) ≥ 2σ_R | phases 3 and 4 measure it again at larger banks |
| D-R PIATTA | K rises, R measurable, the difference stays below 2σ_R | "not shown" at this scale (core 4.6 M, 60 M tokens): the question on reasoning is not closed. The program goes on with the method (phase 3), and K and R remain readings in phases 3 and 4 |
| R NOT MEASURABLE | neither m1 nor m64 beats the strongest control of R by 0.05, or m1 is ≥ 0.95 | phase 3 can start for the method; before phase 4 a new R probe is needed |
| D-R NOT READABLE | K does not rise | the bank does not memorize: look first at D-0 and the routing |

**Readings that are not gates:**
- next to the D-0 gain, the active parameters of each arm, router included (from 11.2 M at m1 to 27.8 M at m64): the
  verdict prints them in the table and in the D-0 line;
- top-1 and P62;
- the BPB curve every 1,000 steps;
- K per phone book, R per cell with the controls, the n12 L5 cell;
- the two readings on precision (§3);
- the effective experts;
- the hours per arm, which enter the pace gate of phase 3.

## 7. Prediction (registered)

- **D-0 PASS:** from m1 to m64 the bank lowers the code BPB by 0.03-0.08, beyond 6σ. Hints: Probe-4, where E32
  beats the dense at 22.5 M, and the MoE literature at equal active parameters.
- **K:** rises a lot with the bank, especially on the 2,048-entry phone book.
- **D-R PIATTA:** R does not move beyond 2σ, as in Parrots (§4.3: "increasing the number of experts does not
  consistently improve"). Reasoning follows the active parameters, fixed here apart from the router.
- **Declared risk:** R can stay at the level of the local rule (0.57 on the primary cells). Then the outcome is
  NOT MEASURABLE.
- **Precision:** dense-fp below dense by 0.02-0.05 BPB; dense and m1 within 0.02.
- **The prediction is against the purpose of D-R (rule 5).** The decision that changes is written in the plan: with D-R
  PIATTA the program goes on with the method, and D-R stays open as "not shown at this scale". K and R remain readings
  in phases 3 and 4, where the bank is larger.

## 8. What it removes from the design

| Element | Here | Why, and in which direction it can be wrong |
|---|---|---|
| E2048 × h128 of the plan (256 times the MLP) | up to m64 (64 times), at h8 | with Adam the 256-times bank does not fit in 12 GB. The D-0 gain is a lower bound of the one at 256. h128 enters only after a FAIL (§2) |
| The dense as baseline, as in the plan | baseline m1; the dense is a reading with one seed | the dense has a coarser quantization (§1): as a baseline it would inflate the gain |
| Fixed active parameters | the expert compute is fixed; the router grows with E (16.8 M at m64) | a PASS measures bank plus router, not the bank alone. There is no frozen-router arm: the router is a cost of the bank, but its part of the gain is not separated |
| h1 and product keys (PEER) | not tried | §2. It can make the bank lose quality |
| Active-only compute, streaming | dense compute on GPU with selection | same math and same gradients (selftest), cost E/k times in FLOPs. The true pace is that of the method, in phase 3 |
| Low-cost router | full scan over E | at m64 it costs 2.7 times the active experts in FLOPs; in phase 4 it must be changed |
| Curriculum of the rung-1 (C → D → E → F, upcycle, recall, KD) | everything from scratch, already ternary | one variable only, the bank. The rung-1 is another recipe, and the numbers do not compare |
| Flat lr of the rung-1 | cosine down to 10% | the final point has less seed noise. The same for all arms |
| "Monotone" of the plan | no step rises by more than 1σ | with two seeds a flat step can rise by noise. The total gain stays at 4σ |
| Same micro-batch | m64 at 4, the others at 16 | the balancing loss of m64 sees 2,048 tokens instead of 8,192: a noisier coefficient, not a distortion, at weight 0.01. Equalizing it would cost about 47 h |
| Parrots tasks alone | mixed into the code at 10% | knowledge and reasoning must grow in the same training as the bank. It takes tokens away from the code equally in all arms |
| Parrots graphs (25-55 vertices, mean length 3.5) | 6 and 9 vertices, L ≤ 4, primary n9 L3-L4 | the core is small and the attention window is 128 tokens. The n12 L5 cell reads the extension |
| Per-row Adagrad, bf16 (faster in the method, 1b) | Adam fp32 | the quality gates (b) and (c) are needed; phase 2 does not mix them with D-0 |
| "Chinchilla" tokens for the core (~220 M) | 60 M | budget (§10). Each m64 expert still sees 0.94 M tokens, above the threshold of the plan (10⁵) |
| Engine format below h32 | does not exist | phase 5 writes it (F0 §3); here only the math of the 63 levels counts |

## 9. Independent reviewer

A reviewer without the conversation read the plan, the thesis, this protocol and the code, before the runs, and
raised 13 objections.

| # | Objection | Answer |
|---|---|---|
| 1 | The verdict discarded the dense runs (glob `f2_[!d]*`): always VOID | Fixed: all `f2_*` folders except the dry ones; each run must be RUN, pushed, clean, at 7,324 steps |
| 2 | The bank quantizes the hidden over 8 values, the dense over 1,024: the gain mixes precision and capacity | Fixed: gate baseline m1 (same bank, no extra capacity). The dense becomes a reading |
| 3 | The down of the bank, initialized ×128, learns 128 times slower with AdamW | Fixed: down at the dense scale, factor k on the gating weights; identical forward at the start (selftest) |
| 4 | The router (16.8 M at m64) is extra compute and parameters | Declared in §8 and in the scope of D-0: bank plus router. m1 has the same weighted gating; a frozen-router arm is missing |
| 5 | A FAIL at h8 top-128 would close the program on a shape never tried | Fixed: the FAIL brings an h128 top-8 arm before the report (§2, §6) |
| 6 | R is almost entirely a one-step lookup; the control used was weak | Fixed: primary n9 L3-L4, "local rule" and random walk controls, never-trained n12 L5 cell |
| 7 | The scorer filled the window with token 0, never seen in training | Fixed: a context of probe lines, and the scorer refuses padding |
| 8 | "Expert used" with a single token never triggers | Fixed: effective experts (entropy of the load), VOID below 25% |
| 9 | σ_R binomial of one arm, not paired; σ_K without a floor | Fixed: paired error on the same items, binomial floor for K too |
| 10 | The control on never-seen names cannot fail | Accepted: it is a check of the scorer; the true control is K as a planted positive |
| 11 | The K context in evaluation differs from training | Fixed with 7 |
| 12 | The balancing loss depends on the micro-batch | Declared in §8 (noise, not distortion; equalizing it costs about 47 h) |
| 13 | Hours were reset on resume; "monotone" loosened; duration missing | Cumulative hours in the checkpoint; 1σ declared in §8; duration in §10 |

## 10. Execution

- **Where:** on the 3060, one run at a time. The runs do not ask for an idle machine: the pace is a reading.
- **Before:** phase 1a (E: connected) according to the plan, because the `m0` package is there or on Kaggle.
- **Command:** `python benchmarks/sparse_capacity/sc2_train.py --run --arm <braccio> --seed <s> --data-dir <pacchetto m0>`.
  - The runner refuses if the apparatus has uncommitted modifications, if HEAD is not pushed, if the GPU is not the
    3060 or if the selftest fails (15 checks). It prints and saves the CONFIG.
  - It stops on a non-finite value.
  - It saves every 30 minutes; after a crash one restarts with `--resume`.
- **Order:** m1 s0, m64 s0, m4 s0, m16 s0, then the same with s1, and last dense and dense-fp.
- **Futility rule** (added with the go-ahead, before the runs): after m1 s0 and m64 s0, if
  BPB(m64 s0) > BPB(m1 s0) − 0.005, one stops and writes the result without launching the rest. Otherwise one continues
  to the end.
  - It is applied by `sc2_verdict.py --futility`, called by the chain (`sc2_chain.py`). If it continues, it prints no
    number.
  - It is the only intermediate reading. The curves are logged but not interpreted.
  - The threshold is the floor of σ (R1). The prediction (§7) is a gain of 0.03-0.08, so the rule should not
    trigger.
  - If it triggers: D-0 is not shown, with one seed and two arms. The result follows the D-0 FAIL row of §6 (h128 top-8
    before closing) and nothing starts without the go-ahead.
- **Duration:** from the dry runs (12 steps, real shapes, on the 3060).

  | Arm | dense | dense-fp | m1 | m4 | m16 | m64 |
  |---|---|---|---|---|---|---|
  | tokens/s | 2,555 | 2,593 | 2,340 | 1,741 | 1,323 | 660 |
  | hours per run (60 M tokens) | 6.5 | 6.4 | 7.1 | 9.6 | 12.6 | 25.3 |

  In all about 122 h of 3060 plus the evaluations: about five and a half days.
- **Verdict:** `python benchmarks/sparse_capacity/sc2_verdict.py`.
- **Artifacts:** `results/sparse_capacity/f2_<braccio>_s<seed>/` (`config.json`, `train.jsonl`, `result.json`) are
  committed. The final weights stay out of git, with path and SHA-256 in the log.
