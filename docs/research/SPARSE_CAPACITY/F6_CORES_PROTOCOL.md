# F6: the choice of the core (hybrid, attention only, Mamba-2-like), the protocol

2026-12-17. Phase 6 of the [plan](PLAN.md), with the D-R readings per core. With the go-ahead of 2026-12-17, after
[DR2_RESULT](DR2_RESULT.md): comparison on text, then D-R per core with a "from definition" arm beside the "from
examples" one. The scan lever is in [F6_SCAN_LEVER](F6_SCAN_LEVER.md).

Code:
- `benchmarks/sparse_capacity/sc6_cores.py`: the cores, the f6 recipe and the lever, selftest 14/14;
- `sc4_train.py --core --lr [--pilot]`: pilots and runs on text with the f6 recipe;
- `sc_aff_calib2.py --arm f6_<nucleo>`: stage 1 (the v2 recipe);
- `sc_dr3_def.py` (selftest 15/15 with the BPE) and `sc_dr3_named.py` (selftest PASS): the phone books and stage 2;
- `sc6_verdict.py` (selftest 20/20), `sc6_chain.py`, `sc6_time.py`.

**Status: REGISTERED** on 2026-12-17, after two rounds of the reviewer (§8): `REGISTERED = True` in `sc6_cores.py` and
`sc_dr3_named.py`, `REGISTERED_F6C = True` in `sc_aff_calib2.py`.

**Why.** The mechanism test remained INCOMPLETE ([ATTN_MECH_EM1_RESULT](ATTN_MECH_EM1_RESULT.md)). The v2 calibration
showed that the phase 4 hybrid executes written aff (0.929 after stage 2 of DR2). DR2 closed D-R at D256 for maps from
examples. Two questions remain for phase 6:
- which core carries the text better, or equally and faster;
- whether a core, never a phone book, can hold a procedure with its name and apply it.

**Line on the thesis.** It is a choice cell; it does not bring the 100B closer. It changes two things in phase 6:
- the hours: at D512 the three arms of the draft cost ~535 h with the hybrid (with the lever where it pays), ~319 with
  attn and ~327 with m2h;
- what is measured as D-R.

A core that holds and applies procedures by name would make the bank's question on procedures measurable at phase 6.

**A defect found by the reviewer** (objection 2, verified): in phases 2-5 AdamW also put weight decay on `A_log`, `D`
and the SSM biases. The reference `mamba_ssm` excludes them: `A_log._no_weight_decay = True`,
`D._no_weight_decay = True`, and the biases with `name.endswith("bias")`. In the phase 4 e2k s0 checkpoint:
- `A_log` averages 0.06-0.12 per layer, against 3.60 at the start;
- `Dskip` is 0.02-0.11, against 1.

The spectrum of the time constants is flattened, with A about −1 on all states. The f6 recipe uses the reference
grouping for all cores. For this reason **the hybrid is redone** and the phase 4 run is not reused.

**Literature** (rule 2, read in the text where not stated otherwise):
- **Waleffe et al. 2024** (arXiv 2406.07887).
  - Pure SSMs "lag behind Transformer models on tasks which require strong copying or in-context learning".
  - Among hybrids the loss is lowest with "roughly 8% of the layers" of attention, and a hybrid "do[es] not need
    position embeddings".
  - Mamba-2 is "equal or better than Mamba models on average".
  - The failure mode that follows: a comparison on BPB alone can reward the core that copies worse. For this reason K
    and the explicit probe stay beside it (§3).
- **Dao and Gu 2024** (arXiv 2405.21060).
  - "Scalar times identity" decay per head.
  - Table 4: the parallel projections "performs slightly better", "the extra normalization layer also slightly improves
    performance".
  - The price: "slightly decreasing the expressive power".
  - The scan is `ssd_minimal_discrete` from state-spaces/mamba, checked against the recurrence (4e-16).
  - Grouping without decay from `mamba_simple.py` and `mamba2.py` of the same repository.
- **Treutlein et al. 2024**, "Connecting the Dots" (arXiv 2406.14546).
  - Named functions learned from (x, f(x)) pairs are applied without examples in the prompt.
  - But "models struggled with more complex affine functions" and the result is "high variance and sensitive to
    prompts".
- **Berglund et al. 2023**, "Taken out of context" (arXiv 2309.00667).
  - Without paraphrases, using a description by the name alone fails: "at most 6% accuracy overall". With 300
    paraphrases it reaches 17% at 175B: "paraphrasing is necessary and sufficient".
  - With two hops, 9%.
  - From this come the 16 forms and the demonstrations on other names (§4).
- **Balesni et al. 2024**, "The Two-Hop Curse" (arXiv 2411.16353; §1-§3 read, the rest from the summary).
  - Two facts learned in separate documents do not compose without chain of thought: "no-CoT accuracy remains at
    chance-level", with perfect recall of the single facts.
  - They compose "as long as one of the facts is naturally acquired during pretraining".
  - From this come the definitions in their own windows and the separate readings of recall, context and application.

## 1. The three cores

Everything else is the phase 4 model: D256 L8, e2k bank with product-key router, embedding, norms and head.

| Core | Mixer | Mixer parameters | State per token (values) | Step D256 e2k |
|---|---|---|---|---|
| hybrid | Mamba-1 (N 96) x 7 + attention with window 128 at layer 5; scan lever | 3.57 M | 409,600 | 4.94 s |
| attn | attention with window 128 and RoPE x 8, inner width 13 D/8 (416) | 3.41 M | 851,968 | 1.81 s |
| m2h | Mamba-2-like x 7 (8 heads, P 64, N 96) + the same attention | 3.40 M | 409,600 | 1.87 s |

- **m2h** has scalar decay per head, parallel projections of z, x, B, C and dt, conv 4, gated RMSNorm before out_proj
  and SSD in chunks of 64. The state per layer (8 x 64 x 96) is the same as that of Mamba-1 (512 x 96).
- **attn** is the arm that executed from scratch in the mechanism test, widened to equal parameters (reviewer,
  objection 6).
- **The lever** is bit-for-bit identical in the forward pass and equal within 1e-6 in the gradients
  ([F6_SCAN_LEVER](F6_SCAN_LEVER.md)).
- **Times:** `results/sparse_capacity/f6_cores_time*.json` (16 x 512 tokens, PC in use).

## 2. The text

- **f6 recipe,** the same for the three cores:
  - that of phase 4 e2k s0: 240 M tokens, AdamW, 200 warmup steps and cosine to 10%, clip 1, same stream
    (code, K, P, explicit) and same batches per seed;
  - in addition, the reference grouping: no decay on `A_log`, `D` and the biases.
- **lr pilots,** for each core at 1.5e-3 and 3e-3: 1,000 steps of the run's schedule. The lowest mean loss over steps
  900-999 wins, and a stopped pilot loses (reviewer, objection 6; like the big1 pilot in the mechanism test).
- **Tag:** `f6c_<nucleo>_e2k_s0`. The phase 4 results are not touched: a run with `result.json` already present is
  refused.

## 3. The text rule (written beforehand)

- **Metric:** validation BPB at the end of the run, with top-1 beside it (rule 3).
- **VOID:** a run stopped by its own rules (loss spike, dead bank, not finished). The core leaves the comparison and
  the chain goes on.
- **Margin δ = 0.010 BPB,** more than 3 times the largest seed-to-seed gap of phase 2 (0.0031).
- **The winner** is the core with the lowest BPB, if it beats each of the others by at least δ. Otherwise the cores
  within δ of the best are tied.
- **The ties widen** to a core that:
  - has top-1 higher than the best by more than 0.005;
  - or, at the estimated temperature (half B), is within δ/2 of the best: the advantage was one of calibration.
- **Among the tied, the phase 6 hours win:** the three arms of the draft at D512 (e2k s0 and s1, e16k), computed from
  the timing cells. If two cores are within 15% (objection 8), the smaller state per token wins, then the BPB.
- **Readings beside it:** K256/K2048/K16384, the phase 4 explicit probe, expert use.
- **attn conflict:** if attn is the choice or is among the tied, the verdict prints it as CONFLICT and the choice goes
  back to the user before phase 6. Two reasons:
  - it would change the definition of the track (SSM core plus bank);
  - the text is read at 512 tokens, where the cost of the KV against the state does not show.
- **Engine work:** the verdict prints a line for the chosen core.
  - hybrid: nothing on the mixers, the phase 5 engine already runs it with parity;
  - m2h: the Mamba-2-like decoding step (state per head 64 x 96, scalar decay, conv 4 on xBC, gated RMSNorm) beside
    the windowed attention, with logit parity;
  - attn: the windowed attention with RoPE in all layers and its KV cache, with parity.

## 4. D-R per core: from examples and from definition

For each valid core there are two stages:
- **stage 1:** the v2 recipe from the text checkpoint. 5,500 steps, lr 3e-4, three-part stream; cap 12 h for the
  hybrid and 6 h for the others;
- **stage 2:** 5,500 steps, lr 3e-4. In every 8 rows:
  - aff ×2;
  - uses ×1, half EX and half DEMO;
  - definitions ×1;
  - phase 4 explicit ×1;
  - replay ×3.

| Phone book | Functions | In training | Projected exposures | Questions |
|---|---|---|---|---|
| EX | 256 (the positive of DR2) | examples on the pool (half of the digits per position) | 348 uses | 4 digits never seen per name |
| DEMO | 256 | definition and examples on the pool | 305 definitions, 348 uses | 4 digits never seen |
| UNDEMO | 256 | the definition only | 305 definitions | 8 inputs, all new |
| names never seen | 1,024 | nothing | 0 | control |

- **A definition:** `f_kqzvw = lin_3_2_7_0_1_5_9_9`, in 16 forms. The forms put the name first or the rule first,
  use `def`, `lambda`, `import ... as` or an alias, and three write out the coefficients.
- **The definitions sit in their own windows.** No training window has both a definition and a use.
- **DEMO and UNDEMO** are a random split of 512 names of the 1,024-name phone book of DR2.

**Readings** (contexts from the same seeds for each core):
- **application:** the name alone on new inputs; the context never names the function asked;
- **explicit twin:** the rule written in the call, same inputs. It is the execution ceiling;
- **recall:** after `f_kqzvw = lin_`, a prefix that no other form has (objection 4), the 8 digits and the exact
  separators. The label is read in a context of definitions of other names, as in training; the control is the
  never-seen names in the same context (second round, B2). Recall in a context of uses is a reading (objection 11);
- **in context** (reading): the definition of the asked name as the last line before the question; control, the
  definition of another name;
- **chain of thought of the instrument** (reading): exact recall and correct twin. It is a function of the two,
  not a measure in itself (objection 5).

**Controls:**
- **application:** copy, the best of 64 blind rules, the never-seen names; for EX and DEMO also the exclusion with
  parity of DR2;
- **recall:** the never-seen names, in the same context of definitions.

**Labels per core**, each one if the exact score is above its control by at least 0.10 and 4 standard errors per
function:
- **INDUCES:** EX application;
- **USES DEFINITIONS** (the gate, objection 3): DEMO above its controls, and DEMO minus EX above 0 by the same
  threshold (combined standard error). They are the same examples, plus the definition;
- **APPLIES BY NAME:** UNDEMO application. It is read only if USES DEFINITIONS passes, otherwise it is NOT MEASURABLE:
  the model does not use a definition even where it is demonstrated;
- **HOLDS:** UNDEMO recall, in the context of definitions.

If the core's explicit aff at the end of stage 2 is below 0.5, the core is NO EXECUTION: its labels are printed but do
not choose the row of the table.

**Exposures of the name** (second round, M10). In DEMO the ~305 definitions put the name in more windows, and there is
no control for the frequency of the name alone. In DR2, however, the phone books with very different exposures (25-172
rows per name) all stood at 0.001-0.003 on the new digits: the frequency of the name alone did not move application.

**What they decide** (the first row that holds, for any core):

| Outcome | Design of the phase 6 D-R test (e2k against the large bank) |
|---|---|
| APPLIES BY NAME | phone books from definition, name only |
| USES DEFINITIONS | the definition is applied only for demonstrated names: DEMO phone books (definition plus examples on half of the digits, questions on the other half) |
| HOLDS | the definitions are held and not used: at D256, D-R on named procedures is a test of facts; phase 6 repeats the from-definition phone books (stage 2) on its D512 core, beside the test of the gain |
| nothing | no core holds a definition: phase 6 removes named procedures from D-R at every size and keeps the explicit and fact readings |

- **One more row:** if a core INDUCES, the from-examples phone books become measurable with that core.
- **Which cores count:** only those read with execution (explicit aff >= 0.5); the verdict names them. If no core is
  read, D-R is NOT MEASURABLE and nothing is closed (second round, B1).
- **Conflict:** if the core chosen on text does not have the label of the row that holds, or has no D-R reading, the
  verdict prints it and the choice goes back to the user.

## 5. Conduct and cost

Order (`sc6_chain.py`), with PRENOTAZIONI:

| Step | Estimated hours |
|---|---|
| pilots: 3 cores x 2 lr x 1,000 steps | ~5 |
| text dry, 30 steps per core | ~1 |
| hybrid text: 29,296 x 4.94 s, plus curves and readings | ~42 |
| attn text: 29,296 x 1.81 s, plus curves and readings | ~17 |
| m2h text: 29,296 x 1.87 s, plus curves and readings | ~17 |
| stage 1: hybrid ~8.5, attn and m2h ~3.5 each | ~15.5 |
| stage 2 with the dry runs: hybrid ~9, attn and m2h ~4 each | ~17 |
| **Total** | **~115-120 h (~5 days)** |

- **Caps:** stage 1 12 h (hybrid) and 6 h, stage 2 14 h and 8 h. A core that fails skips its readings and the chain
  goes on.
- **Disk:** ~15 GB of checkpoints on E:.

## 6. What it removes

- **The size of the draft (D512).** The comparison is at D256, which costs a third; the size is chosen afterwards, with
  the core that wins.
- **Step 2 of the draft** (calibration of the explicit probe from scratch on the chosen core): it is replaced by stage 1
  from the text checkpoint, as in DR2.
- **A second seed.** δ is calibrated on the seed-to-seed gap of phase 2, with another core and the same stream.
- **Short lr pilots:** 1,000 steps reward the higher lr and do not see late spikes. A text run stopped by a spike is
  redone once at the other lr of the pilots (tag `_fb`, second round M7).
- **Decay on the norms and on the embedding:** it stays, as in phases 2-5 and the same for the three cores (second
  round, M8). The reference grouping removes only `A_log`, `D` and the biases.
- **Pure Mamba-2 and full attention.** m2h keeps the attention of the hybrid, so only the type of SSM changes; Waleffe
  et al. find that pure SSMs copy worse.
- **Context 2,048** (objection 10). Everything is trained and read at 512 tokens, and with the window of 128 over 8
  layers attn does not see beyond ~1,000 tokens. For the thesis, the accounting of the KV against the state is already
  in the long-context note.
- **For the from-definition phone books:** no oracle, band or "deciding phone book". They are readings at one size,
  with absolute thresholds.
- **Trained chain of thought.** The written step is done by the instrument.
- **D-R at e2k only.** The gain of the large bank is measured at phase 6, with the design that §4 chooses.

## 7. Prediction and rule 5

- **Text:** m2h within δ of the hybrid, hence tied, and m2h wins on hours (~327 against ~535). attn uncertain: if it is
  tied, it is within 15% of m2h (~319 h) and the state per token decides, which is smaller for m2h.
- **D-R:**
  - HOLDS uncertain. DR2, at the same recipe (3e-4 constant), with 172 exposures gave 0.24 exact on the seen pairs at
    4 digits; here there are 8 digits and ~19 exposures per form (objection 12);
  - USES DEFINITIONS uncertain, closer to no: it is the case of Balesni with the facts in separate documents;
  - APPLIES BY NAME no;
  - INDUCES no.
- **Which decision changes** (rule 5): each row of the table in §4 gives a different design to the D-R test of phase
  6. The predicted outcomes are row 3 or row 4, which lead to two different phases 6:
  - row 3: phase 6 repeats the from-definition phone books at D512, ~10 h more of stage 2;
  - row 4: named procedures leave D-R at every size.

## 8. Reviewer

**Second round** (fresh subagent, 2026-12-17): 3 blocking and 12 minor. It confirms in the code the 16 answers of the
first round; to be registered after the three blocking ones.

| # | Objection | Answer |
|---|---|---|
| B1 | Without cores read the D-R verdict prints a closure; a partial reading speaks for all | NOT MEASURABLE without cores read; the verdict names the cores read; conflict also if the chosen core is not read |
| B2 | HOLDS reads recall in a context of uses, never seen in training, and the right context has no control | Label on the context of definitions, with the control of the never-seen names in the same context |
| B3 | Rows 3 and 4 lead to the same action: the predicted failure does not change a decision | Rows with different consequences for phase 6 (§4, §7) |
| M1 | An untracked file makes the later runs be refused | For the cores, check only on the signed sources |
| M2 | A crash of a pilot or of a dry removes a core | A new attempt without STOP or REFUSED |
| M3 | `registered` prints the phase 4 flag; the lr is not in the resume key | Fixed |
| M4 | The state per token of attn is the one at width D | 851,968 at 13 D/8 |
| M5, M12 | Hours and times missing or old | Filled in from the cells |
| M6 | The widening by top-1 has no limit on BPB | Within 2 δ |
| M7 | The pilots do not see late spikes | A new run at the other lr after a spike |
| M8 | The norms still decay | In §6 |
| M9 | The comment of the dry names a gate that does not exist | Removed |
| M10 | The definitions increase the exposures of the name in DEMO | Answer in §4 with the phone books of DR2 |
| M11 | NO EXECUTION with HOLDS falls on a row that says "held but not used" | The cores without execution do not choose the row |

**First round** (fresh subagent, 2026-12-17): 6 blocking objections and 10 minor, all accepted.

| # | Objection | Answer |
|---|---|---|
| 1, blocking | The oracle is indexed by size: EX and DEMO (256 both) overwrite each other, and stage 2 crashes at the end | Oracle per phone book; the dry goes through all the final readings, signature of the memorizer included |
| 2, blocking | Decay on `A_log`, `D` and dt bias: in phase 4 `A_log` is flattened | Verified; f6 recipe with the grouping of `mamba_ssm` for all, the hybrid is redone |
| 3, blocking | Nothing pushes DEMO to use the definition: a "no" on UNDEMO cannot be read | Gate USES DEFINITIONS (DEMO minus EX, same exposures); without the gate APPLIES BY NAME is NOT MEASURABLE |
| 4, blocking | `f_X = ` opens 4 forms: the exact recall is ambiguous | Prefix `f_X = lin_`, which only form 0 has |
| 5, blocking | The written hop is a function of HOLDS and of execution; its row leads to a test of facts | Label removed, it stays a reading; "in context" reading; the row of HOLDS says it is a test of facts and closes |
| 6, blocking | attn with 30% fewer parameters and lr not tuned | attn at 13 D/8 (3.41 M); lr pilots for all |
| 7 | The temperature widens only without other ties; time of the hybrid from the lever; conflict not implemented | Fixed; selftest of the verdict 13/13 |
| 8 | Time as tie-breaker measures the implementation | Phase 6 hours on the three arms, e16k included; 15% band, then state per token |
| 9 | The replay gate is weak | Removed: the hybrid is redone |
| 10 | Context 2,048 not read | In §6 |
| 11 | The contexts of the recall are not those of training | Second context of definitions |
| 12 | The prediction of HOLDS rests on K at 3e-3 | Rewritten on the number of DR2 at 3e-4 |
| 13 | Alphabetical DEMO/UNDEMO split | Random from seed |
| 14 | A core that fails stops the chain | Failures per core not fatal |
| 15 | Untracked sources (`phase55_ssm.py`, `sc_attn_mech.py`) | Added to the signatures and to the check of dirty files |
| 16 | Omissions under rule 1 | In §6 |
