# RT: the trained R probes (P "phone book of procedures", T binding), the protocol

2026-11-27. Before phase 4 of the [plan](PLAN.md), question **D-R**. It follows
[`RT_TRACE_RESULT.md`](RT_TRACE_RESULT.md): without training m1 does not bind even one variable. Code:
`benchmarks/sparse_capacity/sc_proc.py` (P), `sc_trace.py` (T), `sc_rt_train.py` (the resumption).

**Status: draft.** It is written and pushed before the calibration on m1 (§3): the measurability rule is fixed before
seeing the numbers. The rest (primary cells, thresholds for D-R, reviewer) is completed after the calibration and before
launching the other eight models. Until then the runner refuses all arms other than m1 (`REGISTERED = False`).

## 1. Question

D-R, in the form that matters: **can a larger bank, at fixed core, memorize many procedures, not only many
facts?**
- Variable binding (T) is a single procedure, work of the core: it is flat almost by construction. It stays as a
  reading.
- The main probe is P: N functions with a name, each a simple random rule, applied to inputs never seen
  with that name.
- **The key outcome is the slope of P with the bank, beside that of K.** K measures facts.

## 2. The probes

- **P** (`sc_proc.py`): three phone books, N = 256, 2,048 and 16,384 functions (the sizes of K), with the same share of
  tokens each.
  - Each function is a rule on strings of 4 digits, made of 1 or 2 operations taken from 36: constant addition per
    digit mod 10, 9 − d, product by 3, 7 or 9 mod 10, reversal, rotation, 19 permutations of the positions. Each
    operation is a bijection, so every rule is too. The identity is excluded.
  - Training row: `assert f_kqzvw("3812") == "4923"`.
  - Test: 2 inputs per function, never used with that function in training (the selftest checks it on 200,000
    rows). The context before the question never shows the function asked, so memory counts and not an
    example in the context.
  - Score: all the tokens of the answer right in greedy, as for K.
  - Exposures per function in 15 M tokens: about 91, 11 and 1.4.
- **Controls of P:**
  - never-seen functions (names never trained, random rules): the level at which the model guesses;
  - copy of the input (2% by construction: some rules leave some strings fixed);
  - the most frequent output of the function in training: 0 by construction, because the rules are bijections and the
    test inputs are never trained;
  - the most frequent rule of the phone book applied to all functions, the best rule blind to the name (from 3 to
    5%).
- **T** (`sc_trace.py`, trained version): the binding programs of the native probe, in `assert` format.
  - Training cells: m ∈ {2, 3, 4} with d ∈ {1..4}, plus two cells with a trap.
  - Out-of-distribution cells: m3 d6 and m5 d4.
  - Tests disjoint from training. Controls without a model as in the native probe. Reading only.
- **K:** the phone book of phase 2 stays in the stream at 4% and is evaluated with the same code.

## 3. The resumption and the calibration

- **Resumption** (`sc_rt_train.py`):
  - it starts from the state of phase 2 at step 7,324, weights and moments of AdamW (`last.pt`);
  - 15 M tokens (1,831 steps), constant lr 3e-4 after 100 warmup steps;
  - stream: 76% code in random positions, 4% K, 10% P, 10% T. Same batches for each arm with the same seed;
  - curves of P, T and BPB every 250 steps, plus one at step 0.
- **Calibration: only m1 s0 and s1** (the `--tune` mode refuses the other arms).
- **Measurability rule on P,** fixed here before seeing the numbers, looking at the end of the resumption:
  - a phone book is **measurable** if, in both seeds of m1:
    - P is above the strongest control (the maximum among never-seen functions, copy and most frequent rule) by at least
      0.10 and by at least 4 binomial standard errors;
    - P is at most 0.85, so there is room to rise;
    - the gap between the two seeds is at most half of that margin;
  - **the primary phone book for D-R** is the largest among the measurable ones;
  - **if no phone book is measurable,** the work stops and is written up: no other arms. The page says whether P was
    below (at chance) or above (full), and what would change (more tokens, different phone books).
- **After the calibration:**
  1. the primary phone book and the threshold for D-R, from the between-seed variance of m1, go into this protocol;
  2. "What it removes from the design" and the line on the thesis are written;
  3. the independent reviewer (rule 6);
  4. the push, with `REGISTERED = True`;
  5. only then the other eight models: m4, m16, m64 with two seeds, the two dense ones with one.

## 4. Literature (read before the protocol)

In [`LITERATURE.md`](LITERATURE.md), additions of 2026-11-27. In short:
- **Mixture of Parrots** (arXiv 2410.19034): more experts at fixed active parameters help memory (a phone book) and
  not reasoning (a single algorithm, the shortest path). It does not test many different procedures.
- **Allen-Zhu and Li, part 3.3** (arXiv 2404.05405): about 2 bits of knowledge per parameter with 1,000 exposures, 1
  bit with 100. MoEs with 32 experts lose only 1.3 times relative to the same law on total parameters. These are
  facts, not procedures.
- **Chen et al.** (arXiv 2208.02813) and **Kawata et al.** (arXiv 2506.01656): in theory a MoE learns clustered data,
  with a different function per cluster, where a single network cannot. But with 4 clusters, and without a sweep of
  capacity.
- **Nakamura et al.** (arXiv 2508.18672): more experts help memory tasks, while for reasoning there is an
  optimum (about 20 tokens per parameter).
- **None of the six** tests whether a larger bank, at fixed active parameters, memorizes **many procedures** applied
  to new inputs. P sits in that gap.

## 5. Second calibration (2026-11-27, after [`RT_PROC_CALIB_RESULT.md`](RT_PROC_CALIB_RESULT.md))

It replaces §2-§3 where it differs. Fixed before seeing the numbers.
- **Digits separated by spaces** in all the variants of P: `f_kqzvw("3 8 1 2") == "4 9 2 3"`. Each digit is one token
  (48-57) whatever its neighbors; the BPE merged the digits into irregular pieces ("3812" -> 3|8|12). Checked on
  3,000 rows per type (`sc_proc.check_tokens`), and the runner refuses if it fails. T does not need it: the 29 literals
  are already one token each, the same in the row, in the answer and after the question (`sc_trace.check_tokens`).
- **Explicit phone book** (planted positive): the rule is written in the call, `rot_1__add_3("3 8 1 2") == "1 4 5 6"`.
  Test on 2,048 (rule, input) pairs never trained. Controls: copy, most frequent rule, and the model with the name
  of another rule in the call (does it read the name?).
- **Named phone books:** N = 64, 512, 4,096; 4 test inputs per function.
- **Stream:** 76% code, 4% K, 12% named P, 4% explicit P, 4% T. Runs in `rt2_<braccio>_s<seed>`.
- **Rule, in stages** (`STAGE` in the runner, changed only in the commit that registers the stage):
  - **stage 0, m1 s0 and s1:** the explicit phone book must be above its strongest control by at least 0.10 and 4
    binomial standard errors, in both seeds. **Nothing is asked of the named phone book in m1:** the hypothesis is
    that the bank makes possible what the base cannot do, and asking it of m1 would censor exactly that outcome;
  - **if the explicit probe stays at chance:** D-R is closed as "not measurable at core D256" and the recommendation
    for phase 4 is written;
  - **stage 1, m64 s0 and s1** (after reviewer and push): if named P in m64 does not beat its strongest control (4
    standard errors, in both seeds, in at least one phone book), the work stops without the other arms;
  - **stage 2:** all arms.
