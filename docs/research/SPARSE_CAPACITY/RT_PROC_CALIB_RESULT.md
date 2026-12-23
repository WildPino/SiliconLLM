# RT: the trained R probes, the calibration on m1

2026-11-27. Draft protocol: [`RT_PROC_PROTOCOL.md`](RT_PROC_PROTOCOL.md), with the measurability rule
registered before the calibration (commit `c17909e`).
- Runs: `results/sparse_capacity/rt_m1_s0/` (commit `c17909e`) and `rt_m1_s1/` (`2a456d0`). Between the two only
  the phase 4 kernel and the literature changed: the trainer and the probes have the same SHA-256 in the two CONFIGs.
- Evaluation of the probes redone on the final weights with `--rescore`, at commit `3eede7a` (§3); the numbers are in
  `result_rescore.json`.
- The other eight models were not touched.

**Outcome: P NOT MEASURABLE on m1.** In all three phone books P is at the level of the never-seen functions. The model
has bound no rule to its name. By the registered rule, it stops here: no other arms. A recommendation is in §4.

## 1. Numbers (m1, end of the 15 M-token continuation; s0 / s1)

| P phone book | exposures per function | exact | strongest control | right tokens | right tokens, never-seen functions |
|---|---|---|---|---|---|
| 256 | 91 | 0.010 / 0.006 | 0.055 (most frequent rule) | 0.599 / 0.581 | 0.598 / 0.580 |
| 2,048 | 11 | 0.006 / 0.004 | 0.044 | 0.588 / 0.576 | |
| 16,384 | 1.4 | 0.006 / 0.003 | 0.038 | 0.596 / 0.584 | |

- **Exact:** below the strongest control in all phone books, and equal to the never-seen functions (0.006 / 0.002).
- **Right tokens** (reading added in §3): on the trained functions as much as on the never-seen ones, with a gap of
  0.001. The 0.6 is the format (quotes, newline) and guessing. The name carries nothing of the rule.
- **Curve of P256** (s0, every 2 M tokens): from 0 to 0.006, flat. It is not rising slowly: it does not rise.
- **The rest holds up:** K2048 rises from 0.029 to 0.086 / 0.071. The val BPB falls from 1.039 to 1.033 / 1.036 (top-1
  0.614 / 0.612). The continuation trains and the K phone book keeps learning.
- **T (reading),** the trained binding:
  - it learns the one-hop reading: d = 1 is 0.91 / 0.78 with 2 chains and 0.76 / 0.63 with 3, against chance 0.50 and
    0.33;
  - from d = 2 up it is at chance: m3 d3 0.33 / 0.32 against 1/3, m4 d4 0.23 / 0.22 against 1/4;
  - the out-of-distribution cells are at chance.

## 2. What it says

- **At m1, in 15 M tokens, P is not learned at all.** 91 exposures per function are not enough to bind a rule to a
  name, while they are enough for K to remember a number (K256 stays at 0.98).
- **The most likely cause is execution, not memory.** A K fact is a string to remember. A P rule must also be
  executed on a new input: add mod 10 per digit, permute the positions. If the core cannot execute the operations,
  P cannot measure the memory of procedures.
  - This test does not separate the two things: a control in which the rule is written in the call is missing.
  - The same holds for T: the core learns one hop, not the chain.
- **D-R stays open.** P as it is does not measure it at this scale.

## 3. Conduct

- **Error in the T scorer, found and fixed after the run.** In the stream the literal is followed by an empty line,
  and the BPE merges it into a single token (`\n\n`). The scorer expected `\n`, so T was 0 by construction.
  - Fixed (`bc8faac`, then `3eede7a` for a broken comment line): only the token of the literal is judged.
  - The probes were re-evaluated on the final weights, checked against the SHA-256 in the log. The training is not
    affected.
  - P was tokenized consistently between stream and scorer (checked): its exact numbers are those of the run.
- **Reading added after the run:** the per-token accuracy of P. It decides nothing: the registered rule looks at
  the exact score.
- Two runs, no resume, no non-finite value.

## 4. Recommendation

**A second calibration on m1 with P separated into execution and memory, before any other arm.**
- **An "explicit" phone book** as a planted positive. The rule is written in the call
  (`assert rot1_add3("3812") == ...`), with the same 36 operations. There is nothing to remember, only to execute.
  - It must be above the controls in m1.
  - If it is not, the core cannot execute the rules and P cannot measure D-R at this core.
- **Smaller and more exposed named phone books:** N = 64, 512 and 4,096, about 440, 55 and 7 exposures.
- **The stream:** 76% code, 4% K, 12% named P, 4% explicit P, 4% T (it stays a reading).
- **Calibration:** again from the phase 2 state, still only m1 s0 and s1 (about 4 h). Measurability rule like
  the registered one, on the named phone book; in addition, the explicit phone book above the controls in both seeds.

**What would refute it:** if the explicit phone book also stays at chance in m1, execution is out of reach for this
core with these tokens. In that case no variant of P measures D-R at this scale: a larger core is needed, or
D-R closes as "not measurable at this scale".
