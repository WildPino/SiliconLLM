# D-R at D256: the two-stage test, the result

2026-12-17. Question **D-R** of the [plan](PLAN.md). Protocol: [DR2_PROTOCOL.md](DR2_PROTOCOL.md) (registered
`5ee98d0`). Numbers: `results/sparse_capacity/dr2_t2_e2k_s0/` (`result.json`, `train.jsonl`, `plog.npy`), dry in
`dr2_*_dry/`, verdict in `results/sparse_capacity/dr2_verdict_measurable.txt`, chain in `dr2_chain.jsonl` and
`results/sparse_capacity/dr2_logs/`.

## 1. Verdict: NOT MEASURABLE (POSITIVE), the chain stops before e32k

| Reading, e2k s0 at the end of stage 2 | Value | Rule |
|---|---|---|
| Dry 300 steps: explicit aff | 0.526 | ≥ 0.5: the chain continues |
| Steps, hours | 5,500 of 5,500, 9.63 h (16 h ceiling not reached) | - |
| Explicit aff (2,048 never-trained pairs) = c | **0.929** | ≥ 0.5: the execution remains |
| Phase 4 explicit probe | 0.981 | reading |
| Named positive (256), new questions, exact | **0.001** ± 0.001 | above 0.023 + 0.10 and 4 SE: **no** |
| Strongest control (exclusion with parity) | 0.023 | - |
| Phone books 1,024 / 2,048 / 4,096, new questions | 0.003 / 0.003 / 0.001 | band [0.05; 0.465]: none inside |

- The cause is POSITIVE: even with 172 rows per name, the model does not apply the named map to the never-seen digits.
  By rule the chain stops here, and the stages of e32k are not spent.
- **Conduct.** Dry ~3.2 h, stage 2 of e2k 10.7 h with the final readings. In all ~14 h against the ~45-62 of the full
  chain.
- The curve of the new questions stays at 0.000-0.006 on all phone books at every reading (1,000-5,000 steps). The
  explicit aff rises from 0.66 to 0.87.

## 2. Seen against new: it learned the pairs, not the rule

| Phone book | Rows per name | Seen, exact | Seen, per digit | New, per digit | Share of outputs already seen |
|---|---|---|---|---|---|
| 256 | 172 | 0.237 | 0.72 / 0.67 / 0.67 / 0.68 | 0.19 / 0.23 / 0.25 / 0.31 | 0.53 |
| 1,024 | 102 | 0.077 | 0.52 / 0.45 / 0.52 / 0.53 | 0.19 / 0.22 / 0.26 / 0.28 | 0.49 |
| 4,096 | 25 | 0.005 | 0.25 / 0.23 / 0.25 / 0.24 | 0.19 / 0.19 / 0.20 / 0.18 | 0.43 |

Baselines computed per digit on the new questions: table 0.10, exclusion 0.195, exclusion with parity ~0.39. Never-seen
names: 0.10-0.11.

- **On the seen ones the model remembers the pairs**, and the recall scales with the exposures: exact from 0.005 to
  0.237, digits from 0.25 to 0.72.
- **On the new ones it sits at the level of the exclusion and below the parity.** The digits score 0.19-0.31, against
  0.195 for whoever picks at random among the never-seen outputs. Only the fourth digit of phone book 256 rises to 0.31.
- **The signature is that of the memorizer:** about half of the new answers repeat an output already seen in that
  position, which can never be right. Whoever executes the rule would have share 0.
- **In the same model the written rule is executed at 93%.** So what is missing is the step from examples to map, not
  the arithmetic.

## 3. What it says

- **The registered outcome (§6):** at D256, named maps learned from examples on half of the digits per position are not
  applied to the other half, even when the core executes the written rule. D-R at D256 is closed in this scope and
  goes to phase 6 with this family.
- **The prediction was this** ("on the positive closer to failure"): in the stream nothing rewards the rule over a
  table of ~20 pairs per name. The failure therefore does not separate "the core cannot induce the map" from "the stream
  does not ask for it". Only one known thing remains: with this stream the bank receives pairs, not procedures.
- **Side reading:** after another 5,500 steps the explicit aff goes from 0.566 to 0.929. Stage 1 of the v2 stopped
  halfway up the climb.

## 4. Recommendation

Move to the phase 6 core comparison, already decided: today's hybrid, attention only and a Mamba-2-type SSM. Beside the
text, for each core, the named phone book 256 as a reading, with the recipe of these two tests. On e2k the two stages
cost ~20 h per core: the true cost must be estimated in the protocol.

It goes with the page on the scan lever: sequential loop with per-block recomputation, and the hours it removes from
phase 6.

**What would refute it:** a core that on phone book 256 sits above the exclusion with parity on the new digits. Then
the limit was the D256 core's, not the stream's, and D-R would have to be measured with that core before the choice.
