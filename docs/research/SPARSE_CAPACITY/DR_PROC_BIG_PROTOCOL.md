# D-R: the large procedure phone book, the protocol

2026-12-07. Question **D-R** of the [plan](PLAN.md), registered during phase 5 and before any run that uses it.
Code: `benchmarks/sparse_capacity/sc_proc_big.py` (phone books, streams, readings, oracle ceiling; selftest 15/15).

**Status: REGISTERED** on 2026-12-07, after two reviewer rounds (§7). Host run (§5) with the go-ahead on 2026-12-08:
e2k s0, e2k s1, e32k, without e8k; e8k is added at the end of the queue only if a signal comes out, for the
monotonicity condition.

**Why.** In phase 4 ([`F4_BEYOND_VRAM_RESULT.md`](F4_BEYOND_VRAM_RESULT.md) §3) the named phone books of 64 and 512
functions were already saturated in e2k (1.000 and 0.998). They were also poor: 361 shared rules, so a name was worth
about 8.5 bits, a pointer. Memory, instead, discriminates on K16384: e2k 0.006, e8k 0.054, e32k 0.160. At core D256,
D-R is "not shown with saturated probes", not closed.

**The question** (form of [`RT_PROC_PROTOCOL.md`](RT_PROC_PROTOCOL.md) §1): at fixed core, does a larger bank hold
more procedures and apply them to new inputs?

**Line on the thesis.** Here a procedure is a map of the digits and an order of the positions, with a name, to be
composed on an input never seen. A signal says that the bank holds maps with a key that compose on new inputs. It says
nothing about multi-step reasoning, nor that the bank holds an algorithm.

## 1. The probe

- **Every function is unique:** a random bijection of the ten digits (σ) and a random permutation of the four
  positions (π), y[i] = σ[x[π[i]]].
  - About 26.4 bits per function, as much as the 8-digit value of a K entry (26.6 bits).
  - No rule is shared between two names (selftest).
- **Line:** `assert f_kqzvw("3 8 1 2") == "8 9 7 1"`. The digits are separated, each digit a token (selftest on the BPE).
- **Pool and test:**
  - every function is trained on a fixed pool of 16 inputs;
  - 4 inputs from the pool are asked (**seen**) and 4 inputs never used with that function (**new**: the function
    must be composed).
- **Phone books,** in the P share of the stream (12%), in place of P64 and P512:

  | Phone book | Functions | Share of the named lines | Exposures per function in 240 M tokens | Simulated ceiling |
  |---|---|---|---|---|
  | named positive | 512 | 1/12 | ~162 | 1.00 |
  | large | 2,048, 4,096, 8,192, 16,384, 32,768 | 11/60 each | ~89, 44, 22, 11, 5.6 | 1.00 / 1.00 / 1.00 / 0.97 / 0.70 |

  For comparison, in K of phase 4: K2048 had 111 exposures (e2k 0.92), K16384 had 14 (e2k 0.006).
- **The oracle ceiling.** With few lines the data may not pin down the answer.
  - The trainer logs every named line that fits whole in a training window (amendment of 07-12, §5).
  - A new question counts as **determined** if all the (σ, π) pairs consistent with those lines give the same
    answer.
  - The ceiling is the share of determined questions.
- **The explicit phone book of this family** (4%), with the rule written in the call:
  `assert sub_6_8_9_7_5_3_0_4_1_2__perm_2_3_0_1("3 8 1 2") == "8 9 7 1"`. It is a reading, not a condition.
- **Reading:**
  - per phone book, a fixed sample of 1,024 functions;
  - score: all the tokens of the answer right in greedy;
  - standard error over the functions (the 4 answers of a function are not independent);
  - contexts rebuilt from a fixed seed, equal in all arms (selftest). The context never shows the function
    asked.

## 2. Controls

- **Copy** of the input.
- **Name-blind rule:** the best of 64 rules from the never-seen functions, applied to all the tested functions;
  exact and per digit.
- **Never-seen names** (1,024 never-trained functions), exact and per token: the practical floor of the model.
- **The named positive** (512 functions): it is the measurability condition (§4).

## 3. Which phone book decides (written before, decided only by e2k and the stream)

- The large phone books that satisfy two conditions are considered:
  - the oracle ceiling, on the stream of the run, is at least 0.8;
  - e2k (seed 0), on the new questions at the final readings, is between 0.05 and 0.50.
- The one with e2k closest to 0.25 decides.
- The others are readings: one that passes is not a signal, and they do not save a deciding phone book that fails.
- If no phone book satisfies the two conditions, the probe is **not measurable** in that run.

## 4. The rule (registered reading, not a D-M gate)

**Measurability:** the named positive passes in e2k, with a margin of at least 0.10 and 4 standard errors over the
strongest control.

Then, on the deciding phone book, on the new questions, large bank (e32k in the phase 4 form) against small bank
(e2k), same router and same stream (seed 0):
1. the large bank is above its strongest control (the maximum of copy, blind rule and never-seen names) by
   at least 0.10 and by at least 4 standard errors;
2. the gain over the small one is at least the largest of three numbers:
   - 0.05;
   - 4 standard errors of the paired difference per function;
   - 2 times the gap |s0 − s1| between two e2k seeds on the same phone book.
   The difference between two single runs has deviation √2 σ, which |s0 − s1| estimates: 2 |s0 − s1| is the "2σ"
   of the plan. The estimate has only one degree of freedom, which is why the other two thresholds also apply.
   Seed 1 is the trainer's `--seed 1`: it changes the initialization and the order of the stream, like the seeds of
   phase 2. The oracle ceiling is computed for every run;
3. if the run has an intermediate bank, the series is monotone (e2k < e8k < e32k). Without one, this condition is not
   read.

**D-R signal registered** if all hold. Without the second e2k seed the rule does not register a signal: the numbers
are reported as a reading.

## 5. The host run and what it costs

- **A training run is needed** with at least the smallest and the largest bank of a series, with the same router and
  the same tokens, at least 240 M tokens, and these shares: P 12% (this probe), explicit of this family 4%, K 4%.
  A second seed of the small bank is also needed.
- **Cost:** the probe adds no runs, but its run is not free. If it were the phase 4 series redone, it would be
  ~200 h, plus ~56 h for e2k s1. The user decides the run; this protocol only says how to read it.
- **The stream changes the load on the bank:** about 63 k functions of ~26 bits. The BPB, K and the gate on log E of
  that run are not compared with phase 4.
- **The readings** cost 6 phone books times 8,192 questions plus the controls, at the end; at every curve a reduced
  sample. The dry run of the host run gives the times.

**The run, amendment of 2026-12-07 before the launch** (`sc_dr_train.py`, `sc_dr_chain.py`, `sc_dr_verdict.py`):
- **Arms and order:** e2k s0, e2k s1, e32k s0, with the recipe, the router and the shares of phase 4. e8k s0 is added
  only if the user asks for it: it serves condition 3 of §4, which without an intermediate bank is not read.
- **Conduct rule:** after e2k s0, `sc_dr_verdict.py --measurable-only`.
  - If the named positive does not pass, or no large phone book satisfies the two conditions of §3, the chain stops.
    The probe is not measurable and the large runs do not start.
- **The ceiling is computed on the lines actually trained:** the trainer's log, not the replayed stream, which
  also counted the lines cut at the edge of the windows.
- **The readings at the curves** (every 2,000 steps): the new questions on the first 128 functions of the fixed sample
  of every phone book, and 256 questions of the explicit probe. At the end all of them are done, seen and new, plus K.
- **Pause for the timing cells of phase 5:**
  - with the `PAUSE` file the run saves the checkpoint at the end of the step and exits;
  - the chain waits for the file to disappear and resumes from the checkpoint;
  - the resume requires the same arm, the same seed and the same hash of the training sources.

## 6. Side readings and what it removes

- **Seen against new:**
  - the seen questions count only if the line was emitted at least once (by the replayed stream), and they are
    reported by number of emissions;
  - they say how much the bank holds as pairs and how much as a map.
- **The procedures beside the facts:** the gain on the new questions, in units of the ceiling, beside that of K
  on the phone book with the closest exposures. It is a descriptive comparison: a K line reveals all its bits, a
  P line only a part.
- **A fit over all the phone books:** accuracy against the log of the exposures, with one term per arm. It is a
  reading.

| Element | Here | Why |
|---|---|---|
| Multi-step reasoning | no: a map with a name, composed once | It is the form of D-R of RT_PROC §1 |
| The family of the 361 rules (P of phase 4) | removed | A name was worth a pointer of ~8.5 bits |
| One seed for the large arms | yes; two seeds only for e2k | Cost; the threshold uses the gap between the e2k seeds |
| The explicit probe as a condition | no, reading | It asks to index into the context, which the named path does not do |

**Prediction:** the phone book of 8,192 or of 16,384 decides; e32k above e2k, by how much is uncertain (K16384 rises
by 0.15).

## 7. Independent reviewer (rule 6): objections and answers

**First round** (2026-12-07, on the draft with 361 shared rules, three phone books and the binomial error): ten
objections, five blocking, all accepted.
1. P did not separate procedures and facts: unique functions of ~26 bits, seen and new questions.
2. The comparison with K was not at equal information: now ~26 bits against ~27.
3. The standard error was too small: SE over the functions, paired; threshold on the second e2k seed.
4. A phone book might not fall in the band, and the run was not named: five phone books in steps of 2, run and cost in
   §5.
5. "P ≤ explicit" was false: removed.
6. A named positive was missing: the 512 phone book.
7. Other phone books: readings only.
8. Per-digit controls: added.
9. The reading code was missing: written, with selftest.
10. The "2σ" of the plan: in the threshold.

**Second round** (on the version with the unique functions): three blocking objections and seven minor ones, accepted.
1. **With few lines the data do not pin down the answer,** and a null would be false. Accepted: oracle ceiling on the
   replayed stream, band only with ceiling ≥ 0.8 (simulated: 0.97 at 11 lines, 0.70 at 5.6).
2. **Many "seen" questions were never emitted.** Accepted: only the emitted ones are counted, by number of
   emissions.
3. **The explicit probe of this family is a risky condition** (indexing into the context). Accepted: it becomes a
   reading.
4. A success can be keyed facts that compose: the line on the thesis says so; the sentence on the null removed.
5. The comparison with K: descriptive, in units of the ceiling.
6. The seed threshold: explained in §4.2, with what seed 1 changes.
7. The pairing: contexts from a fixed seed, `paired_se`, selftest.
8. Monotonicity: only with an intermediate bank.
9. The blind control now takes the rules from the never-seen functions; the never-seen names per token are the floor.
10. The load of the stream: written in §5.
