# SiliconLLM

An LLM architecture built for CPUs: a small core that runs on every token, plus a large memory in system RAM that it
reads only a few rows from. Trained from scratch on one ordinary PC.

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21128459-blue)](https://doi.org/10.5281/zenodo.21128459)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

## The idea

On a CPU, generating a token is mostly a memory problem. You spend the time streaming weights out of RAM, not doing
math. So instead of shrinking a GPU model until it fits, I'm designing the model around that constraint:

- a small core (state-space layers plus one sliding-window attention layer) that does the computation on every token;
- a large bank of tiny experts in RAM, each with 8 hidden units and ternary weights, chosen per token with product
  keys (the routing scheme from PEER).

Per token the CPU reads the core and 128 of the tiny experts in each layer, about 200 KB per layer. The rest of the
bank just sits in RAM, so in principle you can make the bank much bigger without making generation slower. RAM is cheap; VRAM isn't.

None of the parts are new on their own: Mamba-style SSMs, product-key experts, BitNet-style ternary weights. What I'm
testing is whether the combination holds up, and whether it can be trained and run on one consumer machine.

Hardware for everything below: Ryzen 5 3600X (6 cores, AVX2, no AVX-512), 80 GB DDR4, one RTX 3060 12 GB.

## What I've measured so far

This work lives on the branch
[`research/sparse-capacity`](https://github.com/WildPino/SiliconLLM/tree/research/sparse-capacity). The core is
small on purpose (4.6M parameters), and each run sees 240M tokens of permissively licensed Python from The Stack.
Three bank sizes, same core, same tokens:

| Experts per layer | Bank parameters | Held-out bits per byte | Phone-book recall | CPU tok/s (1 thread) | Model file |
|---|---|---|---|---|---|
| 2k | 101M | 0.923 | 0.6% | 66.7 | 63 MB |
| 8k | 403M | 0.914 | 5.4% | 66.3 | 192 MB |
| 32k | 1.61B | 0.909 | 16.0% | 65.7 | 708 MB |

![Recall rises with bank size while CPU speed stays flat](assets/bank_recall_speed.png)

How to read it:

- A bigger bank gives a better model. Bits per byte go down at each step. The step from 8k to 32k is small (0.005,
  single seed). An earlier two-seed experiment found a 0.041 gain from a bank 64 times larger, about 8 times the
  seed noise, but there the router grew with the bank, which is why later runs switched to product keys.
- A bigger bank remembers more. The phone book is 16,384 made-up entries like `tel["kqzvw"] = 48213907`, each
  seen only 10 to 14 times during training. Exact recall goes from 0.6% to 16%.
- It trains past the GPU's memory. Training the 32k bank takes 25.8 GB (master weights, gradients and the
  two AdamW moments). It stays in system RAM, the CPU
  runs the AdamW update, and the GPU only receives the ternary weights (2 bits each, plus a scale per row). On a bank
  small enough to check, training this way matched training entirely on the GPU: 0.005 bits per byte apart at step 2,000 and 0.001 at
  step 4,000, inside the 0.01 tolerance set before the run. The 32k
  run reached 71% of the speed of the smaller banks trained on the GPU with the same code, and took 75 hours.
- On the CPU, speed doesn't depend on bank size. A C engine reproduces the PyTorch logits (top-1 disagreement
  0.03 to 0.06%). The 1.61B bank runs at 99% of the speed of the 403M one, and RAM use equals the file size. Around
  200 tok/s on 6 threads.

One caveat on that last point: at this size the core and the output layer take most of the time per token. I haven't
measured how much of it is the bank, and a flat ratio means less if the bank is a small share.

### Choosing the core

I compared three cores with the same bank: a Mamba-1 hybrid, a Mamba-2-style hybrid and attention only. The two SSM
cores tie on text (0.922 and 0.915 bits per byte) and attention only is behind (0.946). The interesting difference
showed up elsewhere. I trained each model on examples of made-up digit functions, then tested on digits never seen in
that position. Only the Mamba-1 hybrid picked up the rules, at 16% exact against 2.3% for the strongest control, in
two seeds. Attention only reached 5%, above the control but under the bar set before the run, and the Mamba-2-style core
stayed at 0.1%. Text scores alone would have missed this
([write-up](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_CORES_RESULT.md)).
With a fused Triton kernel for its scan, the Mamba-1 hybrid now trains about as fast as the Mamba-2-style core
([timings](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_SCAN_KERNEL.md)),
so it's the core for the next phase.

### Against an Engram-style table

DeepSeek's Engram puts a large hashed n-gram table in RAM beside the model, close enough in spirit that it was the
obvious thing to compare against. I built an Engram-style table on the same core (2-grams and 3-grams, 8 hash heads per
order, a context gate and a short causal convolution, as in the paper) and trained it on the same 240M tokens in the
same order, with the same total parameters (105.6M) and, at 2 bits like the bank, no more bytes (23.5 MB of codes
against the bank's 25.2 MB). I also tried the two together, with the table at a quarter of the sparse parameters. The
rules for the verdict were pushed before the runs.

| | Bank | 2-bit table | Bank + table |
|---|---|---|---|
| Held-out bits per byte | 0.922 | 0.929 | 0.911 |
| Phone book, 2,048 entries, exact | 92.3% | 99.6% | 98.4% |
| Definition written back from its name, among other definitions (seeds 0 / 1) | 100% / 99% | 99.6% / 98% | 97% / 97% |
| Same, amid code that uses the function (seeds 0 / 1) | 93% / 93% | 18% / 22% | 92% / 94% |
| Rule learned from examples, on new digits (seeds 0 / 1) | 16% / 16% | 7% / 10% | 0.2% / 0.2% |
| Training step (s) | 2.0 | 0.4 | 1.9 |

![The table wins the phone book; the bank keeps recall amid code and learns the rule; the two together memorize pairs](assets/engram_compare.png)

- The registered verdict is against the bank. On text the bank and the table tie (0.0075 bits per byte apart, under
  the 0.010 margin set before the run), and on the phone book the table wins.
- The table does worse in two ways. With code around that uses a function, it writes the definition back from the
  name only 18 to 22% of the time, against 93% for the bank; among other definitions, as in training, all three manage
  97 to 100%. And it applies a rule seen only through examples to new digits 7 to 10% of the time, against 16% for the
  bank and 2.3% for the strongest control. My reading: the table looks things up by the last two or three tokens, the
  bank by what the model has in mind at that point.
- The two together are best on text and recall well both ways, but never learn the rule (0.2% in both seeds). Of the
  digits they write on new inputs, 63% were already seen with that name at that position, where chance is about
  half: they memorize pairs instead of the function. I suspect a memory that good removes the reason to learn the rule, but I haven't shown it.
- The table trains five times faster. Since then the bank has a Triton kernel that reads the 2-bit weights directly:
  at D384 its step went from 4.8 to 1.8 s, against 0.76 s for the same core without a bank
  ([timings](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_BANK_KERNEL.md)). The comparison above used the old code.
- My table is simplified (one gate, none of the paper's multiple branches), so this isn't the real Engram, and it's
  all at small scale on code. Write-ups: [equal bytes](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_ENGRAM_EM1_RESULT.md),
  [the two together](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_MIXED_RESULT.md), [second seed](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_MIXED_EM1.md).

## What didn't work

- When a rule was taught only through its written definition, every core memorized the definition (99%) and could
  execute the rule when it was written out (97 to 100%), but none applied it by name alone: 0%. This looks like the
  two-hop curse that Balesni et al. found in large language models. A check written before the run, that the
  models could make use of definitions at all, didn't pass in any core, so by my own rules the 0% counts as not
  measurable rather than a clear no.
- Several earlier reasoning probes turned out too easy or too hard for a core this small, and ended as "not
  measurable" under rules written before the runs. They're all in the index, with the reason.

## What this isn't yet

It isn't a model you'd want to use. The core is tiny, the data is code only, and most results come from one seed.
The protocols and results on the branch are in English; the Italian originals are kept under
`docs/research/SPARSE_CAPACITY/archive_it/`. The numbers are in `results/sparse_capacity/` as JSON, and the commit
history shows each protocol was pushed before its run.

## Next

- A larger model on general English text: a D384 or D512 core, four weeks on the 3060, one to two billion tokens per
  arm, with the bank against the same core without one. I first checked on Pythia checkpoints what can be measured at
  that token count ([write-up](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F6_PYTHIA_RESULT.md)): closed-book QA (TriviaQA, Natural Questions) stays under 0.1%
  even for Pythia-410m at two billion tokens, so knowledge will be measured with my phone books; LAMBADA already
  moves. For speed, against a model of similar quality in llama.cpp on the same CPU.

## Where things are

On the `research/sparse-capacity` branch:

- [Plan and questions](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/PLAN.md)
- [Index of every experiment](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/INDEX.md)
- [Training past VRAM](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F4_BEYOND_VRAM_RESULT.md)
  and [the C engine](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/docs/research/SPARSE_CAPACITY/F5_ENGINE_RESULT.md)
- [Code](https://github.com/WildPino/SiliconLLM/tree/research/sparse-capacity/benchmarks/sparse_capacity),
  engine in [`sc5_engine.c`](https://github.com/WildPino/SiliconLLM/blob/research/sparse-capacity/benchmarks/sparse_capacity/sc5_engine.c)

A second line of work, on the branch
[`research/chatbot50`](https://github.com/WildPino/SiliconLLM/tree/research/chatbot50), converts existing open MoE
models (Ling 2.0) to low-bit formats and runs them in a C engine of mine.

## Earlier work

The [previous version of this README](https://github.com/WildPino/SiliconLLM/blob/6aeb3de/README.md) covers the
first engine (mid 2026): ternary lookup-table kernels on Zen 2, activation sparsity, the 8.3M sandbox
model and the 30M training pilot. Before that this was a CPU compressor, kept under `archive/`, which is where the
name comes from.

## Citing and license

See [`CITATION.cff`](CITATION.cff). Releases are archived on Zenodo:
[10.5281/zenodo.21128459](https://doi.org/10.5281/zenodo.21128459).

Code is under the [GNU AGPL v3.0](LICENSE). Documentation and figures are meant for reuse under CC BY 4.0.
