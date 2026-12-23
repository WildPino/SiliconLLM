# F6: the fused scan of Mamba-1 and the choice of the core

2026-12-22. Phase 6 of the [plan](PLAN.md). Page asked for with the go-ahead to seed 1. It says:
- whether the hybrid's 2x, which comes from the Python loop ([F6_SCAN_LEVER](F6_SCAN_LEVER.md)), can be recovered;
- the phase 6 hours and the tokens per month per core, with the best lever of each;
- the choice of the core with the plan's rule: hybrid if its hours are within 15% of those of m2h.

**Outcome: the 2x is recovered and the rule picks the hybrid.** With the fused scan in Triton, at D512 the hybrid's step
is 2% from m2h with `torch.compile`. The phase 6 hours are ~331 against ~323 (+2.7%). The Linux numbers
([F6_LINUX](F6_LINUX.md)) redo the count if the session happens.

## 1. What exists and what runs here

| Kernel | On this PC (Windows, RTX 3060) | Status |
|---|---|---|
| `mamba_ssm.selective_scan_fn` (CUDA, Gu and Dao) | wheel only for Linux; compiling it here requires the CUDA toolkit and MSVC, which are absent | not tried here: it is a lever of the Linux page |
| Triton (`triton-windows` 3.7.1) | runs with torch 2.11 cu128, installed isolated in `E:/SiliconLLM_Artifacts/tools/triton_windows_3.7.1` (nothing in the system; the compiler is the bundled `tcc`) | **written and measured**: `sc6_scan_triton.py` (`adad3df`) |
| `torch.compile` of the mixers | runs with the same Triton | measured for all three cores |

**The fused scan** does the same math as `phase55_ssm.SSMBlock` and `mamba_ssm.selective_scan_ref`:
a = exp(Δ A), h = a h + Δ x B, y = C·h + D x.
- **Forward:** one program per (batch, 32 channels), with the state in registers; the state is saved every 64 steps.
- **Backward:** blocks in reverse; the block states are recomputed, then the reverse recurrence.

**Parity** (selftest 10/10):
- against today's loop, 1e-7 in fp64;
- on an `SSMBlock` in fp32, gradients within 2.5e-7;
- in bf16 the gap is equal to that of the block lever (1.9e-3): it is bf16 rounding, not the kernel.

## 2. Timings

`sc6_time.py --kernel`, like the F6_SCAN_LEVER cell: 3 warm-up steps and 12 measured, median, step of 16 x 512
tokens, CPU load 0-9%. The "today" and "lever" columns are from F6_SCAN_LEVER (17-12). File:
`results/sparse_capacity/f6_cores_time_kernel.json`.

| Configuration | Core | Today | Block lever | **Fused scan** | compile |
|---|---|---|---|---|---|
| D256 L8 e2k, bank on GPU | hybrid | 5.91 s | 4.94 s | **1.86 s** | 2.66 s |
| | attn | 1.81 s | | | **1.68 s** |
| | m2h | 1.87 s | | | **1.76 s** |
| D512 L12 e2k, bank on the host | hybrid | 17.39 s | 18.18 s | **9.28 s** | 11.50 s |
| | attn | 8.80 s | | | **8.72 s** |
| | m2h | 9.26 s | | | **9.09 s** |
| D512 L12 e16k, bank on the host | hybrid | 38.52 s | 30.98 s | **22.15 s** | 24.36 s |
| | attn | 21.62 s | | | **21.37 s** |
| | m2h | 21.65 s | | | **21.48 s** |

- **The 2x was the Python loop.** At D512 e2k the hybrid goes from 17.39 to 9.28 s, that is from 1.9 to 1.02 times
  m2h. At D256 the fused scan does 1.86 s, against 1.76 for m2h with compile and 1.87 for today's.
- **compile gives little to all** (1-7%). On the hybrid it compiles the block scan of 64 steps and stays behind the
  fused scan.
- At e16k the step is dominated by the bank on the host. The three cores are within 4%.

## 3. Phase 6 hours and tokens per month

The draft does three runs at D512 of 240 M tokens (e2k s0, e2k s1, e16k), that is 29,296 steps each.
Hours = 29,296 x (2 x e2k step + e16k step) / 3,600. Tokens per month = 8,192 / step x 2,592,000 (30 full days).

| Core, best lever | Phase 6 hours | Tokens per month, D512 e2k | D512 e16k | D256 e2k |
|---|---|---|---|---|
| **hybrid, fused scan** | **~331** (before ~535) | 2.29 G | 0.96 G | 11.4 G |
| m2h, compile | ~323 (before ~327) | 2.34 G | 0.99 G | 12.1 G |
| attn, compile | ~316 (before ~319) | 2.44 G | 0.99 G | 12.6 G |

**The plan's rule:** hybrid hours / m2h hours = 331 / 323 = 1.027, within 15%. **Core: hybrid.**
- On text the two are tied ([F6_CORES_RESULT](F6_CORES_RESULT.md): 0.9215 against 0.9154, below δ = 0.010).
- Induction from examples (EX 0.161 and 0.160 on two seeds) is an extra advantage, not the criterion.
- **Work on the engine:** the phase 5 C engine already executes the hybrid (Mamba-1 and windowed attention), so the
  row "Mamba-2-style decoding step" of the F6_CORES verdict falls.

## 4. What it does not say, and one condition

- **The fused scan has never trained a model.** Parity is per block; in the engine, kernel parity was not enough for
  system parity (phase 60). Before using it in a long run a training check is needed: 2,000 steps of the hybrid D256
  e2k with the fused scan, from the same seed and with the same data order as the F6_CORES run, against its curve (gap
  of the curves' BPB within 0.010, like G0 of phase 4). It costs ~1 h of GPU and goes in the protocol of the Engram
  comparison, which uses this core.
- **A PC in use, a single cell.** Differences below 5% between cores carry no weight: the rule looks at 15%.
- **Linux can move the count:** gpu-unlock speeds up the bf16 matmuls, not the fused scan in fp32. mamba_ssm can speed
  up the hybrid. If the session happens, the rule is reapplied with those times.
