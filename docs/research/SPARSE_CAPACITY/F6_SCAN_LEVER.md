# F6: the scan lever (chunked recompute in place of the B·L·2D·N memory)

2026-12-17. Page requested with the go-ahead of 2026-12-17. It serves phase 6: it says how many hours the draft at D512
costs with the hybrid.

**The lever.** The Mamba-1 scan (`phase55_ssm.SSMBlock`) keeps the states of every step for the backward, i.e.
B·L·2D·N values per layer. The lever (`sc6_cores.m1_forward_chunked`) runs the same sequential loop in blocks of
T = 64 steps, under `torch.utils.checkpoint`. It keeps only the state at the start of each block, and in the backward it
recomputes the block. The math is the same:
- in the forward the outputs are identical bit for bit;
- the gradients differ by at most 9.5e-8 relative, because of the order of the sums (selftest of `sc6_cores.py`).

**Measurement** (`sc6_time.py`; 3 warmup steps and 12 measured, median; step of 16 x 512 tokens; RTX 3060 at 97%
of memory; PC in use, CPU load 1-6%). Files: `results/sparse_capacity/f6_cores_time.json` and
`f6_cores_time_e16k.json`; attention at equal parameters in `f6_cores_time_attnw.json`.

| Configuration | Today: micro-batch, step, GPU peak | With the lever: micro-batch, step, GPU peak | Step with the lever / today |
|---|---|---|---|
| D256 L8 e2k, bank on GPU (phase 4) | 8 x 2, 5.91 s, 6.8 GB | 16, 4.94 s, 3.6 GB | 0.84 |
| D512 L12 e2k, bank on the host | 8 x 2, 17.39 s, 10.8 GB | 16, 18.18 s, 4.1 GB | 1.05 |
| D512 L12 e16k, bank on the host | 4 x 4 (8 and 16 OOM), 38.52 s, 7.8 GB | 16, 30.98 s, 6.8 GB | 0.80 |

- The lever removes the memory of the scan: at every size the micro-batch reaches 16 without accumulation.
- The recompute costs a second forward scan in the backward. At D512 e2k that cost exceeds the saving on accumulation,
  and the lever is 5% slower.
- At D256 and at e16k the lever wins, by 16% and 20% respectively.
- This split between scan and accumulation is a reading of the three numbers, not a measurement by parts.

**Phase 6 hours.** The three arms of the draft at D512 (e2k s0, e2k s1, e16k) do 240 M tokens each, i.e. 29,296
steps.

| | e2k (x2) | e16k | Hours |
|---|---|---|---|
| Hybrid, today | 17.39 s | 38.52 s | ~597 |
| Hybrid, the best per arm (today on e2k, the lever on e16k) | 17.39 s | 30.98 s | ~535 |
| m2h | 9.26 s | 21.65 s | ~327 |
| attn (13 D/8, equal parameters) | 8.80 s | 21.62 s | ~319 |

- **Gain of the lever on the draft:** ~62 h out of ~597, i.e. 10%, all on the e16k arm (from ~313 to ~252 h).
- **On the comparison of the cores at D256** it brings the run of the hybrid from ~48 h to ~40 h of steps.
- **The lever does not change the order of the cores.** At D512 the step of the hybrid stays about double that of m2h
  (17.4 against 9.3 s on e2k), because the limit is the sequential loop in Python. The T x T block scan was tried
  in amendment 1 of the mechanism test and is 10 times slower.
- **The 2x is recovered with a core that does not run the scan in sequence** (SSD of m2h), not with memory. It is the
  question of [F6_CORES_PROTOCOL](F6_CORES_PROTOCOL.md).

**Use.** The f6 recipe turns the lever on for the hybrid (`sc6_cores.apply_core`). In phase 6 the fastest mode is
chosen per arm: it is the hours rule in the verdict (`sc6_verdict.phase6_hours`).
