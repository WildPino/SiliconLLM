# S3G run note: the trainer's GPU memory guard, measured (2026-12-14)

Not a change to the protocol: the guard is code only and the protocol never named it. Recorded here because it stopped the chain.

## What happened

`s3g_train.py` stopped every arm whose peak reserved GPU memory passed `GPU_MAX_GB = 11.5`, a value set without a GPU
measurement (the smoke ran on the CPU). At 14:30 the chain's pick stopped at the first step of `pick_m2v` with
"GPU peak reserved 18.64 GB over 11.5". The peak counter was reset after the held-out evaluation without emptying the
allocator's cache, so it also counted blocks the evaluation had left. Nothing was trained; the bookings row was closed.

## The measurement

`benchmarks/stage3/s3g_memdiag.py` ran the trainer itself on the RTX 3060 (12.0 GB), with the guard off and the held-out
evaluation stubbed out, the cache emptied before the counter: 4 steps of m2v, then 4 of codes at LC 3e-3, 12,649
positions each (`results/s3g_memdiag.json`).

| arm | s/step | peak reserved (GB) | peak allocated (GB) |
|---|---|---|---|
| m2v | 33.4 | 16.46 | 12.43 |
| codes | 40.8 | 18.65 | 14.62 |

Both pass the card's 12 GB: the driver spills to shared system memory. S2N's e2e_rowx ran on the same card with the same
trainer at about 33 s/step (454 steps, 15,110 s) and never recorded its memory; m2v's 33.4 s/step here says it ran in the
same regime. The protocol's GPU hours were sized on that rate.

## The change

- `GPU_MAX_GB = 21.5`, 15% over the largest measured peak (codes). It now catches a runaway, not the spill S2N already ran in.
  This value was wrong too; see "Second stop" below.
- `torch.cuda.empty_cache()` before the counter is reset, after the evaluation before training and after the mid-run
  evaluation at the pick's length, so the peak reads training only.

## Second stop (19:21) and the faithful measurement

Relaunched at 18:46 on e5bd3e3, the pick stopped again in `pick_m2v` at 23.25 GB over 21.5, about half an hour in. The first
measurement had stubbed out the held-out evaluation, so it had not measured the real path. `benchmarks/stage3/s3g_memdiag_real.py`
ran it with the evaluation on, 9 steps per arm, reading memory after the counter's reset and at every step
(`results/s3g_memdiag_real.json`):

| arm | s/step | after the evaluation, allocated | peak reserved, steps 2-9 | peak allocated |
|---|---|---|---|---|
| m2v | 36.3 | 0.66 GB | 16.44-16.45 GB | 12.44 GB |
| codes | 41.9 | 2.13 GB | 17.60 GB | 14.62 GB |

The evaluation leaves nothing behind, and nine steps stay flat. The 23.25 GB came from a later batch: the peak depends on
the data (the packed sequences differ in their documents), and nine steps do not bound it. So the guard is now a cap on
the spill, not a forecast of the peak: `GPU_MAX_GB = 30.0` keeps the shared memory the driver takes under 18 GB of the
machine's 80 GB of RAM, and the chain's booking row says so. The stop message now names the step, and the trainer keeps
logging the peak at every checkpoint (25 steps).

## Third stop (2026-12-15 17:15): the guard is removed

On 3c6ff81 the pick, the planted control, m2v and its export ran through, with peaks of 23.3-25.5 GB reserved. m2v2, the
second data order, reached 30.36 GB at step 40 and stopped on the 30 GB cap. Each data order meets its own batches, so no
fixed number set ahead bounds the peak, and every number set so far was crossed. The guard was never part of the
protocol, so it is removed (`GPU_MAX_GB = None`): the driver's own limit on shared memory (half the RAM) stays, the peak is
logged at every checkpoint and kept in each result, and the booking row states what has been seen. m2v2 resumes from its
step-25 checkpoint.

## Effect on the cost

At 3,162 positions per step: the pick about 2.0 h (m2v 47 steps at 33 s, three codes runs at 41 s), the planted control
about 1.1 h, codes to 1.5 M about 5.4 h (protocol about 5 h), m2v and m2v2 about 4.4 h each. About 17.3 h of GPU against
the registered 17 h. No arm, input, LC or gate changes.

The trainer imports `benchmarks/stage2/s2n_train.py` from the working copy, which holds S2N amendment 2's code uncommitted.
That diff only adds arms (e2e_rowx16/16c), `TEACH_X`, `split_x`, a `cool_from` branch and moves `lr_at`; the arms S3G uses
run the same code.
