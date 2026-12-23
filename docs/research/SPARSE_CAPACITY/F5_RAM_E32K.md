# F5: the host RAM of e32k, the cause

2026-12-07. First item of phase 5 of the [plan](PLAN.md) (question **D-M**). In phase 4 the e32k trainer took much more
than the 25.8 GB of estimated state, and the committed memory grew by about 1 GB per hour. Here is why, and how much
RAM is really needed.

**Tool.** `benchmarks/sparse_capacity/sc4_memprof.py` rebuilds e32k like `sc4_train.py`, loads the final checkpoint
and does:
- 150 training steps;
- a curve (expert use, val, readings);
- a save to a test path;
- another 60 steps, and then 60 with the host skipped.

At each stage it records the process counters (private committed memory and working set), the committed regions per
allocation, the threads and the torch allocators. Data: `results/sparse_capacity/f5_memprof_{legacy,new,first_legacy}.jsonl` and `f5_equiv.log`.

## 1. The two causes, fixed without changing the math (`9e0bf4b`)

1. **A new thread at every step.**
   - The phase 4 host update started in a new `threading.Thread` at every step.
   - The kernel is in OpenMP (MinGW's libgomp), which creates a pool of 5 workers for each new calling thread and does
     not free it when that thread ends.
   - With the phase 4 update the profile measures, per step, +4.99 threads and +2.75 MB of committed memory. At
     ~9.3 s per step that is about 1.1 GB per hour: it is the growth observed in the run.
   - With a single thread that lives for the whole run: 37 fixed threads, +0.05 MB per step (noise).
   - With the host skipped the growth disappears even with the old update (0.03 MB per step): the leak is in the call
     to the kernel.
2. **Loading the checkpoint.**
   - A plain `torch.load` leaves +21.8 GB committed after it returns, a little more than the file size (19.4 GB).
     It is memory that the allocator keeps to reuse it.
   - With `mmap=True` the file is mapped: the peak is transient and after loading +0.04 GB remain.
   - e32k in phase 4 was never resumed, so this cause was not present in its run. It weighs on every resume.

**Equivalence of the fix** (`f5_equiv.log`): EQUIV PASS 13/13. The pipelined update is bit-for-bit equal to the
synchronous one over 30 steps, and the resume from checkpoint is bit-for-bit equal.

## 2. Where the memory of e32k goes, fixed

Bank of 1.61 G weights. Steady-state values, after 150 steps:

| Item | Committed (GB) | Explanation |
|---|---|---|
| Process, CUDA, libraries | 1.6 | Before the model is built |
| Masters, AdamW moments (12 B per weight) | 19.6 | 19.3 expected; 9 allocations of 2-2.6 GB |
| Pinned gradients (4 B per weight) | 6.4 | 24 allocations of 256 MiB, exact |
| Pinned codes and scales on the host | 1.9 | 0.69 expected: the pinned allocator rounds up the ~17 MB blocks |
| Small allocations (1-64 MB) | 1.5 | Temporaries of the construction, core parameters |
| Reserved GPU memory (WDDM) | 14.7 | Windows counts it in the committed memory, but it does not take RAM |
| **Total committed** | **46.9** | Flat for 270 steps, a curve and a save |

- **Resident (working set):** between 27.3 and 31.6 GB at steady state. The rest of the committed memory is the GPU's.
- **The data** (4.6 GB) are a mapped file: they are not private memory.
- **The curve** adds 0.03 GB, **the save** nothing (118 s).
- **The peak** is at resume: 46.6 GB resident and 50.7 committed for a moment. They are the pages of the mapped
  checkpoint (19.4 GB). They are pages of a file, which the system can drop under pressure, but this was not tested
  on a machine with little RAM.

**The phase 4 run, recomputed with the two causes.** 46.9 GB at the start plus 2.75 MB per step give ~107 GB committed
around step 22,000 and ~127 GB at the end. Part of the lost pages stays resident: in the profile with the old update,
the working set rises by 7 MB per step until the system trims it.

## 3. How much RAM is needed

Resident ≈ 3.6 GB fixed + 17.4 B per bank weight (16 B state, codes and rounding). The committed memory adds ~15 GB
for the reserved GPU memory. The Windows limit (RAM plus paging file) must cover it, but the RAM does not have to.

| Case | Resident at steady state | Peak at resume | Committed |
|---|---|---|---|
| e32k (1.61 G weights, state 25.8 GB) | ~32 GB | ~47 GB (file pages) | ~47 GB |
| Bank with 40 GB of state (2.5 G weights) | ~47 GB, estimated | ~77 GB, estimated | ~62 GB, estimated |
| The largest bank in 40 GB of RAM | 2.1 G weights, ~33 GB of state, estimated, with no margin for the system | | |

The estimated rows scale linearly the bank items measured in e32k; they were not measured.

## 4. What remains

- **In phase 5** training uses the fixed update and the mapped loading.
- A RAM number goes into a public document only with this page next to it.
- **An unused lever:** the resume could load the checkpoint tensor by tensor. It would remove the peak, which however
  is made of pages of a file and does not block a run.
