# F6: the step levers in a Linux session (page to be approved before any system change)

2026-12-22. For the choice of the phase 6 core ([F6_CORES_EM1](F6_CORES_EM1.md)): phase 6 hours and tokens per month
per core, with the levers that do not exist on Windows. Next to it is [F6_SCAN_KERNEL](F6_SCAN_KERNEL.md), which covers
the fused kernel on Windows.

**Status:** done. The `stock` session ran on 2026-12-30, again after amendment 1 (at the end), and the `unlock`
session ran on 2026-12-31. The result is at the end of this page.

## The levers, each on its own

| Lever | What it is (from the sources read) | Where it acts in our step |
|---|---|---|
| **gpu-unlock** (Zagitta/gpu-unlock) | Linux kernel module, "neither a UEFI application nor a patched NVIDIA driver": at boot, before the driver, it writes the speed selectors ("SS0 `0x88888888` ... full BF16 rate"), then an FLR. Linux only. Ampere "Stable, 100+ user reports". Issue #193 (3060 12 GB LHR, 10de:2504, driver 580.178.04): BF16 23.93 -> 44.39 TFLOPS (+85.5%), FP16 +86.4%, TF32 +91.0%, FP32 as a control +4.0%. The author: "Outputs are bit-identical before and after; only the speed changes", without a test | The matmuls under bf16 autocast (FP32 accumulation): projections, attention, MLP, bank. Not the Mamba-1 scan, which is elementwise in fp32 |
| **mamba_ssm** (state-spaces/mamba 2.3.2.post1) | `selective_scan_fn` CUDA. "Core requirements: Linux"; wheel `cu12torch2.10 ... cp312 linux_x86_64` published (with causal-conv1d 1.7.0) | The scan of the hybrid (same math as today: `selective_scan_ref` has the same discretization) |
| **torch.compile** | Inductor with Triton (on Linux in the torch wheel) | The mixers of all three cores; for the hybrid, the scan compiled in blocks of 64 steps |
| fused scan in Triton (`sc6_scan_triton.py`) | Written here, parity in [F6_SCAN_KERNEL](F6_SCAN_KERNEL.md) | The scan of the hybrid |
| chunked lever | [F6_SCAN_LEVER](F6_SCAN_LEVER.md) | The scan of the hybrid |

## What the script measures

`benchmarks/sparse_capacity/sc6_linux_setup.sh` prepares a venv in `$HOME/.venvs/sc6`:
- torch 2.10.0 cu128 and the two wheels of mamba_ssm and causal-conv1d;
- nothing in the system.

Then it launches `sc6_linux.py`, which writes everything to `results/sparse_capacity/linux/<stock|unlock>/` on the shared
disk. Each stage resumes from where it stopped.

1. **info:**
   - driver, clocks, power limit, versions;
   - the kernel command line and the state of the `gpu_unlock` module (`/sys/module`, `journalctl -k`), which give
     the label of the boot.
2. **matmul:** GEMM 8192^3 in FP16, BF16, TF32 and FP32 (3 warmup, median of 5), as in issue #193. It says whether
   the unlock is active and how much it gives on this card.
3. **parity** (the check of the unlock):
   - 20 training steps of each core at D256, with fixed seed and data;
   - for each step, exact losses in hexadecimal and sha256 of all the parameters;
   - two processes per boot: the floor of the same boot.
   - The report compares the two boots bit for bit. If two processes of the same boot already differ, the comparison
     between the boots is read against that floor.
   - Scan levers against today's scan, on an SSMBlock D256 (the same test as on Windows: fp32 within 1e-5, bf16 within
     the floor of the lever):
     - fused Triton;
     - mamba_ssm;
     - compile.
4. **times:** the step of 16 x 512 tokens (`sc6_time.one`, the same as on Windows) for each core and lever:
   - hybrid: today, chunked, Triton, compile, mamba_ssm;
   - attn and m2h: today, compile;
   - at D256 e2k, D512 e2k and D512 e16k (bank on the host, ~60 GB of RAM).
5. **report** (`--report`, after the two boots):
   - the phase 6 hours on the three arms of the draft: 29,296 x (2 t_e2k + t_e16k);
   - the tokens per month per core and lever, at D512 e2k and e16k;
   - the bit-for-bit identity between the boots.

## Procedure

**0. Requirements of the Linux session.**
- The proprietary NVIDIA driver of the distribution, `gcc`, `python3.12` or `uv`.
- Disks D: and E: mounted read-write. If Windows has fast startup or hibernation, NTFS is mounted read-only
  and the script stops. Turning off fast startup is a system change: you decide.

**1. Boot without the unlock (`stock`):**

```
bash benchmarks/sparse_capacity/sc6_linux_setup.sh
```

About 4-5 h: e16k, compile and the phase 6 step (`time6`, added on 2026-12-29 with the bank kernel) are the long
pieces. The operational page for the Linux session is outside the repository; it has the user run every command that
needs sudo, and the run under `gnome-session-inhibit` and `systemd-inhibit` (no suspend), with E: read-only.

**2. Only after the go-ahead on this page, the unlock.** The commands are those of the gpu-unlock README:
- `git clone https://github.com/Zagitta/gpu-unlock`, `cd gpu-unlock`, `make install`;
- `gpu_unlock.targets=<the 3060's PCI address>` in the kernel command line (the address, not `all`, so that only that
  card is touched);
- reboot, then the check with `journalctl -k -b | grep gpu_unlock`.

After that, from a powered-off PC (a card already initialised by a driver is refused, README), the same command as in
point 1 (~4-5 h). The label `unlock` needs the module loaded, the targets on the command line and the kernel's
`gpu_unlock: unlocked` line; with only part of the three the script stops. After the matmul stage, BF16 must be above
35 TFLOPS in `unlock` and below 30 in `stock` (issue #193: 44.39 and 23.93), or the script stops. After the session the
PC is powered off, not restarted, before Windows.

**3. The report:**

```
bash benchmarks/sparse_capacity/sc6_linux_setup.sh --report
```

**To go back** (from the README): remove `gpu_unlock.targets=` from the command line; uninstalling the package
removes the module and the initramfs drop-in.

**Risks declared by the author:**
- the module is out of tree and "taints kernel";
- if the firmware does not stop, "Power off before trying again";
- damage to the GPU "very unlikely", with throttling and power management intact.

Warranty and Secure Boot are not covered in the README. In issue #193 the same card works, with Secure Boot on and the
module signed with one's own MOK key.

## What it removes

- **Different versions.** Torch is 2.10 on Linux against 2.11 on Windows. Each lever is compared with today's scan in
  the same Linux boot, not with the Windows numbers.
- **Quality.** The parity is 20 steps, not a run: it says whether the unlock changes the numbers, not whether it changes
  the result.
- **The compile** takes only the mixers, not bank, router and head. It is the part that separates the cores.
- **Combinations.** The levers are measured one at a time. In the `unlock` boot each lever is measured on top of the
  unlock, and the best combination per core comes out of the report.
- **The tokens per month** are those of the training step at the sizes of the draft (D512 e2k and e16k), not of a final
  size, which is not fixed.
- **Indicative times.** The PC is dedicated to the session, but it is not a controlled benchmark.

## Amendment 1 (2026-12-30, after the first `stock` session)

**The session:** 2026-12-30, 15:39-17:52.
- Kernel `7.0.0-56-generic`, driver 620.85.02 with the open modules, torch 2.10.0+cu128, triton 3.6.0.
- Matmul BF16 at 27.2 TFLOPS.
- Files in `results/sparse_capacity/linux/stock/`, the session's notes in `../SESSION_NOTES.md`.
- Where a row ran on both systems, the peak GPU memory equals the Windows one to 0.01 GB, and the step is within 1-6%.
  - D384 e2k with the bank kernel: 1.736 s, against 1.757 s on Windows.
  - D512 e2k with the bank kernel: 2.917 s, against 2.949 s.
  - D384 without a bank: 0.758 s, against 0.755 s.

**Three defects:**
1. **The parent process held ~4 GB of the card.** The scan-lever test of the parity stage ran inside `sc6_linux.py`.
   Its allocator kept the memory for the rest of the session: on Windows, one `block_parity` leaves 4.01 GB
   reserved. Every later row ran in a child process with ~4 GB less.
   - At D512 e16k the reserved memory of the rows stops at 7.9 GB, where Windows reaches 10-12 GB.
   - The hybrid with the bank kernel at D512 e16k is OOM at every micro-batch. On Windows it ran at 16: 7.20 s, 8.59 GB.
   - The rows that fit are not affected in their peak.
2. **The hybrid's parity at micro-batch 16 does not fit.** At D256, today's loop needs more than 12 GB; on Windows too,
   the best micro-batch of the time cell is 8. No file was written.
3. **Host memory and CPU load were not recorded on Linux.** The counters use Windows calls.

**Changes:**
- **`sc6_linux.py`:**
  - the process touches no GPU: info, matmul and the scan levers run in child processes, like the parity and the time
    rows;
  - the hybrid's parity runs at micro-batch 8 (peak 6.79 GB on Windows), and attn and m2h stay at 16;
  - `--fresh-times` keeps a label's `time.json` and `time6.json` as `*_v1.json` and measures them again;
  - a warning is printed if, after the build, the context and other processes hold more than 1.5 GB.
- **`sc6_time.py`:**
  - every row records the card after the build (`gpu_after_build`: free, total, reserved, allocated, and the rest);
  - every OOM is recorded with its message (`mbN_oom`);
  - a row that is OOM at every micro-batch has an `error`, so the stage measures it again;
  - host memory and CPU load are read from `/proc` on Linux.
- **`sc6_linux_setup.sh`:** passes its options on to `sc6_linux.py`.

**Checked on Windows:**
- a time row: 0.755 s, as before, with the new fields;
- an OOM forced at every micro-batch: the row has the `error` and the five messages;
- the hybrid's parity at 8: 20 steps in 2 min;
- matmul and the scan levers in child processes;
- the `/proc` readers on test files.

**What changes in the procedure:**
- The `stock` session runs again, before gpu-unlock, with `--fresh-times`: the hybrid's parity (two processes), then
  time and time6 (~2 h).
- The `stock`/`unlock` comparison uses these measures. The first measures stay as `*_v1.json` and are not compared.
- attn and m2h keep their parity files of the first session: they ran before the scan-lever test.

## Result (2026-12-31)

**Sessions:**
- `stock` again on 2026-12-30, 21:06-23:02, at `e22bfbb`;
- `unlock` on 2026-12-31, 01:17-03:18, the same 88 sources;
- both on kernel `7.0.0-56-generic` with driver 620.85.02; gpu-unlock at commit `7eb51bc` (2.0.0).

The notes are in `results/sparse_capacity/linux/SESSION_NOTES.md`, and the reading in `report.json`. No row has an
error, no row is OOM at every micro-batch, and after the build the context and other processes hold at most 0.33 GB.

| | stock | unlock |
|---|---|---|
| GEMM 8192^3, BF16 / FP16 / TF32 / FP32 (TFLOPS) | 27.2 / 25.0 / 13.4 / 9.5 | 49.7 / 47.8 / 24.2 / 9.5 |
| Step, 37 rows of time and time6, unlock/stock | | 0.991 to 1.007 |
| D384 e2k with the bank kernel / e16k / without a bank (s) | 1.736 / 4.327 / 0.751 | 1.742 / 4.342 / 0.747 |
| D512 e2k with the bank kernel / e16k / without a bank (s) | 2.905 / 7.031 / 1.320 | 2.903 / 7.027 / 1.307 |
| Phase 6 tokens per arm in 4 weeks, bank kernel, D384 / D512 | 2.08 G / 1.26 G | 2.07 G / 1.26 G |
| Parity, 20 steps of each core: same boot / across boots | identical | identical |

**What it says:**
- **The unlock does what it claims on the GEMM** (BF16 x1.83) **and changes the numbers nowhere,** but it does not move
  our training step. The step does not wait on the tensor cores at these sizes. At D384 without a bank, a step does
  about 6 x 28.9 M parameters x 8,192 tokens = 1.4 TFLOP, ~0.05 s at 27 TFLOPS, out of 0.75 s (an estimate, not
  a profile).
- **The Linux-only levers move the step by at most 3%:**
  - mamba_ssm for the hybrid's scan: 8.884 s against 8.997 s for the fused Triton scan at D512 e2k (-1.3%);
  - torch.compile for attn and m2h: -2.5% and -3.2%.
- **Linux against Windows,** at the same rows: 1-2% faster. D384 e2k with the kernel runs at 1.736 s against 1.757 s,
  D512 at 2.905 s against 2.949 s, and the tokens per arm are 2.08 and 1.26 G against 2.03 and 1.24 G.

**Recommendation:** phase 6 runs on Windows, with the tokens per arm of [F6_BANK_KERNEL](F6_BANK_KERNEL.md) §6 (D384
2.03 G, D512 1.24 G). Linux and the unlock add at most a few percent. On Windows the launch, the bookings and the
chains are already tested.

**What would refute it:** a phase 6 step that, at the size chosen, waits on the matmuls, for example with a larger
batch or a wider core. That shows up as a step that falls with the unlock by more than 10%.
