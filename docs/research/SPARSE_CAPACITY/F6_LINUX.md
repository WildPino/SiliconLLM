# F6: the step levers in a Linux session (page to be approved before any system change)

2026-12-22. For the choice of the phase 6 core ([F6_CORES_EM1](F6_CORES_EM1.md)): phase 6 hours and tokens per month
per core, with the levers that do not exist on Windows. Next to it is [F6_SCAN_KERNEL](F6_SCAN_KERNEL.md), which covers
the fused kernel on Windows.

**Status:** scripts ready, nothing run. **No system change** (installation of gpu-unlock, kernel command line,
Windows settings) until this page is approved.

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
