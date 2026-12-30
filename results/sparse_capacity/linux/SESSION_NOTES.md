# Linux session notes (F6_LINUX)

This is the operational log of the Linux sessions. It follows the operational page, which is kept outside the
repository, and [F6_LINUX](../../../docs/research/SPARSE_CAPACITY/F6_LINUX.md). Times are local (CET). The notes are
written as the work goes on. They record what was done and what was checked, and draw no conclusions.

## System, as installed (2026-12-30)

- Ubuntu 24.04.5 LTS, kernel `7.0.0-56-generic` (HWE). It is the only kernel installed.
- Secure Boot: enabled (`mokutil --sb-state`).
- GPU: NVIDIA GeForce RTX 3060, 12288 MiB, VGA function `0000:0a:00.0`.
  - Its id is `10de:2487`, the GA104 version of the card. The card in issue #193 was `10de:2504`, the GA106 LHR.
  - The audio function is `0000:0a:00.1` (`10de:228b`).
- NVIDIA driver: 620.85.02 with the **open** kernel modules (`nvidia-driver-620-open`).
  - The modules are the prebuilt `linux-modules-nvidia-620-open-7.0.0-56-generic`, signed by "Canonical Ltd. Kernel
    Module Signing". They are not DKMS.
  - The Ubuntu installer put the driver in, and it has not been changed.
- RAM: 78 GB total (`free -g`). Python: 3.12.3 (system).
- gpu-unlock: not cloned yet.

The disks were identified by UUID. The last 8 characters are the serial that Windows shows:

| Disk | Device | Link, model | UUID ends in | Mount |
|---|---|---|---|---|
| D: | `sdc1` | usb, Seagate Basic | `96F8C103` | `/mnt/d`, rw |
| E: | `sda2` | sata, HUH728080ALE601 | `D01FCB40` | `/mnt/e`, ro |
| G: | `sdb2` | sata, ST8000VX0022-2EJ112 | `90A15486` | not mounted |

## Changes, in order (command, how to undo)

1. **2026-12-30 15:29: packages.**
   - Command: `sudo apt install python3.12-venv python3.12-dev build-essential git ntfs-3g`.
   - Result: 48 packages installed and 17 upgraded, the same as the simulation (`apt-get -s`) run before. ntfs-3g
     was already installed.
   - Why the upgrades: the `-dev` packages need the exact versions of their libraries, so apt upgraded those too. None
     of the 17 is a kernel, NVIDIA, firmware, shim or GRUB package. All 17 come from noble-security.
   - Upgraded:
     - `dpkg` 1.22.6ubuntu6.6 -> 6.7;
     - `python3.12`, `python3.12-minimal`, `libpython3.12t64`, `libpython3.12-stdlib`, `libpython3.12-minimal`:
       3.12.3-1ubuntu0.17 -> 0.19;
     - `libstdc++6`, `libgcc-s1`, `libgomp1`, `libatomic1`, `gcc-14-base`: 14.2.0-4ubuntu2~24.04.1 -> .2;
     - `cpp-13`, `cpp-13-x86-64-linux-gnu`, `gcc-13-base`: 13.3.0-6ubuntu2~24.04.1 -> .2;
     - `zlib1g` 1:1.3.dfsg-3.1ubuntu2.2 -> 2.3;
     - `libexpat1` 2.6.1-2ubuntu0.4 -> 0.10;
     - `python3-pkg-resources` 68.1.2-2ubuntu1.2 -> 1.3.
   - Afterwards: gcc 13.3.0, GNU Make 4.3, git 2.43.0, `venv` and `Python.h` are present. Kernel and driver are
     unchanged.
   - Undo: `sudo apt remove python3.12-venv python3.12-dev build-essential git`. The 17 upgrades cannot be undone,
     because the old versions are no longer in the archive.
2. **15:34: trial mount.**
   - Commands:
     - `udisksctl unmount -b /dev/sdc1` (GNOME had mounted D: under `/media/<user>/` with ntfs3);
     - `sudo cp /etc/fstab /etc/fstab.pre-sc6`;
     - `sudo mkdir -p /mnt/d /mnt/e`;
     - `sudo mount -t ntfs-3g -o rw,uid=1000,gid=1000,windows_names UUID=<D:> /mnt/d`;
     - `sudo mount -t ntfs-3g -o ro,uid=1000,gid=1000 UUID=<E:> /mnt/e`.
   - Result: the volumes were neither hibernated nor dirty, and both mounted.
   - Undo: `sudo umount /mnt/d /mnt/e`.
3. **15:35: fstab.**
   - Command: two lines appended to `/etc/fstab`, after a comment line:
     - `UUID=<D:>  /mnt/d  ntfs-3g  rw,uid=1000,gid=1000,windows_names,nofail  0  0`;
     - `UUID=<E:>  /mnt/e  ntfs-3g  ro,uid=1000,gid=1000,nofail  0  0`.

     Then `sudo findmnt --verify`, which reported 0 parse errors and 0 errors. The warnings are about the FUSE type
     `ntfs-3g` and the existing `/swap.img`. Then `sudo umount /mnt/d /mnt/e && sudo mount -a`.
   - Check (par. 6): `/mnt/d` is rw and `/mnt/e` is ro. A file can be created and removed in
     `results/sparse_capacity/`, and E: refuses writes. `diff /etc/fstab.pre-sc6 /etc/fstab` shows only the 3 added
     lines.
   - Undo: `sudo cp /etc/fstab.pre-sc6 /etc/fstab && sudo umount /mnt/d /mnt/e`.
4. **15:38: automatic updates suspended.**
   - Command: `sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer && sudo snap refresh --hold=48h`.
   - Result: both timers are inactive. Snap refresh is held until 2027-01-01 15:38.
   - The stop of the timers lasts only until the next boot. It must be repeated after the cold boot of the `unlock`
     session.
   - Undo: `sudo systemctl start apt-daily.timer apt-daily-upgrade.timer && sudo snap refresh --unhold`.

## Checks

- `pgrep -a 'apt|dpkg|unattended|packagekit'`:
  - Before the changes, the only match was `unattended-upgrade-shutdown --wait-for-signal`. That is the idle helper
    that waits for shutdown; `InstallOnShutdown` is off. By decision of the user, the check counts as passed when this
    is the only match, and the service is not stopped.
  - After the apt install, `packagekitd` ran for a few minutes and exited by itself (it was gone at 15:36).
- unattended-upgrades on 2026-12-30: one run at boot, which stopped because the connection was metered. No automatic
  install has happened since the installation (`/var/log/dpkg.log`).

## Decisions taken with the user

- The `pgrep` check counts as passed when the idle `unattended-upgrade-shutdown` is the only match (see Checks).
- The 17 upgrades that the par. 4 apt install pulls in were accepted.
- The user confirmed two things before the first change:
  - a recent backup of `D:\_THINGS` exists;
  - the worktree was clean at `3c5bc4b` when Windows was left. This cannot be checked from Linux, which runs no git;
    the sha256 values in `info.json` identify the code.

## Sessions

- `stock`: launched by the user on 2026-12-30 at 15:39, under `gnome-session-inhibit` and `systemd-inhibit` (the
  `sc6` inhibitor was checked as active, sleep:idle, block). First launch: the venv is created in `~/.venvs/sc6`.
  - Venv: torch 2.10.0+cu128 (CUDA 12.8), triton 3.6.0, mamba-ssm 2.3.2.post1, causal-conv1d 1.7.0, numpy 2.6.0,
    transformers 5.27.1.
  - Log: `run_20261230_1550.log`. `LABEL stock` was reported with the module not loaded, no targets in the command
    line and no `unlocked` line. `info.json` has kernel `7.0.0-56-generic` and driver `620.85.02`.
  - `matmul`: `BF16 27.2 TFLOPS: consistent with stock`.
  - **Anomaly, parity stage (15:5x):** both processes `--parity-one hybrid` (`hybrid_run0.json`, `hybrid_run1.json`)
    stopped with a CUDA OOM, and no file was written. The stage went on with `attn`. Exact text (the same for both
    runs):
    ```
    File ".../benchmarks/sparse_capacity/sc6_linux.py", line 131, in parity_run
      r = S4.train_step(m, opt, hws, xy, 2048, i, 1000, mb=16); m.updater.wait(); torch.cuda.synchronize()
    File ".../benchmarks/sparse_capacity/sc4_train.py", line 141, in train_step
      (full / accum).backward(); tot += float(loss.detach()) / accum
    torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.50 GiB. GPU 0 has a total capacity of 11.65 GiB of
    which 95.31 MiB is free. Process 8633 has 148.00 MiB memory in use. Including non-PyTorch memory, this process has
    11.21 GiB memory in use. Of the allocated memory 8.38 GiB is allocated by PyTorch, and 2.64 GiB is reserved by
    PyTorch but unallocated. If reserved but unallocated memory is large try setting
    PYTORCH_ALLOC_CONF=expandable_segments:True to avoid fragmentation.
    ```
    - The process named in the message, 8633, is the parent `sc6_linux.py`. It keeps 148 MiB, its CUDA context from
      the matmul stage.
    - GPU memory of the desktop shortly after: Xorg 105 MiB, gnome-shell 21 MiB, firefox 31 MiB.
    - The code was not changed. The run was left going: a missing parity file is retried at the next launch of the
      same command.
  - Parity, rest of the stage: `attn_run0/1.json` and `m2h_run0/1.json` were written (15:51-15:53), and so was
    `scan_levers.json` (15:55), which has no `error` entries. The stage `time` started at 15:55.
  - `time`: 27 rows, none with `error`. It ended at about 17:35, and `time6` started.
  - **Anomaly, rows without a measure.** Two rows have no `error` key, but every micro-batch is `"OOM"`
    (`mb16`, `mb8`, `mb4`, `mb2` and `mb1`), so `best_mb` is `null` and there is no step time:
    - `time.json`: `d512_e16k`, `hybrid`, lever 0 (`today`);
    - `time6.json`: `d512_e16k`, `hybrid`, lever 2, `bank_lever` 2. Its `bank_path_seen` is `["kernel"]`.

    The stage resumes only rows that have an `error` key (`done = ... if "error" not in r`). As the code stands,
    these two rows count as done and are not retried at the next launch.
  - Other rows lose their largest micro-batch to OOM and take their `best_mb` from the smaller ones:
    - `time.json`: `d256_e2k` hybrid lever 0 (mb16 and mb8 OOM, best 4); `d512_e2k` hybrid lever 0 (mb16, mb8 and
      mb4 OOM, best 2); `d512_e16k` hybrid levers 1, 2 and 4, attn lever 3, m2h levers 0 and 3 (mb16 OOM, best 8);
    - `time6.json`: `d512_e16k` hybrid lever 2, `bank_lever` 0 (mb16 OOM, best 8).
  - **Anomaly, host measures.** In every row of `time.json` and `time6.json`:
    - `host_mem_after` is `{"error": "module 'ctypes' has no attribute 'WinDLL'"}`;
    - `cpu_load_before` and `cpu_load_after` are `null`.

    The host RAM of the e16k rows is therefore not recorded.
  - `DONE stock` at 17:52. The run took 2 h 13 min from the launch (15:39), the venv included.
  - Checks at the end (par. 6):
    - `time6.json` has 10 rows. None has `error`, and none is `REFUSED`. Every bank row has `bank_path_seen` equal to
      the arm asked for: `today` for `bank_lever` 0, `kernel` for `bank_lever` 2. The two `hybrid_dense` rows have no
      bank. One row has no measure (see above).
    - `journalctl -b -o cat | grep -i "PM: suspend"`: empty. `journalctl -k -b -o cat | grep -i "after resume"`:
      empty. The journal was readable (1334 kernel lines in this boot).
    - Kernel and driver were the same at the end: `7.0.0-56-generic`, `620.85.02`.
    - The apt timers were still inactive. `pgrep` matched only the idle `unattended-upgrade-shutdown`.
  - Files: `stock/info.json`, `matmul.json`, `parity/` (attn and m2h runs 0 and 1, `scan_levers.json`; no hybrid
    runs), `time.json` (27 rows), `time6.json` (10 rows).

## Open items for the Windows session (facts, not conclusions)

1. Parity `hybrid` at D256 (`mb=16`): CUDA OOM in both processes. No `hybrid_run0/1.json` was written; the next
   launch retries them.
2. `d512_e16k` `hybrid`: every micro-batch is OOM in `time.json` (lever 0) and in `time6.json` (lever 2,
   `bank_lever` 2). These rows have no `error` key, so the next launch does not retry them.
3. `host_mem_after` fails on Linux (`ctypes ... WinDLL`) in every row, and `cpu_load_*` is `null`.
4. Par. 5 (gpu-unlock) has not been started.
- `unlock`: not started.

## Still installed / changed

- The packages of change 1.
- The two fstab lines and `/etc/fstab.pre-sc6`.
- The mount points `/mnt/d` and `/mnt/e`.
- The apt timers are stopped until the next boot. Snap refresh is held until 2027-01-01 15:38.
