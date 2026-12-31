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

---

# Session 1b: `stock` again (F6_LINUX, amendment 1)

## Checks before the launch (par. 6b.1, 2026-12-30, boot of 20:59)

- Kernel `7.0.0-56-generic` and driver `620.85.02`, the same as the first session.
- `/mnt/d` is rw and `/mnt/e` is ro, both mounted from fstab at boot. `/sys/module/gpu_unlock` does not exist.
- The venv `~/.venvs/sc6` from the first session is present.
- sha256 of the sources with CR removed: `sc6_linux.py` `9abda436b6d2f38a`, `sc6_time.py` `e27d4385149c55a0`,
  `sc6_linux_setup.sh` `9f5e9f10e2ca44fe`. These are the values of commit `e22bfbb`.
- No package was installed, upgraded or removed after the end of the first session (`/var/log/dpkg.log`). Snap
  refresh is still held until 2027-01-01 15:38.
- The apt timers were active again after the boot (next `apt-daily` at 00:12), as expected.
- `pgrep -a 'apt|dpkg|unattended|packagekit'`: the idle `unattended-upgrade-shutdown`, plus `packagekitd`, which
  gnome-shell had activated at login (20:59).
- Clock: Linux is NTP-synchronised and keeps the RTC in UTC. The files changed on Windows have times from 19:38 to
  19:50, but the previous Linux boot ran until 20:21:57. The Windows clock was therefore about 1 h behind during that
  Windows session.
- `packagekitd` exited by itself at 21:05:29.

## Changes

1. **21:06: automatic updates suspended (par. 6b.2).**
   - Command: `sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer`.
   - Result: both timers are inactive. `pgrep` then matched only the idle `unattended-upgrade-shutdown`.
   - Undo: `sudo systemctl start apt-daily.timer apt-daily-upgrade.timer`.

## Run

- Launched by the user at 21:06 with `--fresh-times`, under both inhibitors. The `sc6` inhibitor was active
  (sleep:idle, block).
- Log: `run_20261230_2106.log`.
  - It starts with `LABEL stock` (module not loaded, no targets, no `unlocked` line), then
    `kept time.json as time_v1.json` and `kept time6.json as time6_v1.json`.
  - `info_rerun_20261230_210652.json` has kernel `7.0.0-56-generic` and driver `620.85.02`. Its sha256 values for
    `sc6_linux.py`, `sc6_time.py` and `sc6_linux_setup.sh` match the ones checked before the launch.
- `matmul` (rewritten): `BF16 27.2 TFLOPS: consistent with stock`, against 27.2 in the first session.
- `parity`: `hybrid_run0.json` (21:08) and `hybrid_run1.json` (21:10) were written, both with `mb` 8. Between the two
  runs, `losses_hex` and `params_sha256` are identical, so the floor of this boot is zero for `hybrid`. The other parity
  files of the first session were kept as they were.
- `time`: 27 rows, ended at 22:43. `time6`: 10 rows. `DONE stock` at 23:01:54, so the run took 1 h 56 min.
- The log was followed live until 22:07. The checks below were made on the files at 00:52 on 2026-12-31.

## Checks (par. 6b.4)

- The log has no `WARNING` line, no `REFUSED` and no `Traceback`.
- `time.json` (27 rows) and `time6.json` (10 rows) have the same result in every row:
  - no `error`;
  - `best_mb` is set;
  - `gpu_after_build.other_gb` is below 1.5 (largest value 0.327 in `time.json`, 0.291 in `time6.json`);
  - `host_mem_after` has no `error`;
  - `cpu_load_before` and `cpu_load_after` are not null;
  - no row reports `OOM at every micro-batch`.
- `time6.json`: every bank row has `bank_path_seen` equal to the arm asked for (`today` for `bank_lever` 0, `kernel`
  for `bank_lever` 2).
- `time6.json`, `d512_e16k`, `bank_lever` 2: `best_mb` 16, `step_s_median` 7.0306 s, `gpu_peak_gb` 8.595.
- All `time6.json` rows (best_mb 16 in every row):

  | size | core | bank_lever | bank_path_seen | step_s_median | gpu_peak_gb |
  |---|---|---|---|---|---|
  | d384_e2k | hybrid | 0 | today | 4.6332 | 2.976 |
  | d384_e2k | hybrid | 2 | kernel | 1.7364 | 3.892 |
  | d384_e16k | hybrid | 0 | today | 10.2930 | 5.121 |
  | d384_e16k | hybrid | 2 | kernel | 4.3266 | 5.743 |
  | d512_e2k | hybrid | 0 | today | 8.8598 | 4.089 |
  | d512_e2k | hybrid | 2 | kernel | 2.9051 | 5.984 |
  | d512_e16k | hybrid | 0 | today | 20.8384 | 6.885 |
  | d512_e16k | hybrid | 2 | kernel | 7.0306 | 8.595 |
  | d384_dense | hybrid_dense | 0 | - | 0.7508 | 1.881 |
  | d512_dense | hybrid_dense | 0 | - | 1.3200 | 2.879 |

- Parity `hybrid_run0/1.json`: both exist with `mb` 8. `losses_hex` and `params_sha256` are identical between them.
- End of session (par. 6):
  - `journalctl -b -o cat | grep -i "PM: suspend"`: empty. `journalctl -k -b -o cat | grep -i "after resume"`:
    empty. The journal was readable (1330 kernel lines).
  - Kernel `7.0.0-56-generic` and driver `620.85.02` at the end.
  - The apt timers were still inactive, and no package changed after 21:00.
  - `pgrep` matched only the idle `unattended-upgrade-shutdown`. Snap refresh is held until 2027-01-01 15:38.

## Still installed / changed after session 1b

- Everything listed after the first session. The apt timers are stopped until the next boot.
- Par. 5 (gpu-unlock) has not been started.

---

# Par. 5: gpu-unlock, preparation without sudo (2026-12-31, from 00:54)

- Clone: `git clone https://github.com/Zagitta/gpu-unlock ~/src/gpu-unlock`. Commit `7eb51bc` (2026-10-28, "Merge pull
  request #250 from randomizedcoder/upstream/sparse"), `VERSION` 2.0.0.
- Support for this card: `kernel/gpu_unlock/recipes.c` lists `GA104(0x2487)`, with the family `ga10x` ("GA102/GA103/
  GA104/GA106"). The GA106 `0x2504` of issue #193 uses the same family. The entry was added in `bb1088b` (2026-10-21,
  "Add all GA102 and GA104 device ids based on user reports").
- `make -n install` on Ubuntu selects `install-deb`, which runs, in order:
  1. `sudo apt-get build-dep -y ~/src/gpu-unlock`;
  2. `make deb` (`git archive` and `xz` of the tree, `firmware/fetch_artifacts.py ~/.cache/gpu-unlock/inputs`, then
     `dpkg-buildpackage -us -uc` in `build/deb`);
  3. `sudo apt-get install -y build/deb/gpu-unlock-dkms_2.0.0_all.deb build/deb/gpu-unlock-firmware_2.0.0_all.deb`.
- `apt-get -s build-dep`: 19 new packages, no upgrade. They are m4, autoconf, autotools-dev, automake, autopoint,
  libdebhelper-perl, libtool, dh-autoreconf, libarchive-zip-perl, libsub-override-perl,
  libfile-stripnondeterminism-perl, dh-strip-nondeterminism, debugedit, dwz, gettext, intltool-debian, po-debconf,
  debhelper and dh-dkms.
- `gpu-unlock-dkms` depends on `dkms`. `apt-get -s install dkms` adds only `dkms` (3.0.11-1ubuntu13).
- The postinst of `gpu-unlock-dkms` runs `update-initramfs -u -k all`. Its postrm runs the same on removal.
- The headers `linux-headers-7.0.0-56-generic` are already installed.
- MOK: `/var/lib/shim-signed/mok/` is empty (`mokutil --test-key` reports "Failed to open"). The NVIDIA driver is not
  DKMS, so no key was ever made. The only enrolled certificate is the Canonical CA.
- NVIDIA inputs: `fetch_artifacts.py` checks only that the download is HTTPS, and the Debian path verifies no
  checksum. The RPM spec pins two sha256 values: `7e118923c7a23edc36114d63273a46e3e04e9af98695a42203e7ac2dfe9fc1dc`
  for `NVIDIA-kernel-module-source-610.43.03.tar.xz` and
  `e084451db730a6df29d3d74f655749c4d236e3c945f7d94b5205e84318fe2f90` for
  `NVIDIA-Linux-x86_64-610.43.03-no-compat32.run`. Both files were fetched in advance into
  `~/.cache/gpu-unlock/inputs` (26172192 and 344190507 bytes) and checked against these values with
  `sha256sum -c`: both `OK`.
- Package lists saved: `~/sc6_apt_manual_before.txt` (49 lines), `~/sc6_dpkg_before.txt`.

## Par. 5, changes

1. **2026-12-31 01:00: initramfs copy and `make install` (par. 5.1 and 5.3).**
   - Command: `sudo cp /boot/initrd.img-$(uname -r) /boot/initrd.img-$(uname -r).pre-unlock && cd ~/src/gpu-unlock &&
     make install`.
   - `/boot/initrd.img-7.0.0-56-generic.pre-unlock` is the old image, 81684130 bytes. The new
     `/boot/initrd.img-7.0.0-56-generic` is 172498371 bytes.
   - `dpkg.log`: 22 packages installed, none upgraded. They are the 19 build-deps listed above, `dkms`
     3.0.11-1ubuntu13, `gpu-unlock-firmware` 2.0.0 and `gpu-unlock-dkms` 2.0.0.
   - Packages marked manual against `~/sc6_apt_manual_before.txt`: debhelper, dh-dkms, gpu-unlock-dkms,
     gpu-unlock-firmware and python3.
   - `dkms status`: `gpu-unlock/2.0.0, 7.0.0-56-generic, x86_64: installed`.
   - The module is `/lib/modules/7.0.0-56-generic/updates/dkms/gpu_unlock.ko.zst`, version 2.0.0, sha512 signature.
     Its signer is "<hostname> Secure Boot Module Signature key", with sig_key `38:C0:8F:A8:...:4C:19`.
   - The initramfs contains `gpu_unlock.ko.zst`, `scripts/init-top/gpu-unlock` and
     `usr/lib/firmware/gpu-unlock/610.43.03/`.
   - MOK: DKMS created `/var/lib/shim-signed/mok/MOK.der` (927 bytes) and `MOK.priv` at 01:00. `mokutil --test-key`
     reports "is not enrolled". The enrollment request is pending in the EFI variables `MokNew` (975 bytes) and
     `MokAuth`, both written at 01:00, after the password dialog during apt.
   - The module is not loaded in this boot (`/sys/module/gpu_unlock` is absent).
   - Undo: `sudo apt remove gpu-unlock-dkms gpu-unlock-firmware` (its postrm runs `update-initramfs -u -k all`) and
     `sudo mokutil --revoke-import`. The build-deps are removed by name, only if the user wants.
2. **01:03: MOK enrollment (par. 5.2).**
   - Action: a reboot, then MOK Manager (Enroll MOK, Continue, Yes, the password, Reboot), done by the user.
   - Boot of 01:04:57: `mokutil --test-key /var/lib/shim-signed/mok/MOK.der` reports "is already enrolled", and the
     `MokNew` variable is gone. Secure Boot is still enabled.
   - `gpu_unlock` 2.0.0 was loaded from the initramfs (`/sys/module/gpu_unlock` exists). `targets` is `(null)`, since
     the command line has no `gpu_unlock.targets=` yet. The only kernel log line is
     `gpu_unlock: loading out-of-tree module taints kernel.`, and there is no "Key was rejected". `tainted` is 4096
     (out-of-tree module).
   - `nvidia-smi`: RTX 3060, 620.85.02, 12288 MiB.
   - Undo: `sudo mokutil --delete /var/lib/shim-signed/mok/MOK.der`, then a reboot and the confirmation in MOK Manager.
- GRUB before the change:
  - `/etc/default/grub` has `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"`, `GRUB_TIMEOUT_STYLE=hidden` and
    `GRUB_TIMEOUT=0`. `GRUB_DISABLE_OS_PROBER` is only present as a comment, so os-prober does not run and Windows is
    not in the GRUB menu, even before the change.
  - Windows boots from the firmware boot menu. `efibootmgr`: `BootOrder: 0002,0000`, with `Boot0000 Windows Boot
    Manager` and `Boot0002 Ubuntu` (shimx64).
  - `/boot/grub/grub.cfg` is readable by root only.
3. **01:08: kernel command line (par. 5.4).**
   - Command: `sudo cp /etc/default/grub /etc/default/grub.pre-unlock && sudo sed -i
     's/^GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"$/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash
     gpu_unlock.targets=0000:0a:00.0"/' /etc/default/grub && grep -q 'gpu_unlock.targets=0000:0a:00.0'
     /etc/default/grub && sudo update-grub`.
   - `diff /etc/default/grub.pre-unlock /etc/default/grub` shows only line 10, which became
     `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash gpu_unlock.targets=0000:0a:00.0"`.
   - `/boot/grub/grub.cfg` was rewritten at 01:08:21 (7426 -> 7556 bytes). The EFI entries are unchanged:
     `BootOrder: 0002,0000`, with `Boot0000 Windows Boot Manager` still present.
   - Undo: `sudo cp /etc/default/grub.pre-unlock /etc/default/grub && sudo update-grub`. For one boot, open the
     hidden GRUB menu with Shift or Esc, press `e` and delete `gpu_unlock.targets=...`.
4. **01:10-01:11: cold boot (par. 5.5).** The user shut down with Arresta and powered on again. The previous boot
   ended at 01:10:35, and the new one started at 01:11:33.
- **Gate before the launch (par. 5.6), passed.**
  - `/proc/cmdline` contains `gpu_unlock.targets=0000:0a:00.0`.
  - `journalctl -k -b -o cat | grep gpu_unlock`:
    - `stage=claim device=0x2487 family=GA102/GA103/GA104/GA106 cmd=0x2 original=0x2 ... enabled=0 master=0`;
    - `stage=gfw plm=0xffffff8f ss0=0x5200000 ss1=0x6 wpr2_hi=0x0`;
    - `stage=fwsec version=3 fuse=0x3 ver=2 ...`;
    - `pass=1/2 attempt=1 ... ret=0` and `pass=2/2 attempt=1 ... ret=0`;
    - `stage=host ss0=0x88888888 ss1=0x8 plm_feat=0xffffffff plm_wpr_cfg=0xfffff0ff`;
    - `stage=flr ... ss0=0x88888888 ss1=0x8 plm=0xffffffff ...`;
    - `stage=handoff ret=0 state=4 retained=0 pages=0/20606 cleanup=0`;
    - `pci 0000:0a:00.0: gpu_unlock: unlocked`.
  - `/sys/module/gpu_unlock/parameters`: `targets` is `0000:0a:00.0` and `resume` is `Y`.
  - The card is bound to `nvidia`: `nvidia-smi` reports 620.85.02 and 12288 MiB, with kernel `7.0.0-56-generic`.
  - The apt timers were active again after the boot, as expected.

---

# Session 2: `unlock` (par. 7)

## Before the launch

- 01:13: `sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer`. Both timers are inactive. Undo:
  `sudo systemctl start apt-daily.timer apt-daily-upgrade.timer`.
- No package changed after the `make install` of 01:00.
- `packagekitd`, activated at login, exited by itself at 01:17:08. After that, `pgrep` matched only the idle
  `unattended-upgrade-shutdown`.

## Run

- Launched by the user at 01:17, under both inhibitors, without `--fresh-times`. The `sc6` inhibitor was active.
- Log: `run_20261231_0117.log`.
  - It starts with
    `LABEL unlock (gpu_unlock module loaded True, targets in cmdline True, unlocked in the kernel log True)`.
  - `unlock/info.json` has kernel `7.0.0-56-generic` and driver `620.85.02`, the same as `stock/info.json` and
    `stock/info_rerun_20261230_210652.json`. In `unlock`, `active` is true and `partial` is false. The sha256 values
    of the 88 sources are the same as in the stock re-run.
- `matmul`: `BF16 49.7 TFLOPS: consistent with unlock` (the gate is > 35).

  | precision | stock (TFLOPS) | unlock (TFLOPS) |
  |---|---|---|
  | FP16 | 24.98 | 47.79 |
  | BF16 | 27.16 | 49.74 |
  | TF32 | 13.44 | 24.20 |
  | FP32 | 9.45 | 9.53 |
- `parity`: all 7 files were written: `hybrid`, `attn` and `m2h` runs 0 and 1, plus `scan_levers.json`.
  - For each core, `unlock` run 0 and run 1 are identical (`losses_hex` and `params_sha256`).
  - `unlock` run 0 is also identical to `stock` run 0. The `stock` hybrid files come from session 1b, and the attn and
    m2h files from session 1.
- 01:33: the `time` stage is at row 8 of 27, with no `error`.
- `time`: 27 rows. `time6`: 10 rows. `DONE unlock` at 03:17:53, so the run took 2 h 01 min.
- The log was followed live for the whole run.

## Checks

- The log has no `WARNING` line, no `REFUSED` and no `Traceback`.
- `unlock/time.json` (27 rows) and `unlock/time6.json` (10 rows) have the same result in every row:
  - no `error`;
  - `best_mb` is set;
  - `gpu_after_build.other_gb` is below 1.5 (largest value 0.284);
  - `host_mem_after` has no `error`;
  - `cpu_load_before` and `cpu_load_after` are not null;
  - no row reports `OOM at every micro-batch`.
- `time6.json`: every bank row has `bank_path_seen` equal to the arm asked for.
- `time6.json`, step_s_median in `unlock` against `stock` (session 1b), best_mb 16 everywhere:

  | size | bank_lever | stock | unlock |
  |---|---|---|---|
  | d384_e2k | 0 | 4.6332 | 4.6564 |
  | d384_e2k | 2 | 1.7364 | 1.7415 |
  | d384_e16k | 0 | 10.2930 | 10.3584 |
  | d384_e16k | 2 | 4.3266 | 4.3421 |
  | d512_e2k | 0 | 8.8598 | 8.9096 |
  | d512_e2k | 2 | 2.9051 | 2.9032 |
  | d512_e16k | 0 | 20.8384 | 20.9704 |
  | d512_e16k | 2 | 7.0306 | 7.0269 |
  | d384_dense | 0 | 0.7508 | 0.7467 |
  | d512_dense | 0 | 1.3200 | 1.3068 |

- `time.json`: for each of the 27 rows, the ratio of the `unlock` step to the `stock` step is between 0.991 and
  1.007. `best_mb` is the same in both sessions.
- Extra check, not part of the script: at 03:18:49, after `DONE`, a bf16 GEMM 8192^3 run from the venv (3 warmup,
  median of 5) gave 48.4 TFLOPS. The kernel log of this boot ends with the boot's `gpu_unlock: unlocked` line, and
  there is no later `gpu_unlock` line.
- End of session (par. 6):
  - `journalctl -b -o cat | grep -i "PM: suspend"`: empty. `journalctl -k -b -o cat | grep -i "after resume"`:
    empty (1335 kernel lines).
  - Kernel `7.0.0-56-generic` and driver `620.85.02` at the end.
  - The apt timers were inactive, and no package changed during the night.
  - `pgrep` matched only the idle `unattended-upgrade-shutdown`.

## Report

- `bash benchmarks/sparse_capacity/sc6_linux_setup.sh --report` ran at 03:18 (exit 0) and wrote `report.json`.
- `same_kernel_and_driver.same`: true.
- `unlock_bit_identity`: for hybrid, attn and m2h, `same_boot_identical` is true, `across_boots_identical` is true
  and `first_differing_step` is null.
- `phase6`, tokens_per_arm_4w (in units of 10^9):

  | arm | stock | unlock |
  |---|---|---|
  | d384, bank_lever_0 | 0.819 | 0.815 |
  | d384, bank_lever_2 | 2.078 | 2.072 |
  | d512, bank_lever_0 | 0.418 | 0.415 |
  | d512, bank_lever_2 | 1.259 | 1.259 |

## Still installed / changed at the end

- Packages: those of the first session; the 19 build-deps; `dkms`, `gpu-unlock-dkms` and `gpu-unlock-firmware` 2.0.0.
- The MOK key `/var/lib/shim-signed/mok/MOK.der` is enrolled.
- `/etc/default/grub` has `gpu_unlock.targets=0000:0a:00.0` (original in `/etc/default/grub.pre-unlock`). Every Linux
  boot unlocks the card until this is undone.
- `/boot/initrd.img-7.0.0-56-generic.pre-unlock` is kept.
- `~/src/gpu-unlock` (commit `7eb51bc`), `~/.cache/gpu-unlock/inputs`, `~/sc6_apt_manual_before.txt` and
  `~/sc6_dpkg_before.txt` are in the home directory.
- fstab lines, `/etc/fstab.pre-sc6`, `/mnt/d`, `/mnt/e`.
- The apt timers are stopped until the next boot. Snap refresh is held until 2027-01-01 15:38.
- To return to a stock Linux (par. 5, "Tornare indietro"):
  1. `sudo cp /etc/default/grub.pre-unlock /etc/default/grub && sudo update-grub`;
  2. `sudo apt remove gpu-unlock-dkms gpu-unlock-firmware`;
  3. `sudo update-initramfs -u`;
  4. Arresta.
