#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_LINUX.md): the step levers measured in a Linux session (dual boot, disks in common).
# Autonomous: run it once per boot state and it writes everything under results/sparse_capacity/linux/<label>/ on the
# common disk; --report puts the boots together. Nothing in it changes the system.
#   label "stock" : a boot without gpu-unlock;   label "unlock": a boot with gpu-unlock active (detected, or --label)
# Stages (all by default, each resumable: a finished file is not redone):
#   info    system, driver, GPU clocks and power limit, kernel command line, gpu_unlock module state, versions, and
#           the sha256 of the sources (no git from Linux)
#   matmul  dense 8192^3 GEMM in FP16, BF16 (FP32 accumulate), TF32 and FP32: the unlock's own claim, read here
#   parity  the unlock control: 20 training steps of each core at D256 (fixed seed and data), losses as exact hex and
#           a sha256 of every parameter, run twice in separate processes (the same-boot floor); the report compares
#           the boots bit for bit. Also the scan levers against today's loop (one D256 SSMBlock, fp32 and bf16)
#   time    the training step (16 x 512 tokens, sc6_time.one) of each core and lever at D256 e2k, D512 e2k, D512 e16k
#   time6   phase 6 (F6_ARRIVO.md §4, the bank alone): the hybrid with the fused scan at D384 L10 and D512 L12, e2k and
#           e16k on the host, with today's bank and with the bank kernel (F6_BANK_KERNEL.md, bank lever 2), and the
#           bankless core at the same active parameters
#   --report  phase-6 hours (the draft's three D512 arms) and tokens per month per core and lever, from both boots; and
#             the tokens per arm of phase 6 in 4 weeks (3 steps of the small bank and one of the large per set) and the
#             bankless arm at equal hours, per core size and bank lever, without and with the unlock
#
#   python benchmarks/sparse_capacity/sc6_linux.py               (inside the venv of sc6_linux_setup.sh)
#   python benchmarks/sparse_capacity/sc6_linux.py --report
import argparse, hashlib, json, os, platform, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT_ROOT = os.path.join(ROOT, "results", "sparse_capacity", "linux")
SIZES = {"d256_e2k": (256, 8, 8, 2048, 0), "d512_e2k": (512, 12, 8, 2048, 1), "d512_e16k": (512, 12, 8, 16384, 1)}
CORE_LEVERS = [("hybrid", 0), ("hybrid", 1), ("hybrid", 2), ("hybrid", 3), ("hybrid", 4),
               ("attn", 0), ("attn", 3), ("m2h", 0), ("m2h", 3)]
# phase 6: (core, scan lever, bank lever) at each size; the bankless core (hybrid_dense) has no bank lever
SIZES6 = {"d384_e2k": (384, 10, 8, 2048, 1), "d384_e16k": (384, 10, 8, 16384, 1), "d512_e2k": (512, 12, 8, 2048, 1),
          "d512_e16k": (512, 12, 8, 16384, 1), "d384_dense": (384, 10, 8, 1024, 0), "d512_dense": (512, 12, 8, 1024, 0)}
CONFIGS6 = [("hybrid", 2, bl, sz) for sz in ("d384_e2k", "d384_e16k", "d512_e2k", "d512_e16k") for bl in (0, 2)] + \
           [("hybrid_dense", 2, 0, sz) for sz in ("d384_dense", "d512_dense")]
SEC_4W = 28 * 24 * 3600
PARITY_STEPS = 20
# F6_LINUX amendment 1 (2026-12-30, after the first stock session):
# - this process never touches the GPU: info, matmul and the scan levers run in child processes, as every timing row
#   already did. In the first stock session the scan-lever test ran here and left ~4 GB reserved in this process'
#   allocator for the rest of the session (measured on Windows: 4.01 GB after one block_parity), so every later row had
#   ~4 GB less of the card;
# - the hybrid's parity runs at micro-batch 8: today's loop at D256 does not fit 16 on the 3060 (on Windows too, the
#   time cell's best is 8), attn and m2h stay at 16 as in the first session;
# - --fresh-times keeps the first session's time.json and time6.json as *_v1.json and measures both stages again.
PARITY_MB = {"hybrid": 8, "attn": 16, "m2h": 16}
OTHER_WARN_GB = 1.5                                                          # held on the card by others + the context
F6_STEPS = 29296
SEC_MONTH = 30 * 24 * 3600


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERROR {e}"


# the unlock control on the card's own speed (F6_LINUX.md, issue #193 of gpu-unlock: BF16 23.93 -> 44.39 TFLOPS on a
# 3060 12 GB): after the matmul stage a boot labelled unlock must be above, a boot labelled stock below, or it stops
BF16_UNLOCK_MIN, BF16_STOCK_MAX = 35.0, 30.0


def unlock_state():
    """active = module loaded, targets on the kernel command line and the kernel's own 'gpu_unlock: unlocked' line
    (a loaded module whose unlock failed is not active). journalctl -o cat: no host name in the lines."""
    cmdline = open("/proc/cmdline").read().strip() if os.path.exists("/proc/cmdline") else ""
    loaded = os.path.isdir("/sys/module/gpu_unlock")
    log = sh("journalctl -k -b -o cat --no-pager 2>/dev/null | grep -i gpu_unlock | tail -20")
    unlocked = any(l.rstrip().endswith("gpu_unlock: unlocked") for l in log.splitlines())
    targets = "gpu_unlock.targets" in cmdline
    return dict(cmdline=cmdline, targets_in_cmdline=targets, module_loaded=loaded, unlocked_in_log=unlocked, kernel_log=log,
                active=loaded and targets and unlocked, partial=(loaded or targets) and not (loaded and targets and unlocked))


def sources_sha256():
    """No git from Linux (the worktree's .git points to a Windows path): the sha256 of every source the session runs,
    with line endings normalised to LF as git stores them, to be checked afterwards against the commit on Windows."""
    res = {}
    for d in (HERE, os.path.join(ROOT, "benchmarks", "phase55")):
        for f in sorted(os.listdir(d)):
            if f.endswith((".py", ".sh", ".c", ".cpp")):
                res[os.path.relpath(os.path.join(d, f), ROOT).replace(os.sep, "/")] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    return res


def stage_info(out):
    import torch
    u = platform.uname()                                                     # without the node (host) name
    info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), uname=" ".join((u.system, u.release, u.version, u.machine)),
                kernel_release=u.release, driver=sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
                python=sys.version.split()[0],
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                nvidia_smi=sh("nvidia-smi --query-gpu=name,driver_version,pci.device_id,power.limit,clocks.max.sm,clocks.max.mem,"
                              "temperature.gpu --format=csv"),
                cpu=sh("lscpu | grep 'Model name'"), mem=sh("free -g | head -2"), unlock=unlock_state(),
                mounts=sh(f"findmnt -T '{ROOT}'"), sources_sha256=sources_sha256())
    for mod in ("triton", "mamba_ssm", "causal_conv1d", "einops"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:
            info[mod] = f"missing: {e}"
    p = os.path.join(out, "info.json")                                       # the first boot's info stays; a rerun adds its own
    if os.path.exists(p):
        p = os.path.join(out, time.strftime("info_rerun_%Y%m%d_%H%M%S.json"))
    json.dump(info, open(p, "w"), indent=1); print(json.dumps(info, indent=1)[:3000])
    return info


def stage_matmul(out):
    """As in gpu-unlock issue 193: torch.matmul with default cuBLAS settings, 8192^3, 3 warm-up, median of 5."""
    import torch
    n = 8192; res = {}
    for name, dt, tf32 in (("fp16", torch.float16, False), ("bf16", torch.bfloat16, False), ("tf32", torch.float32, True),
                           ("fp32", torch.float32, False)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        a = torch.randn(n, n, device="cuda", dtype=dt); b = torch.randn(n, n, device="cuda", dtype=dt); ts = []
        for i in range(8):
            torch.cuda.synchronize(); t0 = time.perf_counter(); a @ b; torch.cuda.synchronize()
            if i >= 3:
                ts.append(time.perf_counter() - t0)
        res[name] = dict(tflops=2 * n ** 3 / statistics.median(ts) / 1e12, s_median=statistics.median(ts))
        del a, b; torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    json.dump(res, open(os.path.join(out, "matmul.json"), "w"), indent=1); print(json.dumps(res, indent=1))


def parity_run(core, path):
    """One process: PARITY_STEPS training steps of `core` at D256 e2k, today's code, fixed seeds and data."""
    import torch
    sys.path.insert(0, HERE)
    import sc6_time as TM, sc4_train as S4, sc2_train as T
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda"); torch.manual_seed(0)
    m, opt, hws, kinds = TM.build(core, 256, 8, 8, 2048, 0, 0, dev, seed=0)
    g = torch.Generator().manual_seed(1234); losses = []; mb = PARITY_MB[core]
    for i in range(PARITY_STEPS):
        xy = torch.randint(0, 2048, (16, T.SEQ + 1), generator=g).to(dev)
        r = S4.train_step(m, opt, hws, xy, 2048, i, 1000, mb=mb); m.updater.wait(); torch.cuda.synchronize()
        loss = r[0] if isinstance(r, (tuple, list)) else r
        losses.append(float(loss).hex())
    h = hashlib.sha256()
    for n_, p in sorted(m.state_dict().items()):
        h.update(n_.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
    json.dump(dict(core=core, mixers=kinds, mb=mb, losses_hex=losses, params_sha256=h.hexdigest(),
                   gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9), open(path, "w"), indent=1)


def scan_levers(p):
    """The scan levers against today's loop on one D256 SSMBlock; in a child process (amendment 1)."""
    import torch
    sys.path.insert(0, HERE)
    import sc6_scan_triton as ST, sc6_cores as C6
    res = {}
    for name, f in (("fused_triton", ST.m1_forward_fused), ("mamba_ssm", ST.m1_forward_mamba),
                    ("compile_chunk", lambda m, v: C6.m1_forward_chunked(m, v, 64))):
        try:
            if name == "compile_chunk":
                C6._m1_chunk = torch.compile(C6._m1_chunk, dynamic=False)
            res[name] = ST.block_parity(f)
        except Exception as e:
            res[name] = dict(error=repr(e)[:500])
    json.dump(res, open(p, "w"), indent=1); print(json.dumps(res, indent=1))


def child(name, arg):
    """Run a stage that uses the GPU in its own process, so that this process holds nothing on the card."""
    subprocess.run([sys.executable, os.path.abspath(__file__), "--child", name, arg], check=False)


def stage_parity(out):
    d = os.path.join(out, "parity"); os.makedirs(d, exist_ok=True)
    for core in ("hybrid", "attn", "m2h"):
        for rep in (0, 1):
            p = os.path.join(d, f"{core}_run{rep}.json")
            if not os.path.exists(p):
                subprocess.run([sys.executable, os.path.abspath(__file__), "--parity-one", core, p], check=False)
    p = os.path.join(d, "scan_levers.json")
    if not os.path.exists(p):
        child("scan_levers", p)


def keep_v1(out):
    """--fresh-times: the first measures stay beside the new ones, as time_vN.json and time6_vN.json."""
    for name in ("time", "time6"):
        p = os.path.join(out, f"{name}.json")
        if os.path.exists(p):
            n = 1
            while os.path.exists(os.path.join(out, f"{name}_v{n}.json")):
                n += 1
            os.rename(p, os.path.join(out, f"{name}_v{n}.json")); print(f"kept {name}.json as {name}_v{n}.json", flush=True)


def other_warning(r):
    o = (r.get("gpu_after_build") or {}).get("other_gb")
    if o is not None and o > OTHER_WARN_GB:
        print(f"WARNING: after the build {o:.2f} GB of the card are held by the context and other processes "
              f"(nvidia-smi: {sh('nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader')})", flush=True)


def stage_time(out, sizes):
    path = os.path.join(out, "time.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r.get("core"), r.get("lever"), r.get("size")) for r in rows if "error" not in r}
    for size in sizes:
        D, L, H, E, host = SIZES[size]
        for core, lever in CORE_LEVERS:
            if (core, lever, size) in done:
                continue
            t0 = time.time()
            p = subprocess.run([sys.executable, os.path.join(HERE, "sc6_time.py"), "--one", core, str(D), str(L), str(H), str(E),
                                str(host), str(lever)], capture_output=True, text=True, cwd=ROOT)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            r = json.loads(line[7:]) if line else dict(core=core, lever=lever, error=(p.stdout + p.stderr)[-3000:])
            r.update(size=size, wall_s=time.time() - t0); rows = [x for x in rows if (x.get("core"), x.get("lever"), x.get("size")) != (core, lever, size)] + [r]
            json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=rows), open(path, "w"), indent=1)
            print(json.dumps({k: r.get(k) for k in ("size", "core", "lever", "lever_name", "best_mb", "error")})[:300],
                  r.get(f"mb{r.get('best_mb')}", {}).get("step_s_median") if r.get("best_mb") else "", flush=True)
            other_warning(r)


def stage_time6(out):
    path = os.path.join(out, "time6.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    key = lambda r: (r.get("core"), r.get("lever"), r.get("bank_lever", 0), r.get("size"))
    done = {key(r) for r in rows if "error" not in r}
    for core, lever, bank, size in CONFIGS6:
        if (core, lever, bank, size) in done:
            continue
        D, L, H, E, host = SIZES6[size]; t0 = time.time()
        p = subprocess.run([sys.executable, os.path.join(HERE, "sc6_time.py"), "--one", core, str(D), str(L), str(H), str(E),
                            str(host), str(lever), str(bank)], capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else dict(core=core, lever=lever, bank_lever=bank, error=(p.stdout + p.stderr)[-3000:])
        r.update(size=size, wall_s=time.time() - t0); rows = [x for x in rows if key(x) != key(r)] + [r]
        json.dump(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=rows), open(path, "w"), indent=1)
        print(json.dumps({k: r.get(k) for k in ("size", "core", "lever", "bank_lever", "best_mb", "error")})[:300],
              r.get(f"mb{r.get('best_mb')}", {}).get("step_s_median") if r.get("best_mb") else "", flush=True)
        other_warning(r)


def phase6_tokens(steps):
    """F6_ARRIVO.md §4: one set of arms is 3 steps of the small bank (s0, s1, the bankless arm at equal tokens costs
    about as much) plus one of the large; 4 weeks -> tokens per arm; the bankless arm at equal hours of the small bank.
    steps: {(core, bank lever, size): step in s}."""
    res = {}
    for d in ("d384", "d512"):
        dense = steps.get(("hybrid_dense", 0, f"{d}_dense"))
        for bl in (0, 2):
            a, b = steps.get(("hybrid", bl, f"{d}_e2k")), steps.get(("hybrid", bl, f"{d}_e16k"))
            if a and b:
                tok = SEC_4W / (3 * a + b) * 8192
                res[f"{d}|bank_lever_{bl}"] = dict(step_small_s=a, step_large_s=b, step_bankless_s=dense,
                                                   small_as_fraction_of_bankless=dense / a if dense else None,
                                                   tokens_per_arm_4w=tok, bankless_equal_hours=tok * a / dense if dense else None)
    return res


def step_s(r):
    return r[f"mb{r['best_mb']}"]["step_s_median"] if r.get("best_mb") else None


def report():
    labels = sorted(d for d in os.listdir(OUT_ROOT) if os.path.isdir(os.path.join(OUT_ROOT, d)))
    rep = dict(labels=labels, boots={}, parity={}, hours={}, tokens_per_month={}, phase6={})
    for lb in labels:
        d = os.path.join(OUT_ROOT, lb); tm = json.load(open(os.path.join(d, "time.json"))) if os.path.exists(os.path.join(d, "time.json")) else {"rows": []}
        steps = {}
        for r in tm["rows"]:
            if step_s(r):
                steps[(r["core"], r["lever"], r["size"])] = step_s(r)
        rep["boots"][lb] = dict(matmul=json.load(open(os.path.join(d, "matmul.json"))) if os.path.exists(os.path.join(d, "matmul.json")) else None,
                                unlock=(json.load(open(os.path.join(d, "info.json")))["unlock"]["active"] if os.path.exists(os.path.join(d, "info.json")) else None),
                                steps={f"{c}|{lv}|{s}": v for (c, lv, s), v in steps.items()})
        for c in ("hybrid", "attn", "m2h"):
            for lv in sorted({lv for (cc, lv, s) in steps if cc == c}):
                a, b = steps.get((c, lv, "d512_e2k")), steps.get((c, lv, "d512_e16k"))
                if a and b:
                    rep["hours"][f"{lb}|{c}|{lv}"] = F6_STEPS * (2 * a + b) / 3600
                    rep["tokens_per_month"][f"{lb}|{c}|{lv}"] = dict(d512_e2k=8192 / a * SEC_MONTH, d512_e16k=8192 / b * SEC_MONTH)
        t6 = json.load(open(os.path.join(d, "time6.json"))) if os.path.exists(os.path.join(d, "time6.json")) else {"rows": []}
        s6 = {(r["core"], r.get("bank_lever", 0), r["size"]): step_s(r) for r in t6["rows"] if "error" not in r and step_s(r)}
        rep["boots"][lb]["steps6"] = {f"{c}|{bl}|{s}": v for (c, bl, s), v in s6.items()}
        rep["phase6"][lb] = phase6_tokens(s6)
        pd = os.path.join(d, "parity")
        if os.path.isdir(pd):
            rep["parity"][lb] = {f[:-5]: json.load(open(os.path.join(pd, f))) for f in sorted(os.listdir(pd)) if f.endswith(".json")}
    if len(labels) >= 2:                                                     # the unlock control, bit for bit
        a, b = labels[0], labels[1]; cmp = {}
        for c in ("hybrid", "attn", "m2h"):
            x0, x1 = rep["parity"].get(a, {}).get(f"{c}_run0"), rep["parity"].get(a, {}).get(f"{c}_run1")
            y0 = rep["parity"].get(b, {}).get(f"{c}_run0")
            if x0 and x1 and y0:
                cmp[c] = dict(same_boot_identical=x0["losses_hex"] == x1["losses_hex"] and x0["params_sha256"] == x1["params_sha256"],
                              across_boots_identical=x0["losses_hex"] == y0["losses_hex"] and x0["params_sha256"] == y0["params_sha256"],
                              first_differing_step=next((i for i, (u, v) in enumerate(zip(x0["losses_hex"], y0["losses_hex"])) if u != v), None))
        rep["unlock_bit_identity"] = cmp
        ia = [json.load(open(os.path.join(OUT_ROOT, lb, "info.json"))) if os.path.exists(os.path.join(OUT_ROOT, lb, "info.json")) else {}
              for lb in (a, b)]
        rep["same_kernel_and_driver"] = dict(kernel=[x.get("kernel_release") for x in ia], driver=[x.get("driver") for x in ia],
                                             same=len({x.get("kernel_release") for x in ia}) == 1 and len({x.get("driver") for x in ia}) == 1)
    json.dump(rep, open(os.path.join(OUT_ROOT, "report.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("labels", "hours", "phase6", "unlock_bit_identity", "same_kernel_and_driver") if k in rep},
                     indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("stock", "unlock"), default=None, help="default: from the gpu_unlock module state")
    ap.add_argument("--stage", nargs="*", default=["info", "matmul", "parity", "time", "time6"])
    ap.add_argument("--sizes", nargs="*", default=list(SIZES))
    ap.add_argument("--report", action="store_true"); ap.add_argument("--parity-one", nargs=2)
    ap.add_argument("--child", nargs=2, help="internal: info|matmul|scan_levers and its output path")
    ap.add_argument("--fresh-times", action="store_true",
                    help="amendment 1: keep this label's time.json and time6.json as *_vN.json and measure them again")
    a = ap.parse_args()
    if a.parity_one:
        return parity_run(*a.parity_one)
    if a.child:
        return {"info": stage_info, "matmul": stage_matmul, "scan_levers": scan_levers}[a.child[0]](a.child[1])
    os.makedirs(OUT_ROOT, exist_ok=True)
    probe = os.path.join(OUT_ROOT, ".write_probe")
    open(probe, "w").write("ok"); os.remove(probe)                          # the common disk must be writable
    if a.report:
        return report()
    st = unlock_state(); label = a.label or ("unlock" if st["active"] else "stock")
    if st["partial"]:
        sys.exit(f"REFUSED: gpu_unlock half there (module loaded {st['module_loaded']}, targets in cmdline "
                 f"{st['targets_in_cmdline']}, 'unlocked' in the kernel log {st['unlocked_in_log']}): neither stock nor unlock")
    if a.label and (a.label == "unlock") != st["active"]:
        sys.exit(f"REFUSED: --label {a.label} but gpu_unlock active = {st['active']}")
    out = os.path.join(OUT_ROOT, label); os.makedirs(out, exist_ok=True)
    ip = os.path.join(out, "info.json")
    if os.path.exists(ip):                                                   # a rerun (crash, power cut) on another boot:
        old = json.load(open(ip)); rel = platform.uname().release           # the same kernel and driver, or it stops
        drv = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader")
        if (old.get("kernel_release"), old.get("driver")) != (rel, drv):
            sys.exit(f"REFUSED: this boot has kernel {rel} and driver {drv}; the {label} session started with "
                     f"{old.get('kernel_release')} and {old.get('driver')}")
    print(f"LABEL {label}  (gpu_unlock module loaded {st['module_loaded']}, targets in cmdline {st['targets_in_cmdline']}, "
          f"unlocked in the kernel log {st['unlocked_in_log']})", flush=True)
    if a.fresh_times:
        keep_v1(out)
    if "info" in a.stage: child("info", out)
    if "matmul" in a.stage: child("matmul", out)
    mp = os.path.join(out, "matmul.json")
    if os.path.exists(mp):                                                   # the card's speed must match the label
        bf16 = json.load(open(mp))["bf16"]["tflops"]
        if (label == "unlock" and bf16 < BF16_UNLOCK_MIN) or (label == "stock" and bf16 > BF16_STOCK_MAX):
            sys.exit(f"REFUSED: label {label} but BF16 {bf16:.1f} TFLOPS (unlock needs > {BF16_UNLOCK_MIN}, stock < {BF16_STOCK_MAX})")
        print(f"BF16 {bf16:.1f} TFLOPS: consistent with {label}", flush=True)
    if "parity" in a.stage: stage_parity(out)
    if "time" in a.stage: stage_time(out, a.sizes)
    if "time6" in a.stage: stage_time6(out)
    print("DONE", label, flush=True)


if __name__ == "__main__":
    main()
