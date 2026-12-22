#!/usr/bin/env python3
# Sparse Capacity, phase 6 (F6_LINUX.md): the step levers measured in a Linux session (dual boot, disks in common).
# Autonomous: run it once per boot state and it writes everything under results/sparse_capacity/linux/<label>/ on the
# common disk; --report puts the boots together. Nothing in it changes the system.
#   label "stock" : a boot without gpu-unlock;   label "unlock": a boot with gpu-unlock active (detected, or --label)
# Stages (all by default, each resumable: a finished file is not redone):
#   info    system, driver, GPU clocks and power limit, kernel command line, gpu_unlock module state, versions
#   matmul  dense 8192^3 GEMM in FP16, BF16 (FP32 accumulate), TF32 and FP32: the unlock's own claim, read here
#   parity  the unlock control: 20 training steps of each core at D256 (fixed seed and data), losses as exact hex and
#           a sha256 of every parameter, run twice in separate processes (the same-boot floor); the report compares
#           the boots bit for bit. Also the scan levers against today's loop (one D256 SSMBlock, fp32 and bf16)
#   time    the training step (16 x 512 tokens, sc6_time.one) of each core and lever at D256 e2k, D512 e2k, D512 e16k
#   --report  phase-6 hours (the draft's three D512 arms) and tokens per month per core and lever, from both boots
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
PARITY_STEPS = 20
F6_STEPS = 29296
SEC_MONTH = 30 * 24 * 3600


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERROR {e}"


def unlock_state():
    cmdline = open("/proc/cmdline").read().strip() if os.path.exists("/proc/cmdline") else ""
    loaded = os.path.isdir("/sys/module/gpu_unlock")
    log = sh("journalctl -k -b --no-pager 2>/dev/null | grep -i gpu_unlock | tail -20")
    return dict(cmdline=cmdline, targets_in_cmdline="gpu_unlock.targets" in cmdline, module_loaded=loaded, kernel_log=log,
                active=loaded and "gpu_unlock.targets" in cmdline)


def stage_info(out):
    import torch
    info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), uname=" ".join(platform.uname()), python=sys.version.split()[0],
                torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                nvidia_smi=sh("nvidia-smi --query-gpu=name,driver_version,pci.device_id,power.limit,clocks.max.sm,clocks.max.mem,"
                              "temperature.gpu --format=csv"),
                cpu=sh("lscpu | grep 'Model name'"), mem=sh("free -g | head -2"), unlock=unlock_state(),
                mounts=sh(f"findmnt -T '{ROOT}'"))
    for mod in ("triton", "mamba_ssm", "causal_conv1d", "einops"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:
            info[mod] = f"missing: {e}"
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=1); print(json.dumps(info, indent=1)[:3000])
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
    g = torch.Generator().manual_seed(1234); losses = []
    for i in range(PARITY_STEPS):
        xy = torch.randint(0, 2048, (16, T.SEQ + 1), generator=g).to(dev)
        r = S4.train_step(m, opt, hws, xy, 2048, i, 1000, mb=16); m.updater.wait(); torch.cuda.synchronize()
        loss = r[0] if isinstance(r, (tuple, list)) else r
        losses.append(float(loss).hex())
    h = hashlib.sha256()
    for n_, p in sorted(m.state_dict().items()):
        h.update(n_.encode()); h.update(p.detach().float().cpu().numpy().tobytes())
    json.dump(dict(core=core, mixers=kinds, losses_hex=losses, params_sha256=h.hexdigest()), open(path, "w"), indent=1)


def stage_parity(out):
    d = os.path.join(out, "parity"); os.makedirs(d, exist_ok=True)
    for core in ("hybrid", "attn", "m2h"):
        for rep in (0, 1):
            p = os.path.join(d, f"{core}_run{rep}.json")
            if not os.path.exists(p):
                subprocess.run([sys.executable, os.path.abspath(__file__), "--parity-one", core, p], check=False)
    p = os.path.join(d, "scan_levers.json")
    if not os.path.exists(p):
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


def step_s(r):
    return r[f"mb{r['best_mb']}"]["step_s_median"] if r.get("best_mb") else None


def report():
    labels = sorted(d for d in os.listdir(OUT_ROOT) if os.path.isdir(os.path.join(OUT_ROOT, d)))
    rep = dict(labels=labels, boots={}, parity={}, hours={}, tokens_per_month={})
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
    json.dump(rep, open(os.path.join(OUT_ROOT, "report.json"), "w"), indent=1, default=str)
    print(json.dumps({k: rep[k] for k in ("labels", "hours", "unlock_bit_identity") if k in rep}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("stock", "unlock"), default=None, help="default: from the gpu_unlock module state")
    ap.add_argument("--stage", nargs="*", default=["info", "matmul", "parity", "time"])
    ap.add_argument("--sizes", nargs="*", default=list(SIZES))
    ap.add_argument("--report", action="store_true"); ap.add_argument("--parity-one", nargs=2)
    a = ap.parse_args()
    if a.parity_one:
        return parity_run(*a.parity_one)
    os.makedirs(OUT_ROOT, exist_ok=True)
    probe = os.path.join(OUT_ROOT, ".write_probe")
    open(probe, "w").write("ok"); os.remove(probe)                          # the common disk must be writable
    if a.report:
        return report()
    st = unlock_state(); label = a.label or ("unlock" if st["active"] else "stock")
    if a.label and (a.label == "unlock") != st["active"]:
        sys.exit(f"REFUSED: --label {a.label} but gpu_unlock active = {st['active']}")
    out = os.path.join(OUT_ROOT, label); os.makedirs(out, exist_ok=True)
    print(f"LABEL {label}  (gpu_unlock module loaded {st['module_loaded']}, targets in cmdline {st['targets_in_cmdline']})", flush=True)
    if "info" in a.stage: stage_info(out)
    if "matmul" in a.stage: stage_matmul(out)
    if "parity" in a.stage: stage_parity(out)
    if "time" in a.stage: stage_time(out, a.sizes)
    print("DONE", label, flush=True)


if __name__ == "__main__":
    main()
