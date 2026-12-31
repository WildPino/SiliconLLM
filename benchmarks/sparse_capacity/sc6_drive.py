#!/usr/bin/env python3
# Sparse Capacity, phase 6 (docs/research/SPARSE_CAPACITY/F6_PROTOCOL.md sections 3-4): the driver of sc6_run.py. It
# runs one child per chunk (python sc6_run.py --run <run> --to <step>), rotates the four arms, applies the T rule at
# 72 h and at days 7 and 14, restarts after a spike, and runs none's continuation last. Also the idle timing, the lr
# pilots, the plan and the resume test. Not among the hashed sources of the arms: a fix to the driver during the run
# leaves the children's checkpoints valid.
#
#   python benchmarks/sparse_capacity/sc6_drive.py --selftest       (the T rule, and 4 weeks simulated three times)
#   python benchmarks/sparse_capacity/sc6_drive.py --resume-test    (bit for bit across a save and a load, e2k, e16k)
#   python benchmarks/sparse_capacity/sc6_drive.py --time           (idle PC: the three steps -> f6/timing.json)
#   python benchmarks/sparse_capacity/sc6_drive.py --pilots         (the lr pilots on none, one after the other)
#   python benchmarks/sparse_capacity/sc6_drive.py --plan-init      (lr, T_max and T_h from the pilots and the timing)
#   python benchmarks/sparse_capacity/sc6_drive.py --drive          (the rotation, after registration)
import argparse, json, math, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc6_run as R          # noqa: E402

RUN = os.path.join(HERE, "sc6_run.py")
MAIN, CONT, RUNS = R.MAIN, R.CONT, R.RUNS
PILOT_LRS, PILOT_TIE, PILOT_STEPS = (7.5e-4, 1.5e-3, 3e-3), 0.005, R.PILOT_STEPS
PILOT_EDGE = {7.5e-4: 3.75e-4, 3e-3: 6e-3}                    # a winner at the grid's edge: one pilot beyond it
CHUNK_SHORT, CHUNK_LONG, SHORT_H = 3072, 12288, 72
WEEKS_H, EX_H, EVAL_H, SWITCH_H, FLOOR, CHECK_DAYS = 672.0, 13.7, 6.0, 4.0, 0.75, (7, 14)
CONT_FLOOR = 0.9            # the continuation stays in the fit only while T >= 0.9 T_max (second review, item 9)
ALERT = None                # set below: results/sparse_capacity/f6/ALERT.txt, one line per event the user must see
EXIT = R.EXIT
RESULTS, CKPT_ROOT, PLAN = R.RESULTS, R.CKPT_ROOT, R.PLAN
STATE = os.path.join(RESULTS, "driver.json")
TIMING = os.path.join(RESULTS, "timing.json")
TRITON = R.TRITON
cool_from, git, emit = R.cool_from, R.git, R.emit
TEST_SCHED, TOK_STEP = R.TEST_SCHED, R.TOK_STEP


def fit_T(plan, steps, rates, left_h, max_step, T_now=None):
    """The rule of F6_PROTOCOL section 4. steps: the step of each main run that is not VOID; rates: hours per step per
    run (none_s0's for the continuation); left_h: hours to the end of the 4 weeks, less the EX stages and the
    evaluations. Candidates are multiples of CHUNK_LONG from the floor (0.75 x T_max) to T_max, below T_now if T is
    already set, and with a cooldown that starts beyond the furthest arm. The continuation stays in the fit while
    T >= CONT_FLOOR x T_max; below that it leaves the fit first. Returns a decision record."""
    tmax, ratio = plan["T_max_steps"], plan["ratio_h"]
    floor = int(math.ceil(FLOOR * tmax / CHUNK_LONG)) * CHUNK_LONG
    cfloor = int(math.ceil(CONT_FLOOR * tmax / CHUNK_LONG)) * CHUNK_LONG
    def need(T, cont):
        h = sum(max(0, T - steps[r]) * rates[r] for r in steps)
        if cont:
            h += max(0, round_chunk(T * ratio) - cool_from(T)) * rates["none_s0"]
        return h
    top = min(tmax, T_now) if T_now else tmax
    cands = [T for T in range(top - top % CHUNK_LONG, floor - 1, -CHUNK_LONG) if cool_from(T) > max_step]
    rec = dict(floor_steps=floor, T_max_steps=tmax, left_h=left_h, max_step=max_step, T_before=T_now)
    if not cands:
        T = T_now; over = need(T, False) - left_h
        rec = dict(rec, T_steps=T, case="no change allowed (the cooldown would start behind an arm)",
                   cont=need(T, True) <= left_h, need_h=need(T, False))
        return dict(rec, over_days=over / 24, user_decides=True) if over > 0 else rec
    for cont, case, cs in ((True, "fits with the continuation", [T for T in cands if T >= cfloor]),
                           (False, "fits without the continuation", cands)):
        for T in cs:
            if need(T, cont) <= left_h:
                return dict(rec, T_steps=T, case=case, cont=cont, need_h=need(T, cont))
    T = cands[-1] if not T_now else min(T_now, max(floor, cands[-1]))
    over = need(T, False) - left_h
    return dict(rec, T_steps=T, case="past 4 weeks: the floor does not fit", cont=False, need_h=need(T, False),
                over_days=over / 24, user_decides=True)


def round_chunk(x):
    return int(x // CHUNK_LONG) * CHUNK_LONG


def child_env():
    env = dict(os.environ, PYTHONPATH=TRITON, CC=os.path.join(TRITON, "triton", "runtime", "tcc", "tcc.exe"))
    return env


def launch(args, out_path):
    with open(out_path, "a") as fo:
        fo.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n"); fo.flush()
        r = subprocess.run([sys.executable, "-u", RUN, *args], cwd=R.ROOT, env=child_env(),
                           stdout=fo, stderr=subprocess.STDOUT)
    return r.returncode


def last_record(run, kind):
    p = os.path.join(RESULTS, run, "train.jsonl")
    rec = None
    for line in open(p):
        r = json.loads(line)
        if r.get("kind") == kind:
            rec = r
    return rec


def ckpt_step(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"] if os.path.exists(path) else None


def now():
    return time.time()


def pause(sec):
    time.sleep(sec)


def save_state(st):
    json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)


def rates_of(st, runs, since=None):
    """Hours per step of each run over its chunks so far, or over those that began after `since` (child wall time:
    loads, saves and readings included)."""
    out = {}
    for r in runs:
        ch = [c for c in st["chunks"] if c["run"] == r and c["code"] == 0 and (since is None or c["t0"] >= since)]
        steps = sum(c["to"] - c["from"] for c in ch)
        out[r] = (sum(c["t1"] - c["t0"] for c in ch) / 3600 / steps) if steps else None
    return out


def counted_runs(st):
    """The main runs the budget counts: all but the VOID ones (a STOPPED run is expected to resume)."""
    return [r for r in MAIN if not st["runs"][r]["status"].startswith("VOID")]


def alert(st, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M')} {text}"
    st.setdefault("alerts", []).append(line); print("ALERT", line, flush=True)
    with open(ALERT or os.path.join(RESULTS, "ALERT.txt"), "a") as fh:
        fh.write(line + "\n")


def rates_now(st, plan, since=None):
    rates = rates_of(st, MAIN, since)
    if since is not None:                                                    # a run with no chunk in the window: all of it
        full = rates_of(st, MAIN)
        rates = {r: rates[r] or full[r] for r in MAIN}
    rates["none_s0"] = rates["none_s0"] or plan["idle_h_per_step"]["none"]
    for r in MAIN:
        rates[r] = rates[r] or plan["idle_h_per_step"][RUNS[r][0]]
    return rates


def left_hours(st, plan, now):
    return (st["launch"] + (WEEKS_H - plan["pilot_h"]) * 3600 - now) / 3600 - EX_H - EVAL_H


def project(st, plan, now):
    """After every chunk once T is set: the hours the main runs still need at their measured rates against the hours
    left. A main overrun is an alert and the continuation waits for the user; T is not changed here."""
    rates = rates_now(st, plan, since=now - SHORT_H * 3600); T = st["T_steps"]           # the last 72 h
    need = sum(max(0, T - st["runs"][r]["step"]) * rates[r] for r in counted_runs(st))
    left = left_hours(st, plan, now)
    st["projection"] = dict(time=now, need_main_h=need, left_h=left, over_h=need - left)
    if need > left and not st.get("overrun"):
        st["overrun"] = True; st["user_decides"] = True
        alert(st, f"past 4 weeks: the main runs need {need:.0f} h, {left:.0f} h are left ({(need - left) / 24:.1f} days over)")


def decide_T(st, plan, now, label):
    rates = rates_now(st, plan)
    left_h = left_hours(st, plan, now)
    steps = {r: st["runs"][r]["step"] for r in counted_runs(st)}
    rec = fit_T(plan, steps, rates, left_h, max(steps.values()), st.get("T_steps"))
    rec.update(label=label, time=now, rates_h_per_step=rates)
    st["decisions"].append(rec)
    if rec["T_steps"] != st.get("T_steps"):
        st["T_steps"] = rec["T_steps"]
        plan["T_steps"] = rec["T_steps"]
        json.dump(plan, open(PLAN, "w"), indent=1)
    st["cont"] = rec["cont"]; st["user_decides"] = rec.get("user_decides", False) or st.get("overrun", False)
    if rec.get("user_decides"):
        alert(st, f"T rule ({label}): {rec['case']}, {rec.get('over_days', 0):.1f} days over")
    print(f"T RULE ({label}): {json.dumps(rec, default=float)}", flush=True)


def drive(a):
    os.makedirs(RESULTS, exist_ok=True)
    plan = json.load(open(PLAN))
    if not R.REGISTERED:
        sys.exit("REFUSED: the protocol is not registered")
    st = json.load(open(STATE)) if os.path.exists(STATE) else dict(
        launch=now(), runs={r: dict(step=0, status="run", spikes=0, crashes=0) for r in list(MAIN) + [CONT]},
        chunks=[], decisions=[], next=0, T_steps=None, checks_done=[], cont=True, user_decides=False)
    save_state(st)
    print(f"DRIVER pid {os.getpid()} launch {time.strftime('%Y-%m-%d %H:%M', time.localtime(st['launch']))}", flush=True)
    while True:
        tnow = now(); hrs = (tnow - st["launch"]) / 3600
        if st["T_steps"] is None and hrs >= SHORT_H:
            decide_T(st, plan, tnow, "72 h"); save_state(st)
        for d in CHECK_DAYS:
            if st["T_steps"] is not None and hrs >= 24 * d and d not in st["checks_done"]:
                decide_T(st, plan, tnow, f"day {d}"); st["checks_done"].append(d); save_state(st)
        T_steps = st["T_steps"]
        live = [r for r in MAIN if st["runs"][r]["status"] == "run" and (T_steps is None or st["runs"][r]["step"] < T_steps)]
        if live:
            order = [MAIN[(st["next"] + j) % len(MAIN)] for j in range(len(MAIN))]
            r = next(x for x in order if x in live)
            st["next"] = (MAIN.index(r) + 1) % len(MAIN)
            step = st["runs"][r]["step"]
            to = step + (CHUNK_SHORT if hrs < SHORT_H else CHUNK_LONG)
            if T_steps is not None:
                c0 = cool_from(T_steps)
                to = min(to, c0) if step < c0 else to
                to = min(to, T_steps)
        else:
            if st["runs"][CONT]["status"] != "run":
                break
            if any(st["runs"][x]["status"].startswith("STOPPED") for x in MAIN):     # a stopped main run waits for its fix
                st["runs"][CONT]["status"] = "waiting for the stopped runs"; save_state(st); break
            if st["user_decides"]:                                           # past 4 weeks: the continuation waits
                st["runs"][CONT]["status"] = "waiting for the user"; save_state(st); break
            if plan.get("T_h_steps") is None:
                fit_cont(st, plan, write=True)
                if plan.get("T_h_steps") is None:
                    st["runs"][CONT]["status"] = "no room"; save_state(st); break
            r = CONT; Th = plan["T_h_steps"]
            step = st["runs"][CONT]["step"] or cool_from(T_steps)
            st["runs"][CONT]["step"] = step
            if step >= Th:
                st["runs"][CONT]["status"] = "done"; save_state(st); continue
            c0 = cool_from(Th)
            to = min(step + CHUNK_LONG, Th); to = min(to, c0) if step < c0 else to
        args = ["--run", r, "--to", str(to)]
        pend = st["runs"][r].get("pending")
        if pend:
            args += pend
        t0 = now()
        code = launch(args, os.path.join(RESULTS, f"{r}_stdout.log"))
        t1 = now()
        st["chunks"].append(dict(run=r, args=args, **{"from": step}, to=to, code=code, t0=t0, t1=t1))
        st["runs"][r].pop("pending", None)
        if code == 0:
            st["runs"][r]["step"] = to; st["runs"][r]["crashes"] = 0
            if T_steps is not None and r in MAIN and to == T_steps or r == CONT and to == plan.get("T_h_steps"):
                st["runs"][r]["status"] = "done"
        elif code == 3:                                                      # spike: restart from the checkpoint before the
            rec = last_record(r, "stop")                                     # block, skipping the batches since (PaLM 5.1)
            st["runs"][r]["spikes"] += 1
            if st["runs"][r]["spikes"] > 1:
                st["runs"][r]["status"] = "VOID (second spike)"
                alert(st, f"{r} VOID (second spike) at step {rec['step']}: the rules that need it wait; a rerun is the user's decision")
            else:
                cd = os.path.join(CKPT_ROOT, r)
                pick = next((n for n in ("last", "prev") if (ckpt_step(os.path.join(cd, f"{n}.pt")) or 1 << 60) <= rec["block_start"]), None)
                if pick is None:
                    st["runs"][r]["status"] = "VOID (no checkpoint before the spike)"
                    alert(st, f"{r} VOID (no checkpoint before the spike at step {rec['step']}): a rerun is the user's decision")
                else:
                    st["runs"][r]["step"] = ckpt_step(os.path.join(cd, f"{pick}.pt"))
                    st["runs"][r]["pending"] = ["--restart", pick, "--skip-to", str(rec["step"] + 1)]
        elif code in (2, 4):
            st["runs"][r]["status"] = f"VOID ({EXIT[code]})"
            alert(st, f"{r} VOID ({EXIT[code]}) at step {step}: the rules that need it wait; a rerun is the user's decision")
        else:                                                                # a crash: once more from the last checkpoint
            st["runs"][r]["crashes"] += 1
            if st["runs"][r]["crashes"] > 1:                                 # twice: this run stops, the others go on
                st["runs"][r]["status"] = f"STOPPED (exit {code} twice)"
                alert(st, f"{r} STOPPED: exit {code} twice at step {step}; the other runs go on, a fix and a resume wait")
                save_state(st); continue
            st["runs"][r]["step"] = ckpt_step(os.path.join(CKPT_ROOT, r, "last.pt")) or ckpt_step(os.path.join(CKPT_ROOT, r, "prev.pt")) or 0
            pause(600)                                                       # RAM or a reboot: wait, then once more
        if st["T_steps"] is not None and r in MAIN:
            project(st, plan, now())
        save_state(st)
        print(f"{time.strftime('%m-%d %H:%M')} {r} {step} -> {to} exit {code} ({EXIT.get(code, 'crash')}) in {(t1 - t0) / 60:.1f} min", flush=True)
    st["finished"] = now(); save_state(st)
    print("DRIVER DONE", json.dumps({r: v["status"] for r, v in st["runs"].items()}))


def fit_cont(st, plan, write=False):
    """The continuation's end: T_h, or less if the 4 weeks end first (its cooldown ends there); none if not beyond T."""
    T_steps = st["T_steps"]
    rate = rates_of(st, ["none_s0"])["none_s0"] or plan["idle_h_per_step"]["none"]
    deadline = st["launch"] + (WEEKS_H - plan["pilot_h"]) * 3600
    left_h = (deadline - now()) / 3600 - EX_H - EVAL_H
    Th = min(round_chunk(T_steps * plan["ratio_h"]), round_chunk(cool_from(T_steps) + left_h / rate))
    ok = Th > T_steps
    if write:
        plan["T_h_steps"] = Th if ok else None; json.dump(plan, open(PLAN, "w"), indent=1)
        st["decisions"].append(dict(label="continuation", time=now(), T_h_steps=plan["T_h_steps"], left_h=left_h, rate=rate))
    return ok


def pilots(a):
    os.makedirs(RESULTS, exist_ok=True)
    if not R.REGISTERED:
        sys.exit("REFUSED: the protocol is not registered")
    plan = json.load(open(PLAN)) if os.path.exists(PLAN) else {}
    json.dump(plan, open(PLAN, "w"), indent=1)
    def one(lr):
        if os.path.exists(os.path.join(RESULTS, f"pilot_lr{lr:g}", "result.json")):
            return
        code = launch(["--run", "pilot", "--lr", repr(lr), "--to", str(PILOT_STEPS)], os.path.join(RESULTS, f"pilot_lr{lr:g}_stdout.log"))
        print(f"pilot lr {lr:g}: exit {code}", flush=True)
        if code != 0:
            sys.exit(f"PILOTS STOP: lr {lr:g} exited with {code}")
    for lr in PILOT_LRS:
        one(lr)
    w = pick_lr(pilot_bpb(PILOT_LRS))
    if w in PILOT_EDGE:                                                      # at the edge: one pilot beyond it
        print(f"pilot winner {w:g} at the grid's edge: one more at {PILOT_EDGE[w]:g}", flush=True)
        one(PILOT_EDGE[w])


def pilot_bpb(lrs):
    return {lr: json.load(open(os.path.join(RESULTS, f"pilot_lr{lr:g}", "result.json")))["val"]["bpb"] for lr in lrs}


def pick_lr(bpb):
    """The lowest BPB; within PILOT_TIE of it, the smallest lr."""
    best = min(bpb.values())
    return min(x for x in bpb if bpb[x] <= best + PILOT_TIE)


def timing(a):
    import sc4_train as S4
    os.makedirs(RESULTS, exist_ok=True)
    res = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), git_head=git("rev-parse", "HEAD"), arms={})
    for arm_name in ("none", "e2k", "e16k"):
        cpu0 = S4.cpu_load(); others = S4.other_python()
        p = os.path.join(RESULTS, f".time_{arm_name}.json")
        code = launch(["--time-arm", arm_name, p], os.path.join(RESULTS, "timing_stdout.log"))
        r = json.load(open(p)) if code == 0 and os.path.exists(p) else dict(error=code)
        if os.path.exists(p):
            os.remove(p)
        r.update(cpu_before=cpu0, other_python=others); res["arms"][arm_name] = r
        print(f"{arm_name}: {r.get('s_per_step', float('nan')):.3f} s per step, CPU before {cpu0}%", flush=True)
        json.dump(res, open(TIMING, "w"), indent=1)


def plan_init(a):
    if os.path.exists(STATE):
        sys.exit(f"REFUSED: {STATE} exists, the run has started; the plan is not written again")
    tm = json.load(open(TIMING))["arms"]
    lrs = list(PILOT_LRS) + [x for x in PILOT_EDGE.values() if os.path.exists(os.path.join(RESULTS, f"pilot_lr{x:g}", "result.json"))]
    pil = {lr: json.load(open(os.path.join(RESULTS, f"pilot_lr{lr:g}", "result.json"))) for lr in lrs}
    bpb = {lr: r["val"]["bpb"] for lr, r in pil.items()}
    lr = pick_lr(bpb)
    if lr in PILOT_EDGE and PILOT_EDGE[lr] not in bpb:
        sys.exit(f"REFUSED: the winner {lr:g} is at the grid's edge and the pilot at {PILOT_EDGE[lr]:g} is missing")
    pilot_h = sum(r["train_hours"] for r in pil.values())
    hps = {k: v["s_per_step"] / 3600 for k, v in tm.items()}
    ratio = tm["e2k"]["s_per_step"] / tm["none"]["s_per_step"]
    per_step = hps["none"] * (1 + ratio - 0.8) + 2 * hps["e2k"] + hps["e16k"]          # T, its cooldown and the continuation
    budget = WEEKS_H - pilot_h - EX_H - EVAL_H - SWITCH_H
    tmax = round_chunk(budget / per_step)
    plan = dict(lr=lr, pilot_bpb={f"{k:g}": v for k, v in bpb.items()}, pilot_h=pilot_h, idle_s_per_step={k: v["s_per_step"] for k, v in tm.items()},
                idle_h_per_step=hps, ratio_h=ratio, budget_h=budget, T_max_steps=tmax, T_max_tokens=tmax * TOK_STEP,
                floor_steps=int(math.ceil(FLOOR * tmax / CHUNK_LONG)) * CHUNK_LONG, T_steps=None, T_h_steps=None)
    plan["floor_tokens"] = plan["floor_steps"] * TOK_STEP
    json.dump(plan, open(PLAN, "w"), indent=1)
    print(json.dumps(plan, indent=1))


def resume_test(a):
    """At e2k and e16k: 100 steps in one process against 50, a save, and 50 more in a new process; and a planted fault
    (the second process does not restore the data stream), which must differ. Losses and gradient norms of every step
    in hex and one digest of the GPU parameters, the GPU AdamW state and the host masters, moments, codes and scales."""
    base = "E:/SiliconLLM_Artifacts/sparse_capacity/f6/resume_test"
    out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), git_head=git("rev-parse", "HEAD"), schedule=TEST_SCHED, cells={})
    for arm_name in ("e2k", "e16k"):
        res = {}
        for mode in ("straight", "split", "planted"):
            d = os.path.join(base, f"{arm_name}_{mode}")
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
            lg = os.path.join(d, "stdout.log")
            if mode == "straight":
                codes = [launch(["--test", d, "--test-arm", arm_name, "--to", "100"], lg)]
            else:
                codes = [launch(["--test", d, "--test-arm", arm_name, "--to", "50"], lg),
                         launch(["--test", d, "--test-arm", arm_name, "--to", "100"] + (["--plant-no-data-restore"] if mode == "planted" else []), lg)]
            parts = sorted((f for f in os.listdir(d) if f.startswith("test_")), key=lambda f: int(f.split("_")[1]))
            js = [json.load(open(os.path.join(d, f))) for f in parts]
            res[mode] = dict(codes=codes, losses_hex=[x for j in js for x in j["losses_hex"]], gn_hex=[x for j in js for x in j["gn_hex"]],
                             digest=js[-1]["digest"] if js else None)
            print(f"{arm_name} {mode}: exit {codes} steps {len(res[mode]['losses_hex'])} digest {str(res[mode]['digest'])[:16]}", flush=True)
            for f in os.listdir(d):
                if f.endswith(".pt"):
                    os.remove(os.path.join(d, f))
        same = lambda x, y: x["digest"] == y["digest"] and x["losses_hex"] == y["losses_hex"] and x["gn_hex"] == y["gn_hex"] and len(x["losses_hex"]) == 100
        out["cells"][arm_name] = dict(res, split_equal=same(res["straight"], res["split"]), planted_differs=not same(res["straight"], res["planted"]))
        print(f"{arm_name}: split equal {out['cells'][arm_name]['split_equal']}, planted differs {out['cells'][arm_name]['planted_differs']}", flush=True)
    out["pass"] = all(c["split_equal"] and c["planted_differs"] for c in out["cells"].values())
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(RESULTS, "resume_parity.json"), "w"), indent=1)
    print("RESUME TEST", "PASS" if out["pass"] else "FAIL")


def drive_sim(slow, plant_spikes=True, idle=(0.85, 1.6, 3.1), crash=None):
    """The driver against a simulated child and clock. slow: a factor on the idle rates, or a function (run, hours
    since the launch) -> factor; a spike planted twice in e2k_s1 (the first restarts from the checkpoint before its
    block, the second makes it VOID); crash: {run: n}, the run's first n chunks after 100 h exit 1. Returns the state
    and whether every invariant held."""
    import tempfile
    g = globals(); keep = {k: g[k] for k in ("RESULTS", "STATE", "PLAN", "CKPT_ROOT", "launch", "ckpt_step", "now", "pause")}
    reg0 = R.REGISTERED
    tmp = tempfile.mkdtemp(prefix="sc6_drive_")
    clock = [1.0e9]; t_launch = clock[0]; ck = {}; spikes = []; seen = []; crashes = dict(crash or {})
    sf = slow if callable(slow) else (lambda r, h: slow)
    idle_s = dict(none=idle[0], e2k=idle[1], e16k=idle[2])
    hps = {k: v / 3600 for k, v in idle_s.items()}
    ratio = idle_s["e2k"] / idle_s["none"]
    budget = WEEKS_H - 9.0 - EX_H - EVAL_H - SWITCH_H
    tmax = round_chunk(budget / (hps["none"] * (1 + ratio - 0.8) + 2 * hps["e2k"] + hps["e16k"]))
    plan = dict(lr=1e-3, pilot_h=9.0, idle_h_per_step=hps, ratio_h=ratio, T_max_steps=tmax, T_steps=None, T_h_steps=None)
    def fake_launch(args, out_path):
        r = args[args.index("--run") + 1]; to = int(args[args.index("--to") + 1])
        c = ck.setdefault(r, {})
        if "--restart" in args:
            start = c[args[args.index("--restart") + 1]]
            if args[args.index("--restart") + 1] == "prev":
                c.pop("last", None)
        else:
            start = c.get("last", c.get("prev", ck.get("none_s0", {}).get("branch") if r == CONT else 0))
        seen.append((r, start, to, list(args)))
        rate = idle_s[RUNS[r][0]] * sf(r, (clock[0] - t_launch) / 3600)
        if crashes.get(r) and clock[0] - t_launch > 100 * 3600:
            crashes[r] -= 1; clock[0] += 600 * rate + 60
            return 1
        if plant_spikes and r == "e2k_s1" and start >= 20_000 * (len(spikes) + 1) and len(spikes) < 2 and "--skip-to" not in args:
            spikes.append(start); clock[0] += 1500 * rate + 120
            os.makedirs(os.path.join(RESULTS, r), exist_ok=True)
            with open(os.path.join(RESULTS, r, "train.jsonl"), "a") as fh:
                emit(fh, dict(kind="stop", why="spike", step=start + 1499, block_start=start + 1000))
            return 3
        clock[0] += (to - start) * rate + 120
        if "last" in c:
            c["prev"] = c["last"]
        c["last"] = to
        pl = json.load(open(PLAN))
        if r == "none_s0" and pl.get("T_steps") and to == cool_from(pl["T_steps"]):
            c["branch"] = to
        return 0
    try:
        g.update(RESULTS=tmp, STATE=os.path.join(tmp, "driver.json"), PLAN=os.path.join(tmp, "plan.json"),
                 CKPT_ROOT=os.path.join(tmp, "ck"), launch=fake_launch, now=lambda: clock[0],
                 pause=lambda sec: None, ckpt_step=lambda path: ck.get(os.path.basename(os.path.dirname(path)), {}).get(os.path.basename(path)[:-3]))
        R.REGISTERED = True
        json.dump(plan, open(PLAN, "w"))
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            drive(None)
        st = json.load(open(STATE)); plan = json.load(open(PLAN))
        alerts = open(os.path.join(tmp, "ALERT.txt")).read().splitlines() if os.path.exists(os.path.join(tmp, "ALERT.txt")) else []
    finally:
        g.update(keep); R.REGISTERED = reg0; shutil.rmtree(tmp, ignore_errors=True)
    why = []
    T = st["T_steps"]; labels = [d["label"] for d in st["decisions"]]
    if not T or not ({"72 h", "day 7", "day 14"} <= set(labels)):
        why.append(f"decisions {labels}")
    stopped = [r for r in MAIN if st["runs"][r]["status"].startswith("STOPPED")]
    for r in MAIN:
        ch = [c for c in st["chunks"] if c["run"] == r and c["code"] == 0]
        if any(b["from"] != a["to"] and "--restart" not in b["args"] for a, b in zip(ch, ch[1:])):
            why.append(f"{r}: chunks not contiguous")
        if any(c["from"] < cool_from(T) < c["to"] for c in ch):
            why.append(f"{r}: a chunk crosses the cooldown's start {cool_from(T)}")
        if (r != "e2k_s1" or not plant_spikes) and r not in stopped and (st["runs"][r]["status"] != "done" or ch[-1]["to"] != T):
            why.append(f"{r}: {st['runs'][r]['status']} at {ch[-1]['to']}")
    if "none_s0" not in stopped and not any(c["run"] == "none_s0" and c["to"] == cool_from(T) for c in st["chunks"]):
        why.append("no none_s0 chunk ends at 0.8 T")
    rs = [x for x in seen if x[0] == "e2k_s1" and "--skip-to" in x[3]]
    if plant_spikes and (len(spikes) != 2 or not rs or rs[0][1] != spikes[0] or int(rs[0][3][rs[0][3].index("--skip-to") + 1]) != spikes[0] + 1500
                         or not st["runs"]["e2k_s1"]["status"].startswith("VOID")):
        why.append(f"spikes {spikes}, restarts {[x[3] for x in rs]}, e2k_s1 {st['runs']['e2k_s1']['status']}")
    if plant_spikes and not any("e2k_s1 VOID" in x for x in alerts):
        why.append("no alert for the VOID run")
    for r, n in (crash or {}).items():
        if n >= 2 and (r not in stopped or not any(f"{r} STOPPED" in x for x in alerts)):
            why.append(f"{r} crashed twice but is {st['runs'][r]['status']}")
        if n == 1 and r in stopped:
            why.append(f"{r} crashed once and was stopped")
    cs = [c for c in st["chunks"] if c["run"] == CONT]
    deadline = st["launch"] + (WEEKS_H - plan["pilot_h"]) * 3600
    if stopped:
        if cs or st["runs"][CONT]["status"] != "waiting for the stopped runs":
            why.append(f"a main run is stopped, but the continuation is {st['runs'][CONT]['status']}")
    elif st.get("user_decides"):
        if st["runs"][CONT]["status"] != "waiting for the user" or cs:
            why.append("past 4 weeks, but the continuation ran")
        if not alerts:
            why.append("past 4 weeks without an alert")
    elif plan.get("T_h_steps"):
        if not cs or cs[0]["from"] != cool_from(T) or cs[-1]["to"] != plan["T_h_steps"] or st["runs"][CONT]["status"] != "done":
            why.append("the continuation did not run from 0.8 T to T_h")
        if any(c["to"] - c["from"] > CHUNK_LONG for c in st["chunks"]):
            why.append("a chunk longer than the long chunk")
    if not st.get("user_decides") and not stopped and st["finished"] > deadline - (EX_H + EVAL_H - 2) * 3600:
        why.append(f"ends {(st['finished'] - deadline) / 3600:+.1f} h from the deadline with the extras left, no alert")
    if T > plan["T_max_steps"] or (not st.get("user_decides") and T < int(math.ceil(FLOOR * plan["T_max_steps"] / CHUNK_LONG)) * CHUNK_LONG):
        why.append("T outside [floor, max]")
    Ts = [d["T_steps"] for d in st["decisions"] if "T_steps" in d and d.get("label") != "continuation"]
    return dict(st=st, plan=plan, ok=not why, why="; ".join(why), cases=[d.get("case") for d in st["decisions"]], Ts=Ts, alerts=alerts)


def selftest():
    res = []
    def check(name, ok, detail=""):
        res.append(bool(ok)); print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    plan = dict(T_max_steps=30 * CHUNK_LONG, ratio_h=2.0)
    rates = {r: 1e-3 for r in MAIN}
    steps = {r: 0 for r in MAIN}
    full = 30 * CHUNK_LONG * 4e-3 + (60 - 24) * CHUNK_LONG * 1e-3
    d = fit_T(plan, steps, rates, full + 1, 0)
    check("T rule: the idle maximum when it fits", d["T_steps"] == 30 * CHUNK_LONG and d["cont"], d["case"])
    d = fit_T(plan, steps, rates, 25 * CHUNK_LONG * 4e-3 + 1, 0)
    check("T rule: lower T without the continuation when the 4 weeks are short", d["T_steps"] < 30 * CHUNK_LONG and d["T_steps"] >= 23 * CHUNK_LONG, d)
    d = fit_T(plan, steps, rates, 1.0, 0)
    check("T rule: the floor and the user's decision when nothing fits", d["T_steps"] == 23 * CHUNK_LONG and d.get("user_decides"), d)
    d = fit_T(plan, {r: 20 * CHUNK_LONG for r in MAIN}, rates, 1.0, 20 * CHUNK_LONG, T_now=30 * CHUNK_LONG)
    check("T rule: no cut behind the furthest arm", cool_from(d["T_steps"]) > 20 * CHUNK_LONG and d["T_steps"] <= 30 * CHUNK_LONG, d)
    d = fit_T(plan, {r: 10 * CHUNK_LONG for r in MAIN}, rates, 1e9, 10 * CHUNK_LONG, T_now=27 * CHUNK_LONG)
    check("T rule: T never goes up at a check", d["T_steps"] == 27 * CHUNK_LONG, d)
    d = fit_T(plan, steps, rates, 29 * CHUNK_LONG * 4e-3 + 1, 0)
    check("T rule: the continuation leaves the fit before T goes below 0.9 T_max", d["T_steps"] == 29 * CHUNK_LONG and not d["cont"], d["case"])
    d = fit_T(plan, {r: 20 * CHUNK_LONG for r in MAIN}, rates, 1.0, 20 * CHUNK_LONG, T_now=26 * CHUNK_LONG)
    check("T rule: no change allowed and short of hours is the user's decision", d.get("user_decides") and d["T_steps"] == 26 * CHUNK_LONG, d)
    d = fit_T(plan, {"none_s0": 0, "e2k_s0": 0, "e16k_s0": 0}, rates, 30 * CHUNK_LONG * 3e-3 + 1, 0)
    check("T rule: a VOID run's steps are not budgeted", d["T_steps"] == 30 * CHUNK_LONG, d["case"])
    late = lambda r, h: 1.6 if r == "e16k_s0" and h > 14 * 24 else 1.0
    cut7 = lambda r, h: 1.0 if h < 72 else 1.5
    late2 = lambda r, h: 2.5 if h > 14 * 24 else 1.0
    for slow, spk, crash, label in ((1.10, True, None, "10% slower than idle"), (1.45, True, None, "45% slower than idle"),
                                    (1.60, False, None, "60% slower than idle, no spike"),
                                    (cut7, False, None, "idle for 72 h, then 50% slower (T goes down at day 7)"),
                                    (late, True, {"e2k_s0": 1}, "e16k 60% slower from day 15, one crash of e2k_s0"),
                                    (late2, False, None, "every run 2.5 times slower from day 15"),
                                    (1.0, False, {"e16k_s0": 2}, "e16k crashes twice")):
        sim = drive_sim(slow, spk, crash=crash)
        st, plan, ok, why = sim["st"], sim["plan"], sim["ok"], sim["why"]
        check(f"driver, 4 weeks simulated at {label}: chunks, T rule, spike restart, branch, continuation", ok,
              f"T {st['T_steps']} of max {plan['T_max_steps']}, T_h {plan.get('T_h_steps')}, "
              + ", ".join(f"{r} {v['status']}" for r, v in st["runs"].items()) + f"; T {sim['Ts']}; {sim['cases']}; alerts {len(sim['alerts'])}" + (f"; {why}" if why else ""))
        if slow is cut7:
            check("driver: T went down at day 7 and no arm was cut behind its cooldown", len(set(sim["Ts"])) > 1 and sim["Ts"][-1] < sim["Ts"][0] and ok, sim["Ts"])
        if slow is late2:
            check("driver: a main overrun after day 14 is an alert, and the continuation waits",
                  ok and any("the main runs need" in x for x in sim["alerts"]) and st["runs"][CONT]["status"] == "waiting for the user",
                  [x[:90] for x in sim["alerts"]])
        if slow is late:
            check("driver: a slowdown after day 14 is projected (alert or a finish within the 4 weeks)",
                  ok and ("projection" in st), st.get("projection"))
    print("SELFTEST (phase 6 driver)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})")
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("selftest", "resume-test", "time", "pilots", "plan-init", "drive"):
        g.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    return {"resume_test": resume_test, "time": timing, "pilots": pilots, "plan_init": plan_init, "drive": drive}[
        next(k for k in ("resume_test", "time", "pilots", "plan_init", "drive") if getattr(a, k))](a)


if __name__ == "__main__":
    main()
