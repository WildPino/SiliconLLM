#!/usr/bin/env python3
# Sparse Capacity, phase 6 core choice (F6_CORES_PROTOCOL.md): the verdict. It reads the result files and applies the
# registered rules; it chooses nothing outside them.
#   --pilot   the lr of each core (section 2)
#   --text    the core choice on text (section 3)
#   --dr      the D-R readings per core and the D-R design of phase 6 (section 4)
#   --selftest
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results", "sparse_capacity")
CORES = ("hybrid", "attn", "m2h")
PILOT_LRS = (1.5e-3, 3e-3)
DELTA = 0.010            # BPB margin: > 3 x the largest seed spread of phase 2 (0.0031, f2_m1/m4/m16 s0 vs s1)
TOP1_SPLIT = 0.005       # top-1 against BPB: > the largest seed spread of phase 2 (0.0026)
TIME_BAND = 0.15         # phase-6 hours within 15% count as equal (objection 8)
SIG_ABS, SIG_SE = 0.10, 4.0
EXEC_FLOOR = 0.5
F6_STEPS = 29296         # 240 M tokens at 8,192 per step
STATE = {"hybrid": 409_600, "attn": 851_968, "m2h": 409_600}
ENGINE = {"hybrid": "none for the mixers: phase 5's engine runs this core (Mamba-1 step and the window attention, logit parity PASS);"
                    " the f6 recipe changes weights only",
          "attn": "the RoPE window attention (128) in all 8 layers with its KV cache in the engine, and logit parity as in phase 5",
          "m2h": "the Mamba-2-style decode step in the engine (per-head state 64 x 96, scalar decay, conv 4 on xBC, gated RMSNorm"
                 " before out_proj) beside the window attention, and logit parity as in phase 5"}   # mixer state or KV values per token at D256 (section 1)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def stopped(path):
    if not os.path.exists(path):
        return None
    for l in open(path):
        r = json.loads(l)
        if r.get("kind") == "stop":
            return r.get("why")
    return None


def pilot(res=None, quiet=False):
    """For each core the lr of the lower mean loss over the last 100 of 1,000 steps; a pilot without a result (stopped)
    loses."""
    out = {}
    for c in CORES:
        rows = {}
        for lr in PILOT_LRS:
            r = (res or {}).get((c, lr)) if res is not None else load(os.path.join(RES, f"f6c_pilot_{c}_lr{lr:g}", "result.json"))
            if r is not None and math.isfinite(r["mean_loss_last100"]):
                rows[lr] = r["mean_loss_last100"]
        if not rows:
            if not quiet: print(f"PILOT {c}: NONE (no pilot finished)")
            continue
        out[c] = min(rows, key=rows.get)
        if not quiet: print(f"PILOT {c}: LR {out[c]:g}  (mean loss of steps 900-999: {', '.join(f'{k:g} {v:.4f}' for k, v in rows.items())})")
    return out


def phase6_hours(core):
    """The draft's three arms at D512 (small bank s0 and s1, e16k), 240 M tokens each, from the time cells; the hybrid
    takes the faster of today's scan and the lever (same maths)."""
    rows = [r for f in ("f6_cores_time.json", "f6_cores_time_e16k.json", "f6_cores_time_attnw.json")
            for r in (load(os.path.join(RES, f)) or {}).get("rows", [])]
    def best(E):
        v = [r[f"mb{r['best_mb']}"]["step_s_median"] for r in rows if r.get("core") == core and r.get("D") == 512
             and r.get("E") == E and r.get("best_mb") and (core != "attn" or "ropew" in r.get("mixers", []))]
        return min(v) if v else None                                         # attn: the parameter-matched rows only
    a = best(2048); b = best(16384)
    return None if a is None or b is None else F6_STEPS * (2 * a + b) / 3600


def text(res=None, hours=None, quiet=False):
    say = (lambda *x: None) if quiet else print
    valid = {}
    for c in CORES:
        d = os.path.join(RES, f"f6c_{c}_e2k_s0")
        if os.path.exists(d + "_fb"):                                       # the one rerun at the other pilot lr after a spike
            d += "_fb"
        r = (res or {}).get(c) if res is not None else load(os.path.join(d, "result.json"))
        why = None if res is not None else stopped(os.path.join(d, "train.jsonl"))
        if r is None or why:
            say(f"  {c}: VOID ({'stopped: ' + why if why else 'no result'})"); continue
        valid[c] = r
    hrs = {c: (hours or {}).get(c) if hours is not None else phase6_hours(c) for c in valid}
    for c, r in valid.items():
        v = r["val"]; k = r.get("k", {})
        say(f"  {c}: BPB {v['bpb']:.4f} (fitted temperature, half B: {v.get('bpb_B_tfit')}), top-1 {v['top1']:.4f};"
            f" K256 {k.get('256')}, K2048 {k.get('2048')}, K16384 {k.get('16384')}; explicit {r.get('e', {}).get('acc')};"
            f" state per token {STATE[c]:,}; phase-6 hours (D512, 3 arms) {hrs[c] and round(hrs[c])}")
    if len(valid) < 2:
        say("CORE CHOICE: NOT DECIDABLE (fewer than two valid cores)"); return None
    best = min(valid, key=lambda c: valid[c]["val"]["bpb"]); b0 = valid[best]["val"]
    tie = {c for c in valid if valid[c]["val"]["bpb"] - b0["bpb"] < DELTA}
    for c in valid:
        if c == best:
            continue
        if valid[c]["val"]["top1"] - b0["top1"] > TOP1_SPLIT and valid[c]["val"]["bpb"] - b0["bpb"] < 2 * DELTA:
            say(f"  {c}: top-1 above {best} by more than {TOP1_SPLIT}: joins the tie"); tie.add(c)
        tf, tb = valid[c]["val"].get("bpb_B_tfit"), b0.get("bpb_B_tfit")
        if tf is not None and tb is not None and tf - tb < DELTA / 2 and c not in tie:
            say(f"  {c}: at the fitted temperature within {DELTA / 2} of {best} (a calibration gap): joins the tie"); tie.add(c)
    tie = sorted(tie)
    if len(tie) == 1:
        choice, why = best, f"BPB lower than every other core by >= {DELTA}"
    else:
        h = {c: hrs[c] for c in tie}
        if any(v is None for v in h.values()):
            say(f"CORE CHOICE: TIE {tie} without the phase-6 hours: not decidable"); return None
        fast = min(h, key=h.get)
        near = [c for c in tie if h[c] <= h[fast] * (1 + TIME_BAND)]
        if len(near) == 1:
            choice, why = fast, f"tie within {DELTA} BPB among {tie}: the fewest phase-6 hours ({ {c: round(v) for c, v in h.items()} })"
        else:
            smin = min(STATE[c] for c in near); near2 = [c for c in near if STATE[c] == smin]
            choice = min(near2, key=lambda c: valid[c]["val"]["bpb"])
            why = (f"tie within {DELTA} BPB among {tie}, hours within {TIME_BAND:.0%} among {near}: the smaller state per token,"
                   f" then the lower BPB")
    say(f"CORE CHOICE: {choice} ({why})")
    say(f"ENGINE WORK FOR {choice}: {ENGINE[choice]}")
    conflict = choice == "attn" or "attn" in tie
    if conflict:
        say("CONFLICT: attention only " + ("is the choice" if choice == "attn" else "ties with the choice") + ": it changes the"
            " track's definition (SSM core plus bank) and the text is read at 512 tokens, where the KV cost against the state"
            " does not show; the choice goes to the user before phase 6")
    if res is None:
        json.dump(dict(choice=choice, why=why, tie=tie, engine=ENGINE[choice], conflict_attn=conflict),
                  open(os.path.join(RES, "f6c_text_verdict.json"), "w"), indent=1)
    return choice


def _sig(acc, se, ctl):
    m = acc - ctl
    return m >= SIG_ABS and m >= SIG_SE * max(se, 1e-9), m


def dr_core(r, say=print):
    p = r["p"]; cexe = r["aff"]["acc"]; lab = []; u = p["unseen"]; orc = r["oracle"]
    say(f"    execution ceiling (explicit aff, 2,048 pairs) {cexe:.3f}" + ("" if cexe >= EXEC_FLOOR else f" < {EXEC_FLOOR}: NO EXECUTION"))
    def sig(name, acc, se, ctl):
        ok, m = _sig(acc, se, ctl)
        say(f"    {name}: {acc:.3f} against {ctl:.3f}, margin {m:+.3f} ({m / max(se, 1e-9):.1f} SE) -> {'yes' if ok else 'no'}")
        return ok
    ex, de, un = p["ex"], p["demo"], p["undemo"]
    ctl_ex = max(ex["ctl_copy"], ex["ctl_blind"], u["apply"]["acc"], orc["ex"]["ctl_excl_par"]["exact"])
    ctl_de = max(de["ctl_copy"], de["ctl_blind"], u["apply"]["acc"], orc["demo"]["ctl_excl_par"]["exact"])
    ctl_un = max(un["ctl_copy"], un["ctl_blind"], u["apply"]["acc"])
    if sig("EX apply on new digits (from examples)", ex["apply"]["acc"], ex["apply"]["se_fn"], ctl_ex):
        lab.append("INDUCES")
    d_ok = sig("DEMO apply on new digits", de["apply"]["acc"], de["apply"]["se_fn"], ctl_de)
    se_g = (de["apply"]["se_fn"] ** 2 + ex["apply"]["se_fn"] ** 2) ** 0.5
    g_ok = sig("DEMO minus EX (the same examples, plus the definition)", de["apply"]["acc"] - ex["apply"]["acc"], se_g, 0.0)
    if d_ok and g_ok:
        lab.append("USES DEFINITIONS")
        if sig("UNDEMO apply, name only (from definition)", un["apply"]["acc"], un["apply"]["se_fn"], ctl_un):
            lab.append("APPLIES BY NAME")
    else:
        say("    UNDEMO apply: NOT MEASURABLE (the gate DEMO above EX fails: no definition is used even where demonstrated)"
            f"; reading {un['apply']['acc']:.3f}")
    if sig("UNDEMO recall of the definition (f_X = lin_..., in definitions as in training)", un["recall_d"]["acc"],
           un["recall_d"]["se_fn"], u["recall_d"]["acc"]):
        lab.append("HOLDS")
    say(f"    readings: recall in use lines {un['recall']['acc']:.3f} (unseen {u['recall']['acc']:.4f}), DEMO recall {de['recall_d']['acc']:.3f};"
        f" UNDEMO in context {un['incontext']['acc']:.3f} (another name's definition there {un['incontext_w']['acc']:.3f});"
        f" UNDEMO twin {un['explicit']['acc']:.3f}, chain of thought {un['cot']['acc']:.3f}; digits EX {ex['apply']['digit']},"
        f" DEMO {de['apply']['digit']}, UNDEMO {un['apply']['digit']}; seen-output share EX {orc['ex'].get('model_seen_output_share')},"
        f" DEMO {orc['demo'].get('model_seen_output_share')}; unseen names apply {u['apply']['acc']:.4f}, recall {u['recall_d']['acc']:.4f};"
        f" definitions per name {r.get('def_exposures')}")
    if cexe < EXEC_FLOOR:
        lab = [x for x in lab if x in ("HOLDS", "INDUCES")] + ["NO EXECUTION"]
    return lab


ROWS = (("APPLIES BY NAME", "the D-R gain test of phase 6 uses definition books, name only"),
        ("USES DEFINITIONS", "a definition is applied only for demonstrated names: the D-R gain test of phase 6 uses DEMO books "
                             "(definition plus examples on half the digits, asked on the other half)"),
        ("HOLDS", "definitions are held but not used: at D256 D-R on named procedures is a fact test; phase 6 repeats the "
                  "definition books (stage 2) on its D512 core beside the gain test"),
        (None, "no core holds a definition: phase 6 drops named procedures from D-R at every size and keeps the explicit and "
               "fact readings"))


def dr(res=None, choice=None, quiet=False):
    say = (lambda *x: None) if quiet else print
    out = {}
    for c in CORES:
        r = (res or {}).get(c) if res is not None else load(os.path.join(RES, f"f6c_t2_{c}_s0", "result.json"))
        if r is None:
            say(f"  {c}: no stage-2 result"); continue
        if r.get("capped"):
            say(f"  {c}: CAPPED at step {r['steps']}: not a reading"); continue
        say(f"  {c}:"); out[c] = dr_core(r, say); say(f"  {c}: {', '.join(out[c]) if out[c] else 'NOTHING'}")
    read = [c for c, v in out.items() if "NO EXECUTION" not in v]            # second review M11: only cores that execute
    if not read:
        say("D-R DESIGN FOR PHASE 6: NOT MEASURABLE (no core read with execution: " + (", ".join(out) or "none read") + ")")
        return out, None, False
    labs = {x for c in read for x in out[c]}
    row = next(i for i, (k, _) in enumerate(ROWS) if k is None or k in labs)
    d = ROWS[row][1]
    if "INDUCES" in labs:
        d += "; examples books are measurable with " + ", ".join(c for c, v in out.items() if "INDUCES" in v)
    say(f"D-R DESIGN FOR PHASE 6 (cores read: {', '.join(read)}" + (f"; not read: {', '.join(c for c in CORES if c not in read)}"
        if len(read) < len(CORES) else "") + "): " + d)
    if choice is None and res is None:
        tv = load(os.path.join(RES, "f6c_text_verdict.json")); choice = tv and tv["choice"]
    key = ROWS[row][0]
    conflict = bool(key and choice and (choice not in read or key not in out[choice]))
    if conflict:
        say(f"CONFLICT: the core chosen on text ({choice}) " + ("has no D-R reading" if choice not in read else f"lacks {key}")
            + f", which {[c for c in read if key in out[c]]} has: the choice goes to the user")
    return out, row, conflict


def induce_s1(r=None, quiet=False):
    """F6_CORES_EM1: the hybrid's stage 2 at seed 1, the same rule of INDUCES as dr_core (EX above the larger of its
    controls by >= 0.10 and 4 SE over functions). Prints HOLDS or DOES NOT HOLD; the core choice is not made here."""
    say = (lambda *x: None) if quiet else print
    if r is None:
        r = load(os.path.join(RES, "f6c_t2_hybrid_s1", "result.json"))
    if r is None or r.get("capped"):
        say("INDUCES AT SEED 1: NOT MEASURED (" + ("capped" if r else "no result") + ")"); return None
    say("  hybrid s1:"); lab = dr_core(r, say)
    ok = "INDUCES" in lab and "NO EXECUTION" not in lab
    say(f"INDUCES AT SEED 1: {'HOLDS' if ok else 'DOES NOT HOLD'} (labels {lab}); the core choice goes to the user"
        " (F6_CORES_EM1) with the phase-6 hours and the tokens per month of each core")
    return ok


def selftest():
    res = []
    def check(name, c):
        res.append(bool(c)); print(f"  {'ok  ' if c else 'FAIL'} {name}")
    P = {("hybrid", 1.5e-3): dict(mean_loss_last100=1.10), ("hybrid", 3e-3): dict(mean_loss_last100=1.05),
         ("attn", 1.5e-3): dict(mean_loss_last100=1.00), ("attn", 3e-3): dict(mean_loss_last100=float("nan")), ("m2h", 3e-3): dict(mean_loss_last100=1.2)}
    check("pilot: lower loss wins, a NaN pilot loses", pilot(P, True) == {"hybrid": 3e-3, "attn": 1.5e-3, "m2h": 3e-3})
    v = lambda b, t1=0.64, tf=None: dict(val=dict(bpb=b, top1=t1, bpb_B_tfit=b if tf is None else tf))
    H = {"hybrid": 140.0, "attn": 75.0, "m2h": 78.0}
    check("text: a clear winner", text({"hybrid": v(0.90), "attn": v(0.93), "m2h": v(0.92)}, H, True) == "hybrid")
    check("text: tie -> fewest hours unless within 15%, then state, then BPB",
          text({"hybrid": v(0.905), "attn": v(0.91), "m2h": v(0.908)}, H, True) == "m2h")
    check("text: tie, hours apart -> faster", text({"hybrid": v(0.905), "attn": v(0.912)}, H, True) == "attn")
    check("text: fitted temperature widens even when another core already ties (objection 7)",
          text({"hybrid": v(0.900), "m2h": v(0.905), "attn": v(0.912, tf=0.902)}, {"hybrid": 140, "m2h": 100, "attn": 75}, True) == "attn")
    check("text: top-1 split widens (within 2 delta)", text({"hybrid": v(0.90, 0.640), "attn": v(0.915, 0.647)}, H, True) == "attn")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        text({"hybrid": v(0.905), "attn": v(0.91), "m2h": v(0.908)}, H, False)
    check("text: attn in the tie -> CONFLICT printed, engine line for the choice", "CONFLICT: attention only ties" in buf.getvalue()
          and "ENGINE WORK FOR m2h: the Mamba-2-style decode step" in buf.getvalue())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        text({"hybrid": v(0.90), "attn": v(0.93), "m2h": v(0.92)}, H, False)
    check("text: attn out of the tie -> no CONFLICT", "CONFLICT" not in buf.getvalue() and "ENGINE WORK FOR hybrid" in buf.getvalue())
    check("text: one valid core is not decidable", text({"hybrid": v(0.9)}, H, True) is None)
    def R(ex, de, un, rec, unr=0.0, aff=0.93):
        st = lambda a, se=0.01: dict(acc=a, se_fn=se, digit=[0] * 4)
        bk = lambda a: dict(apply=st(a), ctl_copy=0.0, ctl_blind=0.002, explicit=st(0.9), recall=st(0.0), recall_d=st(rec),
                            incontext=st(0.1), incontext_w=st(0.0), cot=st(rec * 0.9))
        return dict(aff=dict(acc=aff), p=dict(ex=bk(ex), demo=bk(de), undemo=bk(un),
                                             unseen=dict(apply=dict(acc=0.0005), recall=dict(acc=0.0), recall_d=dict(acc=unr))),
                    oracle=dict(ex=dict(ctl_excl_par=dict(exact=0.023)), demo=dict(ctl_excl_par=dict(exact=0.023))))
    o, row, _ = dr({"hybrid": R(0.001, 0.002, 0.001, 0.3)}, "hybrid", True)
    check("dr: holds only -> fact-test closure (row 3), UNDEMO not measurable", o["hybrid"] == ["HOLDS"] and row == 2)
    o, row, _ = dr({"hybrid": R(0.001, 0.4, 0.001, 0.3)}, "hybrid", True)
    check("dr: DEMO gate passes, UNDEMO no -> DEMO books (row 2)", o["hybrid"] == ["USES DEFINITIONS", "HOLDS"] and row == 1)
    o, row, c = dr({"hybrid": R(0.001, 0.4, 0.001, 0.3), "m2h": R(0.001, 0.4, 0.3, 0.3)}, "hybrid", True)
    check("dr: another core applies by name -> row 1 and CONFLICT", row == 0 and c)
    o, row, _ = dr({"hybrid": R(0.3, 0.35, 0.0, 0.0)}, "hybrid", True)
    check("dr: DEMO not above EX by 0.10 -> gate fails even if DEMO is high", "USES DEFINITIONS" not in o["hybrid"] and "INDUCES" in o["hybrid"])
    o, row, _ = dr({"hybrid": R(0.001, 0.4, 0.3, 0.3, aff=0.3)}, "hybrid", True)
    check("dr: no execution keeps only HOLDS / INDUCES", o["hybrid"] == ["HOLDS", "NO EXECUTION"])
    o, row, _ = dr({"hybrid": R(0.0, 0.0, 0.0, 0.05)}, "hybrid", True)
    check("dr: nothing -> row 4", o["hybrid"] == [] and row == 3)
    check("induce_s1: same rule as INDUCES", induce_s1(R(0.161, 0.19, 0.0, 0.99), True) is True
          and induce_s1(R(0.09, 0.1, 0.0, 0.99), True) is False and induce_s1(R(0.3, 0.3, 0.0, 0.99, aff=0.3), True) is False)
    o, row, c = dr({}, "hybrid", True)
    check("dr: no core read -> NOT MEASURABLE, not a closure (second review B1)", row is None and not c)
    o, row, c = dr({"m2h": R(0.001, 0.002, 0.001, 0.3)}, "hybrid", True)
    check("dr: the chosen core not read -> CONFLICT", row == 2 and c)
    o, row, c = dr({"hybrid": R(0.001, 0.4, 0.3, 0.3, aff=0.3), "m2h": R(0.0, 0.0, 0.0, 0.0)}, "m2h", True)
    check("dr: a core without execution does not set the row (M11)", row == 3)
    o, row, _ = dr({"hybrid": R(0.001, 0.002, 0.001, 0.3, unr=0.25)}, "hybrid", True)
    check("dr: HOLDS against unseen names in the same definition context (B2)", o["hybrid"] == [] and row == 3)
    check("text: top-1 widening bounded at 2 delta (M6)", text({"hybrid": v(0.90, 0.640), "attn": v(0.925, 0.650)}, H, True) == "hybrid")
    print("SELFTEST (sc6_verdict)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})"); return all(res)


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    for f in ("pilot", "text", "dr", "induce_s1", "selftest"):
        g.add_argument("--" + f, action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.pilot:
        out = pilot(); sys.exit(0 if len(out) == len(CORES) else 3)
    if a.text:
        sys.exit(0 if text() else 3)
    if a.induce_s1:
        sys.exit(0 if induce_s1() is not None else 3)
    dr()


if __name__ == "__main__":
    main()
