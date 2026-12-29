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


# ------------------------------------------------------------------------------------------------------ F6_ENGRAM
ENG_MULTS = (1.0, 5.0)        # the table lr multipliers of the pilot (5: the paper, section 4.1)
CHECK_TOL = {2000: 0.010, 4000: 0.004}   # the fused scan's training check: curve BPB (G0 of phase 4; at 4,000 steps the
                                         # sigma of a difference of phase 4, reviewer objection 2)
LOSS_TOL = 0.010              # paired training losses over steps 2,000-4,000: mean difference and drift (half 2 - half 1)
PARITY = ("f6e_parity_hybrid.json", "f6e_parity_hybrid_engram.json")   # fused/lever on the trained checkpoints
SIG_K = (0.05, 4.0)           # a K difference counts at >= 0.05 and >= 4 SE (binomial, the two arms)
INERT_BPB = 0.006             # the table is inert if it gains < 2 seed spreads (0.003, F6_CORES) over the empty table ...
BITS = {"bank": "ternary, 2 bits stored per weight", "table": "FP8 e4m3, 8 bits per value plus a scale per row"}
# F6_ENGRAM_EM1, the equal-bytes cell: the same rules against the same bank and empty table, with the table trained at
# 2 bits (hybrid_engram2); its own pilot, parity file and verdict file, no stage readings
FORMS = {"fp8": dict(core="hybrid_engram", parity=PARITY, out="f6e_verdict.json", bits=BITS["table"], scope="equal parameters, not equal bytes"),
         "2bit": dict(core="hybrid_engram2", parity=("f6e_parity_hybrid.json", "f6e_parity_hybrid_engram2.json"), out="f6e_bytes_verdict.json",
                      bits="ternary, 2 bits stored per value plus a scale per row of 32 (fewer code bits and fewer scales than the bank: sc6_engram.bytes_equal)",
                      scope="equal bytes: the table at most the bank's code bits and scales")}
K_N = {"2048": 2048, "16384": 4096}


def curves(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if r.get("kind") == "curve":
                out[r["step"]] = r["bpb"]
    return out


def step_losses(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if r.get("kind") == "step":
                out[r["step"]] = r["loss"]
    return out


def engram_check(ref=None, new=None, lref=None, lnew=None, quiet=False):
    """F6_ENGRAM section 4, rule 1: the hybrid with the fused scan against the F6_CORES hybrid run (lever), same init,
    data and lr: curve BPB within CHECK_TOL at steps 2,000 and 4,000, and the paired training losses logged over steps
    2,000-4,000 (every 50) with a mean difference and a drift within LOSS_TOL."""
    say = (lambda *x: None) if quiet else print
    ref = ref if ref is not None else curves(os.path.join(RES, "f6c_hybrid_e2k_s0", "train.jsonl"))
    new = new if new is not None else curves(os.path.join(RES, "f6c_hybrid_fused_e2k_s0", "train.jsonl"))
    lref = lref if lref is not None else step_losses(os.path.join(RES, "f6c_hybrid_e2k_s0", "train.jsonl"))
    lnew = lnew if lnew is not None else step_losses(os.path.join(RES, "f6c_hybrid_fused_e2k_s0", "train.jsonl"))
    ok = True
    for st in (0, 2000, 4000):
        if st in ref and st in new:
            d = new[st] - ref[st]; tol = CHECK_TOL.get(st)
            say(f"  step {st}: fused {new[st]:.4f}, lever {ref[st]:.4f}, difference {d:+.4f}" + (f" (tolerance {tol})" if tol else ""))
            if tol is not None and abs(d) > tol:
                ok = False
        elif st in CHECK_TOL:
            say(f"  step {st}: missing"); ok = False
    ks = sorted(k for k in lnew if 2000 <= k < 4000 and k in lref)
    if len(ks) < 10:
        say("  training losses 2,000-4,000: too few paired steps"); ok = False
    else:
        diff = [lnew[k] - lref[k] for k in ks]; h = len(diff) // 2
        mean = sum(diff) / len(diff); drift = sum(diff[h:]) / (len(diff) - h) - sum(diff[:h]) / h
        say(f"  training losses, {len(ks)} paired steps 2,000-4,000: mean difference {mean:+.4f}, drift {drift:+.4f} (tolerance {LOSS_TOL})")
        ok = ok and abs(mean) <= LOSS_TOL and abs(drift) <= LOSS_TOL
    say(f"FUSED SCAN CHECK: {'PASS' if ok else 'FAIL'}")
    return ok


def engram_pilot(res=None, quiet=False, core="hybrid_engram"):
    say = (lambda *x: None) if quiet else print
    rows = {}
    for tm in ENG_MULTS:
        r = (res or {}).get(tm) if res is not None else load(os.path.join(RES, f"f6c_pilot_{core}_lr0.003_tm{tm:g}", "result.json"))
        if r is not None and math.isfinite(r["mean_loss_last100"]):
            rows[tm] = r["mean_loss_last100"]
    if not rows:
        say("PILOT TABLE MULT: NONE"); return None
    tm = min(rows, key=rows.get)
    say(f"PILOT TABLE MULT: {tm:g}  (mean loss of steps 900-999: {', '.join(f'{k:g} {v:.4f}' for k, v in rows.items())})")
    return tm


def _kdiff(a, b, size):
    n = K_N[size]; pa, pb = a["k"][size], b["k"][size]
    se = math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n)
    return pa - pb, se


def _ksig(d, se):
    return abs(d) >= SIG_K[0] and abs(d) >= SIG_K[1] * max(se, 1e-9)


def engram(res=None, quiet=False, form="fp8"):
    """F6_ENGRAM section 4 (form "fp8"), or F6_ENGRAM_EM1, the same rules with the 2-bit table (form "2bit").
    res (tests): dict(bank=, table=, dense=, bank_t2=, table_t2=) of result dicts."""
    say = (lambda *x: None) if quiet else print
    F = FORMS[form]
    def get(name, d):
        if res is not None:
            return res.get(name)
        p = os.path.join(RES, d)
        if name == "table" and os.path.exists(p + "_fb"):
            p += "_fb"
        if stopped(os.path.join(p, "train.jsonl")):
            say(f"  {name}: VOID (stopped: {stopped(os.path.join(p, 'train.jsonl'))})"); return None
        return load(os.path.join(p, "result.json"))
    bank, table, dense = get("bank", "f6c_hybrid_e2k_s0"), get("table", f"f6c_{F['core']}_e2k_s0"), get("dense", "f6c_hybrid_empty_e2k_s0")
    bt2, tt2 = (get("bank_t2", "f6c_t2_hybrid_s0"), get("table_t2", "f6c_t2_hybrid_engram_s0")) if form == "fp8" else (None, None)
    if bank is None or table is None:
        say("CLAIM (d) AT D256: NOT MEASURED (no valid bank or table run)"); return None
    say(f"  storage: bank {BITS['bank']}; table {F['bits']} ({F['scope']})")
    par = (res or {}).get("parity") if res is not None else [load(os.path.join(RES, p)) for p in F["parity"]]
    par_ok = par is not None and all(p is not None and p.get("ok") for p in par)
    for p in par or []:
        if p:
            say(f"  fused/lever parity on the trained {p['core']}: BPB {p['d_bpb']:+.6f}, gradient cosine {p['grad_cos']:.5f} -> {'PASS' if p['ok'] else 'FAIL'}")
    if not par_ok:
        say("  fused/lever parity: missing or FAIL")
    for nm, r in (("bank (e2k, F6_CORES)", bank), ("table (Engram-style, %s)" % form, table), ("empty table (no memory)", dense)):
        if r is None:
            say(f"  {nm}: no result"); continue
        v = r["val"]; k = r["k"]
        say(f"  {nm}: BPB {v['bpb']:.4f} (half B: T=1 {v.get('bpb_B_t1')}, fitted {v.get('bpb_B_tfit')}), top-1 {v['top1']:.4f};"
            f" K256 {k['256']:.3f}, K2048 {k['2048']:.3f}, K16384 {k['16384']:.4f}; explicit (phase 4) {r['e']['acc']:.3f};"
            f" train hours {r.get('train_hours', 0):.1f}" + (f"; gate {r['gate']}" if r.get("gate") else ""))
    for k, lab in (("val_table_ternary", "table read in ternary"), ("val_table_off", "table output set to zero")):
        if table.get(k):
            say(f"  reading, {lab}: BPB {table[k]['bpb']:.4f} (fp8 {table['val']['bpb']:.4f})")
    d = table["val"]["bpb"] - bank["val"]["bpb"]
    dfit = None
    if table["val"].get("bpb_B_tfit") is not None and bank["val"].get("bpb_B_tfit") is not None:
        dfit = table["val"]["bpb_B_tfit"] - bank["val"]["bpb_B_tfit"]
    r1 = "BANK" if d >= DELTA else "TABLE" if d <= -DELTA else "TIE"
    if r1 != "TIE" and dfit is not None and math.copysign(1, d) * dfit < DELTA / 2:
        say(f"  text: at the temperature fitted on half A, half B gives {dfit:+.4f} (< {DELTA / 2} in the direction of d): a calibration gap, TIE"); r1 = "TIE"
    dt1 = table["val"]["top1"] - bank["val"]["top1"]
    if (r1 == "BANK" and dt1 > TOP1_SPLIT) or (r1 == "TABLE" and -dt1 > TOP1_SPLIT):
        say(f"  text: top-1 goes the other way by {abs(dt1):.4f} (> {TOP1_SPLIT}): TIE"); r1 = "TIE"
    say(f"  R1 text: table - bank BPB {d:+.4f} (fitted, half B {dfit if dfit is None else round(dfit, 4)}), top-1 bank - table"
        f" {bank['val']['top1'] - table['val']['top1']:+.4f} -> {r1}")
    r2 = "TIE"; votes = {}
    for size in ("2048", "16384"):
        kd, se = _kdiff(bank, table, size)
        sig = _ksig(kd, se)
        say(f"  R2 memory K{size}: bank - table {kd:+.4f} ({kd / max(se, 1e-9):.1f} SE) -> {'counts' if sig else 'no'}")
        if sig:
            votes[size] = "BANK" if kd > 0 else "TABLE"
    if len(set(votes.values())) > 1:
        say(f"  R2: the two books disagree ({votes}): TIE"); r2 = "TIE"
    elif votes:
        r2 = list(votes.values())[0]
    say(f"  R2 memory -> {r2}")
    inert = None
    if dense is not None:
        gt = dense["val"]["bpb"] - table["val"]["bpb"]; gb = dense["val"]["bpb"] - bank["val"]["bpb"]
        kup = []
        for size in ("2048", "16384"):
            kd, se = _kdiff(table, dense, size)
            kup.append(kd > 0 and _ksig(kd, se))
            say(f"  control K{size}: table - empty {kd:+.4f} ({kd / max(se, 1e-9):.1f} SE)")
        inert = gt < INERT_BPB and not any(kup)
        say(f"  control: gain over the empty table, bank {gb:+.4f} BPB, table {gt:+.4f} BPB -> table {'INERT' if inert else 'works'}")
    if r1 != "TIE":
        side = r1
    else:
        side = r2
    if r1 != "TIE" and r2 != "TIE" and r1 != r2:
        say(f"  conflict: text says {r1}, memory says {r2}; the text decides (primary), the conflict is reported")
    if not par_ok:
        verdict = "NOT DECIDED (the fused/lever parity on the trained checkpoints is missing or fails: the arms are not paired)"
    elif inert is None:
        verdict = "NOT DECIDED (no valid empty-table control)"
    elif inert:
        verdict = "NOT DECIDED (the table is inert at this scale: it does not show that the bank beats a working table)"
    elif form == "2bit":
        verdict = {"BANK": "SHOWN IN THE 2-BIT FORM (the bank beats the table trained at 2 bits, at equal bytes; next the FP8 table with ~25 M parameters)",
                   "TABLE": "AGAINST AT EQUAL BYTES (the table trained at 2 bits beats the bank with fewer code bits and scales)",
                   "TIE": "TIE AT EQUAL BYTES (equal on text and memory with the table trained at 2 bits)"}[side]
    else:
        verdict = {"BANK": "SHOWN (the bank beats a pure Engram-style table holding all the sparse capacity, at equal parameters; D256, code, V 2,048)",
                   "TABLE": "AGAINST (the table beats the bank at equal parameters; the table has more bits per parameter: equal-bytes cell next)",
                   "TIE": "TIE (equal on text and memory at equal parameters; the table has more bits per parameter: equal-bytes cell next)"}[side]
    if inert and form == "2bit":
        verdict = "NOT DECIDED (the table trained at 2 bits is inert: the FP8 table with ~25 M parameters is the equal-bytes form)"
    say(f"CLAIM (d) AT D256{' (EQUAL BYTES)' if form == '2bit' else ''}: {verdict}")
    if bt2 is not None and tt2 is not None:
        for nm, r in (("bank", bt2), ("table", tt2)):
            ex = r["p"]["ex"]["apply"]
            say(f"  reading, stage 2 {nm}: explicit aff {r['aff']['acc']:.3f}, EX {ex['acc']:.3f} (SE {ex['se_fn']:.3f}), digits {ex['digit']}")
            dr_core(r, (lambda *x: None) if quiet else (lambda x: print("  " + x)))
        e1, e2 = bt2["p"]["ex"]["apply"], tt2["p"]["ex"]["apply"]
        say(f"  reading: EX bank - table {e1['acc'] - e2['acc']:+.3f} ({(e1['acc'] - e2['acc']) / max((e1['se_fn'] ** 2 + e2['se_fn'] ** 2) ** 0.5, 1e-9):.1f} SE)")
    if res is None:
        json.dump(dict(r1=r1, r2=r2, inert=inert, verdict=verdict, d_bpb=d, d_bpb_fit=dfit),
                  open(os.path.join(RES, F["out"]), "w"), indent=1)
    return verdict


# ------------------------------------------------------------------------------------------------------ F6_MIXED
# F6_MIXED_PROTOCOL.md section 4: the mix (bank of 1,536 experts plus the 2-bit table at 24.6% of the sparse
# parameters) against the bank (F6_CORES) and the 2-bit table (EM1); the bankless arm gives the module's own effect
MIX_SCOPE = "D256, code, at 24.6%"
K_RANGE = (0.05, 0.95)        # a K book counts only where each of the three arms is inside (saturation, reviewer 2)
MIX_PARITY = ("f6e_parity_hybrid.json", "f6e_parity_hybrid_engram2.json", "f6e_parity_hybrid_mixed.json")


def _text_vs(mix, other, margin):
    """The mix against one arm on text: MIXED if BPB(mix) <= BPB(other) - margin, OTHER if BPB(mix) >= BPB(other) +
    DELTA, else TIE. The guards of F6_ENGRAM section 4 turn a side into a TIE: the gap at the temperature fitted on half
    A, read on half B, below DELTA / 2 in the direction of the raw gap; top-1 the other way by more than TOP1_SPLIT."""
    d = mix["val"]["bpb"] - other["val"]["bpb"]
    tf, to = mix["val"].get("bpb_B_tfit"), other["val"].get("bpb_B_tfit")
    dfit = tf - to if tf is not None and to is not None else None
    r = "MIXED" if d <= -margin else "OTHER" if d >= DELTA else "TIE"
    why = ""
    if r != "TIE" and dfit is not None and math.copysign(1, d) * dfit < DELTA / 2:
        r, why = "TIE", f"calibration gap (half B at the fitted temperature {dfit:+.4f})"
    dt1 = mix["val"]["top1"] - other["val"]["top1"]
    if (r == "MIXED" and -dt1 > TOP1_SPLIT) or (r == "OTHER" and dt1 > TOP1_SPLIT):
        r, why = "TIE", f"top-1 the other way by {abs(dt1):.4f}"
    return r, d, dfit, why


def mixed(res=None, quiet=False):
    """F6_MIXED section 4. res (tests): dict(bank=, table=, mix=, empty=, dense=, parity=, ...) of result dicts."""
    say = (lambda *x: None) if quiet else print
    def get(name, d):
        if res is not None:
            return res.get(name)
        p = os.path.join(RES, d)
        if name in ("mix", "table") and os.path.exists(p + "_fb"):
            p += "_fb"
        why = stopped(os.path.join(p, "train.jsonl"))
        if why:
            say(f"  {name}: VOID (stopped: {why})"); return None
        return load(os.path.join(p, "result.json"))
    bank, table, mix = get("bank", "f6c_hybrid_e2k_s0"), get("table", "f6c_hybrid_engram2_e2k_s0"), get("mix", "f6c_hybrid_mixed_e2k_s0")
    empty, dense = get("empty", "f6c_hybrid_empty_e2k_s0"), get("dense", "f6c_hybrid_dense_e2k_s0")
    def out(verdict, **kw):
        say(f"MIXED CELL ({MIX_SCOPE}): {verdict}")
        if res is None:
            json.dump(dict(verdict=verdict, **kw), open(os.path.join(RES, "f6m_verdict.json"), "w"), indent=1)
        return verdict
    if bank is None or table is None or mix is None:
        return out("NOT DECIDED (VOID: no valid bank, table or mix run; the cause is fixed and the step repeated)")
    if empty is None or dense is None:
        return out("NOT DECIDED (no valid empty-table or bankless arm: the module's own effect is not measured)")
    par = (res or {}).get("parity") if res is not None else [load(os.path.join(RES, p)) for p in MIX_PARITY]
    par_ok = par is not None and len(par) == len(MIX_PARITY) and all(p is not None and p.get("ok") for p in par)
    for p in par or []:
        if p:
            say(f"  fused/lever parity on the trained {p['core']}: BPB {p['d_bpb']:+.6f}, gradient cosine {p['grad_cos']:.5f} -> {'PASS' if p['ok'] else 'FAIL'}")
    for nm, r in (("bank (e2k, F6_CORES)", bank), ("table (2-bit, EM1)", table), ("mix (bank 1,536 + 2-bit table)", mix),
                  ("empty table", empty), ("bankless", dense)):
        v = r["val"]; k = r["k"]
        say(f"  {nm}: BPB {v['bpb']:.4f} (half B: T=1 {v.get('bpb_B_t1')}, fitted {v.get('bpb_B_tfit')}), top-1 {v['top1']:.4f};"
            f" K256 {k['256']:.3f}, K2048 {k['2048']:.3f}, K16384 {k['16384']:.4f}; explicit (phase 4) {r['e']['acc']:.3f};"
            f" train hours {r.get('train_hours', 0):.1f}" + (f"; gate {r['gate']}" if r.get("gate") else "")
            + (f"; expert usage eff_min {r['usage']['eff_min']:.3f}" if r.get("usage") else ""))
    eff = dense["val"]["bpb"] - empty["val"]["bpb"]
    m_bank = DELTA + max(0.0, eff)
    say(f"  the module's own effect without memory: bankless - empty table {eff:+.4f} BPB -> margin against the bank {m_bank:.4f}")
    t_tab = _text_vs(mix, table, DELTA); t_bnk = _text_vs(mix, bank, m_bank)
    for nm, (r, d, dfit, why), mg in (("table", t_tab, DELTA), ("bank", t_bnk, m_bank)):
        say(f"  text, mix - {nm}: BPB {d:+.4f} (fitted, half B {dfit if dfit is None else round(dfit, 4)}; margin {mg:.4f})"
            f" -> {r}" + (f" ({why})" if why else ""))
    books = [b for b in ("2048", "16384") if all(K_RANGE[0] <= x["k"][b] <= K_RANGE[1] for x in (bank, table, mix))]
    votes = {}
    for b in ("2048", "16384"):
        if b not in books:
            say(f"  K{b}: does not count (an arm outside {K_RANGE[0]}-{K_RANGE[1]}: bank {bank['k'][b]:.4f}, table {table['k'][b]:.4f}, mix {mix['k'][b]:.4f})")
            continue
        for nm, o in (("table", table), ("bank", bank)):
            kd, se = _kdiff(mix, o, b); sig = _ksig(kd, se)
            votes[(b, nm)] = ("MIXED" if kd > 0 else "OTHER") if sig else "TIE"
            say(f"  K{b}: mix - {nm} {kd:+.4f} ({kd / max(se, 1e-9):.1f} SE) -> {votes[(b, nm)]}")
    against = any(v == "OTHER" for v in votes.values())
    ahead = lambda nms: bool(books) and all(votes[(b, n)] == "MIXED" for b in books for n in nms)
    text_both = t_tab[0] == "MIXED" and t_bnk[0] == "MIXED"
    text_tie = not text_both and "OTHER" not in (t_tab[0], t_bnk[0])
    both = not against and (text_both or (text_tie and ahead(("table", "bank"))))
    only_table = not both and not any(votes.get((b, "table")) == "OTHER" for b in books) and (
        t_tab[0] == "MIXED" or (t_tab[0] == "TIE" and ahead(("table",))))
    off = mix.get("val_table_off"); koff = mix.get("k_table_off")
    inert = None
    if off is not None:
        g = off["bpb"] - mix["val"]["bpb"]; falls = []
        for b in books:
            if koff is not None:
                kd, se = _kdiff(mix, dict(k=koff), b); falls.append(kd > 0 and _ksig(kd, se))
        inert = g < INERT_BPB and not any(falls)
        say(f"  table output set to zero in the mix: BPB {off['bpb']:.4f} ({g:+.4f}); K with the table off {koff and {b: round(koff[b], 4) for b in ('2048', '16384')}}"
            f" -> table {'INERT' if inert else 'works'} in the mix")
    t2 = {nm: (res or {}).get(nm + "_t2") if res is not None else load(os.path.join(RES, f"f6c_t2_{c}_s0", "result.json"))
          for nm, c in (("bank", "hybrid"), ("table", "hybrid_engram2"), ("mix", "hybrid_mixed"))}
    if t2["mix"] is not None:
        em = t2["mix"]["p"]["ex"]["apply"]
        for nm in ("bank", "table"):
            if t2[nm] is not None:
                eo = t2[nm]["p"]["ex"]["apply"]; se = (em["se_fn"] ** 2 + eo["se_fn"] ** 2) ** 0.5
                say(f"  reading, EX of stage 2: mix {em['acc']:.3f} - {nm} {eo['acc']:.3f} = {em['acc'] - eo['acc']:+.3f} ({(em['acc'] - eo['acc']) / max(se, 1e-9):.1f} SE)")
    if res is None:                                                          # equal hours, from the logged curves (a reading)
        cm, ct = curves(os.path.join(RES, "f6c_hybrid_mixed_e2k_s0", "train.jsonl")), curves(os.path.join(RES, "f6c_hybrid_engram2_e2k_s0", "train.jsonl"))
        if cm and ct and mix.get("train_hours") and table.get("train_hours"):
            st = min((s_ for s_ in cm if s_ > 0), key=lambda s_: abs(s_ - table["train_hours"] / mix["train_hours"] * F6_STEPS))
            fin = max(ct)
            say(f"  reading, equal hours: the mix at step {st} (~{table['train_hours']:.1f} h) curve BPB {cm[st]:.4f}, the table at the end"
                f" {ct[fin]:.4f}; the table's own gain from step {st} to the end {ct.get(st, float('nan')) - ct[fin]:+.4f}")
        cfg = load(os.path.join(RES, "f6c_hybrid_mixed_e2k_s0", "config.json"))
        if cfg:
            say(f"  reading, bytes of the mix: {cfg.get('params', {}).get('bytes')}")
        cpu = load(os.path.join(RES, "f6m_cpu_read.json"))
        say(f"  reading, CPU read of the table: {cpu.get('summary') if cpu else 'not measured yet'}")
    kw = dict(text_table=t_tab[0], text_bank=t_bnk[0], books=books, votes={f"{b} {n}": v for (b, n), v in votes.items()}, inert=inert,
              module_effect=eff, margin_bank=m_bank, d_table=t_tab[1], d_bank=t_bnk[1])
    if not par_ok:
        return out("NOT DECIDED (the fused/lever parity on the trained checkpoints is missing or fails)", **kw)
    if inert is None:
        return out("NOT DECIDED (no reading with the table output at zero)", **kw)
    if inert:
        return out("NOT DECIDED (the table is inert in the mix at 24.6%: the mix was not tested)", **kw)
    if t_bnk[1] >= DELTA:
        return out("CONSISTENCY CHECK (the mix is worse than the bank by delta: aux, router, gate and pilot are inspected for a defect before any reading)", **kw)
    if both:
        return out("BETTER THAN BOTH (at 24.6%: proposal, phase 6 with the mix at this share, with the equal-hours and CPU readings)", **kw)
    if only_table:
        return out("BETTER THAN THE TABLE ONLY (at 24.6%: the mix beats the 2-bit table but not the bank by its margin; the choice goes back to the user)", **kw)
    return out("EQUAL TO THE TABLE OR WORSE (at 24.6%: proposal, phase 6 with the table, with the equal-hours and CPU readings)", **kw)


S2_ARMS = (("bank", "hybrid"), ("table", "hybrid_engram2"), ("mix", "hybrid_mixed"))


def stage2_seeds(res=None, quiet=False):
    """F6_MIXED_EM1: the D-R stage 2 readings of the bank, the 2-bit table and the mix at seeds 0 and 1 (a reading, no
    rule). res (tests): {(arm, seed): result dict}. Returns {arm: {seed: readings}} and writes f6m_stage2_seeds.json."""
    say = (lambda *x: None) if quiet else print
    out = {}
    for nm, core in S2_ARMS:
        for sd in (0, 1):
            r = res.get((nm, sd)) if res is not None else load(os.path.join(RES, f"f6c_t2_{core}_s{sd}", "result.json"))
            if r is None:
                say(f"  {nm} s{sd}: not run"); continue
            p, o = r["p"], r.get("oracle", {})
            ex, de, un = p["ex"], p["demo"], p["undemo"]
            rd = dict(ex=ex["apply"]["acc"], ex_se=ex["apply"]["se_fn"], ex_digits=ex["apply"].get("digit"),
                      demo=de["apply"]["acc"], undemo=un["apply"]["acc"], explicit=ex["explicit"]["acc"],
                      recall_d=(de["recall_d"]["acc"], un["recall_d"]["acc"]), recall_use=(de["recall"]["acc"], un["recall"]["acc"]),
                      seen=(o.get("ex", {}).get("model_seen_output_share"), o.get("demo", {}).get("model_seen_output_share")),
                      bpb=r["val"]["bpb"], top1=r["val"]["top1"], k2048=r.get("k", {}).get("2048"))
            out.setdefault(nm, {})[sd] = rd
            say(f"  {nm} s{sd}: EX {rd['ex']:.3f} (SE {rd['ex_se']:.3f}), DEMO {rd['demo']:.3f}, UNDEMO {rd['undemo']:.3f}, explicit twin {rd['explicit']:.3f};"
                f" recall among definitions DEMO/UNDEMO {rd['recall_d'][0]:.3f}/{rd['recall_d'][1]:.3f}, among use lines {rd['recall_use'][0]:.3f}/{rd['recall_use'][1]:.3f};"
                f" seen-output share EX/DEMO {rd['seen'][0]}/{rd['seen'][1]}; BPB {rd['bpb']:.4f}, top-1 {rd['top1']:.4f}, K2048 {rd['k2048']}")
    for nm in out:
        if 0 in out[nm] and 1 in out[nm]:
            a, b = out[nm][0], out[nm][1]; se = (a["ex_se"] ** 2 + b["ex_se"] ** 2) ** 0.5
            say(f"  {nm}: EX s1 - s0 {b['ex'] - a['ex']:+.3f} ({(b['ex'] - a['ex']) / max(se, 1e-9):+.1f} SE); mean of the two seeds {(a['ex'] + b['ex']) / 2:.3f}")
    for x, y in (("mix", "bank"), ("mix", "table"), ("table", "bank")):
        for sd in (0, 1):
            if sd in out.get(x, {}) and sd in out.get(y, {}):
                a, b = out[x][sd], out[y][sd]; se = (a["ex_se"] ** 2 + b["ex_se"] ** 2) ** 0.5
                say(f"  EX {x} - {y}, s{sd}: {a['ex'] - b['ex']:+.3f} ({(a['ex'] - b['ex']) / max(se, 1e-9):+.1f} SE)")
    if res is None:
        json.dump({nm: {str(sd): v for sd, v in d.items()} for nm, d in out.items()}, open(os.path.join(RES, "f6m_stage2_seeds.json"), "w"), indent=1)
    return out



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
    def er(bpb, k2048=0.9, k16=0.01, tfit=None):
        return dict(val=dict(bpb=bpb, top1=0.64, bpb_B_t1=bpb, bpb_B_tfit=bpb if tfit is None else tfit),
                    k={"256": 1.0, "2048": k2048, "16384": k16}, e=dict(acc=0.9), train_hours=1.0)
    POK = [dict(core="hybrid", d_bpb=0.0, grad_cos=1.0, ok=True), dict(core="hybrid_engram", d_bpb=0.0, grad_cos=1.0, ok=True)]
    E = lambda b, t, dn, par=POK: engram(dict(bank=b, table=t, dense=dn, parity=par), quiet=True)
    check("engram: bank better by > delta, table works -> SHOWN", E(er(0.92), er(0.935), er(0.95)).startswith("SHOWN"))
    check("engram: table inert -> NOT DECIDED", E(er(0.92), er(0.948), er(0.95)).startswith("NOT DECIDED"))
    check("engram: table better -> AGAINST", E(er(0.935), er(0.92), er(0.95)).startswith("AGAINST"))
    check("engram: text tie, memory bank -> SHOWN", E(er(0.925, 0.92), er(0.93, 0.80), er(0.95, 0.80)).startswith("SHOWN"))
    check("engram: text tie, memory tie -> TIE", E(er(0.925), er(0.93), er(0.95)).startswith("TIE"))
    check("engram: inert on BPB but K2048 up -> works", E(er(0.92), er(0.948, 0.95), er(0.95, 0.80)).startswith("SHOWN"))
    check("engram: a calibration gap -> TIE", E(er(0.92, tfit=0.92), er(0.935, tfit=0.923), er(0.95)).startswith("TIE"))
    L0 = {k: 2.0 for k in range(2000, 4000, 50)}; L1 = {k: 2.003 for k in L0}; L2 = {k: 2.0 + (0.03 if k >= 3000 else 0.0) for k in L0}
    C0 = {0: 4.0, 2000: 1.187, 4000: 1.099}
    check("engram check: within tolerance PASS; 2,000 beyond 0.010, 4,000 beyond 0.004, or a loss drift FAIL",
          engram_check(C0, {0: 4.0, 2000: 1.19, 4000: 1.102}, L0, L1, True)
          and not engram_check(C0, {0: 4.0, 2000: 1.20, 4000: 1.10}, L0, L1, True)
          and not engram_check(C0, {0: 4.0, 2000: 1.19, 4000: 1.104}, L0, L1, True)
          and not engram_check(C0, {0: 4.0, 2000: 1.19, 4000: 1.10}, L0, L2, True))
    check("engram: parity FAIL -> NOT DECIDED", E(er(0.92), er(0.935), er(0.95), [dict(core="hybrid", d_bpb=0.01, grad_cos=0.9, ok=False)]).startswith("NOT DECIDED"))
    check("engram: the sign of the fitted gap (d >= delta, fitted gap flips) -> TIE", E(er(0.92, tfit=0.93), er(0.935, tfit=0.92), er(0.95)).startswith("TIE"))
    check("engram: top-1 the other way -> TIE", engram(dict(bank=dict(er(0.92), val=dict(bpb=0.92, top1=0.630, bpb_B_t1=0.92, bpb_B_tfit=0.92)),
          table=er(0.935), dense=er(0.95), parity=POK), quiet=True).startswith("TIE"))
    check("engram: the two books disagree -> TIE on memory", E(er(0.925, 0.92, 0.0), er(0.93, 0.80, 0.10), er(0.95, 0.80, 0.0)).startswith("TIE"))
    check("engram: inert on BPB but K16384 up -> works", E(er(0.92, 0.9, 0.10), er(0.948, 0.9, 0.10), er(0.95, 0.9, 0.01)).startswith("SHOWN"))
    check("engram pilot: the lower loss", engram_pilot({1.0: dict(mean_loss_last100=2.30), 5.0: dict(mean_loss_last100=2.28)}, True) == 5.0)
    B = lambda b, t, dn, par=POK: engram(dict(bank=b, table=t, dense=dn, parity=par), quiet=True, form="2bit")
    check("equal bytes (EM1): bank better -> SHOWN IN THE 2-BIT FORM (the FP8 form next)", B(er(0.92), er(0.935), er(0.95)).startswith("SHOWN IN THE 2-BIT FORM"))
    check("equal bytes (EM1): table better on memory, text tied -> AGAINST AT EQUAL BYTES", B(er(0.925, 0.80), er(0.928, 0.95), er(0.95, 0.80)).startswith("AGAINST AT EQUAL BYTES"))
    check("equal bytes (EM1): tie -> TIE AT EQUAL BYTES", B(er(0.925), er(0.93), er(0.95)).startswith("TIE AT EQUAL BYTES"))
    check("equal bytes (EM1): inert 2-bit table -> NOT DECIDED, the FP8 form", "FP8 table with ~25 M" in B(er(0.92), er(0.948), er(0.95)))
    check("equal bytes (EM1): parity FAIL -> NOT DECIDED", B(er(0.92), er(0.935), er(0.95), [dict(core="hybrid", d_bpb=0.01, grad_cos=0.9, ok=False)]).startswith("NOT DECIDED"))
    PM = [dict(core=c, d_bpb=0.0, grad_cos=1.0, ok=True) for c in ("hybrid", "hybrid_engram2", "hybrid_mixed")]
    def mr(bpb, k2048=0.99, k16=0.03, off=None, koff=None, tfit=None, top1=0.64):
        r = er(bpb, k2048, k16, tfit); r["val"]["top1"] = top1
        if off is not None:
            r["val_table_off"] = dict(bpb=off)
        if koff is not None:
            r["k_table_off"] = koff
        return r
    BK, TB, EM, DN = er(0.9215, 0.923, 0.006), er(0.9290, 0.996, 0.036), er(0.9659, 0.905, 0.002), er(0.9700, 0.90, 0.002)
    M = lambda mix, bank=BK, table=TB, dense=DN, par=PM: mixed(dict(bank=bank, table=table, mix=mix, empty=EM, dense=dense, parity=par), quiet=True)
    check("mixed: below both by the margins, table not inert -> BETTER THAN BOTH", M(mr(0.9050, off=0.95)).startswith("BETTER THAN BOTH"))
    check("mixed: tied with the table and the bank -> EQUAL TO THE TABLE OR WORSE", M(mr(0.9240, off=0.95)).startswith("EQUAL TO THE TABLE"))
    check("mixed: worse than the bank by delta -> CONSISTENCY CHECK", M(mr(0.9330, off=0.96)).startswith("CONSISTENCY CHECK"))
    check("mixed: the table off costs < 0.006 -> NOT DECIDED, inert", "inert in the mix" in M(mr(0.9100, off=0.9140)))
    check("mixed: parity FAIL -> NOT DECIDED", M(mr(0.9100, off=0.95), par=PM[:2] + [dict(core="hybrid_mixed", d_bpb=0.01, grad_cos=0.9, ok=False)]).startswith("NOT DECIDED"))
    check("mixed: no reading with the table off -> NOT DECIDED", M(mr(0.9100)).startswith("NOT DECIDED"))
    check("mixed: the module's own effect raises the margin against the bank (0.012 below it, effect 0.005) -> BETTER THAN THE TABLE ONLY",
          M(mr(0.9095, off=0.95), dense=er(0.9709, 0.9, 0.002)).startswith("BETTER THAN THE TABLE ONLY"))
    check("mixed: the same without the module's effect -> BETTER THAN BOTH", M(mr(0.9095, off=0.95), dense=er(0.9600, 0.9, 0.002)).startswith("BETTER THAN BOTH"))
    check("mixed: text against the table, not the bank, saturated books do not count (inheritance, reviewer 2) -> BETTER THAN THE TABLE ONLY",
          M(mr(0.9180, k2048=0.999, k16=0.20, off=0.95)).startswith("BETTER THAN THE TABLE ONLY"))
    BK2, TB2 = er(0.9215, 0.60, 0.10), er(0.9230, 0.70, 0.20)
    check("mixed: a book that counts, the mix ahead of both, text tied -> BETTER THAN BOTH",
          M(mr(0.9220, k2048=0.85, k16=0.30, off=0.95, koff={"2048": 0.6, "16384": 0.1}), bank=BK2, table=TB2).startswith("BETTER THAN BOTH"))
    check("mixed: a book that counts against the mix blocks BETTER THAN BOTH",
          not M(mr(0.9000, k2048=0.50, k16=0.30, off=0.95, koff={"2048": 0.4, "16384": 0.1}), bank=BK2, table=TB2).startswith("BETTER THAN BOTH"))
    check("mixed: a calibration gap against the table -> not better than both",
          not M(mr(0.9000, off=0.95, tfit=0.9270), table=er(0.9290, 0.996, 0.036, tfit=0.9300)).startswith("BETTER THAN BOTH"))
    check("mixed: inert by BPB but a counting book falls with the table off -> works",
          M(mr(0.9100, k2048=0.85, k16=0.30, off=0.9120, koff={"2048": 0.40, "16384": 0.30}), bank=BK2, table=TB2).startswith("BETTER THAN BOTH"))
    check("mixed pilot: the lower loss", engram_pilot({1.0: dict(mean_loss_last100=2.20), 5.0: dict(mean_loss_last100=2.25)}, True, core="hybrid_mixed") == 1.0)
    def s2(ex, rec_use):
        return dict(p=dict(ex=dict(apply=dict(acc=ex, se_fn=0.01, digit=[0.5] * 4), explicit=dict(acc=0.99)),
                           demo=dict(apply=dict(acc=ex), recall=dict(acc=rec_use), recall_d=dict(acc=0.99)),
                           undemo=dict(apply=dict(acc=0.0), recall=dict(acc=rec_use), recall_d=dict(acc=0.99))),
                    oracle=dict(ex=dict(model_seen_output_share=0.3), demo=dict(model_seen_output_share=0.3)), val=dict(bpb=0.95, top1=0.64), k={"2048": 0.9})
    o2 = stage2_seeds({("bank", 0): s2(0.16, 0.93), ("bank", 1): s2(0.16, 0.95), ("mix", 0): s2(0.002, 0.92)}, True)
    check("stage2 seeds: arms and seeds read, a missing run left out", set(o2) == {"bank", "mix"} and set(o2["bank"]) == {0, 1}
          and set(o2["mix"]) == {0} and o2["mix"][0]["ex"] == 0.002 and o2["bank"][1]["recall_use"] == (0.95, 0.95))
    print("SELFTEST (sc6_verdict)", "PASS" if all(res) else "FAIL", f"({sum(res)}/{len(res)})"); return all(res)


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    for f in ("pilot", "text", "dr", "induce_s1", "engram_check", "engram_pilot", "engram", "engram2_pilot", "engram_bytes", "mixed_pilot", "mixed",
              "stage2_seeds", "selftest"):
        g.add_argument("--" + f, *(["--" + f.replace("_", "-")] if "_" in f else []), action="store_true")   # both spellings
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.pilot:
        out = pilot(); sys.exit(0 if len(out) == len(CORES) else 3)
    if a.text:
        sys.exit(0 if text() else 3)
    if a.induce_s1:
        sys.exit(0 if induce_s1() is not None else 3)
    if a.engram_check:
        sys.exit(0 if engram_check() else 3)
    if a.engram_pilot:
        sys.exit(0 if engram_pilot() is not None else 3)
    if a.engram:
        sys.exit(0 if engram() is not None else 3)
    if a.engram2_pilot:
        sys.exit(0 if engram_pilot(core="hybrid_engram2") is not None else 3)
    if a.engram_bytes:
        sys.exit(0 if engram(form="2bit") is not None else 3)
    if a.mixed_pilot:
        sys.exit(0 if engram_pilot(core="hybrid_mixed") is not None else 3)
    if a.stage2_seeds:
        sys.exit(0 if stage2_seeds() else 3)
    if a.mixed:
        v = mixed(); sys.exit(0 if v and not v.startswith("NOT DECIDED") else 3)
    dr()


if __name__ == "__main__":
    main()
