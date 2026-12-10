#!/usr/bin/env python3
# Sparse Capacity, D-R at D256: the registered rule of the explicit calibration (AFF_CALIB_PROTOCOL.md section 3), read
# from results/sparse_capacity/aff_calib/result.json. It chooses nothing: it applies the rule and writes the verdict.
#   python benchmarks/sparse_capacity/sc_aff_verdict.py
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "sparse_capacity")
PASS_ACC, CONTROL_MIN = 0.5, 0.7
ORDER = ("affperm", "aff")                       # richest first


def main():
    r = json.load(open(os.path.join(RES, "aff_calib", "result.json"))); out = []
    e4 = r["e_phase4"]["acc"]
    out.append(f"steps {r['steps']} (capped: {r['capped']}), wall {r['wall_hours']:.2f} h")
    out.append(f"control: phase-4 explicit {e4:.3f} (must be > {CONTROL_MIN})")
    for f in ORDER:
        x = r[f]
        out.append(f"{f:8s}: exact {x['acc']:.3f} on {x['n']} held-out pairs (>= {PASS_ACC}), tokens {x['tok_acc']:.3f}, "
                   f"wrong-name control {x['ctl_wrong_name']:.3f}, copy {x['ctl_copy']:.3f}")
    if not e4 > CONTROL_MIN:
        out.append("VERDICT: VOID (the phase-4 explicit fell to the control limit: the instrument does not read)")
    else:
        passing = [f for f in ORDER if r[f]["acc"] >= PASS_ACC]
        out.append(f"VERDICT: ADOPT {passing[0]}" if passing else "VERDICT: NONE PASSES -> D-R at D256 closed")
    txt = "\n".join(out); print(txt); open(os.path.join(RES, "aff_calib_verdict.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
