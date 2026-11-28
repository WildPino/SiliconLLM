"""Stage 2 closing: desk numbers for sx19's form on Ling-flash.  DESK-MODEL, sums of cells, not a run on flash.

Three tables, all from the byte map (w0_byte_map.json), stage 1 (c)'s rates (s1k_verdict.json) and the rows already
registered in stage 2:
  ram    resident bytes of sx19's form on flash (2-bit experts, the exact slot's copy, IQ2_KS organs, two-pass head)
         against the machine's 80 GB, with the slot's copy at the stored form and at ik's 3- and 4-bit types;
  slot   the exact slot's ms per token with its copy in each of those types (the S2F rule: a stored slot costs
         its bytes at 32 GB/s, against a ternary slot at the measured rate; +3.92 ms at the stored form);
  attn   attention's intermediate forms: more bits on every layer, stored on some layers, stored on some
         projections; ms over the IQ2_KS attention of the 43.05 ms row (ternary rate + 11%), with non-ternary bytes
         at 32 GB/s as in every stored row;
  mtp    one draft token verified per step: the bound on the draft's acceptance for sx19 to reach the 40.49 ms line,
         over the routed experts' reuse between the two tokens and the batch-2 overhead on the rest of the step.

Usage: python -I benchmarks/stage2/s2_close_desk.py --json benchmarks/stage2/results/s2_close_desk.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage1"))
sys.path.insert(0, str(HERE.parents[0] / "wallmap"))
import s1_ceiling as C  # noqa: E402
import w0_desk as D  # noqa: E402

GB = 1e9
LINE_MS, SX19_MS = 40.49, 46.97          # 24.7 tok/s; S2N amendment 4 (43.05 + 3.92)
RAM_GB, RAM_USABLE_GB = 80.0, 72.0       # the machine; 8 GB kept for the system (PRENOTAZIONI rule)
BPW = {"IQ2_KS": 2.1875, "IQ2_KL": 2.69, "IQ3_KS": 3.19, "IQ3_K": 3.44, "IQ4_KS": 4.25}   # ik quantize.cpp table
EXPERT_BPW = 2.0                         # bal in IQ2_BN's bytes, one scale per row (negligible)
PREVIEW_BPW = 2.0                        # ternary head preview, IQ2_BN
KV_Q8_PER_POS = 65536 * 1.0625 / 2       # f16 KV per position from the byte map, as q8_0
ORGAN_SLOW = 1.11                        # IQ2_KS over ternary on the organs (S2M)
SLOT_STORED_MS, SLOT_TERN_MS = 29.45 / 4, 13.77 / 4   # S2F: k = 4 stored over 4 slots, ternary over 4 slots
ROUTED_K4_MS = 13.77 + 0.25              # bal experts at k = 4, with bal's correction (S2M)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=str(HERE.parents[0] / "wallmap" / "results" / "w0_byte_map.json"))
    ap.add_argument("--verdict", default=str(HERE.parents[0] / "stage1" / "results" / "s1k_verdict.json"))
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    f = [m for m in json.loads(Path(a.map).read_text(encoding="utf-8"))["models"] if m["model"] == "flash"][0]
    iq2 = C.rates(json.loads(Path(a.verdict).read_text(encoding="utf-8"))["summary"], "ik_llama.cpp|iq2_bn")
    p, sb = f["params"], f["stored_bytes"]
    stored_routed_bpw = 8 * sb["routed"] / p["routed"]
    stored_attn_bpw = 8 * sb["attention"] / p["attention"]

    # RAM
    base = {
        "routed experts, bal 2 bits": p["routed"] * EXPERT_BPW / 8,
        "organs IQ2_KS (attention, shared, dense FFN)": (p["attention"] + p["shared"] + p["dense_ffn"]) * BPW["IQ2_KS"] / 8,
        "head: stored rows (Q6_K) + ternary preview": sb["head"] + p["head"] * PREVIEW_BPW / 8,
        "embedding (stored)": sb["embedding"],
        "router f32 + norms": sb["router"] + sb["small"],
        "KV q8_0 at 2048": KV_Q8_PER_POS * 2048,
    }
    base_gb = sum(base.values()) / GB
    copies = {"stored (Q4_K_M)": stored_routed_bpw} | {k: BPW[k] for k in ("IQ4_KS", "IQ3_K", "IQ3_KS")}
    ram = {"without the slot's copy": {k: round(v / GB, 2) for k, v in base.items()} | {"total_gb": round(base_gb, 2)},
           "slot copy": {}}
    for k, bpw in copies.items():
        c = p["routed"] * bpw / 8 / GB
        ram["slot copy"][k] = {"bpw": round(bpw, 3), "copy_gb": round(c, 2), "total_gb": round(base_gb + c, 2),
                               "fits_72": base_gb + c <= RAM_USABLE_GB, "fits_80": base_gb + c <= RAM_GB}
    ram["max_copy_bpw_in_72_gb"] = round((RAM_USABLE_GB - base_gb) * GB * 8 / p["routed"], 2)
    ram["kv_q8_at_32k_gb"] = round(KV_Q8_PER_POS * 32768 / GB, 2)

    # slot ms
    slot = {}
    for k, bpw in copies.items():
        add = SLOT_STORED_MS * bpw / stored_routed_bpw - SLOT_TERN_MS
        slot[k] = {"slot_ms": round(add, 2), "sx19_form_ms": round(SX19_MS - 3.92 + add, 2),
                   "over_line_ms": round(SX19_MS - 3.92 + add - LINE_MS, 2)}

    # attention forms
    attn_ks = 1e3 * p["attention"] / iq2["attention"] * ORGAN_SLOW
    ms_per_bpw = 1e3 * p["attention"] / 8 / D.BW
    stored_ms = ms_per_bpw * stored_attn_bpw
    d = int(f["hparams"]["embedding_length"])
    hkv = int(f["hparams"]["attention.head_count_kv"]) * int(f["hparams"]["attention.key_length"])
    per_layer = d * (d + 2 * hkv) + d * d
    share = {"V": d * hkv / per_layer, "K + V": 2 * d * hkv / per_layer, "O": d * d / per_layer,
             "QKV (fused)": d * (d + 2 * hkv) / per_layer}
    L = int(f["hparams"]["block_count"])
    attn = {"iq2_ks_ms": round(attn_ks, 2), "stored_bpw": round(stored_attn_bpw, 3), "all_layers": {}, "stored_layers": {},
            "stored_projections": {}}
    for k in ("IQ2_KL", "IQ3_KS", "IQ3_K", "IQ4_KS"):
        attn["all_layers"][k] = round(ms_per_bpw * BPW[k] - attn_ks, 2)
    attn["all_layers"]["stored (Q4_K_M)"] = round(stored_ms - attn_ks, 2)
    for n in (4, 8, 16):
        attn["stored_layers"][f"{n} of {L}"] = round(n / L * (stored_ms - attn_ks), 2)
    for k, s in share.items():
        attn["stored_projections"][k] = {"share": round(s, 3), "ms": round(s * (stored_ms - attn_ks), 2)}

    # MTP, one draft token
    rest = SX19_MS - ROUTED_K4_MS - 3.92
    mtp = {"rest_ms": round(rest, 2), "experts_and_slot_ms": round(ROUTED_K4_MS + 3.92, 2), "rows": []}
    for g in (0.0, 0.3):
        for rho in (0.0, 0.36, 0.5):
            for c in (1.5, 3.0):
                step = rest * (1 + g) + (ROUTED_K4_MS + 3.92) * (2 - rho) + c
                mtp["rows"].append({"batch2_overhead": g, "reuse": rho, "draft_ms": c, "step_ms": round(step, 2),
                                    "acceptance_for_line": round(step / LINE_MS - 1, 2),
                                    "acceptance_to_break_even": round(step / SX19_MS - 1, 2)})

    out = {"note": "DESK-MODEL, Ling-flash, k = 4, context 2048, sums of cells", "ram": ram, "slot": slot,
           "attention": attn, "mtp": mtp}
    Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
