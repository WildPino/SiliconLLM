# F5: in the engine, the result

2026-12-08. Phase 5 of the [plan](PLAN.md), question **D-M**. Protocol: [`F5_ENGINE_PROTOCOL.md`](F5_ENGINE_PROTOCOL.md)
(registered in `c6d064b`, before the cells on e8k and e32k and the timing cell). RAM of e32k:
[`F5_RAM_E32K.md`](F5_RAM_E32K.md).

**Outcome: D-M, phase 5 PASS.** The banks of phase 4 run in the C engine with the same logits as the fp32 reference,
within the noise of a reordering of the sums. The cost of a token does not change when the bank grows 4 times: e32k
does 0.992 of the tok/s of e8k at 1 thread.

Numbers: `results/sparse_capacity/f5_parity_{e2k,e8k,e32k}.json`, `f5_time.json`, `f5_verdict.txt`.

## 1. Gate

| Gate | Measurement | Threshold | Outcome |
|---|---|---|---|
| G-P e8k | top-1 different 0.056%, ΔBPB 0.000010; 1 and 6 threads equal bit for bit | 0.165%, 0.000020 | PASS |
| G-P e32k | top-1 different 0.032%, ΔBPB 0.000008; 1 and 6 threads equal bit for bit | 0.100%, 0.000051 | PASS |
| Planted control (A2 skipped) | e8k 0.623% and 0.000047; e32k 0.604% and 0.000033 | must fail | fails on both criteria |
| G-T, 1 thread | e32k / e8k: median 0.992, worst case 0.991 | ≥ 0.8 and > 0.75 | PASS |
| Trivial control of G-T | e2k against itself: 1.001 (worst 1.000) | - | the ratio has ~0.1% dispersion |

Null twin (reference with the sums reordered): top-1 different 0.055% on e8k and 0.027% on e32k. The engine is just
above the null: it is the noise of the A1 and A2 flips at the boundary of a rounding, not an error.

## 2. Times

Cell on an idle PC on 2026-12-08 10:05-10:28, D-R run paused, background load 2-10%. 4,096 validation tokens one
at a time, 5 repetitions.

| Arm | Bank parameters | File | Resident RAM | tok/s, 1 thread | tok/s, 6 threads |
|---|---|---|---|---|---|
| e2k | 101 M | 63 MB | 0.069 GB | 66.7 (66.6-66.7) | 209.6 (209.4-211.1) |
| e8k | 403 M | 192 MB | 0.198 GB | 66.3 (66.2-66.3) | 204.6 (203.5-205.6) |
| e32k | 1.61 G | 708 MB | 0.715 GB | 65.7 (65.7-65.8) | 198.7 (198.2-199.5) |

- At 6 threads the e32k / e8k ratio is 0.971 (reading).
- The RAM of the engine is the file: 2-bit codes, fp32 scales and core, nothing else.

## 3. Readings

- **Engine BPB** on the first 65,536 validation tokens: e2k 0.9143, e8k 0.9058, e32k 0.8999. Top-1 0.644, 0.647,
  0.648. Phase 4 measured 2 M tokens in bf16 (0.9230, 0.9139, 0.9087): the set is different and the level is not
  compared. The gaps are similar: e2k-e8k 0.0085 here against 0.0091; e8k-e32k 0.0059 against 0.0052.
- **Codes:** the export uses the codes of `w_q`, the same as the reference. For e32k the training kernel gives 14
  different bytes out of ~403 M. The cause was not looked for; parity is measured against `w_q`.
- **64-bit indices** (`88456e3`): the parity of e32k ran before the check, which found no overflows. The
  recompiled engine gives e32k logits equal bit for bit.

## 4. Predictions

| Prediction | Outcome |
|---|---|
| G-P passes on both arms | yes |
| G-T between 0.85 and 1.0 | 0.992 |
| tok/s at 1 thread between 60 and 200 | 65.7-66.7, at the bottom of the range |

## 5. What it says and what it does not say

- **Line on the thesis.** A token costs the same with 2 k, 8 k or 32 k experts per layer, and the bank occupies its
  2 bits per weight in RAM. At fixed active parameters, in this engine, capacity grows without paying time: it is the
  property the thesis asks for, now measured on the real model.
- **It does not say:**
  - how much the bank weighs in the time of a token. The D256 core in fp32 and the 2,048-token head are a large part
    of the cost, and the share of the bank has not been measured. A flat ratio is worth less if the bank is a small
    part;
  - anything about banks beyond the L3 cache with a larger core: 708 MB are already well above the 32 MB of L3, but
    per token ~200 KB per layer are read;
  - anything about quality at a larger scale (D-R is the run in progress).
- **Recommendation:** phase 5 closes D-M at this scale. The next step is the D-R run already launched
  ([`DR_PROC_BIG_PROTOCOL.md`](DR_PROC_BIG_PROTOCOL.md)). The share of the bank in the time of a token is measured only
  if a decision depends on it.
