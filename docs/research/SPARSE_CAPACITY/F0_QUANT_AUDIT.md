# F0: audit of the quantization, training against engine

2026-11-17. Phase 0 of the [plan](PLAN.md), it serves phase 2 (D-0, D-R) and phase 5. No code was modified:
the corrections enter the phase 2 protocol.

**What is compared.**
- **Training:** `benchmarks/phase64/mve/mve_model.py` (`SparseMoEMLP`, `BitLinear158Alpha`, `qat_ternary`,
  `upcycle_moe`), which reuses `BitLinear158` (`benchmarks/phase57/phase57_ternary.py`) and `MoEMLP`
  (`benchmarks/phase57/phase59_moe.py`).
- **Engine:** `benchmarks/phase60/engine.c`, path `--mlp lut`, with the export `benchmarks/phase60/e4_export.py`.

## 1. In short

- **The weights already match.** Per-row scale = mean of the absolute values, `round` and `clamp(-1, 1)`, the same
  formula in training and in the export. The dReLU, the router and the order "expert weight, then down" also match.
- **The activations do not: it is the difference that matters.** Training is "ternary weights only", with
  floating-point activations (`phase57_ternary.py:14`). The engine quantizes the activations to integers in [-63, 63] at
  two points per layer.
- **Today training corresponds to the `--mlp fp32` path of the engine,** which uses the dequantized ternary weights and
  fp32 activations (`engine.c:298-301`). The fast `--mlp lut` path adds the quantization of the activations.
- **For the micro-experts (h8, h1) the engine has no path:** see §3.

## 2. The differences, and how they are resolved in favor of engine.c

| # | Where | Training | Engine | Effect | Correction for phase 2 |
|---|---|---|---|---|---|
| A1 | `mve_model.py:105-111`; `engine.c:296` | x at the input of the experts in fp (or fp16/bf16 under autocast) | `quant_i8(xn)`: one scale per token over D, absmax/63, `lrintf`; the same for all the experts of the token | The model never sees the quantization noise it meets in the engine | Fake-quant with STE on x, per token over D, Q = 63, round-half-even. The router stays fp32 and reads the **non**-quantized x, like `engine.c:289` |
| A2 | `mve_model.py:112-113`; `engine.c:306-307` | h of the expert in fp before the down | `quant_i8(he)` per (token, expert) over hid_e, **after** the multiplication by the routing weight | As A1, on the second input | Fake-quant on the weighted h, per (token, expert) over the last dimension. In the compute-all path (`phase59_moe.py:95-100`) the same operation must be done on the (N, E, hid_e) block, never on the whole hidden (N, E·hid_e): a scale shared across experts would be wrong |
| A3 | `phase57_sparse.py:58-75`; `engine.c:259, 270` | dense MLP (phases C-D): same two activations in fp | quant over D at the input and over the whole hidden (1024) before the down | As A1-A2 for the dense phases | Same fake-quant, per-token scale over the whole hidden |
| W1 | `phase59_moe.py:84-87`, `phase57_ternary.py:41-44` under `torch.autocast` (`mve_train.py:828`) | `wq * scale` is converted to fp16 or bf16 before the product: the scale loses precision (2⁻¹¹ in fp16, 2⁻⁸ in bf16, relative) | integers accumulated in int32, then `S * sa * sc` in fp32 (`engine.c:304, 309`) | Small, but systematic per row | Product with `wq` in {-1, 0, 1} (exact in every format), scale applied after, in fp32, as in the engine |
| W2 | `mve_model.py:148-158` | `BitLinear158Alpha` with alpha < 1 is not ternary | the engine reads only ternary weights | An export halfway through the ramp would be a different model | The export refuses a checkpoint with alpha < 1 |
| R1 | `mve_model.py:72`; `engine.c:278-283` | `torch.topk` | on ties, the lowest index wins | At fp32 probabilities an exact tie is very rare | None; the logit parity of phase 5 would cover it |

**Verified equal, no action:**
- formula of the ternary weight and per-row scale (`phase59_moe.py:84-87` and `e4_export.py:19-23`);
- scale of the down per (expert, output d) over hid_e (`e4_export.py:61`, `engine.c:309`);
- dReLU `relu(g) * relu(u)` (`mve_model.py:111`, `engine.c:306`);
- router softmax over all E in fp32, with bias, top-k renormalized (`mve_model.py:70-73`, `engine.c:289-294`);
- routing weight applied to the hidden before the down (`mve_model.py:112`, `engine.c:306`);
- RMSNorm with eps 1e-5 (`phase55_ssm.py:43`, `engine.c:250`);
- rounding to nearest even: `torch.round` and `lrintf`, with the default rounding mode.

**Why Q = 63 and not 127:** the LUT sums two weight-times-activation products in an int8 (`engine.c:158-159`), so
|x| ≤ 63 keeps |w0·x0 + w1·x1| ≤ 126. BitNet b1.58 (arXiv 2402.17764) quantizes the activations to 8 bits per token;
here about 7 remain. The cost in quality is not measured: it must be measured in phase 2, before choosing the
precision.

## 3. Outside the quantization, for phase 5

- **The engine has a shape fixed at compile time:**
  - `L = 6` (`engine.c:56`) against `L = 8` of the S0 (`mve_model.py:162`);
  - E, HID_E and KTOP fixed (`engine.c:68-70`);
  - no low-rank x_proj (`mve_model.py:255-265`): the export reads `x_proj.weight` (`e4_export.py:50`) and must be
    adapted to multiply U·V;
  - no recall slot.
- **Micro-experts:**
  - the LUT works in pairs along the input, and the down of an h1 expert has a single input (`TDE = HID_E/2`,
    `engine.c:74`);
  - `matvec_lut_rows` works in tiles of 32 rows (`engine.c:131-138`): at h8 it reads 4 times the rows that are needed;
  - with the current convention the down of an h1 expert has **one scale per weight** (per-row scale over hid_e = 1),
    so it is not compressed: about 4.5 bytes per weight instead of the about 0.5 of the pair format. At h8 the scales
    cost 0.5 bytes per weight.
  - This convention cannot be resolved in favor of the engine, because the engine has no path for h < 32. The
    phase 2 protocol decides it, if phase 2 uses experts below h32, and phase 5 implements it.

## 4. What enters the phase 2 protocol

- A1-A3 and W1 as a single `act_quant=engine` option of the model, with a selftest: on a fixed batch the output of a
  layer with fake-quant matches a numpy replica of `quant_i8` and of the integer product, up to fp32
  rounding.
- The export check (W2).
- If phase 2 compares ternary and bf16, the quantization of the activations is an arm of its own: the ternary with fp
  activations and the one with 63-level activations are two different models.
