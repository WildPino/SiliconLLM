# Stage 3, third test (S3C): ik's flash attention inside the engine, timed there. PROTOCOL

2026-11-29. Stage 3's first speed step, decided after S3B: the slot's copy is IQ3_KS (sx3), and stage 2's recommendation on attention was "no kernel of ours: port ik's flash path with q8_0 KV into the engine and time it there, in the engine's threads" (`S2_DELIVERY_20261105.md`, §5). Timing cells and a CPU parity check. No GPU.

**Why it matters.** Flash's desk already carries ik's attention at **5.95 ms**:
- the 43.05 ms of e2e_rowx's form, and sx3's 44.47 ms, are sums with that row;
- the row was measured in ggml's own thread pool, never in the engine;
- a port that keeps the speed turns the row into a measurement, and one that loses it widens the gap.

## The port (code: `benchmarks/chatbot50/c50_engine.c`, `C50_IK_ATTN`; `benchmarks/stage3/`)

- **The kernel is ik's own.** `iqk_flash_attn_noalibi` is linked from the ik_llama.cpp library stage 2's cell used (`build-fa`, with the assembler option for unaligned moves). Nothing of ik is copied or rewritten.
- **The engine calls it from its own pool.**
  - Every engine thread calls it with its thread index, and a spin barrier on the engine's threads stands in for ggml's.
  - The engine's q8_0 cache ([position][KV head][blocks]) is passed by strides.
  - The f16 mask is 0 up to the position and −inf past it, up to the next multiple of 32. ik's fast path needs a mask.
- **ggml's fp16 table is filled once** (`ggml_init`). Without it, ik read every q8_0 scale as zero and returned zeros: found during the build, fixed before this protocol.
- **Switches:**
  - `forward()` takes the branch with `--att ik`, which needs `--kv q8_0`;
  - the scoring CONFIG line now prints the real KV type and attention. It printed `kv=f16` whatever the flag.
- **The cell** (`s3c_attn.c`) includes the engine whole at flash's shape (32 query heads on 4 KV heads, head size 128, 32 layers), as stage 2's `s2k_engine.c` did. It times either path through the engine's own functions, so **one binary carries both arms.**
- **Build** (`s3c_build.sh`): WinLibs clang 19.1.7, linked by its g++.
  - The engine's recorded toolchain, llvm-mingw clang 21.1.8, is no longer on this machine.
  - Both arms come from one binary, so the judged comparison does not depend on the compiler.

**Found while building, fixed: the engine's own attention was wrong at flash's shape.**
- Its accumulators were sized for mini's 4 query heads per KV head. At flash's 8 they overflowed, and one layer's output read 0.35 relative error against a double-precision reference.
- They are now sized by the group: the output is exact, rel_err 0.000000.
- Mini's code is unchanged, since 4 = 4.
- Stage 2's engine row at flash's shape (q8_0, 11.67 ms) was timed on the faulty code. It is re-measured here as `eng_own`.

## Arms (`s3c_cells.py run`; idle machine, 3 rounds, rotated; occupancy and pre-flight as stage 2's `s2l_cells.py`)

| Arm | What | Role |
| --- | --- | --- |
| **eng_ik** | the engine's ik branch, q8_0, context 2048 | **judged** |
| eng_own | the engine's own attention, same binary, q8_0, 2048 | the engine's row today |
| ggml_ik | stage 2's `s2l_attn.exe`: ik's kernel in ggml's pool, q8_0, 2048 | the bridge to the desk's 5.95 |
| eng_ik_512 | eng_ik at context 512 | control: the time moves with context |

## Controls (any failure makes the cell VOID; `s3c_verdict.py`)

- **Exact attention** (`--check`, layer 0, every head, against a double attention on the dequantized cache):
  - the engine's own: rel_err ≤ 1e-4;
  - ik's, in the engine and in ggml: < 0.02 (stage 2 read up to 0.0063);
  - every query head on the wrong KV head: > 0.5.
  - Read during the build: own 0.000000, ik 0.0027; wrong head 1.42 for both.
- **Context:** eng_ik_512 < 0.6 × eng_ik.
- **Mini, end to end:** the engine scores the first 6 of A4's documents (16,196 positions) on a q8_0 cache with `--att own` and with `--att ik` (`s3c_cells.py parity`). Top-1 agreement ≥ 0.98, and the mean NLL may differ by at most 0.01 nats. This needs no idle machine.
- **Selftest:** `s3c_verdict.py selftest`, 9 cases, PASS.

## Lines

- **PORT HOLDS** if eng_ik ≤ 1.10 × ggml_ik (medians of the rounds): ik's kernel keeps its speed in the engine's pool. Stage 2's spread was 5.94-6.24, within 5%.
- **PORT COSTS** otherwise.
- **Reported:**
  - every arm's ms with min..max;
  - eng_ik − 5.95;
  - eng_own / eng_ik;
  - sx3's form on flash's desk with eng_ik in place of 5.95, and its distance from the 40.49 line.

## What a result changes (rule 5)

| Result | Decision |
| --- | --- |
| PORT HOLDS | The engine takes ik's path for a q8_0 cache. The attention row is measured in the engine, and sx3's form stays near 44.47 ms. The stage's next step is the largest row still on the desk, measured in the engine, with the remaining gap (3.98 ms) as the target. |
| PORT COSTS | The gap grows by eng_ik − 5.95. Before any other row, the engine's pool is measured against ggml's on this call (barrier cost, `--barrier-extra`), since ggml's pool reaches 5.95 with the same kernel. |

**Predictions:**
- eng_ik 5.5 to 7.0 ms; PORT HOLDS 70%;
- eng_own 9 to 13 ms;
- mini's parity: top-1 ≥ 0.99, NLL within 0.003.

**Thesis line (rule 4).** One row of the 44.47 ms becomes a measurement in the engine. A HOLDS does not move the line by itself, since the desk assumed it. A COSTS moves sx3 away from it.

## What this takes from the design (rule 1)

| Element | This cell | Why |
| --- | --- | --- |
| "In the engine's threads" | The engine's pool and a spin barrier of ours in place of ggml's | It is the engine's pool that the recipe runs on. The barrier is the only glue that was written. |
| Flash's model | Flash's shapes on a random cache; mini for parity | No flash model is converted in this stage. Shapes set the cost of attention, and parity needs real text. |
| f16 KV | Not timed | The desk and the recipe use q8_0. |
| Context | 2048, with 512 as the control | CARTA's thresholds are at 2048. The long-context debt is recorded elsewhere. |
| Toolchain | clang 19.1.7 instead of 21.1.8 | 21.1.8 is no longer installed. The judged comparison is inside one binary. |
| Reviewer (rule 6) | None | No GPU, and no new primary metric. |

**Cost:**
- parity about 1 h of CPU, which needs no idle machine;
- the timing session about 15 min of an idle machine. That means after the Sparse Capacity chain (PID 17724, booked to about 2026-12-07), or when the user frees the machine.

**Code:**
- `benchmarks/stage3/s3c_attn.c`, `s3c_build.sh`, `s3c_cells.py` and `s3c_verdict.py`;
- the `C50_IK_ATTN` branch in `benchmarks/chatbot50/c50_engine.c`.

## Amendment 1 (2026-11-29): the parity line was below the project's own floor

**First reading of mini's parity, kept as VOID** (`s3c_parity_void1.json`, documents 1-6, 16,196 positions):

| Measure | Value |
| --- | --- |
| Top-1 agreement | 0.9778, against the registered 0.98: fails |
| Mean NLL | 0.9081 with ik, against 0.9129 own: −0.0049, within 0.01 |
| Mean / max \|Δ log-prob of the target\| | 0.083 / 10.7 |

The differences are spread over every document and position band (top-1 0.92-0.99), with no concentration at documents' starts or ends. They are numerics: ik quantizes Q to q8_0 against a q8_0 K, where the engine multiplies in f32. That gave 0.0027 per layer.

**The line was set wrong.** C50-A2b measured llama.cpp disagreeing with itself on 4.10% of top-1 choices, between builds on the same file (`C50_A2B_REFERENCE_FLOOR_RESULT_20261017.md`). A3 registered twice that, 8.20%, as the tolerance for a correct engine, and the engine itself sat at 3.99% against llama.cpp. This protocol set 2% without reading that floor. At 2%, a correct port fails on numerics alone.

**What changes:**
- Parity is judged by A3's registered tolerance: top-1 disagreement ≤ 0.0820. The NLL line stays at 0.01 nats.
- So that the amended line is not judged on the data that showed the error, parity is re-run on **A4's documents 7-12**, which neither run has read.
- Nothing else changes: arms, timing line and predictions.
- The verdict's selftest has 10 cases, including the first reading's values at the amended line.
