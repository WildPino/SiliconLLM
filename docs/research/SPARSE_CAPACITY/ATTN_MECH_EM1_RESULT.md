# Mechanism test, amendment 1: the hybrids do not read the input, even with healthy norms

2026-12-14 (updated in the evening). Protocol: [ATTN_MECH_PROTOCOL](ATTN_MECH_PROTOCOL.md) §9. Run of 2026-12-12 on commit fe95df4.

**Registered INCOMPLETE** (2026-12-14): the test does not separate one or two attentions and does not change the core of the track.
First comes the AFF v2 calibration ([AFF_CALIB2_PROTOCOL](AFF_CALIB2_PROTOCOL.md)). The comparison of the cores on text is done
at the choice of the phase 6 core, after v2: today's hybrid, attention only and a Mamba-2-style SSM.

## 1. What the run says

| Arm | Exact aff (2,048 pairs) | Per digit | Hours | Status |
|---|---|---|---|---|
| rope (gate) | 1.000 | 1.0 / 1.0 / 1.0 / 1.0 | 0.27 | executes |
| attn | 0.007 | ~0.27 | 0.25 | not yet |
| a2 | 0.000 | 0.105 / 0.104 / 0.106 / 0.236 | 2.62 | no |
| a1 | 0.000 | ~0.10 | 2.78 | no |
| a4 | 0.000 | ~0.10 | 1.76 | no |

- **Verdict of the script:** INCOMPLETE. The rule needed big1 (D512), which stopped for memory in the readings
  (MICRO 16 at D512). D-R line of the script: "closure confirmed" (a1 does not execute).
- The hybrids have the loss flat at ~0.72 from step 100 and give a constant digit per position: the same
  score with the right name and with the wrong one.

## 2. Diagnosis (not measurements: `attn_mech_em1/diag/`)

- **Per part** (`sc_attn_mech_em1_parts.py`): a1 and a4 cannot even copy. The nll of the answer is 2.303 =
  ln 10 on copy, b = 0, a = 1 and full rule. rope scores 1.0 on all of them; attn copies at ~0.4.
- **With RoPE in the hybrids** (a1r and a2r, 1,500 steps, `rope_pilots.log`): exact 0.000, digits ~0.10. It is not the
  position.
- **Norms per layer** (`sc_attn_mech_em1_norms.py`): in the hybrids the SSM outputs explode layer after layer.
  - The residual at the last layer reaches 1e7-3e8 (a1 7.8e7; a2 3.2e8; a4 4.2e7).
  - The attention adds ~70-4,100: in bf16 its contribution is below the rounding, and it does not reach the
    head.
  - With attention only the residual stays between 500 and 2,200 (rope, attn).
- **The phase 4 core is healthy** (`sc_attn_mech_core_norms.py`).
  - On e2k s0 and on the checkpoint of the AFF calibration the residual at the last layer has a mean below 80 (maximum ~150 per
    position), on code, explicit and aff rows.
  - On the aff rows of the calibration, however, the SSM after the attention (layer 6) adds 72 against 1.9
    of the attention: an imbalance, not a cancellation. The D-R closure at D256 is not explained by this cause.
- **Pilots of 400 steps on a1, constant lr** (`blowup_pilots_aff_mix.log`, `blowup_pilot_norm.log`):

| Stream / core | Residual at step 100 / 200 / 400 | Last SSM against attention at step 400 |
|---|---|---|
| aff only (registered) | 575 / 2,746 / 6.0e5 (jump between 225 and 250) | 5.4e5 against 223 |
| half code, half aff | 147 / 264 / 583 | 454 against 16 |
| aff only, RMSNorm before out_proj | 115 / 159 / 317 | 27 against 31 |

- The norm before the output projection is the one of Mamba-2 (Dao and Gu 2024, arXiv 2405.21060, §7.1, read):
  "instabilities were prone to arising in larger models", corrected with "an extra normalization layer ... right before
  the final output projection". Jamba too (Lieber et al. 2024, arXiv 2403.19887, §6) writes that "Mamba layers
  necessitate special normalization to stabilize training at large scale".
- Mixing in text slows the explosion but does not remove it: the last SSM already weighs 28 times the attention.
- With the norm, at step 400 there is a spike (gradient norm 7.8, loss 1.05): to be watched in the long pilot.

## 3. Pilot with the norm and times of the scan (14-12, `diag/norm_pilot.log`, `diag/scan_time.log`)

- **a1 with RMSNorm before out_proj, 1,500 steps:** exact 0.000 on 2,048 pairs, digits 0.094-0.100, wrong name
  the same. The norm removes the explosion but not the failure: the hybrid does not read the input even with healthy norms.
  A first launch had been stopped at step 500 (forward with indexing per step, backward ~40 times slower).
- **Picture:** from scratch, at this budget, only the attention-only cores execute (rope 1.000, attn 0.27 per digit);
  every hybrid with SSM stays at chance, with or without RoPE and norm. rope does 3,000 steps in 0.27 h, a1 in 2.78 h.
- The registered D-R rule prints "closure confirmed"; a1 did not learn even to copy, so the line says
  that the hybrid does not learn from scratch here, not how much the core is worth after phase 4.
- **Chunked scan with recomputation (form with segmented sum T x T):**

| Measurement (median of 5) | Today's loop | Chunks T 8 | Chunks T 16 |
|---|---|---|---|
| Full a1 step, 16 x 512 tokens | 3.50 s, 9.4 GiB | | 33.8 s, 4.6 GiB |
| Scan alone B16 Dn512 (loop with indexing) | 20.2 s, 9.1 GiB | 2.9 s, 2.4 GiB | 3.9 s, 4.3 GiB |

  - In the full step the chunked form is ~10 times slower: the T x T weight per channel and state (B, T, T, Dn, N)
    does not become a matrix product, because in Mamba-1 the decay is per channel. Mamba-2 makes it scalar per
    head, and this is why its chunked form uses matmuls.
  - The loop alone is slow because of the same indexing defect: it is not the reference; the full step is.
  - The rows without chunk checkpointing (15 and 22 GiB) overflow into shared memory: they do not count.
  - Not tried: today's sequential loop with recomputation per chunk (same reduced memory, expected time ~equal).

## 4. Files

- Run: `results/sparse_capacity/attn_mech_em1/` (arms, `mech.log`) and `attn_mech_em1_verdict.txt`.
- Diagnosis: the scripts `sc_attn_mech_em1_*.py` and `sc_attn_mech_core_norms.py`, with the logs in `attn_mech_em1/diag/`.
- Scan lever (prototype): `sc_scan_chunk.py` (equal to the loop within 1.4e-6 relative, outputs and
  gradients) and `sc_scan_time.py`.
