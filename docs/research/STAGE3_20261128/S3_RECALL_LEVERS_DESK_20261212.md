# Stage 3: the recall levers that fit the margin on flash. DESK

2026-12-12. Desk only, no run (`s3f_panels.py desk`, `benchmarks/stage3/results/s3f_desk.json`). Written beside S3F's protocol.

## The rule

**Time on flash.** The ms come from today's measured rows (S3D amendment 1: E1, 4 bal experts, 10.491 ms; E1s, 3 bal plus the IQ3_KS slot, 11.891 ms). From those rows:
- one bal expert costs 2.623 ms;
- the IQ3_KS slot costs 4.023 ms, which is 1.262 ms per bit per weight.

The second time column is the desk's 32 GB/s, against S3D's step.

**The margins.** 3.351 ms today (40.49 − 37.139), and 2.723 on S3D's rows.

**RAM.** On top of sx3's 66.50 GB, against the 72 GB usable.

**Recall.** Each lever's recall is either measured on mini or taken at its ceiling, as named in the table.

## The levers

| Lever | ms today | ms desk | RAM, GB | Recall on mini | Kind |
| --- | ---: | ---: | ---: | ---: | --- |
| V stored (S3E) | 0.716 | 0.876 | +0.03 | **+2.75** | measured, BUYS [+1.00, +4.50] |
| Organ codes | 0 | 0 | 0 | ≤ +2.5 | codes page's desk top; see the overlap below |
| k = 5 | 2.623 | 3.151 | 0 | ≤ +1.58 | ceiling: top4dm16's whole recall loss against ref at k = 8 |
| Slot copy IQ3_K (3.44 bpw) | 0.316 | 0.380 | +3.10 | ≤ +1.67 | ceiling: sx19 − sx3, the stored copy's recall; IQ3_K's own not measured |
| Slot copy R-split (bal + 2.125 bpw) | 1.511 | 1.820 | −13.29 | +0.58 | measured (S3B), NOT SHOWN over sx3, chat 23; needs a kernel of our own |
| Slot copy stored Q4_K_M | 2.076 | 2.500 | +20.51 | +1.67 | measured (sx19); 87 GB does not fit |

Copies more precise than IQ3_K do not fit in RAM. The limit is (72 − 26.6) / 12.5 GB per bit, about 3.63 bpw, so IQ4_KSS (4.0) and IQ4_KS (4.25) fall outside it.

## The sums

Recall is summed as if the levers did not overlap, so every sum is an upper bound. The point moves sx3's −4.29 by recall ÷ 3, with the other panels held.

| Combination | ms today | Margin left: today / desk | RAM, GB | Recall at ceilings | Point, recall route |
| --- | ---: | ---: | ---: | ---: | ---: |
| V + codes | 0.716 | 2.635 / 1.847 | 66.53 | 5.25 | −2.54 |
| **V + codes + IQ3_K** | **1.032** | **2.319 / 1.467** | 69.63 | **6.92** | **−1.99** |
| V + codes + k = 5 | 3.339 | 0.012 / **−1.304** | 66.53 | 6.83 | −2.02 |
| V + codes + IQ3_K + k = 5 | 3.655 | **−0.304 / −1.684** | 69.63 | 8.50 | −1.46 |
| V + codes + R-split | 2.227 | 1.124 / 0.027 | 53.24 | 5.83 | −2.35 |
| codes + k = 5, without V | 2.623 | 0.728 / −0.428 | 66.50 | 4.08 | −2.93 |

**What the sums say.**
1. **k = 5 does not fit beside V.** It costs a whole bal expert, 2.62 ms. Beside V it leaves 0.01 ms today, and it is 1.30 ms over on the desk. Without V it buys less recall at its ceiling (1.58) than V measured (2.75), so V dominates it.
2. **The slot copy at IQ3_K is the only lever left that fits beside V.** It costs 0.32 ms and 3.1 GB, and leaves 2.32 ms. Its recall is unmeasured: the ceiling is the stored copy's +1.67. R-split measured only +0.58 for 1.51 ms and needs its own kernel.
3. **The best fitting sum is V + codes + IQ3_K, −1.99 at every ceiling.**
   - It misses today's needed point (−1.48) by 0.5.
   - It clears the point S3F's desk projects for the widened panels (−3.45 at 400 chat and 500 gsm8k, −3.81 with chat infinite) by 1.5-1.8.
   - So whether these levers can reach the label depends on the panels, which is what S3F measures.

## The overlap, and why the codes' +2.5 is soft

The codes page put the organ codes at up to +2.5 recall, from the 4.75 points that the elimination assigned to attention. S3E measured that elimination directly:
- storing all of attention returns +2.58;
- V alone returns +2.75.

Substitution leaves almost nothing in attention beyond V. That is a ceiling for stored values put into e2e_rowx's network, not for codes trained end to end with their neighbours, which may move the scales too. **Read the codes' +2.5 as an upper bound that the codes cell has to show, not as a sum that adds to V's.** If the codes give nothing beyond V, the best fitting sum falls to V + IQ3_K: −2.82 at the IQ3_K ceiling, and −3.37 without it.

## What would change this page

- **S3F's widened V on chat.** If V COSTS CHAT and fails the gate, V leaves, and the best fitting sum is codes + IQ3_K (0.32 ms, −2.90 at the ceilings).
- **IQ3_K's recall.** A weight-error gate like S3A's (minutes of CPU) and a panel arm (about 4 h of CPU) would replace the ceiling with a reading.
- **A two-token step** (S3D: α_be 0.935 to reach) would free whole ms and change which levers fit. Speculation is parked.
