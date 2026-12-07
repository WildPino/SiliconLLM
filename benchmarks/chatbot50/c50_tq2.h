/*
 * Stage 3, S3D: bal's 2 bits in the engine.  TQ2_0 (mainline llama.cpp 5b335f4) holds 2 bits per weight and one fp16
 * scale per 256: bal's own layout.  Its dot computes d * sum (q - 1) * y for q in 0..3; bal's four-level grid
 * s * (q - 1.5) is that minus 0.5 * s * sum y per group, which the engine adds per row (c50_bal_corr).  Outlier groups
 * keep the ternary grid s * (q - 1), q in 0..2, and get no correction: one bit per group marks them ("flat").
 *
 * c50_tq2_0_dot_avx2 is ggml_vec_dot_tq2_0_q8_K's AVX2 path (ggml/src/ggml-cpu/arch/x86/quants.c, 5b335f4), transcribed
 * as the engine's other dots are; s3d_tq2_check.c compares it bit for bit with the compiled mainline function.  Its 16-bit
 * sums hold code 3: per lane at most 8 products of 3 x 128, 6,144.  The per-block multiply-add is an explicit FMA, as the
 * compiled mainline function does it (gcc contracts it), so the result is the same whatever the compiler's contraction.
 */
#ifndef C50_TQ2_H
#define C50_TQ2_H

#include <immintrin.h>
#include <stdint.h>

#define C50_TQ2_BLOCK 66U   /* qs[64] (4 weights per byte), then fp16 d */

static float c50_tq2_0_dot_avx2(const uint8_t *x, const strat01_q8_k_block *y, unsigned n) {
    const unsigned nb = n / 256;
    __m256 sumf = _mm256_setzero_ps();
    unsigned i, j;
    for (i = 0; i < nb; ++i, x += C50_TQ2_BLOCK) {
        __m256i sumi0 = _mm256_setzero_si256();
        __m256i sumi1 = _mm256_setzero_si256();
        uint16_t dh;
        for (j = 0; j < 64; j += 32) {
            __m256i qx0 = _mm256_loadu_si256((const __m256i *)(x + j));
            __m256i qx1 = _mm256_srli_epi16(qx0, 2);
            __m256i qx2 = _mm256_srli_epi16(qx0, 4);
            __m256i qx3 = _mm256_srli_epi16(qx0, 6);
            qx0 = _mm256_and_si256(qx0, _mm256_set1_epi8(3));
            qx1 = _mm256_and_si256(qx1, _mm256_set1_epi8(3));
            qx2 = _mm256_and_si256(qx2, _mm256_set1_epi8(3));
            qx3 = _mm256_and_si256(qx3, _mm256_set1_epi8(3));
            {
                const __m256i qy0 = _mm256_loadu_si256((const __m256i *)(y[i].qs + j * 4 + 0));
                const __m256i qy1 = _mm256_loadu_si256((const __m256i *)(y[i].qs + j * 4 + 32));
                const __m256i qy2 = _mm256_loadu_si256((const __m256i *)(y[i].qs + j * 4 + 64));
                const __m256i qy3 = _mm256_loadu_si256((const __m256i *)(y[i].qs + j * 4 + 96));
                qx0 = _mm256_maddubs_epi16(qx0, qy0);
                qx1 = _mm256_maddubs_epi16(qx1, qy1);
                qx2 = _mm256_maddubs_epi16(qx2, qy2);
                qx3 = _mm256_maddubs_epi16(qx3, qy3);
            }
            sumi0 = _mm256_add_epi16(sumi0, _mm256_add_epi16(qx0, qx1));
            sumi1 = _mm256_add_epi16(sumi1, _mm256_add_epi16(qx2, qx3));
        }
        memcpy(&dh, x + 64, 2);
        {
            const __m256i ysum = _mm256_loadu_si256((const __m256i *)y[i].bsums);
            const __m256 d = _mm256_set1_ps(y[i].d * _cvtsh_ss(dh));
            sumi0 = _mm256_add_epi16(sumi0, sumi1);
            sumi0 = _mm256_sub_epi16(sumi0, ysum);
            sumi0 = _mm256_madd_epi16(sumi0, _mm256_set1_epi16(1));
            /* mainline's source writes add(mul(..)); its gcc build (fp-contract=fast) emits one FMA, kept explicit here */
            sumf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi0), d, sumf);
        }
    }
    return c50_hsum_float_8(sumf);
}

/* Y_b = d_y * sum of the block's 16 bsums: the activation's own Q8_K sum over each group of 256 */
static void c50_bal_ysum(const strat01_q8_k_block *y, unsigned n, float *ys) {
    unsigned b, k;
    for (b = 0; b < n / 256; ++b) {
        int s = 0;
        for (k = 0; k < 16; ++k) s += y[b].bsums[k];
        ys[b] = y[b].d * (float)s;
    }
}

/* -0.5 * sum over the row's four-level groups of d_g * Y_g; flat (outlier) groups are skipped */
static float c50_bal_corr(const uint8_t *row, const uint8_t *flat, const float *ys, unsigned n) {
    float s = 0.0f;
    unsigned b;
    for (b = 0; b < n / 256; ++b) {
        uint16_t dh;
        if (flat[b >> 3] >> (b & 7) & 1) continue;
        memcpy(&dh, row + (size_t)b * C50_TQ2_BLOCK + 64, 2);
        s += _cvtsh_ss(dh) * ys[b];
    }
    return -0.5f * s;
}

/* the weights as floats, for checks: d * (q - 1.5), or d * (q - 1) in flat groups */
static void c50_bal_dequant(const uint8_t *row, const uint8_t *flat, float *w, unsigned n) {
    unsigned b, j, l;
    for (b = 0; b < n / 256; ++b) {
        const uint8_t *x = row + (size_t)b * C50_TQ2_BLOCK;
        uint16_t dh;
        float d, off;
        memcpy(&dh, x + 64, 2);
        d = _cvtsh_ss(dh);
        off = flat && (flat[b >> 3] >> (b & 7) & 1) ? 1.0f : 1.5f;
        /* mainline's packing: byte j of a 32-byte half holds weights j, j + 32, j + 64, j + 96 of that half's 128 */
        for (j = 0; j < 64; ++j)
            for (l = 0; l < 4; ++l) {
                const unsigned idx = (j / 32) * 128 + l * 32 + (j % 32);
                w[b * 256 + idx] = d * ((float)((x[j] >> (2 * l)) & 3) - off);
            }
    }
}

#endif
