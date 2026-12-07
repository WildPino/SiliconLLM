/* Stage 3, S3D: the engine's transcribed TQ2_0 dot (c50_tq2.h) against mainline llama.cpp 5b335f4's compiled
 * ggml_vec_dot_tq2_0_q8_K (build-avx2), bit for bit, on random rows using all four codes and random Q8_K activations,
 * at mini's and flash's row lengths.  Prints CHECK {...}; exit 0 only if every result is identical.
 * Build: see s3d_build.sh (tq2check). */
#include "../chatbot50/c50_kquants_a3.h"
#include "../chatbot50/c50_tq2.h"
#include <stdio.h>

extern void ggml_cpu_init(void);   /* fills ggml's fp16 table: without it every scale reads as zero */
extern void ggml_vec_dot_tq2_0_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);

static uint64_t g = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) { g ^= g >> 12; g ^= g << 25; g ^= g >> 27; return g * 2685821657736338717ULL; }

int main(void) {
    static const unsigned lens[4] = {512, 1024, 2048, 4096};
    static uint8_t row[4096 / 256 * C50_TQ2_BLOCK];
    static strat01_q8_k_block y[4096 / 256];
    static float x[4096];
    unsigned t, k, i, b, trials = 2500, diff = 0, total = 0;
    ggml_cpu_init();
    for (t = 0; t < 4; ++t) {
        const unsigned n = lens[t];
        for (k = 0; k < trials; ++k, ++total) {
            float a, m;
            for (i = 0; i < n; ++i) x[i] = (float)((int64_t)(rnd() >> 40) - (1 << 23)) / (float)(1 << 23);
            if (!strat01_quantize_q8_k_row(x, n, y)) return 2;
            for (i = 0; i < n / 256 * C50_TQ2_BLOCK; ++i) row[i] = (uint8_t)rnd();
            for (b = 0; b < n / 256; ++b) {
                uint16_t h = (uint16_t)(0x1C00U | (rnd() & 0x3FFU));
                memcpy(row + (size_t)b * C50_TQ2_BLOCK + 64, &h, 2);
            }
            a = c50_tq2_0_dot_avx2(row, y, n);
            ggml_vec_dot_tq2_0_q8_K((int)n, &m, 0, row, 0, y, 0, 1);
            if (memcmp(&a, &m, sizeof a)) ++diff;
        }
    }
    printf("CHECK {\"kernel\": \"tq2_0\", \"trials\": %u, \"lengths\": [512, 1024, 2048, 4096], \"different\": %u}\n", total, diff);
    return diff ? 1 : 0;
}
