/* Stage 3, S3C: ik_llama.cpp's flash attention called from the engine's own thread pool, at Ling-flash's shape
 * (32 query heads on 4 KV heads, head size 128, 32 layers), one token, K and V in q8_0 in the engine's layout.
 *
 * The engine is included whole (C50_FLASH_SHAPES), as in stage 2's s2k_engine.c, so its pool, its cache layout and its own
 * attention are the engine's code.  --att own runs the engine's attention job; --att ik runs the engine's C50_IK_ATTN branch
 * (ik_attention in c50_engine.c, the one forward() takes with --att ik): iqk_flash_attn_noalibi from every engine thread, with
 * the engine's q, its [pos][kv head][blocks] cache passed by strides, an f16 mask, and a spin barrier on the engine's threads.
 * Nothing of ik is copied: the function is linked from ik's libggml.a.
 *
 * Check (--check): one layer's output, every head, against a double attention on the dequantized cache, for the arm chosen;
 * and the same reference with every query head on the wrong KV head, which must be far off.
 * Steps: --steps after 8 warm-up; prints the median, min and max.  CONFIG states the shapes and the arm.
 *
 * Build (benchmarks/stage3/s3c_build.sh):
 *   gcc -O2 -mavx2 -mfma -mf16c -DC50_FLASH_SHAPES -Wa,-muse-unaligned-vector-move -I../chatbot50 s3c_attn.c \
 *       <ik>/build-fa/ggml/src/libggml.a -lstdc++ -lpsapi -fopenmp -static -o bin/s3c_attn.exe
 */
#define C50_IK_ATTN
#define main c50_engine_main
#include "c50_engine.c"
#undef main

static state_t S;
static uint8_t *Kc, *Vc;            /* [NL][MAXCTX][NKV][KVROW] */
static int use_ik;

/* one layer at position ctx - 1, through the engine's own two paths: forward()'s ik branch, or its attention job */
static void layer(unsigned l, unsigned ctx, float *out) {
    const uint8_t *k = Kc + (size_t)l * MAXCTX * NKV * KVROW, *v = Vc + (size_t)l * MAXCTX * NKV * KVROW;
    if (use_ik) { ik_attention(S.qkv, k, v, ctx - 1, out); return; }
    S.att.kc = NULL; S.att.vc = NULL;
    S.att.kq = k; S.att.vq = v;
    S.att.q = S.qkv; S.att.npos = ctx; S.att.out = out;
    run(att_worker, &S.att);
    att_combine(&S.att);
}

static uint64_t rs = 20261129u;
static float gauss(void) {
    double u1, u2;
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; u1 = (double)(rs >> 11) / 9007199254740992.0;
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; u2 = (double)(rs >> 11) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1 + 1e-12)) * cos(6.283185307179586 * u2));
}

static double deq(const uint8_t *row, unsigned kv, unsigned d) {
    const uint8_t *b = row + kv * KVROW + (d / 32) * KVB;
    uint16_t hs;
    memcpy(&hs, b, 2);
    return (double)c50_h2f(hs) * ((const int8_t *)b)[2 + d % 32];
}

static double dbg_ref[4];

/* relative error of out against a double attention on layer 0's dequantized cache; shift moves every head to the wrong KV head */
static double check(const float *out, unsigned ctx, unsigned shift) {
    double num = 0, den = 0, *s = malloc(sizeof(double) * ctx);
    unsigned h, p, d;
    for (h = 0; h < NH; ++h) {
        const unsigned kv = (h / (NH / NKV) + shift) % NKV;
        double m = -1e300, l = 0;
        for (p = 0; p < ctx; ++p) {
            double a = 0;
            for (d = 0; d < HD; ++d) a += (double)S.qkv[h * HD + d] * deq(Kc + (size_t)p * NKV * KVROW, kv, d);
            s[p] = a / sqrt((double)HD);
            if (s[p] > m) m = s[p];
        }
        for (p = 0; p < ctx; ++p) l += (s[p] = exp(s[p] - m));
        for (d = 0; d < HD; ++d) {
            double o = 0;
            for (p = 0; p < ctx; ++p) o += s[p] * deq(Vc + (size_t)p * NKV * KVROW, kv, d);
            o /= l;
            if (h == 0 && d < 4 && shift == 0) dbg_ref[d] = o;
            num += (out[h * HD + d] - o) * (out[h * HD + d] - o);
            den += o * o;
        }
    }
    free(s);
    return sqrt(num / den);
}

int main(int argc, char **argv) {
    const char *att = "own";
    unsigned ctx = 2048, steps = 64, i, l, p, chk = 0;
    int a;
    double *t, sum = 0;
    size_t nb;
    float *x, out[NH * HD];
    for (a = 1; a < argc; ++a) {
        if (!strcmp(argv[a], "--att")) att = argv[++a];
        else if (!strcmp(argv[a], "--ctx")) ctx = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--steps")) steps = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--threads")) g_nt = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--check")) chk = 1;
        else { fprintf(stderr, "unknown argument %s\n", argv[a]); return 2; }
    }
    if (strcmp(att, "own") && strcmp(att, "ik")) { fprintf(stderr, "--att own|ik\n"); return 2; }
    if (ctx < 64 || ctx > MAXCTX || ctx % 32) { fprintf(stderr, "--ctx must be a multiple of 32 in 64..%u\n", MAXCTX); return 2; }
    use_ik = !strcmp(att, "ik");
    g_attik = use_ik;
    if (use_ik) ik_init();
    start_pool();
    g_kvq8 = 1;
    nb = (size_t)NL * MAXCTX * NKV * KVROW;
    Kc = VirtualAlloc(NULL, nb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    Vc = VirtualAlloc(NULL, nb, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    x = malloc(sizeof(float) * NKV * HD);
    for (l = 0; l < NL; ++l)
        for (p = 0; p < ctx; ++p) {
            size_t off = ((size_t)l * MAXCTX + p) * NKV * KVROW;
            for (i = 0; i < NKV * HD; ++i) x[i] = gauss();
            kv_q8_row(Kc + off, x);
            for (i = 0; i < NKV * HD; ++i) x[i] = gauss();
            kv_q8_row(Vc + off, x);
        }
    for (i = 0; i < NH * HD; ++i) S.qkv[i] = 0.5f * gauss();
    printf("CONFIG {\"cell\": \"S3C\", \"att\": \"%s\", \"kv\": \"q8_0\", \"ctx\": %u, \"steps\": %u, \"nh\": %u, \"nkv\": %u, \"hd\": %u, \"nl\": %u, \"threads\": %d, \"cores\": \"%s\", \"path\": \"%s\"}\n",
           att, ctx, steps, NH, NKV, HD, NL, g_nt, g_cores, use_ik ? "c50_engine ik_attention" : "c50_engine att_worker");
    fflush(stdout);
    if (chk) {
        double e0, e1;
        layer(0, ctx, out);
        e0 = check(out, ctx, 0);
        e1 = check(out, ctx, 1);
        if (getenv("S3C_DEBUG")) {
            double n2 = 0;
            for (i = 0; i < NH * HD; ++i) n2 += (double)out[i] * out[i];
            fprintf(stderr, "out[0..3] %g %g %g %g |out| %g ref[0..3] %g %g %g %g\n", out[0], out[1], out[2], out[3], sqrt(n2), dbg_ref[0], dbg_ref[1], dbg_ref[2], dbg_ref[3]);
        }
        printf("CHECK {\"att\": \"%s\", \"rel_err\": %.6f, \"rel_err_wrong_head\": %.4f, \"ik_fail\": %ld}\n", att, e0, e1, (long)g_ik_fail);
        fflush(stdout);
        ExitProcess(g_ik_fail ? 3 : 0);
    }
    t = malloc(sizeof(double) * steps);
    for (i = 0; i < steps + 8; ++i) {
        double t0 = now_s();
        for (l = 0; l < NL; ++l) layer(l, ctx, S.ao);
        if (i >= 8) t[i - 8] = now_s() - t0;
    }
    for (i = 0; i < steps; ++i) sum += t[i];
    qsort(t, steps, sizeof(double), cmpd);
    {
        const double bytes = 2.0 * NL * ctx * NKV * (double)KVROW;
        printf("RESULT {\"cell\": \"S3C\", \"att\": \"%s\", \"ctx\": %u, \"ms_median\": %.3f, \"ms_mean\": %.3f, \"ms_min\": %.3f, \"ms_max\": %.3f, \"mb\": %.1f, \"gbytes_per_s\": %.2f, \"ik_fail\": %ld}\n",
               att, ctx, 1e3 * t[steps / 2], 1e3 * sum / steps, 1e3 * t[0], 1e3 * t[steps - 1], bytes / 1e6, bytes / t[steps / 2] / 1e9, (long)g_ik_fail);
    }
    ExitProcess(g_ik_fail ? 3 : 0);
}
