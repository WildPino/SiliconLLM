/*
 * C50 engine: batch-1 decode of Ling-mini-2.0 (GGUF arch "bailingmoe2") on the project's
 * own C kernels.  Roadmap cell A3: the complete P0 path, judged statistically against
 * pinned llama.cpp on the same GGUF (protocol in docs/research/CHATBOT50_ROADMAP_20261016/).
 *
 * Semantics follow the pinned source model code (modeling_bailing_moe_v2.py @ a810f64) and
 * llama.cpp 5b335f4 src/models/bailingmoe2.cpp, which agree:
 *   x = embd[tok]
 *   per layer: h = rmsnorm(x) * attn_norm; [q|k|v] = Wqkv h; q,k: per-head rmsnorm * q/k_norm,
 *     NEOX RoPE on the first 64 of 128 dims (theta 600000); GQA 16/4, scale 1/sqrt(128);
 *     x += Wo attn;  h = rmsnorm(x) * ffn_norm;
 *     layer 0: x += down(silu(gate h) * up h)
 *     else: s = sigmoid(Wr h) (F32); selection on s + expert_bias: group score = sum of the
 *       top-2 biased scores of each of 8 groups, keep 4 groups, top-8 experts inside them;
 *       weights = unbiased s of the chosen experts / their sum * 2.5;
 *       x += sum_e w_e down_e(silu(gate_e h) * up_e h) + shared(h)
 *   logits = Wout (rmsnorm(x) * output_norm)
 * Matrix x vector products quantize the activation the way llama.cpp's CPU backend does
 * (Q8_K for k-quants, Q8_0 for Q8_0) and use AVX2 dot kernels transcribed from it.
 * Attention, norms, router and RoPE run in F32 (the router optionally on BF16 rows); the KV cache is F16.
 *
 * Modes:
 *   --selftest                                      kernel and dequantizer unit test (no model)
 *   --bench IDS.tsv [--ctx C] [--steps N]           decode-rate bench (needs a clean box)
 *   --score IDS.tsv --out PREFIX [--dump-logprobs]   teacher-forced scoring, output format
 *                                                    identical to c50_llama_score.cpp
 * A1b options (default off; printed on the CONFIG line):
 *   --mem map|private|large   weights read from the file mapping (default), copied into private
 *                             memory locked in the working set, or copied onto large pages
 *   --prio normal|high        process priority class
 * S0 option (default off; printed on the CONFIG line):
 *   --organs                  times each organ per token (attention, kv, dense, router, routed,
 *                             shared, head, other) by laps of one clock on the main thread; the
 *                             routed and shared experts then run as separate jobs.  The output is
 *                             byte-identical: every dot and every sum is computed in the same order.
 * The bench line also reports the process's peak working set and peak commit.
 * S1 options (default off; printed on the CONFIG line):
 *   the expert count E is read from the header (T0: 256).  An expanded GGUF (c50_s1_expand.py)
 *   keeps 8 groups of E/8 experts; slot g*(E/8) + 32k + j holds copy k of T0's expert 32g + j.
 *   --router f32|bf16         the router as stored (F32), or converted at load time to BF16; the
 *                             load exits 5 if any value is not exactly representable.  The BF16 dot
 *                             expands to F32 in the F32 kernel's order, so the logits are identical.
 *   --hash-copies             arm H: the router reads only T0's 256 rows (copy 0 of each group)
 *                             and selects as T0 does; each selected expert then goes to one of its
 *                             byte-identical copies by a fixed hash of (layer, position, expert).
 * S3D (stage 3): routed experts in TQ2_0 with four codes are bal.  Each such tensor needs <name>.bal_flat (I8, one bit per
 *   group of 256 per row: 1 = an outlier group on the ternary grid); the other groups read s * (q - 1.5): TQ2_0's dot plus
 *   -0.5 * s * sum y per group (c50_tq2.h).  --bal-nocorr drops the correction (planted control; printed as bal=).
 * H2 option (Phase 3 portability; printed on the CONFIG line as threads= and cores=):
 *   --threads N               worker threads, one per physical core, the first N cores (default 6, the
 *                             3600X).  Attention keeps A3's six position chunks whatever N is, so the
 *                             output is byte-identical for every N.
 * Build:
 *   clang -O2 -mavx2 -mfma -mf16c -o bin/c50_engine.exe c50_engine.c
 */
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <psapi.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "c50_kquants_a3.h"
#include "c50_gguf.h"
#include "c50_tq2.h"

#define NT_MAX 32
static int g_nt = 6;   /* H2: worker threads, one per physical core (--threads; default 6, the 3600X) */
#ifdef C50_FLASH_SHAPES   /* stage 2 test 5, amendment 2: s2k_engine.c only; no model of these shapes is read */
#define D 4096U
#define NH 32U
#define NL 32U
#define FFE 1024U
#define FFD 9216U
#else
#define D 2048U
#define NH 16U
#define NL 20U
#define FFE 512U
#define FFD 5120U
#endif
#define NKV 4U
#define HD 128U
#define ROT 64U
#define NE0 256U        /* T0's expert count; the GGUF's own count is g_ne */
#define MAXNE 4096U
#define NU 8U
#define NG 8U
#define TG 4U
#define VOCAB 157184U
#define MAXCTX 8192U
#define QKV_ROWS ((NH + 2 * NKV) * HD)
#define MAXSEG 20
#define GE0 (NE0 / NG)  /* experts per group in T0 */

static unsigned g_ne = NE0;   /* S1: experts in the GGUF */
static int g_rbf16, g_hash;   /* S1: BF16 router; hashed copies (arm H) */

/* ------------------------------------------------------------------ weights -- */
typedef struct { uint32_t type; unsigned cols; uint64_t rows; size_t rb; const uint8_t *data;
                 const uint8_t *flat; unsigned flrb; } wt;   /* S3D: bal's outlier bits (TQ2_0 only), flrb bytes per row */
static int g_balnocorr;   /* S3D planted control: bal's correction switched off */

static wt wt_get(const gguf *g, const char *name, unsigned cols) {
    const gg_tensor *t = gguf_tensor(g, name);
    wt w;
    w.type = t->type;
    w.cols = (unsigned)t->dims[0];
    w.rows = t->dims[1] * t->dims[2] * t->dims[3];
    w.rb = gg_type_row_bytes(t->type, t->dims[0]);
    w.data = t->data;
    if (w.cols != cols || !w.rb) { fprintf(stderr, "tensor %s: cols %u (want %u), type %s\n", name, w.cols, cols, gg_type_name(t->type)); exit(2); }
    w.flat = NULL; w.flrb = 0;
    if (w.type == GT_TQ2_0) {   /* S3D: bal; its outlier groups are marked in <name without .weight>.bal_flat */
        char fn[160];
        const gg_tensor *f;
        size_t k = strlen(name);
        if (k < 7 || strcmp(name + k - 7, ".weight") || k + 3 > sizeof fn) { fprintf(stderr, "tensor %s: TQ2_0 name\n", name); exit(2); }
        memcpy(fn, name, k - 7);
        strcpy(fn + k - 7, ".bal_flat");
        f = gguf_find(g, fn);
        w.flrb = (w.cols / 256 + 7) / 8;
        if (!f || f->type != GT_I8 || f->dims[0] != w.flrb || f->dims[1] * f->dims[2] * f->dims[3] != w.rows) {
            fprintf(stderr, "tensor %s: TQ2_0 needs %s, I8 [%u, %llu]\n", name, fn, w.flrb, (unsigned long long)w.rows);
            exit(2);
        }
        w.flat = f->data;
    }
    return w;
}

static const float *f32_get(const gguf *g, const char *name, uint64_t n) {
    const gg_tensor *t = gguf_tensor(g, name);
    if (t->type != GT_F32 || t->dims[0] * t->dims[1] != n) { fprintf(stderr, "tensor %s: not F32[%llu]\n", name, (unsigned long long)n); exit(2); }
    return (const float *)t->data;
}

typedef struct {
    wt qkv, o, gate, up, down;               /* gate/up/down: dense (layer 0) or routed experts */
    wt sgate, sup, sdown;                    /* shared expert */
    wt rt;                                   /* router as read: F32 rows, or their BF16 copy */
    const float *attn_norm, *ffn_norm, *qn, *kn, *router, *bias;
    float *hbias;                            /* arm H: the bias of copy 0, in T0's expert order */
} layer_t;

typedef struct { gguf g; wt embd, out; const float *out_norm; layer_t l[NL]; } model_t;

/* ------------------------------------------------------------- activations -- */
typedef struct {
    strat01_q8_k_block k[FFD / 256];
    c50_block_q8_0 z[FFD / 32];
    float f[FFD];
    float ys[FFD / 256];         /* S3D: d_y * sum of bsums per Q8_K block, for bal's correction */
    int has_k, has_z;
} act_t;

static int needs_q80(uint32_t type) { return type == GT_Q8_0; }

/* make the representation `type` consumes available in a (from a->f) */
static void act_prepare(act_t *a, uint32_t type, unsigned n) {
    if (type == GT_F32 || type == GT_BF16) return;
    if (needs_q80(type)) {
        if (!a->has_z) { c50_quantize_row_q8_0(a->f, a->z, n); a->has_z = 1; }
    } else if (!a->has_k) {
        if (!strat01_quantize_q8_k_row(a->f, n, a->k)) { fprintf(stderr, "q8_K quantization failed\n"); exit(2); }
        c50_bal_ysum(a->k, n, a->ys);
        a->has_k = 1;
    }
}

static void act_set(act_t *a, const float *x, unsigned n) {
    if (x != a->f) memcpy(a->f, x, sizeof(float) * n);
    a->has_k = a->has_z = 0;
}

static float dot_row(uint32_t type, const uint8_t *row, const act_t *a, unsigned cols) {
    switch (type) {
    case GT_Q4_K: return strat01_q4k_q8k_dot_avx2(row, a->k, cols);
    case GT_Q5_K: return c50_q5_k_dot_avx2((const c50_block_q5_k *)row, a->k, cols);
    case GT_Q6_K: return strat01_q6k_q8k_dot_avx2(row, a->k, cols);
    case GT_IQ4_XS: return c50_iq4_xs_dot_avx2((const c50_block_iq4_xs *)row, a->k, cols);
    case GT_Q8_0: return c50_q8_0_dot_avx2((const c50_block_q8_0 *)row, a->z, cols);
    case GT_TQ2_0: return c50_tq2_0_dot_avx2(row, a->k, cols);   /* S3D: bal's correction is added by the caller */
    case GT_F32: {
        const float *w = (const float *)row;
        __m256 s = _mm256_setzero_ps();
        unsigned k;
        for (k = 0; k < cols; k += 8) s = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(a->f + k), s);
        return c50_hsum_float_8(s);
    }
    case GT_BF16: {   /* S1: the F32 chain on BF16 rows expanded exactly to F32 */
        const uint16_t *w = (const uint16_t *)row;
        __m256 s = _mm256_setzero_ps();
        unsigned k;
        for (k = 0; k < cols; k += 8) {
            const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + k))), 16));
            s = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a->f + k), s);
        }
        return c50_hsum_float_8(s);
    }
    default: fprintf(stderr, "unsupported weight type %u\n", type); exit(2);
    }
}

static void dequant_row(const wt *w, uint64_t r, float *y) {
    const uint8_t *row = w->data + r * w->rb;
    switch (w->type) {
    case GT_Q4_K: c50_dequant_q4_k(row, y, w->cols); break;
    case GT_Q5_K: c50_dequant_q5_k(row, y, w->cols); break;
    case GT_Q6_K: c50_dequant_q6_k(row, y, w->cols); break;
    case GT_Q8_0: c50_dequant_q8_0(row, y, w->cols); break;
    case GT_F32: memcpy(y, row, sizeof(float) * w->cols); break;
    default: fprintf(stderr, "unsupported embedding type %u\n", w->type); exit(2);
    }
}

/* ------------------------------------------------------------- thread pool -- */
typedef void (*job_fn)(int tid, void *arg);
static volatile LONG g_gen, g_done;
static job_fn volatile g_fn;
static void *volatile g_arg;
static DWORD_PTR g_mask[NT_MAX];
static int g_cpu[NT_MAX];
static char g_cores[NT_MAX * 4];   /* the core list as printed on the CONFIG line */

static DWORD WINAPI worker_main(LPVOID p) {
    int tid = (int)(intptr_t)p;
    LONG seen = 0;
    SetThreadAffinityMask(GetCurrentThread(), g_mask[tid]);
    for (;;) {
        while (g_gen == seen) _mm_pause();
        seen = g_gen;
        if (!g_fn) return 0;
        g_fn(tid, g_arg);
        InterlockedIncrement(&g_done);
    }
}

static void run_once(job_fn fn, void *arg) {
    g_fn = fn;
    g_arg = arg;
    g_done = 0;
    MemoryBarrier();
    InterlockedIncrement(&g_gen);
    fn(0, arg);
    while (g_done < g_nt - 1) _mm_pause();
}

/* Stage 2 test 5, default off: --barrier-extra N follows every job with N empty ones, so the time per barrier reads as
   the step's growth over the jobs counted in g_runs.  --kv q8_0 keeps K and V as Q8_0 blocks along the head; --experts-used
   N runs the first N slots of the selection, for timing only: weights are not renormalized. */
static int g_barrier_extra, g_kvq8;
static unsigned g_ku = NU;
static uint64_t g_runs;
static void empty_job(int tid, void *arg) { (void)tid; (void)arg; }
static void run(job_fn fn, void *arg) {
    int i;
    run_once(fn, arg);
    ++g_runs;
    for (i = 0; i < g_barrier_extra; ++i) run_once(empty_job, NULL);
}

static void pick_cores(void) {
    DWORD len = 0;
    char *buf, *ptr;
    int n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    buf = malloc(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        fprintf(stderr, "topology query failed\n"); exit(2);
    }
    for (ptr = buf; ptr < buf + len && n < g_nt;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)ptr;
        KAFFINITY m = info->Processor.GroupMask[0].Mask;
        int bit = 0;
        while (!((m >> bit) & 1)) ++bit;
        g_mask[n] = (DWORD_PTR)1 << bit;
        g_cpu[n] = bit;
        snprintf(g_cores + strlen(g_cores), sizeof g_cores - strlen(g_cores), "%s%d", n ? "," : "", bit);
        ++n;
        ptr += info->Size;
    }
    free(buf);
    if (n < g_nt) { fprintf(stderr, "fewer than %d physical cores\n", g_nt); exit(2); }
}

static void start_pool(void) {
    int t;
    pick_cores();
    SetThreadAffinityMask(GetCurrentThread(), g_mask[0]);
    for (t = 1; t < g_nt; ++t) CreateThread(NULL, 0, worker_main, (LPVOID)(intptr_t)t, 0, NULL);
}

static double now_s(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER c;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}

/* S0 organ clock: lap(k) charges the time since the previous lap to organ k. */
enum { O_ATTN, O_KV, O_DENSE, O_ROUTER, O_ROUTED, O_SHARED, O_HEAD, O_OTHER, NORG };
static const char *const g_org_name[NORG] = {"attention", "kv", "dense", "router", "routed", "shared", "head", "other"};
static int g_organs;
static double g_ot[NORG], g_olast;
static void lap(int k) {
    if (g_organs) { double t = now_s(); g_ot[k] += t - g_olast; g_olast = t; }
}

/* -------------------------------------------------------------- matvec job -- */
/* nseg segments of rows_per_seg rows; segment s = rows [r0[s], r0[s]+rows_per_seg) of w[s],
 * multiplied by act[s]; output row (s * rows_per_seg + i). */
typedef struct {
    unsigned rows_per_seg, nseg, cols;
    const wt *w[MAXSEG];
    uint64_t r0[MAXSEG];
    const act_t *act[MAXSEG];
    float *out;
} mv_job;

static void mv_worker(int tid, void *p) {
    mv_job *j = p;
    unsigned total = j->rows_per_seg * j->nseg;
    unsigned a = (unsigned)((uint64_t)total * tid / g_nt), b = (unsigned)((uint64_t)total * (tid + 1) / g_nt), r;
    for (r = a; r < b; ++r) {
        unsigned s = r / j->rows_per_seg, lr = r % j->rows_per_seg;
        const wt *w = j->w[s];
        const uint8_t *rp = w->data + (j->r0[s] + lr) * w->rb;
        float v = dot_row(w->type, rp, j->act[s], j->cols);
        if (w->flat && !g_balnocorr) v += c50_bal_corr(rp, w->flat + (j->r0[s] + lr) * w->flrb, j->act[s]->ys, j->cols);
        j->out[r] = v;
    }
}

static void matvec(const wt *w, act_t *a, float *out, uint64_t rows) {
    mv_job m;
    memset(&m, 0, sizeof m);
    act_prepare(a, w->type, w->cols);
    m.rows_per_seg = (unsigned)rows; m.nseg = 1; m.cols = w->cols; m.w[0] = w; m.r0[0] = 0; m.act[0] = a; m.out = out;
    run(mv_worker, &m);
}

/* ---------------------------------------------------------------- attention -- */
/* H2: attention always splits the positions into A3's six chunks, whatever the thread count, and combines them in
   chunk order, so the output does not depend on --threads; thread t runs chunks t, t + g_nt, ... */
#define ATT_CHUNKS 6
#define POS_PER_WORKER ((MAXCTX + ATT_CHUNKS - 1) / ATT_CHUNKS + 8)
#define KVB 34U                  /* bytes of a Q8_0 block */
#define KVROW (HD / 32 * KVB)    /* bytes of one position of one KV head */
typedef struct {
    const float *q;              /* NH x HD, normed and rotated */
    const uint16_t *kc, *vc;     /* [MAXCTX][NKV][HD] F16 */
    const uint8_t *kq, *vq;      /* --kv q8_0: [MAXCTX][NKV][HD / 32] blocks of a F16 scale and 32 int8 */
    unsigned npos;
    float m[ATT_CHUNKS][NH], l[ATT_CHUNKS][NH], acc[ATT_CHUNKS][NH][HD];
    float sc[ATT_CHUNKS][NH][POS_PER_WORKER];
    float *out;                  /* NH x HD */
} att_job;

static void att_chunk(att_job *a, int tid) {
    const unsigned p0 = a->npos * tid / ATT_CHUNKS, p1 = a->npos * (tid + 1) / ATT_CHUNKS, np = p1 - p0, G = NH / NKV;
    const float scale = 1.0f / sqrtf((float)HD);
    unsigned kv, pos, d, h, i;
    for (kv = 0; kv < NKV; ++kv) {
        for (pos = p0; pos < p1; ++pos) {
            const uint16_t *k = a->kc + ((size_t)pos * NKV + kv) * HD;
            if (a->kq) {
                const uint8_t *kb = a->kq + ((size_t)pos * NKV + kv) * KVROW;
                __m256 q8[NH / NKV];   /* one accumulator per query head of the group: 4 on mini, 8 at flash's shape (S3C) */
                unsigned b;
                for (h = 0; h < G; ++h) q8[h] = _mm256_setzero_ps();
                for (b = 0; b < HD / 32; ++b, kb += KVB) {
                    uint16_t hs;
                    __m256 dv;
                    memcpy(&hs, kb, 2);
                    dv = _mm256_set1_ps(c50_h2f(hs));
                    for (d = 0; d < 32; d += 8) {
                        const __m256 kk = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(kb + 2 + d)))));
                        for (h = 0; h < G; ++h) q8[h] = _mm256_fmadd_ps(_mm256_loadu_ps(a->q + (kv * G + h) * HD + b * 32 + d), kk, q8[h]);
                    }
                }
                for (h = 0; h < G; ++h) a->sc[tid][kv * G + h][pos - p0] = c50_hsum_float_8(q8[h]) * scale;
                continue;
            }
            __m256 s8[NH / NKV];
            for (h = 0; h < G; ++h) s8[h] = _mm256_setzero_ps();
            for (d = 0; d < HD; d += 8) {
                const __m256 kk = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
                for (h = 0; h < G; ++h) s8[h] = _mm256_fmadd_ps(_mm256_loadu_ps(a->q + (kv * G + h) * HD + d), kk, s8[h]);
            }
            for (h = 0; h < G; ++h) a->sc[tid][kv * G + h][pos - p0] = c50_hsum_float_8(s8[h]) * scale;
        }
    }
    for (h = 0; h < NH; ++h) {
        float *s = a->sc[tid][h], m = -INFINITY;
        __m256 sum = _mm256_setzero_ps();
        for (i = 0; i < np; ++i) if (s[i] > m) m = s[i];
        for (i = np; i < ((np + 7) & ~7U); ++i) s[i] = -INFINITY;
        for (i = 0; i < np; i += 8) {
            __m256 e = c50_v_expf(_mm256_sub_ps(_mm256_loadu_ps(s + i), _mm256_set1_ps(m)));
            _mm256_storeu_ps(s + i, e);
            sum = _mm256_add_ps(sum, e);
        }
        a->m[tid][h] = m;
        a->l[tid][h] = np ? c50_hsum_float_8(sum) : 0.0f;
        memset(a->acc[tid][h], 0, sizeof(float) * HD);
    }
    for (kv = 0; kv < NKV; ++kv) {
        for (pos = p0; pos < p1; ++pos) {
            const uint16_t *v = a->vc + ((size_t)pos * NKV + kv) * HD;
            if (a->vq) {
                const uint8_t *vb = a->vq + ((size_t)pos * NKV + kv) * KVROW;
                unsigned b;
                for (b = 0; b < HD / 32; ++b, vb += KVB) {
                    uint16_t hs;
                    __m256 dv;
                    memcpy(&hs, vb, 2);
                    dv = _mm256_set1_ps(c50_h2f(hs));
                    for (d = 0; d < 32; d += 8) {
                        const __m256 vv = _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(vb + 2 + d)))));
                        for (h = 0; h < G; ++h) {
                            float *acc = a->acc[tid][kv * G + h] + b * 32 + d;
                            _mm256_storeu_ps(acc, _mm256_fmadd_ps(_mm256_set1_ps(a->sc[tid][kv * G + h][pos - p0]), vv,
                                                                  _mm256_loadu_ps(acc)));
                        }
                    }
                }
                continue;
            }
            for (d = 0; d < HD; d += 8) {
                const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
                for (h = 0; h < G; ++h) {
                    float *acc = a->acc[tid][kv * G + h] + d;
                    _mm256_storeu_ps(acc, _mm256_fmadd_ps(_mm256_set1_ps(a->sc[tid][kv * G + h][pos - p0]), vv,
                                                          _mm256_loadu_ps(acc)));
                }
            }
        }
    }
}

static void att_worker(int tid, void *p) {
    int c;
    for (c = tid; c < ATT_CHUNKS; c += g_nt) att_chunk(p, c);
}

static void att_combine(att_job *a) {
    unsigned h, t, d;
    for (h = 0; h < NH; ++h) {
        float m = -INFINITY, l = 0.0f, *o = a->out + h * HD;
        for (t = 0; t < ATT_CHUNKS; ++t) if (a->l[t][h] > 0 && a->m[t][h] > m) m = a->m[t][h];
        memset(o, 0, sizeof(float) * HD);
        for (t = 0; t < ATT_CHUNKS; ++t) {
            float c = a->l[t][h] > 0 ? expf(a->m[t][h] - m) : 0.0f;
            l += a->l[t][h] * c;
            for (d = 0; d < HD; ++d) o[d] += a->acc[t][h][d] * c;
        }
        for (d = 0; d < HD; ++d) o[d] /= l;
    }
}

#ifdef C50_IK_ATTN
#define C50_ATT_NAME (g_attik ? "ik_flash" : "f32")
/* Stage 3, S3C: --att ik calls ik_llama.cpp's flash attention (iqk_flash_attn_noalibi, linked from ik's libggml.a) from
   every thread of this pool, on the q8_0 cache in this engine's layout, passed by strides.  The cache is read up to the
   position rounded to 32, the rows past the position masked with -inf.  Needs --kv q8_0.  Nothing of ik is copied. */
#include <stdbool.h>
typedef void (*ik_barrier_t)(void *);
struct ggml_init_params { size_t mem_size; void *mem_buffer; bool no_alloc; };
extern void *ggml_init(struct ggml_init_params params);
extern bool iqk_flash_attn_noalibi(int type_q, int type_mask, float max_bias, int neq3, int neq2, long nbq3, long nbq2,
                                   int nek3, int nek2, long nbk3, long nbk2, int nev3, int nev2, long nbv3, long nbv2,
                                   int ne2, int ne1, long nb1, int type_k, int type_v, int Dk, int Dv, int nq, int nk,
                                   int stride_q, int stride_k, int stride_v, int stride_m,
                                   const void *q, const void *k, const void *v, const void *mask, const void *sinks,
                                   float scale, float softcap, float *qkv, void *work_buffer, ik_barrier_t barrier,
                                   void *barrier_data, int ith, int nth, int n_swa, void *indexer);
static int g_attik;
static volatile LONG g_ikb_count, g_ikb_gen, g_ik_fail;
static uint16_t *g_ik_mask;      /* MAXCTX f16: 0 up to the position, -inf past it */
static char *g_ik_work;
typedef struct { const float *q; const uint8_t *k, *v; unsigned nk; float *out; } ik_att_job;

static void ik_barrier(void *p) {
    LONG gen = g_ikb_gen;
    (void)p;
    if (InterlockedIncrement(&g_ikb_count) == g_nt) { g_ikb_count = 0; MemoryBarrier(); InterlockedIncrement(&g_ikb_gen); }
    else while (g_ikb_gen == gen) _mm_pause();
}

static void ik_att_worker(int tid, void *p) {
    const ik_att_job *j = p;
    const long row = (long)NKV * KVROW;
    if (!iqk_flash_attn_noalibi(0, 1, 0.0f, 1, NH, (long)NH * HD * 4, (long)HD * 4, 1, NKV, row * j->nk, (long)KVROW,
                                1, NKV, row * j->nk, (long)KVROW, 1, NH, (long)HD * 4, 8, 8, HD, HD, 1, (int)j->nk,
                                NH * HD * 4, (int)row, (int)row, (int)(j->nk * 2), j->q, j->k, j->v, g_ik_mask, NULL,
                                1.0f / sqrtf((float)HD), 0.0f, j->out, g_ik_work, ik_barrier, NULL, tid, g_nt, 0, NULL))
        InterlockedIncrement(&g_ik_fail);
}

static void ik_init(void) {
    struct ggml_init_params ip = {1024 * 1024, NULL, true};
    size_t slots = (size_t)(4 * NT_MAX + NKV), i;
    if (!ggml_init(ip)) { fprintf(stderr, "ggml_init failed\n"); exit(2); }   /* fills the fp16 table ik reads q8_0 scales with */
    g_ik_mask = _aligned_malloc((size_t)MAXCTX * 2, 64);
    for (i = 0; i < MAXCTX; ++i) g_ik_mask[i] = 0xFC00;
    g_ik_work = _aligned_malloc(2 * slots * (HD + 16) * (NH / NKV) * sizeof(float), 64);
}

/* one layer at position pos: K and V rows 0..pos are written; read up to the next multiple of 32 */
static void ik_attention(const float *q, const uint8_t *k, const uint8_t *v, unsigned pos, float *out) {
    ik_att_job j;
    unsigned nk = (pos + 1 + 31) / 32 * 32, i;
    if (nk < 64) nk = 64;
    for (i = 0; i < nk; ++i) g_ik_mask[i] = i <= pos ? 0 : 0xFC00;
    j.q = q; j.k = k; j.v = v; j.nk = nk; j.out = out;
    run(ik_att_worker, &j);
    if (g_ik_fail) { fprintf(stderr, "iqk_flash_attn_noalibi refused the call\n"); exit(3); }
}
#endif
#ifndef C50_ATT_NAME
#define C50_ATT_NAME "f32"
#endif

/* ------------------------------------------------------------ small kernels -- */
/* ggml_compute_forward_rms_norm_f32: sum of squares in double, scale = 1/sqrtf(mean + eps) */
static void rmsnorm_w(float *y, const float *x, const float *w, unsigned n, float eps) {
    double ss = 0.0;
    unsigned i;
    float mean, scale;
    for (i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    mean = (float)(ss / n);
    scale = 1.0f / sqrtf(mean + eps);
    for (i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

/* NEOX RoPE on the first ROT dims; angles as ggml rope_cache_init (theta *= theta_scale) */
static float g_cos[ROT / 2], g_sin[ROT / 2];
static void rope_table(unsigned pos, float base) {
    const float theta_scale = powf(base, -2.0f / (float)ROT);
    float theta = (float)pos;
    unsigned i;
    for (i = 0; i < ROT / 2; ++i) { g_cos[i] = cosf(theta); g_sin[i] = sinf(theta); theta *= theta_scale; }
}
static void rope(float *v) {
    unsigned i;
    for (i = 0; i < ROT / 2; ++i) {
        const float x0 = v[i], x1 = v[i + ROT / 2];
        v[i] = x0 * g_cos[i] - x1 * g_sin[i];
        v[i + ROT / 2] = x0 * g_sin[i] + x1 * g_cos[i];
    }
}

static void route(const float *logits, const float *bias, unsigned *sel, float *w, float scale, unsigned ne) {
    float sc[MAXNE], bs[MAXNE], gs[NG], sum = 0.0f;
    unsigned keep[NG] = {0}, g, e, k, i;
    for (e = 0; e < ne; ++e) { sc[e] = 1.0f / (1.0f + expf(-logits[e])); bs[e] = sc[e] + bias[e]; }
    for (g = 0; g < NG; ++g) {
        float a = -INFINITY, b = -INFINITY;
        for (e = g * (ne / NG); e < (g + 1) * (ne / NG); ++e) {
            if (bs[e] > a) { b = a; a = bs[e]; } else if (bs[e] > b) b = bs[e];
        }
        gs[g] = a + b;
    }
    for (k = 0; k < TG; ++k) {
        unsigned best = 0; float bv = -INFINITY;
        for (g = 0; g < NG; ++g) if (!keep[g] && gs[g] > bv) { bv = gs[g]; best = g; }
        keep[best] = 1;
    }
    for (k = 0; k < NU; ++k) {
        unsigned best = 0; float bv = -INFINITY;
        for (e = 0; e < ne; ++e) {
            int taken = 0;
            if (!keep[e / (ne / NG)]) continue;
            for (i = 0; i < k; ++i) taken |= sel[i] == e;
            if (!taken && bs[e] > bv) { bv = bs[e]; best = e; }
        }
        sel[k] = best;
        w[k] = sc[best];
        sum += sc[best];
    }
    for (k = 0; k < NU; ++k) w[k] = w[k] / sum * scale;
}

/* S1 arm H: the slot of one of T0 expert e's byte-identical copies, by splitmix64 of (layer, position, e) */
static unsigned copy_slot(unsigned l, unsigned pos, unsigned e) {
    const unsigned G = g_ne / NG, g = e / GE0, j = e % GE0, nc = (G - 1 - j) / GE0 + 1;
    uint64_t z = ((uint64_t)l << 48) ^ ((uint64_t)pos << 16) ^ e;
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return g * G + GE0 * (unsigned)(z % nc) + j;
}

/* ------------------------------------------------------------------ state -- */
typedef struct {
    float x[D], h[D], qkv[QKV_ROWS], ao[D], tmp[D], logits_r[MAXNE];
    unsigned last_sel[NL][NU];    /* S1: the expert slots each MoE layer selected for the last token */
    float gu[MAXSEG * FFE > 2 * FFD ? MAXSEG * FFE : 2 * FFD];   /* gate/up outputs */
    float y[(NU + 1) * D];                                       /* expert down outputs */
    act_t xa, ea[NU + 1];
    att_job att;
    uint16_t *kc, *vc;            /* [NL][MAXCTX][NKV][HD] */
    uint8_t *kq, *vq;             /* --kv q8_0: [NL][MAXCTX][NKV][KVROW] */
    float *logits;                /* VOCAB */
    float eps, rope_base, wscale;
} state_t;

/* ggml's quantize_row_q8_0 on one row of NKV * HD values: amax / 127 per 32, round to nearest */
static void kv_q8_row(uint8_t *dst, const float *x) {
    unsigned b, i;
    for (b = 0; b < NKV * HD / 32; ++b, x += 32, dst += KVB) {
        float amax = 0.0f, dsc, id;
        uint16_t hs;
        for (i = 0; i < 32; ++i) if (fabsf(x[i]) > amax) amax = fabsf(x[i]);
        dsc = amax / 127.0f;
        id = dsc != 0.0f ? 1.0f / dsc : 0.0f;
        hs = _cvtss_sh(dsc, 0);
        memcpy(dst, &hs, 2);
        for (i = 0; i < 32; ++i) ((int8_t *)dst)[2 + i] = (int8_t)lrintf(x[i] * id);
    }
}

typedef struct { float *gu; act_t *ea; unsigned ff, n; } swiglu_job;
static void swiglu_worker(int tid, void *p) {
    swiglu_job *j = p;
    unsigned e, i;
    for (e = tid; e < j->n; e += g_nt) {
        const float *g = j->gu + (size_t)e * 2 * j->ff, *u = g + j->ff;
        float *o = j->ea[e].f;
        for (i = 0; i < j->ff; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(c50_v_silu(_mm256_loadu_ps(g + i)), _mm256_loadu_ps(u + i)));
        j->ea[e].has_k = j->ea[e].has_z = 0;
    }
}

static void forward(const model_t *md, state_t *st, int token, unsigned pos) {
    unsigned l, h, i, e;
    float *x = st->x;
    if (g_organs) g_olast = now_s();
    dequant_row(&md->embd, (uint64_t)token, x);
    rope_table(pos, st->rope_base);
    lap(O_OTHER);
    for (l = 0; l < NL; ++l) {
        const layer_t *L = &md->l[l];
        uint16_t *kc = st->kc + (size_t)l * MAXCTX * NKV * HD, *vc = st->vc + (size_t)l * MAXCTX * NKV * HD;
        mv_job m;
        swiglu_job sj;
        /* attention */
        rmsnorm_w(st->h, x, L->attn_norm, D, st->eps);
        act_set(&st->xa, st->h, D);
        matvec(&L->qkv, &st->xa, st->qkv, QKV_ROWS);
        for (h = 0; h < NH + NKV; ++h) {
            float *v = st->qkv + h * HD;
            rmsnorm_w(v, v, h < NH ? L->qn : L->kn, HD, st->eps);
            rope(v);
        }
        lap(O_ATTN);
        st->att.kq = st->att.vq = NULL;
        if (g_kvq8) {
            st->att.kq = st->kq + (size_t)l * MAXCTX * NKV * KVROW;
            st->att.vq = st->vq + (size_t)l * MAXCTX * NKV * KVROW;
            kv_q8_row(st->kq + ((size_t)l * MAXCTX + pos) * NKV * KVROW, st->qkv + NH * HD);
            kv_q8_row(st->vq + ((size_t)l * MAXCTX + pos) * NKV * KVROW, st->qkv + (NH + NKV) * HD);
        } else
        for (i = 0; i < NKV * HD; ++i) {
            kc[(size_t)pos * NKV * HD + i] = _cvtss_sh(st->qkv[NH * HD + i], 0);
            vc[(size_t)pos * NKV * HD + i] = _cvtss_sh(st->qkv[(NH + NKV) * HD + i], 0);
        }
        st->att.q = st->qkv; st->att.kc = kc; st->att.vc = vc; st->att.npos = pos + 1; st->att.out = st->ao;
#ifdef C50_IK_ATTN
        if (g_attik) ik_attention(st->qkv, st->att.kq, st->att.vq, pos, st->ao);
        else
#endif
        {
            run(att_worker, &st->att);
            att_combine(&st->att);
        }
        lap(O_KV);
        act_set(&st->xa, st->ao, D);
        matvec(&L->o, &st->xa, st->tmp, D);
        for (i = 0; i < D; ++i) x[i] += st->tmp[i];
        lap(O_ATTN);
        /* FFN */
        rmsnorm_w(st->h, x, L->ffn_norm, D, st->eps);
        act_set(&st->xa, st->h, D);
        memset(&m, 0, sizeof m);
        lap(O_OTHER);
        if (l == 0) {
            act_prepare(&st->xa, L->gate.type, D);
            act_prepare(&st->xa, L->up.type, D);
            m.rows_per_seg = FFD; m.nseg = 2; m.cols = D; m.out = st->gu;
            m.w[0] = &L->gate; m.w[1] = &L->up; m.act[0] = m.act[1] = &st->xa;
            run(mv_worker, &m);
            sj.gu = st->gu; sj.ea = st->ea; sj.ff = FFD; sj.n = 1;
            run(swiglu_worker, &sj);
            act_prepare(&st->ea[0], L->down.type, FFD);
            memset(&m, 0, sizeof m);
            m.rows_per_seg = D; m.nseg = 1; m.cols = FFD; m.w[0] = &L->down; m.act[0] = &st->ea[0]; m.out = st->tmp;
            run(mv_worker, &m);
            for (i = 0; i < D; ++i) x[i] += st->tmp[i];
            lap(O_DENSE);
        } else {
            unsigned sel[NU];
            float w[NU];
            if (!g_hash) {
                matvec(&L->rt, &st->xa, st->logits_r, g_ne);
                route(st->logits_r, L->bias, sel, w, st->wscale, g_ne);
            } else {   /* S1 arm H: T0's rows are copy 0 of each group, GE0 contiguous rows per group */
                mv_job mr;
                memset(&mr, 0, sizeof mr);
                mr.rows_per_seg = GE0; mr.nseg = NG; mr.cols = D; mr.out = st->logits_r;
                for (e = 0; e < NG; ++e) { mr.w[e] = &L->rt; mr.r0[e] = (uint64_t)e * (g_ne / NG); mr.act[e] = &st->xa; }
                run(mv_worker, &mr);
                route(st->logits_r, L->hbias, sel, w, st->wscale, NE0);
                for (e = 0; e < NU; ++e) sel[e] = copy_slot(l, pos, sel[e]);
            }
            memcpy(st->last_sel[l], sel, sizeof sel);
            lap(O_ROUTER);
            act_prepare(&st->xa, L->gate.type, D);
            act_prepare(&st->xa, L->up.type, D);
            act_prepare(&st->xa, L->sgate.type, D);
            act_prepare(&st->xa, L->sup.type, D);
            lap(O_OTHER);
            /* gate/up: segment 2e = gate of expert e, 2e+1 = up; 2NU, 2NU+1 = shared */
            m.rows_per_seg = FFE; m.nseg = 2 * (g_ku + 1); m.cols = D; m.out = st->gu;
            for (e = 0; e < g_ku; ++e) {
                m.w[2 * e] = &L->gate; m.r0[2 * e] = (uint64_t)sel[e] * FFE; m.act[2 * e] = &st->xa;
                m.w[2 * e + 1] = &L->up; m.r0[2 * e + 1] = (uint64_t)sel[e] * FFE; m.act[2 * e + 1] = &st->xa;
            }
            m.w[2 * g_ku] = &L->sgate; m.w[2 * g_ku + 1] = &L->sup; m.act[2 * g_ku] = m.act[2 * g_ku + 1] = &st->xa;
            if (!g_organs) {
                run(mv_worker, &m);
                sj.gu = st->gu; sj.ea = st->ea; sj.ff = FFE; sj.n = g_ku + 1;
                run(swiglu_worker, &sj);
                for (e = 0; e < g_ku; ++e) act_prepare(&st->ea[e], L->down.type, FFE);
                act_prepare(&st->ea[g_ku], L->sdown.type, FFE);
            } else {   /* S0: the same rows in two jobs, routed (segments 0..2NU-1) then shared */
                mv_job ms = m;
                m.nseg = 2 * g_ku;
                run(mv_worker, &m);
                sj.gu = st->gu; sj.ea = st->ea; sj.ff = FFE; sj.n = g_ku;
                run(swiglu_worker, &sj);
                for (e = 0; e < g_ku; ++e) act_prepare(&st->ea[e], L->down.type, FFE);
                lap(O_ROUTED);
                ms.nseg = 2; ms.out = st->gu + (size_t)2 * g_ku * FFE;
                ms.w[0] = ms.w[2 * g_ku]; ms.w[1] = ms.w[2 * g_ku + 1]; ms.r0[0] = ms.r0[1] = 0;
                ms.act[0] = ms.act[1] = &st->xa;
                run(mv_worker, &ms);
                sj.gu = st->gu + (size_t)2 * g_ku * FFE; sj.ea = &st->ea[g_ku]; sj.n = 1;
                run(swiglu_worker, &sj);
                act_prepare(&st->ea[g_ku], L->sdown.type, FFE);
                lap(O_SHARED);
            }
            memset(&m, 0, sizeof m);
            m.rows_per_seg = D; m.nseg = g_ku + 1; m.cols = FFE; m.out = st->y;
            for (e = 0; e < g_ku; ++e) { m.w[e] = &L->down; m.r0[e] = (uint64_t)sel[e] * D; m.act[e] = &st->ea[e]; }
            m.w[g_ku] = &L->sdown; m.act[g_ku] = &st->ea[g_ku];
            if (!g_organs) run(mv_worker, &m);
            else {
                mv_job ms;
                memset(&ms, 0, sizeof ms);
                ms.rows_per_seg = D; ms.nseg = 1; ms.cols = FFE; ms.out = st->y + (size_t)g_ku * D;
                ms.w[0] = &L->sdown; ms.act[0] = &st->ea[g_ku];
                m.nseg = g_ku;
                run(mv_worker, &m);
                lap(O_ROUTED);
                run(mv_worker, &ms);
                lap(O_SHARED);
            }
            for (i = 0; i < D; ++i) {
                float s = 0.0f;
                for (e = 0; e < g_ku; ++e) s += w[e] * st->y[(size_t)e * D + i];
                x[i] += s + st->y[(size_t)g_ku * D + i];
            }
            lap(O_OTHER);
        }
    }
    rmsnorm_w(st->h, x, md->out_norm, D, st->eps);
    act_set(&st->xa, st->h, D);
    matvec(&md->out, &st->xa, st->logits, VOCAB);
#ifdef C50_PLANT_HEAD_TWICE   /* S0 planted control: the head is computed twice; only its organ time may grow */
    matvec(&md->out, &st->xa, st->logits, VOCAB);
#endif
    lap(O_HEAD);
}

/* S0: bytes each organ streams for one token at position pos (KV: the K and V rows read). */
static void organ_bytes(const model_t *md, unsigned pos, double *b) {
    unsigned l, k;
    for (k = 0; k < NORG; ++k) b[k] = 0;
    b[O_OTHER] = (double)md->embd.rb;
    b[O_HEAD] = (double)md->out.rb * md->out.rows;
    for (l = 0; l < NL; ++l) {
        const layer_t *L = &md->l[l];
        b[O_ATTN] += (double)L->qkv.rb * QKV_ROWS + (double)L->o.rb * D;
        b[O_KV] += 2.0 * (pos + 1) * NKV * HD * sizeof(uint16_t);
        if (l == 0) b[O_DENSE] += (double)(L->gate.rb + L->up.rb) * FFD + (double)L->down.rb * D;
        else {
            b[O_ROUTER] += (double)L->rt.rb * (g_hash ? NE0 : g_ne);
            b[O_ROUTED] += NU * ((double)(L->gate.rb + L->up.rb) * FFE + (double)L->down.rb * D);
            b[O_SHARED] += (double)(L->sgate.rb + L->sup.rb) * FFE + (double)L->sdown.rb * D;
        }
    }
}

/* ------------------------------------------------------------------ loading -- */
static int g_mem, g_prio;  /* A1b: 0 map / 1 private / 2 large pages; 0 normal / 1 high priority */
static const char *const g_mem_name[] = {"map", "private", "large"};

/* A1b: move the whole GGUF image out of the file mapping into private memory (locked in the working
 * set, or on large pages, which are never paged), and rebase every pointer gguf_open derived from it. */
static void privatize(gguf *g) {
    SIZE_T n = (SIZE_T)g->size, lp;
    uint8_t *mem;
    const uint8_t *old = g->base;
    uint64_t i;
    DWORD flags = MEM_COMMIT | MEM_RESERVE;
    if (g_mem == 2) {
        HANDLE tok;
        TOKEN_PRIVILEGES tp;
        lp = GetLargePageMinimum();
        if (!lp || !OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok) ||
            !LookupPrivilegeValueA(NULL, "SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
            fprintf(stderr, "large pages unavailable\n"); exit(4);
        }
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (!AdjustTokenPrivileges(tok, FALSE, &tp, 0, NULL, NULL) || GetLastError() != ERROR_SUCCESS) {
            fprintf(stderr, "large pages unavailable: SeLockMemoryPrivilege not held\n"); exit(4);
        }
        CloseHandle(tok);
        n = (n + lp - 1) / lp * lp;
        flags |= MEM_LARGE_PAGES;
    }
    mem = VirtualAlloc(NULL, n, flags, PAGE_READWRITE);
    if (!mem) { fprintf(stderr, "private weight allocation failed (%lu)\n", (unsigned long)GetLastError()); exit(4); }
    memcpy(mem, old, (size_t)g->size);
    if (g_mem == 1) {
        if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), n + ((SIZE_T)1 << 30), n + ((SIZE_T)2 << 30),
                                        QUOTA_LIMITS_HARDWS_MIN_ENABLE) || !VirtualLock(mem, n)) {
            fprintf(stderr, "working-set lock failed (%lu)\n", (unsigned long)GetLastError()); exit(4);
        }
    }
    for (i = 0; i < g->n_kv; ++i) {
        g->kv[i].key = (const char *)mem + ((const uint8_t *)g->kv[i].key - old);
        g->kv[i].val = mem + (g->kv[i].val - old);
    }
    for (i = 0; i < g->n_tensors; ++i) {
        g->t[i].name = (const char *)mem + ((const uint8_t *)g->t[i].name - old);
        g->t[i].data = mem + (g->t[i].data - old);
    }
    UnmapViewOfFile(old);
    g->base = mem;
}

static void load_model(model_t *md, const char *path) {
    char name[96];
    unsigned l;
    gguf *g = &md->g;
    gguf_open(g, path);
    if (g_mem) privatize(g);
    if (gguf_u(g, "bailingmoe2.block_count") != NL || gguf_u(g, "bailingmoe2.embedding_length") != D ||
        gguf_u(g, "bailingmoe2.attention.head_count") != NH || gguf_u(g, "bailingmoe2.attention.head_count_kv") != NKV ||
        gguf_u(g, "bailingmoe2.attention.key_length") != HD || gguf_u(g, "bailingmoe2.rope.dimension_count") != ROT ||
        gguf_u(g, "bailingmoe2.expert_used_count") != NU ||
        gguf_u(g, "bailingmoe2.expert_group_count") != NG || gguf_u(g, "bailingmoe2.expert_group_used_count") != TG ||
        gguf_u(g, "bailingmoe2.expert_feed_forward_length") != FFE || gguf_u(g, "bailingmoe2.feed_forward_length") != FFD ||
        gguf_u(g, "bailingmoe2.leading_dense_block_count") != 1 || gguf_u(g, "bailingmoe2.expert_shared_count") != 1 ||
        gguf_u(g, "bailingmoe2.expert_gating_func") != 2 || gguf_u(g, "bailingmoe2.expert_weights_norm") != 1 ||
        gguf_u(g, "bailingmoe2.vocab_size") != VOCAB) {
        fprintf(stderr, "GGUF hyper-parameters differ from the compiled Ling-mini-2.0 shape\n");
        exit(2);
    }
    g_ne = (unsigned)gguf_u(g, "bailingmoe2.expert_count");
    if (g_ne % NG || g_ne / NG < GE0 || g_ne > MAXNE) {
        fprintf(stderr, "expert count %u: must be a multiple of %u, at least %u and at most %u\n", g_ne, NG, NE0, MAXNE);
        exit(2);
    }
    md->embd = wt_get(g, "token_embd.weight", D);
    md->out = wt_get(g, "output.weight", D);
    md->out_norm = f32_get(g, "output_norm.weight", D);
    for (l = 0; l < NL; ++l) {
        layer_t *L = &md->l[l];
#define NM(s) (snprintf(name, sizeof name, "blk.%u." s, l), name)
        L->qkv = wt_get(g, NM("attn_qkv.weight"), D);
        L->o = wt_get(g, NM("attn_output.weight"), D);
        L->attn_norm = f32_get(g, NM("attn_norm.weight"), D);
        L->ffn_norm = f32_get(g, NM("ffn_norm.weight"), D);
        L->qn = f32_get(g, NM("attn_q_norm.weight"), HD);
        L->kn = f32_get(g, NM("attn_k_norm.weight"), HD);
        if (l == 0) {
            L->gate = wt_get(g, NM("ffn_gate.weight"), D);
            L->up = wt_get(g, NM("ffn_up.weight"), D);
            L->down = wt_get(g, NM("ffn_down.weight"), FFD);
        } else {
            L->gate = wt_get(g, NM("ffn_gate_exps.weight"), D);
            L->up = wt_get(g, NM("ffn_up_exps.weight"), D);
            L->down = wt_get(g, NM("ffn_down_exps.weight"), FFE);
            L->sgate = wt_get(g, NM("ffn_gate_shexp.weight"), D);
            L->sup = wt_get(g, NM("ffn_up_shexp.weight"), D);
            L->sdown = wt_get(g, NM("ffn_down_shexp.weight"), FFE);
            L->router = f32_get(g, NM("ffn_gate_inp.weight"), (uint64_t)g_ne * D);
            L->bias = f32_get(g, NM("exp_probs_b.bias"), g_ne);
            L->rt = (wt){GT_F32, D, g_ne, 4 * D, (const uint8_t *)L->router};
            if (g_rbf16) {   /* S1: BF16 copy of the router; every value must be exactly representable */
                const uint64_t n = (uint64_t)g_ne * D;
                const uint32_t *src = (const uint32_t *)L->router;
                uint16_t *dst = VirtualAlloc(NULL, (SIZE_T)(n * 2), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                uint64_t i;
                if (!dst || (g_mem && !VirtualLock(dst, (SIZE_T)(n * 2)))) { fprintf(stderr, "BF16 router allocation failed\n"); exit(4); }
                for (i = 0; i < n; ++i) {
                    if (src[i] & 0xFFFFU) {
                        fprintf(stderr, "router of layer %u: value %llu is not exactly representable in BF16\n", l, (unsigned long long)i);
                        exit(5);
                    }
                    dst[i] = (uint16_t)(src[i] >> 16);
                }
                L->rt = (wt){GT_BF16, D, g_ne, 2 * D, (const uint8_t *)dst};
            }
            if (g_hash) {   /* S1 arm H: copy 0 of T0 expert 32g + j sits at slot g * (E/8) + j */
                unsigned e;
                L->hbias = malloc(sizeof(float) * NE0);
                for (e = 0; e < NE0; ++e) L->hbias[e] = L->bias[(e / GE0) * (g_ne / NG) + e % GE0];
            }
        }
#undef NM
    }
}

static void type_summary(const model_t *md, char *buf, size_t n) {
    const layer_t *a = &md->l[0], *b = &md->l[1];
    snprintf(buf, n, "embd=%s head=%s qkv=%s o=%s dense=%s/%s/%s exps=%s/%s/%s shexp=%s/%s/%s",
             gg_type_name(md->embd.type), gg_type_name(md->out.type), gg_type_name(a->qkv.type), gg_type_name(a->o.type),
             gg_type_name(a->gate.type), gg_type_name(a->up.type), gg_type_name(a->down.type),
             gg_type_name(b->gate.type), gg_type_name(b->up.type), gg_type_name(b->down.type),
             gg_type_name(b->sgate.type), gg_type_name(b->sup.type), gg_type_name(b->sdown.type));
}

/* ----------------------------------------------------------------- selftest --
 * For Q4_K, Q5_K, Q6_K and Q8_0 rows of 2048 random weights (finite fp16 scales):
 *   AVX2 dot vs the generic transcription, and both vs an independent oracle
 *   sum_i dequant(w)_i * dequant(act)_i in double (dequantizers used by the embedding).
 * Error is normalised by the sum over quant blocks of |block dot| (as in C50-A1 addendum 1);
 * bound 1e-5.
 * Planted control: one flipped high bit in one weight byte of the oracle's copy must
 * exceed the bound in >= 190 of 200 trials per type. */
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) { g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27; return g_rng * 2685821657736338717ULL; }

static void fill_row(uint32_t type, uint8_t *p, size_t bytes) {
    size_t i, bb = type == GT_Q8_0 ? 34 : type == GT_Q4_K ? 144 : type == GT_Q5_K ? 176 : 210;
    for (i = 0; i < bytes; ++i) p[i] = (uint8_t)rnd();
    for (i = 0; i < bytes / bb; ++i) {
        uint8_t *b = p + i * bb;
        uint16_t h = (uint16_t)(0x1C00U | (rnd() & 0x3FFU));
        size_t off = type == GT_Q6_K ? 208 : 0;
        memcpy(b + off, &h, 2);
        if (type == GT_Q4_K || type == GT_Q5_K) { h = (uint16_t)(0x1C00U | (rnd() & 0x3FFU)); memcpy(b + 2, &h, 2); }
    }
}

static int selftest(void) {
    const uint32_t types[4] = {GT_Q4_K, GT_Q5_K, GT_Q6_K, GT_Q8_0};
    const unsigned n = D, trials = 200;
    static uint8_t row[2048 / 32 * 34 + 2048 / 256 * 210], bad[sizeof row];
    static float w[D], xa[D];
    static act_t a;
    int fail = 0;
    unsigned t, k, i;
    for (t = 0; t < 4; ++t) {
        wt W = {types[t], n, 1, gg_type_row_bytes(types[t], n), row};
        double worst_gen = 0, worst_or = 0;
        unsigned detected = 0;
        for (k = 0; k < trials; ++k) {
            double ref = 0, absn = 0, ref_bad = 0;
            float avx, gen;
            for (i = 0; i < n; ++i) a.f[i] = (float)((int64_t)(rnd() >> 40) - (1 << 23)) / (float)(1 << 23);
            a.has_k = a.has_z = 0;
            act_prepare(&a, types[t], n);
            fill_row(types[t], row, W.rb);
            avx = dot_row(types[t], row, &a, n);
            switch (types[t]) {
            case GT_Q4_K: gen = strat01_q4k_q8k_dot_generic(row, a.k, n); break;
            case GT_Q5_K: gen = c50_q5_k_dot_generic((const c50_block_q5_k *)row, a.k, n); break;
            case GT_Q6_K: gen = strat01_q6k_q8k_dot_generic(row, a.k, n); break;
            default: gen = c50_q8_0_dot_generic((const c50_block_q8_0 *)row, a.z, n); break;
            }
            for (i = 0; i < n; ++i) xa[i] = types[t] == GT_Q8_0 ? a.z[i / 32].qs[i % 32] * c50_h2f(a.z[i / 32].d)
                                                               : a.k[i / 256].qs[i % 256] * a.k[i / 256].d;
            dequant_row(&W, 0, w);
            {   /* normaliser of C50-A1 addendum 1: sum over quant blocks of |block dot| */
                const unsigned bs = types[t] == GT_Q8_0 ? 32 : 256;
                double blk = 0;
                for (i = 0; i < n; ++i) {
                    ref += (double)w[i] * xa[i];
                    blk += (double)w[i] * xa[i];
                    if ((i + 1) % bs == 0) { absn += fabs(blk); blk = 0; }
                }
            }
            memcpy(bad, row, W.rb);
            {   /* planted: flip bit 3 of one quant byte (outside the scale fields) */
                size_t bb = W.rb / (types[t] == GT_Q8_0 ? n / 32 : n / 256), blk = rnd() % (W.rb / bb), off;
                if (types[t] == GT_Q8_0) off = 2 + rnd() % 32;
                else if (types[t] == GT_Q6_K) off = rnd() % 128;
                else off = bb - 1 - rnd() % 128;
                bad[blk * bb + off] ^= 0x08;
            }
            {
                wt B = W;
                B.data = bad;
                dequant_row(&B, 0, w);
                for (i = 0; i < n; ++i) ref_bad += (double)w[i] * xa[i];
            }
            if (fabs(gen - ref) / absn > worst_or) worst_or = fabs(gen - ref) / absn;
            if (fabs((double)avx - gen) / absn > worst_gen) worst_gen = fabs((double)avx - gen) / absn;
            if (fabs((double)avx - ref_bad) / absn > 1e-5) ++detected;
        }
        printf("selftest %s: worst |avx2-generic| %.2e, worst |generic-oracle| %.2e (bound 1e-5); planted detected %u/%u\n",
               gg_type_name(types[t]), worst_gen, worst_or, detected, trials);
        fail |= worst_gen > 1e-5 || worst_or > 1e-5 || detected < 190;
    }
    {   /* S3D: bal in TQ2_0, four codes, about 1/8 of the groups flat (ternary codes only): the AVX2 dot plus the correction
           against a double oracle on c50_bal_dequant's weights.  Planted: one code moved by a step in a four-level group, and
           the correction switched off; each must exceed the bound in >= 190 of 200 trials. */
        static uint8_t trow[D / 256 * C50_TQ2_BLOCK], tbad[sizeof trow], flat[(D / 256 + 7) / 8];
        double worst = 0;
        unsigned det_code = 0, det_corr = 0, b, j, l;
        for (k = 0; k < trials; ++k) {
            double ref = 0, absn = 0, blk = 0, ref_bad = 0;
            float v, c;
            for (i = 0; i < n; ++i) a.f[i] = (float)((int64_t)(rnd() >> 40) - (1 << 23)) / (float)(1 << 23);
            a.has_k = a.has_z = 0;
            act_prepare(&a, GT_TQ2_0, n);
            for (i = 0; i < sizeof trow; ++i) trow[i] = (uint8_t)rnd();
            for (i = 0; i < sizeof flat; ++i) flat[i] = (uint8_t)(rnd() & rnd() & rnd());
            for (b = 0; b < n / 256; ++b) {
                uint8_t *x = trow + (size_t)b * C50_TQ2_BLOCK;
                uint16_t h = (uint16_t)(0x1C00U | (rnd() & 0x3FFU));
                memcpy(x + 64, &h, 2);
                if (flat[b >> 3] >> (b & 7) & 1)   /* a flat group holds ternary codes: 3 -> 2 */
                    for (j = 0; j < 64; ++j)
                        for (l = 0; l < 4; ++l)
                            if (((x[j] >> (2 * l)) & 3) == 3) x[j] = (uint8_t)(x[j] & ~(1U << (2 * l)));
            }
            c = c50_bal_corr(trow, flat, a.ys, n);
            v = c50_tq2_0_dot_avx2(trow, a.k, n) + c;
            for (i = 0; i < n; ++i) xa[i] = a.k[i / 256].qs[i % 256] * a.k[i / 256].d;
            c50_bal_dequant(trow, flat, w, n);
            for (i = 0; i < n; ++i) {
                ref += (double)w[i] * xa[i];
                blk += (double)w[i] * xa[i];
                if ((i + 1) % 256 == 0) { absn += fabs(blk); blk = 0; }
            }
            memcpy(tbad, trow, sizeof trow);
            {
                size_t bi, off = rnd() % 64;
                unsigned sh = 2 * (unsigned)(rnd() % 4), q;
                do bi = rnd() % (n / 256); while (flat[bi >> 3] >> (bi & 7) & 1);
                q = (tbad[bi * C50_TQ2_BLOCK + off] >> sh) & 3;
                q = q == 3 ? 2 : q + 1;
                tbad[bi * C50_TQ2_BLOCK + off] = (uint8_t)((tbad[bi * C50_TQ2_BLOCK + off] & ~(3U << sh)) | (q << sh));
            }
            c50_bal_dequant(tbad, flat, w, n);
            for (i = 0; i < n; ++i) ref_bad += (double)w[i] * xa[i];
            if (fabs((double)v - ref) / absn > worst) worst = fabs((double)v - ref) / absn;
            if (fabs((double)v - ref_bad) / absn > 1e-5) ++det_code;
            if (fabs((double)(v - c) - ref) / absn > 1e-5) ++det_corr;
        }
        printf("selftest TQ2_0 bal: worst |avx2+corr-oracle| %.2e (bound 1e-5); planted code detected %u/%u, correction off %u/%u\n",
               worst, det_code, trials, det_corr, trials);
        fail |= worst > 1e-5 || det_code < 190 || det_corr < 190;
    }
    printf("selftest %s\n", fail ? "FAIL" : "PASS");
    return fail;
}

/* ------------------------------------------------------------------ scoring -- */
typedef struct { int32_t doc, pos, target, top1; float logp_target, logp_top1; double lse; } rec_t;

static int read_line_ids(FILE *f, int *doc, int **ids, unsigned *n, unsigned *cap) {
    int c, v = 0, have = 0;
    *n = 0;
    if (fscanf(f, "%d\t", doc) != 1) return 0;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); have = 1; }
        else if (c == ',') { if (*n == *cap) { *cap = *cap ? 2 * *cap : 4096; *ids = realloc(*ids, sizeof(int) * *cap); } (*ids)[(*n)++] = v; v = 0; have = 0; }
        else if (c != '\r') { fprintf(stderr, "bad ids line\n"); exit(2); }
    }
    if (have) { if (*n == *cap) { *cap = *cap ? 2 * *cap : 4096; *ids = realloc(*ids, sizeof(int) * *cap); } (*ids)[(*n)++] = v; }
    return 1;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Decode-rate bench: the first document of IDS with >= ctx + n tokens is decoded token by
 * token (teacher-forced, full head, no log-softmax, no dump); steps at positions
 * ctx .. ctx+n-1 are timed one by one.  Prints one JSON line.  Rates need a clean box. */
static int bench(const model_t *md, state_t *st, FILE *fi, unsigned ctx, unsigned nsteps, const char *types,
                 const char *model_path) {
    int doc, *ids = NULL;
    unsigned n, cap = 0, p;
    double *t = malloc(sizeof(double) * nsteps), t_pre, med, sum_t = 0, ob[NORG], bytes[NORG] = {0};
    PROCESS_MEMORY_COUNTERS pmc;
    int k;
    unsigned *cnt = calloc((size_t)NL * g_ne, sizeof(unsigned)), l, e, distinct = 0, copy0 = 0;   /* S1 selection spread */
    while (read_line_ids(fi, &doc, &ids, &n, &cap)) {
        if (n < ctx + nsteps) continue;
        printf("CONFIG engine=c50_engine mode=bench model=%s doc=%d ctx=%u steps=%u threads=%d cores=%s "
               "kv=%s barrier_extra=%d experts_used=%u types=[%s] mem=%s prio=%s organs=%d experts=%u router=%s hash=%d plant=%s\n", model_path, doc, ctx, nsteps,
               g_nt, g_cores, g_kvq8 ? "q8_0" : "f16", g_barrier_extra, g_ku, types, g_mem_name[g_mem],
               g_prio ? "high" : "normal", g_organs, g_ne, g_rbf16 ? "bf16" : "f32", g_hash,
#ifdef C50_PLANT_HEAD_TWICE
               "head_twice"
#else
               "none"
#endif
               );
        fflush(stdout);
        t_pre = now_s();
        for (p = 0; p < ctx; ++p) forward(md, st, ids[p], p);
        t_pre = now_s() - t_pre;
        memset(g_ot, 0, sizeof g_ot);
        g_runs = 0;
        for (p = 0; p < nsteps; ++p) {
            double t0 = now_s();
            forward(md, st, ids[ctx + p], ctx + p);
            t[p] = now_s() - t0;
            sum_t += t[p];
            organ_bytes(md, ctx + p, ob);
            for (k = 0; k < NORG; ++k) bytes[k] += ob[k] / nsteps;
            for (l = 1; l < NL; ++l) for (k = 0; k < (int)NU; ++k) ++cnt[(size_t)l * g_ne + st->last_sel[l][k]];   /* the full selection */
        }
        for (l = 1; l < NL; ++l)
            for (e = 0; e < g_ne; ++e) {
                distinct += cnt[(size_t)l * g_ne + e] > 0;
                if (e % (g_ne / NG) < GE0) copy0 += cnt[(size_t)l * g_ne + e];
            }
        qsort(t, nsteps, sizeof *t, cmpd);
        med = nsteps % 2 ? t[nsteps / 2] : 0.5 * (t[nsteps / 2 - 1] + t[nsteps / 2]);
        memset(&pmc, 0, sizeof pmc);
        GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
        printf("{\"mode\":\"bench\",\"ctx\":%u,\"steps\":%u,\"fill_s\":%.3f,\"median_step_s\":%.6f,\"min_step_s\":%.6f,"
               "\"max_step_s\":%.6f,\"median_tok_s\":%.3f,\"mean_step_s\":%.6f,\"peak_working_set_bytes\":%llu,"
               "\"peak_commit_bytes\":%llu,\"organs\":%d", ctx, nsteps, t_pre, med, t[0], t[nsteps - 1], 1.0 / med,
               sum_t / nsteps, (unsigned long long)pmc.PeakWorkingSetSize, (unsigned long long)pmc.PeakPagefileUsage, g_organs);
        printf(",\"jobs_per_step\":%.2f", (double)g_runs / nsteps);
        /* S1: the share of the pool's (layer, slot) pairs selected at least once, and of selections on copy 0 */
        printf(",\"experts\":%u,\"sel_distinct_frac\":%.5f,\"sel_copy0_frac\":%.5f", g_ne,
               (double)distinct / ((NL - 1) * g_ne), (double)copy0 / ((double)(NL - 1) * NU * nsteps));
        printf(",\"organ_bytes\":{");   /* the mean bytes each organ streams per timed token */
        for (k = 0; k < NORG; ++k) printf("%s\"%s\":%.0f", k ? "," : "", g_org_name[k], bytes[k]);
        printf("}");
        if (g_organs) {   /* the mean seconds per step charged to each organ */
            printf(",\"organ_mean_s\":{");
            for (k = 0; k < NORG; ++k) printf("%s\"%s\":%.7f", k ? "," : "", g_org_name[k], g_ot[k] / nsteps);
            printf("}");
        }
        printf("}\n");
        return 0;
    }
    fprintf(stderr, "no document with >= %u tokens\n", ctx + nsteps);
    return 2;
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *ids_path = NULL, *out = NULL, *bench_path = NULL;
    unsigned bench_ctx = 2048, bench_n = 128;
    int dump = 0, hidden = 0, i;
    model_t *md = calloc(1, sizeof *md);
    state_t *st;
    char types[256], path[1024];
    FILE *fi, *fpos, *flp = NULL, *fhid = NULL;
    int doc, *ids = NULL;
    unsigned n, cap = 0, docs = 0;
    size_t positions = 0;
    double t0, wall;
    float *row;
    for (i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--score") && i + 1 < argc) ids_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--dump-logprobs")) dump = 1;
        else if (!strcmp(argv[i], "--dump-hidden")) hidden = 1;  /* A5: final-norm output, D floats per position */
        else if (!strcmp(argv[i], "--mem") && i + 1 < argc) {
            ++i;
            g_mem = !strcmp(argv[i], "map") ? 0 : !strcmp(argv[i], "private") ? 1 : !strcmp(argv[i], "large") ? 2 : -1;
            if (g_mem < 0) { fprintf(stderr, "--mem must be map, private or large\n"); return 2; }
        }
        else if (!strcmp(argv[i], "--prio") && i + 1 < argc) {
            ++i;
            g_prio = !strcmp(argv[i], "normal") ? 0 : !strcmp(argv[i], "high") ? 1 : -1;
            if (g_prio < 0) { fprintf(stderr, "--prio must be normal or high\n"); return 2; }
        }
        else if (!strcmp(argv[i], "--organs")) g_organs = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) {   /* H2 */
            g_nt = atoi(argv[++i]);
            if (g_nt < 1 || g_nt > NT_MAX) { fprintf(stderr, "--threads must be 1..%d\n", NT_MAX); return 2; }
        }
        else if (!strcmp(argv[i], "--hash-copies")) g_hash = 1;
        else if (!strcmp(argv[i], "--bal-nocorr")) g_balnocorr = 1;
        else if (!strcmp(argv[i], "--barrier-extra") && i + 1 < argc) g_barrier_extra = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts-used") && i + 1 < argc) {
            g_ku = (unsigned)atoi(argv[++i]);
            if (g_ku < 1 || g_ku > NU) { fprintf(stderr, "--experts-used must be in [1, %u]\n", NU); return 2; }
        }
        else if (!strcmp(argv[i], "--kv") && i + 1 < argc) {
            ++i;
            g_kvq8 = !strcmp(argv[i], "q8_0") ? 1 : !strcmp(argv[i], "f16") ? 0 : -1;
            if (g_kvq8 < 0) { fprintf(stderr, "--kv must be f16 or q8_0\n"); return 2; }
        }
        else if (!strcmp(argv[i], "--router") && i + 1 < argc) {
            ++i;
            g_rbf16 = !strcmp(argv[i], "f32") ? 0 : !strcmp(argv[i], "bf16") ? 1 : -1;
            if (g_rbf16 < 0) { fprintf(stderr, "--router must be f32 or bf16\n"); return 2; }
        }
#ifdef C50_IK_ATTN
        else if (!strcmp(argv[i], "--att") && i + 1 < argc) {
            ++i;
            g_attik = !strcmp(argv[i], "ik") ? 1 : !strcmp(argv[i], "own") ? 0 : -1;
            if (g_attik < 0) { fprintf(stderr, "--att must be own or ik\n"); return 2; }
        }
#endif
        else if (!strcmp(argv[i], "--selftest")) return selftest();
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench_path = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) bench_ctx = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) bench_n = (unsigned)atoi(argv[++i]);
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (!model_path || (!bench_path && (!ids_path || !out)) || bench_ctx + bench_n > MAXCTX || !bench_n) {
        fprintf(stderr, "usage: c50_engine --model GGUF --score IDS.tsv --out PREFIX [--dump-logprobs]\n"
                        "       c50_engine --model GGUF --bench IDS.tsv [--ctx 2048] [--steps 128]\n"
                        "       options: [--mem map|private|large] [--prio normal|high] [--organs]\n"
                        "                [--router f32|bf16] [--hash-copies] [--threads N]\n");
        return 2;
    }
    if (g_prio && !SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS)) { fprintf(stderr, "priority change failed\n"); return 4; }
    load_model(md, model_path);
    st = calloc(1, sizeof *st);
    st->kc = VirtualAlloc(NULL, (size_t)NL * MAXCTX * NKV * HD * 2, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    st->vc = VirtualAlloc(NULL, (size_t)NL * MAXCTX * NKV * HD * 2, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (g_kvq8) {
        st->kq = VirtualAlloc(NULL, (size_t)NL * MAXCTX * NKV * KVROW, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        st->vq = VirtualAlloc(NULL, (size_t)NL * MAXCTX * NKV * KVROW, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!st->kq || !st->vq) { fprintf(stderr, "allocation failed\n"); return 2; }
    }
    st->logits = malloc(sizeof(float) * VOCAB);
    row = malloc(sizeof(float) * VOCAB);
    st->eps = gguf_f(&md->g, "bailingmoe2.attention.layer_norm_rms_epsilon");
    st->rope_base = gguf_f(&md->g, "bailingmoe2.rope.freq_base");
    st->wscale = gguf_f(&md->g, "bailingmoe2.expert_weights_scale");
    /* Planted faults for the A3 system-gate control (addendum 3); separate binaries only, the CONFIG
     * line prints the planted value.  The gate binary is built without either macro. */
#ifdef C50_PLANT_WSCALE
    st->wscale *= (float)(C50_PLANT_WSCALE);
#endif
#ifdef C50_PLANT_ROPE_BASE
    st->rope_base = (float)(C50_PLANT_ROPE_BASE);
#endif
    if (!st->kc || !st->vc || !st->logits || !row) { fprintf(stderr, "allocation failed\n"); return 2; }
#ifdef C50_IK_ATTN
    if (g_attik && !g_kvq8) { fprintf(stderr, "--att ik needs --kv q8_0\n"); return 2; }
    if (g_attik) ik_init();
#endif
    start_pool();
    type_summary(md, types, sizeof types);
    if (bench_path) {
        fi = fopen(bench_path, "rb");
        if (!fi) { fprintf(stderr, "cannot open ids\n"); return 2; }
        return bench(md, st, fi, bench_ctx, bench_n, types, model_path);
    }
    fi = fopen(ids_path, "rb");
    if (!fi) { fprintf(stderr, "cannot open ids\n"); return 2; }
    while (read_line_ids(fi, &doc, &ids, &n, &cap)) {
        if (n < 2 || n > MAXCTX) { fprintf(stderr, "document length outside [2, %u]\n", MAXCTX); return 2; }
        positions += n - 1; ++docs;
    }
    rewind(fi);
    printf("CONFIG engine=c50_engine model=%s docs=%u positions=%zu threads=%d cores=%s kv=%s "
           "attention=%s eps=%g rope_base=%g weights_scale=%g dump=%d hidden=%d types=[%s] mem=%s prio=%s organs=%d "
           "experts=%u router=%s hash=%d bal=%s\n",
           model_path, docs, positions, g_nt, g_cores, g_kvq8 ? "q8_0" : "f16", C50_ATT_NAME,
           st->eps, st->rope_base, st->wscale, dump, hidden, types, g_mem_name[g_mem], g_prio ? "high" : "normal", g_organs,
           g_ne, g_rbf16 ? "bf16" : "f32", g_hash, g_balnocorr ? "nocorr" : "corr");
    fflush(stdout);
    snprintf(path, sizeof path, "%s.pos.bin", out);
    fpos = fopen(path, "wb");
    if (dump) { snprintf(path, sizeof path, "%s.logp.f32", out); flp = fopen(path, "wb"); }
    if (hidden) { snprintf(path, sizeof path, "%s.hid.f32", out); fhid = fopen(path, "wb"); }
    if (!fpos || (dump && !flp) || (hidden && !fhid)) { fprintf(stderr, "cannot open outputs\n"); return 2; }
    t0 = now_s();
    while (read_line_ids(fi, &doc, &ids, &n, &cap)) {
        unsigned p;
        for (p = 0; p + 1 < n; ++p) {
            double mx = -INFINITY, sum = 0.0, lse;
            unsigned v, arg = 0;
            rec_t r;
            if (ids[p] < 0 || ids[p] >= (int)VOCAB) { fprintf(stderr, "token id outside the vocabulary\n"); return 2; }
            forward(md, st, ids[p], p);
            for (v = 0; v < VOCAB; ++v) if (st->logits[v] > mx) { mx = st->logits[v]; arg = v; }
            for (v = 0; v < VOCAB; ++v) sum += exp((double)st->logits[v] - mx);
            lse = mx + log(sum);
            r.doc = doc; r.pos = (int32_t)(p + 1); r.target = ids[p + 1]; r.top1 = (int32_t)arg;
            r.logp_target = (float)(st->logits[ids[p + 1]] - lse); r.logp_top1 = (float)(st->logits[arg] - lse); r.lse = lse;
            fwrite(&r, sizeof r, 1, fpos);
            if (flp) {
                for (v = 0; v < VOCAB; ++v) row[v] = (float)(st->logits[v] - lse);
                fwrite(row, sizeof(float), VOCAB, flp);
            }
            if (fhid) fwrite(st->h, sizeof(float), D, fhid);
        }
    }
    wall = now_s() - t0;
    fclose(fpos);
    if (flp) fclose(flp);
    if (fhid) fclose(fhid);
    snprintf(path, sizeof path, "%s.json", out);
    fi = fopen(path, "w");
    fprintf(fi, "{\"engine\":\"c50_engine\",\"model\":\"%s\",\"n_vocab\":%u,\"docs\":%u,\"positions\":%zu,\"threads\":%d,"
                "\"ubatch\":1,\"ctx\":%u,\"flash_attn\":\"n/a\",\"kv\":\"f16\",\"dump\":%d,\"wall_s\":%.3f,\"types\":\"%s\"}\n",
            model_path, VOCAB, docs, positions, g_nt, MAXCTX, dump, wall, types);
    fclose(fi);
    printf("DONE positions=%zu wall_s=%.1f\n", positions, wall);
    return 0;
}
