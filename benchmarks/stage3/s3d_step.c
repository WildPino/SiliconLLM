/* Stage 3, S3D part 3: the step's rows at Ling-flash's shapes, one token and two, in the engine's pool.  Random weights (the rate does
 * not depend on the values, E45).  The engine is included whole (C50_FLASH_SHAPES, C50_IK_ATTN), as s3c_attn.c does.
 *
 * Arms (--arm):
 *   E1      routed experts, k = 4, 31 MoE layers, bal-TQ2_0 with the correction (c50_engine.c's dot and c50_bal_corr), one token
 *   E1_bn   the same at IQ2_BN through ik's iqk_mul_mat (the desk's format)
 *   E1s     sx3's experts: the top slot from an IQ3_KS copy (ik), the other 3 bal, one token
 *   E2      sx3's experts, two tokens sharing --share 0|2|4 experts (from 1 up, the top slot is shared too)
 *   E2_tr   sx3's experts, two tokens, pairs from s3d_reuse.py's trace (--trace FILE)
 *   O       organs at IQ2_KS (ik): QKV 5120 x 4096, O 4096^2, shared expert (31 layers), dense layer 0 (9216); --ny 1|2
 *   H       the head's preview, IQ2_BN 157,184 x 4096 (ik); --ny 1|2
 *   A       ik's flash attention in the engine (c50_engine.c ik_attention), q8_0, --ctx; --nq 1|2; --a2 one|two (one call with two
 *           query rows, or two calls with one)
 * Experts: 64 per layer for bal, the slot's copy and IQ2_BN, distinct per layer; selections random, or the trace's pairs mapped to
 * distinct experts (overlap kept).  A shared expert's rows are dotted with both activations while the row is hot (bal); ik takes
 * the columns in one call.  Jobs per layer as the engine: gate and up in one, SwiGLU with the down activations' quantization in one,
 * down in one, then the weighted sum on the main thread.
 * --check: every path against a double product on dequantized rows (rel_err), the wrong rows (must be far), and two columns against
 * one (ik and bal); attention with two queries in one call against two calls.  CONFIG, CHECK and RESULT lines are JSON.
 * Build: benchmarks/stage3/s3d_build.sh
 */
#define C50_IK_ATTN
#define main c50_engine_main
#include "c50_engine.c"
#undef main

#define T_Q8K 15
#define T_IQ2_BN 135
#define T_Q8K64 136
#define T_IQ2_KS 145
#define T_IQ3_KS 156
extern size_t ggml_row_size(int type, int64_t ne);
extern void quantize_row_q8_K(const float *x, void *y, int64_t k);
extern void quantize_row_q8_K64(const float *x, void *y, int64_t k);
extern size_t quantize_iq2_ks(const float *src, void *dst, int64_t nrows, int64_t n_per_row, const float *imatrix, const void *ud);
extern size_t quantize_iq3_ks(const float *src, void *dst, int64_t nrows, int64_t n_per_row, const float *imatrix, const void *ud);
extern void quantize_row_iq2_bn(const float *x, void *y, int64_t k);
extern void dequantize_row_iq2_ks(const void *x, float *y, int64_t k);
extern void dequantize_row_iq3_ks(const void *x, float *y, int64_t k);
extern void dequantize_row_iq2_bn(const void *x, float *y, int64_t k);
extern bool iqk_mul_mat(long Nx, long Ny, long ne00, int typeA, const void *A, long strideA, int typeB, const void *B, long strideB,
                        float *C, long stride_C, int ith, int nth);

#define NMOE 31U
#define MAXEXP 256U
static unsigned NEXP = 64;   /* experts per layer: 64, or flash's 256 (--nexp, amendment 1) */
static unsigned VOC = 157184;   /* the head's rows; --voc 4096 (4.2 MB, inside L3) is amendment 1's planted control */
#define QKVR 5120U

/* a JSON string: backslashes and quotes escaped (Windows paths) */
static void json_str(const char *s) {
    putchar('"');
    for (; *s; ++s) { if (*s == '\\' || *s == '"') putchar('\\'); putchar(*s); }
    putchar('"');
}

static uint64_t rs = 20261207u;
static uint64_t rnd64(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static float gauss(void) {
    double u1 = (double)(rnd64() >> 11) / 9007199254740992.0, u2 = (double)(rnd64() >> 11) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1 + 1e-12)) * cos(6.283185307179586 * u2));
}
static void *big(size_t n) {
    void *p = VirtualAlloc(NULL, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) { fprintf(stderr, "allocation of %zu bytes failed\n", n); exit(4); }
    return p;
}
static int ik_act_type(int t) { return t == T_IQ2_BN ? T_Q8K64 : T_Q8K; }
static void ik_quant(int wtype, const float *x, uint8_t *y, unsigned n) {
    if (ik_act_type(wtype) == T_Q8K64) quantize_row_q8_K64(x, y, n); else quantize_row_q8_K(x, y, n);
}
static void ik_deq(int t, const uint8_t *row, float *y, unsigned n) {
    if (t == T_IQ2_KS) dequantize_row_iq2_ks(row, y, n);
    else if (t == T_IQ3_KS) dequantize_row_iq3_ks(row, y, n);
    else {   /* IQ2_BN's row: a float scale (row_meta_size 4), then the blocks; ik's dequantize reads the blocks only */
        float sc;
        unsigned i;
        memcpy(&sc, row, 4);
        dequantize_row_iq2_bn(row + 4, y, n);
        for (i = 0; i < n; ++i) y[i] *= sc;
    }
}

/* ------------------------------------------------------------------ matrices -- */
typedef struct { int type; unsigned cols, rows; size_t rb; uint8_t *data; uint8_t *flat; unsigned flrb; } mat_t;   /* type 0: bal */

/* rows x cols of `type`, count copies (experts) of rows each, filled from 256 quantized template rows (ik) or random codes (bal) */
static mat_t make(int type, unsigned rows, unsigned cols, unsigned count) {
    mat_t m;
    size_t i, total = (size_t)rows * count;
    m.type = type; m.cols = cols; m.rows = rows;
    m.flat = NULL; m.flrb = 0;
    if (type == 0) {
        m.rb = (size_t)cols / 256 * C50_TQ2_BLOCK;
        m.data = big(m.rb * total);
        for (i = 0; i < m.rb * total / 8; ++i) ((uint64_t *)m.data)[i] = rnd64();
        for (i = 0; i < total * (cols / 256); ++i) {
            uint16_t h = (uint16_t)(0x1C00U | (rnd64() & 0x3FFU));
            memcpy(m.data + i * C50_TQ2_BLOCK + 64, &h, 2);
        }
        m.flrb = (cols / 256 + 7) / 8;
        m.flat = big((size_t)m.flrb * total);   /* zero: every group four-level (mini flagged about 0.01% of its groups) */
        return m;
    }
    {   /* 256 template rows, quantized once per (type, cols) */
        static struct { int type; unsigned cols; uint8_t *tpl; } cache[8];
        static unsigned ncache;
        const unsigned nt = 256;
        uint8_t *tpl = NULL;
        unsigned c;
        m.rb = ggml_row_size(type, cols);
        for (c = 0; c < ncache; ++c) if (cache[c].type == type && cache[c].cols == cols) tpl = cache[c].tpl;
        if (!tpl) {
            float *src = malloc(sizeof(float) * cols * nt);
            tpl = malloc(m.rb * nt);
            for (i = 0; i < (size_t)cols * nt; ++i) src[i] = 0.02f * gauss();
            if (type == T_IQ2_KS) quantize_iq2_ks(src, tpl, nt, cols, NULL, NULL);
            else if (type == T_IQ3_KS) quantize_iq3_ks(src, tpl, nt, cols, NULL, NULL);
            else for (i = 0; i < nt; ++i) quantize_row_iq2_bn(src + i * cols, tpl + i * m.rb, cols);
            free(src);
            if (ncache < 8) { cache[ncache].type = type; cache[ncache].cols = cols; cache[ncache].tpl = tpl; ++ncache; }
        }
        m.data = big(m.rb * total);
        for (i = 0; i < total; ++i) memcpy(m.data + i * m.rb, tpl + (rnd64() % nt) * m.rb, m.rb);
    }
    return m;
}

/* ---------------------------------------------------------------------- jobs -- */
typedef struct {
    const mat_t *m; unsigned r0, rows, ny;      /* rows r0 .. r0 + rows of m (an expert's block) */
    const act_t *act[2];                         /* bal */
    const uint8_t *ika; size_t ikrb;             /* ik: ny columns, contiguous */
    float *out; unsigned ostride;                /* column j at out + j * ostride */
} seg_t;
typedef struct { seg_t s[24]; unsigned n; } job_t;
static volatile LONG g_ikfail;

/* amendment 1, --read: each segment's rows are read (AVX2 loads, xor) and not dotted, through the same jobs and split: the
   least time the arm's own bytes take in this pool, against which the dotted arm is compared */
static int g_read;
static volatile LONG64 g_rsink;
static uint64_t g_bytes;   /* weight bytes the step's jobs cover (rows x row bytes, bal's flag bits included) */
static void read_bytes(const uint8_t *p, size_t n) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    size_t i = 0;
    uint64_t t = 0, w[4];
    for (; i + 128 <= n; i += 128) {
        a0 = _mm256_xor_si256(a0, _mm256_loadu_si256((const __m256i *)(p + i)));
        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256((const __m256i *)(p + i + 32)));
        a2 = _mm256_xor_si256(a2, _mm256_loadu_si256((const __m256i *)(p + i + 64)));
        a3 = _mm256_xor_si256(a3, _mm256_loadu_si256((const __m256i *)(p + i + 96)));
    }
    for (; i < n; ++i) t ^= p[i];
    _mm256_storeu_si256((__m256i *)w, _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3)));
    InterlockedXor64(&g_rsink, (LONG64)(t ^ w[0] ^ w[1] ^ w[2] ^ w[3]));
}
static void seg_rows(const seg_t *s, unsigned a, unsigned b) {
    const mat_t *m = s->m;
    if (g_read) {
        read_bytes(m->data + ((size_t)s->r0 + a) * m->rb, (size_t)(b - a) * m->rb);
        if (m->flat) read_bytes(m->flat + ((size_t)s->r0 + a) * m->flrb, (size_t)(b - a) * m->flrb);
        return;
    }
    if (m->type == 0) {
        unsigned r, j;
        for (r = a; r < b; ++r) {
            const size_t gr = (size_t)s->r0 + r;
            const uint8_t *rp = m->data + gr * m->rb, *fl = m->flat + gr * m->flrb;
            for (j = 0; j < s->ny; ++j)
                s->out[j * s->ostride + r] = c50_tq2_0_dot_avx2(rp, s->act[j]->k, m->cols) + c50_bal_corr(rp, fl, s->act[j]->ys, m->cols);
        }
    } else if (!iqk_mul_mat(b - a, s->ny, m->cols, m->type, m->data + ((size_t)s->r0 + a) * m->rb, (long)m->rb, ik_act_type(m->type),
                            s->ika, (long)s->ikrb, s->out + a, s->ostride, 0, 1))
        InterlockedIncrement(&g_ikfail);
}

/* every thread takes its slice of every segment, in 16-row units: segments of different cost (the slot's IQ3_KS rows, rows dotted
   with two activations) are spread over all threads.  The engine's mv_worker cuts the job's rows into contiguous blocks, which is
   balanced only when every segment costs the same; S3D's first session (VOID) showed it is not, here. */
static void job_worker(int tid, void *p) {
    const job_t *j = p;
    unsigned i;
    for (i = 0; i < j->n; ++i) {
        const unsigned n16 = j->s[i].rows / 16;
        const unsigned a = (unsigned)((uint64_t)n16 * tid / g_nt) * 16, b = (unsigned)((uint64_t)n16 * (tid + 1) / g_nt) * 16;
        if (b > a) seg_rows(&j->s[i], a, b);
    }
}
static void run_job(job_t *j) {
    unsigned i;
    for (i = 0; i < j->n; ++i) g_bytes += (uint64_t)j->s[i].rows * (j->s[i].m->rb + j->s[i].m->flrb);
    run(job_worker, j); if (g_ikfail) { fprintf(stderr, "iqk_mul_mat refused a call\n"); exit(3); } }

/* -------------------------------------------------------------------- experts -- */
typedef struct { unsigned id; int slot; unsigned ntok, tok[2]; } unit_t;
static mat_t Eg[NMOE], Eu[NMOE], Ed[NMOE], Sg[NMOE], Su[NMOE], Sd[NMOE];   /* bal (or IQ2_BN for E1_bn); the slot's IQ3_KS copy */
static float X[2][D], GU[8][2][2][FFE], Y[8][2][D], XO[2][D];
static act_t XA[2], EA[8][2];
static uint8_t *IKX, *IKD[8];
static size_t IKXRB, IKDRB;
static int g_bn;
static uint64_t g_units, g_layers;   /* distinct experts read, layers run: the step's sharing as run */
typedef struct { unit_t *u; unsigned nu; } sw_job;

static void sw_worker(int tid, void *p) {
    const sw_job *s = p;
    unsigned w, i;
    for (w = tid; w < s->nu * 2; w += g_nt) {
        const unit_t *u = &s->u[w / 2];
        const unsigned j = w % 2;
        float *h = EA[w / 2][j].f;
        if (j >= u->ntok) continue;
        for (i = 0; i < FFE; i += 8)
            _mm256_storeu_ps(h + i, _mm256_mul_ps(c50_v_silu(_mm256_loadu_ps(GU[w / 2][0][j] + i)), _mm256_loadu_ps(GU[w / 2][1][j] + i)));
        if (u->slot || g_bn) ik_quant(u->slot ? T_IQ3_KS : T_IQ2_BN, h, IKD[w / 2] + j * IKDRB, FFE);
        else { EA[w / 2][j].has_k = EA[w / 2][j].has_z = 0; act_prepare(&EA[w / 2][j], GT_TQ2_0, FFE); }
    }
}

/* one MoE layer for ntok tokens; sel[t][0..3], the first is the top slot (read from the copy when slots) */
static void expert_layer(unsigned l, unsigned ntok, const unsigned sel[2][4], int slots) {
    unit_t u[8];
    unsigned nu = 0, t, k, i, e;
    job_t J;
    sw_job sj;
    for (t = 0; t < ntok; ++t) {   /* the engine quantizes x for each format it reads */
        act_set(&XA[t], X[t], D);
        act_prepare(&XA[t], GT_TQ2_0, D);
        if (slots || g_bn) ik_quant(g_bn ? T_IQ2_BN : T_IQ3_KS, X[t], IKX + t * IKXRB, D);
        for (k = 0; k < 4; ++k) {
            const int sl = slots && k == 0;
            for (e = 0; e < nu; ++e) if (u[e].id == sel[t][k] && u[e].slot == sl) break;
            if (e == nu) { u[nu].id = sel[t][k]; u[nu].slot = sl; u[nu].ntok = 0; ++nu; }
            u[e].tok[u[e].ntok++] = t;
        }
    }
    g_units += nu; g_layers += 1;
    J.n = 0;
    for (e = 0; e < nu; ++e) {
        const int ik = u[e].slot || g_bn;
        const mat_t *g = u[e].slot ? &Sg[l] : &Eg[l], *up = u[e].slot ? &Su[l] : &Eu[l];
        for (i = 0; i < 2; ++i) {
            seg_t *s = &J.s[J.n++];
            s->m = i ? up : g; s->r0 = u[e].id * FFE; s->rows = FFE; s->ny = u[e].ntok;
            s->act[0] = &XA[u[e].tok[0]]; s->act[1] = u[e].ntok > 1 ? &XA[u[e].tok[1]] : NULL;
            s->ika = ik ? IKX + u[e].tok[0] * IKXRB : NULL; s->ikrb = IKXRB;   /* two tokens: columns 0 and 1, contiguous */
            s->out = GU[e][i][0]; s->ostride = FFE;
        }
    }
    run_job(&J);
    sj.u = u; sj.nu = nu;
    run(sw_worker, &sj);
    J.n = 0;
    for (e = 0; e < nu; ++e) {
        seg_t *s = &J.s[J.n++];
        const unsigned j0 = 0;
        s->m = u[e].slot ? &Sd[l] : &Ed[l]; s->r0 = u[e].id * D; s->rows = D; s->ny = u[e].ntok;
        s->act[0] = &EA[e][j0]; s->act[1] = &EA[e][1];
        s->ika = IKD[e]; s->ikrb = IKDRB;
        s->out = Y[e][0]; s->ostride = D;
    }
    run_job(&J);
    for (t = 0; t < ntok; ++t)
        for (i = 0; i < D; ++i) {
            float s = 0.0f;
            for (e = 0; e < nu; ++e) for (k = 0; k < u[e].ntok; ++k) if (u[e].tok[k] == t) s += 0.25f * Y[e][k][i];
            XO[t][i] = s;
        }
}

/* ---------------------------------------------------------------------- checks -- */
static double rel(const float *got, const double *want, unsigned n) {
    double a = 0, b = 0;
    unsigned i;
    for (i = 0; i < n; ++i) { a += (got[i] - want[i]) * (got[i] - want[i]); b += want[i] * want[i]; }
    return sqrt(a / b);
}
/* rows r0.. of m against x (floats): the kernel's path (ny columns) and a double reference on the dequantized rows (shift: other rows) */
static void check_mat(const mat_t *m, unsigned r0, unsigned rows, double *err, double *wrong, double *cols2) {
    static float x[2][FFD], w[FFD], out[2][4096], one[4096];
    static double ref[4096], refw[4096];
    static act_t a[2];
    uint8_t *ika = _aligned_malloc(2 * ggml_row_size(T_Q8K, FFD) + 64, 64);
    size_t ikrb = m->type ? ggml_row_size(ik_act_type(m->type), m->cols) : 0;
    unsigned i, r, j;
    job_t J;
    for (j = 0; j < 2; ++j) {
        for (i = 0; i < m->cols; ++i) x[j][i] = gauss();
        act_set(&a[j], x[j], m->cols); act_prepare(&a[j], GT_TQ2_0, m->cols);
        if (m->type) ik_quant(m->type, x[j], ika + j * ikrb, m->cols);
    }
    for (r = 0; r < rows; ++r) {
        double s = 0, sw = 0;
        if (m->type == 0) c50_bal_dequant(m->data + ((size_t)r0 + r) * m->rb, m->flat + ((size_t)r0 + r) * m->flrb, w, m->cols);
        else ik_deq(m->type, m->data + ((size_t)r0 + r) * m->rb, w, m->cols);
        for (i = 0; i < m->cols; ++i) s += (double)w[i] * x[0][i];
        ref[r] = s;
        if (m->type == 0) c50_bal_dequant(m->data + ((size_t)r0 + r + rows) * m->rb, m->flat + ((size_t)r0 + r + rows) * m->flrb, w, m->cols);
        else ik_deq(m->type, m->data + ((size_t)r0 + r + rows) * m->rb, w, m->cols);
        for (i = 0; i < m->cols; ++i) sw += (double)w[i] * x[0][i];
        refw[r] = sw;
    }
    for (j = 1; j <= 2; ++j) {
        seg_t *s = &J.s[0];
        J.n = 1;
        s->m = m; s->r0 = r0; s->rows = rows; s->ny = j; s->act[0] = &a[0]; s->act[1] = &a[1]; s->ika = ika; s->ikrb = ikrb;
        s->out = j == 1 ? one : out[0]; s->ostride = 4096;
        run_job(&J);
    }
    *err = rel(one, ref, rows);
    *wrong = rel(one, refw, rows);
    {
        double d = 0, n = 0;
        for (r = 0; r < rows; ++r) { d += (out[0][r] - one[r]) * (out[0][r] - one[r]); n += (double)one[r] * one[r]; }
        *cols2 = sqrt(d / n);
    }
    _aligned_free(ika);
}

/* ----------------------------------------------------------------- attention -- */
static uint8_t *Kc, *Vc;
static float Q2[2][NH * HD], AO[2][NH * HD];
typedef struct { const float *q; const uint8_t *k, *v; unsigned nk; float *out; } att2_job;
static uint16_t *g_mask2;
static void att2_worker(int tid, void *p) {   /* one call with two query rows: rows pos - 1 and pos */
    const att2_job *j = p;
    const long row = (long)NKV * KVROW;
    if (!iqk_flash_attn_noalibi(0, 1, 0.0f, 1, NH, (long)NH * HD * 4, (long)HD * 4, 1, NKV, row * j->nk, (long)KVROW,
                                1, NKV, row * j->nk, (long)KVROW, 2, NH, (long)HD * 4, 8, 8, HD, HD, 2, (int)j->nk,
                                NH * HD * 4, (int)row, (int)row, (int)(j->nk * 2), j->q, j->k, j->v, g_mask2, NULL,
                                1.0f / sqrtf((float)HD), 0.0f, j->out, g_ik_work, ik_barrier, NULL, tid, g_nt, 0, NULL))
        InterlockedIncrement(&g_ik_fail);
}
static void attention(unsigned l, unsigned ctx, unsigned nq, int one) {
    const uint8_t *k = Kc + (size_t)l * MAXCTX * NKV * KVROW, *v = Vc + (size_t)l * MAXCTX * NKV * KVROW;
    if (nq == 1) { ik_attention(Q2[0], k, v, ctx - 1, AO[0]); return; }
    if (!one) { ik_attention(Q2[0], k, v, ctx - 2, AO[0]); ik_attention(Q2[1], k, v, ctx - 1, AO[1]); return; }
    {
        att2_job j;
        unsigned nk = (ctx + 31) / 32 * 32, i;
        for (i = 0; i < nk; ++i) { g_mask2[i] = i <= ctx - 2 ? 0 : 0xFC00; g_mask2[nk + i] = i <= ctx - 1 ? 0 : 0xFC00; }
        j.q = Q2[0]; j.k = k; j.v = v; j.nk = nk; j.out = AO[0];
        run(att2_worker, &j);
        if (g_ik_fail) { fprintf(stderr, "iqk_flash_attn_noalibi refused the call\n"); exit(3); }
    }
}

/* ------------------------------------------------------------------ organs -- */
static mat_t OQKV[NL], OO[NL], OSG[NL], OSU[NL], OSD[NL], DG, DU, DD, HEAD;
static float OB[2][FFD], *HO;
static uint8_t *OA;
static void ik_mv(const mat_t *m, const float *x0, unsigned ny, float *out, unsigned ostride, const mat_t *m2, float *out2) {
    const size_t rb = ggml_row_size(ik_act_type(m->type), m->cols);
    unsigned j;
    job_t J;
    for (j = 0; j < ny; ++j) ik_quant(m->type, x0 + (size_t)j * FFD, OA + j * rb, m->cols);
    J.n = 1;
    J.s[0].m = m; J.s[0].r0 = 0; J.s[0].rows = m->rows; J.s[0].ny = ny; J.s[0].ika = OA; J.s[0].ikrb = rb; J.s[0].out = out; J.s[0].ostride = ostride;
    if (m2) { J.n = 2; J.s[1] = J.s[0]; J.s[1].m = m2; J.s[1].out = out2; }
    run_job(&J);
}
static float OX[2][FFD], OOUT[2][QKVR > FFD ? QKVR : FFD], OOUT2[2][FFD];
/* layer l: the attention projections (every layer), then the dense FFN (layer 0) or the shared expert (layers 1-31) */
static void organ_layer(unsigned l, unsigned ny) {
    unsigned j;
    ik_mv(&OQKV[l], OX[0], ny, OOUT[0], FFD, NULL, NULL);
    ik_mv(&OO[l], OX[0], ny, OOUT[0], FFD, NULL, NULL);
    if (l == 0) {
        ik_mv(&DG, OX[0], ny, OOUT[0], FFD, &DU, OOUT2[0]);
        for (j = 0; j < ny; ++j) { unsigned i; for (i = 0; i < FFD; ++i) OB[j][i] = OOUT[j][i] * OOUT2[j][i]; }
        ik_mv(&DD, OB[0], ny, OOUT[0], FFD, NULL, NULL);
        return;
    }
    ik_mv(&OSG[l], OX[0], ny, OOUT[0], FFD, &OSU[l], OOUT2[0]);
    for (j = 0; j < ny; ++j) { unsigned i; for (i = 0; i < FFE; ++i) OB[j][i] = OOUT[j][i] * OOUT2[j][i]; }
    ik_mv(&OSD[l], OB[0], ny, OOUT[0], FFD, NULL, NULL);
}

/* -------------------------------------------------------------------- main -- */
int main(int argc, char **argv) {
    const char *arm = "E1", *trace = NULL, *a2 = "two";
    unsigned steps = 64, ctx = 2048, share = 0, ny = 1, nq = 1, i, l, t, k, st, chk = 0, npairs = 0;
    int a, slots = 0, two = 0;
    int16_t *tr = NULL;
    unsigned (*SEL)[NMOE][2][4];
    double *tm, sum = 0;
    for (a = 1; a < argc; ++a) {
        if (!strcmp(argv[a], "--arm")) arm = argv[++a];
        else if (!strcmp(argv[a], "--steps")) steps = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--ctx")) ctx = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--share")) share = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--ny")) ny = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--nq")) nq = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--a2")) a2 = argv[++a];
        else if (!strcmp(argv[a], "--trace")) trace = argv[++a];
        else if (!strcmp(argv[a], "--threads")) g_nt = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--check")) chk = 1;
        else if (!strcmp(argv[a], "--nexp")) NEXP = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "--read")) g_read = 1;
        else if (!strcmp(argv[a], "--voc")) VOC = (unsigned)atoi(argv[++a]);
        else { fprintf(stderr, "unknown argument %s\n", argv[a]); return 2; }
    }
    if (NEXP != 64 && NEXP != 256) { fprintf(stderr, "--nexp 64|256\n"); return 2; }
    if (share != 0 && share != 2 && share != 4) { fprintf(stderr, "--share 0|2|4\n"); return 2; }
    if (ny < 1 || ny > 2 || nq < 1 || nq > 2) { fprintf(stderr, "--ny and --nq are 1 or 2\n"); return 2; }
    g_attik = 1; g_kvq8 = 1;
    ik_init();
    start_pool();
    SEL = malloc(sizeof(*SEL) * (steps + 8));
    if (arm[0] == 'E') {
        g_bn = !strcmp(arm, "E1_bn");
        slots = !strcmp(arm, "E1s") || arm[1] == '2';
        two = arm[1] == '2';
        if (trace) {
            FILE *f = fopen(trace, "rb");
            long n;
            if (!f) { fprintf(stderr, "cannot open the trace\n"); return 2; }
            fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
            npairs = (unsigned)(n / (NMOE * 2 * 4 * 2));
            tr = malloc(n);
            if (fread(tr, 1, n, f) != (size_t)n || !npairs) { fprintf(stderr, "short trace\n"); return 2; }
            fclose(f);
        } else if (!strcmp(arm, "E2_tr")) { fprintf(stderr, "E2_tr needs --trace\n"); return 2; }
        for (l = 0; l < NMOE; ++l) {
            Eg[l] = make(g_bn ? T_IQ2_BN : 0, FFE, D, NEXP);
            Eu[l] = make(g_bn ? T_IQ2_BN : 0, FFE, D, NEXP);
            Ed[l] = make(g_bn ? T_IQ2_BN : 0, D, FFE, NEXP);
            if (slots) { Sg[l] = make(T_IQ3_KS, FFE, D, NEXP); Su[l] = make(T_IQ3_KS, FFE, D, NEXP); Sd[l] = make(T_IQ3_KS, D, FFE, NEXP); }
        }
        IKXRB = ggml_row_size(g_bn ? T_Q8K64 : T_Q8K, D); IKDRB = ggml_row_size(g_bn ? T_Q8K64 : T_Q8K, FFE);
        IKX = _aligned_malloc(2 * IKXRB, 64);
        for (i = 0; i < 8; ++i) IKD[i] = _aligned_malloc(2 * IKDRB, 64);
        for (t = 0; t < 2; ++t) for (i = 0; i < D; ++i) X[t][i] = gauss();
        for (st = 0; st < steps + 8; ++st)
            for (l = 0; l < NMOE; ++l) {
                unsigned perm[MAXEXP], m = 0, map_from[8], map_to[8], nmap = 0;
                for (i = 0; i < NEXP; ++i) perm[i] = i;
                for (i = 0; i < 8; ++i) { unsigned r = i + (unsigned)(rnd64() % (NEXP - i)), x = perm[i]; perm[i] = perm[r]; perm[r] = x; }
                if (tr) {   /* the pair's ids, mapped to distinct experts: overlap kept */
                    const int16_t *p = tr + ((size_t)(st % npairs) * NMOE + l) * 8;
                    for (t = 0; t < 2; ++t)
                        for (k = 0; k < 4; ++k) {
                            unsigned id = (unsigned)p[t * 4 + k], q;
                            for (q = 0; q < nmap; ++q) if (map_from[q] == id) break;
                            if (q == nmap) { map_from[nmap] = id; map_to[nmap] = perm[nmap]; ++nmap; }
                            SEL[st][l][t][k] = map_to[q];
                        }
                } else {
                    for (k = 0; k < 4; ++k) SEL[st][l][0][k] = perm[m++];
                    for (k = 0; k < 4; ++k) SEL[st][l][1][k] = k < share ? SEL[st][l][0][k] : perm[m++];
                }
            }
    } else if (!strcmp(arm, "O")) {
        for (l = 0; l < NL; ++l) {
            OQKV[l] = make(T_IQ2_KS, QKVR, D, 1); OO[l] = make(T_IQ2_KS, D, D, 1);
            if (!l) continue;
            OSG[l] = make(T_IQ2_KS, FFE, D, 1); OSU[l] = make(T_IQ2_KS, FFE, D, 1); OSD[l] = make(T_IQ2_KS, D, FFE, 1);
        }
        DG = make(T_IQ2_KS, FFD, D, 1); DU = make(T_IQ2_KS, FFD, D, 1); DD = make(T_IQ2_KS, D, FFD, 1);
        OA = _aligned_malloc(2 * ggml_row_size(T_Q8K, FFD), 64);
        for (t = 0; t < 2; ++t) for (i = 0; i < FFD; ++i) { OX[t][i] = gauss(); OB[t][i] = gauss(); }
    } else if (!strcmp(arm, "H")) {
        HEAD = make(T_IQ2_BN, VOC, D, 1);
        HO = big(sizeof(float) * 2 * VOC);
        OA = _aligned_malloc(2 * ggml_row_size(T_Q8K64, FFD), 64);
        for (t = 0; t < 2; ++t) for (i = 0; i < FFD; ++i) OX[t][i] = gauss();
    } else if (!strcmp(arm, "A")) {
        size_t nb = (size_t)NL * MAXCTX * NKV * KVROW;
        float x[NKV * HD];
        unsigned p;
        Kc = big(nb); Vc = big(nb);
        g_mask2 = _aligned_malloc(4 * MAXCTX, 64);
        for (l = 0; l < NL; ++l)
            for (p = 0; p < ctx; ++p) {
                const size_t off = ((size_t)l * MAXCTX + p) * NKV * KVROW;
                for (i = 0; i < NKV * HD; ++i) x[i] = gauss();
                kv_q8_row(Kc + off, x);
                for (i = 0; i < NKV * HD; ++i) x[i] = gauss();
                kv_q8_row(Vc + off, x);
            }
        for (t = 0; t < 2; ++t) for (i = 0; i < NH * HD; ++i) Q2[t][i] = 0.5f * gauss();
    } else { fprintf(stderr, "unknown arm %s\n", arm); return 2; }

    printf("CONFIG {\"cell\": \"S3D\", \"arm\": \"%s\", \"share\": %u, \"trace\": ", arm, share);
    json_str(trace ? trace : "-");
    printf(", \"pairs\": %u, \"ny\": %u, \"nq\": %u, \"a2\": \"%s\", "
           "\"ctx\": %u, \"steps\": %u, \"moe_layers\": %u, \"experts_per_layer\": %u, \"read\": %d, \"voc\": %u, \"d\": %u, \"ffe\": %u, \"threads\": %d, \"cores\": \"%s\"}\n",
           npairs, ny, nq, a2, ctx, steps, NMOE, NEXP, g_read, VOC, D, FFE, g_nt, g_cores);
    fflush(stdout);
    if (chk) {
        double e, w, c2;
        printf("CHECK {\"arm\": \"%s\"", arm);
        if (arm[0] == 'E') {
            check_mat(&Eg[0], 0, FFE, &e, &w, &c2);
            printf(", \"experts\": {\"rel_err\": %.6f, \"rel_err_wrong\": %.4f, \"two_cols\": %.2e}", e, w, c2);
            check_mat(&Ed[0], 0, D, &e, &w, &c2);
            printf(", \"experts_down\": {\"rel_err\": %.6f, \"rel_err_wrong\": %.4f, \"two_cols\": %.2e}", e, w, c2);
            if (slots) {
                check_mat(&Sg[0], 0, FFE, &e, &w, &c2);
                printf(", \"slot\": {\"rel_err\": %.6f, \"rel_err_wrong\": %.4f, \"two_cols\": %.2e}", e, w, c2);
            }
        } else if (!strcmp(arm, "O")) {
            check_mat(&OQKV[1], 0, 1024, &e, &w, &c2);
            printf(", \"organs\": {\"rel_err\": %.6f, \"rel_err_wrong\": %.4f, \"two_cols\": %.2e}", e, w, c2);
        } else if (!strcmp(arm, "H")) {
            check_mat(&HEAD, 0, 4096, &e, &w, &c2);
            printf(", \"head\": {\"rel_err\": %.6f, \"rel_err_wrong\": %.4f, \"two_cols\": %.2e}", e, w, c2);
        } else {
            static float sep[2][NH * HD];
            double d = 0, n = 0;
            attention(0, ctx, 2, 0);
            memcpy(sep, AO, sizeof sep);
            attention(0, ctx, 2, 1);
            for (t = 0; t < 2; ++t) for (i = 0; i < NH * HD; ++i) { d += (AO[t][i] - sep[t][i]) * (AO[t][i] - sep[t][i]); n += (double)sep[t][i] * sep[t][i]; }
            printf(", \"att_one_vs_two\": %.2e, \"ik_fail\": %ld", sqrt(d / n), (long)g_ik_fail);
        }
        printf("}\n");
        fflush(stdout);
        ExitProcess(0);
    }
    tm = malloc(sizeof(double) * steps);
    for (st = 0; st < steps + 8; ++st) {
        const double t0 = now_s();
        if (arm[0] == 'E') for (l = 0; l < NMOE; ++l) expert_layer(l, two ? 2 : 1, (const unsigned (*)[4])SEL[st][l], slots);
        else if (arm[0] == 'O') for (l = 0; l < NL; ++l) organ_layer(l, ny);
        else if (arm[0] == 'H') ik_mv(&HEAD, OX[0], ny, HO, VOC, NULL, NULL);
        else for (l = 0; l < NL; ++l) attention(l, ctx, nq, !strcmp(a2, "one"));
        if (st >= 8) tm[st - 8] = now_s() - t0;
        if (st == 7) g_units = g_layers = g_bytes = 0;
    }
    for (i = 0; i < steps; ++i) sum += tm[i];
    qsort(tm, steps, sizeof(double), cmpd);
    printf("RESULT {\"cell\": \"S3D\", \"arm\": \"%s\", \"share\": %u, \"ny\": %u, \"nq\": %u, \"a2\": \"%s\", \"ctx\": %u, \"ms_median\": %.3f, "
           "\"ms_mean\": %.3f, \"ms_min\": %.3f, \"ms_max\": %.3f, \"units_per_layer\": %.3f, \"ik_fail\": %ld, \"nexp\": %u, \"read\": %d, "
           "\"bytes_per_step\": %.0f, \"gb_s\": %.3f}\n",
           arm, share, ny, nq, a2, ctx, 1e3 * tm[steps / 2], 1e3 * sum / steps, 1e3 * tm[0], 1e3 * tm[steps - 1], g_layers ? (double)g_units / g_layers : 0.0, (long)(g_ik_fail + g_ikfail),
           NEXP, g_read, (double)g_bytes / steps, (double)g_bytes / steps / tm[steps / 2] / 1e9);
    ExitProcess(0);
}
