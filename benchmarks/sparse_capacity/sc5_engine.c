// Sparse Capacity, phase 5 (D-M): the inference engine for the phase-4 models. Protocol:
// docs/research/SPARSE_CAPACITY/F5_ENGINE_PROTOCOL.md.
//
// One token at a time, the state carried (SSM scan and conv, the SWA ring). Shapes are read from the file (sc5_export.py,
// magic SC5M), not compiled in. The core is phase 2's rung-1 S0 (D256 N96 L8 SWA at layer 5, dt rank 16, x_proj at rank
// 26), in fp32. In every block, after the mixer, the bank of sc4_model.PKBank:
//   router: product keys, q = Wq x (dk), s1 = K1 q1 + b1, s2 = K2 q2 + b2, the top k of s1_i + s2_j over E = n1 n2
//           (exact: among the top k1 x top k2, merged with a heap), weights softmax(selected) * k; x not quantized;
//   experts: A1 (x per token over D: integers |q| <= 63, scale absmax / 63, round half to even), gate and up as integer
//           dot products with the ternary rows (2 bits per weight, 4 per byte), times the scales; gated dReLU times the
//           router weight; A2 (per expert over h); down with the per-(expert, output) scales; the k slots summed in
//           slot order.
// Determinism: every reduction runs in a fixed order on one thread; threads only split independent outputs (rows of a
// matvec, experts of a layer into per-slot buffers), so the logits do not depend on the thread count (--check-threads).
// No -ffast-math.
//
//   gcc -O3 -mavx2 -mfma -fopenmp sc5_engine.c -o sc5_engine.exe -lm
//   sc5_engine <model.sc5> --dump <ids.u16> <offset> <ntok> <seq> <out.f32> [--threads N]    logits of ntok tokens,
//                                                                     windows of seq with the state reset per window
//   sc5_engine <model.sc5> --bench <ids.u16> <offset> <ntok> [--threads N] [--reps R]        tok/s, decode one token at a time
//   sc5_engine <model.sc5> --plant a2                                                        (planted control: A2 skipped)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
static double now_s(void){ LARGE_INTEGER f,t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double)t.QuadPart/(double)f.QuadPart; }
static double rss_gb(void){ PROCESS_MEMORY_COUNTERS_EX c; c.cb=sizeof(c); GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&c,sizeof(c)); return c.WorkingSetSize/1e9; }
static double priv_gb(void){ PROCESS_MEMORY_COUNTERS_EX c; c.cb=sizeof(c); GetProcessMemoryInfo(GetCurrentProcess(),(PROCESS_MEMORY_COUNTERS*)&c,sizeof(c)); return c.PrivateUsage/1e9; }
#else
#include <time.h>
static double now_s(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }
static double rss_gb(void){ return 0; }
static double priv_gb(void){ return 0; }
#endif

static int g_omp = 0;
#ifdef _OPENMP
#define OMP_PFOR _Pragma("omp parallel for schedule(static) if(g_omp)")
#else
#define OMP_PFOR
#endif

typedef struct { int V,D,N,H,L,swa,dtr,xr,Dn,conv,win,E,n1,n2,dk,h,k; } Cfg;
typedef struct {
    float *norm,*in_proj,*conv_w,*conv_b,*xV,*xU,*dt_w,*dt_b,*A,*Dskip,*out_proj;   // SSM
    float *qkv,*o;                                                                    // SWA
    float *norm2,*rq,*K1,*K2,*b1,*b2;                                                 // router
    uint8_t *cg,*cu,*cd; float *sg,*su,*sd;                                           // bank: codes, scales
    float *hs,*cbuf; float *kr,*vr; int64_t cnt;                                         // state
} Layer;
static Cfg C; static Layer* LY; static float *emb,*normf,*head;
static int plant_a2 = 0, g_debug = 0;
static size_t bank_bytes = 0, core_bytes = 0;

static void* xmalloc(size_t n){ void* p=_mm_malloc(n?n:1,64); if(!p){ fprintf(stderr,"out of memory (%zu)\n",n); exit(1);} return p; }
static float* rdf(FILE* f,size_t n){ float* p=xmalloc(n*4); if(fread(p,4,n,f)!=n){ fprintf(stderr,"short read\n"); exit(1);} core_bytes+=n*4; return p; }
static uint8_t* rdb(FILE* f,size_t n){ uint8_t* p=xmalloc(n); if(fread(p,1,n,f)!=n){ fprintf(stderr,"short read\n"); exit(1);} bank_bytes+=n; return p; }
static float* rds(FILE* f,size_t n){ float* p=rdf(f,n); core_bytes-=n*4; bank_bytes+=n*4; return p; }

static void load(const char* path){
    FILE* f=fopen(path,"rb"); if(!f){ fprintf(stderr,"no model %s\n",path); exit(1);}
    int32_t hd[32]; if(fread(hd,4,32,f)!=32 || hd[0]!=0x4d354353 || hd[1]!=1){ fprintf(stderr,"bad header\n"); exit(1);}
    int* c=&C.V; for(int i=0;i<17;i++) c[i]=hd[2+i];
    if(C.D%32 || C.h!=8 || C.D!=256){ fprintf(stderr,"unsupported shape (D %d, h %d)\n",C.D,C.h); exit(1);}
    if((int64_t)C.n1*C.n2!=C.E || C.k>C.E || C.k<1){ fprintf(stderr,"bad router shape\n"); exit(1);}  // expert ids fit an int
    // every weight offset below is size_t (64 bit); ints hold only shapes and per-layer indices (< E h, < 2^31)
    emb=rdf(f,(size_t)C.V*C.D); LY=calloc(C.L,sizeof(Layer));
    for(int l=0;l<C.L;l++){ Layer* y=&LY[l]; int Dn=C.Dn;
        y->norm=rdf(f,C.D);
        if(l==C.swa){ y->qkv=rdf(f,(size_t)3*C.D*C.D); y->o=rdf(f,(size_t)C.D*C.D);
            y->kr=xmalloc((size_t)C.win*C.D*4); y->vr=xmalloc((size_t)C.win*C.D*4); }
        else { y->in_proj=rdf(f,(size_t)2*Dn*C.D); y->conv_w=rdf(f,(size_t)Dn*C.conv); y->conv_b=rdf(f,Dn);
            y->xV=rdf(f,(size_t)C.xr*Dn); y->xU=rdf(f,(size_t)(C.dtr+2*C.N)*C.xr); y->dt_w=rdf(f,(size_t)Dn*C.dtr); y->dt_b=rdf(f,Dn);
            y->A=rdf(f,(size_t)Dn*C.N); y->Dskip=rdf(f,Dn); y->out_proj=rdf(f,(size_t)C.D*Dn);
            y->hs=xmalloc((size_t)Dn*C.N*4); y->cbuf=xmalloc((size_t)Dn*C.conv*4); }
        y->norm2=rdf(f,C.D); y->rq=rdf(f,(size_t)C.dk*C.D); y->K1=rdf(f,(size_t)C.n1*(C.dk/2)); y->K2=rdf(f,(size_t)C.n2*(C.dk/2));
        y->b1=rdf(f,C.n1); y->b2=rdf(f,C.n2);
        size_t rows=(size_t)C.E*C.h;
        y->cg=rdb(f,rows*C.D/4); y->sg=rds(f,rows); y->cu=rdb(f,rows*C.D/4); y->su=rds(f,rows);
        y->cd=rdb(f,(size_t)C.E*C.D*C.h/4); y->sd=rds(f,(size_t)C.E*C.D);
    }
    normf=rdf(f,C.D); head=rdf(f,(size_t)C.V*C.D);
    char extra; if(fread(&extra,1,1,f)!=0){ fprintf(stderr,"trailing bytes in the model file\n"); exit(1);} fclose(f);
}

static void reset(void){
    for(int l=0;l<C.L;l++){ Layer* y=&LY[l];
        if(l==C.swa) y->cnt=0; else { memset(y->hs,0,(size_t)C.Dn*C.N*4); memset(y->cbuf,0,(size_t)C.Dn*C.conv*4); } }
}

// ------------------------------------------------------------------------------------------------ primitives
static inline float hsum8(__m256 v){ __m128 a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
    a=_mm_add_ps(a,_mm_movehl_ps(a,a)); a=_mm_add_ss(a,_mm_movehdup_ps(a)); return _mm_cvtss_f32(a); }
static inline float dotf(const float* w,const float* x,int n){            // fixed order: 4 lanes of 8, then a tree
    __m256 a0=_mm256_setzero_ps(),a1=a0,a2=a0,a3=a0; int i=0;
    for(;i+32<=n;i+=32){ a0=_mm256_fmadd_ps(_mm256_loadu_ps(w+i),_mm256_loadu_ps(x+i),a0); a1=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+8),_mm256_loadu_ps(x+i+8),a1);
        a2=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+16),_mm256_loadu_ps(x+i+16),a2); a3=_mm256_fmadd_ps(_mm256_loadu_ps(w+i+24),_mm256_loadu_ps(x+i+24),a3); }
    float s=hsum8(_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3)));
    for(;i<n;i++) s+=w[i]*x[i];
    return s;
}
static void matvec(const float* W,const float* x,float* y,int out,int in){ OMP_PFOR for(int o=0;o<out;o++) y[o]=dotf(W+(size_t)o*in,x,in); }
static void matvec_s(const float* W,const float* x,float* y,int out,int in){ for(int o=0;o<out;o++) y[o]=dotf(W+(size_t)o*in,x,in); }
static void rmsnorm(const float* x,const float* w,float* y,int n){
    float ss=0; for(int i=0;i<n;i++) ss+=x[i]*x[i];
    float r=1.0f/sqrtf(ss/(float)n+1e-5f); for(int i=0;i<n;i++) y[i]=x[i]*r*w[i];
}
static inline float siluf(float x){ return x/(1.0f+expf(-x)); }
static inline float softplusf(float x){ return x>20.0f? x : log1pf(expf(x)); }

// A1/A2: q = clamp(round_half_even(v / s), -63, 63), s = max(absmax / 63, 1e-8)
static float act_q(const float* v,int n,int8_t* q){
    float m=0; for(int i=0;i<n;i++){ float a=fabsf(v[i]); if(a>m) m=a; }
    float s=m/63.0f; if(s<1e-8f) s=1e-8f;
    for(int i=0;i<n;i++){ float r=nearbyintf(v[i]/s); if(r>63) r=63; if(r<-63) r=-63; q[i]=(int8_t)r; }
    return s;
}

// x in "planes": plane p holds x[4b + p] (b = 0..D/4-1), so that byte b of a packed row (4 trits, little end first)
// lines up with lane b of every plane. Integer dot of one packed ternary row (D trits) with the planes: exact.
static void to_planes(const int8_t* q,int8_t* pl,int D){ int nb=D/4; for(int b=0;b<nb;b++) for(int p=0;p<4;p++) pl[p*nb+b]=q[4*b+p]; }
static inline int32_t tdot(const uint8_t* row,const int8_t* pl,int D){
    int nb=D/4; const __m256i three=_mm256_set1_epi8(3), one=_mm256_set1_epi8(1), ones16=_mm256_set1_epi16(1);
    __m256i acc=_mm256_setzero_si256();
    for(int b=0;b<nb;b+=32){
        __m256i c=_mm256_loadu_si256((const __m256i*)(row+b));
        for(int p=0;p<4;p++){
            __m256i t=_mm256_and_si256(_mm256_srli_epi16(c,2*p),three);         // 0,1,2 (the shift crosses bytes, the mask fixes it)
            __m256i w=_mm256_sub_epi8(t,one);                                   // -1,0,1
            __m256i xv=_mm256_loadu_si256((const __m256i*)(pl+p*nb+b));
            __m256i pr=_mm256_sign_epi8(xv,w);                                  // x * w
            acc=_mm256_add_epi32(acc,_mm256_madd_epi16(_mm256_maddubs_epi16(one,pr),ones16));
        }
    }
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(acc),_mm256_extracti128_si256(acc,1));
    s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0x4e)); s=_mm_add_epi32(s,_mm_shuffle_epi32(s,0xb1));
    return _mm_cvtsi128_si32(s);
}

// ------------------------------------------------------------------------------------------------ router
typedef struct { float v; int i,j; } Cand;
static int cmp_desc(const void* a,const void* b){ const float* x=a; const float* y=b;       // (value, index) pairs
    if(x[0]>y[0]) return -1; if(x[0]<y[0]) return 1; return ((int*)a)[1]-((int*)b)[1]; }
static void topk_sorted(const float* s,int n,int k,float* v,int* idx){            // the k largest, descending (ties: lower index)
    float* buf=malloc((size_t)n*8); for(int i=0;i<n;i++){ buf[2*i]=s[i]; ((int*)buf)[2*i+1]=i; }
    qsort(buf,n,8,cmp_desc); for(int i=0;i<k;i++){ v[i]=buf[2*i]; idx[i]=((int*)buf)[2*i+1]; } free(buf);
}
static int cand_less(Cand a,Cand b){ return a.v<b.v || (a.v==b.v && (a.i>b.i || (a.i==b.i && a.j>b.j))); }
static void heap_push(Cand* h,int* n,Cand c){ int i=(*n)++; h[i]=c; while(i>0){ int p=(i-1)/2; if(!cand_less(h[p],h[i])) break; Cand t=h[p]; h[p]=h[i]; h[i]=t; i=p; } }
static Cand heap_pop(Cand* h,int* n){ Cand top=h[0]; h[0]=h[--(*n)]; int i=0;
    for(;;){ int l=2*i+1,r=l+1,m=i; if(l<*n && cand_less(h[m],h[l])) m=l; if(r<*n && cand_less(h[m],h[r])) m=r; if(m==i) break; Cand t=h[m]; h[m]=h[i]; h[i]=t; i=m; }
    return top; }
// top k of v1[i] + v2[j] over the sorted lists: pop the best, push (i, j+1), and (i+1, 0) when j == 0 (no duplicates)
static void topk_pairs(const float* v1,const int* i1,int k1,const float* v2,const int* i2,int k2,int k,int* eid,float* sel){
    Cand* h=malloc(sizeof(Cand)*(size_t)(2*k+2)); int n=0;
    Cand c0={v1[0]+v2[0],0,0}; heap_push(h,&n,c0);
    for(int t=0;t<k;t++){ Cand c=heap_pop(h,&n); eid[t]=i1[c.i]*C.n2+i2[c.j]; sel[t]=c.v;
        if(c.j+1<k2){ Cand d={v1[c.i]+v2[c.j+1],c.i,c.j+1}; heap_push(h,&n,d); }
        if(c.j==0 && c.i+1<k1){ Cand d={v1[c.i+1]+v2[0],c.i+1,0}; heap_push(h,&n,d); } }
    free(h);
}

// ------------------------------------------------------------------------------------------------ the bank
static float *pairbuf; static int8_t *qx_pl; static int *eid; static float *sel,*topw,*q,*s1,*s2,*v1,*v2; static int *i1,*i2;
static void bank(Layer* y,const float* xn,float* out){
    int D=C.D,h=C.h,k=C.k,hd=C.dk/2;
    matvec_s(y->rq,xn,q,C.dk,D);
    for(int i=0;i<C.n1;i++) s1[i]=dotf(y->K1+(size_t)i*hd,q,hd)+y->b1[i];
    for(int j=0;j<C.n2;j++) s2[j]=dotf(y->K2+(size_t)j*hd,q+hd,hd)+y->b2[j];
    int k1=k<C.n1?k:C.n1, k2=k<C.n2?k:C.n2;
    topk_sorted(s1,C.n1,k1,v1,i1); topk_sorted(s2,C.n2,k2,v2,i2);
    topk_pairs(v1,i1,k1,v2,i2,k2,k,eid,sel);
    float m=sel[0]; for(int t=1;t<k;t++) if(sel[t]>m) m=sel[t];
    float z=0; for(int t=0;t<k;t++){ topw[t]=expf(sel[t]-m); z+=topw[t]; }
    for(int t=0;t<k;t++) topw[t]=topw[t]/z*(float)k;
    int8_t qx[512]; float sx=act_q(xn,D,qx); to_planes(qx,qx_pl,D);
    OMP_PFOR for(int t=0;t<k;t++){
        int e=eid[t]; float hh[8]; int8_t qh[8];
        for(int j=0;j<h;j++){
            size_t r=(size_t)e*h+j;
            float g=(float)tdot(y->cg+r*(D/4),qx_pl,D)*sx*y->sg[r];
            float u=(float)tdot(y->cu+r*(D/4),qx_pl,D)*sx*y->su[r];
            hh[j]=(g>0?g:0)*(u>0?u:0)*topw[t];
        }
        float* pb=pairbuf+(size_t)t*D;
        const uint8_t* cd=y->cd+(size_t)e*D*(h/4); const float* sd=y->sd+(size_t)e*D;
        if(plant_a2){                                                          // planted control: A2 skipped
            for(int d=0;d<D;d++){ float acc=0; for(int j=0;j<h;j++){ int w=((cd[d*2+j/4]>>(2*(j%4)))&3)-1; acc+=hh[j]*(float)w*sd[d]; } pb[d]=acc; }
        } else {
            float sh=act_q(hh,h,qh);
            int16_t lut0[256],lut1[256];                                       // byte value -> sum of its 4 trits times qh
            for(int b=0;b<256;b++){ int a0=0,a1=0; for(int p=0;p<4;p++){ int w=((b>>(2*p))&3)-1; a0+=w*qh[p]; a1+=w*qh[4+p]; } lut0[b]=(int16_t)a0; lut1[b]=(int16_t)a1; }
            for(int d=0;d<D;d++){ int s=lut0[cd[2*d]]+lut1[cd[2*d+1]]; pb[d]=(sh*sd[d])*(float)s; }
        }
    }
    for(int d=0;d<D;d++){ float acc=0; for(int t=0;t<k;t++) acc+=pairbuf[(size_t)t*D+d]; out[d]=acc; }
}

// ------------------------------------------------------------------------------------------------ one token
static float *x,*xn,*xz,*xx,*dbl,*r26,*dt,*yb,*tmp,*att;
static void forward_token(int tok,float* logits){
    int D=C.D,Dn=C.Dn,N=C.N;
    memcpy(x,emb+(size_t)tok*D,D*4);
    for(int l=0;l<C.L;l++){ Layer* y=&LY[l];
        rmsnorm(x,y->norm,xn,D);
        if(l==C.swa){
            matvec(y->qkv,xn,xz,3*D,D);
            int slot=(int)(y->cnt%C.win); memcpy(y->kr+(size_t)slot*D,xz+D,D*4); memcpy(y->vr+(size_t)slot*D,xz+2*D,D*4); y->cnt++;
            int n=y->cnt<C.win?(int)y->cnt:C.win; int hdim=D/C.H; float scl=sqrtf((float)hdim);
            for(int hh=0;hh<C.H;hh++){ const float* qh=xz+hh*hdim; float m=-INFINITY;
                for(int a=0;a<n;a++){ int64_t pos=y->cnt-n+a; int s=(int)(pos%C.win); att[a]=dotf(qh,y->kr+(size_t)s*D+hh*hdim,hdim)/scl; if(att[a]>m) m=att[a]; }
                float z=0; for(int a=0;a<n;a++){ att[a]=expf(att[a]-m); z+=att[a]; }
                for(int j=0;j<hdim;j++){ float acc=0; for(int a=0;a<n;a++){ int64_t pos=y->cnt-n+a; int s=(int)(pos%C.win); acc+=(att[a]/z)*y->vr[(size_t)s*D+hh*hdim+j]; } yb[hh*hdim+j]=acc; } }
            matvec(y->o,yb,tmp,D,D); for(int i=0;i<D;i++) x[i]+=tmp[i];
        } else {
            matvec(y->in_proj,xn,xz,2*Dn,D);
            for(int c=0;c<Dn;c++){ float* cb=y->cbuf+(size_t)c*C.conv;                 // causal depthwise conv over the last conv inputs
                memmove(cb,cb+1,(C.conv-1)*4); cb[C.conv-1]=xz[c];
                float a=y->conv_b[c]; for(int i=0;i<C.conv;i++) a+=y->conv_w[(size_t)c*C.conv+i]*cb[i]; xx[c]=siluf(a); }
            matvec_s(y->xV,xx,r26,C.xr,Dn); matvec_s(y->xU,r26,dbl,C.dtr+2*N,C.xr);
            for(int c=0;c<Dn;c++) dt[c]=softplusf(dotf(y->dt_w+(size_t)c*C.dtr,dbl,C.dtr)+y->dt_b[c]);
            const float* Bm=dbl+C.dtr; const float* Cm=dbl+C.dtr+N;
            OMP_PFOR for(int c=0;c<Dn;c++){ float* hs=y->hs+(size_t)c*N; const float* A=y->A+(size_t)c*N; float acc=0;
                for(int n=0;n<N;n++){ hs[n]=expf(dt[c]*A[n])*hs[n]+dt[c]*Bm[n]*xx[c]; acc+=hs[n]*Cm[n]; }
                yb[c]=(acc+xx[c]*y->Dskip[c])*siluf(xz[Dn+c]); }
            matvec(y->out_proj,yb,tmp,D,Dn); for(int i=0;i<D;i++) x[i]+=tmp[i];
        }
        if(g_debug) fprintf(stderr,"DBG mix l%d %.6f %.6f %.6f\n",l,x[0],x[1],x[2]);
        rmsnorm(x,y->norm2,xn,D); bank(y,xn,tmp); for(int i=0;i<D;i++) x[i]+=tmp[i];
        if(g_debug) fprintf(stderr,"DBG bank l%d %.6f %.6f %.6f\n",l,x[0],x[1],x[2]);
    }
    rmsnorm(x,normf,xn,D); matvec(head,xn,logits,C.V,D);
}

static void alloc_work(void){
    int D=C.D,Dn=C.Dn;
    x=xmalloc(D*4); xn=xmalloc(D*4); xz=xmalloc((size_t)(2*Dn>3*D?2*Dn:3*D)*4); xx=xmalloc(Dn*4); dbl=xmalloc((C.dtr+2*C.N)*4);
    r26=xmalloc(C.xr*4); dt=xmalloc(Dn*4); yb=xmalloc((Dn>D?Dn:D)*4); tmp=xmalloc((Dn>D?Dn:D)*4); att=xmalloc(C.win*4);
    pairbuf=xmalloc((size_t)C.k*D*4); qx_pl=xmalloc(D); eid=xmalloc(C.k*4); sel=xmalloc(C.k*4); topw=xmalloc(C.k*4);
    q=xmalloc(C.dk*4); s1=xmalloc(C.n1*4); s2=xmalloc(C.n2*4); v1=xmalloc(C.n1*4); v2=xmalloc(C.n2*4); i1=xmalloc(C.n1*4); i2=xmalloc(C.n2*4);
}

static uint16_t* load_ids(const char* path,int64_t off,int64_t n){
    FILE* f=fopen(path,"rb"); if(!f){ fprintf(stderr,"no ids %s\n",path); exit(1);}
    uint16_t* ids=malloc((size_t)n*2); if(off<0 || n<=0 || _fseeki64(f,off*2,SEEK_SET)!=0){ fprintf(stderr,"bad ids offset\n"); exit(1);}
    if((int64_t)fread(ids,2,(size_t)n,f)!=n){ fprintf(stderr,"short ids\n"); exit(1);} fclose(f); return ids;
}

int main(int argc,char** argv){
    if(argc<3){ fprintf(stderr,"usage: see the header\n"); return 1; }
    int threads=1,reps=5;
    for(int i=1;i<argc;i++){ if(!strcmp(argv[i],"--threads")&&i+1<argc) threads=atoi(argv[i+1]); if(!strcmp(argv[i],"--reps")&&i+1<argc) reps=atoi(argv[i+1]);
        if(!strcmp(argv[i],"--plant")&&i+1<argc&&!strcmp(argv[i+1],"a2")) plant_a2=1; }
#ifdef _OPENMP
    omp_set_num_threads(threads); g_omp=threads>1;
#endif
    g_debug = getenv("SC5_DEBUG") != NULL;
    double t0=now_s(); load(argv[1]); alloc_work(); reset();
    printf("CONFIG model=%s V=%d D=%d L=%d swa=%d E=%d n1=%d n2=%d k=%d h=%d threads=%d plant_a2=%d core_MB=%.1f bank_MB=%.1f load_s=%.2f rss_GB=%.3f private_GB=%.3f\n",
           argv[1],C.V,C.D,C.L,C.swa,C.E,C.n1,C.n2,C.k,C.h,threads,plant_a2,core_bytes/1e6,bank_bytes/1e6,now_s()-t0,rss_gb(),priv_gb());
    float* lg=xmalloc((size_t)C.V*4);
    if(!strcmp(argv[2],"--dump")){
        const char* idp=argv[3]; int64_t off=strtoll(argv[4],NULL,10), ntok=strtoll(argv[5],NULL,10), seq=strtoll(argv[6],NULL,10); const char* outp=argv[7];
        uint16_t* ids=load_ids(idp,off,ntok); FILE* fo=fopen(outp,"wb"); double t1=now_s();
        for(int64_t t=0;t<ntok;t++){ if(t%seq==0) reset(); forward_token(ids[t],lg); fwrite(lg,4,C.V,fo); }
        fclose(fo); printf("DUMP %lld tokens, %.1f tok/s, rss_GB=%.3f\n",(long long)ntok,ntok/(now_s()-t1),rss_gb()); return 0;
    }
    if(!strcmp(argv[2],"--bench")){
        const char* idp=argv[3]; int64_t off=strtoll(argv[4],NULL,10), ntok=strtoll(argv[5],NULL,10);
        uint16_t* ids=load_ids(idp,off,ntok); double best=0; double* r=malloc(sizeof(double)*reps); double chk=0;
        reset(); for(int64_t t=0;t<64&&t<ntok;t++) forward_token(ids[t],lg);                 // warm-up
        for(int rp=0;rp<reps;rp++){ reset(); double t1=now_s(); for(int64_t t=0;t<ntok;t++){ forward_token(ids[t],lg); } r[rp]=ntok/(now_s()-t1); if(r[rp]>best) best=r[rp]; chk+=lg[0]; }
        printf("BENCH tok/s:"); for(int rp=0;rp<reps;rp++) printf(" %.2f",r[rp]); printf("  (ntok %lld, threads %d, rss_GB %.3f, check %.6g)\n",(long long)ntok,threads,rss_gb(),chk);
        return 0;
    }
    fprintf(stderr,"unknown mode %s\n",argv[2]); return 1;
}
