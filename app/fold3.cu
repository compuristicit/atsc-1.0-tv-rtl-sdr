// fold3: per-field whitened (MMSE-DFE) model + beam (M-algorithm) decoder for a folded 3.2 MS/s 8VSB capture.
// One source, three builds: NVRTC (GPU, CuPy), gcc .so (tests on Linux), zig/mingw .dll (Windows CPU fallback).
// On the CPU a block's threads run phase by phase in loops (FOR_T ... END_T); state that must survive a phase lives
// in block-shared arrays (thread-local statics on the CPU, so several fields can run in parallel threads).
// Model kernels take a batch of fields (blockIdx.y on the GPU, the block argument on the CPU).
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define GPU 1
#define KERNEL extern "C" __global__
#define DEV __device__ static inline
#define SHARED __shared__
#define FOR_T(t) { int t = threadIdx.x; {
#define END_T } } __syncthreads();
#define FIELD_ID int fi = blockIdx.y;
#define BID_DECL int bid = blockIdx.x;
#define BIDARG
#define GRID_LOOP(i, N) for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < (N); i += (long long)gridDim.x * blockDim.x)
#define ATOMIC_ADD(p, v) atomicAdd((p), (v))
#ifdef PROF
__device__ unsigned long long prof_acc[64];
#define PROF_DECL long long prof_last = clock64();
#define PROF_MARK(i) { if (threadIdx.x == 0) { long long c_ = clock64(); atomicAdd(&prof_acc[i], (unsigned long long)(c_ - prof_last)); prof_last = c_; } }
#define PROF_ADD(i, v) { if (threadIdx.x == 0) atomicAdd(&prof_acc[i], (unsigned long long)(v)); }
#endif
typedef unsigned short f16;
DEV float H2F(f16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV f16 F2H(float f) { f16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
#include <math.h>
#include <string.h>
#include <stdio.h>
#if defined(_WIN32)
#define KERNEL extern "C" __declspec(dllexport)
#else
#define KERNEL extern "C"
#endif
#define DEV static inline
#define SHARED static __thread
#define FOR_T(t) { for (int t = 0; t < NTHR; t++) {
#define END_T } }
#define FIELD_ID int fi = bid;
#define BID_DECL
#define BIDARG , int bid
#define GRID_LOOP(i, N) for (long long i = 0; i < (N); i++)
#define ATOMIC_ADD(p, v) atomic_add_cpu((p), (v))
static inline int atomic_add_cpu(int *p, int v) { int o = *p; *p += v; return o; }
typedef _Float16 f16;
#define H2F(x) ((float)(x))
#define F2H(x) ((f16)(x))
#endif
typedef unsigned char u8; typedef signed char i8; typedef unsigned int u32; typedef long long i64;

#ifdef GPU
#define ALIGN16 __align__(16)
#else
#define ALIGN16 __attribute__((aligned(16)))
struct float4 { float x, y, z, w; };
#endif
#ifndef PROF_MARK
#define PROF_DECL
#define PROF_MARK(i)
#define PROF_ADD(i, v)
#endif
#define QS 128          // band storage width (taps 0..QS-1); the band of this channel is 80-110
#define TW 32           // samples in one symbol's footprint
#define HBW 32          // history words per path: 128 decisions, byte b of word w = decision 4w+b steps back
#define NCK 6           // beam checkpoints kept (one per segment)
#define NTG 256         // threads per block: global-memory beam kernel
#define NTC 128         // threads per block: Cholesky kernel
#define SEGN 828
#define ES 21.0f
#define LAMBDA 6.0f     // cost of a trellis-state reset branch (recovery B)
#ifndef RW_THR
#define RW_THR 1.8f     // segment mean cost that triggers a rewind
#endif
#ifndef BOOST1
#define BOOST1 1024     // paths for a first-level rewind
#ifndef RB0_M
#define RB0_M 256        // level 0, the cheap first retry: paths (0 = no level 0), segments back, boosted segments after
#define RB0_BACK 2
#define RB0_FWD 1
#endif
#endif
#define KSCALE 64.0f    // fast beam: candidate cost quantized to 1/64 (16 bits)

struct FieldPar { double syn, rf; float th0, th1, w2, tau0, tmin, tmax; int NS, nct; };   // 48 bytes (fold3.py mirrors it)

DEV float cval_re(const float *cre, int nct, float tau0, float tmin, float tmax, float u, const float *cim, float *im) {
    if (u < tmin || u > tmax) { *im = 0.f; return 0.f; }
    float x = (u - tau0) * 64.0f; int i = (int)floorf(x); float f = x - (float)i;
    if (i < 0 || i >= nct - 1) { *im = 0.f; return 0.f; }
    *im = (1.f - f) * cim[i] + f * cim[i + 1];
    return (1.f - f) * cre[i] + f * cre[i + 1];
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Known symbols + pilot removed and phase ramp applied: y[m] <- y[m] e^{-j th(m)} - sum_k kv[k] c(u_m - k)
//    kv covers symbols k = -KOFF .. NKV-KOFF-1 (pilot 1.25 everywhere + the known value where a symbol is known)
//    Batched: field fi uses yr/yi/orr/oi + fi*NSMAX, kv + fi*NKV, ctab + fi*NCT, par[fi].
#define NTHR 256
KERNEL void k_prep(const float *yr, const float *yi, float *orr, float *oi, int NSMAX, const FieldPar *par,
                   const float *kv, int NKV, int KOFF, const float *cre, const float *cim, int NCT BIDARG) {
    FIELD_ID
    FieldPar P = par[fi]; yr += (i64)fi * NSMAX; yi += (i64)fi * NSMAX; orr += (i64)fi * NSMAX; oi += (i64)fi * NSMAX;
    kv += (i64)fi * NKV; cre += (i64)fi * NCT; cim += (i64)fi * NCT;
    GRID_LOOP(m, P.NS) {
        double um = ((double)m - P.syn) * P.rf;
        int k0 = (int)ceil(um - P.tmax), k1 = (int)floor(um - P.tmin);
        float sr = 0.f, si = 0.f;
        for (int k = k0; k <= k1; k++) {
            int ix = k + KOFF; if (ix < 0 || ix >= NKV) continue;
            float im_, re_ = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, (float)(um - k), cim, &im_);
            sr += kv[ix] * re_; si += kv[ix] * im_;
        }
        double fr = ((double)m - P.syn) * P.rf / 260416.0; if (fr < 0) fr = 0; if (fr > 1) fr = 1;
        float th = P.th0 + (P.th1 - P.th0) * (float)fr, c = cosf(th), s = sinf(th);
        float a = yr[m], b = yi[m];
        orr[m] = a * c + b * s - sr; oi[m] = b * c - a * s - si;
    }
}

// 2. Matched filter. Step i (symbol ks[i]) touches samples m0[i] .. m0[i]+TW-1 with footprint c(u_i + t rf), where
//    u_i = (m0[i] - syn) rf - ks[i] is the symbol's phase against the sample clock (in [tmin, tmin + rf)).
KERNEL void k_foot(const float *yr, const float *yi, int NSMAX, const FieldPar *par, const int *ks, int n,
                   const float *cre, const float *cim, int NCT, float *uu, int *m0, float *z BIDARG) {
    FIELD_ID
    FieldPar P = par[fi]; yr += (i64)fi * NSMAX; yi += (i64)fi * NSMAX; cre += (i64)fi * NCT; cim += (i64)fi * NCT;
    uu += (i64)fi * n; m0 += (i64)fi * n; z += (i64)fi * n;
    float rf = (float)P.rf;
    GRID_LOOP(i, n) {
        int k = ks[i]; int mm = (int)ceil(P.syn + ((double)k + P.tmin) / P.rf); m0[i] = mm;
        float u = (float)(((double)mm - P.syn) * P.rf - k); uu[i] = u; float acc = 0.f;
        for (int t = 0; t < TW; t++) {
            int m = mm + t; float im_, re_ = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, u + (float)t * rf, cim, &im_);
            if (m >= 0 && m < P.NS) acc += re_ * yr[m] + im_ * yi[m];
        }
        z[i] = P.w2 * acc;
    }
}

// 3. Precision band. Q[i][d] = w2 Re sum_t conj(c(u_i + t rf)) c(u_i + t rf - dk) (+1/Es on the diagonal), dk = ks[i+d] - ks[i]:
//    a function of the phase u_i and the symbol distance only. Tabulated per field on NPH+1 phases (k_gtab), then each band
//    entry is a linear interpolation (k_qtab): no footprint arrays, no per-entry sums.
#ifndef NPH
#define NPH 8192
#endif
#define NDK (QS + 32)
#ifdef GPU
KERNEL void k_gtab(const FieldPar *par, const float *cre, const float *cim, int NCT, float *G) {
    int fi = blockIdx.y, ph = blockIdx.x; FieldPar P = par[fi]; cre += (i64)fi * NCT; cim += (i64)fi * NCT;
    G += ((i64)fi * (NPH + 2) + ph) * NDK;
    float rf = (float)P.rf, u = P.tmin + (float)ph * rf / NPH;
    __shared__ float ar[TW], ai[TW];
    if (threadIdx.x < TW) { float im_; ar[threadIdx.x] = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, u + (float)threadIdx.x * rf, cim, &im_); ai[threadIdx.x] = im_; }
    __syncthreads();
    for (int dk = threadIdx.x; dk < NDK; dk += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < TW; t++) { float im_, re_ = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, u + (float)t * rf - (float)dk, cim, &im_); acc += ar[t] * re_ + ai[t] * im_; }
        G[dk] = acc;
    }
}
#else
KERNEL void k_gtab(const FieldPar *par, const float *cre, const float *cim, int NCT, float *G BIDARG) {
    FIELD_ID
    FieldPar P = par[fi]; cre += (i64)fi * NCT; cim += (i64)fi * NCT; G += (i64)fi * (NPH + 2) * NDK;
    float rf = (float)P.rf; float ar[TW], ai[TW];
    for (int ph = 0; ph < NPH + 2; ph++) {
        float u = P.tmin + (float)ph * rf / NPH;
        for (int t = 0; t < TW; t++) { float im_; ar[t] = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, u + (float)t * rf, cim, &im_); ai[t] = im_; }
        for (int dk = 0; dk < NDK; dk++) {
            float acc = 0.f;
            for (int t = 0; t < TW; t++) { float im_, re_ = cval_re(cre, P.nct, P.tau0, P.tmin, P.tmax, u + (float)t * rf - (float)dk, cim, &im_); acc += ar[t] * re_ + ai[t] * im_; }
            G[ph * NDK + dk] = acc;
        }
    }
}
#endif
KERNEL void k_qtab(const float *uu, const int *ks, int n, const FieldPar *par, const float *G, float *Q BIDARG) {
    FIELD_ID
    FieldPar P = par[fi]; uu += (i64)fi * n; G += (i64)fi * (NPH + 2) * NDK; Q += (i64)fi * n * QS;
    float rf = (float)P.rf, w2 = P.w2;
    GRID_LOOP(e, (i64)n * QS) {
        int i = (int)(e / QS), d = (int)(e % QS); float v = 0.f;
        if (i + d < n) {
            int dk = ks[i + d] - ks[i];
            if (dk < NDK) {
                float x = (uu[i] - P.tmin) * (float)NPH / rf; int ix = (int)floorf(x);
                if (ix < 0) ix = 0; if (ix > NPH) ix = NPH; float f = x - (float)ix;
                v = w2 * ((1.f - f) * G[ix * NDK + dk] + f * G[(ix + 1) * NDK + dk]);
            }
        }
        Q[e] = v + (d == 0 ? 1.0f / ES : 0.f);
    }
}
#undef NTHR

// 4. Reversed banded Cholesky in chunks (Lam = M^T D^-1 M, M unit lower), then the anti-causal back-substitution
//    g = M^-T z. One block per chunk: body [s, s+B), lookahead W at the far end (rows depend only on later steps).
//    Outputs for the body: T[i][d] = M[i][i-d] (d = 1..bw, fp16), Dk[i], f[i] = Dk[i] * g[i].
//    Thread t keeps column slot t of the rolling window in registers (column r lives in slot r % NB): each column step
//    is one broadcast and one register update, no memory round trips. Grid: nfield * nch blocks of NTC threads.
#define NTHR NTC
template <int NBM> DEV void chol_body(const float *Q, const float *z, int n, int B, int W, f16 *T, float *Dk, float *f,
                                      int nch, const int *bwf, const int *slot, int bid) {
    int fi = bid / nch, c = bid % nch; int bw = bwf[fi]; int fo = slot[fi];     // outputs go straight to the field's slot
    Q += (i64)fi * n * QS; z += (i64)fi * n; T += (i64)fo * n * QS; Dk += (i64)fo * n; f += (i64)fo * n;
    const int NB = bw + 1;
    int s = c * B; if (s >= n) return;
    int e = s + B; if (e > n) e = n; int Lend = e + W; if (Lend > n) Lend = n; int lo = s - bw; if (lo < 0) lo = 0;
    int R = Lend - s, RL = Lend - lo;
    SHARED ALIGN16 float colr[QS];
    SHARED float acc[QS]; SHARED float qn[2][QS]; SHARED float zs[2]; SHARED float g_, ip_;
#ifdef GPU
    float col[NBM];
#define COL(d) col[d]
#else
    SHARED float colreg[NTC][QS];
#define COL(d) colreg[t][d]
#endif
    FOR_T(t) {
        if (t < NB) {                                   // slot t <- column t
#ifdef GPU
#pragma unroll
#endif
            for (int d = 0; d < NBM; d++) {
                float v = 0.f;
                if (d < NB && t < RL) { int i = Lend - 1 - t, j = i - d; if (j >= lo) v = Q[(i64)j * QS + d]; }
                COL(d) = v;
            }
        }
        if (t < QS) {                                   // staged raw column NB (the first reload); running sums
            float v = 0.f; int rn = NB;
            if (t < NB && rn < RL) { int i = Lend - 1 - rn, j = i - t; if (j >= lo) v = Q[(i64)j * QS + t]; }
            qn[0][t] = v; acc[t] = 0.f;
        }
        if (t == 0) zs[0] = z[Lend - 1];
    } END_T
#ifdef GPU
    float qreg = 0.f, zreg = 0.f;                       // fetched a row before they are staged
    {
        int t = threadIdx.x, rn = NB + 1;
        if (t < NB && rn < RL) { int i = Lend - 1 - rn, j = i - t; if (j >= lo) qreg = Q[(i64)j * QS + t]; }
        if (t == 0 && R > 1) zreg = z[Lend - 2];
    }
#endif
    PROF_DECL
    for (int r = 0; r < R; r++) {
        int o = r % NB, b = r & 1;
        FOR_T(t) if (t == o) {                          // the owner publishes column r and solves row r
            float p0 = COL(0); if (p0 < 1e-20f) p0 = 1e-20f; float ip = 1.0f / p0; int i = Lend - 1 - r;
#ifdef GPU
#pragma unroll
            for (int d = 0; d < NBM; d += 4) ((float4 *)colr)[d / 4] = make_float4(col[d], col[d + 1], col[d + 2], col[d + 3]);
#else
            for (int d = 0; d < NBM; d++) colr[d] = COL(d);
#endif
            float g = zs[b] - acc[r % QS]; acc[r % QS] = 0.f; g_ = g; ip_ = ip;
            if (i < e) { f[i] = g * ip; Dk[i] = ip; }
        } END_T
        PROF_MARK(0)
        FOR_T(t) {
            int i = Lend - 1 - r; float ip = ip_;
            if (t < QS) {
                float v = colr[t];
                if (i < e) T[(i64)i * QS + t] = F2H((t >= 1 && t < NB) ? v * ip : 0.f);
                if (t >= 1 && t < NB) acc[(r + t) % QS] += v * ip * g_;     // push row r into the rows it reaches
#ifdef GPU
                qn[b ^ 1][t] = qreg;                    // stage column r+1+NB (fetched last row), fetch column r+2+NB
                float w = 0.f; int rn = r + 2 + NB;
                if (t < NB && rn < RL) { int ii = Lend - 1 - rn, j = ii - t; if (j >= lo) w = Q[(i64)j * QS + t]; }
                qreg = w;
                if (t == 0) { zs[b ^ 1] = zreg; zreg = (r + 2 < R) ? z[Lend - 3 - r] : 0.f; }
#else
                float w = 0.f; int rn = r + 1 + NB;
                if (t < NB && rn < RL) { int ii = Lend - 1 - rn, j = ii - t; if (j >= lo) w = Q[(i64)j * QS + t]; }
                qn[b ^ 1][t] = w;
                if (t == 0) zs[b ^ 1] = (r + 1 < R) ? z[Lend - 2 - r] : 0.f;
#endif
            }
            if (t < NB) {
                if (t != o) {                           // update the column in this slot: column r + cc
                    int cc = t - o; if (cc < 0) cc += NB;
                    if (r + cc < RL) {
                        float a = colr[cc] / colr[0];
#ifdef GPU
#pragma unroll
#endif
                        for (int d2 = 0; d2 < NBM; d2++) if (d2 + cc < NB) COL(d2) -= colr[d2 + cc] * a;
                    }
                } else {                                // the owner takes column r + NB from the staging buffer
#ifdef GPU
#pragma unroll
#endif
                    for (int d = 0; d < NBM; d++) COL(d) = qn[b][d];
                }
            }
        } END_T
        PROF_MARK(1) PROF_ADD(2, 1)
    }
#undef COL
}
#ifdef GPU
#define KLB(minb) __launch_bounds__(NTC, minb)
#else
#define KLB(minb)
#endif
#define KCHOL(NAME, NBM, MINB) \
KERNEL void KLB(MINB) NAME(const float *Q, const float *z, int n, int B, int W, float *work, f16 *T, float *Dk, float *f, \
                 int nch, const int *bwf BIDARG) { BID_DECL chol_body<NBM>(Q, z, n, B, W, T, Dk, f, nch, bwf, (const int *)work, bid); }
KCHOL(k_chol, 128, 1)
KCHOL(k_chol112, 112, 1)
KCHOL(k_chol104, 104, 1)
KCHOL(k_chol96, 96, 4)
#undef NTHR

// ---------------------------------------------------------------------------------------------------------------------
// 5. Beam decoder. Paths carry cost, 12 trellis state sets (8-bit masks; 0xFF = unknown) and their last 128 decided
//    levels (HBW words, byte b of word w = decision 4w+b steps back). Each step: candidates from the masks (dfa tables),
//    top-M, apply. Acquisition: 4096 paths for 600 steps, 1024 up to 2000, then Mt. Lock monitor per segment (mean
//    cost per step, about 1 when right). Recovery: rewind 4 segments with 1024 paths, then 4096, then 4096 with
//    trellis-reset branches (a path may leave its trellis states at cost LAMBDA), last resort a restart with unknown
//    states. Output: the oldest kept decision of the best path (lag 127), level index 0..7.
//    Two kernels share the state in global memory: k_beamG (any beam size, state in global memory) and k_beamS<MS>
//    (beam <= MS paths entirely in shared memory: the tracking phase). The host alternates them per field (ctl[13]).
//    ctl[] per field: 0 k, 1 P, 2 cur, 3 acq_start, 4 boost_until, 5 boostM, 6 nrec, 7 last_fail_seg, 8 fail_level,
//    9 done, 10 restarts, 11 rewinds, 12 reset_until, 13 needs global kernel, 14 pending restore slot+1.
#define MMAX 4096
#define FID_REV (1 << 30)   // bit 30 of a field id: decode this field backward. es / nbr / blv / bmk then hold the forward
                            // tables followed by the backward ones, so both kinds run in the same launch.
struct BeamBuf {                         // per field, in global memory (size mirrored in fold3.py)
    float cost[2][MMAX]; u32 hist[2][HBW][MMAX]; u8 mask[2][MMAX][12];   // history word-major (coalesced)
    float ckc[NCK][MMAX]; u32 ckh[NCK][HBW][MMAX]; u8 ckm[NCK][MMAX][12]; int ckinfo[NCK][4];
    float key[8 * MMAX]; int sel[MMAX]; float seginc;
};

DEV int req_M(const int *C, int k, int Mt) {
    int a = k - C[3]; int M = Mt;
    if (a < 600) M = 4096; else if (a < 2000) M = 1024;
    if (k < C[4] && C[5] > M) M = C[5];
    return M;
}

// After step k (thread 0): segment bookkeeping and the recovery decision. 0 go on, 1 restore checkpoint *slot, 2 restart.
#ifdef GPU
__device__ float g_tthr = 1e30f;                              // fast search
__device__ float g_tthr_w = 1e30f;                            // wide search (acquisition, recoveries)                              // keep only paths within this cost of the best (T-algorithm)
__device__ long long g_wcap = 1LL << 62;                     // per-field wide-search budget (path-steps), set by the host
__device__ int g_dbg[8];
__device__ int g_safe = 0;                                    // 1: every fast step takes the barrier path (testing)                                      // first out-of-range index seen by dchk (the host logs it)
DEV int dchk(int v, int lo, int hi, int site, int a, int b) { // index guard: record the first violation, clamp, go on
    if (v >= lo && v <= hi) return v;
    if (atomicCAS(&g_dbg[0], 0, site) == 0) { g_dbg[1] = v; g_dbg[2] = lo; g_dbg[3] = hi; g_dbg[4] = a; g_dbg[5] = b; }
    return v < lo ? lo : hi;
}
#else
static long long g_wcap = 1LL << 62;
static int g_safe = 0;
static float g_tthr = 1e30f, g_tthr_w = 1e30f; static long long g_fast_ps = 0, g_fast_steps = 0;
KERNEL void k_set_wcap(long long v) { g_wcap = v; }
DEV int dchk(int v, int lo, int hi, int site, int a, int b) { return v < lo ? lo : v > hi ? hi : v; }
KERNEL void k_set_tthr(float v) { g_tthr = v; }
KERNEL void k_set_tthr_w(float v) { g_tthr_w = v; }
KERNEL void k_fast_stats(long long *o) { o[0] = g_fast_ps; o[1] = g_fast_steps; g_fast_ps = g_fast_steps = 0; }
#endif
DEV i64 gtime() {                                             // GPU wall clock (ns); budgets < 0 mean "stop at -budget ns"
#ifdef GPU
    unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return (i64)t;
#else
    return 0;
#endif
}
#define OVER(used, budget) ((budget) < 0 ? gtime() > -(budget) : (used) > (budget))
DEV int beam_control(int *C, BeamBuf *bb, float *seginc, float *health, int k, float mn, int *slot_out) {
    if (k < 12) return 0;
    *seginc += mn;
    if ((k - 12) % SEGN != SEGN - 1) return 0;
    int seg = (k - 12) / SEGN; float mean = *seginc / SEGN; health[seg] = mean; *seginc = 0.f;
    if (!(mean > RW_THR && k - C[3] > 2600 && C[6] < 32)) return 0;
    if ((long long)C[15] > g_wcap) return 0;              // live TV: this field's recovery budget is spent, keep tracking
    int same = (seg - C[7]) <= 8 && C[7] >= 0;
    int lvl = same ? C[8] + 1 : (RB0_M ? 0 : 1); C[7] = seg; C[8] = lvl; C[6]++;
#ifdef DEBUGLOG
    printf("seg %d mean %.2f lvl %d k %d\n", seg, mean, lvl, k);
#endif
    if (lvl <= 3) {
        // 0: a short, narrow retry (most lost paths are local: cheap). 1: 4 segments back with 1024 paths. 2: 4096 paths.
        // 3: 4096 paths with reset branches.
        int nb = lvl ? 4 : RB0_BACK, nf = lvl ? 5 : RB0_FWD;
        int back = seg - nb, slot = -1;
        for (int q = 0; q < NCK; q++) if (bb->ckinfo[q][0] >= 0 && bb->ckinfo[q][1] == back) slot = q;
        if (slot < 0) for (int q = 0; q < NCK; q++) if (bb->ckinfo[q][0] >= 0 && (slot < 0 || bb->ckinfo[q][1] < bb->ckinfo[slot][1])) slot = q;
        if (slot >= 0 && bb->ckinfo[slot][1] >= C[3] / SEGN - 1) {
            C[4] = 12 + SEGN * (seg + nf); C[5] = (lvl == 0) ? RB0_M : (lvl == 1) ? BOOST1 : 4096; C[11]++;
            if (lvl == 3) { C[12] = 12 + SEGN * (seg + 3); C[4] = C[12]; }
            *slot_out = slot; return 1;
        }
    }
    C[10]++; C[8] = 0; C[7] = -100; return 2;
}

// warp-aggregated helpers: one shared atomic per distinct bucket / per warp instead of one per thread
DEV void hist_add(int *h, int bkt, int valid) {
#ifdef GPU
    unsigned peers = __match_any_sync(0xffffffffu, valid ? bkt : -1);
    if (valid && (int)(threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(&h[bkt], __popc(peers));
#else
    if (valid) h[bkt]++;
#endif
}
DEV int warp_alloc(int *ctr, int f) {
#ifdef GPU
    unsigned bal = __ballot_sync(0xffffffffu, f); int lane = threadIdx.x & 31, base = 0, ld = __ffs(bal) - 1;
    if (bal && lane == ld) base = atomicAdd(ctr, __popc(bal));
    base = __shfl_sync(0xffffffffu, base, ld < 0 ? 0 : ld);
    return base + __popc(bal & ((1u << lane) - 1u));
#else
    return f ? (*ctr)++ : -1;
#endif
}
DEV u32 qkey(float v) {                                   // candidate cost -> 16-bit key (1/64 steps); 0x10000 = none
    if (v >= 1e30f) return 0x10000u;
    float qf = v * KSCALE; return qf < 65534.f ? (u32)qf : 65534u;
}
DEV u32 qun(unsigned short x) { return x == 0xFFFFu ? 0x10000u : (u32)x; }

// ---- 5a. global-memory beam (acquisition, recoveries, wide beams). NT threads; paths in global memory, history
//      word-major so neighbouring threads read neighbouring words; 16-bit keys, two radix passes; lazy normalization.
template <int NT, int SK> DEV i64 beamG_body(unsigned short *skey, float *tk_, int *hst_, const f16 *T, const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt, int msfast,
                                     const int *nbr, const i8 *blv, const u8 *bmk, BeamBuf *bufs, int *ctl, i8 *out, float *health,
                                     i64 budget, i64 field_stride, const int *fids, int nfield, int bid) {
#define NTHR NT
    int fid = fids[bid];
    if (fid & FID_REV) { fid &= FID_REV - 1; es += n; nbr += 256; blv += 256 * 8; bmk += 256 * 8; }   // a backward field: second table set
    BeamBuf *bb = bufs + fid; int *C = ctl + fid * 16;
    T += (i64)fid * field_stride * QS; Dk += (i64)fid * field_stride; fv += (i64)fid * field_stride;
    out += (i64)fid * field_stride; health += fid * 320;
    SHARED int k_, P_, cur_, M_, K_, nsel_, neq_, need_, best_, stop_, ck_, rmode_, cnt_, nT_, tl_, act_, slot_; SHARED u32 prefix_;
    SHARED i64 used_; SHARED float mnp_;
    SHARED int wsl_[NT / 32 + 1], wse_[NT / 32 + 1];
#ifdef GPU
    SHARED float wmin_[NT / 32]; SHARED int wmi_[NT / 32];
#else
    SHARED float wmin_[1]; SHARED int wmi_[1];
#endif
    FOR_T(t) {
        if (t == 0) {
            k_ = C[0]; P_ = C[1]; cur_ = C[2]; used_ = 0; stop_ = (C[9] != 0); mnp_ = 0.f;
            cnt_ = 0; nT_ = 0; nsel_ = 0; neq_ = 0; prefix_ = 0;
            if (P_ == 0) {                                // fresh field: one path, unknown states
                bb->cost[0][0] = 0.f; for (int q = 0; q < HBW; q++) bb->hist[0][q][0] = 0;
                for (int q = 0; q < 12; q++) bb->mask[0][0][q] = 0xFF;
                P_ = 1; cur_ = 0; C[3] = 0; C[4] = -1; C[5] = 0; C[6] = 0; C[7] = -100; C[8] = 0; C[10] = 0; C[11] = 0; C[12] = -1; C[14] = 0;
                bb->seginc = 0.f; for (int q = 0; q < NCK; q++) bb->ckinfo[q][0] = -1;
            }
            act_ = 0; if (C[14] > 0) { act_ = 1; slot_ = C[14] - 1; C[14] = 0; }
        }
        for (int q = t; q < 256; q += NT) hst_[q] = 0;
    } END_T
    if (act_ == 1) {                                      // a restore the fast kernel asked for
        int slot = dchk(slot_, 0, NCK - 1, 13, fid, C[0]), PP = dchk(bb->ckinfo[slot][2], 0, MMAX, 14, fid, slot);
        FOR_T(t) for (int s = t; s < PP; s += NT) {
            bb->cost[0][s] = bb->ckc[slot][s]; for (int w = 0; w < HBW; w++) bb->hist[0][w][s] = bb->ckh[slot][w][s];
            for (int r = 0; r < 12; r++) bb->mask[0][s][r] = bb->ckm[slot][s][r];
        } END_T
        FOR_T(t) if (t == 0) { k_ = bb->ckinfo[slot][0]; P_ = PP; cur_ = 0; bb->seginc = 0.f; } END_T
    }
    PROF_DECL
    while (!stop_) {
        int k = dchk(k_, 0, n - 1, 10, fid, P_), P = dchk(P_, 0, MMAX, 11, fid, k_), cur = cur_ & 1, nx = 1 - cur;
        FOR_T(t) {
            if (t == 0) {
                int M = req_M(C, k, Mt);
                M_ = M; rmode_ = (k < C[12]);
                if (msfast > 0 && M <= msfast && P <= msfast && !rmode_) stop_ = 2;   // the fast kernel takes over
            }
            for (int d = t; d < QS; d += NT) tk_[d] = (d >= 1 && d <= bw) ? H2F(T[(i64)k * QS + d]) : 0.f;
        } END_T
        PROF_MARK(20)
        if (stop_) break;
        int e = es[k]; float invD = 1.0f / Dk[k], fk = fv[k], mnp = mnp_; int rm = rmode_; const int ush = (P * 8 <= SK);
        const float gTw = g_tthr_w; const int hiT = (int)(qkey(gTw) >> 8);
#ifdef GPU
        const int useW = gTw < 1e29f && !rm;              // T-limited step: count below the limit instead of a histogram
#endif
        // A. candidates (keys in global memory), high-byte histogram
        FOR_T(t) {
            int myc = 0, myT = 0;
            for (int p0 = 0; p0 < P; p0 += NT) {
                int p = p0 + t, act = p < P;
                float acc = fk; int msk = 0, nb = 0; float c0 = 0.f;
                if (act) {                                // all loads first, then the arithmetic
                    msk = bb->mask[cur][p][e]; c0 = bb->cost[cur][p] - mnp;
                    nb = nbr[msk];
                    for (int w0 = 0; 4 * w0 < bw; w0 += 16) {  // 16 words loaded together, then used
                        u32 xw[16];
#ifdef GPU
#pragma unroll
#endif
                        for (int i2 = 0; i2 < 16; i2++) xw[i2] = (4 * (w0 + i2) < bw) ? bb->hist[cur][w0 + i2][p] : 0u;
#ifdef GPU
#pragma unroll
#endif
                        for (int i2 = 0; i2 < 16; i2++) if (4 * (w0 + i2) < bw) {
                            int w = w0 + i2; u32 x = xw[i2];
                            acc -= tk_[4 * w + 1] * (float)(i8)x + tk_[4 * w + 2] * (float)(i8)(x >> 8)
                                 + tk_[4 * w + 3] * (float)(i8)(x >> 16) + tk_[4 * w + 4] * (float)(i8)(x >> 24);
                        }
                    }
                }
                for (int j = 0; j < 8; j++) {
                    float v = 3e30f; int valid = 0;
                    if (act) {
                        if (rm) {
                            int lv = 2 * j - 7, ok = 0; for (int jj = 0; jj < nb; jj++) if (blv[msk * 8 + jj] == lv) ok = 1;
                            float dl = (float)lv - acc; v = c0 + dl * dl * invD + (ok ? 0.f : LAMBDA); valid = 1;
                        } else if (j < nb) { float dl = (float)blv[msk * 8 + j] - acc; v = c0 + dl * dl * invD; valid = 1; }
                        bb->key[p * 8 + j] = v;
                    }
                    u32 qv = qkey(v);
                    if (ush && act) skey[p * 8 + j] = (unsigned short)(qv > 0xFFFFu ? 0xFFFFu : qv);
                    valid = valid && qv < 0x10000u;           // an infinite cost is never selectable
                    myc += valid;
#ifdef GPU
                    if (useW) myT += valid && (int)(qv >> 8) < hiT;
                    else
#endif
                    hist_add(hst_, (int)(qv >> 8), valid);
                }
            }
#ifdef GPU
            myc = __reduce_add_sync(0xffffffffu, myc); myT = __reduce_add_sync(0xffffffffu, myT);
            if ((t & 31) == 0 && myc) atomicAdd(&cnt_, myc);
            if ((t & 31) == 0 && myT) atomicAdd(&nT_, myT);
#else
            cnt_ += myc;
#endif
        } END_T
        PROF_MARK(21)
        int NC = P * 8;
        // B. two radix passes on the 16-bit keys (skipped when the T limit alone decides: all keys below it)
        int skip = 0;
#ifdef GPU
        if (useW) {
            FOR_T(t) if (t == 0) {
                int nd = M_ < cnt_ ? M_ : cnt_, nT = nT_;
                tl_ = (nT >= 1 && nT <= nd);
                if (tl_) { need_ = 0; K_ = nT; prefix_ = (u32)hiT << 8; }
            } END_T
            skip = tl_;
            if (!skip) {                                  // the histogram A did not build
                FOR_T(t) for (int q0 = 0; q0 < NC; q0 += NT) {
                    int qi = q0 + t; u32 q = qi < NC ? (ush ? qun(skey[qi]) : qkey(bb->key[qi])) : 0x10000u;
                    hist_add(hst_, (int)(q >> 8), q < 0x10000u);
                } END_T
            }
        }
#endif
        if (!skip) for (int pass = 0; pass < 2; pass++) {
            int sh = 8 - 8 * pass;
#ifdef GPU
            FOR_T(t) if (t < 32) {
                if (pass == 0) {                              // need = min(M, candidates, candidates within g_tthr_w)
                    int nT = 0;
                    for (int v = 0; v < 8; v++) if (t * 8 + v < hiT) nT += hst_[t * 8 + v];
                    nT = __reduce_add_sync(0xffffffffu, nT);
                    if (t == 0) { int nd = M_ < cnt_ ? M_ : cnt_; if (!rmode_ && nT >= 1 && nT < nd) nd = nT; need_ = nd; K_ = nd; }
                    __syncwarp();
                }
                int base = t * 8, loc = 0; for (int v = 0; v < 8; v++) loc += hst_[base + v];
                int inc = loc;
                for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, inc, o); if (t >= o) inc += y; }
                int excl = inc - loc; int need = need_;
                unsigned bal = __ballot_sync(0xffffffffu, inc >= need); int lane = bal ? __ffs(bal) - 1 : 31;
                int dg = 0, cum = 0;
                if (t == lane) {
                    cum = excl; dg = base + 7;
                    for (int v = 0; v < 8; v++) { if (cum + hst_[base + v] >= need) { dg = base + v; break; } cum += hst_[base + v]; }
                }
                __syncwarp();
                for (int v = 0; v < 8; v++) hst_[base + v] = 0;
                if (t == lane) { need_ = need - cum; prefix_ |= ((u32)dg) << sh; }
            } END_T
            PROF_MARK(22 + 2 * pass)
#else
            FOR_T(t) if (t == 0) {
                if (pass == 0) {
                    int hiT = (int)(qkey(g_tthr_w) >> 8), nT = 0; for (int v = 0; v < 256 && v < hiT; v++) nT += hst_[v];
                    int nd = M_ < cnt_ ? M_ : cnt_; if (!rmode_ && nT >= 1 && nT < nd) nd = nT; need_ = nd; K_ = nd;
                }
                int cum = 0, dg = 255;
                for (int v = 0; v < 256; v++) { if (cum + hst_[v] >= need_) { dg = v; break; } cum += hst_[v]; }
                for (int v = 0; v < 256; v++) hst_[v] = 0;
                need_ -= cum; prefix_ |= ((u32)dg) << sh;
            } END_T
#endif
            if (pass == 0) {
                FOR_T(t) {
                    u32 hi = prefix_ >> 8;
                    for (int q0 = 0; q0 < NC; q0 += NT) {
                        int qi = q0 + t; u32 q = qi < NC ? (ush ? qun(skey[qi]) : qkey(bb->key[qi])) : 0x10000u;
                        if (q < 0x10000u && (q >> 8) == hi) ATOMIC_ADD(&hst_[q & 255], 1);
                    }
                } END_T
                PROF_MARK(23)
            }
        }
        // C. compaction: each thread takes a contiguous run of keys, counts, block-wide prefix sums, then writes
        {
            const int per = (NC + NT - 1) / NT;
#ifdef GPU
            int t = threadIdx.x, lane = t & 31, wp = t >> 5; u32 pf = prefix_;
            int cl = 0, ce = 0;
            for (int i2 = 0; i2 < per; i2++) {
                int qi = t * per + i2; if (qi >= NC) break;
                u32 q = ush ? qun(skey[qi]) : qkey(bb->key[qi]); cl += q < pf; ce += q == pf;
            }
            int il = cl, ie = ce;
            for (int o = 1; o < 32; o <<= 1) {
                int yl = __shfl_up_sync(0xffffffffu, il, o), ye = __shfl_up_sync(0xffffffffu, ie, o);
                if (lane >= o) { il += yl; ie += ye; }
            }
            if (lane == 31) { wsl_[wp] = il; wse_[wp] = ie; }
            __syncthreads();
            int bl = 0, be = 0, tl = 0;
            for (int w2 = 0; w2 < NT / 32; w2++) { if (w2 < wp) { bl += wsl_[w2]; be += wse_[w2]; } tl += wsl_[w2]; }
            int ol = bl + il - cl, oe = be + ie - ce, need = need_;
            if (t == 0) {                                 // paths applied = paths written below (checked: must agree)
                int te = 0; for (int w2 = 0; w2 < NT / 32; w2++) te += wse_[w2];
                K_ = dchk(K_, 0, tl + (te < need ? te : need), 20, fid, k);
            }
            for (int i2 = 0; i2 < per; i2++) {
                int qi = t * per + i2; if (qi >= NC) break;
                u32 q = ush ? qun(skey[qi]) : qkey(bb->key[qi]);
                if (q < pf) { bb->sel[dchk(ol, 0, MMAX - 1, 17, fid, NC)] = qi; ol++; }
                else if (q == pf) { if (oe < need) bb->sel[dchk(tl + oe, 0, MMAX - 1, 18, fid, NC)] = qi; oe++; }
            }
            __syncthreads();
#else
            FOR_T(t) if (t == 0) {
                u32 pf = prefix_; int tl = 0;
                for (int qi = 0; qi < NC; qi++) { u32 q = ush ? qun(skey[qi]) : qkey(bb->key[qi]); tl += q < pf; }
                int ol = 0, oe = 0;
                for (int qi = 0; qi < NC; qi++) {
                    u32 q = ush ? qun(skey[qi]) : qkey(bb->key[qi]);
                    if (q < pf) bb->sel[ol++] = qi;
                    else if (q == pf) { if (oe < need_) bb->sel[tl + oe] = qi; oe++; }
                }
            } END_T
#endif
        }
        PROF_MARK(25)
        int K = dchk(K_, 0, MMAX, 12, fid, k);
        // D. apply into the other buffer + best path
        FOR_T(t) {
            float mv = 3e30f; int mi = 0;
            for (int s0 = 0; s0 < K; s0 += NT) {
                int s = s0 + t;
                if (s < K) {                              // loads first (whole history row, mask row), then stores
                    int q = dchk(bb->sel[s], 0, NC - 1, 19, fid, k), p = q >> 3, j = q & 7;
                    const u32 *mr = (const u32 *)bb->mask[cur][p]; u32 m0 = mr[0], m1 = mr[1], m2 = mr[2];
                    float c = bb->key[q];
                    int msk = (int)((((e < 4) ? m0 : (e < 8) ? m1 : m2) >> (8 * (e & 3))) & 255u);
                    int lv, nm;
                    if (rm) {
                        lv = 2 * j - 7; nm = bmk[255 * 8 + j];
                        for (int jj = 0; jj < nbr[msk]; jj++) if (blv[msk * 8 + jj] == lv) nm = bmk[msk * 8 + jj];
                    } else { lv = blv[msk * 8 + j]; nm = bmk[msk * 8 + j]; }
                    u32 prev = (u32)(u8)(i8)lv;
                    for (int w0 = 0; w0 < HBW; w0 += 16) {      // 16 words loaded together, then stored
                        u32 xw[16];
#ifdef GPU
#pragma unroll
#endif
                        for (int i2 = 0; i2 < 16; i2++) xw[i2] = bb->hist[cur][w0 + i2][p];
#ifdef GPU
#pragma unroll
#endif
                        for (int i2 = 0; i2 < 16; i2++) { bb->hist[nx][w0 + i2][s] = (xw[i2] << 8) | prev; prev = xw[i2] >> 24; }
                    }
                    u32 sh8 = 8u * (u32)(e & 3), clr = ~(255u << sh8), put = ((u32)(u8)nm) << sh8;
                    if (e < 4) m0 = (m0 & clr) | put; else if (e < 8) m1 = (m1 & clr) | put; else m2 = (m2 & clr) | put;
                    u32 *mw = (u32 *)bb->mask[nx][s]; mw[0] = m0; mw[1] = m1; mw[2] = m2;
                    bb->cost[nx][s] = c; if (c < mv) { mv = c; mi = s; }
                }
            }
#ifdef GPU
            for (int o = 16; o > 0; o >>= 1) {
                float v2 = __shfl_down_sync(0xffffffffu, mv, o); int i2 = __shfl_down_sync(0xffffffffu, mi, o);
                if (v2 < mv) { mv = v2; mi = i2; }
            }
            if ((t & 31) == 0) { wmin_[t >> 5] = mv; wmi_[t >> 5] = mi; }
#else
            if (t == 0) { wmin_[0] = 3e30f; wmi_[0] = 0; }
            if (mv < wmin_[0]) { wmin_[0] = mv; wmi_[0] = mi; }
#endif
        } END_T
        PROF_MARK(26)
        // E. output, monitor (thread 0)
        FOR_T(t) if (t == 0) {
            float mv = wmin_[0]; int mi = wmi_[0];
#ifdef GPU
            for (int q = 1; q < NT / 32; q++) if (wmin_[q] < mv) { mv = wmin_[q]; mi = wmi_[q]; }
#endif
            best_ = mi; mnp_ = mv;
            if (k >= 127) out[k - 127] = (i8)(((i8)(bb->hist[nx][31][mi] >> 24) + 7) / 2);
            P_ = K; cur_ = nx; k_ = k + 1; used_ += (P * 3) / 5; C[15] += P;   // wide steps cost less per path: bigger share per launch
            cnt_ = 0; nT_ = 0; nsel_ = 0; neq_ = 0; prefix_ = 0;
            int slot = -1; act_ = beam_control(C, bb, &bb->seginc, health, k, mv, &slot); slot_ = slot;
            ck_ = (act_ == 0 && k_ >= 12 && k_ < n && (k_ - 12) % SEGN == 0);
            if (act_ == 0 && k_ >= n) stop_ = 1;
            if (OVER(used_, budget)) stop_ = 1;
        } END_T
        PROF_MARK(27) PROF_ADD(29, 1) PROF_ADD(30, P)
        if (act_ == 1) {                                  // restore a checkpoint into buffer 0
            int slot = dchk(slot_, 0, NCK - 1, 15, fid, k), PP = dchk(bb->ckinfo[slot][2], 0, MMAX, 16, fid, slot);
            FOR_T(t) for (int s = t; s < PP; s += NT) {
                bb->cost[0][s] = bb->ckc[slot][s]; for (int w = 0; w < HBW; w++) bb->hist[0][w][s] = bb->ckh[slot][w][s];
                for (int r = 0; r < 12; r++) bb->mask[0][s][r] = bb->ckm[slot][s][r];
            } END_T
            FOR_T(t) if (t == 0) { k_ = bb->ckinfo[slot][0]; P_ = PP; cur_ = 0; bb->seginc = 0.f; mnp_ = 0.f; } END_T
        } else if (act_ == 2) {                           // restart: the best path's decisions, unknown trellis states
            FOR_T(t) if (t == 0) {
                int c2 = 1 - nx; for (int w = 0; w < HBW; w++) bb->hist[c2][w][0] = bb->hist[nx][w][best_];
                bb->cost[c2][0] = 0.f; for (int r = 0; r < 12; r++) bb->mask[c2][0][r] = 0xFF;
                P_ = 1; cur_ = c2; C[3] = k + 1; C[4] = -1; C[12] = -1; bb->seginc = 0.f; mnp_ = 0.f;
                for (int q = 0; q < NCK; q++) bb->ckinfo[q][0] = -1;
                if (k_ >= n) stop_ = 1;
            } END_T
        } else if (ck_) {                                 // checkpoint at a segment start (costs normalized)
            int kk = k_, seg = (kk - 12) / SEGN, slot = seg % NCK, PP = P_, cc = cur_; float mn = mnp_;
            FOR_T(t) for (int s = t; s < PP; s += NT) {
                bb->ckc[slot][s] = bb->cost[cc][s] - mn; for (int w = 0; w < HBW; w++) bb->ckh[slot][w][s] = bb->hist[cc][w][s];
                for (int r = 0; r < 12; r++) bb->ckm[slot][s][r] = bb->mask[cc][s][r];
            } END_T
            FOR_T(t) if (t == 0) { bb->ckinfo[slot][0] = kk; bb->ckinfo[slot][1] = seg; bb->ckinfo[slot][2] = PP; } END_T
        }
        PROF_MARK(28)
    }
    {   // leave the beam normalized in buffer cur_
        int PP = P_, cc = cur_; float mn = mnp_;
        FOR_T(t) for (int s = t; s < PP; s += NT) bb->cost[cc][s] -= mn; END_T
    }
    FOR_T(t) if (t == 0) {
        if (k_ >= n && stop_ != 2) {                      // field done: the best path's remaining decisions
            int b0 = 0; float mv = 3e30f; for (int s = 0; s < P_; s++) if (bb->cost[cur_][s] < mv) { mv = bb->cost[cur_][s]; b0 = s; }
            for (int d = 0; d < 127; d++) { int kk = n - 1 - d; if (kk >= 0) out[kk] = (i8)(((i8)(bb->hist[cur_][d >> 2][b0] >> (8 * (d & 3))) + 7) / 2); }
            C[9] = 1;
        }
        C[13] = (stop_ == 2) ? 0 : 1;
        C[0] = k_; C[1] = P_; C[2] = cur_;
    } END_T
    return used_;
#undef NTHR
}
#ifdef GPU
KERNEL void __launch_bounds__(NTG, 2) k_beamG(const f16 *T,
#else
KERNEL void k_beamG(const f16 *T,
#endif
                    const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt, int msfast,
                    const int *nbr, const i8 *blv, const u8 *bmk, BeamBuf *bufs, int *ctl, i8 *out, float *health,
                    i64 budget, i64 field_stride, const int *fids, int nfield BIDARG) {
    BID_DECL
    if (bid >= nfield) return;
    SHARED float tkb_[QS + 4]; SHARED int hsb_[256];
    beamG_body<NTG, 0>((unsigned short *)0, tkb_, hsb_, T, Dk, fv, es, n, bw, Mt, msfast, nbr, blv, bmk, bufs, ctl, out, health, budget, field_stride, fids, nfield, bid);
}

// ---- 5b. shared-memory beam (tracking, beam <= MS paths, one thread per path). The next step's taps and scalars
//      are fetched while the current step runs; control values live in shared memory; costs are normalized lazily
//      (each path's cost minus the previous step's best).
DEV int req_Ms(int Mt, int k, int c3, int c4, int c5) {
    int a = k - c3; int M = Mt;
    if (a < 600) M = 4096; else if (a < 2000) M = 1024;
    if (k < c4 && c5 > M) M = c5;
    return M;
}
#define TPP 4   // threads per path in the fast beam
// Path history in shared memory, word-major, swizzled: word w of path p lives at column p ^ (((w >> 3) & 3) << 3), so
// the 4 threads of one path (thread u owns words 8u .. 8u+7) and the 8 paths of a warp hit 32 different banks.
// Fast-search taps are stored shifted by one (tk[d-1] = tap d) so each word's 4 taps are one aligned float4, with one
// float4 of padding after every 8 (TKI) so the 4 threads of a path (words 8u+i) read 4 different bank groups.
#define TKI(d) ((d) + (((d) >> 5) << 2))
#define TKW (QS + QS / 8)
#define HWX(w, p) ((p) ^ ((((w) >> 3) & 3) << 3))
template <int MS> DEV i64 beamS_body(u32 *pool, float (*tk)[TKW], int *hstb, const f16 *T, const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt,
                                      const int *nbr_g, const i8 *blv_g, const u8 *bmk_g, BeamBuf *bufs, int *ctl, i8 *out, float *health,
                                      i64 budget, i64 field_stride, const int *fids, int nfield, int bid) {
#define NTHR (MS * TPP)
    int fid = fids[bid];
    if (fid & FID_REV) { fid &= FID_REV - 1; es += n; nbr_g += 256; blv_g += 256 * 8; bmk_g += 256 * 8; }   // a backward field: second table set
    BeamBuf *bb = bufs + fid; int *C = ctl + fid * 16;
    T += (i64)fid * field_stride * QS; Dk += (i64)fid * field_stride; fv += (i64)fid * field_stride;
    out += (i64)fid * field_stride; health += fid * 320;
    u32 (*hw)[HBW][MS] = (u32 (*)[HBW][MS])pool; SHARED u32 mskw[2][MS][3]; u8 (*msk)[MS][12] = (u8 (*)[MS][12])mskw; SHARED float cst[2][MS];
    SHARED float kf[8 * MS]; SHARED int sel[MS]; int *hst = hstb, *hst2 = hstb + 256;
    const int *nbr = nbr_g; const i8 *blv = blv_g; const u8 *bmk = bmk_g;     // small read-only tables: cached global reads
    SHARED int k_, P_, cur_, M_, kn_, stA_, nsel_, best_, stop_, cnt_, nT_, act_, slot_;
    SHARED int c3_, c4_, c5_, c12_; SHARED float seginc_, mnprev_; SHARED float sD[2], sF[2]; SHARED int sE[2];
    SHARED float wmin[NTHR / 32 + 1]; SHARED int wmi[NTHR / 32 + 1]; SHARED i64 used_;
#ifndef GPU
    SHARED float accs[MS]; SHARED u32 pf_; SHARED int need_, K_;
#endif
    FOR_T(t) {
        if (t == 0) { k_ = dchk(C[0], 0, n, 1, fid, C[1]); P_ = dchk(C[1], 0, MS, 2, fid, C[0]); cur_ = 0; used_ = 0; stop_ = (C[9] != 0); c3_ = C[3]; c4_ = C[4]; c5_ = C[5]; c12_ = C[12];
                      seginc_ = bb->seginc; mnprev_ = 0.f; cnt_ = 0; nT_ = 0; nsel_ = 0; }
        for (int q = t; q < 512; q += NTHR) hstb[q] = 0;
    } END_T
    {
        int gc = dchk(C[2], 0, 1, 3, fid, C[0]), P = P_, k = k_;   // load the beam and the first step's data
        FOR_T(t) {
            for (int s = t; s < P; s += NTHR) {
                for (int w = 0; w < HBW; w++) hw[0][w][HWX(w, s)] = bb->hist[gc][w][s];
                for (int r = 0; r < 12; r++) msk[0][s][r] = bb->mask[gc][s][r];
                cst[0][s] = bb->cost[gc][s];
            }
            if (k < n) {
                const f16 *Tk = T + (i64)k * QS;
                for (int d = t; d < QS; d += NTHR) tk[k & 1][TKI(d)] = (d + 1 <= bw) ? H2F(Tk[d + 1]) : 0.f;
                if (t == 0) { sD[k & 1] = 1.0f / Dk[k]; sF[k & 1] = fv[k]; sE[k & 1] = es[k]; }
            }
        } END_T
    }
    PROF_DECL
    // Loop state lives in registers (every thread holds the same values); only segment ends, the last step and clock
    // checks take the single-thread bookkeeping path with its barrier.
    int k = k_, P = P_, cur = cur_, best = 0, why = stop_; float mnp = mnprev_;
    const float gT = g_tthr; const int useT = gT < 1e29f, hiT = (int)(qkey(gT) >> 8);   // T-algorithm limit, read once
    const int safe = g_safe;
    if (!stop_) for (;;) {
        int nx = 1 - cur, b = k & 1;
#ifdef GPU
        f16 pre_t = 0; float pre_d = 0.f, pre_f = 0.f; int pre_e = 0;    // step k+1, fetched now, used in phase D
        if (k + 1 < n) {                                  // (raw half kept: converting it here would wait for the load)
            int t = threadIdx.x;
            if (t < QS && t + 1 <= bw) pre_t = T[(i64)(k + 1) * QS + t + 1];
            if (t == QS) { pre_d = Dk[k + 1]; pre_f = fv[k + 1]; pre_e = es[k + 1]; }
        }
#endif
        // A. per path: interference sum (4 threads, 4-way split), candidates, 16-bit keys, high-byte histogram
        FOR_T(t) {
            if (t == 0) {
                M_ = req_Ms(Mt, k, c3_, c4_, c5_); nsel_ = 0;
                stA_ = (M_ > MS || k < c12_) ? 2 : 0;     // (not stop_: a slow warp may still be reading that)
            }
#ifndef GPU
            if (k + 1 < n) {
                const f16 *Tn = T + (i64)(k + 1) * QS;
                for (int d = t; d < QS; d += NTHR) tk[b ^ 1][TKI(d)] = (d + 1 <= bw) ? H2F(Tn[d + 1]) : 0.f;
                if (t == 0) { sD[b ^ 1] = 1.0f / Dk[k + 1]; sF[b ^ 1] = fv[k + 1]; sE[b ^ 1] = es[k + 1]; }
            }
#endif
            int p = t / TPP, u = t % TPP; int act = p < P;
#ifdef GPU
            if (8 * (t >> 5) < P) {                       // a warp without paths skips the phase
#else
            {
#endif
            const float *tkb = tk[b];
            int e = sE[b]; float invD = sD[b];            // table lookups first: they overlap the sum below
            e = e < 0 ? 0 : e > 11 ? 11 : e;
            int m = act ? msk[cur][p][e] : 0; int nb = act ? nbr[m] : 0; float c0 = act ? cst[cur][p] - mnp : 0.f;
            int lvA = blv[m * 8 + u], lvB = blv[m * 8 + u + TPP];
            float part = 0.f;
            if (act && 32 * u < bw) {                     // all 8 words, loads first (taps past bw are zero: same sum)
                u32 xw[8];
#pragma unroll
                for (int i = 0; i < 8; i++) xw[i] = hw[cur][8 * u + i][HWX(8 * u + i, p)];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    u32 x = xw[i]; float4 tq = ((const float4 *)tkb)[9 * u + i];
                    part += tq.x * (float)(i8)x + tq.y * (float)(i8)(x >> 8) + tq.z * (float)(i8)(x >> 16) + tq.w * (float)(i8)(x >> 24);
                }
            }
#ifdef GPU
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            float acc = sF[b] - part;
#else
            if (u == 0 && act) {                          // the same 4 partial sums, combined in the same order
                float pp[TPP];
                for (int uu = 0; uu < TPP; uu++) {
                    float q = 0.f;
                    for (int w = 8 * uu; w < 8 * uu + 8 && 4 * w < bw; w++) {
                        u32 x = hw[cur][w][HWX(w, p)]; const float *tq = tkb + TKI(4 * w);
                        q += tq[0] * (float)(i8)x + tq[1] * (float)(i8)(x >> 8) + tq[2] * (float)(i8)(x >> 16) + tq[3] * (float)(i8)(x >> 24);
                    }
                    pp[uu] = q;
                }
                accs[p] = sF[b] - ((pp[0] + pp[1]) + (pp[2] + pp[3]));
            }
            float acc = act ? accs[p] : 0.f;
#endif
            int myc = 0, myT = 0;
            for (int jj = 0; jj < 8 / TPP; jj++) {
                int j = u + TPP * jj; int valid = j < nb;
                u32 q = 0x10000u; float v = 3e30f;
                if (valid) { float dl = (float)(jj ? lvB : lvA) - acc; v = c0 + dl * dl * invD; q = qkey(v); }
                valid = valid && q < 0x10000u; myc += valid;     // (an infinite cost has no key: never selectable)
#ifdef GPU
                if (useT) myT += valid && (int)(q >> 8) < hiT;    // T-limited: only the count below the limit is needed
                else
#endif
                hist_add(hst, (int)(q >> 8), valid);
                if (act) kf[p * 8 + j] = v;
            }
#ifdef GPU
            myc = __reduce_add_sync(0xffffffffu, myc); myT = __reduce_add_sync(0xffffffffu, myT);
            if ((t & 31) == 0 && myc) atomicAdd(&cnt_, myc);
            if ((t & 31) == 0 && myT) atomicAdd(&nT_, myT);
#else
            cnt_ += myc;
#endif
            }
        } END_T
        PROF_MARK(8)
        if (stA_) { why = stA_; break; }
        // B+C. selection: every warp works out the threshold key itself (no single-warp phases), then compaction.
#ifdef GPU
        {
            int t = threadIdx.x, lane = t & 31, wp = t >> 5, wact = 8 * wp < P;
            int cnt = cnt_, M = M_; int need = M < cnt ? M : cnt; int K = need, tlim = 0;
            u32 prefix = 0;
            {   // T-algorithm: no more paths than candidates within g_tthr of the best (high-byte bins below it).
                // Every warp works it out (same counts -> same answer), so a T-limited step skips the radix passes.
                int nT = 0;
                if (useT) nT = nT_;
                else {
                    for (int v = 0; v < 8; v++) if (lane * 8 + v < hiT) nT += hst[lane * 8 + v];
                    nT = __reduce_add_sync(0xffffffffu, nT);
                }
                if (nT >= 1 && nT <= need) { need = nT; prefix = (u32)hiT << 8; tlim = 1; }   // "all keys below the limit"
                else if (useT && nT < 1 && need > 1) need = 1;    // nothing within the limit: the single best (as on the CPU)
                K = need; if (tlim) need = 0;                 // no ties to break at the limit
                if (useT && !tlim) {                      // rare: the high-byte histogram was not built in A
                    if (wact) {
                        int p = t / TPP, u = t % TPP;
                        for (int jj = 0; jj < 8 / TPP; jj++) {
                            u32 q = p < P ? qkey(kf[p * 8 + u + TPP * jj]) : 0x10000u;
                            hist_add(hst, (int)(q >> 8), q < 0x10000u);
                        }
                    }
                    __syncthreads();                      // block-uniform (tlim is the same in every warp)
                }
            }
            if (wact) {
            if (!tlim) {
            {   // pass 1: high byte, from hst (complete after the barrier)
                int base = lane * 8, loc = 0; for (int v = 0; v < 8; v++) loc += hst[base + v];
                int inc = loc;
                for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
                unsigned bal = __ballot_sync(0xffffffffu, inc >= need); int ln = bal ? __ffs(bal) - 1 : 31;
                int dg = 0, cum = 0;
                if (lane == ln) {
                    cum = inc - loc; dg = base + 7;
                    for (int v = 0; v < 8; v++) { if (cum + hst[base + v] >= need) { dg = base + v; break; } cum += hst[base + v]; }
                }
                dg = __shfl_sync(0xffffffffu, dg, ln); cum = __shfl_sync(0xffffffffu, cum, ln);
                need -= cum; prefix = ((u32)dg) << 8;
            }
            {   // low byte histogram of the keys in that bucket (hst2)
                int p = t / TPP, u = t % TPP; u32 hi = prefix >> 8;
                for (int jj = 0; jj < 8 / TPP; jj++) {
                    int j = u + TPP * jj; u32 q = p < P ? qkey(kf[p * 8 + j]) : 0x10000u;
                    if (q < 0x10000u && (q >> 8) == hi) atomicAdd(&hst2[q & 255], 1);
                }
            }
            }
            }
            if (!tlim || safe) __syncthreads();           // block-uniform: hst2 complete (not used when T-limited)
            PROF_MARK(9)
            if (wact) {
            if (!tlim) {   // pass 2: low byte, from hst2
                int base = lane * 8, loc = 0; for (int v = 0; v < 8; v++) loc += hst2[base + v];
                int inc = loc;
                for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
                unsigned bal = __ballot_sync(0xffffffffu, inc >= need); int ln = bal ? __ffs(bal) - 1 : 31;
                int dg = 0, cum = 0;
                if (lane == ln) {
                    cum = inc - loc; dg = base + 7;
                    for (int v = 0; v < 8; v++) { if (cum + hst2[base + v] >= need) { dg = base + v; break; } cum += hst2[base + v]; }
                }
                dg = __shfl_sync(0xffffffffu, dg, ln); cum = __shfl_sync(0xffffffffu, cum, ln);
                need -= cum; prefix |= (u32)dg;
            }
            {   // compaction: keys below the threshold, then `need` of the keys equal to it
                int p = t / TPP, u = t % TPP; unsigned ltm = (1u << lane) - 1u;
                u32 q0 = p < P ? qkey(kf[p * 8 + u]) : 0x10000u, q1 = p < P ? qkey(kf[p * 8 + u + TPP]) : 0x10000u;
                int l0 = q0 < prefix, l1 = q1 < prefix;
                unsigned b0 = __ballot_sync(0xffffffffu, l0), b1 = __ballot_sync(0xffffffffu, l1);
                int base = 0; if (lane == 0 && (b0 | b1)) base = atomicAdd(&nsel_, __popc(b0) + __popc(b1));
                base = __shfl_sync(0xffffffffu, base, 0);
                { int i0 = base + __popc(b0 & ltm), i1 = base + __popc(b0) + __popc(b1 & ltm);   // (never past the list)
                  if (l0 && i0 < MS) sel[i0] = p * 8 + u;
                  if (l1 && i1 < MS) sel[i1] = p * 8 + u + TPP; }
                int e0 = q0 == prefix && need > 0, e1 = q1 == prefix && need > 0;
                if (__any_sync(0xffffffffu, e0 | e1)) {
                    unsigned c0 = __ballot_sync(0xffffffffu, e0), c1 = __ballot_sync(0xffffffffu, e1);
                    int eb = 0; if (lane == 0) eb = atomicAdd(&cnt_, -(__popc(c0) + __popc(c1)));   // cnt_ reused: eq ranks counted down
                    eb = __shfl_sync(0xffffffffu, eb, 0);
                    // rank among equal keys = (eq seen so far by other warps) + position in this warp
                    int r0 = (cnt - eb) + __popc(c0 & ltm), r1 = (cnt - eb) + __popc(c0) + __popc(c1 & ltm);
                    int t0 = e0 && r0 < need, t1 = e1 && r1 < need;
                    unsigned d0 = __ballot_sync(0xffffffffu, t0), d1 = __ballot_sync(0xffffffffu, t1);
                    int tb = 0; if (lane == 0 && (d0 | d1)) tb = atomicAdd(&nsel_, __popc(d0) + __popc(d1));
                    tb = __shfl_sync(0xffffffffu, tb, 0);
                    { int i0 = tb + __popc(d0 & ltm), i1 = tb + __popc(d0) + __popc(d1 & ltm);
                      if (t0 && i0 < MS) sel[i0] = p * 8 + u;
                      if (t1 && i1 < MS) sel[i1] = p * 8 + u + TPP; }
                }
            }
            }
            if (t == 0) kn_ = K;                          // K for the apply phase (M_ may still be read above)
            __syncthreads();
            PROF_MARK(12)
        }
#else
        FOR_T(t) if (t == 0) {                            // same rule, one thread: threshold key, then compaction
            int need = M_ < cnt_ ? M_ : cnt_;
            if (g_tthr < 1e29f) {                         // T-algorithm: no more paths than lie within g_tthr of the best
                u32 hiT = qkey(g_tthr) >> 8; int nT = 0;
                for (int s2 = 0; s2 < P; s2++) for (int j = 0; j < 8; j++) { u32 q = qkey(kf[s2 * 8 + j]); nT += q < 0x10000u && (q >> 8) < hiT; }
                if (nT < need) need = nT < 1 ? 1 : nT;
            }
            K_ = need; u32 pf = 0; g_fast_ps += need; g_fast_steps++;
            for (int pass = 0; pass < 2; pass++) {
                int sh = 8 - 8 * pass; int *hh = pass ? hst2 : hst;
                if (pass == 1) for (int s = 0; s < P; s++) for (int j = 0; j < 8; j++) {
                    u32 q = qkey(kf[s * 8 + j]); if (q < 0x10000u && (q >> 8) == (pf >> 8)) hst2[q & 255]++;
                }
                int cum = 0, dg = 255;
                for (int v = 0; v < 256; v++) { if (cum + hh[v] >= need) { dg = v; break; } cum += hh[v]; }
                need -= cum; pf |= ((u32)dg) << sh;
            }
            for (int v = 0; v < 256; v++) hst[v] = 0;
            int ns = 0, er = 0;
            for (int s = 0; s < P; s++) for (int j = 0; j < 8; j++) { u32 q = qkey(kf[s * 8 + j]); if (q < pf) sel[ns++] = s * 8 + j; }
            for (int s = 0; s < P; s++) for (int j = 0; j < 8; j++) { u32 q = qkey(kf[s * 8 + j]); if (q == pf) { if (er < need) sel[ns++] = s * 8 + j; er++; } }
            kn_ = K_;
        } END_T
#endif
#ifdef GPU
        int K = dchk(kn_, 0, nsel_ < MS ? nsel_ : MS, 5, fid, k);     // never more than the compaction wrote
        if (nsel_ > MS) dchk(nsel_, 0, MS, 6, fid, k);
#else
        int K = dchk(kn_, 0, MS, 5, fid, k);
#endif
        // D. apply (4 threads build new path s) + best path; store step k+1's prefetched data
        FOR_T(t) {
            int s = t / TPP, u = t % TPP; float mv = 3e30f; int e = sE[b]; e = e < 0 ? 0 : e > 11 ? 11 : e;
            if (t < 256) { hst[t] = 0; hst2[t] = 0; }     // histograms no longer needed this step
            if (t == 0) { cnt_ = 0; nT_ = 0; }            // (read again only in the next step's B/C; nsel_ is reset in A)
            if (s < K) {
                int q = dchk(sel[s], 0, 8 * MS - 1, 4, fid, k), p = q >> 3, j = q & 7; int m = msk[cur][p][e];
                int lv = blv[m * 8 + j]; int nm = (u < 3) ? bmk[m * 8 + j] : 0;
                u32 xs[8]; const int w0 = 8 * u;
                u32 prev = u ? (hw[cur][w0 - 1][HWX(w0 - 1, p)] >> 24) : (u32)(u8)(i8)lv;
                for (int i = 0; i < 8; i++) xs[i] = hw[cur][w0 + i][HWX(w0 + i, p)];
                u32 mword = (u < 3) ? mskw[cur][p][u] : 0u;
                if (u == 0) { mv = kf[q]; }
                for (int i = 0; i < 8; i++) { hw[nx][w0 + i][HWX(w0 + i, s)] = (xs[i] << 8) | prev; prev = xs[i] >> 24; }
                if (u < 3) {                              // the mask row as three words, one per thread
                    if ((e >> 2) == u) { u32 sh8 = 8u * (u32)(e & 3); mword = (mword & ~(255u << sh8)) | (((u32)(u8)nm) << sh8); }
                    mskw[nx][s][u] = mword;
                }
                if (u == 0) cst[nx][s] = mv;
            }
#ifdef GPU
            if (k + 1 < n) {
                if (t < QS) tk[b ^ 1][TKI(t)] = H2F(pre_t);
                if (t == QS) { sD[b ^ 1] = 1.0f / pre_d; sF[b ^ 1] = pre_f; sE[b ^ 1] = pre_e; }
            }
            if (8 * (t >> 5) < K) {                       // warp minimum in one reduction (order-preserving float bits);
                u32 bits = __float_as_uint(mv); bits ^= (u32)((int)bits >> 31) | 0x80000000u;   // ties: lowest path
                u32 mn = __reduce_min_sync(0xffffffffu, bits); unsigned bal = __ballot_sync(0xffffffffu, bits == mn);
                if ((t & 31) == 0) {
                    u32 fb = (mn & 0x80000000u) ? (mn ^ 0x80000000u) : ~mn;
                    wmin[t >> 5] = __uint_as_float(fb); wmi[t >> 5] = (t + __ffs(bal) - 1) / TPP;
                }
            } else if ((t & 31) == 0) { wmin[t >> 5] = 3e30f; wmi[t >> 5] = 0; }
#else
            if (t == 0) { wmin[0] = 3e30f; wmi[0] = 0; }
            if (s < K && u == 0 && mv < wmin[0]) { wmin[0] = mv; wmi[0] = s; }
#endif
        } END_T
        PROF_MARK(13)
        // E. every thread finds the best path itself (same answer everywhere)
        float mv = wmin[0]; int mi = wmi[0];
#ifdef GPU
        for (int q = 1; q < NTHR / 32; q++) if (wmin[q] < mv) { mv = wmin[q]; mi = wmi[q]; }
#endif
        mi = mi < 0 ? 0 : mi > MS - 1 ? MS - 1 : mi;
        int full = safe || (k >= 12 && (k - 12) % SEGN == SEGN - 1) || k + 1 >= n || budget >= 0 || (k & 15) == 0;
        if (full) {                                       // segment end (recovery decision), last step, budget check
            FOR_T(t) if (t == 0) {
                if (k >= 127) out[k - 127] = (i8)(((i8)(hw[nx][31][HWX(31, mi)] >> 24) + 7) / 2);
                used_ += P;
                int slot = -1; act_ = beam_control(C, bb, &seginc_, health, k, mv, &slot); slot_ = slot;
                c3_ = C[3]; c4_ = C[4]; c5_ = C[5]; c12_ = C[12];
                if (act_ == 0 && k + 1 >= n) stop_ = 1;
                if (act_ != 0) stop_ = 3;
                if (OVER(used_, budget)) stop_ = (stop_ ? stop_ : 4);
            } END_T
        } else {                                          // ordinary step: beam_control would only add to seginc
#ifdef GPU
            if (threadIdx.x == 0)
#endif
            {
                if (k >= 127) out[k - 127] = (i8)(((i8)(hw[nx][31][HWX(31, mi)] >> 24) + 7) / 2);
                used_ += P; if (k >= 12) seginc_ += mv;
            }
        }
        best = mi; mnp = mv; P = K; cur = nx; k = k + 1;
        PROF_MARK(14) PROF_ADD(16, 1)
        if (full && stop_) { why = stop_; break; }
        if (k >= 12 && (k - 12) % SEGN == 0) {           // checkpoint at a segment start (to global memory)
            int seg = (k - 12) / SEGN, slot = seg % NCK;
            FOR_T(t) for (int s = t; s < P; s += NTHR) {
                bb->ckc[slot][s] = cst[cur][s] - mnp; for (int w = 0; w < HBW; w++) bb->ckh[slot][w][s] = hw[cur][w][HWX(w, s)];
                for (int r = 0; r < 12; r++) bb->ckm[slot][s][r] = msk[cur][s][r];
            } END_T
            FOR_T(t) if (t == 0) { bb->ckinfo[slot][0] = k; bb->ckinfo[slot][1] = seg; bb->ckinfo[slot][2] = P; } END_T
        }
        PROF_MARK(15)
    }
    FOR_T(t) if (t == 0) { k_ = k; P_ = P; cur_ = cur; mnprev_ = mnp; best_ = best; stop_ = why; } END_T
    // hand the state back to global memory (buffer 0), costs normalized
    {
        int P = P_, cc = cur_, st = stop_; float mn = mnprev_;
        FOR_T(t) if (t == 0) bb->seginc = seginc_; END_T
        if (st == 3 && act_ == 2) {                       // restart: best path, unknown states, wide beam
            FOR_T(t) if (t == 0) {
                for (int w = 0; w < HBW; w++) bb->hist[0][w][0] = hw[cc][w][HWX(w, best_)];
                bb->cost[0][0] = 0.f; for (int r = 0; r < 12; r++) bb->mask[0][0][r] = 0xFF;
                C[0] = k_; C[1] = 1; C[2] = 0; C[3] = k_; C[4] = -1; C[12] = -1; C[13] = 1; C[14] = 0;
                for (int q = 0; q < NCK; q++) bb->ckinfo[q][0] = -1;
                if (k_ >= n) C[9] = 1;
            } END_T
        } else if (st == 3 && act_ == 1) {                // restore: the global kernel does it
            FOR_T(t) if (t == 0) { C[14] = slot_ + 1; C[13] = 1; C[0] = k_; } END_T
        } else {
            if (st == 1) {                                // field done
                FOR_T(t) if (t == 0) {
                    float mv = 3e30f; int b0 = 0; for (int s = 0; s < P; s++) if (cst[cc][s] < mv) { mv = cst[cc][s]; b0 = s; }
                    for (int d = 0; d < 127; d++) { int kk = n - 1 - d; if (kk >= 0) out[kk] = (i8)(((i8)(hw[cc][d >> 2][HWX(d >> 2, b0)] >> (8 * (d & 3))) + 7) / 2); }
                    C[9] = 1;
                } END_T
            }
            FOR_T(t) for (int s = t; s < P; s += NTHR) {
                for (int w = 0; w < HBW; w++) bb->hist[0][w][s] = hw[cc][w][HWX(w, s)];
                for (int r = 0; r < 12; r++) bb->mask[0][s][r] = msk[cc][s][r];
                bb->cost[0][s] = cst[cc][s] - mn;
            } END_T
            FOR_T(t) if (t == 0) { C[0] = k_; C[1] = P; C[2] = 0; C[13] = (st == 2) ? 1 : 0; } END_T
        }
    }
    return used_;
#undef NTHR
}

// fast-only kernels (CPU path) and the combined kernel: each block runs one field to completion (or until the budget),
// switching between the wide and the fast search inside the launch.
template <int MS> DEV void beamU_body(const f16 *T, const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt,
                                      const int *nbr, const i8 *blv, const u8 *bmk, BeamBuf *bufs, int *ctl, i8 *out, float *health,
                                      i64 budget, i64 field_stride, const int *fids, int nfield, int bid) {
#define NTHR (MS * TPP)
    if (bid >= nfield) return;
    int *C = ctl + (fids[bid] & (FID_REV - 1)) * 16;
    SHARED i64 tot_; SHARED int mode_; SHARED u32 pool[2 * HBW * MS];   // fast-beam history / wide-beam keys (never both)
    SHARED ALIGN16 float tkbuf[2][TKW]; SHARED int hstbuf[512];              // taps and histograms, shared by both searches
    SHARED i64 bud_;                                    // budget < 0: -nanoseconds for this launch -> absolute deadline
    FOR_T(t) if (t == 0) { tot_ = 0; bud_ = budget < 0 ? -(gtime() - budget) : budget; } END_T
    budget = bud_;
    for (;;) {
        FOR_T(t) if (t == 0) mode_ = (C[9] != 0 || OVER(tot_, budget)) ? -1 : C[13]; END_T
        int md = mode_; if (md < 0) break;
        i64 u = md ? beamG_body<MS * TPP, 2 * HBW * MS * 2>((unsigned short *)pool, tkbuf[0], hstbuf, T, Dk, fv, es, n, bw, Mt, MS, nbr, blv, bmk, bufs, ctl, out, health, (budget < 0 ? budget : budget - tot_), field_stride, fids, nfield, bid)
                   : beamS_body<MS>(pool, tkbuf, hstbuf, T, Dk, fv, es, n, bw, Mt, nbr, blv, bmk, bufs, ctl, out, health, (budget < 0 ? budget : budget - tot_), field_stride, fids, nfield, bid);
        FOR_T(t) if (t == 0) tot_ += u + 1000; END_T
    }
#undef NTHR
}
#ifdef GPU
#define BEAMS_KERNEL(MS) \
KERNEL void __launch_bounds__(MS * TPP, 1024 / (MS * TPP)) k_beamU##MS(const f16 *T, const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt, \
                        const int *nbr, const i8 *blv, const u8 *bmk, BeamBuf *bufs, int *ctl, i8 *out, float *health, \
                        i64 budget, i64 field_stride, const int *fids, int nfield) { \
    beamU_body<MS>(T, Dk, fv, es, n, bw, Mt, nbr, blv, bmk, bufs, ctl, out, health, budget, field_stride, fids, nfield, blockIdx.x); }
#else
#define BEAMS_KERNEL(MS) \
KERNEL void k_beamU##MS(const f16 *T, const float *Dk, const float *fv, const i8 *es, int n, int bw, int Mt, \
                        const int *nbr, const i8 *blv, const u8 *bmk, BeamBuf *bufs, int *ctl, i8 *out, float *health, \
                        i64 budget, i64 field_stride, const int *fids, int nfield, int bid) { \
    beamU_body<MS>(T, Dk, fv, es, n, bw, Mt, nbr, blv, bmk, bufs, ctl, out, health, budget, field_stride, fids, nfield, bid); }
#endif
BEAMS_KERNEL(64)
BEAMS_KERNEL(128)
