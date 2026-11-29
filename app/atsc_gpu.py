#!/usr/bin/env python3
"""
atsc_gpu.py - whole-GPU (CuPy/CUDA) folded ATSC 1.0 tree-search decoder for ONE stock RTL-SDR capture.

Every field is its own chain: one CUDA thread block runs that field's entire search (scoring, top-M selection,
phase tracking, rollback with more paths at hard spots, traceback) inside the kernel - no Python per symbol.
All fields run side by side. Lock (4096-way precode-parity search) also runs fully on the GPU.
Pass A gives every field up to --mx1 paths; a field that needs more pauses at its hard spot and continues
(same state, no redo) in pass B with up to --mmax paths. Reed-Solomon verifies every output packet.

    python atsc_gpu.py capture.cu8                  # 2 s of TV, all fields
    python atsc_gpu.py capture.cu8 --mmax 131072    # allow more paths at hard spots
    python atsc_gpu.py capture.cu8 --m 512          # fewer normal paths (faster; more rollbacks)
    python atsc_gpu.py --selftest                          # check CuPy, the GPU and the kernel compile only

Needs atsc_dec.py in the same folder (front end + Reed-Solomon back end), numpy, numba, reedsolo, cupy-cuda13x.
Output: <capture>_gpu.ts (open in VLC) and <capture>_gpu.json (send this one back).
"""
import os, sys, time, json, argparse, traceback
import numpy as np

KERNEL_SRC = r'''// Tree-search kernels for the folded ATSC 1.0 decoder. One source, two builds:
//  - NVRTC (CuPy RawModule) for the GPU: extern "C" __global__ wrappers, one thread per (chain, path)
//  - gcc for a CPU reference build that runs the exact same arithmetic (loops over the thread index)
// Every chain (= one field being decoded, or one lock hypothesis) is at its own step s[c], so chains can be
// rolled back and given more paths individually.
// Layouts (C chains, MX allocated paths per chain, SL=128 pending-sample slots):
//   S_re/S_im [C][SL][MX] f32   st [C][12][MX] u8   th [C][MX] f32   met [C][MX] f64   cand [C][MX][8] f64
//   history ring HP/HL [D][C][MX] (u16 parent / u8 level)
//   field arrays [F][NS]: zr, zi, kr, ki (known+pilot model), U (undecided variance), touched
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define DEV __device__ static inline
#define GPU 1
#else
#define DEV static inline
#include <math.h>
#endif
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
#define SL 128
#define NB 8

DEV int slotf(i64 m, i64 early) { return (m < early) ? (int)(64 + (m % 64)) : (int)(m % 64); }

DEV void cval(const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax, float u, float *re, float *im) {
    if (u < tmin || u > tmax) { *re = 0.f; *im = 0.f; return; }
    float x = (u - tau0) * 64.0f; int i = (int)floorf(x); float f = x - (float)i;
    if (i < 0 || i >= nct - 1) { *re = 0.f; *im = 0.f; return; }
    *re = (1.f - f) * cre[i] + f * cre[i + 1]; *im = (1.f - f) * cim[i] + f * cim[i + 1];
}

DEV void srange(double syn, double rf, double k, float tmin, float tmax, i64 ns, i64 *a, i64 *b) {
    i64 a_ = (i64)ceil(syn + (k + tmin) / rf), b_ = (i64)floor(syn + (k + tmax) / rf);
    if (a_ < 0) a_ = 0;
    if (b_ > ns - 1) b_ = ns - 1;
    *a = a_; *b = b_;
}

// ---------------------------------------------------------------- score: candidate metric for every (path, branch)
DEV void score_body(i64 gid, int C, int MX, int ML, int NS, const i64 *sarr, const int *Mcur, i64 nsteps,
    const i64 *ks, const int *es, const int *lk,
    const float *S_re, const float *S_im, const u8 *st, const float *th, const double *met,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const float *U, const u8 *touched, const double *syn, const double *rf, const double *sig2,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *nbr, const int *brl, double *cand)
{
    if (gid >= (i64)C * ML) return;
    int c = (int)(gid / ML), p = (int)(gid % ML);
    double *cd = cand + ((i64)c * MX + p) * NB;
    i64 s = sarr[c];
    if (s >= nsteps || p >= Mcur[c]) { for (int j = 0; j < NB; j++) cd[j] = 1e300; return; }
    i64 k = ks[s]; int e = es[s], is_lock = lk[s];
    int b = fb[c]; const i64 fo = (i64)b * NS;
    double sy = syn[b], r = rf[b], s2 = sig2[b];
    i64 early = (i64)floor(sy + (-1.0 + tmax) / r) + 1;
    float ct = cosf(th[((i64)c * 2) * MX + p]), stt = -sinf(th[((i64)c * 2) * MX + p]);
    double A = 0, E = 0, B = 0;
    for (int pass = 0; pass < (is_lock ? 2 : 1); pass++) {
        double kk = (double)k - (pass ? 832.0 : 0.0);
        i64 a, bb; srange(sy, r, kk, tmin, tmax, NS, &a, &bb);
        for (i64 m = a; m <= bb; m++) {
            float cr_, ci_; cval(cre, cim, nct, tau0, tmin, tmax, (float)((m - sy) * r - kk), &cr_, &ci_);
            double cc2 = (double)cr_ * cr_ + (double)ci_ * ci_;
            double uo = U[fo + m], un = uo - 21.0 * cc2;
            double wn = 1.0 / (s2 + un), wd = wn - 1.0 / (s2 + uo);
            A += wn * cc2;
            float zr_ = zr[fo + m] * ct - zi[fo + m] * stt, zi_ = zr[fo + m] * stt + zi[fo + m] * ct;
            double r1 = zr_ - kr[fo + m], r2 = zi_ - ki[fo + m];
            if (touched[fo + m]) {
                i64 si = ((i64)c * SL + slotf(m, early)) * MX + p;
                r1 -= S_re[si]; r2 -= S_im[si];
            }
            E += (r1 * r1 + r2 * r2) * wd; B += wn * (cr_ * r1 + ci_ * r2);
        }
    }
    int tsel = is_lock ? (1 + ((combo[c] >> e) & 1)) : 0;
    int mask = st[((i64)c * 12 + e) * MX + p];
    int nb_ = nbr[tsel * 256 + mask];
    double base = met[(i64)c * MX + p];
    for (int j = 0; j < NB; j++) {
        double v = 1e300;
        if (j < nb_) { int li = brl[(tsel * 256 + mask) * 32 + j]; double lv = 2.0 * li - 7.0; v = base + E - 2.0 * lv * B + lv * lv * A; }
        cd[j] = v;
    }
}

// ---------------------------------------------------------------- apply: build each kept path from its parent
DEV void apply_body(i64 gid, int C, int MX, int ML, int NS, const i64 *sarr, const int *Mnew, i64 nsteps,
    const i64 *ks, const int *es, const int *lk, const int *sel, const double *cand,
    const float *S_re, const float *S_im, const u8 *st, const float *th,
    float *S2_re, float *S2_im, u8 *st2, float *th2, double *met2, u16 *HP, u8 *HL, int D,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *brl, const int *brm, float mu, float mu2)
{
    if (gid >= (i64)C * ML) return;
    int c = (int)(gid / ML), q = (int)(gid % ML);
    i64 s = sarr[c];
    if (s >= nsteps || q >= Mnew[c]) return;
    i64 k = ks[s]; int e = es[s], is_lock = lk[s];
    i64 knext = (s + 1 < nsteps) ? ks[s + 1] : k + 100000;
    int si_ = sel[(i64)c * ML + q]; int p = si_ / NB, j = si_ % NB;
    met2[(i64)c * MX + q] = cand[(i64)c * MX * NB + si_];
    int b = fb[c]; const i64 fo = (i64)b * NS;
    double sy = syn[b], r = rf[b];
    i64 early = (i64)floor(sy + (-1.0 + tmax) / r) + 1;
    int tsel = is_lock ? (1 + ((combo[c] >> e) & 1)) : 0;
    int mask = st[((i64)c * 12 + e) * MX + p];
    int li = brl[(tsel * 256 + mask) * 32 + j]; float lv = 2.0f * li - 7.0f;
    for (int i = 0; i < 12; i++) st2[((i64)c * 12 + i) * MX + q] = st[((i64)c * 12 + i) * MX + p];
    st2[((i64)c * 12 + e) * MX + q] = (u8)brm[(tsel * 256 + mask) * 32 + j];
    if (D > 0) { i64 o = ((s % D) * C + c) * (i64)MX + q; HP[o] = (u16)p; HL[o] = (u8)li; }
    float thv = th[((i64)c * 2) * MX + p], wv = th[((i64)c * 2 + 1) * MX + p];
    float ct = cosf(thv), stt = -sinf(thv);
    i64 an, bn; srange(sy, r, (double)knext, tmin, tmax, NS, &an, &bn);
    for (int pass = 0; pass < (is_lock ? 2 : 1); pass++) {
        double kk = (double)k - (pass ? 832.0 : 0.0);
        i64 a, bb; srange(sy, r, kk, tmin, tmax, NS, &a, &bb);
        for (i64 m = a; m <= bb; m++) {               // every live pending sample lies inside this window
            int sl = slotf(m, early);
            i64 so = ((i64)c * SL + sl) * MX + p, sn = ((i64)c * SL + sl) * MX + q;
            float vr = 0.f, vi = 0.f;
            if (touched[fo + m]) { vr = S_re[so]; vi = S_im[so]; }
            float cr_, ci_; cval(cre, cim, nct, tau0, tmin, tmax, (float)((m - sy) * r - kk), &cr_, &ci_);
            vr += lv * cr_; vi += lv * ci_;
            S2_re[sn] = vr; S2_im[sn] = vi;
            if (mu > 0 && m < an && m >= early) {      // sample complete -> phase-tracking update
                float mr = kr[fo + m] + vr, mi = ki[fo + m] + vi;
                float zr_ = zr[fo + m] * ct - zi[fo + m] * stt, zi_ = zr[fo + m] * stt + zi[fo + m] * ct;
                float er = (zi_ * mr - zr_ * mi) / (mr * mr + mi * mi + 1e-4f);
                thv += mu * er + wv; wv += mu2 * er;           // second-order loop: phase + frequency
            }
        }
    }
    th2[((i64)c * 2) * MX + q] = thv; th2[((i64)c * 2 + 1) * MX + q] = wv;
}

// ---------------------------------------------------------------- per-field bookkeeping after a step
DEV void fupd_body(i64 gid, int nfu, const int *fields, const int *rep, const i64 *sarr, i64 nsteps,
    const i64 *ks, const int *lk, int NS, float *U, u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax)
{
    int fi = (int)(gid / 256), t = (int)(gid % 256);
    if (fi >= nfu) return;
    i64 s = sarr[rep[fi]];
    if (s >= nsteps) return;
    i64 k = ks[s]; int is_lock = lk[s];
    int b = fields[fi]; i64 fo = (i64)b * NS; double sy = syn[b], r = rf[b];
    i64 a1, b1, a2 = 0, b2 = -1; srange(sy, r, (double)k, tmin, tmax, NS, &a1, &b1);
    if (is_lock) srange(sy, r, (double)k - 832.0, tmin, tmax, NS, &a2, &b2);
    i64 n1 = b1 - a1 + 1, m; double kk;
    if (t < n1) { m = a1 + t; kk = (double)k; }
    else if (t - n1 <= b2 - a2) { m = a2 + (t - n1); kk = (double)k - 832.0; }
    else return;
    float cr_, ci_; cval(cre, cim, nct, tau0, tmin, tmax, (float)((m - sy) * r - kk), &cr_, &ci_);
    U[fo + m] -= 21.0f * (cr_ * cr_ + ci_ * ci_); touched[fo + m] = 1;
}

// ---------------------------------------------------------------- traceback (one thread per chain)
DEV void trace_body(i64 gid, int C, int MX, int D, const i64 *sdone, const i64 *cupto, const i64 *rlo,
    const int *best, const u16 *HP, const u8 *HL, u8 *out, i64 out_stride)
{
    if (gid >= C) return;
    int c = (int)gid; int p = best[c]; i64 lo = rlo[c], up = cupto[c];
    if (up <= lo) return;
    for (i64 t = sdone[c] - 1; t >= lo; t--) {
        i64 o = ((t % D) * C + c) * (i64)MX + p;
        if (t < up) out[(i64)c * out_stride + t] = HL[o];
        p = HP[o];
    }
}

#ifdef GPU
extern "C" __global__ void k_score(int C, int MX, int ML, int NS, const i64 *sarr, const int *Mcur, i64 nsteps,
    const i64 *ks, const int *es, const int *lk,
    const float *S_re, const float *S_im, const u8 *st, const float *th, const double *met,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const float *U, const u8 *touched, const double *syn, const double *rf, const double *sig2,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *nbr, const int *brl, double *cand)
{ score_body((i64)blockIdx.x * blockDim.x + threadIdx.x, C, MX, ML, NS, sarr, Mcur, nsteps, ks, es, lk, S_re, S_im, st, th, met, fb, combo, zr, zi, kr, ki, U, touched, syn, rf, sig2, cre, cim, nct, tau0, tmin, tmax, nbr, brl, cand); }
extern "C" __global__ void k_apply(int C, int MX, int ML, int NS, const i64 *sarr, const int *Mnew, i64 nsteps,
    const i64 *ks, const int *es, const int *lk, const int *sel, const double *cand,
    const float *S_re, const float *S_im, const u8 *st, const float *th,
    float *S2_re, float *S2_im, u8 *st2, float *th2, double *met2, u16 *HP, u8 *HL, int D,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *brl, const int *brm, float mu, float mu2)
{ apply_body((i64)blockIdx.x * blockDim.x + threadIdx.x, C, MX, ML, NS, sarr, Mnew, nsteps, ks, es, lk, sel, cand, S_re, S_im, st, th, S2_re, S2_im, st2, th2, met2, HP, HL, D, fb, combo, zr, zi, kr, ki, touched, syn, rf, cre, cim, nct, tau0, tmin, tmax, brl, brm, mu, mu2); }
extern "C" __global__ void k_fupd(int nfu, const int *fields, const int *rep, const i64 *sarr, i64 nsteps,
    const i64 *ks, const int *lk, int NS, float *U, u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax)
{ fupd_body((i64)blockIdx.x * blockDim.x + threadIdx.x, nfu, fields, rep, sarr, nsteps, ks, lk, NS, U, touched, syn, rf, cre, cim, nct, tau0, tmin, tmax); }
extern "C" __global__ void k_trace(int C, int MX, int D, const i64 *sdone, const i64 *cupto, const i64 *rlo,
    const int *best, const u16 *HP, const u8 *HL, u8 *out, i64 out_stride)
{ trace_body((i64)blockIdx.x * blockDim.x + threadIdx.x, C, MX, D, sdone, cupto, rlo, best, HP, HL, out, out_stride); }
#else
void c_score(i64 n, int C, int MX, int ML, int NS, const i64 *sarr, const int *Mcur, i64 nsteps,
    const i64 *ks, const int *es, const int *lk,
    const float *S_re, const float *S_im, const u8 *st, const float *th, const double *met,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const float *U, const u8 *touched, const double *syn, const double *rf, const double *sig2,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *nbr, const int *brl, double *cand)
{ for (i64 g = 0; g < n; g++) score_body(g, C, MX, ML, NS, sarr, Mcur, nsteps, ks, es, lk, S_re, S_im, st, th, met, fb, combo, zr, zi, kr, ki, U, touched, syn, rf, sig2, cre, cim, nct, tau0, tmin, tmax, nbr, brl, cand); }
void c_apply(i64 n, int C, int MX, int ML, int NS, const i64 *sarr, const int *Mnew, i64 nsteps,
    const i64 *ks, const int *es, const int *lk, const int *sel, const double *cand,
    const float *S_re, const float *S_im, const u8 *st, const float *th,
    float *S2_re, float *S2_im, u8 *st2, float *th2, double *met2, u16 *HP, u8 *HL, int D,
    const int *fb, const int *combo, const float *zr, const float *zi, const float *kr, const float *ki,
    const u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *brl, const int *brm, float mu, float mu2)
{ for (i64 g = 0; g < n; g++) apply_body(g, C, MX, ML, NS, sarr, Mnew, nsteps, ks, es, lk, sel, cand, S_re, S_im, st, th, S2_re, S2_im, st2, th2, met2, HP, HL, D, fb, combo, zr, zi, kr, ki, touched, syn, rf, cre, cim, nct, tau0, tmin, tmax, brl, brm, mu, mu2); }
void c_fupd(i64 n, int nfu, const int *fields, const int *rep, const i64 *sarr, i64 nsteps,
    const i64 *ks, const int *lk, int NS, float *U, u8 *touched, const double *syn, const double *rf,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax)
{ for (i64 g = 0; g < n; g++) fupd_body(g, nfu, fields, rep, sarr, nsteps, ks, lk, NS, U, touched, syn, rf, cre, cim, nct, tau0, tmin, tmax); }
void c_trace(i64 n, int C, int MX, int D, const i64 *sdone, const i64 *cupto, const i64 *rlo,
    const int *best, const u16 *HP, const u8 *HL, u8 *out, i64 out_stride)
{ for (i64 g = 0; g < n; g++) trace_body(g, C, MX, D, sdone, cupto, rlo, best, HP, HL, out, out_stride); }
#endif
'''
FUSED_SRC = r'''// Fused tree-search decoder: one thread block runs one chain (one field being decoded, or one lock hypothesis)
// through its symbol steps inside the kernel: score -> radix top-M selection -> apply -> bookkeeping ->
// checkpoint / rollback with more paths -> periodic traceback. No host round trip per step.
// The kernel runs at most `budget` path-steps per launch and keeps all its state in global memory (ctx), so the host
// relaunches it in short slices: no Windows display-driver timeout (TDR, ~2 s) and a progress line per slice.
// Same source builds for the GPU (NVRTC) and for a CPU reference (gcc): a block's threads then run phase by phase
// in loops (FOR_T ... END_T); everything that must survive a phase lives in block-shared arrays.
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define GPU 1
#define DEV __device__ static inline
#define SHARED __shared__
#define FOR_T(t) { int t = threadIdx.x; {
#define END_T } } __syncthreads();
#define ATOMIC_ADD(p, v) atomicAdd((p), (v))
#else
#define DEV static inline
#define SHARED static
#define FOR_T(t) { for (int t = 0; t < NT; t++) {
#define END_T } }
#define ATOMIC_ADD(p, v) (*(p) += (v))
#include <math.h>
#include <string.h>
#endif
typedef unsigned char u8; typedef long long i64; typedef unsigned int u32;
#define SL 128
#define NB 8
#ifndef NT
#define NT 256
#endif
#define MAXS 160
#define NCK 4
#define NCTX 20

// Pending-sample state S (the decided symbols' contribution to each not-yet-complete sample, per path) is the
// dominant memory traffic; HALF_S=1 stores it as IEEE fp16 (round to nearest even) and does all arithmetic in fp32.
#ifndef HALF_S
#define HALF_S 1
#endif
#if HALF_S
#ifdef GPU
typedef unsigned short sto;
DEV float LD(sto h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV sto CV(float f) { sto h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
typedef _Float16 sto;
#define LD(x) ((float)(x))
#define CV(x) ((sto)(x))
#endif
#else
typedef float sto;
#define LD(x) (x)
#define CV(x) (x)
#endif

DEV int slotf(i64 m, i64 early) { return (m < early) ? (int)(64 + (m % 64)) : (int)(m % 64); }
DEV void cval(const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax, float u, float *re, float *im) {
    if (u < tmin || u > tmax) { *re = 0.f; *im = 0.f; return; }
    float x = (u - tau0) * 64.0f; int i = (int)floorf(x); float f = x - (float)i;
    if (i < 0 || i >= nct - 1) { *re = 0.f; *im = 0.f; return; }
    *re = (1.f - f) * cre[i] + f * cre[i + 1]; *im = (1.f - f) * cim[i] + f * cim[i + 1];
}
DEV void srange(double syn, double rf, double k, float tmin, float tmax, i64 ns, i64 *a, i64 *b) {
    i64 a_ = (i64)ceil(syn + (k + tmin) / rf), b_ = (i64)floor(syn + (k + tmax) / rf);
    if (a_ < 0) a_ = 0;
    if (b_ > ns - 1) b_ = ns - 1;
    *a = a_; *b = b_;
}
#if defined(GPU) && !defined(SIMPLE_HIST)
#define FAST 1
// inclusive prefix sum across a warp (all 32 lanes must call it)
DEV int warp_iscan(int v, int lane) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; }
    return v;
}
#endif
#ifdef GPU
DEV u32 fkey(float x) { u32 b = __float_as_uint(x); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
#else
DEV u32 fkey(float x) { u32 b; memcpy(&b, &x, 4); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
#endif

#ifdef GPU
extern "C" __global__ void __launch_bounds__(NT, (1024 / NT)) k_fused(
#else
static void c_fused_block(int c,
#endif
    int C, int MX, int Mbase, int NS, int W, i64 nsteps, int D, int adaptive, int CH, float THR, float mu, float mu2, int CW, i64 budget, int grow,
    const i64 *ks, const int *es, const int *lk, const int *fb, const int *combo, const int *w0a,
    const float *zr, const float *zi, const float *kr, const float *ki, const double *syn, const double *rf, const double *sig2,
    float *Ub, u8 *Tb,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *nbr, const int *brl, const int *brm,
    sto *S_re, sto *S_im, u8 *st, float *th, float *met, float *cand, int *sel, u32 *HP, u8 *HL, u8 *out,
    sto *K_re, sto *K_im, u8 *K_st, float *K_th, float *K_met, float *K_U, u8 *K_T, i64 *K_i, double *K_d,
    i64 *ctx, double *ctxd)
{
#ifdef GPU
    int c = blockIdx.x;
#endif
    if (c >= C) return;
    SHARED i64 sh_s, sh_k, sh_kn, sh_last_commit, sh_last_start, sh_boost_until, sh_lost, sh_work, sh_a[2], sh_b[2], sh_early, sh_upto;
    SHARED int sh_e, sh_il, sh_Mcur, sh_Mt, sh_Mnew, sh_cur, sh_done, sh_fin, sh_pause, sh_nck, sh_ck0, sh_nback, sh_last_M, sh_ns, sh_n0;
    SHARED int sh_do_ck, sh_restore, sh_commit, sh_bestp, sh_digit, sh_grow, sh_resume, sh_rs, sh_nofinal, sh_nrestart, sh_kback;
    SHARED u32 sh_prefix, sh_mask, sh_kk;
    SHARED double sh_moff, sh_mmin, sh_A;
    SHARED float s_cr[MAXS], s_ci[MAXS], s_wn[MAXS], s_wd[MAXS], s_zr[MAXS], s_zi[MAXS], s_kr[MAXS], s_ki[MAXS];
    SHARED int s_slot[MAXS], s_touch[MAXS], s_tl[MAXS];
    SHARED float s_tf[MAXS];
    SHARED int sh_nval;
#ifdef FAST
    SHARED int wbins[4 * 256]; SHARED int wtot[32], wtl[32], wte[32]; SHARED u32 sh_pf[2], sh_mk[2], sh_kb[2];
#endif
    SHARED i64 s_m[MAXS];
    SHARED int bins[256], scan_a[NT], scan_b[NT], cnt_lt[NT], cnt_eq[NT];
    SHARED float red_v[NT]; SHARED int red_i[NT];
    const int b = fb[c]; const i64 fo = (i64)b * NS; const double sy = syn[b], r = rf[b], s2 = sig2[b];
    const i64 w0 = w0a[c];
    float *Uc = Ub + (i64)c * W; u8 *Tc = Tb + (i64)c * W;
    const i64 PS = (i64)SL * MX;
    sto *Sr = S_re + (i64)c * 2 * PS, *Si = S_im + (i64)c * 2 * PS;
    u8 *Stt = st + (i64)c * 2 * 12 * MX; float *Th = th + (i64)c * 2 * 2 * MX; float *Me = met + (i64)c * 2 * MX;
    float *Cd = cand + (i64)c * MX * NB; int *Sel = sel + (i64)c * MX;
    i64 *cx = ctx + (i64)c * NCTX; double *cxd = ctxd + (i64)c * 2;
    const int LAG = D - 128;

    FOR_T(t)
        if (t == 0) {
            sh_s = cx[0]; sh_last_commit = cx[1]; sh_last_start = cx[2]; sh_boost_until = cx[3]; sh_lost = cx[4]; sh_work = cx[5];
            sh_Mcur = (int)cx[6]; sh_Mt = (int)cx[7]; sh_cur = (int)cx[8]; sh_done = (int)cx[9]; sh_nck = (int)cx[10]; sh_ck0 = (int)cx[11];
            sh_nback = (int)cx[12]; sh_last_M = (int)cx[13]; sh_bestp = (int)cx[14]; sh_moff = cxd[0]; sh_mmin = cxd[1];
            sh_early = (i64)floor(sy + (-1.0 + tmax) / r) + 1; sh_fin = 0; sh_pause = 0; sh_restore = 0; sh_commit = 0; sh_do_ck = 0;
            sh_resume = (int)cx[15]; sh_grow = 0; sh_rs = 0; sh_nofinal = 0; sh_nrestart = (int)cx[16];   // resume = this chain was moved here from a smaller arena
        }
    END_T
    if (sh_done) return;
    const i64 work0 = sh_work;                   // budget = path-steps per launch (escalated steps cost more)
    while (1) {
      if (!sh_resume) {
        // ------------------------------------------------ A: step parameters and per-sample values (shared)
        FOR_T(t)
            if (t == 0) {
                if (sh_s >= nsteps) sh_fin = 1;
                else if (sh_work - work0 >= budget) sh_pause = 1;
                else {
                    i64 s = sh_s; sh_k = ks[s]; sh_e = es[s]; sh_il = lk[s]; sh_kn = (s + 1 < nsteps) ? ks[s + 1] : sh_k + 100000;
                    srange(sy, r, (double)sh_k, tmin, tmax, NS, &sh_a[0], &sh_b[0]);
                    if (sh_il) srange(sy, r, (double)sh_k - 832.0, tmin, tmax, NS, &sh_a[1], &sh_b[1]); else { sh_a[1] = 0; sh_b[1] = -1; }
                    int n0 = (int)(sh_b[0] - sh_a[0] + 1), n1 = (int)(sh_b[1] - sh_a[1] + 1);
                    if (n0 < 0) n0 = 0;
                    if (n1 < 0) n1 = 0;
                    if (n0 > MAXS / 2) n0 = MAXS / 2;
                    if (n1 > MAXS / 2) n1 = MAXS / 2;
                    sh_n0 = n0; sh_ns = n0 + n1;
                }
            }
        END_T
        if (sh_fin || sh_pause) break;
        FOR_T(t)
            if (t < sh_ns) {
                i64 m; double kk;
                if (t < sh_n0) { m = sh_a[0] + t; kk = (double)sh_k; } else { m = sh_a[1] + (t - sh_n0); kk = (double)sh_k - 832.0; }
                float cr_, ci_; cval(cre, cim, nct, tau0, tmin, tmax, (float)((m - sy) * r - kk), &cr_, &ci_);
                i64 ui = m - w0; int inw = (ui >= 0 && ui < W);
                double uo = inw ? Uc[ui] : 0.0;
                double cc2 = (double)cr_ * cr_ + (double)ci_ * ci_, un = uo - 21.0 * cc2;
                double wn = 1.0 / (s2 + un);
                s_cr[t] = cr_; s_ci[t] = ci_; s_wn[t] = (float)wn; s_wd[t] = (float)(wn - 1.0 / (s2 + uo));
                s_zr[t] = zr[fo + m]; s_zi[t] = zi[fo + m]; s_kr[t] = kr[fo + m]; s_ki[t] = ki[fo + m];
                s_slot[t] = slotf(m, sh_early); s_touch[t] = inw ? Tc[ui] : 0; s_tf[t] = s_touch[t] ? 1.f : 0.f; s_m[t] = m;
                i64 an, bn; srange(sy, r, (double)sh_kn, tmin, tmax, NS, &an, &bn);
                s_tl[t] = (m < an && m >= sh_early) ? 1 : 0;
            }
        END_T
        FOR_T(t)
            if (t == 0) { double A = 0; for (int i = 0; i < sh_ns; i++) A += (double)s_wn[i] * ((double)s_cr[i] * s_cr[i] + (double)s_ci[i] * s_ci[i]); sh_A = A; sh_nval = 0; }
        END_T
        // ------------------------------------------------ B: score every (path, branch); metrics relative to the last best
        // (fp32: GeForce cards run fp64 at 1/64 speed; values here are small and relative, fp32 is plenty)
        FOR_T(t)
            const int cur = sh_cur, e = sh_e, il = sh_il, ns = sh_ns, Mcur = sh_Mcur;
            const sto *Sr0 = Sr + (i64)cur * PS, *Si0 = Si + (i64)cur * PS; const u8 *St0 = Stt + (i64)cur * 12 * MX;
            const float *Th0 = Th + (i64)cur * 2 * MX, *Me0 = Me + (i64)cur * MX;
            const int tsel = il ? (1 + ((combo[c] >> e) & 1)) : 0; const float A = (float)sh_A, mmin = (float)sh_mmin;
            int nval = 0;
            for (int p = t; p < Mcur; p += NT) {
                float *cd = Cd + (i64)p * NB;
                float ct = cosf(Th0[p]), stt = -sinf(Th0[p]);
                float E = 0.f, B = 0.f;
#ifdef GPU
#pragma unroll 4
#endif
                for (int i = 0; i < ns; i++) {
                    const i64 si = (i64)s_slot[i] * MX + p; const float tm = s_tf[i];
                    const float sr_ = LD(Sr0[si]), si_ = LD(Si0[si]);
                    float zr_ = s_zr[i] * ct - s_zi[i] * stt, zi_ = s_zr[i] * stt + s_zi[i] * ct;
                    float r1 = zr_ - s_kr[i] - tm * sr_, r2 = zi_ - s_ki[i] - tm * si_;
                    E += (r1 * r1 + r2 * r2) * s_wd[i]; B += s_wn[i] * (s_cr[i] * r1 + s_ci[i] * r2);
                }
                int mask = St0[(i64)e * MX + p]; int nb_ = nbr[tsel * 256 + mask]; if (nb_ > NB) nb_ = NB;
                nval += nb_;
                float base = Me0[p] - mmin;
                for (int j = 0; j < NB; j++) {
                    float v = 3e38f;
                    if (j < nb_) { int li = brl[(tsel * 256 + mask) * 32 + j]; float lv = 2.f * li - 7.f; v = base + E - 2.f * lv * B + lv * lv * A; }
                    cd[j] = v;
                }
            }
            if (nval) ATOMIC_ADD(&sh_nval, nval);
        END_T
        FOR_T(t)
            if (t == 0) {                     // keep at most Mt paths, never more than there are valid candidates
                int Mn = sh_nval < sh_Mt ? sh_nval : sh_Mt; if (Mn > MX) Mn = MX;
                if (Mn < 1) Mn = 1;
                sh_Mnew = Mn; sh_prefix = 0; sh_mask = 0; sh_kk = (u32)Mn; sh_work += sh_Mcur;
            }
#ifdef FAST
            for (int g = t; g < 4 * 256; g += NT) wbins[g] = 0;
#endif
        END_T
        // ------------------------------------------------ C: radix select of the Mnew best candidates (exact, stable)
        const int N = sh_Mcur * NB;
        for (int pass = 0; pass < 4; pass++) {
            const int shift = 24 - 8 * pass;
#ifdef FAST
            const u32 pf_in = pass ? sh_pf[(pass - 1) & 1] : sh_prefix, mk_in = pass ? sh_mk[(pass - 1) & 1] : sh_mask;
            FOR_T(t)
                const int grp = (t >> 5) & 3, lane = t & 31;
                for (int base = t & ~31; base < N; base += NT) {      // trip count uniform across the warp
                    const int i = base + lane; int bn = -1;
                    if (i < N) { u32 kx = fkey(Cd[i]); if ((kx & mk_in) == pf_in) bn = (int)((kx >> shift) & 255); }
                    const unsigned peers = __match_any_sync(0xffffffffu, bn);
                    if (bn >= 0 && lane == __ffs(peers) - 1) atomicAdd(&wbins[grp * 256 + bn], __popc(peers));
                }
            END_T
            FOR_T(t)
                if (t < 256) {
                    const int v = wbins[t] + wbins[256 + t] + wbins[512 + t] + wbins[768 + t];
                    const int inc = warp_iscan(v, t & 31);
                    if ((t & 31) == 31) wtot[t >> 5] = inc;
                    scan_a[t] = inc; bins[t] = v;
                }
            END_T
            FOR_T(t)
                if (t < 256) {
                    int basew = 0; for (int q = 0; q < (t >> 5); q++) basew += wtot[q];
                    const u32 incl = (u32)(basew + scan_a[t]), before = incl - (u32)bins[t];
                    const u32 kk = pass ? sh_kb[(pass - 1) & 1] : sh_kk;
                    if (incl >= kk && before < kk) {                 // exactly one bin holds the kk-th key
                        const u32 nk = kk - before, npf = pf_in | ((u32)t << shift), nmk = mk_in | (255u << shift);
                        sh_kb[pass & 1] = nk; sh_pf[pass & 1] = npf; sh_mk[pass & 1] = nmk;
                        if (pass == 3) { sh_kk = nk; sh_prefix = npf; sh_mask = nmk; }
                    }
                }
                for (int g = t; g < 4 * 256; g += NT) wbins[g] = 0;   // (read above, before the barrier)
            END_T
            continue;
#else
            FOR_T(t) if (t < 256) bins[t] = 0; END_T
            FOR_T(t)
                for (int i = t; i < N; i += NT) { u32 kx = fkey(Cd[i]); if ((kx & sh_mask) == sh_prefix) ATOMIC_ADD(&bins[(kx >> shift) & 255], 1); }
            END_T
#endif
            FOR_T(t) if (t < 256) scan_a[t] = bins[t]; END_T
            for (int off = 1; off < 256; off <<= 1) {
                FOR_T(t) if (t < 256) scan_b[t] = scan_a[t] + (t >= off ? scan_a[t - off] : 0); END_T
                FOR_T(t) if (t < 256) scan_a[t] = scan_b[t]; END_T
            }
            FOR_T(t)
                if (t < 256) { u32 before = t ? (u32)scan_a[t - 1] : 0u; if ((u32)scan_a[t] >= sh_kk && before < sh_kk) sh_digit = t; }
            END_T
            FOR_T(t)
                if (t == 0) { int d = sh_digit; sh_kk -= d ? (u32)scan_a[d - 1] : 0u; sh_prefix |= ((u32)d) << shift; sh_mask |= 255u << shift; }
            END_T
        }
        // compaction in candidate-index order: every key < T, then the first kk keys == T
#ifdef FAST
        FOR_T(t)
            int chunk = (N + NT - 1) / NT, lo = t * chunk, hi = lo + chunk; if (hi > N) hi = N;
            int lt = 0, eq = 0; u32 T = sh_prefix;
            for (int i = lo; i < hi; i++) { u32 kx = fkey(Cd[i]); if (kx < T) lt++; else if (kx == T) eq++; }
            const int lane = t & 31, il = warp_iscan(lt, lane), ie = warp_iscan(eq, lane);
            if (lane == 31) { wtl[t >> 5] = il; wte[t >> 5] = ie; }
            cnt_lt[t] = il - lt; cnt_eq[t] = ie - eq;              // exclusive, within the warp
        END_T
        FOR_T(t)
            int chunk = (N + NT - 1) / NT, lo = t * chunk, hi = lo + chunk; if (hi > N) hi = N;
            int bl = 0, be = 0; for (int q = 0; q < (t >> 5); q++) { bl += wtl[q]; be += wte[q]; }
            u32 T = sh_prefix; int eqb = be + cnt_eq[t]; int kk = (int)sh_kk;
            int pos = bl + cnt_lt[t] + (eqb < kk ? eqb : kk); int myeq = 0;
            for (int i = lo; i < hi; i++) {
                u32 kx = fkey(Cd[i]);
                if (kx < T) Sel[pos++] = i;
                else if (kx == T) { if (eqb + myeq < kk) Sel[pos++] = i; myeq++; }
            }
        END_T
#else
        FOR_T(t)
            int chunk = (N + NT - 1) / NT, lo = t * chunk, hi = lo + chunk; if (hi > N) hi = N;
            int lt = 0, eq = 0; u32 T = sh_prefix;
            for (int i = lo; i < hi; i++) { u32 kx = fkey(Cd[i]); if (kx < T) lt++; else if (kx == T) eq++; }
            cnt_lt[t] = lt; cnt_eq[t] = eq; scan_a[t] = lt;
        END_T
        for (int off = 1; off < NT; off <<= 1) { FOR_T(t) scan_b[t] = scan_a[t] + (t >= off ? scan_a[t - off] : 0); END_T FOR_T(t) scan_a[t] = scan_b[t]; END_T }
        FOR_T(t) cnt_lt[t] = scan_a[t] - cnt_lt[t]; scan_a[t] = cnt_eq[t]; END_T
        for (int off = 1; off < NT; off <<= 1) { FOR_T(t) scan_b[t] = scan_a[t] + (t >= off ? scan_a[t - off] : 0); END_T FOR_T(t) scan_a[t] = scan_b[t]; END_T }
        FOR_T(t)
            int chunk = (N + NT - 1) / NT, lo = t * chunk, hi = lo + chunk; if (hi > N) hi = N;
            u32 T = sh_prefix; int eqb = scan_a[t] - cnt_eq[t]; int kk = (int)sh_kk;
            int pos = cnt_lt[t] + (eqb < kk ? eqb : kk); int myeq = 0;
            for (int i = lo; i < hi; i++) {
                u32 kx = fkey(Cd[i]);
                if (kx < T) Sel[pos++] = i;
                else if (kx == T) { if (eqb + myeq < kk) Sel[pos++] = i; myeq++; }
            }
        END_T
#endif
        // ------------------------------------------------ D: apply (build kept paths from their parents) + phase tracking
        FOR_T(t)
            const int cur = sh_cur, nxt = 1 - cur, e = sh_e, il = sh_il, ns = sh_ns, Mnew = sh_Mnew;
            const sto *Sr0 = Sr + (i64)cur * PS, *Si0 = Si + (i64)cur * PS; sto *Sr1 = Sr + (i64)nxt * PS, *Si1 = Si + (i64)nxt * PS;
            const u8 *St0 = Stt + (i64)cur * 12 * MX; u8 *St1 = Stt + (i64)nxt * 12 * MX;
            const float *Th0 = Th + (i64)cur * 2 * MX; float *Th1 = Th + (i64)nxt * 2 * MX; float *Me1 = Me + (i64)nxt * MX;
            const int tsel = il ? (1 + ((combo[c] >> e) & 1)) : 0;
            float bmin = 3.4e38f; int bidx = 0;
            for (int q = t; q < Mnew; q += NT) {
                int si_ = Sel[q]; int p = si_ / NB, j = si_ % NB;
                float mv = Cd[si_]; Me1[q] = mv; if (mv < bmin) { bmin = mv; bidx = q; }
                int mask = St0[(i64)e * MX + p];
                int li = brl[(tsel * 256 + mask) * 32 + j]; float lv = 2.0f * li - 7.0f;
                for (int i = 0; i < 12; i++) St1[(i64)i * MX + q] = St0[(i64)i * MX + p];
                St1[(i64)e * MX + q] = (u8)brm[(tsel * 256 + mask) * 32 + j];
                if (D > 0) { i64 o = ((i64)c * D + (sh_s % D)) * MX + q; HP[o] = (u32)p; HL[o] = (u8)li; }
                float thv = Th0[p], wv = Th0[MX + p]; float ct = cosf(thv), stt = -sinf(thv);
#ifdef GPU
#pragma unroll 4
#endif
                for (int i = 0; i < ns; i++) {
                    const i64 so = (i64)s_slot[i] * MX; const float tm = s_tf[i];
                    float vr = tm * LD(Sr0[so + p]) + lv * s_cr[i], vi = tm * LD(Si0[so + p]) + lv * s_ci[i];
                    Sr1[so + q] = CV(vr); Si1[so + q] = CV(vi);
                    if (mu > 0 && s_tl[i]) {
                        float mr = s_kr[i] + vr, mi = s_ki[i] + vi;
                        float zr_ = s_zr[i] * ct - s_zi[i] * stt, zi_ = s_zr[i] * stt + s_zi[i] * ct;
                        float er = (zi_ * mr - zr_ * mi) / (mr * mr + mi * mi + 1e-4f);
                        thv += mu * er + wv; wv += mu2 * er;
                    }
                }
                Th1[q] = thv; Th1[MX + q] = wv;
            }
#ifdef FAST
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bmin, o); int oi = __shfl_down_sync(0xffffffffu, bidx, o);
                if (ov < bmin || (ov == bmin && oi < bidx)) { bmin = ov; bidx = oi; }
            }
            if ((t & 31) == 0) { red_v[t >> 5] = bmin; red_i[t >> 5] = bidx; }
            if (t < sh_ns) {                                      // (phase E's bookkeeping, independent of the above)
                i64 ui = s_m[t] - w0;
                if (ui >= 0 && ui < W) { Uc[ui] -= 21.0f * (s_cr[t] * s_cr[t] + s_ci[t] * s_ci[t]); Tc[ui] = 1; }
            }
#else
            red_v[t] = bmin; red_i[t] = bidx;
#endif
        END_T
        // ------------------------------------------------ E: field bookkeeping, best path, step advance, rollback decision
#ifndef FAST
        FOR_T(t)
            if (t < sh_ns) {
                i64 ui = s_m[t] - w0;
                if (ui >= 0 && ui < W) { Uc[ui] -= 21.0f * (s_cr[t] * s_cr[t] + s_ci[t] * s_ci[t]); Tc[ui] = 1; }
            }
        END_T
        for (int off = NT / 2; off > 0; off >>= 1) {
            FOR_T(t) if (t < off && (red_v[t + off] < red_v[t] || (red_v[t + off] == red_v[t] && red_i[t + off] < red_i[t]))) { red_v[t] = red_v[t + off]; red_i[t] = red_i[t + off]; } END_T
        }
#endif
        FOR_T(t)
#ifdef FAST
            if (t == 0) for (int q = 1; q < NT / 32; q++)
                if (red_v[q] < red_v[0] || (red_v[q] == red_v[0] && red_i[q] < red_i[0])) { red_v[0] = red_v[q]; red_i[0] = red_i[q]; }
#endif
            if (t == 0) { sh_moff += sh_mmin; sh_mmin = red_v[0]; sh_bestp = red_i[0]; sh_s += 1; sh_Mcur = sh_Mnew; sh_cur = 1 - sh_cur; }
        END_T
      }   // !sh_resume
        FOR_T(t)
            if (t == 0) {
                sh_resume = 0;
                sh_do_ck = 0; sh_restore = 0; sh_commit = 0;
                if (adaptive && (sh_s % CH) == 0) {
                    sh_do_ck = 1;
                    double best = sh_moff + sh_mmin;
                    if (sh_nck >= 2) {
                        int i_prev = (sh_ck0 + sh_nck - 1) % NCK, i_back = (sh_ck0 + sh_nck - 2) % NCK;
                        double slope = (best - K_d[((i64)c * NCK + i_prev) * 3 + 0]) / CH;
                        i64 i0 = K_i[((i64)c * NCK + i_back) * 3 + 0];
                        int nextM = (i0 <= sh_last_start + 2 * CH) ? sh_last_M * 4 : ((sh_Mt > Mbase ? sh_Mt : Mbase) * 4);
                        if (slope > THR && i0 >= sh_last_commit) {
                            sh_do_ck = 0;
                            if (nextM > MX && grow) {               // needs a bigger arena: pause here, host moves the chain
                                sh_grow = 1;
                            } else if (nextM > MX && !(adaptive & 2)) {  // cannot recover with the paths available: stop this chain
                                sh_lost = i0; sh_upto = i0; sh_commit = 1; sh_fin = 1; sh_nofinal = 1;   // keep decisions up to the rollback point (normal commit delay)
                            } else if (nextM > MX) {                 // (experimental, adaptive&2) restart the search further on
                                if (sh_lost < 0) sh_lost = i0;
                                sh_upto = i0 - CH; sh_commit = 1; sh_rs = 1; sh_kback = i_back;
                            } else {                                 // roll back two checkpoints, retry with 4x the paths
                                sh_last_start = i0; sh_last_M = nextM; sh_Mt = nextM; sh_boost_until = i0 + 2 * CH; sh_nback++;
                                sh_restore = 1 + i_back; sh_nck -= 1;
                            }
                        } else if (sh_s >= sh_boost_until) sh_Mt = Mbase;
                    }
                }
                if (!sh_fin && !sh_restore && !sh_grow && !sh_rs && D > 0 && sh_s - LAG - sh_last_commit >= 128) { sh_commit = 1; sh_upto = sh_s - LAG; }
            }
        END_T
        // ------------------------------------------------ F: checkpoint write / restore
        if (sh_do_ck) {
            FOR_T(t)
                const int slot = (sh_ck0 + sh_nck) % NCK; const int cur = sh_cur, Mc = sh_Mcur;
                const i64 kb = (i64)c * NCK + slot;
                for (i64 i = t; i < (i64)SL * Mc; i += NT) {
                    i64 sl = i / Mc, p = i % Mc;
                    K_re[kb * PS + sl * MX + p] = Sr[(i64)cur * PS + sl * MX + p]; K_im[kb * PS + sl * MX + p] = Si[(i64)cur * PS + sl * MX + p];
                }
                for (i64 i = t; i < (i64)12 * Mc; i += NT) { i64 e = i / Mc, p = i % Mc; K_st[kb * 12 * MX + e * MX + p] = Stt[(i64)cur * 12 * MX + e * MX + p]; }
                for (int p = t; p < Mc; p += NT) {
                    K_th[kb * 2 * MX + p] = Th[(i64)cur * 2 * MX + p]; K_th[kb * 2 * MX + MX + p] = Th[(i64)cur * 2 * MX + MX + p];
                    K_met[kb * MX + p] = Me[(i64)cur * MX + p];
                }
                i64 a0 = sh_a[0] - 400 - w0; if (a0 + CW > W) a0 = W - CW;
                if (a0 < 0) a0 = 0;
                for (int i = t; i < CW && a0 + i < W; i += NT) { K_U[kb * CW + i] = Uc[a0 + i]; K_T[kb * CW + i] = Tc[a0 + i]; }
                if (t == 0) {
                    K_i[kb * 3 + 0] = sh_s; K_i[kb * 3 + 1] = Mc; K_i[kb * 3 + 2] = a0;
                    K_d[kb * 3 + 0] = sh_moff + sh_mmin; K_d[kb * 3 + 1] = sh_moff; K_d[kb * 3 + 2] = sh_mmin;
                }
            END_T
            FOR_T(t)
                if (t == 0) { if (sh_nck < NCK) sh_nck++; else sh_ck0 = (sh_ck0 + 1) % NCK; }
            END_T
        }
        if (sh_restore) {
            FOR_T(t)
                const i64 kb = (i64)c * NCK + (sh_restore - 1); const int cur = sh_cur;
                const int Mc = (int)K_i[kb * 3 + 1]; const i64 a0 = K_i[kb * 3 + 2];
                for (i64 i = t; i < (i64)SL * Mc; i += NT) {
                    i64 sl = i / Mc, p = i % Mc;
                    Sr[(i64)cur * PS + sl * MX + p] = K_re[kb * PS + sl * MX + p]; Si[(i64)cur * PS + sl * MX + p] = K_im[kb * PS + sl * MX + p];
                }
                for (i64 i = t; i < (i64)12 * Mc; i += NT) { i64 e = i / Mc, p = i % Mc; Stt[(i64)cur * 12 * MX + e * MX + p] = K_st[kb * 12 * MX + e * MX + p]; }
                for (int p = t; p < Mc; p += NT) {
                    Th[(i64)cur * 2 * MX + p] = K_th[kb * 2 * MX + p]; Th[(i64)cur * 2 * MX + MX + p] = K_th[kb * 2 * MX + MX + p];
                    Me[(i64)cur * MX + p] = K_met[kb * MX + p];
                }
                for (int i = t; i < CW && a0 + i < W; i += NT) { Uc[a0 + i] = K_U[kb * CW + i]; Tc[a0 + i] = K_T[kb * CW + i]; }
            END_T
            FOR_T(t)
                if (t == 0) {
                    const i64 kb = (i64)c * NCK + (sh_restore - 1);
                    sh_s = K_i[kb * 3 + 0]; sh_Mcur = (int)K_i[kb * 3 + 1]; sh_moff = K_d[kb * 3 + 1]; sh_mmin = K_d[kb * 3 + 2];
                    sh_restore = 0;
                }
            END_T
        }
        // ------------------------------------------------ G: traceback commit (one thread walks the history ring)
        if (sh_commit) {
            FOR_T(t)
                if (t == 0) {
                    i64 upto = sh_upto; int p = sh_bestp;
                    if (upto > sh_last_commit) {
                        for (i64 tt = sh_s - 1; tt >= sh_last_commit; tt--) {
                            i64 o = ((i64)c * D + (tt % D)) * MX + p;
                            if (tt < upto) out[(i64)c * nsteps + tt] = HL[o];
                            p = (int)HP[o];
                        }
                        sh_last_commit = upto;
                    }
                    sh_commit = 0;
                }
            END_T
        }
        // ------------------------------------------------ H: restart after a loss (fresh search, trellis states unknown)
        if (sh_rs) {
            FOR_T(t)
                if (t == 0) {
                    i64 sn = 12 + ((sh_s - 12) / 828 + 2) * 828;          // start of the segment after next
                    if (sn >= nsteps) { sh_fin = 1; sh_nofinal = 1; }
                    else {
                        const i64 kb = (i64)c * NCK + sh_kback; const int Mc = (int)K_i[kb * 3 + 1];
                        int bp = 0; float bv = 3.4e38f;                    // phase/frequency of the best path before the hard spot
                        for (int p = 0; p < Mc; p++) if (K_met[kb * MX + p] < bv) { bv = K_met[kb * MX + p]; bp = p; }
                        float thv = K_th[kb * 2 * MX + bp], wv = K_th[kb * 2 * MX + MX + bp];
                        const int cur = sh_cur;
                        for (int e = 0; e < 12; e++) Stt[(i64)cur * 12 * MX + e * MX] = 255;
                        Th[(i64)cur * 2 * MX] = thv; Th[(i64)cur * 2 * MX + MX] = wv; Me[(i64)cur * MX] = 0.f;
                        sh_s = sn; sh_Mcur = 1; sh_Mt = Mbase; sh_last_M = Mbase; sh_last_start = -1000000000; sh_boost_until = -1;
                        sh_nck = 0; sh_ck0 = 0; sh_moff += sh_mmin; sh_mmin = 0; sh_bestp = 0; sh_last_commit = sn; sh_nrestart++;
                    }
                    sh_rs = 0;
                }
            END_T
        }
        if (sh_fin || sh_grow) break;
    }
    FOR_T(t)
        if (t == 0) {
            if (sh_fin) {
                if (D > 0 && !sh_nofinal) {
                    int p = sh_bestp;
                    for (i64 tt = sh_s - 1; tt >= sh_last_commit; tt--) {
                        i64 o = ((i64)c * D + (tt % D)) * MX + p;
                        out[(i64)c * nsteps + tt] = HL[o]; p = (int)HP[o];
                    }
                    sh_last_commit = sh_s;
                }
                sh_done = 1;
            }
            cx[0] = sh_s; cx[1] = sh_last_commit; cx[2] = sh_last_start; cx[3] = sh_boost_until; cx[4] = sh_lost; cx[5] = sh_work;
            cx[6] = sh_Mcur; cx[7] = sh_Mt; cx[8] = sh_cur; cx[9] = sh_done; cx[10] = sh_nck; cx[11] = sh_ck0;
            cx[12] = sh_nback; cx[13] = sh_last_M; cx[14] = sh_bestp; cx[15] = sh_grow; cx[16] = sh_nrestart; cxd[0] = sh_moff; cxd[1] = sh_mmin;
        }
    END_T
}

#ifndef GPU
void c_fused(int C, int MX, int Mbase, int NS, int W, i64 nsteps, int D, int adaptive, int CH, float THR, float mu, float mu2, int CW, i64 budget, int grow,
    const i64 *ks, const int *es, const int *lk, const int *fb, const int *combo, const int *w0a,
    const float *zr, const float *zi, const float *kr, const float *ki, const double *syn, const double *rf, const double *sig2,
    float *Ub, u8 *Tb,
    const float *cre, const float *cim, int nct, float tau0, float tmin, float tmax,
    const int *nbr, const int *brl, const int *brm,
    sto *S_re, sto *S_im, u8 *st, float *th, float *met, float *cand, int *sel, u32 *HP, u8 *HL, u8 *out,
    sto *K_re, sto *K_im, u8 *K_st, float *K_th, float *K_met, float *K_U, u8 *K_T, i64 *K_i, double *K_d,
    i64 *ctx, double *ctxd)
{
    for (int c = 0; c < C; c++)
        c_fused_block(c, C, MX, Mbase, NS, W, nsteps, D, adaptive, CH, THR, mu, mu2, CW, budget, grow, ks, es, lk, fb, combo, w0a,
            zr, zi, kr, ki, syn, rf, sig2, Ub, Tb, cre, cim, nct, tau0, tmin, tmax, nbr, brl, brm,
            S_re, S_im, st, th, met, cand, sel, HP, HL, out, K_re, K_im, K_st, K_th, K_met, K_U, K_T, K_i, K_d, ctx, ctxd);
}
#endif
'''
SL, NB = 128, 8
HALF = 1                     # fp16 storage of the per-path pending-sample state (--fp32 turns it off)
FLn = 260416


def log(*a):
    print(*a, flush=True)


def die(msg):
    log(''); log('!!! ' + msg); sys.exit(1)


# ======================================================================= device backends
class GPU:
    name = 'cuda'

    def __init__(self):
        try:
            import cupy as cp
        except Exception as ex:
            die(f'CuPy is not installed or failed to import ({ex.__class__.__name__}: {ex}).\n'
                '    Install it with:  python -m pip install cupy-cuda12x\n'
                '    (RTX 50-series needs CUDA 12.8 or newer support: CuPy 13.4+ and a current NVIDIA driver)')
        self.cp = cp; self.xp = cp
        try:
            dev = cp.cuda.Device(0); props = cp.cuda.runtime.getDeviceProperties(0)
            free, total = cp.cuda.runtime.memGetInfo()
            self.desc = (f'{props["name"].decode()} (compute {props["major"]}.{props["minor"]}, {props["multiProcessorCount"]} SMs, '
                         f'{total / 2**30:.1f} GB, {free / 2**30:.1f} GB free), CUDA runtime {cp.cuda.runtime.runtimeGetVersion()}, '
                         f'driver {cp.cuda.runtime.driverGetVersion()}, CuPy {cp.__version__}')
        except Exception as ex:
            die(f'CuPy imported but no usable GPU was found ({ex}).\n    Check the NVIDIA driver (nvidia-smi should list the card).')
        try:
            self.mod = cp.RawModule(code=KERNEL_SRC, options=('--std=c++14',))
            self.fn = {n: self.mod.get_function(n) for n in ('k_score', 'k_apply', 'k_fupd', 'k_trace')}
            self.fused_fn = {}; self.nt_allowed = (256, 512, 1024); self.variant = 'fast'
            for nt in (256, 512, 1024):          # one block per chain; bigger blocks when there are few chains
                self.fused_fn[nt] = self.build_fused(nt, False)
            self.sms = int(props['multiProcessorCount'])
        except Exception as ex:
            die(f'The CUDA kernels failed to compile ({ex.__class__.__name__}).\n{ex}\n'
                '    Usually this means NVRTC is missing or too old for this GPU. Try:\n'
                '      python -m pip install --upgrade cupy-cuda12x nvidia-cuda-nvrtc-cu12\n'
                '    or install the CUDA Toolkit 12.8+ from NVIDIA, then run again with --selftest.')

    def build_fused(self, nt, simple):
        opts = ('--std=c++14', f'-DNT={nt}', f'-DHALF_S={HALF}') + (('-DSIMPLE_HIST=1',) if simple else ())
        return self.cp.RawModule(code=FUSED_SRC, options=opts).get_function('k_fused')

    def use_plain_histogram(self):
        """Fallback if the warp-aggregated histogram misbehaves on this card: plain shared atomics, 256 threads."""
        self.fused_fn[256] = self.build_fused(256, True); self.nt_allowed = (256,); self.variant = 'plain'

    def launch(self, name, n, spec, args):
        conv = []
        for t, a in zip(spec, args):
            conv.append(a if t == 'p' else {'i': np.int32, 'q': np.int64, 'f': np.float32, 'd': np.float64}[t](a))
        n = int(n)
        if n <= 0: return
        self.fn['k_' + name](((n + 255) // 256,), (256,), tuple(conv))

    def fused(self, nt, C, spec, args):
        conv = []
        for t, a in zip(spec, args):
            conv.append(a if t == 'p' else {'i': np.int32, 'q': np.int64, 'f': np.float32, 'd': np.float64}[t](a))
        self.fused_fn[nt]((int(C),), (nt,), tuple(conv))

    def sync(self):
        self.cp.cuda.Stream.null.synchronize()

    def get(self, a):
        return self.cp.asnumpy(a)


class CPUref:
    """Same kernel source compiled with gcc: a reference implementation used to test the GPU code path."""
    name = 'cpu-reference'

    def __init__(self):
        import ctypes, subprocess, tempfile, hashlib
        self.xp = np; self.ct = ctypes
        h = hashlib.md5(KERNEL_SRC.encode()).hexdigest()[:10]
        d = tempfile.gettempdir(); src = os.path.join(d, f'atsc_k_{h}.c'); so = os.path.join(d, f'atsc_k_{h}.so')
        if not os.path.exists(so):
            open(src, 'w').write(KERNEL_SRC)
            subprocess.check_call(['gcc', '-O2', '-shared', '-fPIC', '-x', 'c', src, '-o', so, '-lm'])
        self.lib = ctypes.CDLL(so); self.desc = 'CPU reference build of the CUDA kernels (gcc)'
        h2 = hashlib.md5((FUSED_SRC + str(HALF)).encode()).hexdigest()[:10]
        src2 = os.path.join(d, f'atsc_f_{h2}.c'); so2 = os.path.join(d, f'atsc_f_{h2}.so')
        if not os.path.exists(so2):
            open(src2, 'w').write(FUSED_SRC)
            subprocess.check_call(['gcc', '-O2', '-shared', '-fPIC', f'-DHALF_S={HALF}', '-x', 'c', src2, '-o', so2, '-lm'])
        self.flib = ctypes.CDLL(so2); self.sms = 36

    def fused(self, nt, C, spec, args):
        ct = self.ct; conv = []
        for t, a in zip(spec, args):
            if t == 'p': conv.append(ct.c_void_p(a.ctypes.data))
            else: conv.append({'i': ct.c_int, 'q': ct.c_longlong, 'f': ct.c_float, 'd': ct.c_double}[t](a))
        self.flib.c_fused(*conv)          # (block size does not change results: every reduction is deterministic)

    def launch(self, name, n, spec, args):
        ct = self.ct; conv = [ct.c_longlong(int(n))]
        for t, a in zip(spec, args):
            if t == 'p': conv.append(ct.c_void_p(a.ctypes.data))
            else: conv.append({'i': ct.c_int, 'q': ct.c_longlong, 'f': ct.c_float, 'd': ct.c_double}[t](a))
        getattr(self.lib, 'c_' + name)(*conv)

    def sync(self):
        pass

    def get(self, a):
        return a


SPEC = dict(score='iiiipp' + 'q' + 'ppp' + 'p' * 18 + 'ifff' + 'ppp',
            apply='iiiipp' + 'q' + 'ppppp' + 'p' * 4 + 'p' * 7 + 'i' + 'p' * 6 + 'ppp' + 'pp' + 'ifff' + 'ppff',
            fupd='ippp' + 'q' + 'pp' + 'i' + 'pppp' + 'pp' + 'ifff',
            trace='iii' + 'ppp' + 'pppp' + 'q')


# ======================================================================= per-field data on the device
def nominal_spacing(fe):
    """Field length in samples, from fields whose two syncs are a normal distance apart."""
    pos, P = fe['pos'], float(fe['P']); sp = np.diff(pos)
    ok = np.abs(sp - P) < 1
    return float(np.median(sp[ok])) if ok.any() else P


def drop_fields(fe):
    """Fields whose next sync comes a little early: samples were lost inside the field (a USB read gap). Decoding
    still works on both sides of the gap: forward from this field's sync, backward from the next one."""
    pos = fe['pos']; Pn = nominal_spacing(fe); sp = np.diff(pos)
    return {f for f in range(len(sp)) if 1 <= Pn - sp[f] <= 3000}


class Fields:
    def __init__(self, dev, A, z, fe, flist, anchor_next=False):
        """anchor_next: place every symbol relative to the NEXT field sync (what the backward search needs). The same
        thing as anchoring at this field's sync, except for fields with a sample drop inside them."""
        xp = dev.xp; self.dev = dev; self.flist = list(flist)
        pos, sgn, rr = fe['pos'], fe['sgn'], float(fe['rr'])
        Pn = nominal_spacing(fe); drops = drop_fields(fe); self.drop = [f in drops for f in self.flist]
        tmin, tmax = float(fe['tmin']), float(fe['tmax'])
        gk = fe['gk']; self.gscale = float(np.abs(np.mean(gk[self.flist])))
        ctab = fe['ctab0'] * self.gscale; tau = fe['tau']
        self.cre = xp.asarray(ctab.real.astype(np.float32)); self.cim = xp.asarray(ctab.imag.astype(np.float32))
        self.nct, self.tau0, self.tmin, self.tmax = len(ctab), float(tau[0]), tmin, tmax
        win = []; p0s = []
        for f in self.flist:
            if f in drops:                       # the sync spacing is short by the lost samples: use the normal rate
                rf = FLn / Pn; p0 = (pos[f + 1] - Pn) if anchor_next else pos[f]
            else:
                rf = FLn / (pos[f + 1] - pos[f]); p0 = pos[f]
            lo = int(np.floor(p0 + (-340 + tmin) / rf)); hi = int(np.ceil(p0 + (FLn + 832 + 340 + tmax) / rf))
            win.append((lo, hi, rf)); p0s.append(p0)
        NS = max(h - l for l, h, _ in win) + 2; self.NS = NS; F = len(self.flist)
        zr = np.zeros((F, NS), np.float32); zi = np.zeros((F, NS), np.float32)
        syn = np.zeros(F); rfa = np.zeros(F)
        for i, (f, (lo, hi, rf)) in enumerate(zip(self.flist, win)):
            seg = z[max(lo, 0):hi]; o = max(lo, 0) - lo
            zr[i, o:o + len(seg)] = seg.real; zi[i, o:o + len(seg)] = seg.imag
            syn[i] = p0s[i] - lo; rfa[i] = rf
        self.zr, self.zi = xp.asarray(zr), xp.asarray(zi)
        self.syn, self.rf = xp.asarray(syn), xp.asarray(rfa)
        self.sig2 = xp.asarray(fe['perr'][self.flist].astype(np.float64))
        self.th0 = np.angle(gk[self.flist]).astype(np.float32)
        self.th0b = np.angle(gk[[min(f + 1, len(gk) - 1) for f in self.flist]]).astype(np.float32)   # at the next field sync
        self.tau = tau; self.syn_h = syn.copy(); self.rf_h = rfa.copy(); self.win = win
        # known symbols (field sync, segment syncs, next field's sync) + pilot -> kv ; undecided variance -> U
        # (all fields at once, on the device)
        L = FLn + 2600
        kn = np.zeros((F, L), np.float32); isk = np.zeros(L, bool)              # index k + 300
        isk[300:300 + 820] = True; isk[300 + FLn:300 + FLn + 820] = True; isk[300 + FLn + 832:300 + FLn + 836] = True
        for d in range(312): isk[300 + 832 * (d + 1):300 + 832 * (d + 1) + 4] = True
        for i, f in enumerate(self.flist):
            fs0 = A.fsync_syms(sgn[f]); fs1 = A.fsync_syms(-sgn[f] if f + 1 >= len(sgn) else sgn[f + 1])
            kn[i, 300:300 + 820] = fs0[:820]; kn[i, 300 + FLn:300 + FLn + 820] = fs1[:820]
            for d in range(312): kn[i, 300 + 832 * (d + 1):300 + 832 * (d + 1) + 4] = [5, -5, -5, 5]
            kn[i, 300 + FLn + 832:300 + FLn + 836] = [5, -5, -5, 5]        # next field's first segment sync
        kn_d = xp.asarray(kn); isk_d = xp.asarray(isk); cre_d = xp.asarray(ctab.real); cim_d = xp.asarray(ctab.imag)
        fi = xp.arange(F)[:, None]
        um = (xp.arange(NS, dtype=np.float64)[None, :] - xp.asarray(syn)[:, None]) * xp.asarray(rfa)[:, None]
        kb = xp.ceil(um - tmax).astype(np.int64)
        akr = xp.zeros((F, NS)); aki = xp.zeros((F, NS)); acu = xp.zeros((F, NS))
        for j in range(int(np.ceil(tmax - tmin)) + 2):
            k = kb + j; u = um - k
            x = (u - tau[0]) * 64; ii = xp.floor(x).astype(np.int64); fr = x - ii
            okc = (ii >= 0) & (ii < len(ctab) - 1) & (u >= tmin) & (u <= tmax); ii = xp.clip(ii, 0, len(ctab) - 2)
            cr = xp.where(okc, (1 - fr) * cre_d[ii] + fr * cre_d[ii + 1], 0.0); ci = xp.where(okc, (1 - fr) * cim_d[ii] + fr * cim_d[ii + 1], 0.0)
            idx = xp.clip(k + 300, 0, L - 1); known = (k + 300 >= 0) & (k + 300 < L) & isk_d[idx]
            v = 1.25 + xp.where(known, kn_d[fi, idx], 0.0)
            akr += cr * v; aki += ci * v; acu += xp.where(known, 0.0, 21.0 * (cr * cr + ci * ci))
        self.kr = akr.astype(np.float32); self.ki = aki.astype(np.float32); self.U0 = acu.astype(np.float32)
        del um, kb, akr, aki, acu
        self.U = self.U0; self.touched = None      # (legacy per-step path makes its own copies)

    def reset(self):
        self.U = self.U0.copy(); self.touched = self.dev.xp.zeros(self.U0.shape, np.uint8)


K0B = FLn + 819        # backward symbol index k' = K0B - k: the next field's sync becomes k' = 0..819, like a field start


def reverse_fields(FD, dev):
    """The same fields, time-reversed: decoding them runs backwards from the next field's sync (k' = K0B - k). Samples
    are re-indexed m' = NS-1-m, so the channel response becomes c'(u) = c(-u); nothing else about the model changes."""
    from types import SimpleNamespace
    xp = dev.xp; NS = FD.NS
    R = SimpleNamespace(dev=dev, flist=FD.flist, NS=NS)
    for k in ('zr', 'zi', 'kr', 'ki', 'U0'):
        setattr(R, k, xp.ascontiguousarray(getattr(FD, k)[:, ::-1]))
    syn = NS - 1 - FD.syn_h - K0B / FD.rf_h
    R.syn = xp.asarray(syn); R.rf = FD.rf; R.sig2 = FD.sig2; R.th0 = FD.th0b
    R.cre = xp.ascontiguousarray(FD.cre[::-1]); R.cim = xp.ascontiguousarray(FD.cim[::-1])
    R.nct = FD.nct; R.tau0 = -(FD.tau0 + (FD.nct - 1) / 64.0); R.tmin = -FD.tmax; R.tmax = -FD.tmin
    return R


def build_steps_rev(A, dev):
    """Backward steps: the 12 precode symbols first (the last 12 of segment 312, decided together with their copies at the
    end of the next field's sync), then every data symbol from the end of the field back to segment 1."""
    ks, es, lk, fk = [], [], [], []
    for i in range(12):
        k = FLn - 1 - i; ks.append(K0B - k); es.append(int(A.ENC[11, 831 - i])); lk.append(1); fk.append(k)
    for D in range(312, 0, -1):
        for j in range(831, 3, -1):
            if D == 312 and j >= 820: continue
            k = 832 * D + j; ks.append(K0B - k); es.append(int(A.ENC[(D - 1) % 12, j])); lk.append(0); fk.append(k)
    h = (np.array(ks, np.int64), np.array(es, np.int32), np.array(lk, np.int32))
    return h, tuple(dev.xp.asarray(v) for v in h), np.array(fk, np.int64)


def build_steps(A, dev):
    ks, es, lk = [], [], []
    for i in range(12): ks.append(820 + i); es.append(int(A.ENC[11, 820 + i])); lk.append(1)
    for d in range(312):
        for j in range(4, 832): ks.append(832 * (d + 1) + j); es.append(int(A.ENC[d % 12, j])); lk.append(0)
    h = (np.array(ks, np.int64), np.array(es, np.int32), np.array(lk, np.int32))
    return h, tuple(dev.xp.asarray(v) for v in h)


def dfa_table(A):
    """Set-of-states branches: from a set of possible trellis states, each output level leads to the set of states
    consistent with it. Exact (never drops the true state), at most 8 branches, works when the state is unknown."""
    nbr = np.zeros(256, np.int64); bl = np.zeros((256, 32), np.int64); bm = np.zeros((256, 32), np.int64)
    for mask in range(256):
        j = 0
        for lv in range(8):
            nm = 0
            for s_ in range(8):
                if mask >> s_ & 1:
                    for d in range(4):
                        if A.OUT[s_ * 4 + d] == lv: nm |= 1 << int(A.NEXT[s_ * 4 + d])
            if nm: bl[mask, j] = lv; bm[mask, j] = nm; j += 1
        nbr[mask] = j
    return nbr, bl, bm


def rev_dfa_table(A, restrict=0xFF):
    """Backward (time-reversed) set-of-states branches. The mask is the set of trellis states that can follow the symbol
    being decided (given everything decided later); a level leads to the set of states that can precede it."""
    nbr = np.zeros(256, np.int64); bl = np.zeros((256, 32), np.int64); bm = np.zeros((256, 32), np.int64)
    for mask0 in range(256):
        mask = mask0 & restrict; j = 0
        for lv in range(8):
            pm = 0
            for s_ in range(8):
                for d in range(4):
                    if A.OUT[s_ * 4 + d] == lv and (mask >> int(A.NEXT[s_ * 4 + d])) & 1: pm |= 1 << s_
            if pm: bl[mask0, j] = lv; bm[mask0, j] = pm; j += 1
        nbr[mask0] = j
    return nbr, bl, bm


def tables(A, dev, dfa=True, backward=False):
    """[ordinary steps, lock steps with parity 0, lock steps with parity 1]. Forward default: set-of-states tables for
    ordinary steps (identical to the old single-state table whenever the state is known) + the old parity tables."""
    xp = dev.xp
    if backward:    # lock parity = low bit of the state right after the precode symbol (same bits as the next field's lock)
        tbs = [rev_dfa_table(A), rev_dfa_table(A, 0x55), rev_dfa_table(A, 0xAA)]
    else:
        tbs = [dfa_table(A)] * 3 if dfa else [dfa_table(A), A.TBP[0], A.TBP[1]]
    nbr = np.concatenate([t[0] for t in tbs]).astype(np.int32)
    brl = np.concatenate([t[1] for t in tbs]).astype(np.int32).ravel()
    brm = np.concatenate([t[2] for t in tbs]).astype(np.int32).ravel()
    return xp.asarray(nbr), xp.asarray(brl), xp.asarray(brm)


CH, THR, MU, MU2 = 416, 0.5, 0.03, 0.0
LOCK_K1 = 192          # hypotheses kept after the cheap first lock round (0 = old single round)


def run_search(dev, FD, TBL, STP, chain_field, chain_combo, nsteps, MX, Mbase, adaptive=False, D=0, progress=0, tag=''):
    """Batched M-algorithm. Every chain sits at its own step, so it can be rolled back and given more paths alone.
    Returns best metric per chain, committed levels (C x nsteps, 255 = not decoded) and per-chain event info."""
    xp = dev.xp; C = len(chain_field); (ks_h, es_h, lk_h), (ks_d, es_d, lk_d) = STP
    cf = np.asarray(chain_field, np.int32)
    fb = xp.asarray(cf); combo = xp.asarray(np.asarray(chain_combo, np.int32))
    S = [xp.zeros((C, SL, MX), np.float32) for _ in range(4)]
    st = [xp.full((C, 12, MX), 255, np.uint8), xp.full((C, 12, MX), 255, np.uint8)]
    th0 = np.zeros((C, 2, MX), np.float32); th0[:, 0, :] = FD.th0[cf][:, None]
    th = [xp.asarray(th0), xp.zeros((C, 2, MX), np.float32)]
    met = [xp.zeros((C, MX), np.float64), xp.zeros((C, MX), np.float64)]
    cand = xp.zeros((C, MX * NB), np.float64)
    uf, first = np.unique(cf, return_index=True)
    ufields = xp.asarray(uf.astype(np.int32)); rep = xp.asarray(first.astype(np.int32)); nfu = len(uf)
    nbr, brl, brm = TBL
    FD.reset()
    s_h = np.zeros(C, np.int64); Mcur_h = np.ones(C, np.int32); Mt_h = np.full(C, Mbase, np.int32)
    HP = xp.zeros((max(D, 1), C, MX), np.uint16); HL = xp.zeros((max(D, 1), C, MX), np.uint8)
    out = xp.full((C, nsteps), 255, np.uint8) if D else None
    last_commit = np.zeros(C, np.int64)
    ck = [[] for _ in range(C)]; boost_until = np.full(C, -1, np.int64); last_start = np.full(C, -10 ** 9, np.int64)
    last_M = np.full(C, Mbase, np.int64); nback = np.zeros(C, np.int64); lost_at = np.full(C, -1, np.int64)
    work = 0; it = 0; cur = 0; t0 = time.time(); syn_h = dev.get(FD.syn); rf_h = dev.get(FD.rf)
    common = (FD.zr, FD.zi, FD.kr, FD.ki)

    def masked_best(m_):
        q = xp.arange(MX)[None, :] < xp.asarray(Mcur_h)[:, None]
        mm = xp.where(q, m_, xp.inf); return mm.min(axis=1), mm.argmin(axis=1).astype(np.int32)

    def trace(chains, upto):
        sdone = np.array(s_h); cupto = np.array(last_commit); rlo = np.array(last_commit)
        for c in chains: cupto[c] = upto[c]
        _, best = masked_best(met[cur])
        dev.launch('trace', C, SPEC['trace'], (C, MX, D, xp.asarray(sdone), xp.asarray(cupto), xp.asarray(rlo), best, HP, HL, out, nsteps))
        for c in chains: last_commit[c] = max(last_commit[c], upto[c])
    while True:
        active = s_h < nsteps
        if not active.any(): break
        sidx = np.minimum(s_h, nsteps - 1)
        nb_h = np.where(lk_h[sidx] == 1, 8, 4).astype(np.int32)
        ML = int(Mcur_h[active].max())
        s_d = xp.asarray(s_h); Mc_d = xp.asarray(Mcur_h)
        dev.launch('score', C * ML, SPEC['score'],
                   (C, MX, ML, FD.NS, s_d, Mc_d, nsteps, ks_d, es_d, lk_d, S[2 * cur], S[2 * cur + 1], st[cur], th[cur], met[cur], fb, combo)
                   + common + (FD.U, FD.touched, FD.syn, FD.rf, FD.sig2, FD.cre, FD.cim, FD.nct, FD.tau0, FD.tmin, FD.tmax, nbr, brl, cand))
        Mnew_h = np.where(active, np.minimum(Mt_h, Mcur_h * nb_h), Mcur_h).astype(np.int32)
        MLn = int(Mnew_h[active].max()); work += int(Mcur_h[active].sum())
        cv = cand.reshape(C, MX * NB)[:, :ML * NB]
        idx = xp.argsort(cv, axis=1)[:, :MLn] if ML * NB > MLn else xp.broadcast_to(xp.arange(MLn), (C, MLn))
        Mn_d = xp.asarray(Mnew_h)
        idx = xp.where(xp.arange(MLn)[None, :] < Mn_d[:, None], idx, 1 << 30)
        sel = xp.ascontiguousarray(xp.sort(idx, axis=1).astype(np.int32))
        nxt = 1 - cur
        dev.launch('apply', C * MLn, SPEC['apply'],
                   (C, MX, MLn, FD.NS, s_d, Mn_d, nsteps, ks_d, es_d, lk_d, sel, cand, S[2 * cur], S[2 * cur + 1], st[cur], th[cur],
                    S[2 * nxt], S[2 * nxt + 1], st[nxt], th[nxt], met[nxt], HP, HL, D, fb, combo) + common
                   + (FD.touched, FD.syn, FD.rf, FD.cre, FD.cim, FD.nct, FD.tau0, FD.tmin, FD.tmax, brl, brm, MU, MU2))
        dev.launch('fupd', nfu * 256, SPEC['fupd'],
                   (nfu, ufields, rep, s_d, nsteps, ks_d, lk_d, FD.NS, FD.U, FD.touched, FD.syn, FD.rf, FD.cre, FD.cim, FD.nct, FD.tau0, FD.tmin, FD.tmax))
        cur = nxt; Mcur_h = Mnew_h; s_h = s_h + active; it += 1
        if adaptive:
            hit = np.nonzero(active & (s_h % CH == 0))[0]
            if len(hit):
                bm, _ = masked_best(met[cur]); bm = dev.get(bm)
                for c in hit:
                    f = cf[c]; k = int(ks_h[min(s_h[c], nsteps - 1)])
                    a_ = max(int(np.ceil(syn_h[f] + (k + FD.tmin) / rf_h[f])) - 400, 0); b_ = min(a_ + 1200, FD.NS)
                    Mc = int(Mcur_h[c])
                    ck[c].append((int(s_h[c]), Mc, S[2 * cur][c, :, :Mc].copy(), S[2 * cur + 1][c, :, :Mc].copy(), st[cur][c, :, :Mc].copy(),
                                  th[cur][c, :, :Mc].copy(), met[cur][c, :Mc].copy(), a_, FD.U[f, a_:b_].copy(), FD.touched[f, a_:b_].copy(), float(bm[c])))
                    if len(ck[c]) > 4: ck[c].pop(0)
                    if len(ck[c]) < 3: continue
                    slope = (ck[c][-1][10] - ck[c][-2][10]) / CH
                    i0 = ck[c][-3][0]
                    nextM = last_M[c] * 4 if i0 <= last_start[c] + 2 * CH else max(int(Mt_h[c]), Mbase) * 4
                    if slope > THR and i0 >= last_commit[c]:
                        if nextM > MX:                                   # cannot recover: give up on the rest of this field
                            lost_at[c] = i0
                            if D: trace([c], {c: max(i0 - CH, int(last_commit[c]))})
                            s_h[c] = nsteps; continue
                        last_start[c], last_M[c] = i0, nextM
                        s0, Mc0, sr, si, stt, tht, mt, a0, Uw, Tw, _ = ck[c][-3]
                        S[2 * cur][c, :, :Mc0] = sr; S[2 * cur + 1][c, :, :Mc0] = si; st[cur][c, :, :Mc0] = stt
                        th[cur][c, :, :Mc0] = tht; met[cur][c, :Mc0] = mt
                        FD.U[f, a0:a0 + Uw.shape[0]] = Uw; FD.touched[f, a0:a0 + Tw.shape[0]] = Tw
                        s_h[c] = s0; Mcur_h[c] = Mc0; Mt_h[c] = nextM; boost_until[c] = s0 + 2 * CH; nback[c] += 1
                        ck[c] = ck[c][:-2]
                    elif s_h[c] >= boost_until[c]:
                        Mt_h[c] = Mbase
        if D and it % 128 == 0:
            upto = {c: int(s_h[c] - 896) for c in range(C) if s_h[c] < nsteps and s_h[c] - 896 > last_commit[c]}
            if upto: trace(list(upto), upto)
        if progress and it % progress == 0:
            dev.sync(); el = time.time() - t0; done = float(np.mean(np.minimum(s_h, nsteps))) / nsteps
            log(f'      {tag}{100 * done:5.1f}%  {el:6.0f}s elapsed, ~{el / max(done, 1e-6) * (1 - done):5.0f}s left, '
                f'{work / el:,.0f} path-steps/s, rollbacks {int(nback.sum())}, lost {int((lost_at >= 0).sum())}, '
                f'paths now {int(Mcur_h[s_h < nsteps].sum()) if (s_h < nsteps).any() else 0:,}')
    dev.sync()
    bm, _ = masked_best(met[cur]); bm = dev.get(bm)
    lev = None
    if D:
        upto = {c: nsteps for c in range(C) if lost_at[c] < 0}
        if upto: trace(list(upto), upto)
        lev = dev.get(out)
    return bm, lev, dict(nback=nback, lost_at=lost_at, work=work)


def acquire_all(dev, FD, TBL, STP):
    """Pass 1: all 4096 parity combos of a field at once (256 paths, 200 symbols). Pass 2: best 12 (2048 paths, 500)."""
    t0 = time.time(); top = {}
    for i in range(len(FD.flist)):
        bm, _, _ = run_search(dev, FD, TBL, STP, [i] * 4096, np.arange(4096), 200, 256, 256)
        top[i] = np.argsort(bm)[:12]
    res = {}; keys = list(top)
    for g0 in range(0, len(keys), 16):
        grp = keys[g0:g0 + 16]; cf, cc = [], []
        for i in grp: cf += [i] * 12; cc += list(top[i])
        bm2, _, _ = run_search(dev, FD, TBL, STP, cf, cc, 500, 2048, 2048)
        for n_, i in enumerate(grp):
            v = bm2[n_ * 12:(n_ + 1) * 12]; o = np.argsort(v)
            res[i] = (int(cc[n_ * 12 + o[0]]), float(v[o[1]] - v[o[0]]))
    return res, time.time() - t0


# ======================================================================= fused whole-GPU search
# One thread block per chain runs every step inside the kernel. The kernel stops after `budget` steps and keeps its
# state in device memory, so it is relaunched in ~0.25 s slices (no Windows display-driver timeout, live progress).
FSPEC = 'iiiiiqiiifffiqi' + 'p' * 6 + 'p' * 7 + 'pp' + 'ppifff' + 'ppp' + 'p' * 10 + 'p' * 9 + 'pp'
NCK, NCTX = 4, 20
ADAPT = 1                     # 1 = rollback/escalate; |2 = experimental restart after a loss
GROWABLE = ('S_re', 'S_im', 'st', 'th', 'met', 'HP', 'HL', 'K_re', 'K_im', 'K_st', 'K_th', 'K_met')   # last axis = path


def chain_bytes(MX, D, adaptive, W, nsteps, CW=1200):
    sb = 2 if HALF else 4
    b = MX * (2 * 2 * SL * sb + 2 * 12 + 2 * 2 * 4 + 2 * 4 + NB * 4 + 4) + W * 5 + NCTX * 8 + 64
    if D: b += D * MX * 5 + nsteps
    if adaptive: b += NCK * (MX * (2 * SL * sb + 12 + 2 * 4 + 4) + CW * 5 + 48)
    return b


def free_bytes(dev):
    if dev.name != 'cuda': return 3 * 2 ** 30
    dev.cp.get_default_memory_pool().free_all_blocks()
    return dev.cp.cuda.runtime.memGetInfo()[0]


class Arena:
    """Device memory for C chains of up to MX paths each (one thread block per chain in k_fused)."""

    def __init__(self, dev, FD, C, MX, Mbase, nsteps, adaptive, D, W):
        xp = dev.xp; self.dev, self.FD, self.C, self.MX, self.Mbase, self.nsteps = dev, FD, C, MX, Mbase, nsteps
        self.adaptive, self.D, self.W, self.CW = adaptive, D, W, min(1200, W)
        f32, u8 = np.float32, np.uint8; sdt = np.float16 if HALF else f32
        z = lambda shape, dt: xp.zeros(shape, dt)
        one = lambda dt: xp.zeros(1, dt)
        a = dict(S_re=z((C, 2, SL, MX), sdt), S_im=z((C, 2, SL, MX), sdt), st=xp.full((C, 2, 12, MX), 255, u8),
                 th=z((C, 2, 2, MX), f32), met=z((C, 2, MX), f32), cand=xp.empty((C, MX * NB), f32), sel=xp.empty((C, MX), np.int32))
        if D: a.update(HP=xp.empty((C, D, MX), np.uint32), HL=xp.empty((C, D, MX), u8), out=xp.full((C, nsteps), 255, u8))
        else: a.update(HP=one(np.uint32), HL=one(u8), out=one(u8))
        CW = self.CW
        if adaptive:
            a.update(K_re=xp.empty((C, NCK, SL, MX), sdt), K_im=xp.empty((C, NCK, SL, MX), sdt), K_st=xp.empty((C, NCK, 12, MX), u8),
                     K_th=xp.empty((C, NCK, 2, MX), f32), K_met=xp.empty((C, NCK, MX), f32), K_U=xp.empty((C, NCK, CW), f32),
                     K_T=xp.empty((C, NCK, CW), u8), K_i=z((C, NCK, 3), np.int64), K_d=z((C, NCK, 3), np.float64))
        else:
            a.update(K_re=one(sdt), K_im=one(sdt), K_st=one(u8), K_th=one(f32), K_met=one(f32), K_U=one(f32), K_T=one(u8),
                     K_i=one(np.int64), K_d=one(np.float64))
        a.update(Ub=z((C, W), f32), Tb=z((C, W), u8), ctx=z((C, NCTX), np.int64), ctxd=z((C, 2), np.float64),
                 fb=z(C, np.int32), combo=z(C, np.int32), w0=z(C, np.int32))
        self.a = a

    def init_chains(self, cf, combos, w0, start=None):
        """Fresh chains: one path, field phase from the front end, undecided-symbol variance from the field model."""
        xp = self.dev.xp; a = self.a; FD = self.FD; n = len(cf); C = self.C
        a['fb'][:n] = xp.asarray(np.asarray(cf, np.int32)); a['combo'][:n] = xp.asarray(np.asarray(combos, np.int32))
        a['w0'][:n] = xp.asarray(np.asarray(w0, np.int32))
        if n < C: a['fb'][n:] = a['fb'][0]; a['w0'][n:] = a['w0'][0]
        th0 = np.zeros((C, 2), np.float32); th0[:n, 0] = FD.th0[np.asarray(cf)]
        a['th'][:, 0, :, 0] = xp.asarray(th0)
        idx = a['w0'][:, None].astype(np.int64) + xp.arange(self.W, dtype=np.int64)[None, :]
        ok = (idx >= 0) & (idx < FD.NS)
        a['Ub'][...] = xp.where(ok, FD.U0[a['fb'][:, None], xp.clip(idx, 0, FD.NS - 1)], 0).astype(np.float32); del idx, ok
        cx = np.zeros((C, NCTX), np.int64)
        cx[:, 2] = -10 ** 9; cx[:, 3] = -1; cx[:, 4] = -1; cx[:, 6] = 1; cx[:, 7] = self.Mbase; cx[:, 13] = self.Mbase
        if start is not None: cx[:n, 0] = np.asarray(start); cx[:n, 1] = np.asarray(start)   # 12 = skip the lock steps
        cx[n:, 9] = 1                                     # padding chains: already done
        a['ctx'][...] = xp.asarray(cx)

    def extract(self, i):
        """Full state of chain i (host copy) for moving it to a bigger arena."""
        g = self.dev.get
        return {k: g(v[i]) for k, v in self.a.items() if k not in ('cand', 'sel') and v.shape[0] == self.C}

    def insert(self, j, st):
        xp = self.dev.xp
        for k, v in st.items():
            if k in GROWABLE: self.a[k][j, ..., :v.shape[-1]] = xp.asarray(v)
            else: self.a[k][j] = xp.asarray(v)

    def run(self, grow=False, tag='', progress=True, target=0.25, stats=None):
        dev, FD, a = self.dev, self.FD, self.a
        (ks_h, es_h, lk_h), (ks_d, es_d, lk_d) = FD.STP[:2]; nbr, brl, brm = FD.TBL
        # threads per chain: few chains -> big blocks (more memory requests in flight per chain)
        sms = getattr(dev, 'sms', 36)
        self.nt = 256 if (dev.name != 'cuda' or self.MX <= 512 or self.C > 2 * sms) else (512 if self.C > sms else 1024)
        if getattr(self, 'force_nt', None): self.nt = self.force_nt
        if self.nt not in getattr(dev, 'nt_allowed', (256, 512, 1024)): self.nt = 256
        budget = 64 * self.Mbase if dev.name == 'cuda' else 1024 * self.Mbase     # path-steps per block per launch
        t0 = time.time(); tlast = t0; nl = 0; nsteps = self.nsteps
        while True:
            args = (self.C, self.MX, self.Mbase, FD.NS, self.W, nsteps, self.D, int(self.adaptive), CH, THR, MU, MU2, self.CW, budget, int(grow),
                    ks_d, es_d, lk_d, a['fb'], a['combo'], a['w0'], FD.zr, FD.zi, FD.kr, FD.ki, FD.syn, FD.rf, FD.sig2, a['Ub'], a['Tb'],
                    FD.cre, FD.cim, FD.nct, FD.tau0, FD.tmin, FD.tmax, nbr, brl, brm,
                    a['S_re'], a['S_im'], a['st'], a['th'], a['met'], a['cand'], a['sel'], a['HP'], a['HL'], a['out'],
                    a['K_re'], a['K_im'], a['K_st'], a['K_th'], a['K_met'], a['K_U'], a['K_T'], a['K_i'], a['K_d'], a['ctx'], a['ctxd'])
            tl = time.time(); dev.fused(self.nt, self.C, FSPEC, args); dev.sync(); dt = time.time() - tl; nl += 1
            cx = dev.get(a['ctx'])
            if ((cx[:, 9] == 1) | (cx[:, 15] == 1)).all(): break
            if dev.name == 'cuda':                     # keep each launch near `target` seconds (Windows kills kernels > ~2 s)
                budget = int(np.clip(budget * min(4.0, target / max(dt, 1e-4)), 8 * self.Mbase, 1 << 40))
            now = time.time()
            if progress and now - tlast > 3.0:
                tlast = now; el = now - t0; done = float(np.mean(np.minimum(cx[:, 0], nsteps))) / nsteps
                act = (cx[:, 9] == 0) & (cx[:, 15] == 0)
                log(f'      {tag}{100 * done:5.1f}%  {el:5.0f}s elapsed, ~{el / max(done, 1e-6) * (1 - done):5.0f}s left, '
                    f'{cx[:, 5].sum() / el / 1e6:,.1f}M path-steps/s, rollbacks {int(cx[:, 12].sum())}, '
                    f'need more paths {int((cx[:, 15] == 1).sum())}, lost {int((cx[:, 4] >= 0).sum())}, '
                    f'paths now {int(cx[act, 6].sum()):,}')
        self.cx = cx; self.seconds = time.time() - t0; self.launches = nl
        return cx

    def free(self):
        self.a = None
        if self.dev.name == 'cuda': self.dev.cp.get_default_memory_pool().free_all_blocks()


def run_fused(dev, FD, chain_field, chain_combo, nsteps, MX, Mbase, w0, W):
    """Non-adaptive search (lock): returns the best metric of every chain."""
    ar = Arena(dev, FD, len(chain_field), MX, Mbase, nsteps, False, 0, W)
    ar.init_chains(chain_field, chain_combo, w0); ar.run(progress=False)
    best = dev.get(ar.a['ctxd']).sum(axis=1); ar.free(); return best


def kernel_check(dev, FD, field, steps=1500):
    """The fast GPU-only code (warp-aggregated radix histogram, 512/1024-thread blocks) against the plain shared-atomic
    histogram, on this card, same data: the kept paths and metrics must come out identical. Falls back to the plain
    kernel if not. Also measures the time per decoded symbol (one chain = one field)."""
    if dev.name != 'cuda': return None
    syn = dev.get(FD.syn); rf = dev.get(FD.rf); ks_h = FD.STP[0][0]
    C = 8; cf = np.full(C, field, np.int32); cc = (np.arange(C, dtype=np.int32) * 523) % 4096
    w0 = np.floor(syn[cf] + (-250 + FD.tmin) / rf[cf]).astype(np.int32)
    W = int(np.ceil((ks_h[steps - 1] + 250 + FD.tmax + 250 - FD.tmin) / rf.min())) + 8

    def one(nt, plain):
        keep = dev.fused_fn.get(nt)
        if plain: dev.fused_fn[nt] = dev.build_fused(nt, True)
        try:
            out = []
            for rep_ in range(2):                    # 2nd run is timed (the 1st includes one-time launch setup)
                ar = Arena(dev, FD, C, 2048, 2048, steps, False, 0, W); ar.init_chains(cf, cc, w0); ar.force_nt = nt
                t = time.time(); ar.run(progress=False); dt = time.time() - t
                out = [dev.get(ar.a['ctxd']).sum(axis=1), dt]; ar.free()
            return out
        finally:
            if plain: dev.fused_fn[nt] = keep

    ref = one(256, True); res = {nt: one(nt, False) for nt in (256, 512, 1024)}
    same = lambda x, y: bool(np.all(np.isfinite(x[0])) and np.allclose(x[0], y[0], rtol=1e-5, atol=1e-3))
    ok = {nt: same(res[nt], ref) for nt in res}
    us = {nt: 1e6 * res[nt][1] / steps for nt in res}
    log(f'      kernel check: fast kernel vs plain kernel on this card: '
        + ', '.join(f'{nt} threads {"identical" if ok[nt] else "DIFFERENT"}' for nt in res)
        + '; time per symbol (2048 paths): ' + ', '.join(f'{us[nt]:.0f} us @ {nt}' for nt in res) + f' (plain {1e6 * ref[1] / steps:.0f} us)')
    good = [nt for nt in (256, 512, 1024) if ok[nt]]
    plain_us = 1e6 * ref[1] / steps
    if not ok[256]:
        dev.use_plain_histogram(); log('      -> using the plain kernel (slower, known-good) for this run')
    elif plain_us < min(us[nt] for nt in good):
        dev.use_plain_histogram(); log('      -> the plain kernel is faster on this card: using it')
    else:
        dev.nt_allowed = tuple(good)
    dev.us_per_symbol = min([us[nt] for nt in good] + [plain_us])
    return dict(ok={str(k): v for k, v in ok.items()}, us_per_symbol={str(k): round(v, 1) for k, v in us.items()},
                plain_us=round(1e6 * ref[1] / steps, 1), variant=dev.variant)


def acquire_fused(dev, FD, fields):
    """Lock: pass 1 tries all 4096 precode-parity combos per field (512 paths, 120 symbols); pass 2 re-scores the best
    12 per field (2048 paths, 500 symbols). Margin = 2nd best - best metric. (256 paths in pass 1 often lost the true
    hypothesis's own path, so whether a field locked was partly luck.)"""
    t0 = time.time(); ks_h = FD.STP[0][0]
    syn = dev.get(FD.syn); rf = dev.get(FD.rf)

    def win(fl, nsteps):
        w0 = np.floor(syn[fl] + (-250 + FD.tmin) / rf[fl]).astype(np.int32)
        W = int(np.ceil((ks_h[nsteps - 1] + 250 + FD.tmax + 250 - FD.tmin) / rf.min())) + 8
        return w0, W
    top = {}
    # pass 1a: all 4096 hypotheses, cheap (128 paths, 60 symbols) -> keep the best K1; pass 1b: those at 512 x 120
    stages = [(4096, 128, 60, LOCK_K1), (LOCK_K1, 512, 120, 12)] if LOCK_K1 else [(4096, 512, 120, 12)]
    cand = {i: np.arange(4096) for i in fields}
    for nh, P1M, P1S, keep in stages:
        _, W1 = win(np.asarray(fields[:1]), P1S)
        G = int(max(1, min(len(fields), 0.6 * free_bytes(dev) // (nh * chain_bytes(P1M, 0, False, W1, P1S)))))
        for g0 in range(0, len(fields), G):
            grp = fields[g0:g0 + G]; cf = np.repeat(np.asarray(grp, np.int32), nh); cc = np.concatenate([cand[i] for i in grp])
            w0, W = win(cf, P1S)
            bm = run_fused(dev, FD, cf, cc, P1S, P1M, P1M, w0, W)
            for n_, i in enumerate(grp): cand[i] = cand[i][np.argsort(bm[n_ * nh:(n_ + 1) * nh], kind='stable')[:keep]]
        log(f'      lock pass 1 ({nh} parity hypotheses x {P1M} paths x {P1S} symbols, {len(fields)} fields)  ({time.time() - t0:.1f}s)')
    top = cand
    cf, cc = [], []
    for i in fields: cf += [i] * 12; cc += list(top[i])
    cf = np.asarray(cf, np.int32); cc = np.asarray(cc, np.int32); w0, W = win(cf, 500)
    G = int(max(12, (0.6 * free_bytes(dev) // chain_bytes(2048, 0, False, W, 500)) // 12 * 12))
    bm2 = np.zeros(len(cf))
    for g0 in range(0, len(cf), G):
        sl = slice(g0, g0 + G)
        bm2[sl] = run_fused(dev, FD, cf[sl], cc[sl], 500, 2048, 2048, w0[sl], W)
    log(f'      lock pass 2 (best 12 per field, 2048 paths): done  ({time.time() - t0:.1f}s)')
    res = {}
    for n_, i in enumerate(fields):
        v = bm2[n_ * 12:(n_ + 1) * 12]; o = np.argsort(v)
        res[i] = (int(cc[n_ * 12 + o[0]]), float(v[o[1]] - v[o[0]]))
    return res, time.time() - t0


def decode_fused(dev, FD, idx, combos, nsteps, M, MX1, MX, D, starts=None):
    """Pass A: every chain with up to MX1 paths (as many chains per arena as fit). A chain that needs more pauses at
    its rollback point; pass B moves it (whole state) into an arena with up to MX paths and resumes it there."""
    n = len(idx); lev = np.full((n, nsteps), 255, np.uint8); cxs = np.zeros((n, NCTX), np.int64)
    t0 = time.time(); W = FD.NS; w0 = np.zeros(n, np.int32); grow = MX > MX1
    starts = np.zeros(n, np.int64) if starts is None else np.asarray(starts, np.int64)
    perA = chain_bytes(MX1, D, True, W, nsteps); BA = int(max(1, min(n, 0.8 * free_bytes(dev) // perA)))
    log(f'      pass A: {n} fields, up to {MX1} paths, {BA} fields per arena ({perA / 2**20:.0f} MB each)')
    moved = []
    for b0 in range(0, n, BA):
        sl = np.arange(b0, min(n, b0 + BA))
        ar = Arena(dev, FD, len(sl), MX1, M, nsteps, ADAPT, D, W); ar.init_chains(idx[sl], combos[sl], w0[sl], starts[sl])
        cx = ar.run(grow=grow, tag='pass A ')
        for j, i in enumerate(sl):
            if cx[j, 15] == 1: moved.append((i, ar.extract(j)))
            else: lev[i] = dev.get(ar.a['out'][j]); cxs[i] = cx[j]
        ar.free()
    tA = time.time() - t0
    log(f'      pass A done in {tA:.1f}s: {n - len(moved)} fields finished, {len(moved)} need more than {MX1} paths')
    tB = 0.0
    if moved:
        t1 = time.time()
        perB = chain_bytes(MX, D, True, W, nsteps); BB = int(max(1, min(len(moved), 0.8 * free_bytes(dev) // perB)))
        log(f'      pass B: {len(moved)} fields continue from their hard spot with up to {MX} paths, {BB} per arena ({perB / 2**20:.0f} MB each)')
        for b0 in range(0, len(moved), BB):
            grp = moved[b0:b0 + BB]
            ar = Arena(dev, FD, len(grp), MX, M, nsteps, ADAPT, D, W)
            ar.init_chains([idx[i] for i, _ in grp], [combos[i] for i, _ in grp], [0] * len(grp))
            for j, (i, st) in enumerate(grp): ar.insert(j, st)
            cx = ar.run(grow=False, tag='pass B ')
            for j, (i, _) in enumerate(grp): lev[i] = dev.get(ar.a['out'][j]); cxs[i] = cx[j]
            ar.free()
        tB = time.time() - t1
        log(f'      pass B done in {tB:.1f}s: {int((cxs[[i for i, _ in moved], 4] >= 0).sum())} of them lost lock somewhere (and restarted after it)')
    return lev, dict(nback=cxs[:, 12].copy(), lost_at=cxs[:, 4].copy(), restarts=cxs[:, 16].copy(), work=int(cxs[:, 5].sum()), seconds=time.time() - t0,
                     tA=tA, tB=tB, nmoved=len(moved))


def merge_levels(lf, lb_fwd):
    """Forward and backward decisions in forward step order (255 = not decided). Where both decided and disagree, the
    symbol becomes unknown (Reed-Solomon then treats the byte as an erasure)."""
    both = (lf < 8) & (lb_fwd < 8)
    out = np.where(lf < 8, lf, lb_fwd).astype(np.uint8)
    out[both & (lf != lb_fwd)] = 255
    return out, int((both & (lf != lb_fwd)).sum())


_BEK = None


def backend_fast(A, DIB, nfields, ts_path, max_erasures=16):
    """Bytes from dibits, 52-way convolutional deinterleaver, Reed-Solomon (207,187), derandomizer -> transport stream.
    Same mapping as atsc_dec.backend, compiled; packets with up to `max_erasures` unknown bytes are decoded with those
    bytes marked as erasures (keeps 4 parity bytes for error detection). Clean packets are checked by syndromes only."""
    global _BEK
    import numba as nb, reedsolo
    if _BEK is None:
        @nb.njit(cache=False)
        def deint(DIB, BYT, SHF, nseg):
            by = np.zeros(nseg * 207, np.int64); kn = np.zeros(nseg * 207, np.int64)
            for d in range(nseg):
                g = d // 12; sgi = d % 12
                for j in range(4, 832):
                    v = DIB[d, j]
                    if v >= 0:
                        bi = g * 12 * 207 + BYT[sgi, j]
                        if bi < nseg * 207:
                            by[bi] |= np.int64(v) << SHF[sgi, j]; kn[bi] += 1
            offs = np.zeros(53, np.int64)
            for i in range(52): offs[i + 1] = offs[i] + (51 - i) * 4
            fif = np.zeros(offs[52], np.int64); fv = np.zeros(offs[52], np.uint8); fp = np.zeros(52, np.int64)
            al = np.zeros(156, np.int64); av = np.zeros(156, np.uint8); ap = 0
            pk = np.zeros((nseg, 207), np.int64); pv = np.zeros((nseg, 207), np.uint8); com = 0
            for d in range(nseg):
                if d % 312 == 0: com = 0
                for j in range(207):
                    x = by[d * 207 + j]; xv = 1 if kn[d * 207 + j] == 4 else 0
                    ln = (51 - com) * 4
                    if ln > 0:
                        q = offs[com] + fp[com]
                        r_ = fif[q]; rv = fv[q]; fif[q] = x; fv[q] = xv; fp[com] = (fp[com] + 1) % ln
                    else:
                        r_ = x; rv = xv
                    com = (com + 1) % 52
                    pk[d, j] = al[ap]; pv[d, j] = av[ap]; al[ap] = r_; av[ap] = rv; ap = (ap + 1) % 156
            return pk, pv

        @nb.njit(cache=False)
        def syndromes_zero(pk, sel, EXP, LOG):
            out = np.zeros(len(sel), np.uint8)
            for n in range(len(sel)):
                d = sel[n]; ok = 1
                for i in range(20):
                    y = 0
                    for j in range(207):
                        if y != 0: y = EXP[(LOG[y] + i) % 255]
                        y ^= pk[d, j]
                    if y != 0:
                        ok = 0; break
                out[n] = ok
            return out
        _BEK = (deint, syndromes_zero)
    deint, syndromes_zero = _BEK
    nseg = nfields * 312
    pk, pv = deint(DIB.astype(np.int8), A.BYT.astype(np.int64), A.SHF.astype(np.int64), nseg)
    EXP = np.zeros(512, np.int64); LOG = np.zeros(256, np.int64); x = 1
    for i in range(255):
        EXP[i] = x; LOG[x] = i; x <<= 1
        if x & 0x100: x ^= 0x11d
    EXP[255:510] = EXP[:255]
    nbad = (pv == 0).sum(axis=1)
    full = np.nonzero(nbad == 0)[0]; full = full[full >= 52]
    clean = np.zeros(nseg, bool); clean[full[syndromes_zero(pk, full, EXP, LOG) == 1]] = True
    rsc = reedsolo.RSCodec(20, nsize=255, fcr=0, prim=0x11d, generator=2, c_exp=8)
    rnd = A.rand_stream(312); ok = fail = corr = eras_ok = 0; good = np.zeros(nseg, bool)
    with open(ts_path, 'wb') as f_:
        for d in range(52, nseg):
            if clean[d]:
                msg = bytes(pk[d, :187].astype(np.uint8)); good[d] = True; ok += 1
            elif nbad[d] <= max_erasures:
                ep = list(np.nonzero(pv[d] == 0)[0])
                try:
                    data = pk[d].astype(np.uint8); data[pv[d] == 0] = 0
                    m_, _, errp = rsc.decode(bytes(data), erase_pos=ep if ep else None)
                    msg = bytes(m_); good[d] = True; ok += 1; corr += int(len(errp) > len(ep)); eras_ok += int(len(ep) > 0)
                except reedsolo.ReedSolomonError:
                    fail += 1; continue
            else:
                continue
            f_.write(bytes([0x47]) + bytes(np.frombuffer(msg, np.uint8) ^ rnd[(d - 52) % 312]))
    return ok, fail, corr, eras_ok, good


def extract_frames(ts_path, out_dir, ffmpeg=None, per_stream=12):
    """Pictures from the decoded transport stream (I-frames of every video program) with ffmpeg, if it is installed."""
    import shutil, subprocess, re
    exe = ffmpeg or shutil.which('ffmpeg')
    if not exe:
        for c in (r'C:\ffmpeg\bin\ffmpeg.exe', r'C:\Program Files\ffmpeg\bin\ffmpeg.exe'):
            if os.path.exists(c): exe = c; break
    if not exe:
        try:                                   # pip install imageio-ffmpeg ships its own ffmpeg.exe
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    if not exe:
        return None, 'ffmpeg not found (python -m pip install imageio-ffmpeg, or pass --ffmpeg PATH; the .ts still plays in VLC)'
    try:
        info = subprocess.run([exe, '-hide_banner', '-i', ts_path], capture_output=True, text=True, timeout=60).stderr
    except Exception as ex:
        return None, f'ffmpeg failed to start ({ex})'
    vids = re.findall(r'Stream #0:(\d+)(?:\[(0x[0-9a-fA-F]+)\])?.*?: Video: (\w+)', info)
    if not vids: return None, 'no video streams found in the transport stream'
    os.makedirs(out_dir, exist_ok=True); n_out = 0
    for idx, pid, codec in vids:
        tag = pid or idx
        pat = os.path.join(out_dir, f'prog_{tag}_%02d.png')
        for sync_opt in (['-fps_mode', 'vfr'], ['-vsync', 'vfr']):       # newer / older ffmpeg
            try:
                r = subprocess.run([exe, '-hide_banner', '-v', 'error', '-y', '-err_detect', 'ignore_err', '-max_error_rate', '1.0',
                                    '-i', ts_path, '-map', f'0:{idx}', '-vf', "select='eq(pict_type,I)',scale=640:-2"] + sync_opt
                                   + ['-frames:v', str(per_stream), pat], capture_output=True, text=True, timeout=120)
            except Exception:
                break
            if any(f.startswith(f'prog_{tag}_') for f in os.listdir(out_dir)) or 'Unrecognized option' not in (r.stderr or ''):
                break
        n_out += len([f for f in os.listdir(out_dir) if f.startswith(f'prog_{tag}_')])
    return n_out, f'{n_out} pictures from {len(vids)} video programs in {out_dir}'


_DIBK = None


def make_dibits(A, levels, steps):
    global _DIBK
    ks, es, lk = steps
    if _DIBK is None:
        import numba as nb

        @nb.njit(cache=False)
        def run(levels, ks, es, lk, NEXT, OUT, out):
            st = np.zeros(12, np.int64)
            for t in range(min(len(ks), len(levels))):
                l_ = levels[t]; e = es[t]
                if lk[t]:
                    m = 0
                    if l_ <= 7:
                        for s_ in range(8):
                            for d in range(4):
                                if OUT[s_ * 4 + d] == l_: m |= 1 << NEXT[s_ * 4 + d]
                    st[e] = m; continue
                if l_ > 7:
                    st[e] = 0; continue
                cm = st[e] if st[e] != 0 else 255          # 0 = state unknown (no lock / after a gap): any state
                nx = 0; dd = -1; nd = 0
                for s_ in range(8):
                    if cm >> s_ & 1:
                        for d in range(4):
                            if OUT[s_ * 4 + d] == l_:
                                nx |= 1 << NEXT[s_ * 4 + d]
                                if d != dd: nd += 1; dd = d
                if nx == 0:
                    st[e] = 0; continue
                k = ks[t]; out[k // 832 - 1, k % 832] = dd if nd == 1 else -1; st[e] = nx
        _DIBK = run
    out = np.full((312, 832), -1, np.int8)
    _DIBK(levels.astype(np.int64), ks, es.astype(np.int64), lk.astype(np.int64), A.NEXT, A.OUT, out)
    return out


# ======================================================================= main
def header_hint(ex):
    import cupy as cp
    cpath = os.environ.get('CUDA_PATH', '(not set)')
    return (f'CuPy could not compile one of its own kernels ({ex.__class__.__name__}).\n'
            f'    CuPy {cp.__version__} is built for CUDA runtime {cp.cuda.runtime.runtimeGetVersion()} but is reading CUDA headers from\n'
            f'    CUDA_PATH = {cpath}. A CUDA 13 CuPy with CUDA 12.x headers does not compile. Fix (one time):\n'
            '      python -m pip uninstall -y cupy-cuda12x cupy-cuda13x\n'
            '      python -m pip install "cupy-cuda13x[ctk]"\n'
            '    and run with CUDA_PATH cleared for this window:   set CUDA_PATH=\n'
            '    (atsc_gpu_test.bat does both).')


def selftest():
    log('[selftest] CuPy / GPU / kernel compile')
    dev = GPU(); log('   ' + dev.desc); log('   kernels compiled OK')
    cp = dev.cp; a = cp.arange(1 << 20, dtype=cp.float32); s = float(a.sum()); log(f'   GPU arithmetic OK ({s:.0f})')
    try:   # the decoder also needs CuPy's own sort / argmin / where kernels (these compile against CUDA headers)
        x = cp.random.random((64, 4096)); i = cp.argsort(x, axis=1)[:, :100]; cp.sort(i, axis=1)
        cp.where(x > 0.5, x, cp.inf).argmin(axis=1); x.min(axis=1); dev.sync()
        log('   CuPy sort / argmin / where OK')
    except Exception as ex:
        die(header_hint(ex))
    log('[selftest] passed'); return dev


def make_parser():
    ap = argparse.ArgumentParser(description='GPU ATSC 1.0 decoder for a folded 3.2 MS/s RTL-SDR capture')
    ap.add_argument('capture', nargs='?')
    ap.add_argument('--seconds', type=float, default=2.0, help='seconds of the capture to use (front end and decode)')
    ap.add_argument('--fields', type=int, default=0, help='decode only the first N usable fields (quick tests)')
    ap.add_argument('--start', type=int, default=0, help='first field to decode')
    ap.add_argument('--m', type=int, default=2048, help='normal survivor paths per field')
    ap.add_argument('--mmax', type=int, default=32768, help='most paths a field may escalate to at a hard spot (pass B)')
    ap.add_argument('--batch', type=int, default=0, help='fields decoded side by side per batch (default: as many as fit)')
    ap.add_argument('--hist', type=int, default=1024, help='traceback depth in symbols')
    ap.add_argument('--mu', type=float, default=0.03, help='phase-tracking speed (0.01 ... 0.1)')
    ap.add_argument('--mu2', type=float, default=-1, help='frequency-tracking gain of the 2nd-order loop (default mu*mu/4; 0 = off)')
    ap.add_argument('--steps', type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument('--force-combo', type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument('--no-lock', dest='lock', action='store_false', help='experimental: skip the lock search (set-of-states start; worse on weak fields)')
    ap.add_argument('--restarts', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--no-backward', dest='backward', action='store_false', help='forward search only')
    ap.add_argument('--force-backward', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--combo-list', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--lock-only', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--lock-k1', type=int, default=192, help='lock: hypotheses kept after the quick first round (0 = test all 4096 at 512 paths)')
    ap.add_argument('--bw-only', type=int, nargs='*', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--max-erasures', type=int, default=16, help='Reed-Solomon: rebuild packets with up to this many unknown bytes (0-16)')
    ap.add_argument('--no-frames', action='store_true', help='do not extract pictures with ffmpeg')
    ap.add_argument('--ffmpeg', default=None, help='path to ffmpeg (default: search PATH)')
    ap.add_argument('--minsnr', type=float, default=25.5, help='decode fields whose field-sync SNR is at least this (dB)')
    ap.add_argument('--mx1', type=int, default=8192, help='path limit of pass A (all fields at once); fields needing more go to pass B')
    ap.add_argument('--fp32', action='store_true', help='keep the per-path sample state in fp32 instead of fp16 (2x memory traffic)')
    ap.add_argument('--legacy', action='store_true', help='old per-step path (slow; for comparison only)')
    ap.add_argument('--save-levels', action='store_true', help='also save decoded symbol levels (<capture>_gpu_levels.npz)')
    ap.add_argument('--cpu-reference', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--no-check', action='store_true', help='skip the quick GPU kernel check before decoding')
    ap.add_argument('--tag', default='', help='suffix for the output files (e.g. _m512), so runs do not overwrite each other')
    return ap


def default_args(**kw):
    """Settings object for callers (the TV app): the command-line defaults, with overrides."""
    a = make_parser().parse_args([]); a.only_fields = None
    for k, v in kw.items(): setattr(a, k, v)
    return a


def apply_globals(a):
    global MU, MU2, HALF, ADAPT, LOCK_K1
    LOCK_K1 = a.lock_k1; HALF = 0 if a.fp32 else 1; ADAPT = 3 if a.restarts else 1
    MU = a.mu; MU2 = a.mu * a.mu / 4 if a.mu2 < 0 else a.mu2


class NoFields(RuntimeError):
    pass


def main():
    ap = make_parser()
    a = ap.parse_args(); a.only_fields = None
    if a.selftest:
        selftest(); return
    if not a.capture: ap.error('give a capture file (or --selftest)')
    apply_globals(a)
    T0 = time.time()
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    try:
        import atsc_dec as A
    except Exception as ex:
        die(f'atsc_dec.py must be in the same folder as atsc_gpu.py ({ex})')
    log('=' * 78); log(' ATSC 1.0 GPU tree-search decoder'); log('=' * 78)
    dev = CPUref() if a.cpu_reference else GPU()
    log(f'[0/5] device: {dev.desc}')
    log(f'      settings: paths {a.m} (max {a.mmax}), phase tracking mu {MU}, frequency tracking mu2 {MU2:.2e}, '
        f'path state {"fp16" if HALF else "fp32"}')
    base = a.capture.rsplit('.', 1)[0]; cache = base + f'_fe_{a.seconds:g}s.npz'; zc = base + f'_z_{a.seconds:g}s.npy'
    obase = base + a.tag                       # outputs (the front-end cache is shared)
    fresh = os.path.exists(cache) and os.path.exists(zc) and min(os.path.getmtime(cache), os.path.getmtime(zc)) >= os.path.getmtime(a.capture)
    if fresh:
        log(f'[1/5] front end: reusing {os.path.basename(cache)} (delete it to recompute)')
        fe = dict(np.load(cache)); z = np.load(zc)
    else:
        log(f'[1/5] front end on the CPU (pilot, field syncs, channel response) - cached for the next run'
            + (' (capture is newer than the old cache: recomputing)' if os.path.exists(cache) else ''))
        t = time.time(); z, fe = A.frontend(a.capture, a.seconds)
        np.savez(cache, **fe); np.save(zc, z); log(f'   done in {time.time() - t:.0f}s')
    try:
        decode_capture(a, dev, A, z, fe, obase, a.capture, T0)
    except NoFields as ex:
        die(str(ex))


def decode_capture(a, dev, A, z, fe, obase, capture_name='', T0=None):
    """Search + Reed-Solomon + transport stream (+ pictures) for one capture whose front end is done. Returns the
    summary dict (also written to <obase>_gpu.json); the stream goes to <obase>_gpu.ts."""
    T0 = T0 or time.time()
    pos, P, perf = fe['pos'], float(fe['P']), fe['perf']
    drops = drop_fields(fe) if not a.legacy else set()
    usable = [f for f in range(len(pos) - 1) if (abs(pos[f + 1] - pos[f] - P) < 1 or f in drops) and perf[f] >= a.minsnr]
    usable = [f for f in usable if f >= a.start]
    if a.only_fields is not None: usable = [f for f in usable if f in set(a.only_fields)]
    if a.fields: usable = usable[:a.fields]
    if not usable: raise NoFields('no usable fields (field syncs not found or too weak)')
    log(f'   {len(usable)} usable fields (of {len(pos)} field syncs); sync SNR {min(perf[usable]):.1f}-{max(perf[usable]):.1f} dB'
        + (f'; {sum(1 for f in usable if f in drops)} of them have a USB sample gap inside (decoded from both ends)'
           if any(f in drops for f in usable) else ''))
    STP = build_steps(A, dev); nsteps = a.steps or len(STP[0][0])
    global STP_LAST12
    _fi = {int(k): s for s, k in enumerate(STP[0][0])}; STP_LAST12 = np.array([_fi[832 * 312 + 820 + j] for j in range(12)], np.int64)
    TBL = tables(A, dev, dfa=not (a.lock or a.legacy))
    M = a.m; MX = max(a.mmax, M); MX1 = min(MX, max(M, a.mx1))
    results = {}; tl_acq = tl_dec = 0.0; total_sym = 0; kchk = getattr(dev, 'kchk', None)
    DIB = np.full((len(pos) * 312, 832), -1, np.int8); saved_lev = {}
    if not a.legacy:
        log(f'[2/5] forward search (GPU): {M} paths per field, up to {MX1} at hard spots'
            + (f' (pass B up to {MX})' if MX > MX1 else '') + f'; {nsteps:,} symbols per field')
        t = time.time(); FD = Fields(dev, A, z, fe, usable); FD.STP = STP; FD.TBL = TBL
        log(f'      field data ready ({time.time() - t:.1f}s, {len(usable)} fields)')
        if dev.name == 'cuda' and not a.no_check and getattr(dev, 'kchk', None) is None:
            try:
                kchk = dev.kchk = kernel_check(dev, FD, int(np.argmax(perf[usable])))
            except Exception as ex:
                log(f'      kernel check could not run ({ex.__class__.__name__}: {ex}); using the plain kernel to be safe')
                dev.use_plain_histogram(); dev.kchk = {'error': str(ex)}
        if a.combo_list:                           # testing: known lock results "field:combo,..."
            kc = dict(tuple(int(x) for x in s_.split(':')) for s_ in a.combo_list.split(','))
            acq = {i: ((kc[f], 999.0) if f in kc else (0, 0.0)) for i, f in enumerate(usable)}
        elif a.lock:                               # 4096-way precode-parity search
            acq, tl_acq = acquire_fused(dev, FD, list(range(len(usable))))
        elif a.force_combo is None:
            acq = {i: (0, 999.0) for i in range(len(usable))}
        else:
            acq = {i: (max(a.force_combo, 0), 999.0 if a.force_combo >= 0 else 0.0) for i in range(len(usable))}
        for i, f in enumerate(usable):
            results[f] = dict(field=f, sync_snr=round(float(perf[f]), 1), combo=acq[i][0], margin=round(acq[i][1], 1), locked=acq[i][1] >= 40)
            if f in drops: results[f]['sample_gap_inside'] = True
        if a.lock_only:
            log('   lock results: ' + ' '.join(f'{f}:combo {acq[i][0]} margin {acq[i][1]:.1f}' for i, f in enumerate(usable))); return
        fl_idx = np.array([i for i in range(len(usable)) if acq[i][1] >= 40], np.int32)
        log(f'   lock: {len(fl_idx)}/{len(usable)} fields locked in {tl_acq:.1f}s' + (' (fields that did not lock are decoded backwards only)'
                                                                                         if len(fl_idx) < len(usable) else ''))
        NSF = len(STP[0][0])                       # full field (tests may decode fewer steps)
        levF = np.full((len(usable), NSF), 255, np.uint8); fwd_done = np.zeros(len(usable), bool)
        if len(fl_idx):
            lev, info = decode_fused(dev, FD, fl_idx, np.array([acq[i][0] for i in fl_idx], np.int32), nsteps, M, MX1, MX, a.hist)
            tl_dec += info['seconds']; total_sym += len(fl_idx) * nsteps
            log(f'   forward: {len(fl_idx)} fields in {info["seconds"]:.1f}s ({info["work"] / max(info["seconds"], 1e-9) / 1e6:,.1f}M path-steps/s), '
                f'{int((info["lost_at"] < 0).sum())} all the way through, {int((info["lost_at"] >= 0).sum())} stopped at a hard spot')
            for n_, i in enumerate(fl_idx):
                levF[i][:nsteps] = lev[n_]; la = int(info['lost_at'][n_]); fwd_done[i] = la < 0
                results[usable[i]].update(rollbacks=int(info['nback'][n_]),
                                          lost_lock_at_segment=(None if la < 0 else int(STP[0][0][la] // 832 - 1)))
        # ------------------------------------------------ backward: from the next field's sync back towards the hard spot
        levB = {}
        if a.backward:
          try:
            ext_ok = lambda f: (f + 1 < len(pos)) and (pos[f] + (FLn + 832 + 340 + float(fe['tmax'])) / FD.rf_h[usable.index(f)] + 2 < len(z)) \
                and perf[f + 1] >= 20
            bw = [i for i in range(len(usable)) if (not fwd_done[i] or a.force_backward) and ext_ok(usable[i])]
            if a.bw_only: bw = [i for i in bw if usable[i] in a.bw_only]
            if bw:
                STPb_h, STPb_d, bfk = build_steps_rev(A, dev); nsb = len(STPb_h[0]) if not a.steps else min(a.steps, len(STPb_h[0]))
                FDn = Fields(dev, A, z, fe, usable, anchor_next=True) if any(usable[i] in drops for i in bw) else FD
                FDb = reverse_fields(FDn, dev); FDb.STP = (STPb_h, STPb_d); FDb.TBL = tables(A, dev, backward=True)
                combo_b = {}; need = []
                for i in bw:                       # the next field's forward lock = the same precode parity bits
                    f = usable[i]
                    if (f + 1) in usable and acq[usable.index(f + 1)][1] >= 40: combo_b[i] = (acq[usable.index(f + 1)][0], 'next field lock')
                    else: need.append(i)
                log(f'[3/5] backward search: {len(bw)} fields that did not finish forward '
                    f'({len(bw) - len(need)} reuse the next field\'s lock, {len(need)} need their own lock search)')
                if need:
                    acqb, dtb = acquire_fused(dev, FDb, need); tl_acq += dtb
                    for i in need:
                        if acqb[i][1] >= 40: combo_b[i] = (acqb[i][0], f'own lock (margin {acqb[i][1]:.0f})')
                bi = np.array([i for i in bw if i in combo_b], np.int32)
                if len(bi):
                    levb, infob = decode_fused(dev, FDb, bi, np.array([combo_b[i][0] for i in bi], np.int32), nsb, M, MX1, MX, a.hist)
                    tl_dec += infob['seconds']; total_sym += len(bi) * nsb
                    fidx = {int(k): s for s, k in enumerate(STP[0][0])}; bmap = np.array([fidx[int(k)] for k in bfk[:nsb]], np.int64)
                    for n_, i in enumerate(bi):
                        lb = np.full(NSF, 255, np.uint8); lb[bmap] = levb[n_][:nsb]; levB[i] = lb
                        la = int(infob['lost_at'][n_])
                        results[usable[i]].update(backward=combo_b[i][1], backward_rollbacks=int(infob['nback'][n_]),
                                                  backward_stopped_at_segment=(None if la < 0 else int(bfk[la] // 832 - 1)))
                    log(f'   backward: {len(bi)} fields in {infob["seconds"]:.1f}s, {int((infob["lost_at"] < 0).sum())} all the way to the field start')
          except Exception as ex:
            if 'OutOfMemory' in ex.__class__.__name__: log(f'   backward search ran out of GPU memory ({ex}); keeping the forward results')
            else:
                log('   backward search failed - keeping the forward results. Send me this:'); traceback.print_exc()
            levB = {}
        # ------------------------------------------------ merge: forward where it decided, backward elsewhere
        nconf = 0
        merged = {}
        for i in range(len(usable)):
            lv = levF[i]
            if i in levB: lv, nc = merge_levels(levF[i], levB[i]); nconf += nc
            merged[i] = lv
        for i in range(len(usable)):          # the field-start precode symbols are the previous field's last 12 symbols
            f = usable[i]
            if (merged[i][:12] > 7).any() and (f - 1) in usable:
                src = merged[usable.index(f - 1)][STP_LAST12]
                fill = (merged[i][:12] > 7) & (src < 8); merged[i][:12][fill] = src[fill]
        for i in range(len(usable)):
            f = usable[i]; lv = merged[i]
            cov = float((lv[12:] < 8).mean()); results[f]['decoded_fraction'] = round(cov, 4)
            if cov > 0:
                DIB[f * 312:(f + 1) * 312] = make_dibits(A, lv, STP[0])
                if a.save_levels: saved_lev[f] = lv
        if nconf: log(f'   forward/backward disagreed on {nconf} symbols (marked unknown)')
    else:
        per_path = 2 * (SL * 8 + 12 + 4 + 8) + NB * 8
        if dev.name == 'cuda':
            free = dev.cp.cuda.runtime.memGetInfo()[0]
            fit = int(0.55 * free / (per_path * MX + a.hist * MX * 3 + 30 * 160000))
        else:
            fit = 4
        B = a.batch or max(1, min(len(usable), fit))
        log(f'[2/4] (legacy per-step path) lock + decode: {M} paths per field (up to {MX}), {B} fields per batch')
        for b0 in range(0, len(usable), B):
            batch = usable[b0:b0 + B]
            log(f'   --- batch fields {batch[0]}..{batch[-1]} ({len(batch)} fields)')
            FD = Fields(dev, A, z, fe, batch)
            acq, dt = acquire_all(dev, FD, TBL, STP); tl_acq += dt
            locked = [i for i in acq if acq[i][1] >= 40]
            for i, f in enumerate(batch):
                results[f] = dict(field=f, sync_snr=round(float(perf[f]), 1), combo=acq[i][0], margin=round(acq[i][1], 1),
                                  locked=acq[i][1] >= 40)
            log(f'   lock: {len(locked)}/{len(batch)} fields locked in {dt:.1f}s')
            if not locked: continue
            t = time.time()
            bm, lev, info = run_search(dev, FD, TBL, STP, locked, [acq[i][0] for i in locked], nsteps, MX, M, adaptive=True, D=a.hist,
                                       progress=max(nsteps // 40, 1), tag='decode ')
            dt = time.time() - t; tl_dec += dt; total_sym += len(locked) * nsteps
            for n_, i in enumerate(locked):
                f = batch[i]
                DIB[f * 312:(f + 1) * 312] = make_dibits(A, lev[n_], STP[0])
                if a.save_levels: saved_lev[f] = lev[n_]
                la = int(info['lost_at'][n_])
                results[f].update(rollbacks=int(info['nback'][n_]), lost_lock_at_segment=(None if la < 0 else int(STP[0][0][la] // 832 - 1)))
    if a.save_levels and saved_lev:
        np.savez_compressed(obase + '_gpu_levels.npz', fields=np.array(sorted(saved_lev)), levels=np.stack([saved_lev[f] for f in sorted(saved_lev)]))
    log('[4/5] Reed-Solomon (with erasures), derandomize')
    ts_path = obase + '_gpu.ts'; t = time.time()
    ok, fail, corr, eras_ok, good = backend_fast(A, DIB, len(pos), ts_path, max_erasures=a.max_erasures)
    t_rs = time.time() - t
    # per-field RS: packets come out 52 segments after the bytes went in
    for f in results:
        g = good[f * 312 + 52:(f + 1) * 312 + 52] if (f + 1) * 312 + 52 <= len(good) else good[f * 312 + 52:]
        results[f]['rs_ok_packets'] = int(g.sum())
    tot = len(usable) * 312
    runs_ok = []; cur = 0
    for g_ in good:
        cur = cur + 1 if g_ else 0; runs_ok.append(cur)
    longest = max(runs_ok) if runs_ok else 0
    tv_s = len(usable) * 312 * 832 / 10.762238e6
    summary = dict(capture=capture_name, device=dev.desc, m=M, mmax=MX, mu=MU, mu2=MU2, fields=len(usable), seconds_of_tv=tv_s,
                   rs_ok=ok, rs_failed=fail, rs_corrected=corr, rs_recovered_with_erasures=eras_ok, valid_fraction=ok / max(tot, 1),
                   longest_valid_s=longest * 832 / 10.762238e6, rs_seconds=t_rs,
                   lock_seconds=tl_acq, decode_seconds=tl_dec, total_seconds=time.time() - T0,
                   decode_symbols_per_second=total_sym / max(tl_dec, 1e-9),
                   x_realtime_decode_only=total_sym / max(tl_dec, 1e-9) / 10.762238e6, kernel_check=kchk,
                   fields_detail=[results[f] for f in sorted(results)])
    json.dump(summary, open(obase + '_gpu.json', 'w'), indent=1, default=float)
    log('[5/5] RESULT')
    log(f'   packets OK (Reed-Solomon verified): {ok} of {tot}  ->  {100 * ok / max(tot, 1):.1f}% of the time has valid TV data')
    log(f'   of those, {eras_ok} were rebuilt from gaps (erasures); failed RS: {fail}; corrected errors: {corr}; '
        f'longest unbroken stretch: {longest * 832 / 10.762238e6:.2f} s')
    nl = sum(1 for r in results.values() if r['locked'])
    nt = sum(1 for r in results.values() if r.get('lost_lock_at_segment') is not None)
    nr = sum(r.get('restarts', 0) for r in results.values())
    cov = [r.get('decoded_fraction', 0) for r in results.values()]
    log(f'   fields: {len(results)}; symbols decoded: {100 * float(np.mean(cov)):.1f}% overall; '
        f'{sum(1 for c in cov if c > 0.999)} fields complete, {sum(1 for c in cov if 0 < c <= 0.999)} partial, {sum(1 for c in cov if c == 0)} none')
    log(f'   time: lock {tl_acq:.0f}s + search {tl_dec:.0f}s + Reed-Solomon {t_rs:.0f}s, total {time.time() - T0:.0f}s for {tv_s:.2f} s of TV')
    log(f'   wrote {ts_path} (open in VLC) and {obase}_gpu.json')
    summary['ts_path'] = ts_path; summary['good'] = good; summary['usable'] = usable
    if not a.no_frames and ok:
        n_pic, msg = extract_frames(ts_path, obase + '_pictures', a.ffmpeg)
        log(f'   pictures: {msg}'); summary['pictures'] = msg
    return summary


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as ex:
        if 'OutOfMemory' in ex.__class__.__name__:
            log(''); log(f'!!! the GPU ran out of memory ({ex}).\n    Try a smaller path limit, e.g.  --mx1 4096  or  --mmax 32768'); sys.exit(1)
        if 'CompileException' in ex.__class__.__name__ or 'NVRTC' in str(ex)[:200]:
            log(''); log('!!! ' + header_hint(ex)); sys.exit(1)
        log(''); log('!!! unexpected error - send me everything below this line'); traceback.print_exc(); sys.exit(1)
