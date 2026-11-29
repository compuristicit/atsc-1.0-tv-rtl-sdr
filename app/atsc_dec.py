#!/usr/bin/env python3
"""
atsc_dec.py - ATSC 1.0 (8VSB) decoder for a folded 3.2 MS/s capture from ONE stock RTL-SDR.

The dongle sees only 3.2 MHz of the 6 MHz channel, so the signal is folded onto itself. A tree search
(M-algorithm over the 12 interleaved trellis codes, per-path phase tracking, adaptive backtracking) recovers
the symbols anyway; Reed-Solomon proves every packet. The capture is cut into chunks of fields that are
decoded in parallel on all CPU cores (each chunk locks on its own).

    python atsc_dec.py capture.cu8                        # decode the first 2 s
    python atsc_dec.py capture.cu8 --seconds 4            # 4 s
    python atsc_dec.py capture.cu8 --workers 8 --chunk 10

Output: <capture>.ts (MPEG transport stream, open it in VLC) and <capture>_decode.json (summary).
Reads the .cu8 file only; does not touch the dongle.
"""
import os, sys, time, json, argparse
if os.environ.get('ATSC_WORKER') == '1':
    os.environ['NUMBA_NUM_THREADS'] = '1'          # one process per core; no threads inside a worker
import numpy as np
import numba as nb
from numpy.lib.stride_tricks import sliding_window_view as swv

FS, RSYM = 3.2e6, 4.5e6 * 684 / 286
rho = RSYM / FS; FL = 260416; FLn = FL
PN511 = np.array([int(c) for c in '0000000101111111110010101010111001100110100010001001111000011101011111010011010100111011001110100100010110001111001000010100011111001111010100010100110000110001000001000011111100000101010000001100111111101110101010010110011000110111011110110100101001001110011100010111010000110100111110110001010110111100110110101110110110010110110111001001001011100011100101111010001101011000010011011111000100101011110001100101000010001100000111101111110101101010110010011001000111011100001011010000011011000000100100000001110'], np.int64)
PN63 = np.array([int(c) for c in '111001001011011101100110101011111100000100001100010100111101000'], np.int64)
MODE = np.array([int(c) for c in '000010100101111101011010'], np.int64)
OSM, K = 2, 48; OFFS = np.arange(-K // 2 + 1, K // 2 + 1)
TAPS = np.arange(-80, 161); L = len(TAPS); MARG = 200; KN = 820
LOCKMIN = 25.5; CH = 416; THR = 0.5; MU = 0.01; DLY = 4096; MBASE = 512; MMAX = int(os.environ.get('ATSC_MMAX', '65536'))


def log(*a):
    print(*a, flush=True)


def fsync_syms(sg):
    s = [[1, 0, 0, 1], PN511, PN63, PN63 ^ (sg < 0), PN63, MODE, PN63[np.arange(92) % 63]]
    return 10.0 * np.concatenate(s) - 5


def kern(d):
    return np.sinc(d) * np.i0(8.0 * np.sqrt(np.clip(1 - (d / (K / 2)) ** 2, 0, 1))) / np.i0(8.0)


_KT_N = 1 << 14
_KT = None
_CT = {}


def kern_frac(fr):
    """kern(fr[:, None] - OFFS) for fractions fr in [0, 1): table + linear interpolation (error < 2e-9, 17x faster)."""
    global _KT
    if _KT is None: _KT = kern(np.linspace(0, 1, _KT_N + 1)[:, None] - OFFS[None, :])
    t = fr * _KT_N; j = np.clip(t.astype(np.int64), 0, _KT_N - 1); f = (t - j)[:, None]
    return _KT[j] + f * (_KT[j + 1] - _KT[j])


def akern(d):
    hh = np.where(np.abs(d) < 1e-9, 0.0, (1 - np.cos(np.pi * d)) / (np.pi * np.where(np.abs(d) < 1e-9, 1, d)))
    return (np.sinc(d) + 1j * hh) * np.i0(8.0 * np.sqrt(np.clip(1 - (d / (K / 2)) ** 2, 0, 1))) / np.i0(8.0)


_GT = {}
_GR = 512
TAPS_LIN = TAPS.astype(np.int64) * (_GR + 1)


def _sync_wave(sg):
    """The field sync as the receiver's kernel interpolates it, tabulated: G[j, r] = g(j + r / _GR) with
    g(v) = sum_j' sym[j'] kern(v - j') over the up-sampled known symbols (sign sg). A model row is then
    X[m, q] = g(u_m - TAPS[q]) - read from the table with linear interpolation (relative error about 5e-6) instead of
    being summed over the 48 kernel taps every time (that sum was 60 % of every lock)."""
    sg = 1 if sg > 0 else -1
    if sg not in _GT:
        sym1 = np.full(KN + 2 * MARG, 1.25); sym1[MARG:MARG + KN] = fsync_syms(sg)[:KN] + 1.25
        sym = np.zeros(len(sym1) * OSM); sym[::OSM] = sym1 * OSM; n = len(sym)
        pad = np.concatenate([np.full(K, sym[0]), sym, np.full(K + 1, sym[-1])])
        G = np.empty((n + 1, _GR + 1)); a = pad[K + OFFS[0]:K + OFFS[0] + n + K]
        for r in range(_GR): G[:, r] = np.correlate(a, kern(r / _GR - OFFS), 'valid')
        G[:-1, _GR] = G[1:, 0]; G[-1, _GR] = G[-1, 0]
        _GT[sg] = G
    return _GT[sg]


def est_period(z, t, k0, nominal=77430.75, span=12):
    """Samples per field from where the field syncs sit: the correlation peak near k0 + q * nominal for every field in z,
    a straight line through the peaks (outliers - a USB sample drop, a noise peak - left out). Returns (P, n_used, rms
    of the fit in samples) or None when the peaks do not line up (no clear ATSC 1.0 signal)."""
    pk = []; Lt = len(t); q = 0
    while True:
        c0 = k0 + q * nominal; lo = int(round(c0)) - span
        if lo < 0: q += 1; continue
        if lo + 2 * span + Lt + 1 > len(z): break
        c = np.abs(np.correlate(z[lo:lo + 2 * span + Lt], t, 'valid')); j = int(np.argmax(c))
        if 0 < j < len(c) - 1:
            d = c[j - 1] - 2 * c[j] + c[j + 1]; f = 0.5 * (c[j - 1] - c[j + 1]) / d if d < 0 else 0.0
            pk.append((q, lo + j + float(np.clip(f, -0.5, 0.5))))
        q += 1
    if len(pk) < 8: return None
    qq = np.array([p_[0] for p_ in pk], float); xx = np.array([p_[1] for p_ in pk]); keep = np.ones(len(pk), bool)
    for _ in range(4):
        if keep.sum() < 6: return None
        A_ = np.stack([qq[keep], np.ones(keep.sum())], 1); sl, ic = np.linalg.lstsq(A_, xx[keep], rcond=None)[0]
        res = xx - (sl * qq + ic); k2 = np.abs(res) < max(1.2, 2.5 * np.sqrt(np.mean(res[keep] ** 2)))
        if (k2 == keep).all(): break
        keep = k2
    rms = float(np.sqrt(np.mean(res[keep] ** 2))); n = int(keep.sum())
    if n < max(8, 0.6 * len(pk)) or rms > 1.0 or not (nominal - 0.6 < sl < nominal + 0.6): return None   # (peaks scatter ~0.45)
    return float(sl), n, rms


# ============================================================ front end (runs once, in the main process)
def frontend(path, seconds, prior=None, ctab=True):
    """prior (from a tuning run: P, h) skips the slow acquisition search; path may also be a uint8 array.
    A prior with P only (h None: the samples per field are a property of the dongle's crystal, the same on every
    channel) skips the search over P and the wide field-sync search, and still fits this channel's response."""
    b = path if isinstance(path, np.ndarray) else np.fromfile(path, np.uint8)
    nmax = int(seconds * FS) * 2 + int(0.1 * FS) * 2
    b = b[:min(len(b), nmax)]
    y = ((b[0::2].astype(np.float32) - 127.4) + 1j * (b[1::2].astype(np.float32) - 127.4)) / 128
    n = len(y); mm = np.arange(n)
    nf_ = min(1 << 22, 1 << int(np.log2(n)))
    F = np.fft.fft(y[:nf_]); fr = np.fft.fftfreq(nf_, 1 / FS)
    fp = fr[np.argmax(np.abs(F) * (np.abs(fr - 0.51e6) < 30e3))]
    blk = nf_ // 4
    for it in range(3):
        ph = [np.angle(np.sum(y[c:c + blk] * np.exp(-2j * np.pi * fp * mm[c:c + blk] / FS))) for c in range(0, 4 * blk, blk)]
        fp += np.polyfit(np.arange(4) * blk / FS, np.unwrap(ph), 1)[0] / (2 * np.pi)
    z = y * np.exp(-2j * np.pi * fp * mm / FS)
    cs = np.concatenate([[0], np.cumsum(z)]); ii = np.arange(n)                 # = np.convolve(z, ones(2048)/2048, 'same')
    dc = (cs[np.minimum(ii + 1024, n)] - cs[np.maximum(ii - 1024, 0)]) / 2048; del cs, ii
    z = (z * np.exp(-1j * np.angle(dc))).astype(np.complex128)
    del y, dc
    log(f'   pilot at {fp / 1e3:.1f} kHz, {n / FS:.2f} s of samples')

    def cols(sym, u):
        i0 = np.floor(u).astype(int); w = kern_frac(u - i0)
        idx = (i0 + OFFS[0] - TAPS[-1])[:, None] + np.arange(K + L - 1)[None, :]
        win = swv(sym[np.clip(idx, 0, len(sym) - 1)], K, axis=1)
        return np.einsum('mqk,mk->mq', win, w)[:, ::-1]

    u_lo, u_hi = TAPS[-1] / OSM + K / OSM / 2, KN + TAPS[0] / OSM - K / OSM / 2

    def rows_sg(s0, sg, rr):                        # model rows of the field sync (sign sg) at position s0
        m = np.arange(int(np.ceil(s0 + u_lo / rr)), int(np.floor(s0 + u_hi / rr)))
        if len(m) < 20 or m[0] < 0 or m[-1] >= n: return None
        G = _sync_wave(sg); u = ((m - s0) * rr + MARG) * OSM; i0 = np.floor(u).astype(np.int64)
        f = (u - i0) * _GR; r = np.minimum(f.astype(np.int64), _GR - 1); a = (f - r)[:, None]
        lin = (np.clip(i0, TAPS[-1], G.shape[0] - 1 + TAPS[0]) * (_GR + 1) + r)[:, None] - TAPS_LIN[None, :]
        Gf = G.reshape(-1); x0 = Gf.take(lin); x0 += a * (Gf.take(lin + 1) - x0)
        return (m, x0, z[m])

    def fit(rows, iters=2, h=None):
        gk = [1.0 + 0j for _ in rows]
        for it in range(iters):
            if h is None or it > 0:
                G = sum(abs(g) ** 2 * (r[1].conj().T @ r[1]) for r, g in zip(rows, gk))
                bv = sum(np.conj(g) * (r[1].conj().T @ r[2]) for r, g in zip(rows, gk))
                h = np.linalg.solve(G + 1e-7 * np.eye(L) * np.trace(G).real / L, bv)
            for i, r in enumerate(rows):
                Ah = r[1] @ h; gk[i] = np.vdot(Ah, r[2]) / np.vdot(Ah, Ah)
        R = np.concatenate([r[2] - g * (r[1] @ h) for r, g in zip(rows, gk)])
        S = np.concatenate([g * (r[1] @ h) for r, g in zip(rows, gk)])
        return float(np.mean(np.abs(R) ** 2) * len(R) / max(len(R) - L - len(rows), 1)), float(np.mean(np.abs(S) ** 2)), h, gk

    Lt = int(511 / rho) + 4; u_ = np.arange(Lt) * rho; i0 = np.floor(u_).astype(int); idx = i0[:, None] + OFFS[None, :]
    t = np.sum(np.where((idx >= 0) & (idx < 511), (10.0 * PN511 - 5)[np.clip(idx, 0, 510)], 0) * akern((u_ - i0)[:, None] - OFFS[None, :]), 1)
    fieldlen = FL / rho
    cc = np.abs(np.fft.ifft(np.fft.fft(z[:int(fieldlen) + 2000], 1 << 18) * np.conj(np.fft.fft(t, 1 << 18))))[:int(fieldlen)]
    k0 = int(np.argmax(cc)) - 4 / rho
    best = None
    full = prior is not None and prior.get('h') is not None
    Ps = [float(x) for x in (prior.get('Ps') or [prior['P']])] if (prior is not None and (prior.get('Ps') or prior.get('P'))) else None
    if prior is None or prior.get('auto'):          # P from where the field syncs sit; the search over P only without that
        ep = est_period(z, t, k0 + 4 / rho)
        if ep is not None: Ps = [ep[0]]
        elif prior is not None and prior.get('auto') == 'only': raise LookupError("no field syncs found")
        else: Ps = None
        full = False
    if full:                        # known sample-rate ratio and channel: only the sync position and sign
        P = float(prior['P']); hp = np.asarray(prior['h'])
        for sg0 in (1, -1):
            for s0 in np.arange(k0 - 8, k0 + 8.01, 0.5):
                rows = [rows_sg(s0 + q * P, sg0 * (-1) ** q, FL / P) for q in range(3)]
                rows = [r for r in rows if r is not None]
                if not rows: continue
                r_, s_, _, _ = fit(rows, 1, h=hp)
                if best is None or r_ / s_ < best[0]: best = (r_ / s_, s0, sg0, P)
    else:
        for P in (Ps if Ps is not None else np.arange(77430.4, 77431.11, 0.1)):
            for sg0 in (1, -1):
                for s0 in np.arange(k0 - 8, k0 + 8.01, 0.5):
                    rows = [rows_sg(s0 + q * P, sg0 * (-1) ** q, FL / P) for q in range(6)]
                    rows = [r for r in rows if r is not None]
                    r_, s_, h, _ = fit(rows, 1)
                    if best is None or r_ / s_ < best[0]: best = (r_ / s_, s0, sg0, P)
    _, s0, sg0, P = best; rr = FL / P
    pos = [[s0 + q * P, sg0 * (-1) ** q] for q in range(12)]
    def rows_of(pp): return [r for r in (rows_sg(p_[0], p_[1], rr) for p_ in pp) if r is not None]
    for it in range(1 if full else 3):
        Rn, Sn, h, gk = fit(rows_of(pos), 2)
        for q in range(len(pos)):
            tr = []
            for d in np.arange(-0.3, 0.31, 0.05):
                r1 = rows_sg(pos[q][0] + d, pos[q][1], rr)
                if r1 is not None: a_, b_, _, _ = fit([r1], 1, h=h); tr.append((a_ / b_, d))
            if tr: pos[q][0] += min(tr)[1]
    Rn, Sn, h, gk = fit(rows_of(pos), 3)
    log(f'   locked onto the field syncs: {10 * np.log10(Sn / Rn):.1f} dB in the first 12 fields; tracking all fields...')

    def score(sb, sgb):
        r1 = rows_sg(sb, sgb, rr)
        if r1 is None: return np.inf
        Ah = r1[1] @ h; g_ = np.vdot(Ah, r1[2]) / np.vdot(Ah, Ah)
        return np.mean(np.abs(r1[2] - g_ * Ah) ** 2) / np.mean(np.abs(g_ * Ah) ** 2)
    newpos = [list(pos[0]) + [0.0]]; cur = pos[0][0]; sgc = pos[0][1]
    ref0 = float(np.median([score(p_[0], p_[1]) for p_ in pos[:4]]))      # how well a sync fits where it is known to be
    while True:
        pred = cur + P; sgc = -sgc
        if pred + 1200 / rr + 600 >= n: break
        lo = int(pred - 600); seg_ = z[lo:lo + 1200 + Lt]
        kb = lo + int(np.argmax(np.abs(np.correlate(seg_, t, 'valid')))) - 4 / rho
        def refine(cands):
            bsc, bs, bsg = min(cands); bs2 = bs
            for d in np.arange(-0.25, 0.26, 0.05):
                sc_ = score(bs + d, bsg)
                if sc_ < bsc: bsc, bs2 = sc_, bs + d
            return bsc, bs2, bsg
        # where the field sync should be first; the wide search (USB sample drops) only when that fits clearly worse
        sbr = np.arange(-0.5, 0.51, 0.25) if prior is not None else np.arange(-1.5, 1.51, 0.25)
        cands = [(score(pred + sb, sg_), pred + sb, sg_) for sg_ in (sgc, -sgc) for sb in sbr]
        bsc, bs2, bsg = refine(cands)
        hist = [p_[2] for p_ in newpos[1:]][-16:]
        if bsc > 2.5 * (np.median(hist) if len(hist) >= 4 else ref0):
            cents = [pred - 94.03 * j_ for j_ in range(1, 8)] + [kb + 4]
            cands += [(score(c_ + sb, sg_), c_ + sb, sg_) for c_ in cents for sg_ in (sgc, -sgc) for sb in np.arange(-1.5, 1.51, 0.25)]
            bsc, bs2, bsg = refine(cands)
        newpos.append([bs2, bsg, bsc]); cur = bs2; sgc = bsg
    scs = np.array([p_[2] for p_ in newpos[1:]])
    keep = [newpos[0]] + [p_ for p_ in newpos[1:] if p_[2] < 2.5 * np.median(scs)]
    jumps = sum(1 for i in range(1, len(newpos)) if abs(newpos[i][0] - newpos[i - 1][0] - P) > 1)
    pos = [p_[:2] for p_ in keep]
    for it in range(1 if full else 2):
        Rn, Sn, h, gk = fit(rows_of(pos), 2)
        for q in range(len(pos)):
            tr = []
            for d in np.arange(-0.3, 0.31, 0.05):
                r1 = rows_sg(pos[q][0] + d, pos[q][1], rr)
                if r1 is not None: a_, b_, _, _ = fit([r1], 1, h=h); tr.append((a_ / b_, d))
            if tr: pos[q][0] += min(tr)[1]
    Rn, Sn, h, gk = fit(rows_of(pos), 3)
    perf, perr, gks = [], [], []
    for q in range(len(pos)):
        r1 = rows_sg(pos[q][0], pos[q][1], rr)
        if r1 is None:
            perf.append(0.0); perr.append(1.0); gks.append(1.0 + 0j); continue
        Ah = r1[1] @ h; g_ = np.vdot(Ah, r1[2]) / np.vdot(Ah, Ah); e = float(np.mean(np.abs(r1[2] - g_ * Ah) ** 2))
        perr.append(e); gks.append(g_); perf.append(float(10 * np.log10(np.mean(np.abs(g_ * Ah) ** 2) / e)))
    log(f'   {len(newpos)} field syncs, {len(pos)} usable, {jumps} USB sample drops; channel fit {10 * np.log10(Sn / Rn):.1f} dB; '
        f'per-field sync SNR min/median/max {min(perf):.1f}/{np.median(perf):.1f}/{max(perf):.1f} dB')
    base = dict(P=P, rr=rr, h=h, fp=fp, pos=np.array([p_[0] for p_ in pos]), sgn=np.array([p_[1] for p_ in pos]), gk=np.array(gks),
                perf=np.array(perf), perr=np.array(perr), n=n)
    if not ctab: return z, base                     # (the fine response table is only for the old decoder: 2 s of each lock)
    FINE = 64
    tau = np.arange((TAPS[0] - K / 2) / OSM, (TAPS[-1] + K / 2) / OSM, 1 / FINE)
    if "m" not in _CT: _CT["m"] = kern(OSM * tau[:, None] - TAPS[None, :])
    ctab0 = OSM * (_CT["m"] @ h)
    kp = np.abs(ctab0) > np.abs(ctab0).max() * 3e-3
    return z, dict(P=P, rr=rr, h=h, fp=fp, pos=np.array([p_[0] for p_ in pos]), sgn=np.array([p_[1] for p_ in pos]), gk=np.array(gks),
                   perf=np.array(perf), perr=np.array(perr), tau=tau, ctab0=ctab0, tmin=tau[kp][0], tmax=tau[kp][-1], n=n)


# ============================================================ trellis / mux tables (ports of GNU Radio gr-dtv)
NEXT = np.array([0, 1, 4, 5, 2, 3, 6, 7, 1, 0, 5, 4, 3, 2, 7, 6, 4, 5, 0, 1, 6, 7, 2, 3, 5, 4, 1, 0, 7, 6, 3, 2], np.int64)
OUT = np.array([0, 2, 4, 6, 1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7, 4, 6, 0, 2, 5, 7, 1, 3, 4, 6, 0, 2, 5, 7, 1, 3], np.int64)


def mux_build():
    NC, SEG = 12, 207
    INPUT, OUTPUT = SEG * 12, 832 * 12
    enc_o = np.full(OUTPUT, -1); byte_o = np.full(OUTPUT, -1); shift_o = np.full(OUTPUT, -1)
    encoder = NC - 4; skip = 0; out = 0; next_seg = 0; where = [0] * NC
    for chunk in range(0, INPUT, NC):
        if out >= next_seg:
            encoder = (encoder + 4) % NC; skip = 1
        for i in range(NC):
            where[encoder] = chunk + i; encoder = (encoder + 1) % NC
        for shift in (6, 4, 2, 0):
            if out >= next_seg:
                out += 4; next_seg = out + SEG * 4
                if not skip: encoder = (encoder + 4) % NC
                skip = 0
            for i in range(NC):
                enc_o[out] = encoder; byte_o[out] = where[encoder]; shift_o[out] = shift; out += 1
                encoder = (encoder + 1) % NC
    return enc_o.reshape(12, 832), byte_o.reshape(12, 832), shift_o.reshape(12, 832)


ENC, BYT, SHF = mux_build()


def mk_tab(parity=None):
    nbr = np.zeros(256, np.int64); bl = np.zeros((256, 32), np.int64); bm = np.zeros((256, 32), np.int64)
    for mask in range(256):
        pairs = []
        for s_ in range(8):
            if mask >> s_ & 1:
                for d in range(4):
                    pr = (int(OUT[s_ * 4 + d]), 1 << int(NEXT[s_ * 4 + d]))
                    if (parity is None or (NEXT[s_ * 4 + d] & 1) == parity) and pr not in pairs: pairs.append(pr)
        nbr[mask] = len(pairs)
        for j, (l_, m_) in enumerate(pairs): bl[mask, j] = l_; bm[mask, j] = m_
    return nbr, bl, bm


TB = mk_tab(); TBP = [mk_tab(0), mk_tab(1)]
NO = (np.zeros(256, np.int64), np.zeros((256, 32), np.int64), np.zeros((256, 32), np.int64))


# ============================================================ tree-search kernels
@nb.njit(cache=True)
def slot(m, early):
    return m % 64 + 64 if m < early else m % 64


@nb.njit(cache=True, parallel=True)
def step(Mcur, metric, S, states, th, ms, cs, fs, zv, kv, Uo, sig2, e, nbr, brl, early, forced, usef):
    nb_ = np.empty(Mcur, np.int64)
    for p in range(Mcur): nb_[p] = 1 if usef else nbr[states[p, e]]
    off = np.zeros(Mcur + 1, np.int64)
    for p in range(Mcur): off[p + 1] = off[p] + nb_[p]
    tot = off[Mcur]
    cm = np.empty(tot); cp = np.empty(tot, np.int64); cj = np.empty(tot, np.int64); cl = np.empty(tot, np.int64)
    A = 0.0; nt = len(ms); wn = np.empty(nt); wd = np.empty(nt); sl = np.empty(nt, np.int64)
    for t in range(nt):
        cc2 = cs[t].real ** 2 + cs[t].imag ** 2; un = Uo[t] - 21.0 * cc2
        wn[t] = 1.0 / (sig2 + un); wd[t] = wn[t] - 1.0 / (sig2 + Uo[t]); A += wn[t] * cc2; sl[t] = slot(ms[t], early)
    for p in nb.prange(Mcur):
        E = 0.0; B = 0.0; c_ = np.cos(th[p]); s_ = -np.sin(th[p])
        for t in range(nt):
            zr = zv[t].real * c_ - zv[t].imag * s_; zi = zv[t].real * s_ + zv[t].imag * c_
            r1 = zr - kv[t].real; r2 = zi - kv[t].imag
            if not fs[t]:
                r1 -= S[p, sl[t]].real; r2 -= S[p, sl[t]].imag
            E += (r1 * r1 + r2 * r2) * wd[t]; B += wn[t] * (cs[t].real * r1 + cs[t].imag * r2)
        for j in range(nb_[p]):
            li = forced[p] if usef else brl[states[p, e], j]
            lv = 2.0 * li - 7; qq = off[p] + j
            cm[qq] = metric[p] + E - 2.0 * lv * B + lv * lv * A; cp[qq] = p; cj[qq] = j; cl[qq] = li
    return cm, cp, cj, cl


@nb.njit(cache=True, parallel=True)
def apply(sel_p, sel_j, sel_l, S, states, th, ms, cs, fs, tl, zv, kv, e, brm, early, mu):
    Mn = len(sel_p); S2 = np.empty((Mn, 128), np.complex64); st2 = np.empty((Mn, 12), np.int64); th2 = np.empty(Mn)
    for q_ in nb.prange(Mn):
        p = sel_p[q_]
        for w in range(128): S2[q_, w] = S[p, w]
        lv = 2.0 * sel_l[q_] - 7; thv = th[p]; c_ = np.cos(thv); s_ = -np.sin(thv)
        for t in range(len(ms)):
            sl_ = slot(ms[t], early)
            if fs[t]: S2[q_, sl_] = 0
            S2[q_, sl_] += np.complex64(lv * cs[t])
            if tl[t] and mu > 0:
                mr = kv[t].real + S2[q_, sl_].real; mi = kv[t].imag + S2[q_, sl_].imag
                zr = zv[t].real * c_ - zv[t].imag * s_; zi = zv[t].real * s_ + zv[t].imag * c_
                thv += mu * (zi * mr - zr * mi) / (mr * mr + mi * mi + 1e-4)
        th2[q_] = thv
        for i in range(12): st2[q_, i] = states[p, i]
        if e >= 0: st2[q_, e] = brm[states[p, e], sel_j[q_]]
    return S2, st2, th2


# ============================================================ worker: one chunk of consecutive fields
G = {}


def _init_worker(zpath, fepath):
    G['z'] = np.load(zpath, mmap_mode='r')
    fe = np.load(fepath)
    for k in fe.files: G[k] = fe[k]


def cval(tt):
    tau, ctab, tmin, tmax = G['tau'], G['ctab'], G['tmin'], G['tmax']
    x = (tt - tau[0]) * 64; i = np.floor(x).astype(int); f = x - i
    ok = (i >= 0) & (i < len(ctab) - 1) & (tt >= tmin) & (tt <= tmax); i = np.clip(i, 0, len(ctab) - 2)
    return np.where(ok, (1 - f) * ctab[i] + f * ctab[i + 1], 0)


class Run:
    def __init__(self, F0, F1):
        pos, sgn, gk, n, tmin, tmax = G['pos'], G['sgn'], G['gk'], int(G['n']), float(G['tmin']), float(G['tmax'])
        self.F0, self.F1 = F0, F1; NF = F1 - F0 + 1; self.NF = NF
        syn = [pos[F0 + f] for f in range(NF + 1)]; sg = [sgn[F0 + f] for f in range(NF + 1)]
        rr = float(G['rr'])
        self.KMIN, self.KMAX = -300, NF * FLn + 300; NK = self.KMAX - self.KMIN
        self.m_lo = int(np.floor(syn[0] + (self.KMIN + tmin) / rr)); self.m_hi = min(int(np.ceil(syn[NF] + (300 + tmax) / rr)), n)
        mm_ = np.arange(self.m_lo, self.m_hi).astype(float); um = np.empty(len(mm_))
        for f in range(NF):
            rf = FLn / (syn[f + 1] - syn[f]); s_ = (mm_ >= syn[f]) & (mm_ < syn[f + 1]); um[s_] = f * FLn + (mm_[s_] - syn[f]) * rf
        r0 = FLn / (syn[1] - syn[0]); rl = FLn / (syn[NF] - syn[NF - 1])
        um[mm_ < syn[0]] = (mm_[mm_ < syn[0]] - syn[0]) * r0; um[mm_ >= syn[NF]] = NF * FLn + (mm_[mm_ >= syn[NF]] - syn[NF]) * rl
        self.um = um
        kind = np.full(NK, -1, np.int8); kval = np.zeros(NK, np.float32); enc = np.full(NK, -1, np.int8)
        for f in range(NF):
            b0 = f * FLn - self.KMIN
            kind[b0:b0 + 820] = 0; kval[b0:b0 + 820] = fsync_syms(sg[f])[:820]
            kind[b0 + 820:b0 + 832] = 4; enc[b0 + 820:b0 + 832] = ENC[11, 820:832]
            for d in range(312):
                bs = b0 + 832 * (d + 1)
                kind[bs:bs + 4] = 0; kval[bs:bs + 4] = [5, -5, -5, 5]
                kind[bs + 4:bs + 832] = 2; enc[bs + 4:bs + 832] = ENC[d % 12, 4:]
        self.kind, self.kval, self.enc = kind, kval, enc
        self.gmean = np.mean([gk[F0 + f] for f in range(NF)]); G['ctab'] = G['ctab0'] * self.gmean
        kv = np.zeros(len(um), complex); U = np.zeros(len(um))
        kb = np.ceil(um - tmax).astype(np.int64)
        for j in range(int(np.ceil(tmax - tmin)) + 2):
            k = kb + j; u = um - k; ok = (u >= tmin) & (u <= tmax)
            cv = np.where(ok, cval(u), 0); ki = np.clip(k - self.KMIN, 0, NK - 1); inr = (k >= self.KMIN) & (k < self.KMAX)
            knw = inr & (kind[ki] == 0)
            kv += cv * (1.25 + np.where(knw, kval[ki], 0.0)); U += np.where(knw, 0.0, 21.0 * np.abs(cv) ** 2)
        self.kv, self.U = kv, U; self.zv = np.asarray(G['z'][self.m_lo:self.m_hi]).astype(np.complex128)
        self.order = np.nonzero(kind > 0)[0] + self.KMIN
        self.dec = np.full(NK, -1, np.int8); self.locks = []

    def touch(self, k):
        tmin, tmax = float(G['tmin']), float(G['tmax'])
        a = np.searchsorted(self.um, k + tmin, 'left'); b = np.searchsorted(self.um, k + tmax, 'right')
        ms = np.arange(a, b); return ms, cval(self.um[ms] - k)

    def search(self, f_lock, combo, sig2, max_steps=None, Mfix=None, adaptive=True):
        KMIN, kind, enc, order, um = self.KMIN, self.kind, self.enc, self.order, self.um
        tmin, tmax = float(G['tmin']), float(G['tmax'])
        kp = f_lock * FLn + 820
        i = int(np.searchsorted(order, kp)); i_start = i
        early = int(np.searchsorted(um, f_lock * FLn - 1 + tmax, 'right'))
        lock_pre = set(range(kp, kp + 12))
        U_ = self.U.copy(); touched = np.zeros(len(um), bool)
        st_ = np.full((1, 12), 255, np.int64); met = np.zeros(1); S_ = np.zeros((1, 128), np.complex64)
        th_ = np.full(1, float(np.angle(G['gk'][self.F0 + f_lock] / self.gmean)))
        R = np.zeros((1, 12), np.int64); hist = []; hbase = i
        ck = []; boost_until = -1; Mb = 0; nback = 0; work = 0; dum = np.zeros(1, np.int64)
        last_start = -10 ** 9; last_M = MBASE; Mbase = Mfix or MBASE
        end = len(order) if max_steps is None else min(len(order), i + max_steps)

        def commit(upto_rel, p):
            lv = np.zeros(len(hist), np.int64)
            for s_ in range(len(hist) - 1, -1, -1): lv[s_] = hist[s_][1][p]; p = int(hist[s_][0][p])
            for s_ in range(upto_rel): self.dec[order[hbase + s_] - KMIN] = lv[s_]

        def win(ii):
            a = max(int(np.searchsorted(um, order[ii] + tmin)) - 300, 0); return a, min(a + 1000, len(um))
        lost = None
        while i < end:
            if adaptive and (i - i_start) % CH == 0:
                a, b = win(i)
                ck.append((i, S_.copy(), st_.copy(), met.copy(), th_.copy(), R.copy(), a, U_[a:b].copy(), touched[a:b].copy(), float(met.min())))
                if len(ck) > 4: ck.pop(0)
                if len(ck) >= 3 and i > i_start:
                    slope = (ck[-1][9] - ck[-2][9]) / CH
                    i0 = ck[-3][0]
                    nextM = last_M * 4 if i0 <= last_start + 2 * CH else max(Mb, Mbase) * 4
                    if slope > THR and i0 >= hbase and nextM > MMAX:
                        lost = i0; break
                    if slope > THR and i0 >= hbase:
                        last_start, last_M = i0, nextM
                        i, S_, st_, met, th_, R, a, Uw, Tw, _ = ck[-3]
                        S_, st_, met, th_, R = S_.copy(), st_.copy(), met.copy(), th_.copy(), R.copy()
                        U_[a:a + len(Uw)] = Uw; touched[a:a + len(Tw)] = Tw
                        hist = hist[:i - hbase]; ck = ck[:-2]; Mb = nextM; boost_until = i + 2 * CH; nback += 1
                    elif i >= boost_until:
                        Mb = 0
            k = order[i]; ki = k - KMIN; kd = kind[ki]
            ms, cs = self.touch(k)
            if k in lock_pre:
                m2, c2 = self.touch(k - 832); ms = np.concatenate([m2, ms]); cs = np.concatenate([c2, cs])
            nxt = order[i + 1] if i + 1 < len(order) else self.KMAX
            tl = ((ms < np.searchsorted(um, nxt + tmin, 'left')) & (ms >= early)).astype(np.int64)
            fs = (~touched[ms]).astype(np.int64); touched[ms] = True
            if kd == 4 and k not in lock_pre:
                e = -1; nbr, brl, brm = NO; forced = R[:, k % FLn - 820]; usef = True
            else:
                e = int(enc[ki]); usef = False; forced = dum
                nbr, brl, brm = (TBP[(combo >> e) & 1] if k in lock_pre else TB)
            cm, cp, cj, cl = step(len(met), met, S_, st_, th_, ms, cs, fs, self.zv[ms], self.kv[ms], U_[ms], sig2, e, nbr, brl, early, forced, usef)
            Mw = max(Mbase, Mb if i < boost_until else 0); kn = min(Mw, len(cm)); work += len(met)
            sel = np.argpartition(cm, kn - 1)[:kn] if len(cm) > kn else np.arange(len(cm))
            S_, st_, th_ = apply(cp[sel], cj[sel], cl[sel], S_, st_, th_, ms, cs, fs, tl, self.zv[ms], self.kv[ms], e, brm, early, MU)
            R = R[cp[sel]]
            lf = k % FLn
            if lf >= FLn - 12: R[:, lf - (FLn - 12)] = cl[sel]
            met = cm[sel]; hist.append((cp[sel].astype(np.int32), cl[sel].astype(np.int8)))
            U_[ms] -= 21.0 * np.abs(cs) ** 2
            i += 1
            if len(hist) > DLY + 4096:
                keep = len(hist) - DLY; commit(keep, int(np.argmin(met))); hist = hist[keep:]; hbase += keep
                ck = [c_ for c_ in ck if c_[0] >= hbase]
        if max_steps is not None and not adaptive:
            return float(met.min())
        if lost is not None:
            commit(max(lost - hbase - CH, 0), int(np.argmin(met)))
            kl = order[lost]; return 'lost', dict(k=kl, field=self.F0 + kl // FLn, steps=lost - i_start, work=work, nback=nback)
        commit(len(hist), int(np.argmin(met)))
        return 'done', dict(steps=i - i_start, work=work, nback=nback)


def acquire(run, f_lock, sig2):
    r1 = sorted((run.search(f_lock, c, sig2, max_steps=200, Mfix=256, adaptive=False), c) for c in range(4096))
    r2 = sorted((run.search(f_lock, c, sig2, max_steps=500, Mfix=2048, adaptive=False), c) for _, c in r1[:12])
    return r2[0][1], r2[1][0] - r2[0][0]


def decode_chunk(F0, F1):
    t0 = time.time(); run = Run(F0, F1); perf, perr = G['perf'], G['perr']
    events = []; work = 0; steps = 0; f = 0
    while f <= F1 - F0:
        fg = F0 + f
        if perf[fg] < LOCKMIN:
            events.append((fg, 'weak')); f += 1; continue
        combo, margin = acquire(run, f, float(perr[fg]))
        if margin < 40:
            events.append((fg, 'nolock')); f += 1; continue
        run.locks.append(f)
        status, info = run.search(f, combo, float(perr[fg]))
        work += info['work']; steps += info['steps']
        if status == 'lost':
            events.append((fg, f'lock -> lost in field {info["field"]} seg {(info["k"] % FLn) // 832 - 1}')); f = info['field'] - F0 + 1
        else:
            events.append((fg, 'lock -> to end')); break
    # levels -> dibits; trellis state restarts at every lock, precode copies do not advance it
    dib = np.full(((F1 - F0 + 1) * 312, 832), -1, np.int8)
    locks = set(run.locks); state = [None] * 12
    for k in run.order:
        ki = k - run.KMIN; l_ = int(run.dec[ki]); fl_ = k // FLn; lk = k % FLn; e = int(run.enc[ki])
        if 820 <= lk < 832:
            if fl_ in locks and l_ >= 0:
                state[e] = {int(NEXT[s_ * 4 + d]) for s_ in range(8) for d in range(4) if OUT[s_ * 4 + d] == l_}
            continue
        if l_ < 0: state[e] = None; continue
        if state[e] is None: continue
        nxt = set(); dd = set()
        for s_ in state[e]:
            for d in range(4):
                if OUT[s_ * 4 + d] == l_: nxt.add(int(NEXT[s_ * 4 + d])); dd.add(d)
        if not nxt: state[e] = None; continue
        dib[fl_ * 312 + lk // 832 - 1, lk % 832] = dd.pop() if len(dd) == 1 else -1; state[e] = nxt
    return F0, F1, dib, events, work, steps, time.time() - t0


# ============================================================ back end: bytes, deinterleave, RS, derandomize
def rand_stream(npk):
    st = 0x018F; out = np.zeros((npk, 187), np.uint8)
    taps = ((0x8000, 1), (0x2000, 2), (0x1000, 4), (0x0200, 8), (0x0020, 16), (0x0010, 32), (0x0008, 64), (0x0004, 128))
    for p in range(npk):
        for i in range(187):
            o = 0
            for bit, val in taps:
                if st & bit: o |= val
            out[p, i] = o; st = ((st ^ 0xA638) >> 1) | 0x8000 if st & 1 else st >> 1
    return out


def backend(DIB, nfields, ts_path):
    import reedsolo
    rsc = reedsolo.RSCodec(20, nsize=255, fcr=0, prim=0x11d, generator=2, c_exp=8)
    nseg = nfields * 312
    by = np.zeros(nseg * 207, np.int64); kn_ = np.zeros(nseg * 207, np.int64)
    for d in range(nseg):
        g, sgi = divmod(d, 12); bi = g * 12 * 207 + BYT[sgi, 4:]; v_ = DIB[d, 4:].astype(np.int64); okm = v_ >= 0
        np.bitwise_or.at(by, bi[okm], v_[okm] << SHF[sgi, 4:][okm]); np.add.at(kn_, bi[okm], 1)
    segs = by.reshape(-1, 207); val = (kn_ == 4).reshape(-1, 207)
    fif = [np.zeros((51 - i) * 4, np.int64) for i in range(52)]; fv = [np.zeros((51 - i) * 4, bool) for i in range(52)]
    fp = [0] * 52; al = np.zeros(156, np.int64); av = np.zeros(156, bool); ap = 0
    pk = np.zeros((nseg, 207), np.int64); pv = np.zeros((nseg, 207), bool); com = 0
    for d in range(nseg):
        if d % 312 == 0: com = 0
        for j in range(207):
            x, xv = segs[d, j], val[d, j]
            if len(fif[com]):
                r_, rv = fif[com][fp[com]], fv[com][fp[com]]; fif[com][fp[com]] = x; fv[com][fp[com]] = xv; fp[com] = (fp[com] + 1) % len(fif[com])
            else:
                r_, rv = x, xv
            com = (com + 1) % 52
            pk[d, j] = al[ap]; pv[d, j] = av[ap]; al[ap] = r_; av[ap] = rv; ap = (ap + 1) % 156
    rnd = rand_stream(312); ok = fail = 0; corr = 0; good = np.zeros(nseg, bool)
    with open(ts_path, 'wb') as f_:
        for d in range(52, nseg):
            if not pv[d].all(): continue
            try:
                msg, _, ep = rsc.decode(bytes(int(v) for v in pk[d]))
                f_.write(bytes([0x47]) + bytes(np.frombuffer(bytes(msg), np.uint8) ^ rnd[(d - 52) % 312]))
                ok += 1; corr += int(len(ep) > 0); good[d] = True
            except reedsolo.ReedSolomonError:
                fail += 1
    return ok, fail, corr, nseg - 52, good


# ============================================================ main
def main():
    ap = argparse.ArgumentParser(description='ATSC 1.0 decoder for a folded 3.2 MS/s RTL-SDR capture')
    ap.add_argument('capture'); ap.add_argument('--seconds', type=float, default=2.0)
    ap.add_argument('--workers', type=int, default=0); ap.add_argument('--chunk', type=int, default=0, help='fields per chunk (default: one chunk per worker)')
    ap.add_argument('--mmax', type=int, default=65536, help='most paths allowed at a hard spot (262144 saves more spots, much slower on CPU)')
    ap.add_argument('--fields', type=int, default=0, help='decode only the first N fields (front end still uses --seconds)')
    a = ap.parse_args()
    global MMAX
    MMAX = a.mmax; os.environ['ATSC_MMAX'] = str(a.mmax)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    T0 = time.time(); base = a.capture.rsplit('.', 1)[0]
    log(f'[1/3] front end: pilot, field syncs, channel response ({a.capture}, first {a.seconds:g} s)')
    z, fe = frontend(a.capture, a.seconds)
    zpath, fepath = base + '_z.npy', base + '_fe.npz'
    np.save(zpath, z.astype(np.complex128)); np.savez(fepath, **fe); del z
    pos, P, perf = fe['pos'], fe['P'], fe['perf']; NFT = len(pos)
    clean = [abs(pos[i + 1] - pos[i] - P) < 1 for i in range(NFT - 1)]
    runs = []; st = None
    for i, c in enumerate(clean + [False]):
        if c and st is None: st = i
        if not c and st is not None: runs.append((st, i - 1)); st = None
    if a.fields: runs = [(r0, min(r1, a.fields - 1)) for r0, r1 in runs if r0 < a.fields]
    nfields = sum(r1 - r0 + 1 for r0, r1 in runs)
    W = a.workers or max(1, os.cpu_count() or 1)
    csz = a.chunk or max(3, -(-nfields // W))
    chunks = []
    for F0, F1 in runs:
        for c0 in range(F0, F1 + 1, csz): chunks.append((c0, min(c0 + csz - 1, F1)))
    W = min(W, len(chunks))
    log(f'   front end done in {time.time() - T0:.0f}s')
    log(f'[2/3] tree-search decode: {nfields} fields ({nfields * 0.0242:.2f} s of TV) in {len(chunks)} chunks on {W} worker processes')
    log(f'      {csz} fields per chunk; each chunk first locks (a few minutes), then decodes; progress is printed as chunks finish')
    os.environ['ATSC_WORKER'] = '1'
    DIB = np.full((NFT * 312, 832), -1, np.int8); events = []; work = steps = 0; done = 0; T1 = time.time()
    with ProcessPoolExecutor(max_workers=W, mp_context=mp.get_context('spawn'), initializer=_init_worker, initargs=(zpath, fepath)) as ex:
        futs = [ex.submit(decode_chunk, c0, c1) for c0, c1 in chunks]
        for fu in as_completed(futs):
            F0, F1, dib, ev, w_, s_, dt = fu.result()
            DIB[F0 * 312:(F1 + 1) * 312] = dib; events += ev; work += w_; steps += s_; done += 1
            el = time.time() - T1
            log(f'   chunk fields {F0}-{F1} done in {dt / 60:.1f} min: {", ".join(f"{f_}:{e_}" for f_, e_ in ev)}   '
                f'[{done}/{len(chunks)} chunks, {el / 60:.1f} min elapsed, ~{el / done * (len(chunks) - done) / 60:.0f} min left]')
    T2 = time.time()
    log(f'[3/3] Reed-Solomon, derandomize, write {base}.ts')
    ok, fail, corr, _, good = backend(DIB, NFT, base + '.ts'); tot = nfields * 312
    runs_ok = []; cur = 0
    for g_ in good:
        cur = cur + 1 if g_ else 0; runs_ok.append(cur)
    longest = max(runs_ok) if runs_ok else 0
    dec_rate = steps / max(T2 - T1, 1e-9)
    summary = dict(capture=a.capture, seconds_decoded=nfields * 0.0242, workers=W, rs_ok=ok, rs_failed=fail, rs_corrected=corr,
                   valid_fraction=ok / max(tot, 1), longest_valid_s=longest * 0.0242 / 312, decode_minutes=(T2 - T1) / 60,
                   symbols_per_second_all_workers=dec_rate, avg_paths=work / max(steps, 1), events=events,
                   minutes_per_second_of_tv=(T2 - T1) / 60 / max(nfields * 0.0242, 1e-9))
    json.dump(summary, open(base + '_decode.json', 'w'), indent=1, default=str)
    log('')
    log('================ RESULT ================')
    log(f' packets OK (Reed-Solomon verified): {ok} of {tot}  ->  {100 * ok / max(tot, 1):.1f}% of the time has valid TV data')
    log(f' packets failed RS: {fail}   packets that needed corrections: {corr}')
    log(f' longest unbroken stretch: {longest * 0.0242 / 312:.2f} s')
    log(f' locks: {sum(1 for _, e in events if e.startswith("lock"))}, lost locks: {sum(1 for _, e in events if "lost" in e)}, '
        f'no-lock fields: {sum(1 for _, e in events if e == "nolock")}, too-weak fields: {sum(1 for _, e in events if e == "weak")}')
    log(f' decode time {(T2 - T1) / 60:.1f} min on {W} workers = {summary["minutes_per_second_of_tv"]:.1f} min per second of TV '
        f'({dec_rate:,.0f} symbols/s total; live needs 10,762,238)')
    log(f' wrote {base}.ts (open in VLC) and {base}_decode.json - send me the json')
    for p_ in (zpath, fepath):
        try: os.remove(p_)
        except OSError: pass


if __name__ == '__main__':
    main()
