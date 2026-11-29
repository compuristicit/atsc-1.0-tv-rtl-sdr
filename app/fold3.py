"""fold3: the decoder for a folded 3.2 MS/s ATSC 1.0 capture from one RTL-SDR.

  Stream3   front end: pilot mixing, carrier phase from a 131,072-sample (41 ms) pilot average, field-sync tracking
            to ~0.002 samples (Newton on the sync model), no dropped syncs, field jobs.
  Device3   per field: known symbols removed, matched filter, banded precision matrix, reversed banded Cholesky
            (MMSE-DFE taps + look-ahead), then a beam search (M-algorithm) over the 12 trellis encoders with
            acquisition, lock monitor and recoveries. GPU through CuPy/NVRTC, or the same source built as a C library.
  RS3       dibits, 52-way deinterleaver, Reed-Solomon, derandomizer, in field order across calls (streaming).
"""
import os, sys, time, ctypes, threading
import numpy as np
import atsc_dec as A

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.0"
FS = 3.2e6; RSYM = A.RSYM; FL = 260416; KN = 820; NSTEP = 12 + 312 * 828
QS, TW, HB, NT, MMAX, NCK = 128, 32, 128, 256, 4096, 6
# Front end. The decoder needs the channel model to fit within about 1 dB of the noise, and an indoor channel moves by
# more than that within a second (somebody walks past the antenna); the dongle's oscillator also drifts for minutes after
# it starts. So: (1) the pilot frequency is tracked continuously (AFC), (2) the channel response is re-fitted every
# MODEL_STEP field syncs on the syncs MODEL_HALF before and after (so every field is decoded with a model centred on it).
AFC_ON = int(os.environ.get("ATSC_AFC", 1)); AFC_BLK, AFC_N, AFC_GAIN = 16384, 16, 0.25
MODEL_ON = int(os.environ.get("ATSC_MODELS", 1)); MODEL_HALF, MODEL_STEP = 8, 4
CH_B, CH_W = int(os.environ.get("ATSC_CH_B", 8192)), 640   # Cholesky chunk body and look-ahead (steps); smaller only for profiling
LAUNCH_MS = float(os.environ.get("ATSC_LAUNCH_MS", 150))                 # GPU search launch length (every field works the whole time)
MAX_LAUNCHES = int(os.environ.get("ATSC_MAX_LAUNCHES", 0))              # profiling only: stop after this many
NPH, NDK = 8192, 128 + 32          # band table: phases, symbol distances (fold3.cu)
PHASE_WIN = 131072
# Noise whitening. The noise in the samples is not flat over the 3.2 MHz band (the dongle's filters and the folding shape
# it: 8 dB between the quietest and the loudest parts, the same shape in every capture). The decoder assumes flat noise,
# so the samples go through this short filter first (it flattens the noise; the channel model absorbs what it does to the
# signal). Worth 0.7-0.9 dB of signal-to-noise. Taps for the mixed stream (pilot at 0 Hz), fitted to the decoder's own
# residuals on three captures.
WHITEN = np.array([1, 0.0047 + 0.1347j, -0.0744 - 0.0846j, 0.2201 + 0.0738j, -0.0091 + 0.1224j], np.complex64)
WHITEN_ON = int(os.environ.get("ATSC_WHITEN", "1"))
log = print


# ============================================================================================ constants and tables
def build_steps():
    ks, es = [], []
    for i in range(12): ks.append(820 + i); es.append(int(A.ENC[11, 820 + i]))
    for d in range(312):
        for j in range(4, 832): ks.append(832 * (d + 1) + j); es.append(int(A.ENC[d % 12, j]))
    lk = np.zeros(len(ks), np.int64); lk[:12] = 1
    return np.array(ks, np.int64), np.array(es, np.int64), lk


KS, ES, LK = build_steps()


def dfa_tables(reverse=False):
    """Set-of-states trellis branches: from an 8-bit set of possible states, each allowed level and the next set."""
    nbr = np.zeros(256, np.int32); blv = np.zeros((256, 8), np.int8); bmk = np.zeros((256, 8), np.uint8)
    for mask in range(256):
        j = 0
        for lv in range(8):
            nm = 0
            for s_ in range(8):
                for d in range(4):
                    if A.OUT[s_ * 4 + d] != lv: continue
                    if not reverse and (mask >> s_) & 1: nm |= 1 << int(A.NEXT[s_ * 4 + d])
                    if reverse and (mask >> int(A.NEXT[s_ * 4 + d])) & 1: nm |= 1 << s_
            if nm: blv[mask, j] = 2 * lv - 7; bmk[mask, j] = nm; j += 1
        nbr[mask] = j
    return nbr, blv, bmk


DFA_F = dfa_tables(False); DFA_R = dfa_tables(True)


def known_values(sg0, sg1):
    """Value of every symbol k = -300 .. FL+1100 of a field (pilot 1.25 everywhere, plus the known symbols)."""
    KOFF = 300; kv = np.full(FL + 1400, 1.25, np.float32)
    kv[KOFF:KOFF + 820] += A.fsync_syms(sg0)[:820]
    for d in range(312): kv[KOFF + 832 * (d + 1):KOFF + 832 * (d + 1) + 4] += np.array([5, -5, -5, 5], np.float32)
    kv[KOFF + FL:KOFF + FL + 820] += A.fsync_syms(sg1)[:820]
    kv[KOFF + FL + 832:KOFF + FL + 836] += np.array([5, -5, -5, 5], np.float32)
    return kv, KOFF


_CTK = {}


def make_ctab(h):
    """Composite pulse c(u) (u in symbols) on a 1/64-symbol grid from the channel response h."""
    if "k" not in _CTK:                                   # the kernel matrix does not depend on h: built once
        tau = np.arange((A.TAPS[0] - A.K / 2) / A.OSM, (A.TAPS[-1] + A.K / 2) / A.OSM, 1 / 64)
        _CTK["tau"] = tau; _CTK["k"] = np.ascontiguousarray(A.OSM * A.kern(A.OSM * tau[:, None] - A.TAPS[None, :]))
    tau = _CTK["tau"]; h = np.asarray(h, np.complex128); k = _CTK["k"]
    ctab = k @ np.ascontiguousarray(h.real) + 1j * (k @ np.ascontiguousarray(h.imag))   # (two real products: no complex copy of k)
    kp = np.abs(ctab) > np.abs(ctab).max() * 3e-3
    tmin, tmax = float(tau[kp][0]), float(tau[kp][-1])
    return dict(tau0=float(tau[0]), ctab=ctab.astype(np.complex64), tmin=tmin, tmax=tmax)


def cval(ct, u):
    x = (u - ct["tau0"]) * 64; i = np.floor(x).astype(np.int64); f = x - i; tb = ct["ctab"]
    ok = (u >= ct["tmin"]) & (u <= ct["tmax"]) & (i >= 0) & (i < len(tb) - 1); i = np.clip(i, 0, len(tb) - 2)
    return np.where(ok, (1 - f) * tb[i] + f * tb[i + 1], 0)


def dcval(ct, u):
    x = (u - ct["tau0"]) * 64; i = np.floor(x).astype(np.int64); tb = ct["ctab"]
    ok = (u >= ct["tmin"]) & (u <= ct["tmax"]) & (i >= 0) & (i < len(tb) - 1); i = np.clip(i, 0, len(tb) - 2)
    return np.where(ok, (tb[i + 1] - tb[i]) * 64, 0)


# ============================================================================================ front end
_FE = {}


def _fe_funcs():
    """Compiled front-end loops (they release Python's lock, so the decoder threads keep running)."""
    if _FE: return _FE
    import numba as nb

    @nb.njit(cache=False, nogil=True)
    def whiten(y, w, st):                          # causal FIR in place; st = the last len(w)-1 input samples (kept between calls)
        p = w.shape[0] - 1; n = y.shape[0]
        buf = np.empty(n + p, np.complex64); buf[:p] = st; buf[p:] = y
        for j in range(n):
            acc = buf[j + p] * w[0]
            for k in range(1, p + 1): acc += w[k] * buf[j + p - k]
            y[j] = acc
        st[:] = buf[n:]

    @nb.njit(cache=False, nogil=True)
    def mix(raw, ph0, fpfs, out):                  # uint8 I/Q -> complex, mixed down by the pilot offset; phase in cycles
        twopi = 2.0 * np.pi
        for j in range(out.shape[0]):
            re = (np.float32(raw[2 * j]) - np.float32(127.4)) / np.float32(128.0)
            im = (np.float32(raw[2 * j + 1]) - np.float32(127.4)) / np.float32(128.0)
            ph = ph0 + fpfs * j; ph -= np.floor(ph)
            c = np.float32(np.cos(twopi * ph)); sn = np.float32(-np.sin(twopi * ph))
            out[j] = complex(re * c - im * sn, re * sn + im * c)
        ph = ph0 + fpfs * out.shape[0]
        return ph - np.floor(ph)

    @nb.njit(cache=False, nogil=True)
    def zcorr(xb, csb, a, b, b0, end, W, out, off):   # samples times the conjugate unit phasor of their 2W window
        for m in range(a, b):
            i1 = min(m + W, end) - b0; i0 = max(m - W, b0) - b0
            ma = csb[i1] - csb[i0]; r = abs(ma)
            x = xb[m - b0]
            if r > 0.0:
                u = ma.conjugate() / r; out[off + m - a] = complex(x.real * u.real - x.imag * u.imag, x.real * u.imag + x.imag * u.real)
            else:
                out[off + m - a] = x

    @nb.njit(cache=False, nogil=True)
    def sfit(zb, zlo, v, tb, tau0, tmin, tmax, s0, rr, u_lo, u_hi, iters, res):
        """Field-sync fit: gain and Newton steps of the position against the model (template v through pulse table tb)."""
        ntap = int(tmax - tmin) + 3; nt = tb.shape[0]; nv = v.shape[0]
        g = 0j; perr = 0.0; sig = 0.0; it = 0
        while True:
            m0 = int(np.ceil(s0 + u_lo / rr)); m1 = int(np.floor(s0 + u_hi / rr))
            ty = 0j; tt = 0.0; n = m1 - m0
            T = np.empty(n, np.complex128); TS = np.empty(n, np.complex128)
            for q in range(n):
                um = (m0 + q - s0) * rr; kk0 = int(np.floor(um - tmax)); t = 0j; ts = 0j
                for i in range(ntap):
                    kk = kk0 + i; u = um - kk
                    if u < tmin or u > tmax: continue
                    x = (u - tau0) * 64.0; ix = int(np.floor(x))
                    if ix < 0 or ix >= nt - 1: continue
                    f = x - ix; kv = kk + 200
                    if kv < 0: kv = 0
                    if kv > nv - 1: kv = nv - 1
                    a = tb[ix]; b = tb[ix + 1]; vv = v[kv]
                    t += vv * ((1.0 - f) * a + f * b); ts += vv * (b - a) * 64.0
                T[q] = t; TS[q] = -rr * ts
                y = zb[m0 + q - zlo]; ty += np.conj(t) * y; tt += (t.real * t.real + t.imag * t.imag)
            g = ty / max(tt, 1e-12)
            if it == iters: 
                perr = 0.0; sig = 0.0
                for q in range(n):
                    r = zb[m0 + q - zlo] - g * T[q]; perr += r.real * r.real + r.imag * r.imag
                    w = g * T[q]; sig += w.real * w.real + w.imag * w.imag
                perr /= n; sig /= n
                break
            num = 0.0; den = 0.0
            for q in range(n):
                gt = g * TS[q]; r = zb[m0 + q - zlo] - g * T[q]
                den += gt.real * gt.real + gt.imag * gt.imag; num += gt.real * r.real + gt.imag * r.imag
            if den <= 0.0:
                iters = it; continue
            dlt = num / den
            if dlt > 0.4: dlt = 0.4
            if dlt < -0.4: dlt = -0.4
            s0 += dlt; it += 1
            if abs(dlt) < 2e-4: iters = it
        res[0] = s0; res[1] = g.real; res[2] = g.imag; res[3] = perr; res[4] = sig

    _FE.update(mix=mix, zcorr=zcorr, sfit=sfit, whiten=whiten)
    return _FE


class Stream3:
    """Feed raw uint8 I/Q (any block sizes, in order). Tracks field syncs and hands out field jobs in order."""

    def __init__(self, fp, P, h, s_first, sg_first, keep_s=1.5):
        self.fp, self.P, self.rr = float(fp), float(P), FL / float(P)
        self.set_h(h)
        self.cap = 1 << 23; self.xb = np.zeros(self.cap, np.complex64); self.csb = np.zeros(self.cap + 1, np.complex128)
        self.nb = 0; self.b0 = 0; self.n_in = 0
        self.syncs = []                       # [abs pos, sign, gain, perr, perf, quality]
        self.next_pred = float(s_first); self.next_sg = int(sg_first)
        self.jobs_made = 0; self.keep = int(keep_s * FS); self.ended = False; self.drops = 0
        self.nco = 0.0; self.fp0 = float(fp); self.afc = AFC_ON; self._afc_i = 0; self._afc_prev = None; self._afc_acc = 0j; self._afc_cnt = 0
        self.use_models = MODEL_ON; self.rowsG = {}; self.models = {}; self.retimed = {}
        self.lost_run = 0; self.reacq = 0; self.lost_fields = 0; self._med_ref = None; self._perf_ref = None
        self.last_refit = 0
        self._model_lo = 0
        self.whiten = WHITEN.copy() if WHITEN_ON else None; self._wst = np.zeros(len(WHITEN) - 1, np.complex64)

    def _ct_for(self, h):
        ct = make_ctab(h); rf = self.rr
        if ct["tmax"] - ct["tmin"] > (TW - 1) * rf: ct["tmax"] = ct["tmin"] + (TW - 1) * rf
        return ct

    def set_h(self, h):
        self.h = np.asarray(h); self.ct = self._ct_for(self.h)
        self.sync_tpl = {}

    # ---- samples
    @property
    def x(self): return self.xb[:self.nb]

    @property
    def cs(self): return self.csb[:self.nb + 1]

    def feed(self, raw):
        raw = np.ascontiguousarray(raw, np.uint8)
        if len(raw) % 2: raw = raw[:-1]
        total = len(raw) // 2; mix = _fe_funcs()["mix"]
        FEW = _fe_funcs()["whiten"]
        while self.nb + total > self.cap:
            self.cap *= 2; xb = np.zeros(self.cap, np.complex64); xb[:self.nb] = self.xb[:self.nb]; self.xb = xb
            cb = np.zeros(self.cap + 1, np.complex128); cb[:self.nb + 1] = self.csb[:self.nb + 1]; self.csb = cb
        pos = 0; piece = AFC_BLK * AFC_N
        while pos < total:                                # in pieces: the mixing frequency follows the pilot (AFC)
            k = min(piece, total - pos); y = self.xb[self.nb:self.nb + k]
            self.nco = mix(raw[2 * pos:2 * (pos + k)], self.nco, self.fp / FS, y)
            if self.whiten is not None: FEW(y, self.whiten, self._wst)
            np.cumsum(y, dtype=np.complex128, out=self.csb[self.nb + 1:self.nb + 1 + k]); self.csb[self.nb + 1:self.nb + 1 + k] += self.csb[self.nb]
            self.nb += k; self.n_in += k; pos += k
            if self.afc: self._afc()

    def _afc(self):
        """Pilot frequency tracking: phase steps between 5 ms block means of the mixed signal (the pilot sits at 0 Hz
        there). The carrier-phase average in z() is 41 ms long, so an offset of even 10 Hz would weaken it badly."""
        B = AFC_BLK; end = self.avail_end()
        if self._afc_i < self.b0: self._afc_i = self.b0; self._afc_prev = None
        while self._afc_i + B <= end:
            a = self._afc_i - self.b0; m = self.csb[a + B] - self.csb[a]; self._afc_i += B
            if self._afc_prev is not None: self._afc_acc += m * np.conj(self._afc_prev); self._afc_cnt += 1
            self._afc_prev = m
            if self._afc_cnt >= AFC_N:
                df = float(np.angle(self._afc_acc)) / (2 * np.pi * B / FS); self._afc_acc = 0j; self._afc_cnt = 0
                df = max(-20.0, min(20.0, df))
                if abs(self.fp + AFC_GAIN * df - self.fp0) < 5000.0: self.fp += AFC_GAIN * df

    def end(self):
        self.ended = True

    def avail_end(self):
        return self.b0 + self.nb

    def z(self, lo, hi):
        """Phase-corrected samples for absolute indices [lo, hi); zeros outside what is held."""
        out = np.zeros(hi - lo, np.complex64)
        a, b = max(lo, self.b0), min(hi, self.avail_end())
        if b <= a: return out
        _fe_funcs()["zcorr"](self.xb, self.csb, a, b, self.b0, self.avail_end(), PHASE_WIN // 2, out, a - lo)
        return out

    def trim(self, keep_from):
        keep_from = int(min(keep_from, self.avail_end() - self.keep)) - PHASE_WIN
        if keep_from > self.b0 + (1 << 21):
            d = keep_from - self.b0; r = self.nb - d
            self.xb[:r] = self.xb[d:self.nb]; base = self.csb[d]; self.csb[:r + 1] = self.csb[d:self.nb + 1] - base
            self.nb = r; self.b0 = keep_from

    # ---- sync model
    def _tpl(self, sg):
        if sg not in self.sync_tpl:
            v = np.full(1400, 1.25, np.float32); v[200:200 + KN] += A.fsync_syms(sg)[:KN]
            self.sync_tpl[sg] = v
        return self.sync_tpl[sg]

    def sync_fit(self, s0, sg, iters=3, ct=None):
        """Newton refinement of the sync position (against channel model ct, default the tracking model).
        Returns (s0, g, perr, perf)."""
        rr = self.rr; ct = self.ct if ct is None else ct; v = self._tpl(sg)
        u_lo, u_hi = A.TAPS[-1] / A.OSM + A.K / A.OSM / 2, KN + A.TAPS[0] / A.OSM - A.K / A.OSM / 2
        zlo = int(np.ceil(s0 + u_lo / rr)) - 4; zhi = int(np.floor(s0 + u_hi / rr)) + 5
        res = np.zeros(5)
        _fe_funcs()["sfit"](self.z(zlo, zhi), zlo, v, ct["ctab"], float(ct["tau0"]), float(ct["tmin"]), float(ct["tmax"]), float(s0), rr,
                            u_lo, u_hi, int(iters), res)
        perr, sig = float(res[3]), float(res[4])
        return float(res[0]), complex(res[1], res[2]), perr, 10 * np.log10(max(sig, 1e-20) / max(perr, 1e-20))

    def _need_end(self, s0):
        return s0 + (KN + 60) / self.rr + PHASE_WIN // 2 + 64

    def track(self):
        """Find every sync whose samples (and phase look-ahead) are in. Returns how many were added."""
        added = 0
        while True:
            pred = self.next_pred
            if not self.ended and self._need_end(pred) > self.avail_end(): break
            if pred + (KN + 60) / self.rr >= self.avail_end(): break
            sgp = self.next_sg; good = [s for s in self.syncs[-24:] if s[5]]
            if len(good) >= 4:
                med = float(np.median([s[3] for s in good]))
                if len(good) >= 8: self._med_ref = med; self._perf_ref = float(np.median([s[4] for s in good]))
            else:
                med = self._med_ref                                # (None only at the very start of a stream)
            if self.lost_run >= 3 and self.lost_run % 6 == 3:      # lost (a long gap in the samples?): look for the sync
                if not self.ended and pred + 0.5 * self.P + self._need_end(0) + 600 > self.avail_end(): break
                r = self._reacquire(pred)
                if r is not None:
                    s1, sg, g, perr, perf = r
                    self.syncs.append([s1, sg, g, perr, perf, 1]); added += 1; self.lost_run = 0; self.reacq += 1
                    if self.use_models: self._rows(len(self.syncs) - 1); self._make_models()
                    self.next_pred = s1 + self.P; self.next_sg = -sg
                    continue
            sg = sgp; s1, g, perr, perf = self.sync_fit(pred, sg, iters=3)
            if med is None or perr > 2 * med:                      # looks wrong (or no history yet): try the other sign
                r = self.sync_fit(pred, -sgp, iters=3)
                if r[2] < perr: (s1, g, perr, perf), sg = r, -sgp
            if med is not None and perr > 4 * med:                 # USB sample drop (94 samples) or a hit: search
                cands = []
                for j in range(0, 8):
                    for sb in np.arange(-1.5, 1.51, 0.5):
                        for sgx in (sgp, -sgp):
                            r = self.sync_fit(pred - 94.03 * j + sb, sgx, iters=0); cands.append((r[2], pred - 94.03 * j + sb, sgx))
                _, sx, sg = min(cands); r = self.sync_fit(sx, sg, iters=3); s1, g, perr, perf = r
                if perr > 4 * med:                                  # not found: keep the prediction, flag it
                    s1, g, perr, perf = pred, g, perr, perf; q = 0
                else:
                    q = 1; self.drops += int(abs(s1 - pred) > 40)
            else:
                q = 1
            self.syncs.append([s1, sg, g, perr, perf, q]); added += 1
            self.lost_run = 0 if q else self.lost_run + 1
            if self.use_models:
                if q: self._rows(len(self.syncs) - 1)
                self._make_models()
            self.next_pred = s1 + self.P; self.next_sg = -sg
            if q and len(self.syncs) >= 8:                          # samples-per-field from the recent good syncs
                pts = [(i, s[0]) for i, s in enumerate(self.syncs[-48:]) if s[5]]
                if len(pts) >= 6:
                    ii = np.array([p[0] for p in pts], float); pp = np.array([p[1] for p in pts])
                    sp = np.diff(pp) / np.diff(ii); ok = np.abs(sp - np.median(sp)) < 0.5
                    if ok.sum() >= 4: self.P = float(np.median(sp[ok])); self.rr = FL / self.P
        return added

    def _reacquire(self, pred):
        """The field sync is not where it should be for several fields: search one whole field period around pred
        (correlation with the sync as the current channel model predicts it), then fit. None if it is not there."""
        P = self.P; lo = max(int(pred - 0.5 * P), self.b0 + 8); n = int(P) + 600
        if lo + n + 400 > self.avail_end(): n = self.avail_end() - lo - 400
        if n < 2000: return None
        zz = self.z(lo, lo + n); best = None
        for sg in (1, -1):
            m, X = self._sync_X(0.0, sg); t = X @ self.h
            c = np.abs(np.correlate(zz, t, "valid")); k = int(np.argmax(c)); base = lo + k - int(m[0])
            for d in np.arange(-1.5, 1.51, 0.5):
                r = self.sync_fit(base + d, sg, iters=0)
                if best is None or r[2] < best[0]: best = (r[2], base + d, sg)
        s1, g, perr, perf = self.sync_fit(best[1], best[2], iters=12)
        if perf < max(12.0, (self._perf_ref or 20.0) - 8.0): return None
        return s1, best[2], g, perr, perf

    # ---- channel models: one every MODEL_STEP syncs, fitted on the syncs MODEL_HALF before and after its centre
    def _sync_X(self, s0, sg):
        """Regression rows of one field sync at position s0: samples y = X @ h (h = channel response)."""
        OSM, K, L, TAPS, MARG = A.OSM, A.K, A.L, A.TAPS, A.MARG; rr = self.rr
        blk = A.fsync_syms(sg); sym1 = np.full(KN + 2 * MARG, 1.25); sym1[MARG:MARG + KN] = blk[:KN] + 1.25
        sym = np.zeros(len(sym1) * OSM); sym[::OSM] = sym1 * OSM
        u_lo, u_hi = TAPS[-1] / OSM + K / OSM / 2, KN + TAPS[0] / OSM - K / OSM / 2
        m = np.arange(int(np.ceil(s0 + u_lo / rr)), int(np.floor(s0 + u_hi / rr)))
        u = ((m - s0) * rr + MARG) * OSM; i0 = np.floor(u).astype(int); w = A.kern_frac(u - i0)
        idx = (i0 + A.OFFS[0] - TAPS[-1])[:, None] + np.arange(K + L - 1)[None, :]
        win = np.lib.stride_tricks.sliding_window_view(sym[np.clip(idx, 0, len(sym) - 1)], K, axis=1)
        return m, np.einsum('mqk,mk->mq', win, w)[:, ::-1]

    def _rows(self, k):
        s0, sg = self.syncs[k][0], self.syncs[k][1]
        m, X = self._sync_X(s0, sg); y = self.z(m[0], m[-1] + 1).astype(np.complex128)
        Xt = np.ascontiguousarray(X.T)
        self.rowsG[k] = (Xt @ X, Xt @ y.real + 1j * (Xt @ y.imag))

    def _fit_model(self, idx):
        """Least squares on the syncs idx, each with its own complex gain: min sum |y_k - g_k X_k h|^2."""
        L = A.L; g = np.array([self.syncs[i][2] for i in idx]); g = g / np.mean(np.abs(g)); h = None
        for it in range(2):
            G = sum(abs(gi) ** 2 * self.rowsG[i][0] for gi, i in zip(g, idx)); b = sum(np.conj(gi) * self.rowsG[i][1] for gi, i in zip(g, idx))
            G = G + 1e-7 * np.eye(L) * np.trace(G) / L
            hr = np.linalg.solve(G, np.stack([b.real, b.imag], 1)); h = hr[:, 0] + 1j * hr[:, 1]
            g = np.array([np.vdot(h, self.rowsG[i][1]) / max(float(np.real(np.vdot(h, self.rowsG[i][0] @ h))), 1e-30) for i in idx])
        return h * float(np.mean(np.abs(g)))

    def _make_models(self):
        n = len(self.syncs)
        while True:
            j = len(self.models); c = MODEL_STEP * j + MODEL_STEP // 2
            if c + MODEL_HALF > n - 1 and not (self.ended and MODEL_STEP * j < n - 1): break
            idx = [i for i in range(max(0, c - MODEL_HALF), min(n - 1, c + MODEL_HALF) + 1) if i in self.rowsG]
            if len(idx) >= 6:
                h = self._fit_model(idx); ct = self._ct_for(h); self.models[j] = (h, ct)
                self.h = h; self.ct = ct                           # newest model: the tracker uses it from here on
            else:
                self.models[j] = self.models[j - 1] if j else (self.h, self.ct)
            for i in [i for i in self.rowsG if i < c - 3 * MODEL_HALF]: del self.rowsG[i]

    def _sync_for(self, j, i):
        """Sync i timed against model j (the model of the field being built)."""
        key = (j, i)
        if key not in self.retimed:
            s = self.syncs[i]; ct = self.models[j][1]
            r = self.sync_fit(s[0], s[1], iters=3 if s[5] else 0, ct=ct)
            self.retimed[key] = [r[0], s[1], r[1], r[2], r[3], s[5]]
        return self.retimed[key]

    # ---- channel response refit (regression on the field syncs, as in the first front end)
    def refit_h(self, n_sync=24):
        good = [s for s in self.syncs[-n_sync:] if s[5]]
        if len(good) < 6: return False
        OSM, K, L, TAPS, MARG = A.OSM, A.K, A.L, A.TAPS, A.MARG
        G = np.zeros((L, L), complex); bv = np.zeros(L, complex); rr = self.rr
        for s0, sg, g, perr, perf, q in good:
            blk = A.fsync_syms(sg); sym1 = np.full(KN + 2 * MARG, 1.25); sym1[MARG:MARG + KN] = blk[:KN] + 1.25
            sym = np.zeros(len(sym1) * OSM); sym[::OSM] = sym1 * OSM
            u_lo, u_hi = TAPS[-1] / OSM + K / OSM / 2, KN + TAPS[0] / OSM - K / OSM / 2
            m = np.arange(int(np.ceil(s0 + u_lo / rr)), int(np.floor(s0 + u_hi / rr)))
            u = ((m - s0) * rr + MARG) * OSM; i0 = np.floor(u).astype(int); w = A.kern_frac(u - i0)
            idx = (i0 + A.OFFS[0] - TAPS[-1])[:, None] + np.arange(K + L - 1)[None, :]
            win = np.lib.stride_tricks.sliding_window_view(sym[np.clip(idx, 0, len(sym) - 1)], K, axis=1)
            X = np.einsum('mqk,mk->mq', win, w)[:, ::-1]; y = self.z(m[0], m[-1] + 1) / g
            G += X.conj().T @ X; bv += X.conj().T @ y
        h = np.linalg.solve(G + 1e-7 * np.eye(L) * np.trace(G).real / L, bv)
        h = h * (abs(np.mean([s[2] for s in good])))
        self.set_h(h)
        for s in self.syncs[-n_sync:]:                              # re-time the recent syncs with the new response
            r = self.sync_fit(s[0], s[1], iters=3); s[0], s[2], s[3], s[4] = r
        return True

    # ---- field jobs
    def jobs(self):
        """Jobs for fields whose both syncs are known and whose samples (with margins) are in."""
        out = []
        if self.use_models and self.ended: self._make_models()
        while self.jobs_made + 1 < len(self.syncs):
            f = self.jobs_made
            if self.use_models:
                j = f // MODEL_STEP
                if j not in self.models:
                    if not self.ended or not self.models: break    # its model needs the syncs after it
                    j = max(self.models)
                if not (self.syncs[f][5] and self.syncs[f + 1][5]):    # a sync of this field was not found: no job (a gap)
                    self.jobs_made += 1; self.lost_fields += 1; continue
                a, b = self._sync_for(j, f), self._sync_for(j, f + 1); ct = self.models[j][1]
            else:
                a, b = self.syncs[f], self.syncs[f + 1]; ct = self.ct
            sp = b[0] - a[0]; drop = abs(sp - self.P) > 0.6
            rf = FL / self.P if drop else FL / sp
            lo = int(np.floor(a[0] + (-340 + ct["tmin"]) / rf)); hi = int(np.ceil(a[0] + (FL + 832 + 340 + ct["tmax"]) / rf))
            if drop: hi = int(np.ceil(b[0] + (832 + 340 + ct["tmax"]) / rf))
            if hi + PHASE_WIN // 2 > self.avail_end() and not self.ended: break
            y = self.z(lo, hi); gs = float(0.5 * (abs(a[2]) + abs(b[2])))
            th0 = float(np.angle(a[2])); th1 = th0 + float(np.angle(b[2] / a[2]))
            thb = None
            if drop and DROP_PHASE:
                # Lost samples make the carrier phase jump at the gap (the mixer counts samples, not time): by fp * lost
                # / FS turns, 12 degrees for the usual 94 samples. A straight line from this sync to the next has the wrong
                # slope on both sides of the gap - enough to break the decode long before it reaches the gap. With the
                # jump taken out, the slope is right up to the gap going forward, and from the next sync going backward.
                jump = 2 * np.pi * DROP_PHASE * ((self.fp * round(self.P - sp) / FS) % 1.0)
                nat = float(np.angle(np.exp(1j * ((th1 - th0) - jump))))
                thb = (th1 - nat, th1); th1 = th0 + nat
            s2 = float(0.5 * (a[3] + b[3])) / gs ** 2
            out.append(dict(index=f, abs0=a[0], lo=lo, y=y / gs, syn=a[0] - lo, rf=rf, th0=th0, th1=th1, s2=s2, sg0=a[1], sg1=b[1],
                            drop=drop, syn_next=b[0] - lo, perf=(a[4], b[4]), q=(a[5], b[5]), ct=ct))
            if thb is not None: out[-1]["thb"] = thb
            self.jobs_made += 1
        if out:
            self.trim(min(j["lo"] for j in out[-1:]))
            if self.use_models:
                jm = self.jobs_made // MODEL_STEP
                while self._model_lo < jm - 2 and self._model_lo < len(self.models) - 1:   # old models: drop the data, keep
                    self.models[self._model_lo] = None; self._model_lo += 1                 # the key (numbering = length)
                for k_ in [k_ for k_ in self.retimed if k_[1] < self.jobs_made - 1]: del self.retimed[k_]
        return out


FP_NOM = 511.6e3                                   # where the pilot sits in the raw samples (the same on every channel)


def whiten_raw(raw):
    """The whitening filter applied to raw uint8 I/Q (for the first lock only: rounded back to 8 bits)."""
    raw = np.ascontiguousarray(raw, np.uint8); n = len(raw) // 2
    x = (raw[0:2 * n:2].astype(np.float32) - 127.4) + 1j * (raw[1:2 * n:2].astype(np.float32) - 127.4)
    w = (WHITEN * np.exp(2j * np.pi * FP_NOM / FS * np.arange(len(WHITEN)))).astype(np.complex64)
    y = np.convolve(x, w)[:n]; out = np.empty(2 * n, np.uint8)
    out[0::2] = np.clip(np.rint(y.real + 127.4), 0, 255); out[1::2] = np.clip(np.rint(y.imag + 127.4), 0, 255)
    return out


ACQ_S = float(os.environ.get("ATSC_ACQ_S", "0.5"))   # s of signal the first lock looks at (20 fields; the stream tracks the rest)


def acquire(raw, seconds, prior=None):
    """First lock: pilot frequency, samples per field, channel response and the first sync, from the first half second
    (the lock's cost grows with the number of fields it follows itself; the stream follows the rest far faster).
    prior: None (the samples per field are read off the field syncs' positions; only if they do not line up, the old
    search over 8 values), P and h (a channel seen before: only the sync position is searched), P with h None, or
    {"auto": "only"}: as None, but LookupError instead of the long search when no field syncs are found (tuning)."""
    seconds = min(float(seconds), ACQ_S); raw = raw[:2 * int((seconds + 0.1) * FS)]
    if WHITEN_ON: raw = whiten_raw(raw)             # the lock works on the same (whitened) signal the stream will carry
    z, fe = A.frontend(raw, seconds, prior=prior, ctab=False)
    return dict(fp=float(fe["fp"]), P=float(fe["P"]), h=np.asarray(fe["h"]), s0=float(fe["pos"][0]), sg=int(fe["sgn"][0]))


def open_stream(raw_first, seconds, prior=None, refit=True):
    """Acquire on raw_first (the stream's first samples), return a Stream3 fed with them and tracking."""
    aq = acquire(raw_first, seconds, prior)
    st = Stream3(aq["fp"], aq["P"], aq["h"], aq["s0"], aq["sg"])
    st.feed(raw_first)
    um = st.use_models; st.use_models = 0                           # (the running models start after the first re-fit)
    st.track()
    if refit and st.refit_h():                                      # the first response was fitted on a wobbling phase
        pass
    s0 = st.syncs[0][0]; sg = st.syncs[0][1]
    st.syncs = []; st.next_pred = s0; st.next_sg = sg; st.use_models = um; st.track()
    return st


# ============================================================================================ device (GPU or C library)
_SRC = os.path.join(HERE, "fold3.cu")
PAR_DT = np.dtype([("syn", "f8"), ("rf", "f8"), ("th0", "f4"), ("th1", "f4"), ("w2", "f4"), ("tau0", "f4"), ("tmin", "f4"),
                   ("tmax", "f4"), ("NS", "i4"), ("nct", "i4")])           # = struct FieldPar (48 bytes)
NKV = FL + 1400; KOFF = 300


def chol_name(bw):
    """Factorization kernel sized to the band (its inner loops run to 96, 112 or 128)."""
    return "k_chol96" if bw + 1 <= 96 else "k_chol104" if bw + 1 <= 104 else "k_chol112" if bw + 1 <= 112 else "k_chol"


SEED_ON = int(os.environ.get("ATSC_SEED", "1"))
REV_ON = int(os.environ.get("ATSC_REV", "1"))
DROP_PHASE = int(os.environ.get("ATSC_DROP_PHASE", "1"))    # +1 / -1: sign of the phase jump at a sample gap; 0: old model


def join_dirs(lev_f, hl_f, lev_b, hl_b, seg_b=312):
    """A field whose samples have a gap (the dongle lost a packet): decoded forward up to the gap and backward from the
    next field sync down to it. lev_b / hl_b are in the backward decode's own order; seg_b = how many of its segments
    were decided. Per segment the direction with the lower cost is kept; what neither reached stays marked lost."""
    lb = np.asarray(lev_b)[::-1]; hb = np.asarray(hl_b, np.float32)[:312][::-1].copy()
    if seg_b < 312: hb[:312 - max(seg_b, 0)] = 9.0
    lev = np.array(lev_f, copy=True); hl = np.array(hl_f, np.float32, copy=True)[:312]
    use_b = hb < hl
    for s_ in np.flatnonzero(use_b):
        lev[12 + 828 * s_:12 + 828 * (s_ + 1)] = lb[12 + 828 * s_:12 + 828 * (s_ + 1)]; hl[s_] = hb[s_]
    if use_b[0]: lev[:12] = lb[:12]
    return lev, hl




def _rseed_table():
    """[set of trellis states after a symbol, level index of that symbol] -> set of states before it (0: impossible)."""
    nbr, blv, bmk = DFA_R; t = np.zeros((256, 8), np.uint8)
    for m in range(256):
        for j in range(int(nbr[m])): t[m, (int(blv[m, j]) + 7) // 2] = bmk[m, j]
    return t


RSEED = _rseed_table()


def end_seed(final_masks, last_levels):
    """Start state for the next field from the end of this one. A field's first 12 steps repeat the previous field's last
    12 symbols (one per trellis encoder), so the next field starts from each encoder's state before its last symbol.
    final_masks: the best path's 12 state sets after the last step; last_levels: the last 12 decided level indices."""
    seed = np.zeros(12, np.uint8)
    for i in range(12):
        e = int(ES[NSTEP - 12 + i]); pm = int(RSEED[int(final_masks[e]), int(last_levels[i]) & 7])
        if not pm: return None
        seed[e] = pm
    return seed


BSEED_ON = int(os.environ.get("ATSC_BSEED", "1"))
BS_SEG = 4                                              # segments of the next field that give a field's end state
BS_H = 1.55                                             # ...used only if they decoded cleanly (a wrong lock shows 1.7+)
REV_WAIT = 0.7                                          # s a backward pass waits for that state before it starts blind
_BS = {}


def bseed_from_start(lev):
    """The trellis states at the END of a field - what a backward decode of it starts from - taken from the first
    decoded levels of the NEXT field: each encoder's trellis is run backward over the next field's first BS_SEG segments
    down to its first data symbol. A backward decode started blind fails to lock almost half the time (time reversed,
    the echoes come before the main path); started from these states it does not need to lock at all.
    Returns the 12 state sets, or None if the levels are not a valid trellis sequence."""
    if "steps" not in _BS:
        e = np.asarray(ES[12:12 + 828 * BS_SEG]); _BS["steps"] = [np.flatnonzero(e == i)[::-1] + 12 for i in range(12)]
        _BS["tab"] = RSEED.tolist()
    tab = _BS["tab"]; lev = np.asarray(lev); out = np.zeros(12, np.uint8)
    for i in range(12):
        m = 0xFF
        for lv in lev[_BS["steps"][i]].tolist():
            m = tab[m][lv & 7]
            if not m: return None
        out[i] = m
    return out


def fseed_from_end(lev):
    """Start state for the next field (as end_seed gives it) from a field's decoded levels alone: each encoder's
    trellis run forward over the last BS_SEG segments. For fields whose end was decoded by a backward pass."""
    if "fsteps" not in _BS:
        e = np.asarray(ES[NSTEP - 828 * BS_SEG:]); _BS["fsteps"] = [np.flatnonzero(e == i) + NSTEP - 828 * BS_SEG for i in range(12)]
        nbr, blv, bmk = DFA_F; t = np.zeros((256, 8), np.uint8)
        for m in range(256):
            for j in range(int(nbr[m])): t[m, (int(blv[m, j]) + 7) // 2] = bmk[m, j]
        _BS["ftab"] = t.tolist()
    tab = _BS["ftab"]; lev = np.asarray(lev); masks = np.zeros(12, np.uint8)
    for i in range(12):
        m = 0xFF
        for lv in lev[_BS["fsteps"][i]].tolist():
            m = tab[m][lv & 7]
            if not m: return None
        masks[i] = m
    return end_seed(masks, lev[NSTEP - 12:])


class BeamBufLayout:
    size = (2 * MMAX * 4 + 2 * MMAX * HB + 2 * MMAX * 12 + NCK * MMAX * 4 + NCK * MMAX * HB + NCK * MMAX * 12 + NCK * 16
            + 8 * MMAX * 4 + MMAX * 4 + 4)


class Device3:
    """kind 'gpu' (CuPy) or 'cpu' (C library built from the same source). decode(jobs) -> per job levels + health."""
    SUB = int(os.environ.get("ATSC_SUB", 6))   # fields per model sub-batch on the GPU (bounds scratch memory)

    def __init__(self, kind="auto", track=64, threads=None, profile=False, lineinfo=False):
        self.track = int(track); self.kind = None; self.err = None; self.name = ""; self.profile = profile; self.lineinfo = lineinfo
        if kind in ("auto", "gpu"):
            try:
                self._init_gpu(); self.kind = "gpu"
            except Exception as ex:
                self.err = f"{ex.__class__.__name__}: {ex}"
                if kind == "gpu": raise
        if self.kind is None:
            self._init_cpu(); self.kind = "cpu"
        self.threads = threads or max(1, min(8, (os.cpu_count() or 2) - 1))
        self.timing = {}

    def _ms(self):
        return 64 if self.track <= 64 else (128 if self.track <= 128 else 0)

    # ---------------------------------------------------------------- setup
    def _init_gpu(self):
        import cupy as cp
        self.cp = cp
        self.mod = cp.RawModule(code=open(_SRC).read(), options=("--std=c++14",) + (("-DPROF",) if self.profile else ()) + (("-lineinfo",) if self.lineinfo else ()))
        self.kf = {n: self.mod.get_function(n) for n in ("k_prep", "k_foot", "k_gtab", "k_qtab", "k_chol", "k_chol112", "k_chol104", "k_chol96", "k_beamG", "k_beamU64", "k_beamU128")}
        p = cp.cuda.runtime.getDeviceProperties(0); self.name = p["name"].decode()
        self.dfa = {r: tuple(cp.asarray(np.ascontiguousarray(a).ravel()) for a in (DFA_R if r else DFA_F)) for r in (False, True)}
        self.es = {r: cp.asarray(np.ascontiguousarray(ES[::-1] if r else ES, np.int8)) for r in (False, True)}
        self.ks = {r: cp.asarray(np.ascontiguousarray((FL + 836 - KS[::-1]) if r else KS, np.int32)) for r in (False, True)}

    def prof(self, reset=False):
        """Profiling build only: per-stage GPU clock cycles accumulated by the kernels (thread 0 of each block)."""
        cp = self.cp; ptr = self.mod.get_global("prof_acc"); a = cp.ndarray((64,), cp.uint64, memptr=ptr)
        v = a.get().astype(np.float64)
        if reset: a.fill(0)
        return v

    def set_wcap(self, v):
        """Per-field budget for the wide (recovery) search, in path-steps; live TV bounds it so one bad field cannot
        freeze the picture. Recordings use no limit."""
        v = int(min(v, 1 << 62)); self.wcap = v
        if self.kind == "gpu":
            cp = self.cp; cp.ndarray((1,), cp.int64, memptr=self.mod.get_global("g_wcap"))[...] = v
        elif self.kind == "cpu":
            self.lib.k_set_wcap(ctypes.c_longlong(v))

    def set_safe(self, on):
        """Testing: every fast-search step synchronizes the whole block (the slower, older order of work)."""
        if self.kind == "gpu":
            self.cp.ndarray((1,), self.cp.int32, memptr=self.mod.get_global("g_safe"))[...] = int(bool(on))

    def dbg_check(self, where=""):
        """Index guards in the search kernels (dchk): log the first out-of-range index seen, then clear it."""
        if self.kind != "gpu": return None
        cp = self.cp; g = cp.ndarray((8,), cp.int32, memptr=self.mod.get_global("g_dbg")); v = cp.asnumpy(g)
        if v[0] == 0: return None
        g[...] = 0
        msg = f"decoder check {where}: index out of range at site {v[0]} (value {v[1]}, allowed {v[2]}..{v[3]}, context {v[4]} {v[5]}) - clamped, decoding continues"
        self.timing["dbg_n"] = self.timing.get("dbg_n", 0) + 1; self.timing["dbg"] = f"{self.timing['dbg_n']} decoder checks (last: site {v[0]}, value {v[1]}, allowed {v[2]}..{v[3]})"
        if self.timing["dbg_n"] <= 12: print(msg, flush=True)
        return msg

    def set_tthr(self, v, vw=None):
        """Searches keep only paths within v (fast search) / vw (wide search: acquisition, recoveries) cost units of the
        best, never more than their usual counts; None = no limit. Live TV uses 48 / 96: about half the tracking paths and
        half the recovery work on a clean signal, every packet still decoded in tests."""
        v = float(1e30 if v is None else v); vw = float(1e30 if vw is None else vw); self.tthr = (v, vw)
        if self.kind == "gpu":
            cp = self.cp
            cp.ndarray((1,), cp.float32, memptr=self.mod.get_global("g_tthr"))[...] = v
            cp.ndarray((1,), cp.float32, memptr=self.mod.get_global("g_tthr_w"))[...] = vw
        elif self.kind == "cpu":
            self.lib.k_set_tthr(ctypes.c_float(v)); self.lib.k_set_tthr_w(ctypes.c_float(vw))

    def _init_cpu(self):
        names = {"win32": "fold3.dll", "darwin": "libfold3.dylib"}
        self.lib = ctypes.CDLL(os.path.join(HERE, names.get(sys.platform, "libfold3.so"))); self.name = f"CPU ({os.cpu_count()} threads)"
        P = ctypes.c_void_p; I = ctypes.c_int; LL = ctypes.c_longlong
        self.lib.k_prep.argtypes = [P, P, P, P, I, P, P, I, I, P, P, I, I]
        self.lib.k_foot.argtypes = [P, P, I, P, P, I, P, P, I, P, P, P, I]
        self.lib.k_gtab.argtypes = [P, P, P, I, P, I]
        self.lib.k_qtab.argtypes = [P, P, I, P, P, P, I]
        for nm in ("k_chol", "k_chol112", "k_chol104", "k_chol96"): getattr(self.lib, nm).argtypes = [P, P, I, I, I, P, P, P, P, I, P, I]
        self.lib.k_set_wcap.argtypes = [LL]
        self.lib.k_set_tthr.argtypes = [ctypes.c_float]; self.lib.k_set_tthr_w.argtypes = [ctypes.c_float]
        self.lib.k_beamG.argtypes = [P, P, P, P, I, I, I, I, P, P, P, P, P, P, P, LL, LL, P, I, I]
        for ms in (64, 128):
            getattr(self.lib, f"k_beamU{ms}").argtypes = [P, P, P, P, I, I, I, P, P, P, P, P, P, P, LL, LL, P, I, I]

    # ---------------------------------------------------------------- per-field inputs (host)
    def _host_inputs(self, job, rev):
        """y (complex64, forward orientation unless rev), FieldPar, kv, ctab (complex64)."""
        ct = job["ct"]; kv, _ = known_values(job["sg0"], job["sg1"]); rf = float(job["rf"])
        par = np.zeros(1, PAR_DT)[0]
        if not rev:
            y = job["y"]; syn = float(job["syn"]); cta = ct
            par["th0"], par["th1"] = job["th0"], job["th1"]
        else:                                # backward problem: anchored at the next sync, time reversed (prepared first)
            syn_b = float(job["syn_next"]) - FL / rf
            y = self._prep_rev(job, syn_b)[::-1].copy(); KR = FL + 836
            cta = dict(ctab=ct["ctab"][::-1].copy(), tau0=-(ct["tau0"] + (len(ct["ctab"]) - 1) / 64), tmin=-ct["tmax"], tmax=-ct["tmin"])
            syn = len(y) - 1 - syn_b - KR / rf
        par["syn"], par["rf"], par["w2"] = syn, rf, 2.0 / job["s2"]
        par["tau0"], par["tmin"], par["tmax"], par["NS"], par["nct"] = cta["tau0"], cta["tmin"], cta["tmax"], len(y), len(cta["ctab"])
        bw = int(min(QS - 1, np.ceil(cta["tmax"] - cta["tmin"]) + 2))
        return y, par, kv, cta["ctab"], bw

    def _prep_rev(self, job, syn):
        """Known symbols and pilot removed (forward orientation, anchored at syn) - for the backward problem."""
        sub = dict(job); sub["syn"] = syn
        if "thb" in job: sub["th0"], sub["th1"] = job["thb"]           # the phase line that holds after the gap
        y, par, kv, ctab, bw = self._host_inputs(sub, False)
        if self.kind == "cpu":
            return self._prep_cpu(y, par, kv, ctab)
        cp = self.cp
        yr, yi, kvd, cre, cim, pard = self._stage_gpu([(y, par, kv, ctab, bw)])
        NS = len(y); orr = cp.zeros(NS, cp.float32); oi = cp.zeros(NS, cp.float32)
        self.kf["k_prep"](((NS + 255) // 256, 1), (256,), (yr, yi, orr, oi, np.int32(NS), pard, kvd, np.int32(NKV), np.int32(KOFF),
                                                        cre, cim, np.int32(len(ctab))))
        return (cp.asnumpy(orr) + 1j * cp.asnumpy(oi)).astype(np.complex64)

    # ---------------------------------------------------------------- CPU
    def _prep_cpu(self, y, par, kv, ctab):
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        NS = len(y); yr = np.ascontiguousarray(y.real, np.float32); yi = np.ascontiguousarray(y.imag, np.float32)
        orr = np.zeros(NS, np.float32); oi = np.zeros(NS, np.float32); pa = np.array([par], PAR_DT)
        cre = np.ascontiguousarray(ctab.real, np.float32); cim = np.ascontiguousarray(ctab.imag, np.float32)
        self.lib.k_prep(ptr(yr), ptr(yi), ptr(orr), ptr(oi), NS, ptr(pa), ptr(kv), NKV, KOFF, ptr(cre), ptr(cim), len(cre), 0)
        return (orr + 1j * oi).astype(np.complex64)

    def _model_cpu(self, job, rev=False):
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        y, par, kv, ctab, bw = self._host_inputs(job, rev); n = NSTEP; pa = np.array([par], PAR_DT); NS = len(y)
        cre = np.ascontiguousarray(ctab.real, np.float32); cim = np.ascontiguousarray(ctab.imag, np.float32)
        if rev:
            orr = np.ascontiguousarray(y.real, np.float32); oi = np.ascontiguousarray(y.imag, np.float32)
        else:
            pp = self._prep_cpu(y, par, kv, ctab); orr = np.ascontiguousarray(pp.real); oi = np.ascontiguousarray(pp.imag)
        ks = np.ascontiguousarray((FL + 836 - KS[::-1]) if rev else KS, np.int32)
        uu = np.zeros(n, np.float32); m0 = np.zeros(n, np.int32); zz = np.zeros(n, np.float32)
        self.lib.k_foot(ptr(orr), ptr(oi), NS, ptr(pa), ptr(ks), n, ptr(cre), ptr(cim), len(cre), ptr(uu), ptr(m0), ptr(zz), 0)
        G = np.zeros((NPH + 2) * NDK, np.float32); self.lib.k_gtab(ptr(pa), ptr(cre), ptr(cim), len(cre), ptr(G), 0)
        Q = np.zeros(n * QS, np.float32); self.lib.k_qtab(ptr(uu), ptr(ks), n, ptr(pa), ptr(G), ptr(Q), 0)
        nch = (n + CH_B - 1) // CH_B
        work = np.zeros(4, np.int32); T = np.zeros(n * QS, np.float16); Dk = np.zeros(n, np.float32); fv = np.zeros(n, np.float32)
        bwf = np.array([bw], np.int32)
        for c in range(nch):
            getattr(self.lib, chol_name(bw))(ptr(Q), ptr(zz), n, CH_B, CH_W, ptr(work), ptr(T), ptr(Dk), ptr(fv), nch, ptr(bwf), c)
        return T, Dk, fv, bw

    def _beam_cpu(self, T, Dk, fv, bw, rev=False):
        ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        n = len(Dk); nbr, blv, bmk = DFA_R if rev else DFA_F
        es = np.ascontiguousarray((ES[::-1] if rev else ES), np.int8)
        bufs = np.zeros(BeamBufLayout.size + 64, np.uint8); ctl = np.zeros(16, np.int32); ctl[13] = 1
        out = np.zeros(n, np.int8); health = np.zeros(320, np.float32); fids = np.zeros(1, np.int32)
        ms = self._ms(); common = (ptr(T), ptr(Dk), ptr(fv), ptr(es), n, bw, self.track)
        tail = (ptr(nbr), ptr(blv), ptr(bmk), ptr(bufs), ptr(ctl), ptr(out), ptr(health), 1 << 40, n, ptr(fids), 1, 0)
        for _ in range(10000):
            if ctl[9]: break
            if not ms: self.lib.k_beamG(*common, ms, *tail)
            else: getattr(self.lib, f"k_beamU{ms}")(*common, *tail)
        return out, health[:312].copy(), ctl.copy()

    def decode_one_cpu(self, job):
        T, Dk, fv, bw = self._model_cpu(job)
        lev, health, ctl = self._beam_cpu(T, Dk, fv, bw)
        del T
        bad = np.flatnonzero(health > 2.0)
        if job["drop"] and len(bad):
            T, Dk, fv, bw = self._model_cpu(job, rev=True)
            levb, hb, _ = self._beam_cpu(T, Dk, fv, bw, rev=True)
            lev, health = self._splice(lev, health, levb[::-1].copy(), hb, bad)
        return dict(index=job["index"], levels=lev, health=health, restarts=int(ctl[10]), rewinds=int(ctl[11]))

    def _splice(self, lev, health, levb, hb_rev, bad):
        hb = hb_rev[::-1].copy(); cut = max(int(bad[0]) - 2, 0); k = 12 + 828 * cut      # backward health is in decode order
        return np.concatenate([lev[:k], levb[k:]]), np.concatenate([health[:cut], hb[cut:]])

    # ---------------------------------------------------------------- batch
    def decode(self, jobs):
        if not jobs: return []
        if self.kind == "cpu":
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.threads) as ex:
                return list(ex.map(self.decode_one_cpu, jobs))
        out = []
        ch = self._gpu_chunk()
        for a in range(0, len(jobs), ch):
            out += self._decode_gpu(jobs[a:a + ch])
        return out

    # ---------------------------------------------------------------- GPU
    GPU_MAX_FIELDS = 128

    def _gpu_chunk(self):
        """Fields per GPU pass, sized so everything stays in dedicated graphics memory (Windows would otherwise
        spill into system memory and slow to a crawl)."""
        cp = self.cp; cp.get_default_memory_pool().free_all_blocks()
        free, total = cp.cuda.runtime.memGetInfo()
        per = NSTEP * QS * 2 + NSTEP * 9 + BeamBufLayout.size + 4096
        temps = self.SUB * (NSTEP * QS * 4 + NSTEP * 16 + (NPH + 2) * NDK * 4)
        room = int(free * 0.85) - temps - (512 << 20)
        return max(1, min(self.GPU_MAX_FIELDS, room // per))
    def _stage_gpu(self, items):
        """Upload a sub-batch: y (padded), FieldPar, kv, ctab."""
        cp = self.cp; F = len(items); NSM = max(len(it[0]) for it in items); NCT = max(len(it[3]) for it in items)
        yr = np.zeros((F, NSM), np.float32); yi = np.zeros((F, NSM), np.float32); kv = np.zeros((F, NKV), np.float32)
        cre = np.zeros((F, NCT), np.float32); cim = np.zeros((F, NCT), np.float32); pa = np.zeros(F, PAR_DT)
        for i, (y, par, k_, ctab, bw) in enumerate(items):
            yr[i, :len(y)] = y.real; yi[i, :len(y)] = y.imag; kv[i] = k_; cre[i, :len(ctab)] = ctab.real; cim[i, :len(ctab)] = ctab.imag; pa[i] = par
        return (cp.asarray(yr), cp.asarray(yi), cp.asarray(kv), cp.asarray(cre), cp.asarray(cim), cp.asarray(pa.view(np.uint8)))

    def _models_gpu(self, jobs, rev, T, Dk, fv, bws, tm=None, slots=None):
        """Models of `jobs` into T/Dk/fv: field i goes to slot slots[i] (default i)."""
        slots = list(range(len(jobs))) if slots is None else list(slots)
        cp = self.cp; n = NSTEP; i32 = np.int32; t0 = time.time(); tm = self.timing if tm is None else tm
        acc = {"host": 0.0, "foot": 0.0, "band": 0.0, "chol": 0.0}
        def mark():
            e = cp.cuda.Event(); e.record(); return e
        evs = []                                          # timing read once at the end: no host-GPU wait per group
        for s0 in range(0, len(jobs), self.SUB):
            th = time.time(); sub = jobs[s0:s0 + self.SUB]; cache = getattr(self, "_hi_cache", {})
            items = [(cache.pop(id(j), None) if not rev else None) or self._host_inputs(j, rev) for j in sub]; F = len(sub)
            acc["host"] += time.time() - th; e0 = mark()
            NSM = max(len(it[0]) for it in items); NCT = max(len(it[3]) for it in items)
            yr, yi, kvd, cre, cim, pard = self._stage_gpu(items)
            if not rev:
                orr = cp.zeros((F, NSM), cp.float32); oi = cp.zeros((F, NSM), cp.float32)
                self.kf["k_prep"](((NSM + 255) // 256, F), (256,), (yr, yi, orr, oi, i32(NSM), pard, kvd, i32(NKV), i32(KOFF), cre, cim, i32(NCT)))
            else:
                orr, oi = yr, yi
            uu = cp.empty(F * n, cp.float32); m0 = cp.empty(F * n, cp.int32); zz = cp.empty(F * n, cp.float32)
            self.kf["k_foot"]((min(4096, (n + 255) // 256), F), (256,), (orr, oi, i32(NSM), pard, self.ks[rev], i32(n), cre, cim, i32(NCT), uu, m0, zz))
            e1 = mark(); G = cp.empty(F * (NPH + 2) * NDK, cp.float32); Q = cp.empty(F * n * QS, cp.float32)
            self.kf["k_gtab"]((NPH + 2, F), (160,), (pard, cre, cim, i32(NCT), G))
            self.kf["k_qtab"]((min(8192, (n * QS + 255) // 256), F), (256,), (uu, self.ks[rev], i32(n), pard, G, Q))
            del uu, m0, orr, oi, G
            bw_sub = [it[4] for it in items]; bws += bw_sub; kn = chol_name(max(bw_sub))
            nch = max(1, min(n // 2048, self._chol_slots(kn) // F))   # chunks per field so the blocks fill whole rounds
            B = -(-n // nch)
            e2 = mark(); work = cp.asarray(np.array(slots[s0:s0 + F], np.int32))    # output slot of each field
            self.kf[kn]((F * nch,), (128,), (Q, zz, i32(n), i32(B), i32(CH_W), work, T, Dk, fv,
                                             i32(nch), cp.asarray(np.array(bw_sub, np.int32))))
            e3 = mark(); evs.append((e0, e1, e2, e3))
            del Q, zz, work
        if evs: evs[-1][3].synchronize()
        for e0, e1, e2, e3 in evs:
            acc["foot"] += cp.cuda.get_elapsed_time(e0, e1) / 1e3; acc["band"] += cp.cuda.get_elapsed_time(e1, e2) / 1e3
            acc["chol"] += cp.cuda.get_elapsed_time(e2, e3) / 1e3
        cp.cuda.get_current_stream().synchronize(); tm["model_s"] = time.time() - t0
        for k_, v_ in acc.items(): tm[k_ + "_s"] = v_

    def _chol_slots(self, kn):
        """How many blocks of factorization kernel `kn` the card runs at once (registers decide: 128 threads each)."""
        c = getattr(self, "_cslots", None)
        if c is None: c = self._cslots = {}
        if kn not in c:
            cp = self.cp; sms = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
            try:
                regs = int(self.kf[kn].attributes["num_regs"])
                per_warp = -(-regs * 32 // 256) * 256
                bps = max(1, min(12, 65536 // (4 * per_warp)))
            except Exception:
                bps = {"k_chol96": 4, "k_chol104": 3, "k_chol112": 3, "k_chol": 3}.get(kn, 3)
            c[kn] = sms * bps
        return c[kn]

    def _beam_async(self, F, n, bw, T, Dk, fv, es, nbr, blv, bmk, bufs, ctl_d, out, health, ms, tm=None):
        """All fields in one launch; each block switches between the wide and the fast search on the GPU by itself.
        Launches are bounded (path-steps budget) so no single launch runs long; the host relaunches unfinished fields."""
        cp = self.cp; i32 = np.int32; launches = 0; t_last = time.time()
        fid_all = np.arange(F, dtype=np.int32)
        while True:
            c = cp.asnumpy(ctl_d).reshape(F, 16); todo = fid_all[c[:, 9] == 0]
            if not len(todo): break
            fids = cp.asarray(todo)
            if ms:
                self.kf[f"k_beamU{ms}"]((len(todo),), (ms * 4,), (T, Dk, fv, es, i32(n), i32(bw), i32(self.track), nbr, blv, bmk, bufs, ctl_d,
                                                                 out, health, np.int64(6_000_000), np.int64(n), fids, i32(len(todo))))
            else:
                self.kf["k_beamG"]((len(todo),), (256,), (T, Dk, fv, es, i32(n), i32(bw), i32(self.track), i32(0), nbr, blv, bmk, bufs, ctl_d,
                                                         out, health, np.int64(6_000_000), np.int64(n), fids, i32(len(todo))))
            cp.cuda.get_current_stream().synchronize(); launches += 1; self.dbg_check("(batch)")
            if launches > 2000: raise RuntimeError("GPU search did not finish (2000 launches)")
        gs = cp.asnumpy(ctl_d).reshape(F, 16)[:, 15].astype(np.float64)
        (self.timing if tm is None else tm).update(wide_steps=float(gs.mean()), wide_steps_max=float(gs.max()), launches=launches)

    def _model_stage(self, jobs, rev=False):
        cp = self.cp; F = len(jobs); n = NSTEP; tm = {}
        T = cp.zeros(F * n * QS, cp.float16); Dk = cp.zeros(F * n, cp.float32); fv = cp.zeros(F * n, cp.float32); bws = []
        self._models_gpu(jobs, rev, T, Dk, fv, bws, tm)
        return dict(jobs=jobs, rev=rev, T=T, Dk=Dk, fv=fv, bw=max(bws), tm=tm)

    def _search_stage(self, st):
        cp = self.cp; jobs, rev, T, Dk, fv, bw, tm = st["jobs"], st["rev"], st["T"], st["Dk"], st["fv"], st["bw"], st["tm"]
        F = len(jobs); n = NSTEP
        nbr, blv, bmk = self.dfa[rev]; es = self.es[rev]; ms = self._ms()
        bufs = cp.zeros(F * BeamBufLayout.size + 64, cp.uint8); ctl = np.zeros((F, 16), np.int32); ctl[:, 13] = 1
        ctl_d = cp.asarray(ctl); out = cp.zeros(F * n, cp.int8); health = cp.zeros(F * 320, cp.float32)
        t0 = time.time(); self._beam_async(F, n, bw, T, Dk, fv, es, nbr, blv, bmk, bufs, ctl_d, out, health, ms, tm)
        tm["beam_s"] = time.time() - t0
        ctl_h = cp.asnumpy(ctl_d).reshape(F, 16); out_h = cp.asnumpy(out).reshape(F, n); hl = cp.asnumpy(health).reshape(F, 320)[:, :312]
        st.clear(); del T, Dk, fv, bufs, out, health, ctl_d
        return out_h, hl, ctl_h

    def _finish(self, jobs, out_h, hl, ctl_h, allow_rev=True):
        res = [dict(index=jb["index"], levels=out_h[i].copy(), health=hl[i].copy(), restarts=int(ctl_h[i, 10]), rewinds=int(ctl_h[i, 11]))
               for i, jb in enumerate(jobs)]
        need = [i for i, jb in enumerate(jobs) if jb["drop"] and ctl_h[i, 9] and (res[i]["health"] > 2.0).any()]
        self.timing["rev_needed"] = self.timing.get("rev_needed", 0) + len(need)
        if need and allow_rev:                                          # fields with a USB sample drop: decode backwards too and splice
            ob, hb, _ = self._search_stage(self._model_stage([jobs[i] for i in need], rev=True))
            for q, i in enumerate(need):
                bad = np.flatnonzero(res[i]["health"] > 2.0)
                res[i]["levels"], res[i]["health"] = self._splice(res[i]["levels"], res[i]["health"], ob[q][::-1].copy(), hb[q], bad)
        return res

    def _decode_gpu(self, jobs, rev=False):
        st = self._model_stage(jobs, rev); tm = st["tm"]
        out_h, hl, ctl_h = self._search_stage(st)
        self.timing.update(tm); self.cp.get_default_memory_pool().free_all_blocks()
        if rev: return out_h, hl, ctl_h
        return self._finish(jobs, out_h, hl, ctl_h)

    def pool_slots(self):
        """Fields kept on the card at once by decode_pipe (each needs ~73 MB), bounded by what the search kernel can run
        side by side (4 fields per multiprocessor at 64 paths, 2 at 128)."""
        if self.kind != "gpu": return 1
        cp = self.cp; cp.get_default_memory_pool().free_all_blocks()
        free, total = cp.cuda.runtime.memGetInfo()
        per = NSTEP * QS * 2 + NSTEP * 9 + 320 * 4 + BeamBufLayout.size + 4096
        temps = self.SUB * (NSTEP * QS * 6 + NSTEP * 32 + (NPH + 2) * NDK * 4)
        room = int(free * 0.85) - temps - (1024 << 20)
        sms = cp.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]
        ms = self._ms(); cap = sms * (4 if ms == 64 else 2 if ms == 128 else 2)
        return int(max(8, min(cap, room // per)))

    pipe_chunk = pool_slots

    def decode_pipe(self, batches, deadline=None):
        """Decode a stream of batches. GPU: a driver thread keeps the card busy (see _pipe_gen) while the caller turns
        results into packets - the caller never stalls the GPU. Results per input batch, in order. CPU: one at a time."""
        if self.kind != "gpu":
            for jobs in batches:
                yield jobs, self.decode(jobs)
            return
        import queue as _q, threading as _th
        outq = _q.Queue(maxsize=512); stop = _th.Event()     # roomy: a burst of finished fields must not make the GPU wait

        def drive():
            try:
                for item in self._pipe_gen(batches, stop, deadline):
                    while not stop.is_set():
                        try: outq.put(("r", item), timeout=0.2); break
                        except _q.Full: pass
                    if stop.is_set(): break
                outq.put(("end", None))
            except BaseException as ex:
                outq.put(("err", ex))

        th = _th.Thread(target=drive, daemon=True, name="fold3-gpu"); th.start()
        try:
            while True:
                kind, val = outq.get()
                if kind == "end": return
                if kind == "err": raise val
                yield val
        finally:
            stop.set()

    def _pipe_gen(self, batches, stop_outer, deadline=None):
        """Decode a stream of batches with a continuous pool of fields on the card. One thread drives the GPU in a fixed
        order - build the models of waiting fields into every free slot, then one search launch over the whole pool, then
        collect finished fields - because on Windows two GPU queues take turns rather than run together. A slow field (a
        long recovery) only holds its own slot. Input batches are pulled by a helper thread (no GPU work there), results
        come back per input batch, in order. CPU: one batch at a time."""
        import queue as _q, threading as _th
        from collections import deque
        cp = self.cp; n = NSTEP; i32 = np.int32; S = self.pool_slots()
        T = cp.zeros(S * n * QS, cp.float16); Dk = cp.zeros(S * n, cp.float32); fv = cp.zeros(S * n, cp.float32)
        bufs = cp.zeros(S * BeamBufLayout.size + 64, cp.uint8); ctl = cp.zeros((S, 16), cp.int32)
        out = cp.zeros(S * n, cp.int8); health = cp.zeros(S * 320, cp.float32)
        inq = _q.Queue(maxsize=2); stop = stop_outer
        stat = dict(model_s=0.0, fields=0, launches=0, search_s=0.0, wide=[], slots=S, active_sum=0, dropped=0, full_t=0.0, full_n=0)
        self._hi_cache = {}; t_cycle = time.time(); resid = []     # time each finished field spent in the pool
        # Start states. A field normally starts blind (trellis states unknown: 4096 paths at first, and now and then the
        # states get fixed wrongly, which costs a long recovery ladder in its first segments - most fields that live TV
        # gave up on). The field before it knows those states when it ends. So: a field whose predecessor has finished
        # starts from them (64 paths from the first step), and a field that is in trouble in its first segments is
        # restarted from them as soon as its predecessor is done. mode: 0 blind, 1 started seeded, 2 restarted seeded,
        # 3 seeded start failed -> restarted blind.
        BB = BeamBufLayout.size; OFF_HIST = 2 * MMAX * 4; OFF_MASK = OFF_HIST + 2 * MMAX * HB
        OFF_CK = OFF_MASK + 2 * MMAX * 12 + NCK * MMAX * 4 + NCK * MMAX * HB + NCK * MMAX * 12; OFF_SEGINC = BB - 4
        seeds = {}; mode = {}; use_seed = bool(SEED_ON)
        seed_row = cp.zeros(16, cp.int32); seed_row[1] = 1; seed_row[3] = -2000; seed_row[4] = -1; seed_row[7] = -100; seed_row[12] = -1
        stat.update(seeded=0, reseeded=0, unseeded=0, rev_needed=0, rev_done=0, rev_gap=0, rev_stuck=0)

        rq = set(); rev_part = {}; cancelled = set(); rev_key = {}; rev_of = {}
        # A field's end state from the next field's beginning (see bseed_from_start): backward passes start from it.
        use_bseed = bool(BSEED_ON); bseeds = {}; fin_start = {}; fslot = {}; slot_fi = {}; rev_t = {}; t_att = {}; t_in = {}
        stale = set(); cbox = [None]; hbox = [None]; holds = deque(maxlen=420)
        stat.update(rev_start=0, rev_burst=0, rev_seeded=0, rev_met=0, hold_max=0.0, gave_up=0)
        plog = [] if os.environ.get("ATSC_POOLLOG") else None; stat["log"] = plog     # debugging: what happened to which field, when

        marks = {}; slows = deque(); stat.update(slow="", hold_n=[0, 0, 0, 0])   # fields that took < 3 s, 3-5 s, 5-8 s, longer
        # Busy pool, or the first seconds of live TV (no neighbours' states yet, and the first field holds up the
        # picture): a backward pass that would start blind (fails about half the time, costs seconds) is not started,
        # and a field's backward pass ends when the field has been in the pool deadline + 2 s - what both passes
        # decoded is joined. (Without this, one slow field at the start could keep the picture far behind for minutes.)
        t_pool0 = time.time(); early_s = float(getattr(self, "early_s", 0.0) or 0.0); stat.update(blind_skipped=0, rev_capped=0)
        busy_now = [False]

        def ev(what, bid, idx, extra=""):
            if plog is not None: plog.append((round(time.time(), 2), what, jindex(bid, idx) if bid in pend else None, extra))
            m_ = marks.get((bid, idx))                         # the field's own short history (shown for the slowest one)
            if m_ is not None and len(m_) < 12: m_.append((time.time(), what + (" " + extra if extra else "")))

        def start_rev(bid, idx, why=None):                     # a backward pass for this field (it may still be decoding forward)
            key = (bid, idx)
            if key in rq: return
            rq.add(key); rwaiting.append((bid, idx, pend[bid]["jobs"][idx])); stat["rev_needed"] += 1; rev_t[key] = time.time()
            ev("backward wanted", bid, idx, "(" + (why or "stuck") + ")")
            stat["rev_gap" if _isdrop(pend[bid]["jobs"][idx]) else ("rev_" + why if why else "rev_stuck")] += 1

        def start_levels(fi):                                  # the first decoded levels of field fi, once they are known to be right
            if fi in fin_start: return fin_start[fi]
            sl = fslot.get(fi); c_ = cbox[0]
            if sl is None or c_ is None or sl in stale or sl not in active: return None
            if c_[sl, 9] or int(c_[sl, 10]) or int(c_[sl, 0]) < 12 + 828 * (BS_SEG + 4) + 127: return None
            h = hbox[0][sl, :BS_SEG + 1]
            if float(h.max()) >= BS_H or float(h.min()) <= 0: return None
            return cp.asnumpy(out[sl * n:sl * n + 12 + 828 * BS_SEG])

        def bseed_for(fi):                                     # end state of field fi (from field fi + 1), if known by now
            nonlocal use_bseed
            if not use_bseed or fi is None: return None
            if fi in bseeds: return bseeds[fi]
            try:
                done = (fi + 1) in fin_start; lev = start_levels(fi + 1)
                if lev is None: return None
                bs = bseed_from_start(lev)
            except Exception as ex:                            # never lose live TV over this: blind backward passes from here on
                use_bseed = False; stat["dbg"] = f"states from the next field switched off ({type(ex).__name__}: {ex})"; return None
            if bs is not None or done: bseeds[fi] = bs
            if len(bseeds) > 3000:
                for k_ in [k_ for k_ in bseeds if k_ < fi - 1000]: del bseeds[k_]
            return bs

        def finalize(bid, idx, lev, hl, crow, both=False):     # the field's result, exactly once
            P = pend[bid]; P["out"][idx] = lev; P["hl"][idx] = np.asarray(hl, np.float32); P["ctl"][idx] = crow; P["done"] += 1
            stat["fields"] += 1; ta = t_in.pop((bid, idx), None); rev_t.pop((bid, idx), None)
            if plog is not None: ev("done", bid, idx, f"{'both ' if both else ''}lost {int((np.asarray(hl) > 2.0).sum())} after {time.time() - (ta or 0):.2f}s")
            m_ = marks.pop((bid, idx), None)
            if ta is not None:
                tn = time.time(); hd = tn - ta; holds.append(hd); stat["hold_max"] = max(holds)
                stat["hold_n"][0 if hd < 3 else 1 if hd < 5 else 2 if hd < 8 else 3] += 1
                if hd >= 3.0 and m_ is not None:
                    slows.append((tn, hd, f"{hd:.1f} s: " + ", ".join(f"{w} at {t_ - ta:.1f}" for t_, w in m_)))
                while slows and slows[0][0] < tn - 10: slows.popleft()
                stat["slow"] = max(slows, key=lambda q_: q_[1])[2] if slows else ""
            fi = jindex(bid, idx)
            if use_bseed and fi is not None and float(np.max(P["hl"][idx][:BS_SEG + 1])) < BS_H:
                fin_start[fi] = np.array(lev[:12 + 828 * BS_SEG], np.int8)
                if len(fin_start) > 800:
                    for k_ in [k_ for k_ in fin_start if k_ < fi - 400]: del fin_start[k_]
            if both:
                stat["rev_done"] += 1
                if use_seed and fi is not None and fi not in seeds and float(np.max(P["hl"][idx][-(BS_SEG + 1):])) < BS_H:
                    sd = fseed_from_end(lev)              # its end came from the backward pass: still a start state for the next field
                    if sd is not None: seeds[fi] = sd
            if int((np.asarray(hl) > 2.0).sum()) > 60: stat["dropped"] += 1       # still mostly lost

        def try_join(key):
            if key in fwd_part and key in rev_part:
                of, hf, crow, _ = fwd_part.pop(key); ob, hb, seg_b = rev_part.pop(key); rq.discard(key)
                try: lev, hl2 = join_dirs(of, hf, ob, hb, seg_b)
                except Exception as ex: lev, hl2 = of, hf; stat["dbg"] = f"joining a forward and a backward decode failed ({ex})"
                finalize(key[0], key[1], lev, hl2, crow, both=True)

        def fwd_end(bid, idx, o, hl_, crow, timed):            # the forward pass of a field is over (finished, stuck or out of time)
            key = (bid, idx); job = pend[bid]["jobs"][idx]
            need = use_rev and isinstance(job, dict) and int((hl_ > 2.0).sum()) >= (1 if _isdrop(job) else 8)
            if key in rq:
                if not need and key not in rev_part:           # it made it after all: no backward pass needed
                    cancelled.add(key); finalize(bid, idx, o, hl_, crow); return
            elif not (need and (roomy_now[0] or not timed or _isdrop(job))):
                if need: stat["gave_up"] += 1
                finalize(bid, idx, o, hl_, crow); return       # (a field that only ran out of time because the whole pool is behind
            else:                                              #  gets no second pass: that would make the backlog worse)
                start_rev(bid, idx)
            bad = np.flatnonzero(hl_ > 1.6); first_bad = int(bad[0]) if len(bad) else 312
            goal = 12 + 828 * (312 - first_bad + 3) + 400         # backward steps until it is 3 segments past where forward stopped
            fwd_part[key] = (o, hl_, crow, goal)
            if key in rev_of: rev_goal[rev_of[key]] = goal
            try_join(key)

        def rev_end(sl, o, hl_, seg):                          # a backward pass is over
            key = rev_key.pop(sl); rev_slots.discard(sl); rev_goal.pop(sl, None); rev_of.pop(key, None)
            if key in cancelled or key[0] not in pend: cancelled.discard(key); rq.discard(key); rev_part.pop(key, None); return
            rev_part[key] = (o, hl_, seg); try_join(key)

        def drop_rev(key):                                     # no backward pass after all
            rq.discard(key); cancelled.discard(key)
            if key in fwd_part and key[0] in pend:
                of, hf, crow, _ = fwd_part.pop(key); finalize(key[0], key[1], of, hf, crow)

        roomy_now = [True]

        def extra_ok():                                        # room for one more backward pass that is not strictly needed?
            # (giving one to every field with a bad start or a deep recovery - about 23% of all fields - costs a second
            #  model each; the pool runs full and fields wait 10 s and more.)
            return len(rev_slots) + len(rwaiting) < max(4, S // 8) and len(active) + len(waiting) < 0.7 * S

        def jindex(bid, idx):
            jb = pend[bid]["jobs"][idx]
            return int(jb["index"]) if isinstance(jb, dict) and "index" in jb else None

        def seed_slot(sl, seed):
            b0 = sl * BB
            ctl[sl] = seed_row; health[sl * 320:(sl + 1) * 320] = 0
            bufs[b0:b0 + 4] = 0                                                          # cost of path 0
            bufs[b0 + OFF_HIST:b0 + OFF_HIST + MMAX * HB].view(cp.uint32)[0::MMAX] = 0      # its decision history
            bufs[b0 + OFF_MASK:b0 + OFF_MASK + 12] = cp.asarray(seed)                      # its 12 trellis state sets
            bufs[b0 + OFF_CK:b0 + OFF_CK + NCK * 16].view(cp.int32)[0::4] = -1             # no checkpoints yet
            bufs[b0 + OFF_SEGINC:b0 + OFF_SEGINC + 4] = 0
        self.timing = stat

        def reader():                                     # host side only: pulls input batches (may block on live data)
            try:
                for jobs in batches:
                    while not stop.is_set():
                        try: inq.put(("b", jobs), timeout=0.2); break
                        except _q.Full: pass
                    if stop.is_set(): return
                inq.put(("end", None))
            except BaseException as ex:
                inq.put(("err", ex))

        th = _th.Thread(target=reader, daemon=True, name="fold3-input"); th.start()
        nbr, blv, bmk = self.dfa[False]; es = self.es[False]; ms = self._ms()
        # Fields with a gap in their samples (the dongle lost a packet) cannot be decoded past the gap. Live TV decodes them
        # forward up to it and backward from the next field sync down to it, in this same pool: a backward field's id
        # carries a flag and the tables hold the forward set followed by the backward set (see FID_REV in fold3.cu).
        use_rev = bool(REV_ON) and deadline is not None and True in self.dfa and True in self.es
        if use_rev:
            nbr, blv, bmk = (cp.concatenate([self.dfa[False][i], self.dfa[True][i]]) for i in range(3))
            es = cp.concatenate([self.es[False], self.es[True]])
        rwaiting = deque(); rev_slots = set(); fwd_part = {}; rev_goal = {}
        free = list(range(S)); active = {}; waiting = deque(); pend = {}; next_bid = 0; bid_in = 0; ended = False; bwmax = 1
        zero_row = cp.zeros(16, cp.int32); zero_row[13] = 1

        def _isdrop(jb): return isinstance(jb, dict) and bool(jb.get("drop"))

        def take_input(block):
            nonlocal ended, bid_in
            while len(waiting) < S:                       # never hoard: what the pool cannot take stays with the caller
                                                          # (live TV skips ahead there when the decoder is behind)
                try:
                    kind, val = inq.get(timeout=0.2) if block else inq.get_nowait()
                except _q.Empty:
                    return
                block = False
                if kind == "end": ended = True; return
                if kind == "err": raise val
                pend[bid_in] = dict(n=len(val), jobs=list(val), out=[None] * len(val), hl=[None] * len(val), ctl=[None] * len(val), done=0, t=time.time())
                tin = time.time()
                for i, jb in enumerate(val): waiting.append((bid_in, i, jb)); t_in[(bid_in, i)] = tin; marks[(bid_in, i)] = []
                bid_in += 1

        try:
            with cp.cuda.Stream(non_blocking=True) as sst:
                while True:
                    if stop.is_set(): return
                    take_input(block=not active and not waiting and not rwaiting and not ended)
                    if not active and not waiting and not rwaiting:
                        if ended: break
                        continue
                    # 1. models for waiting fields, into every free slot (backward passes first: their batch is waiting on them)
                    t0 = time.time()
                    keep = []
                    while free and rwaiting:
                        bid_, idx_, jb_ = rwaiting.popleft(); key = (bid_, idx_); bws = []; tm = {}
                        if key in cancelled or not use_rev or bid_ not in pend: drop_rev(key); rev_t.pop(key, None); continue
                        bs = bseed_for(jindex(bid_, idx_))
                        if bs is None and use_bseed and t0 - rev_t.get(key, 0.0) < REV_WAIT:
                            keep.append((bid_, idx_, jb_)); continue      # the next field's start is not decoded yet: next round
                        if bs is None and busy_now[0] and not _isdrop(jb_):
                            stat["blind_skipped"] += 1; ev("backward not started (it would start blind, the pool is busy)", bid_, idx_)
                            drop_rev(key); rev_t.pop(key, None); continue
                        sl = free.pop()
                        try:
                            self._models_gpu([jb_], True, T, Dk, fv, bws, tm, slots=[sl])
                        except Exception as ex:               # never lose live TV over this: forward passes only from here on
                            use_rev = False; stat["dbg"] = f"backward decoding switched off ({type(ex).__name__}: {ex})"
                            free.append(sl); drop_rev(key); continue
                        ev("backward started", bid_, idx_, "" if bs is not None else "(blind)")
                        if bs is not None: seed_slot(sl, bs); stat["rev_seeded"] += 1
                        else: ctl[sl] = zero_row; health[sl * 320:(sl + 1) * 320] = 0
                        mode[sl] = 9; stale.add(sl)
                        active[sl] = (bid_, idx_, time.time()); rev_slots.add(sl); rev_key[sl] = key; rev_of[key] = sl
                        rev_goal[sl] = fwd_part[key][3] if key in fwd_part else (1 << 30)
                        bwmax = max(bwmax, bws[0])
                    rwaiting.extendleft(reversed(keep))
                    while free and waiting:
                        sub = [waiting.popleft() for _ in range(min(self.SUB, len(free), len(waiting)))]
                        slots = [free.pop() for _ in sub]; F = len(sub)
                        bws = []; tm = {}
                        self._models_gpu([x[2] for x in sub], False, T, Dk, fv, bws, tm, slots=slots)   # straight into the slots
                        for i, sl in enumerate(slots):
                            fi = jindex(sub[i][0], sub[i][1]) if use_seed else None
                            sd = seeds.get(fi - 1) if fi is not None else None
                            if sd is not None: seed_slot(sl, sd); mode[sl] = 1; stat["seeded"] += 1
                            else: ctl[sl] = zero_row; health[sl * 320:(sl + 1) * 320] = 0; mode[sl] = 0
                            active[sl] = (sub[i][0], sub[i][1], time.time()); bwmax = max(bwmax, bws[i]); stale.add(sl)
                            if fi is None: fi = jindex(sub[i][0], sub[i][1])
                            if fi is not None: fslot[fi] = sl; slot_fi[sl] = fi
                            ev("started", sub[i][0], sub[i][1])
                        for k in ("host_s", "foot_s", "band_s", "chol_s"): stat[k] = stat.get(k, 0.0) + tm.get(k, 0.0)
                        take_input(block=False)
                    sst.synchronize(); stat["model_s"] += time.time() - t0
                    if not active: continue
                    # Live TV: the recovery work a field may use follows the load. A lost path costs about 1.5 M path-steps
                    # to recover, a burst 20-60 M; when the pool is busy the expensive ones starve every other field.
                    wa = getattr(self, "wcap_auto", None)
                    if wa:
                        load = (len(active) + len(waiting)) / S
                        wv = (1 << 62) if load < 0.35 else int(wa[1] if load < 0.5 else wa[0])
                        if wv != getattr(self, "wcap", None):
                            try: self.set_wcap(wv)
                            except Exception as ex: self.wcap_auto = None; stat["dbg"] = f"recovery budget not available ({ex})"
                        stat["wcap_busy"] = stat.get("wcap_busy", 0) + (load >= 0.5); stat["wcap_mid"] = stat.get("wcap_mid", 0) + (0.35 <= load < 0.5)
                    # 2. one search launch over the whole pool
                    t0 = time.time(); na = len(active)
                    fids = cp.asarray(np.array([sl | (1 << 30) if sl in rev_slots else sl for sl in sorted(active)], np.int32))
                    if ms:
                        self.kf[f"k_beamU{ms}"]((na,), (ms * 4,), (T, Dk, fv, es, i32(n), i32(bwmax), i32(self.track), nbr, blv, bmk, bufs, ctl,
                                                               out, health, np.int64(-int(LAUNCH_MS * 1e6)), np.int64(n), fids, i32(na)))
                    else:
                        self.kf["k_beamG"]((na,), (256,), (T, Dk, fv, es, i32(n), i32(bwmax), i32(self.track), i32(0), nbr, blv, bmk, bufs, ctl,
                                                            out, health, np.int64(-int(LAUNCH_MS * 1e6)), np.int64(n), fids, i32(na)))
                    for _, _, jb in list(waiting)[:24]:      # while the GPU searches: the CPU prepares the next fields' inputs
                        if id(jb) not in self._hi_cache: self._hi_cache[id(jb)] = self._host_inputs(jb, False)
                    sst.synchronize(); stat["launches"] += 1; stat["search_s"] += time.time() - t0; stat["active_sum"] += na
                    self.dbg_check("(live pool)")
                    if MAX_LAUNCHES and stat["launches"] >= MAX_LAUNCHES: return
                    # 3. finished fields leave the pool; complete input batches go out in order
                    c = cp.asnumpy(ctl); now = time.time(); ndone = 0; cbox[0] = c; stale.clear()
                    H = hbox[0] = cp.asnumpy(health.reshape(S, 320)[:, :8])      # the first segments' health of every slot
                    # Live TV: a field that needs much longer than the others is stuck in recoveries (or has a gap in
                    # its samples and cannot finish); it would hold a slot and GPU time that the fields behind it need.
                    # Limit: 3x the usual time in the pool, between 3 s and `deadline`; half of that for a field whose
                    # samples have a known gap. What it decoded so far is kept.
                    med = float(np.median(resid[-200:])) if resid else None
                    dl = (min(deadline, max(3.0, 3.0 * med)) if med is not None else deadline) if deadline else None
                    early = deadline is not None and early_s > 0 and now - t_pool0 < early_s
                    if early and dl: dl = min(dl, 3.0)
                    busy_now[0] = deadline is not None and (early or len(active) + len(waiting) >= 0.6 * S)
                    # Which passes end now. Forward: out of time, or (live TV) restarted in the middle of a field (that cannot
                    # lock again), stuck at a sample gap, or the backward pass already covers the rest. Backward: out of
                    # time, restarted, past what the forward pass covers, or no longer needed. A forward pass in trouble
                    # gets its backward pass started while it is still running (fields with a sample gap: at once).
                    late = []; timed = set(); roomy_now[0] = len(active) + len(rwaiting) < 0.85 * S
                    for x in list(active):
                        if c[x, 9]: continue
                        el = now - active[x][2]; k_ = int(c[x, 0]); nres = int(c[x, 10]); nrec = nres + int(c[x, 11])
                        key = (active[x][0], active[x][1]); Pk = pend.get(key[0])
                        if Pk is None: late.append(x); continue          # its batch is already out (a backward pass no longer needed)
                        job = Pk["jobs"][key[1]]; gap = _isdrop(job)
                        if x in rev_slots:
                            near = False; fp = fwd_part.get(key)       # forward pass over, this one stuck at the same spot from its side:
                            if fp is not None:                         # what lies between them (4 segments at most) is left to the error correction
                                sb = max(0, (k_ - 139) // 828); b7 = int(c[x, 7])
                                if int(c[x, 11]) >= 1 and int(c[x, 8]) >= 1 and b7 >= 0 and b7 - 6 <= sb <= b7 + 5:
                                    near = (312 - max(sb, b7)) - (315 - (fp[3] - 412) // 828) <= 4
                            capped = busy_now[0] and not gap and now - t_in.get(key, now) > deadline + 2.0
                            if capped: stat["rev_capped"] += 1
                            if key in cancelled or (dl and el > dl) or nres >= 1 or k_ >= rev_goal.get(x, 1 << 30) or (gap and nrec >= 6) or near or capped: late.append(x)
                            continue
                        if dl and (now - t_att.get(x, active[x][2]) > dl or el > deadline + 2.0): late.append(x); timed.add(x); continue
                        if not use_rev or not isinstance(job, dict): continue
                        mid = k_ >= 12 + 828 * 16 or mode.get(x, 0) >= 2
                        if (nres >= 1 and mid) or (gap and nrec >= 6): late.append(x)
                        elif key in rev_part and (rev_part[key][2] >= 312 or rev_part[key][2] >= 312 - max(0, (k_ - 139) // 828) + 2): late.append(x)
                        elif gap and roomy_now[0] and key not in rq: start_rev(*key)     # a sample gap: both passes at once
                        elif (use_bseed and mid and int(c[x, 8]) >= 2 and int(c[x, 7]) - 6 <= (k_ - 139) // 828 <= int(c[x, 7]) + 5
                              and int(c[x, 7]) >= 0 and key not in rq and extra_ok() and bseed_for(jindex(*key)) is not None):
                            start_rev(key[0], key[1], "burst")     # deep in a recovery (4096 paths next): come from the far end as well
                        # (a backward pass for any field that is struggling or halfway to its time limit was tried: 7.6% of
                        #  fields got one, most were not needed in the end, and the pool filled up.)
                    def unslot(sl):
                        free.append(sl); mode.pop(sl, None); t_att.pop(sl, None); fi_ = slot_fi.pop(sl, None)
                        if fi_ is not None and fslot.get(fi_) == sl: del fslot[fi_]

                    def retire(sl, was_timed):                     # a pass that ends before the end of its field
                        bid, idx, _ = active.pop(sl); kpos = int(c[sl, 0])
                        seg = min(312, max(0, (kpos - 127 - 12) // 828))          # whole segments behind the search front
                        c7 = int(c[sl, 7])                                        # rewound for a retry: the segments up to the
                        if int(c[sl, 11]) >= 1 and seg < c7 <= seg + 6: seg = min(312, c7)   # trouble spot stand from the pass before
                        o = cp.asnumpy(out[sl * n:(sl + 1) * n]); hl_ = cp.asnumpy(health[sl * 320:sl * 320 + 312]).copy()
                        o[(12 + 828 * seg) if seg else 0:] = 0; hl_[seg:] = 9.0
                        if sl not in rev_slots and seg < 16 and (H[sl, 0] >= BS_H or H[sl, 1] >= BS_H):
                            hl_[:] = 9.0                                          # locked onto wrong states: nothing of it is data
                        unslot(sl)
                        if bid in pend: ev("backward stopped" if sl in rev_slots else "forward stopped", bid, idx, f"at segment {seg}{' (out of time)' if was_timed else ''}")
                        if sl in rev_slots: rev_end(sl, o, hl_, seg); return
                        if bid not in pend: return
                        stat["salvaged"] = stat.get("salvaged", 0) + seg
                        fwd_end(bid, idx, o, hl_, c[sl].copy(), was_timed)

                    for sl in late: retire(sl, sl in timed)
                    for sl in [x for x in active if c[x, 9]]:
                        bid, idx, ta = active.pop(sl); ndone += 1
                        o = cp.asnumpy(out[sl * n:(sl + 1) * n]); hl_ = cp.asnumpy(health[sl * 320:sl * 320 + 312])
                        unslot(sl)
                        if bid in pend: ev("backward finished" if sl in rev_slots else "forward finished", bid, idx)
                        if sl in rev_slots: rev_end(sl, o, hl_, 312); continue
                        resid.append(now - ta); stat["wide"].append(int(c[sl, 15]))
                        fi = jindex(bid, idx) if use_seed else None
                        if fi is not None and float(np.max(hl_[-6:])) < 1.7:                  # a healthy end: its states seed the next field
                            Pn, cur = int(c[sl, 1]), int(c[sl, 2])
                            if 1 <= Pn <= MMAX and cur in (0, 1):
                                b0 = sl * BB + cur * MMAX * 4
                                bi = int(np.argmin(cp.asnumpy(bufs[b0:b0 + Pn * 4].view(cp.float32))))
                                b1 = sl * BB + OFF_MASK + (cur * MMAX + bi) * 12
                                sd = end_seed(cp.asnumpy(bufs[b1:b1 + 12]), o[n - 12:])
                                if sd is not None: seeds[fi] = sd
                                if len(seeds) > 4000:
                                    for k_ in [k_ for k_ in seeds if k_ < fi - 1000]: del seeds[k_]
                        fwd_end(bid, idx, o, hl_, c[sl].copy(), False)
                    # a backward pass that covered its whole field: the forward pass of that field is no longer needed
                    for sl in [x for x in active if x not in rev_slots and rev_part.get((active[x][0], active[x][1]), (0, 0, 0))[2] >= 312]:
                        retire(sl, False)
                    # A field with both passes running: when they have met (2 segments of overlap), or are both stuck at the
                    # same spot from their two sides with at most 4 segments between them (a burst of interference in
                    # mid-field), the field is as complete as it will get - the error correction fills in up to about 4 lost
                    # segments - and there is no need to spend seconds on 4096-path retries. Only for a forward pass that
                    # started right (one locked onto wrong states has nothing to contribute).
                    for key, r in (list(rev_of.items()) if use_bseed else []):
                        fi = jindex(*key) if key[0] in pend else None; x = fslot.get(fi) if fi is not None else None
                        if x is None or x not in active or r not in active or x in stale or r in stale or c[x, 9] or c[r, 9]: continue
                        if (active[x][0], active[x][1]) != key: continue
                        if not (0 < H[x, 0] < BS_H and 0 < H[x, 1] < BS_H): continue
                        f7 = int(c[x, 7]); segf = max(0, (int(c[x, 0]) - 139) // 828); fw = int(c[x, 11]) >= 1 and f7 >= 0
                        if fw and segf < f7 <= segf + 6: segf = f7                                 # (see retire: decided on the pass before)
                        sb = max(0, (int(c[r, 0]) - 139) // 828); b7 = int(c[r, 7]); rw = int(c[r, 11]) >= 1 and b7 >= 0
                        first_b = 312 - (max(sb, b7) if rw and sb < b7 <= sb + 6 else sb)          # first segment the backward pass has
                        stuck_f = fw and f7 >= 16 and int(c[x, 8]) >= 1 and f7 - 6 <= segf <= f7 + 5
                        stuck_b = rw and int(c[r, 8]) >= 1 and b7 - 6 <= sb <= b7 + 5
                        if segf >= first_b + 2 or (stuck_f and stuck_b and first_b - f7 <= 4):
                            retire(r, False); retire(x, False); stat["rev_met"] += 1
                    # Fields in trouble in their first segments: the blind start locked onto wrong trellis states (about 1 field
                    # in 12; more paths or more time do not help, and the recovery ladder then takes 5-10 times a field's normal
                    # time). Their states are known from the neighbours: the previous field's end (restart forward from it)
                    # or the next field's beginning (decode the field backward from its end) - whichever is there first.
                    # A wrong lock shows at once: its first segments cost about 3 times the normal (the search itself only
                    # starts checking after 3 segments, then spends its retries on it first).
                    if use_seed or (use_rev and use_bseed):
                        for sl in list(active):
                            m = mode.get(sl, 0); k0 = int(c[sl, 0])
                            if m == 9 or c[sl, 9] or k0 >= 12 + 828 * 16 or sl in stale: continue
                            wrong = k0 >= 12 + 828 * 2 and H[sl, 0] > 2.0 and H[sl, 1] > 2.0
                            if int(c[sl, 10]) + int(c[sl, 11]) < 1 and not wrong: continue
                            bid_, idx_ = active[sl][0], active[sl][1]; key = (bid_, idx_); fi = jindex(bid_, idx_)
                            if m == 1:                        # the seed did not hold: start again blind
                                ctl[sl] = zero_row; health[sl * 320:(sl + 1) * 320] = 0; mode[sl] = 3; stat["unseeded"] += 1; stale.add(sl)
                            elif fi is None: continue
                            elif m == 0 and use_seed and (fi - 1) in seeds:    # (also when a backward pass is on its way: they meet)
                                seed_slot(sl, seeds[fi - 1]); mode[sl] = 2; stat["reseeded"] += 1; stale.add(sl); t_att[sl] = now
                                ev("forward restarted", bid_, idx_)
                            elif use_rev and use_bseed and key not in rq and bid_ in pend and extra_ok():
                                # The previous field's end state costs nothing (the forward pass restarts from it), the backward
                                # pass costs a second model. So: wait for the previous field if it is on its way to a clean
                                # end; go backward when it is not (it has a bad start itself - they come in runs -, is being
                                # fixed, is gone without leaving a state, or this field has waited long enough).
                                ps = fslot.get(fi - 1) if (m == 0 and use_seed) else None
                                coming = (ps is not None and ps in active and mode.get(ps, 0) != 9
                                          and (ps in stale or not ((H[ps, 0] > 2.0 and H[ps, 1] > 2.0) or int(c[ps, 10])))
                                          and (active[ps][0], active[ps][1]) not in rq
                                          and now - active[sl][2] < max(2.0, 1.3 * (med or 2.0)))
                                if not coming and bseed_for(fi) is not None: start_rev(bid_, idx_, "start")
                    # Safety net (live TV): a field of the oldest batch that nothing is working on any more must not hold up
                    # everything behind it - whatever went wrong, it is given up after a long time and the stream goes on.
                    if deadline and next_bid in pend and now - pend[next_bid]["t"] > 2 * deadline + 6:
                        P0 = pend[next_bid]; busy_keys = {(v[0], v[1]) for v in active.values()} | {(w[0], w[1]) for w in waiting} | {(w[0], w[1]) for w in rwaiting}
                        for i0 in [i0 for i0 in range(P0["n"]) if P0["out"][i0] is None and (next_bid, i0) not in busy_keys]:
                            key = (next_bid, i0); stat["orphan"] = stat.get("orphan", 0) + 1
                            stat["dbg"] = f"{stat['orphan']} fields were given up by the safety net (nothing was working on them)"
                            if key in fwd_part: drop_rev(key)
                            else:
                                rq.discard(key); cancelled.discard(key); rev_part.pop(key, None)
                                finalize(next_bid, i0, np.zeros(n, np.int8), np.full(312, 9.0, np.float32), np.zeros(16, np.int32))
                    if na >= 0.9 * S: stat["full_t"] += now - t_cycle; stat["full_n"] += ndone
                    t_cycle = now
                    while next_bid in pend and pend[next_bid]["done"] == pend[next_bid]["n"]:
                        P = pend.pop(next_bid); next_bid += 1
                        # live TV (deadline set): no backward re-decode of fields with a USB sample drop - it would
                        # stop the whole pool for a second each time
                        res = self._finish(P["jobs"], np.stack(P["out"]), np.stack(P["hl"]), np.stack(P["ctl"]), allow_rev=deadline is None)
                        yield P["jobs"], res
        finally:
            stop.set()
            del T, Dk, fv, bufs, ctl, out, health
            cp.get_default_memory_pool().free_all_blocks()


# ============================================================================================ Reed-Solomon, streaming
_NB = {}


def _numba_funcs():
    if _NB: return _NB
    import numba as nb

    @nb.njit(cache=False, nogil=True)
    def dibits(levels, ks, es, lk, NEXT, OUT, out):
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
            if l_ > 7 or l_ < 0:
                st[e] = 0; continue
            cm = st[e] if st[e] != 0 else 255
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

    @nb.njit(cache=False, nogil=True)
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

    @nb.njit(cache=False, nogil=True)
    def syn_zero(pk, sel, MA):                         # MA[i][y] = y * alpha^i: all 20 syndromes in one pass
        out = np.zeros(len(sel), np.uint8); y = np.zeros(20, np.int64)
        for n in range(len(sel)):
            d = sel[n]
            for i in range(20): y[i] = 0
            for j in range(207):
                b = pk[d, j]
                for i in range(20): y[i] = MA[i, y[i]] ^ b
            ok = 1
            for i in range(20):
                if y[i] != 0: ok = 0
            out[n] = ok
        return out
    @nb.njit(cache=False, nogil=True)
    def rs_fix(pk, pv, rows, maxe, EXP, LOG, msgs, keep, d0):
        """Reed-Solomon (207,187) errors-and-erasures decoding of packets `rows` (bytes pk, validity pv), in place of the
        slow general-purpose decoder: a field of undecodable packets costs milliseconds, not a quarter of a second."""
        n = 207; nr = 20
        S = np.zeros(nr, np.int64); gam = np.zeros(nr + 2, np.int64); T = np.zeros(nr, np.int64)
        lam = np.zeros(nr + 2, np.int64); B = np.zeros(nr + 2, np.int64); tmp = np.zeros(nr + 2, np.int64)
        psi = np.zeros(2 * nr + 4, np.int64); om = np.zeros(nr, np.int64); r = np.zeros(n, np.int64)
        epos = np.zeros(n, np.int64); loc = np.zeros(nr + 2, np.int64)
        for ri in range(len(rows)):
            d = rows[ri]; ne = 0
            for i in range(n):
                if pv[d, i] == 0:
                    r[i] = 0
                    if ne < n: epos[ne] = i
                    ne += 1
                else: r[i] = pk[d, i]
            if ne > maxe: continue
            nz = 0
            for j in range(nr):                              # syndromes S_j = r(alpha^j)
                acc = 0
                for i in range(n):
                    acc = (EXP[LOG[acc] + j] if acc else 0) ^ r[i]
                S[j] = acc; nz |= acc
            ok = False
            if nz == 0: ok = True
            else:
                for i in range(nr + 2): gam[i] = 0
                gam[0] = 1                                   # erasure locator, product of (1 + X x)
                for e in range(ne):
                    X = (n - 1 - epos[e]) % 255
                    for i in range(e + 1, 0, -1):
                        if gam[i - 1]: gam[i] ^= EXP[LOG[gam[i - 1]] + X]
                for i in range(nr):                          # T = S * gamma mod x^nr
                    acc = 0
                    for j in range(min(i, ne) + 1):
                        if gam[j] and S[i - j]: acc ^= EXP[LOG[gam[j]] + LOG[S[i - j]]]
                    T[i] = acc
                for i in range(nr + 2): lam[i] = 0; B[i] = 0
                lam[0] = 1; B[0] = 1; Lr = 0; m = 1; bb = 1   # Berlekamp-Massey on T[ne:]
                for it in range(nr - ne):
                    dlt = T[ne + it]
                    for i in range(1, Lr + 1):
                        if lam[i] and T[ne + it - i]: dlt ^= EXP[LOG[lam[i]] + LOG[T[ne + it - i]]]
                    if dlt == 0: m += 1
                    else:
                        cf = (LOG[dlt] - LOG[bb]) % 255
                        if 2 * Lr <= it:
                            for i in range(nr + 2): tmp[i] = lam[i]
                            for i in range(nr + 2 - m):
                                if B[i]: lam[i + m] ^= EXP[LOG[B[i]] + cf]
                            Lr = it + 1 - Lr
                            for i in range(nr + 2): B[i] = tmp[i]
                            bb = dlt; m = 1
                        else:
                            for i in range(nr + 2 - m):
                                if B[i]: lam[i + m] ^= EXP[LOG[B[i]] + cf]
                            m += 1
                if 2 * Lr + ne <= nr:
                    for i in range(2 * nr + 4): psi[i] = 0
                    for i in range(Lr + 1):                  # errata locator psi = lambda * gamma
                        if lam[i]:
                            for j in range(ne + 1):
                                if gam[j]: psi[i + j] ^= EXP[LOG[lam[i]] + LOG[gam[j]]]
                    deg = Lr + ne; nloc = 0
                    for pw in range(n):                      # Chien search over the 207 positions
                        acc = 0; xi = (255 - pw) % 255
                        for i in range(deg + 1):
                            if psi[i]: acc ^= EXP[(LOG[psi[i]] + xi * i) % 255]
                        if acc == 0:
                            if nloc < nr + 2: loc[nloc] = pw
                            nloc += 1
                    if nloc == deg and deg > 0:
                        for i in range(nr):                  # evaluator omega = S * psi mod x^nr
                            acc = 0
                            for j in range(min(i, deg) + 1):
                                if psi[j] and S[i - j]: acc ^= EXP[LOG[psi[j]] + LOG[S[i - j]]]
                            om[i] = acc
                        good = True
                        for q in range(nloc):                # Forney: e = X * omega(1/X) / psi'(1/X)
                            pw = loc[q]; xi = (255 - pw) % 255; num = 0; den = 0
                            for i in range(nr):
                                if om[i]: num ^= EXP[(LOG[om[i]] + xi * i) % 255]
                            for i in range(1, deg + 1, 2):
                                if psi[i]: den ^= EXP[(LOG[psi[i]] + xi * (i - 1)) % 255]
                            if den == 0: good = False; break
                            if num: r[n - 1 - pw] ^= EXP[(LOG[num] + pw + 255 - LOG[den]) % 255]
                        if good:
                            nz = 0
                            for j in range(nr):
                                acc = 0
                                for i in range(n):
                                    acc = (EXP[LOG[acc] + j] if acc else 0) ^ r[i]
                                nz |= acc
                            ok = nz == 0
            if ok:
                keep[d - d0] = True
                for i in range(187): msgs[d - d0, i] = r[i]

    _NB.update(dibits=dibits, deint=deint, syn_zero=syn_zero, rs_fix=rs_fix)
    return _NB


def field_dibits(levels, health):
    f = _numba_funcs(); out = np.full((312, 832), -1, np.int8)
    f["dibits"](levels.astype(np.int64), KS, ES, LK, A.NEXT, A.OUT, out)
    for s in np.flatnonzero(health > 2.0): out[s] = -1             # lost segments: erasures for Reed-Solomon
    return out


class RS3:
    """Field-ordered TS output. push(dibits of the next field or None for a missing field) -> TS bytes for the new packets."""

    def __init__(self, max_erasures=16):
        self.prev = None; self.rnd = A.rand_stream(312); self.maxe = max_erasures
        EXP = np.zeros(512, np.int64); LOG = np.zeros(256, np.int64); x = 1
        for i in range(255):
            EXP[i] = x; LOG[x] = i; x <<= 1
            if x & 0x100: x ^= 0x11d
        EXP[255:510] = EXP[:255]; self.EXP, self.LOG = EXP, LOG
        MA = np.zeros((20, 256), np.int64)                 # multiply-by-alpha^i tables for the syndrome check
        for i in range(20):
            for y in range(1, 256): MA[i, y] = EXP[(LOG[y] + i) % 255]
        self.MA = MA
        self.ok = self.bad = 0

    def push_res(self, r):
        """A decoded field (result of Device3.decode / decode_pipe); a jump in the field numbers first clears the
        interleaver (fields in between are missing)."""
        out = b""; last = getattr(self, "last_index", None)
        if last is not None and r["index"] != last + 1: out = self.push(None)
        self.last_index = r["index"]
        return out + self.push(field_dibits(r["levels"], r["health"]))

    def push(self, dib):
        f = _numba_funcs()
        if dib is None: dib = np.full((312, 832), -1, np.int8)
        first = self.prev is None
        D = dib if first else np.concatenate([self.prev, dib])
        self.prev = dib; nseg = len(D)
        pk, pv = f["deint"](D.astype(np.int8), A.BYT.astype(np.int64), A.SHF.astype(np.int64), nseg)
        d0 = 52 if first else 312
        nbad = (pv == 0).sum(axis=1); full = np.nonzero(nbad == 0)[0]; full = full[full >= d0]
        clean = np.zeros(nseg, bool); clean[full[f["syn_zero"](pk, full, self.MA) == 1]] = True
        rows = np.arange(d0, nseg); keep = clean[d0:nseg].copy()
        msgs = pk[d0:nseg, :187].astype(np.uint8)          # clean packets as they are; the rest through the decoder
        todo = (np.flatnonzero(~keep) + d0).astype(np.int64)
        if len(todo):
            f["rs_fix"](np.ascontiguousarray(pk, np.int64), np.ascontiguousarray(pv, np.int64), todo, int(self.maxe), self.EXP, self.LOG, msgs, keep, int(d0))
        self.ok += int(keep.sum()); self.bad += int((~keep).sum())
        if not keep.any(): return b""
        r = rows[keep]; ts = np.empty((len(r), 188), np.uint8); ts[:, 0] = 0x47
        ts[:, 1:] = msgs[keep] ^ np.asarray(self.rnd, np.uint8)[(r - 52) % 312]
        return ts.tobytes()


def warmup():
    """Compile the front-end and Reed-Solomon loops now (a few seconds), not in the middle of the first seconds of TV."""
    rng = np.random.default_rng(0)
    st = Stream3(511.5e3, 77430.76, np.r_[np.zeros(80), 1.0, np.zeros(160)].astype(complex), 3000.0, 1)
    st.use_models = 0; st.feed(rng.integers(100, 156, 2 * 400000).astype(np.uint8)); st.sync_fit(3000.0, 1, iters=1)
    rs = RS3()
    for _ in range(2): rs.push(rng.integers(0, 4, (312, 832)).astype(np.int8))
    field_dibits(np.zeros(NSTEP, np.int8), np.zeros(312, np.float32))
    A._sync_wave(1); A._sync_wave(-1)                  # the lock's field-sync tables (0.3 s once)


# ============================================================================================ GPU self-test
def selftest(dev):
    """Decode a stored field from a real capture and compare with the levels the C build decoded. Returns
    (agreement 0..1, seconds)."""
    d = np.load(os.path.join(HERE, "selftest_field.npz"))
    ct = dict(ctab=d["ctab"], tau0=float(d["tau0"]), tmin=float(d["tmin"]), tmax=float(d["tmax"]))
    job = dict(index=0, abs0=0.0, lo=0, y=d["y"], syn=float(d["syn"]), rf=float(d["rf"]), th0=float(d["th0"]), th1=float(d["th1"]),
               s2=float(d["s2"]), sg0=int(d["sg0"]), sg1=int(d["sg1"]), drop=False, syn_next=float(d["syn_next"]), perf=(0, 0), q=(1, 1), ct=ct)
    tr = dev.track; dev.track = int(d["track"]); t = time.time()
    try:
        r = dev.decode([job])[0]
    finally:
        dev.track = tr
    return float(np.mean(r["levels"] == d["levels"])), time.time() - t
