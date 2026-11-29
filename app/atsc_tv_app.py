"""ATSC 1.0 TV RTL-SDR - watch over-the-air ATSC 1.0 TV with one RTL-SDR and an NVIDIA GPU (local web app).

Pipeline (every stage on its own resource, all running at the same time):
  capture worker (USB, continuous, gapless tap files) -> front end (CPU thread: pilot, field syncs to ~0.002 samples)
  -> fold3 decoder (GPU: whitened MMSE-DFE model + beam search, many fields in parallel) -> Reed-Solomon -> TS
  -> ffmpeg -> HLS for the page (the raw TS is also served at /live/stream.ts, for VLC).
The browser page at http://127.0.0.1:8765 shows the picture, the channel list, recordings and settings."""
import os, re, sys, json, time, threading, queue, subprocess, traceback, shutil, socket, webbrowser
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # the front end's matrices are small: math-library
    os.environ.setdefault(_v, "1")                                          # worker threads only fight the other stages for cores
sys.setswitchinterval(0.0005)                      # many threads that hand Python's lock back and forth: keep the hand-over short
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote

APP = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(APP)
DATA = os.path.join(ROOT, "data"); LIVE = os.path.join(DATA, "live"); RECS = os.path.join(DATA, "recordings")
WEB = os.path.join(APP, "web"); SETTINGS = os.path.join(DATA, "settings.json")
sys.path.insert(0, APP)
for d in (DATA, LIVE, RECS): os.makedirs(d, exist_ok=True)
import numpy as np
import hw, ts_tools

PORT = 8765
FS = 3.2e6
SCAN_CHANNELS = list(range(7, 37))                 # US VHF-high and UHF after the repack
NOWIN = 0x08000000 if sys.platform == "win32" else 0
LIVE_TTHR = (48.0, 96.0)                           # live TV: searches keep paths within these costs of the best
LIVE_DEADLINE_S = 6.0                             # live TV gives up on a field still unfinished after this long
LIVE_TS_MAX = 300_000_000                          # bytes of live.ts kept (~2 min); it is started over beyond that
LIVE_EARLY_S = 8.0                                 # live TV's first seconds: give up on a troubled field sooner (it holds up the picture)
LIVE_WCAP = None                                   # a per-field work budget made live worse (it stops the retry that gets
#   past a burst, after the expensive one already ran). Off: every field may use what it needs until the time limit.
TUNE_VERSION = 3                                   # settings from older versions are re-tuned
DEFAULTS = dict(tuned=False, gain=49.6, fir="k36", tuner_bw=5e6, ifm=10002, device=0, decoder="auto", track_live=64, track_rec=128,
                picture="full", level_ceiling=32.0, level_ceiling_fir=None, fir_scale=1.6, batch=128, channels={}, hardware=None, last_rf=None, last_program=None, delay_est=None)

# ----------------------------------------------------------------------------------------------- state & logging
LOCK = threading.RLock()
STATE = dict(mode="idle", status="", log=[], live=dict(running=False), tune=dict(running=False, progress=0, step=""),
             recording=None, jobs={}, decoder=None)


_LOGQ = queue.Queue()


def _log_printer():
    while True:
        s = _LOGQ.get()
        try: print(s, flush=True)
        except Exception: pass


threading.Thread(target=_log_printer, daemon=True).start()


QUIET = threading.local()                           # .on: this thread's front-end lines are not logged (tuning looks)


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    with LOCK:
        STATE["log"].append(s); STATE["log"] = STATE["log"][-400:]
    _LOGQ.put(s)                                      # printed by its own thread: a console window that is frozen (a click
                                                      # in it selects text and stops all output) must not stop live TV


def load_settings():
    s = dict(DEFAULTS)
    try:
        s.update(json.load(open(SETTINGS)))
    except Exception:
        pass
    if int(s.get("batch", 128) or 128) < 32:             # small batches from older versions starve the GPU search
        s["batch"] = 128
    if s.get("tune_version") != TUNE_VERSION:          # measured with the wrong tuner filter: start over
        s.update(tuned=False, channels={}, delay_est=None, last_rf=None, last_program=None, tuner_bw=5e6, ifm=10002)
    return s


def save_settings():
    tmp = SETTINGS + ".tmp"
    with LOCK:
        json.dump(SET, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, SETTINGS)


SET = load_settings()

# ----------------------------------------------------------------------------------------------- capture worker
_last_close = [0.0]


def fir_scale():
    """Digital gain inside the dongle's chip (Advanced settings): 1.0, 1.3 or 1.6 (the most its filter takes)."""
    try: return float(min(1.6, max(0.5, float(SET.get("fir_scale") or 1.6))))
    except Exception: return 1.6


class Worker:
    """The capture process (atsc_radio.py). One at a time: it owns the dongle while it runs."""
    _cur = None

    def __init__(self, rf, replay=None, gain=None, sideband=None, quiet=False, ifm=None):
        replay = replay or os.environ.get("ATSC_FAKE_DONGLE")      # (testing without a dongle)
        wait = 4.5 - (time.time() - _last_close[0])          # the dongle needs ~4 s after a close before reopening
        if wait > 0 and not replay: time.sleep(wait)
        chs = SET["channels"].get(str(rf)) or {}             # per channel: the gain and mixer side the tune found best
        self.gain = float(gain if gain is not None else chs.get("gain", SET["gain"]))
        self.sideband = int(sideband if sideband is not None else chs.get("sideband", 0))
        self.ifm = int(ifm if ifm is not None else chs.get("ifm", SET["ifm"]))
        args = [sys.executable, os.path.join(APP, "atsc_radio.py"), "--rf", str(rf), "--gain", str(self.gain),
                "--fir", SET["fir"], "--device", str(SET["device"]), "--tuner-bw", str(SET["tuner_bw"]),
                "--ifm", str(self.ifm), "--sideband", str(self.sideband),
                "--rawio", str(int(SET.get("usb_rawio", 1))), "--usb-buf-kb", str(int(SET.get("usb_buf_kb", 0)))]
        if replay: args += ["--file", replay]
        self.rf = rf; self.replay = replay; self.q = queue.Queue(); self.alive = True; self.err = None; self.quiet = quiet
        # The chip's digital gain (its FIR coefficients x this): the samples it delivers are rounded to 8 bits, and at
        # x1.0 they used a third of that range - the rounding cost 1.2-2.3 dB of signal (range test).
        self.fir_scale = float(os.environ.get("ATSC_FIR_SCALE") or fir_scale())
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=dict(os.environ, ATSC_FIR_SCALE=repr(self.fir_scale)),
                                  bufsize=1, creationflags=NOWIN | (0x00000080 if os.name == "nt" else 0))   # high priority: USB first
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._err, daemon=True).start()
        ev = self.wait_event("streaming", 25)
        if ev is None and not replay and int(SET.get("usb_rawio", 1)):
            # did the USB direct mode stop it? once more without (and it stays off)
            log("the dongle did not start with the USB direct mode: trying without it" + (f" ({self.err})" if self.err else ""))
            self.close(); SET["usb_rawio"] = 0
            try: self.__init__(rf, replay, gain, sideband, quiet, ifm)   # (does not come back here: the mode is off now)
            except Exception: SET["usb_rawio"] = 1; raise  # not the cause: the dongle does not start either way
            save_settings(); return
        if ev is None:
            self.close(); raise RuntimeError("the dongle did not start streaming" + (f": {self.err}" if self.err else ""))
        self.t_start = time.time(); Worker._cur = self; self.rc = ev.get("rc") or {}
        self.mark0 = 0 if self.replay else 2 * int(1.0 * FS)   # the tuner's level settles for ~0.7 s after the stream starts
        if not self.replay and not quiet:
            log(f"dongle on RF {rf}: {ev.get('fc', 0) / 1e6:.0f} MHz, gain {ev.get('gain')}, IF gain step {self.ifm - 10000}, filter {('k36 x%g' % self.fir_scale) if ev.get('fir') else 'NOT SET'}"
                + (", tuner oscillator below the channel" if self.sideband else "") + f", settings {ev.get('rc')}"
                + ("" if ev.get("fir") and not any((ev.get("rc") or {}).values()) else "  <- a setting failed"))

    def _read(self):
        for line in self.p.stdout:
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("event") == "error": log("capture:", ev.get("msg"))
            if ev.get("event") == "usb_note": log("USB:", ev.get("msg"))
            if ev.get("event") == "ifm" and ev.get("rc") != 0: self.ifm_bad = True; log(f"tuner IF gain change not accepted ({ev.get('rc')})")
            if ev.get("event") == "usb":
                self.usb_s = ev.get("buf_kb", 256) * 1024 / 2 / FS
                if not self.quiet:                     # (once per session is enough: tuning opens the dongle many times)
                    log(f"USB: direct mode on, {ev.get('n')} reads of {ev.get('buf_kb')} kB queued" if ev.get("direct")
                        else f"USB: {ev.get('n')} reads of {ev.get('buf_kb')} kB in turn (direct mode is off)")
            self.q.put(ev)
        self.alive = False; self.q.put({"event": "exit"})

    def _err(self):
        for line in self.p.stderr:
            line = line.strip()
            if line: self.err = line[-300:]

    def wait_event(self, name, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                ev = self.q.get(timeout=max(0.05, end - time.time()))
            except queue.Empty:
                break
            if ev.get("event") == name: return ev
            if ev.get("event") == "exit": return None
        return None

    def cmd(self, **kw):
        self.p.stdin.write(json.dumps(kw) + "\n"); self.p.stdin.flush()

    def snap(self, seconds, path, after=None):
        # Only samples from after `after` (bytes since the stream started): never the first second after the dongle
        # opened (a short snap right after an open would be mostly unsettled samples).
        self.cmd(cmd="snap", seconds=seconds, path=path, after=max(int(after or 0), self.mark0))
        ev = self.wait_event("snap", 30 + seconds)
        if ev is None: raise RuntimeError("capture worker did not answer")
        return ev

    def retune(self, rf=None, sideband=None, ifm=None):
        """Another channel / mixer side / IF gain step without closing the dongle (tuning). The event says where in the
        stream the new setting starts ("mark", bytes), the driver's result per setting ("rc", 0 = done) and how many
        attempts each took ("tries")."""
        kw = {k: int(v) for k, v in (("rf", rf), ("sideband", sideband), ("ifm", ifm)) if v is not None}
        self.cmd(cmd="tune", **kw)
        ev = self.wait_event("tuned", 10)
        if ev is not None:
            rc = ev.get("rc") or {}
            if rf is not None and rc.get("freq", 0) == 0 and not rc.get("err"): self.rf = int(rf)
            if sideband is not None and rc.get("sideband", 0) == 0 and not rc.get("err"): self.sideband = int(sideband)
            if ifm is not None and rc.get("ifm", 0) == 0 and not rc.get("err"): self.ifm = int(ifm)
        return ev

    def close(self):
        if self.p.poll() is None:
            try:
                self.cmd(cmd="quit"); self.p.wait(timeout=8)
            except Exception:
                self.p.kill()
        if not self.replay: _last_close[0] = time.time()
        if Worker._cur is self: Worker._cur = None


# ----------------------------------------------------------------------------------------------- decoder engine
class Engine:
    """The fold3 decoder (GPU through CuPy, or the C build of the same kernels). One decode at a time."""

    def __init__(self):
        self.lock = threading.Lock(); self.dev = None; self.err = None; self.F = None

    def mod(self):
        if self.F is None:
            import fold3
            fold3.log = log; self.F = fold3
            # (the lock's own lines were printed directly: with the console window frozen - a click in it selects text
            #  and stops all output - that print held up live TV's front end until a key was pressed)
            fold3.A.log = lambda *a: None if getattr(QUIET, "on", False) else log(*a)
        return self.F

    def device(self):
        F = self.mod()
        if self.dev is None:
            kind = SET.get("decoder", "auto")
            d = F.Device3(kind, track=int(SET["track_live"]))
            if d.kind == "cpu" and kind != "cpu" and d.err: log("GPU decoder not available:", d.err, "- using the CPU (slow)")
            if d.kind == "gpu":
                try:
                    agree, dt = F.selftest(d)
                    log(f"GPU self-test: {100 * agree:.3f}% of a stored field matches the reference ({dt:.1f} s, includes compiling)")
                    if agree < 0.999:
                        log("GPU results differ from the reference: using the CPU decoder instead"); d = F.Device3("cpu")
                except Exception as ex:
                    log("GPU self-test failed:", ex, "- using the CPU decoder"); traceback.print_exc(); d = F.Device3("cpu")
            self.dev = d
            with LOCK: STATE["decoder"] = dict(kind=d.kind, name=d.name)
        return self.dev

    def decode(self, jobs, track):
        if not self.lock.acquire(blocking=False):
            log("decoder busy with live TV: this decode continues when live TV stops")
            self.lock.acquire()
        try:
            d = self.device(); d.track = int(track); d.set_tthr(None)
            return d.decode(jobs)
        finally:
            self.lock.release()

    def decode_pipe(self, batches, track, deadline=None, tthr=None, wcap=None, early=0.0):
        """Batches stream through the decoder's field pool (live TV, recordings, tuning). early: live TV's first seconds,
        when the first field holds up the picture (the pool gives up sooner then, see fold3)."""
        if not self.lock.acquire(blocking=False):
            log("decoder busy (live TV): this decode continues when live TV stops")
            self.lock.acquire()
        try:
            d = self.device(); d.track = int(track); d.set_tthr(*(tthr or (None, None)))
            d.wcap_auto = wcap                             # live TV: a field's recovery work follows the pool load (see LIVE_WCAP)
            d.early_s = float(early or 0.0)
            try:
                yield from d.decode_pipe(batches, deadline)
            finally:
                d.wcap_auto = None; d.early_s = 0.0
                try: d.set_wcap(1 << 62)
                except Exception: pass
        finally:
            self.lock.release()

    def reset(self):
        with self.lock: self.dev = None


ENGINE = Engine()


def WH():
    """1 when the decoder whitens the noise (a saved channel response is only valid for the setting it was measured with)."""
    try: return int(getattr(ENGINE.mod(), "WHITEN_ON", 0))
    except Exception: return 0


def prior_for(rf):
    ch = SET["channels"].get(str(rf)) or {}
    p = ch.get("prior")
    if not p or "h_re" not in p: return None
    if int(p.get("wh", 0)) != WH(): return None        # saved before the noise-whitening filter: not the same signal any more
    return dict(P=p["P"], h=np.array(p["h_re"]) + 1j * np.array(p["h_im"]))


def read_cu8(path):
    return np.fromfile(path, np.uint8)


def note_programs(rf, ts_path, tail_bytes=6_000_000):
    """Programs, names and resolutions from (the end of) a decoded TS; the scan runs outside the state lock."""
    with LOCK:
        known = dict((SET["channels"].get(str(rf)) or {}).get("programs") or {})
    src = ts_path
    if _size(ts_path) > tail_bytes:
        src = ts_path + ".scan"
        with open(ts_path, "rb") as f:
            f.seek(-tail_bytes, 2); d = f.read()
        open(src, "wb").write(d[d.find(b"\x47"):])
    progs = ts_tools.scan(src, known)
    if src != ts_path:
        try: os.remove(src)
        except OSError: pass
    with LOCK:
        ch = SET["channels"].setdefault(str(rf), {"rf": rf}); ch["programs"] = progs
    return progs


def pick_program(progs, want):
    if want is not None and str(want) in progs and progs[str(want)].get("video_pid"): return int(want)
    vids = sorted(int(p) for p, v in progs.items() if v.get("video_pid"))
    return vids[0] if vids else None


# ----------------------------------------------------------------------------------------------- live
class IfGain:
    """Keeps the signal level at the dongle's converter in its good range by moving the tuner's IF gain one step (about
    3 dB) at a time. Measured on this receiver: about a third of the noise is the converter's own (8 bits), so when the
    signal arrives weaker (level 13 instead of 16-20), one step more gain is worth close to 1 dB of signal quality; and
    with too much level (28 and up) the tuner distorts. A step up is a trial: it is kept only if the signal quality
    measured after it is better, otherwise it is taken back and not tried again for five minutes."""
    LOW, HIGH, MIN_STEP, MAX_STEP, GAIN_DB = 14.5, 22.0, 1, 4, 0.3

    def __init__(self, step, send, say, failed=lambda: False):
        self.step, self.send, self.say, self.failed = int(step), send, say, failed
        self.low_since = self.high_since = None; self.block_until = 0.0; self.trial = None; self.hist = []; self.off = False; self.changes = 0

    def update(self, now, level, snr):
        """Call a few times a second with the level (rms of the raw samples) and the signal quality in dB (or None)."""
        if self.off: return
        if self.failed():
            self.off = True; self.say("the tuner did not accept the IF gain change: automatic IF gain is off"); return
        if snr is not None:
            self.hist.append((now, snr)); self.hist = [h for h in self.hist if h[0] > now - 12]
        self.low_since = (self.low_since or now) if level < self.LOW else None
        self.high_since = (self.high_since or now) if level > self.HIGH else None
        med = lambda a, b: (float(np.median([q for t_, q in self.hist if a <= t_ <= b])) if any(a <= t_ <= b for t_, q in self.hist) else None)
        if self.trial:
            t0, snr0, lvl0 = self.trial
            if now - t0 >= 5.0 or (now - t0 >= 1.0 and level > self.HIGH + 4):
                snr1 = med(t0 + 1.5, now)
                if snr1 is not None and snr0 is not None and snr1 >= snr0 + self.GAIN_DB and level <= self.HIGH + 4:
                    self.say(f"the signal arrived weak (level {lvl0:.1f}): tuner IF gain one step up (step {self.step}, level now {level:.1f}), signal {snr0:.1f} -> {snr1:.1f} dB")
                    self.block_until = now + 20; self.changes += 1
                else:
                    self.step -= 1; self.send(self.step); self.block_until = now + 300
                    self.say(f"tried one step more tuner IF gain for the weak signal: no gain ({'?' if snr0 is None else f'{snr0:.1f}'} -> {'?' if snr1 is None else f'{snr1:.1f}'} dB), taken back")
                self.trial = None; self.low_since = self.high_since = None
            return
        if self.high_since and now - self.high_since >= 1.5 and self.step > self.MIN_STEP:
            self.step -= 1; self.send(self.step); self.block_until = now + 10; self.high_since = self.low_since = None; self.changes += 1
            self.say(f"the signal arrives strong again (level {level:.1f}): tuner IF gain one step down (step {self.step})"); return
        if (self.low_since and now - self.low_since >= 3.0 and now >= self.block_until and self.step < self.MAX_STEP):
            snr0 = med(now - 3.0, now)
            if snr0 is not None and snr0 < 27.0:
                self.step += 1; self.send(self.step); self.trial = (now, snr0, level)


class Pacer:
    """Even output for the player. Fields leave the decoder in order, so one slow field holds back the ones behind it and
    then they all arrive at once; a player fed like that stalls and jumps. Here every piece of the stream is handed on at
    the same delay after it was received: as long as the slowest field of the last two minutes took, plus a margin. The
    delay grows at once when a field takes longer and shrinks (3 s a minute) when fields get faster; the player then
    plays up to 5 % faster until it is back at its usual distance from the newest video (no jump, no pause)."""
    D_MIN, D_MAX, D_START, MARGIN, WINDOW, SHRINK = 4.0, 15.0, 5.0, 0.5, 120.0, 0.05

    def __init__(self, sink, stop_ev, start=True, d_start=None):
        import collections
        self.sink, self.stop_ev = sink, stop_ev; self.q = collections.deque(); self.cv = threading.Condition()
        self.D = min(self.D_MAX, max(self.D_MIN, float(d_start or self.D_START))); self.lags = collections.deque(); self.t_last = None; self.recent = collections.deque(); self.recent_n = 0; self.t_out = 0.0
        self.bypass = False                                # True: no pacing, everything goes on at once
        if start: threading.Thread(target=self.run, daemon=True).start()

    def push(self, data, t_cap, now=None):
        """data: bytes of the stream received up to wall time t_cap. Returns the delay in use."""
        now = time.time() if now is None else now
        self.lags.append((now, now - t_cap))
        while self.lags[0][0] < now - self.WINDOW: self.lags.popleft()
        need = min(self.D_MAX, max(self.D_MIN, max(l_ for _, l_ in self.lags) + self.MARGIN))
        self.D = need if need >= self.D else max(need, self.D - self.SHRINK * (now - (self.t_last or now)))
        self.t_last = now
        if data:
            with self.cv: self.q.append((t_cap + self.D, data)); self.cv.notify()
        return self.D

    def step(self, now):
        """Hand on what is due at `now`; returns how long to wait for the next piece."""
        with self.cv:
            if not self.q: return 0.1
            if self.q[0][0] > now and not self.bypass: return min(0.1, self.q[0][0] - now)
            data = self.q.popleft()[1]; self.recent.append(data); self.recent_n += len(data); self.t_out = now
            while self.recent_n > 2_500_000 and len(self.recent) > 1: self.recent_n -= len(self.recent.popleft())
        try: self.sink(data)
        except Exception: pass
        return 0.0

    def run(self):
        while not self.stop_ev.is_set():
            w = self.step(time.time())
            if w > 0:
                with self.cv: self.cv.wait(w)

    def tail(self):
        """The last second or so that was handed on (a restarted ffmpeg begins with it)."""
        with self.cv: return b"".join(self.recent)


class Live:
    """Dongle -> tap files (gapless) -> front end (CPU thread) -> fold3 decoder (GPU, batches of fields) -> RS -> TS
    -> ffmpeg -> HLS for the page; the raw TS is also served for VLC."""

    def __init__(self, rf, program, replay=None):
        self.rf, self.program, self.replay = rf, program, replay
        self.stop_ev = threading.Event(); self.jobq = queue.Queue(); self.worker = None
        self.ff = None; self.ff_prog = None; self.t0 = None; self.ff_lock = threading.Lock(); self.ts_path = os.path.join(LIVE, "live.ts"); self.sid = int(time.time())

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def phase(self, s):
        with LOCK: STATE["live"]["phase"] = s

    def run(self):
        with LOCK:
            STATE["mode"] = "live"; STATE["live"] = dict(running=True, rf=self.rf, program=self.program, phase="starting the dongle",
                                                       delay=None, ok_pct=None, fields=0, speed=None, hls=False, sid=self.sid)
        try:
            for f in os.listdir(LIVE):
                p = os.path.join(LIVE, f)
                if os.path.isfile(p):
                    try: os.remove(p)
                    except OSError: pass
            self.tapdir = os.path.join(LIVE, "tap"); os.makedirs(self.tapdir, exist_ok=True)
            for f in os.listdir(self.tapdir):
                try: os.remove(os.path.join(self.tapdir, f))
                except OSError: pass
            self.t_run = time.time(); self.worker = Worker(self.rf, self.replay)
            if not self.replay: self.level_check()
            self.worker.cmd(cmd="tap_start", dir=self.tapdir, seg_s=0.25); self.t_tap = time.time()
            # The delay this channel needed last time, from the start. (Starting at 5 s and growing to 7-10 s while it
            # played would eat what the player has waiting: the picture would freeze, or have to be played slower,
            # which is heard as slowed-down sound. So the picture starts those seconds later instead.)
            self._d_prev = (SET["channels"].get(str(self.rf)) or {}).get("delay_s"); self._dmax = 0.0
            self.pacer = Pacer(self.feed_ff, self.stop_ev, d_start=self._d_prev)
            if self._d_prev and self._d_prev > Pacer.D_START + 0.4:
                log(f"live: the picture will run {self._d_prev:.1f} s behind the antenna from the start (what this channel needed last time)")
            ths = [threading.Thread(target=t, daemon=True) for t in (self.fe_loop, self.dec_loop)]
            for t in ths: t.start()
            while not self.stop_ev.is_set(): time.sleep(0.2)
        except Exception as ex:
            log("live:", ex); traceback.print_exc()
        finally:
            self.stop_ev.set(); self.stop_ff()
            if self.worker:
                try: self.worker.cmd(cmd="tap_stop")
                except Exception: pass
                self.worker.close()
            with LOCK:
                STATE["live"]["running"] = False; STATE["live"]["phase"] = "stopped"
                if STATE["mode"] == "live": STATE["mode"] = "idle"

    def _level(self, seconds, after=None):
        path = os.path.join(DATA, "level.cu8"); self.worker.snap(seconds, path, after=after); lvl = level_rms(read_cu8(path))
        try: os.remove(path)
        except OSError: pass
        return lvl

    def level_check(self):
        """The signal can arrive a few dB weaker or stronger than when the channel was tuned. Half a second at the start:
        if the converter level is well off its good range, the IF gain step that fixes it - changed while the dongle
        streams if it takes that (checked on the level), else by opening it again (about 7 s). Kept for this channel."""
        try:
            lvl = self._level(0.5)
        except Exception as ex:
            log("live: level check skipped:", ex); return
        self.settled = True
        C = level_max(); st0 = self.worker.ifm - 10000; st1 = best_ifm_step(lvl, st0, room=0.9)
        if st1 == st0:
            log(f"live: level {lvl:.1f} at IF gain step {st0} (ceiling {C:g})"); return
        how = None
        try:
            self.worker.cmd(cmd="ifm", value=10000 + st1); ev = self.worker.wait_event("ifm", 5)
            if ev is not None and ev.get("rc") == 0:
                lvl2 = self._level(0.3, after=int(ev.get("mark", 0)) + 2 * int(0.3 * FS))
                if np.log(max(lvl2, 1e-3) / max(lvl, 1e-3)) / ((st1 - st0) * np.log(IF_STEP)) >= 0.4 or lvl2 > 60:
                    self.worker.ifm = 10000 + st1; self.worker.ifm_bad = False
                    how = f"changed while streaming (attempt {ev.get('tries', 1)}), level now {lvl2:.1f}"
        except Exception as ex:
            log("live: IF gain change while streaming failed:", ex)
        if how is None:
            self.worker.close(); self.worker = Worker(self.rf, ifm=10000 + st1, quiet=True); how = "the dongle was opened again for it"
        log(f"live: level {lvl:.1f} at IF gain step {st0} is {'over the ceiling of %g' % C if lvl > C else 'low'}: IF gain step {st1} now ({how})")
        with LOCK: SET["channels"].setdefault(str(self.rf), {"rf": self.rf})["ifm"] = 10000 + st1
        save_settings()

    def level_watch(self, now):
        """While live runs: the level over the ceiling for 2 s -> the tuner's IF gain one step down; so low for 5 s that
        one step more stays 10 % under the ceiling -> one step up. Changed while the dongle streams (a 50 ms blip). The
        change is checked on the level; a dongle that does not take it is asked once more, then left alone this session."""
        C = level_max(); w = self.worker; lw = getattr(self, "_lw", None) or dict(hi=None, lo=None, sent=None, tries=0, off=False, block=0.0); self._lw = lw
        if lw["off"]: return
        if lw["sent"]:                                      # a change is under way: did the level follow?
            t_s, lvl0, st_new, up = lw["sent"]
            if now - t_s < 1.2: return
            if (self.lvl >= lvl0 * 1.18) if up else (self.lvl <= lvl0 * 0.85):
                w.ifm = 10000 + st_new; lw.update(sent=None, tries=0, hi=None, lo=None, block=now + 8.0)
                log(f"live: level {lvl0:.1f} was {'low' if up else 'over the ceiling of %g' % C}: IF gain step {st_new} now (changed while streaming, level now {self.lvl:.1f})")
                with LOCK: SET["channels"].setdefault(str(self.rf), {"rf": self.rf})["ifm"] = 10000 + st_new
                save_settings()
            elif lw["tries"] >= 2:
                lw.update(sent=None, off=True); log(f"live: level {self.lvl:.1f} is {'low' if up else 'over the ceiling of %g' % C}, but the dongle did not take the IF gain change while streaming - stop and start the channel to have it set")
            else:
                lw["sent"] = (now, lvl0, st_new, up); lw["tries"] += 1; w.cmd(cmd="ifm", value=10000 + st_new)
            return
        st0 = w.ifm - 10000
        if now < lw["block"]: lw["hi"] = lw["lo"] = None; return
        lw["hi"] = (lw["hi"] or now) if (self.lvl > C and st0 > IFM_MIN) else None
        lw["lo"] = (lw["lo"] or now) if (0.5 < self.lvl and self.lvl * IF_STEP <= 0.9 * C and st0 < IFM_MAX) else None
        if lw["hi"] and now - lw["hi"] >= 2.0:
            lw["sent"] = (now, self.lvl, st0 - 1, False); lw["tries"] = 1; w.cmd(cmd="ifm", value=10000 + st0 - 1)
        elif lw["lo"] and now - lw["lo"] >= 5.0:
            lw["sent"] = (now, self.lvl, st0 + 1, True); lw["tries"] = 1; w.cmd(cmd="ifm", value=10000 + st0 + 1)

    def taps(self):
        """Complete tap files in order (each 0.25 s); deletes them once read."""
        n = 0; dump = None; dump_left = 0; self.fe_skipped = 0.0
        if not self.replay:                                 # the first 20 s of every live session, raw, for fault finding
            try: dump = open(os.path.join(DATA, "live_start.cu8"), "wb"); dump_left = 80
            except OSError: dump = None
        while not self.stop_ev.is_set():
            p = os.path.join(self.tapdir, f"tap_{n:06d}.cu8")
            if os.path.exists(p):
                if n == 0: self.t0 = os.path.getmtime(p) - max(0.25, getattr(self.worker, "usb_s", 0.25))   # wall time of the stream's first sample
                if dump_left <= 0 and n > 8 and os.path.exists(os.path.join(self.tapdir, f"tap_{n + 24:06d}.cu8")):
                    # the front end is 6 s or more behind the dongle: jump to the newest samples (it re-locks by itself)
                    newest = n + 24
                    while os.path.exists(os.path.join(self.tapdir, f"tap_{newest + 1:06d}.cu8")): newest += 1
                    for q in range(n, newest - 1):
                        try: os.remove(os.path.join(self.tapdir, f"tap_{q:06d}.cu8"))
                        except OSError: pass
                    sk = (newest - 1 - n) * 0.25; self.fe_skipped += sk; self.t0 += sk
                    log(f"live: the front end fell {sk + 0.5:.0f} s behind the dongle, skipped ahead"); n = newest - 1; continue
                d = None
                for _try in range(300):                    # Windows: a file just renamed can be locked for a moment (virus scanner)
                    try: d = np.fromfile(p, np.uint8); break
                    except OSError:
                        if self.stop_ev.is_set(): return
                        time.sleep(0.01)
                try: os.remove(p)
                except OSError: self._stale = getattr(self, "_stale", []) + [p]
                for q_ in getattr(self, "_stale", [])[:4]:   # files that could not be deleted yet: try again later
                    try: os.remove(q_); self._stale.remove(q_)
                    except OSError: pass
                if d is None:                              # unreadable for 3 s: go on without this quarter second (the front end re-locks)
                    log(f"live: could not read {os.path.basename(p)}, skipped"); n += 1; continue
                if dump_left > 0 and dump is not None:
                    try: dump.write(d.tobytes())
                    except OSError: dump_left = 0
                    dump_left -= 1
                    if dump_left <= 0: dump.close()
                n += 1; yield d
            else:
                if self.worker and not self.worker.alive: log("live: the capture stopped"); self.stop_ev.set(); return
                self.stop_ev.wait(0.03)

    def fe_loop(self):
        F = ENGINE.mod()
        try:
            prior = prior_for(self.rf); secs = 0.75 if prior else 2.0
            self.phase("locking on (front end)" + ("" if prior else ", first time on this channel: about 30 s"))
            gen = self.taps(); buf = []
            if not self.replay and not getattr(self, "settled", False):
                for _ in range(4): next(gen)                  # the tuner's level settles for ~0.7 s after it starts: skip 1 s
            while sum(len(x) for x in buf) < 2 * int(secs * FS):
                buf.append(next(gen))
            t_l = time.time(); raw = np.concatenate(buf); st = F.open_stream(raw, len(raw) / 2 / FS, prior)
            self.stream = st; self.phase("decoding"); js0 = st.jobs()
            log(f"live: locked on in {time.time() - t_l:.1f} s ({time.time() - self.t_run:.1f} s after the click)")
            if self.replay: self.push_jobs(js0)
            if not prior:
                with LOCK:
                    ch = SET["channels"].setdefault(str(self.rf), {"rf": self.rf})
                    ch["prior"] = dict(P=float(st.P), h_re=np.real(st.h).tolist(), h_im=np.imag(st.h).tolist(), wh=WH())
                save_settings()
            self.fe_busy = 0.0; self.fe_sig = 0.0; catching = not self.replay; nskip = 0 if self.replay else len(js0)
            # (the fields the lock was made on are skipped too: the picture then starts on one unbroken stream)
            self.lvl = 0.0
            # (the IF gain step is chosen when the dongle opens - see level_check; this driver refuses changes while it
            #  streams, so automatic step changes here are off; level_watch moves it while the channel plays)
            self.ifg = (IfGain(self.worker.ifm - 10000, lambda step: self.worker.cmd(cmd="ifm", value=10000 + int(step)), lambda m_: log("live:", m_),
                               lambda: getattr(self.worker, "ifm_bad", False))
                        if (not self.replay and int(SET.get("auto_if_live", 0))) else None)
            for d in gen:
                tb = time.perf_counter(); st.feed(d); st.track(); js = st.jobs()
                self.lvl = float(np.sqrt(2.0 * np.mean((d[::16].astype(np.float32) - 127.4) ** 2)))     # level of the raw samples (rms)
                if not catching and not self.replay: self.level_watch(time.time())
                if self.ifg is not None and not catching:
                    try:
                        sq = [s_[4] for s_ in st.syncs[-10:] if s_[5]]
                        self.ifg.update(time.time(), self.lvl, float(np.median(sq)) if sq else None)
                    except Exception as ex:
                        log("live: automatic IF gain switched off:", ex); self.ifg = None
                if catching:                              # start-up: samples piled up while locking on. Those fields would fill
                    try: behind = sum(1 for f_ in os.listdir(self.tapdir) if f_.endswith(".cu8"))   # the decoder for most of a
                    except OSError: behind = 0                                                      # minute: start at "now"
                    if behind > 2 and nskip < 800: nskip += len(js); js = []
                    else:
                        catching = False
                        if nskip: log(f"live: start-up: skipped the {nskip} fields ({nskip / 41.3:.1f} s) that piled up while locking on")
                self.push_jobs(js)
                self.fe_busy += time.perf_counter() - tb; self.fe_sig += len(d) / 2 / FS
                with LOCK: STATE["live"]["sync_db"] = round(float(np.median([s[4] for s in st.syncs[-40:]])), 1)
        except StopIteration:
            pass
        except Exception as ex:
            log("live front end:", ex); traceback.print_exc(); self.stop_ev.set()

    MAX_BACKLOG = 620                                     # fields (~15 s): beyond this, skip ahead instead of lagging

    def step_down(self, why, remember=False):
        """The picture is costing the reception: one step lighter for the rest of this session (graphics-card encoder ->
        processor encoder -> one picture per interlaced frame -> the 720-line picture). remember: the channel
        starts that way from now on (until the next tune, or until the Picture setting is saved again)."""
        if not getattr(self, "ff_more", False): return
        self.steps_down = getattr(self, "steps_down", 0) + 1
        if remember: PIC_STEPS[int(self.rf)] = self.steps_down
        log(f"live: {why} - the picture goes one step lighter" + (" on this channel until the app is restarted (or Advanced settings > Picture > Save)" if remember else " for this session"))
        self.ff_more = False; self.ff_redo = True

    def push_jobs(self, jobs):
        for j in jobs: self.jobq.put(j)
        if self.jobq.qsize() > self.MAX_BACKLOG:          # decoder slower than the broadcast: keep only the newest ~5 s
            n = 0
            while self.jobq.qsize() > 200:
                try: self.jobq.get_nowait(); n += 1
                except queue.Empty: break
            self.skipped = getattr(self, "skipped", 0) + n; self.skip_events = getattr(self, "skip_events", 0) + 1
            log(f"live: decoder is behind the broadcast, skipped {n} fields ({n / 41.3:.0f} s) to catch up")
            if self.skip_events >= 2 and getattr(self, "ff_more", False) and self.ff is not None:
                self.skip_events = 0; self.step_down("the decoder fell behind the broadcast twice")

    def dec_loop(self):
        F = ENGINE.mod(); rs = F.RS3(); fts = open(self.ts_path, "wb"); n_done = 0; t_first = None
        try:
            def batches():                                # whatever has queued, up to the batch limit
                while not self.stop_ev.is_set():
                    try:
                        jobs = [self.jobq.get(timeout=0.5)]
                    except queue.Empty:
                        continue
                    time.sleep(0.02)
                    while len(jobs) < int(SET["batch"]):
                        try: jobs.append(self.jobq.get_nowait())
                        except queue.Empty: break
                    yield jobs
            t = time.time(); t_stat = time.time(); ok0 = bad0 = 0; import collections as _c; ok_hist = _c.deque()
            trk = int((SET["channels"].get(str(self.rf)) or {}).get("track") or SET["track_live"])
            if trk != int(SET["track_live"]): log(f"live: this channel is decoded with {trk} search paths (found better in tuning)")
            for jobs, res in ENGINE.decode_pipe(batches(), trk, LIVE_DEADLINE_S, LIVE_TTHR, LIVE_WCAP, early=LIVE_EARLY_S):
                if self.stop_ev.is_set(): break
                for r_ in res or []:                     # recoveries the decoder needed (bursts of interference show up here)
                    if isinstance(r_, dict): self.rw_sum = getattr(self, 'rw_sum', 0) + int(r_.get('rewinds', 0)) + int(r_.get('restarts', 0)); self.rw_n = getattr(self, 'rw_n', 0) + 1
                if time.time() - t_stat > 10:            # a status line every 10 s (what to look at when the picture breaks up)
                    try:
                        tm = getattr(ENGINE.dev, "timing", {}) or {}; st = self.stream
                        dok, dbad = rs.ok - ok0, rs.bad - bad0; ok0, bad0 = rs.ok, rs.bad
                        try: ntap = sum(1 for f_ in os.listdir(self.tapdir) if f_.endswith(".cu8"))
                        except OSError: ntap = 0
                        sdb = [s_[4] for s_ in getattr(st, "syncs", [])[-40:]]
                        hn = list(tm.get("hold_n") or [0, 0, 0, 0]); hn0 = getattr(self, "_hn0", [0, 0, 0, 0]); self._hn0 = hn
                        hw_ = [a_ - b_ for a_, b_ in zip(hn, hn0)]
                        hp = " / ".join("%.1f%%" % (100 * x_ / max(sum(hw_), 1)) for x_ in hw_)
                        rw0 = getattr(self, "_rw0", (0, 0)); rw1 = (getattr(self, "rw_sum", 0), getattr(self, "rw_n", 0)); self._rw0 = rw1
                        rpf = (rw1[0] - rw0[0]) / max(rw1[1] - rw0[1], 1)
                        rq0 = getattr(self, "_rq0", dict(REQ)); self._rq0 = dict(REQ); sa = seg_age()
                        try: nseg = sum(1 for f_ in os.listdir(LIVE) if f_.startswith("seg_"))
                        except OSError: nseg = 0
                        pic = (f"picture: converter {'running' if (self.ff is not None and self.ff.poll() is None) else 'NOT running'}, {nseg} video pieces on disk, newest {('%.1f s old' % sa) if sa is not None else 'none'}, "
                               f"playlist {'there' if STATE['live'].get('hls') else 'NOT there'}; the page asked for the playlist {REQ['m3u8'] - rq0['m3u8']} times and for {REQ['seg'] - rq0['seg']} pieces "
                               f"({REQ['miss'] - rq0['miss']} not found) since the last status; ")
                        log(f"live status (v{VERSION}/{getattr(F, 'VERSION', 'old decoder file')}): {n_done} fields decoded, last 10 s {100 * dok / max(dok + dbad, 1):.1f}% packets OK; "
                            f"signal {np.median(sdb) if sdb else 0:.1f} dB, level {getattr(self, 'lvl', 0):.1f} (IF gain step {getattr(self.worker, 'ifm', 10000) - 10000}), carrier moved {getattr(st, 'fp', 0) - getattr(st, 'fp0', 0):+.1f} Hz; "
                            f"front end {ntap * 0.25:.1f} s behind the dongle, works at {getattr(self, 'fe_sig', 0) / max(getattr(self, 'fe_busy', 0), 1e-6):.1f}x real time, skipped {getattr(self, 'fe_skipped', 0):.0f} s; "
                            f"sample drops so far {getattr(st, 'drops', '?')}, re-locks {getattr(st, 'reacq', 0)}, fields lost in gaps {getattr(st, 'lost_fields', 0)}; fields still mostly lost {tm.get('dropped', '?')}; "
                            f"decoded from the far end {tm.get('rev_done', 0)} of {tm.get('rev_needed', 0)} fields that needed it ({tm.get('rev_start', 0)} bad start, {tm.get('rev_burst', 0)} burst, {tm.get('rev_gap', 0)} sample gap, {tm.get('rev_stuck', 0)} stuck; "
                            f"{tm.get('rev_seeded', 0)} from the next field's state, {tm.get('rev_met', 0)} met in the middle), given up for time {tm.get('gave_up', 0)}; longest a field took in the last 10 s {tm.get('hold_max', 0):.1f} s; waiting {self.jobq.qsize()}; "
                            f"recoveries per field {rpf:.1f} (whole run {getattr(self, 'rw_sum', 0) / max(getattr(self, 'rw_n', 0), 1):.1f}); "
                            f"backward passes not started blind because the pool was busy {tm.get('blind_skipped', 0)}, cut short {tm.get('rev_capped', 0)}; "
                            f"fields started from the previous field's end state {tm.get('seeded', 0)}, restarted from it {tm.get('reseeded', 0)} (seed failed {tm.get('unseeded', 0)}); "
                            f"time per field in the last 10 s: {hp} took under 3 s / 3-5 s / 5-8 s / longer; "
                            f"picture runs {getattr(self.pacer, 'D', 0):.1f} s behind the antenna (plus about 3 s in the player); " + pic
                            + (f"slowest field of the last 10 s: {tm['slow']}; " if tm.get('slow') else "") +
                            f"pool {tm.get('active_sum', 0) / max(tm.get('launches', 1), 1):.0f} busy of {tm.get('slots', '?')}, "
                            f"search {tm.get('search_s', 0):.0f} s, models {tm.get('model_s', 0):.0f} s" + (f"; {tm['dbg']}" if tm.get('dbg') else ""))
                        # The dongle losing samples is the sign that the picture encoder takes too much from the reception:
                        # in testing, 0-1 a session normally, one every few seconds with the graphics card encoding 1080p60.
                        dh = getattr(self, "_dh", []); dh.append((time.time(), int(getattr(st, "drops", 0) or 0))); self._dh = dh = [d_ for d_ in dh if d_[0] > time.time() - 32]
                        if getattr(self, "ff_more", False) and self.ff is not None and dh[-1][1] - dh[0][1] >= 3:
                            self._dh = []; self.step_down(f"the dongle lost samples {dh[-1][1] - dh[0][1]} times in half a minute")
                        # The decoder short of time although the signal is fine (few fields done in 3 s, the pool nearly
                        # full, fewer fields a second decoded than the 41.3 needed): the picture encoder may take too much.
                        # One step lighter, and remembered for this channel.
                        pool_ = tm.get("active_sum", 0) / max(tm.get("launches", 1), 1); slots_ = tm.get("slots") or 144
                        self._dmax = max(getattr(self, "_dmax", 0.0), float(getattr(self.pacer, "D", 0.0)))
                        if n_done >= 1600 and not self.replay:              # 40 s in: what this channel needs, for its next start
                            prev_ = getattr(self, "_d_prev", None)
                            want_ = round(min(9.0, max(Pacer.D_START, (0.5 * prev_ + 0.5 * self._dmax) if prev_ else self._dmax)), 1)
                            ch_ = SET["channels"].setdefault(str(self.rf), {"rf": self.rf})
                            if abs(float(ch_.get("delay_s") or 0) - want_) >= 0.2:
                                with LOCK: ch_["delay_s"] = want_
                                save_settings()
                        # (in testing, stepping down quickly changed little: the picture is usually not what the decoder
                        #  is short of. So the step is kept for a decoder that is really out of time: under 70 % of the
                        #  fields in 3 s with three quarters of the pool busy, for two status lines.)
                        share_ = hw_[0] / max(sum(hw_), 1); tight_ = n_done >= 300 and sum(hw_) >= 100 and pool_ >= 0.75 * float(slots_) and dok >= 0.9 * max(dok + dbad, 1)
                        slow2 = getattr(self, "_slow1", False) and tight_ and share_ < 0.70
                        self._slow1 = tight_ and share_ < 0.70
                        if (getattr(self, "ff_more", False) and self.ff is not None and slow2
                                and time.time() - getattr(self, "_load_t", 0) > 30):       # (a lighter picture needs half a minute to show)
                            self._load_t = time.time()
                            self.step_down(f"the decoder is short of time (only {100 * hw_[0] / sum(hw_):.0f}% of the fields done in under 3 s, signal fine)", remember=True)
                        hwd = SET.get("hardware") or {}
                        if (n_done >= 1600 and not getattr(self, "skipped", 0) and self.jobq.qsize() < 100 and hwd.get("gpu", {}).get("ok")
                                and (hwd.get("verdict_after_tune") or hwd.get("verdict")) != "live"):
                            # 40 s of live TV decoded without falling behind: this computer plays live, whatever a short test said
                            hwd["verdict_after_tune"] = "live"; save_settings()
                            log("live: the decoder keeps up with the broadcast: this computer is marked as good for live watching")
                        if sdb and np.median(sdb) < 27.5 and dbad > 0.005 * max(dok + dbad, 1):
                            log(f"   {100 * dbad / max(dok + dbad, 1):.1f}% of packets lost in the last 10 s at signal {np.median(sdb):.1f} dB: the signal is too weak "
                                f"or disturbed right now (reception, not the decoder)")
                    except Exception as e_:          # a fault in the status line must never stop the decoder
                        log(f"live status: could not be written ({type(e_).__name__}: {e_})")
                    t_stat = time.time()
                dt = time.time() - t; t = time.time(); out = bytearray()
                for r in res:
                    out += rs.push_res(r)
                last = jobs[-1]; t_cap = (self.t0 + (last["abs0"] + FL_SAMPLES) / FS) if self.t0 else t
                fts.write(out); fts.flush(); pace = self.pacer.push(bytes(out), t_cap); n_done += len(res)
                if fts.tell() > LIVE_TS_MAX:                # only the last ~2 minutes are kept (VLC and a converter restart
                    fts.seek(0); fts.truncate()            # read the newest part; the readers start over when it shrinks)
                ok_hist.append((t, rs.ok, rs.bad))
                while len(ok_hist) > 2 and ok_hist[0][0] < t - 10: ok_hist.popleft()
                if t_first is None: t_first = t
                tot = rs.ok + rs.bad
                with LOCK:
                    lv = STATE["live"]; lv["fields"] = n_done; lv["ok_pct"] = round(100 * rs.ok / max(tot, 1), 2)
                    d_ok_, d_bad_ = ok_hist[-1][1] - ok_hist[0][1], ok_hist[-1][2] - ok_hist[0][2]
                    lv["ok_recent"] = round(100 * d_ok_ / max(d_ok_ + d_bad_, 1), 2) if d_ok_ + d_bad_ > 0 else None
                    lv["delay"] = round(max(time.time() - t_cap, pace), 1); lv["speed"] = round(len(res) / max(dt, 1e-3), 1)
                    lv["batch"] = len(res); lv["queue"] = self.jobq.qsize()
                    SET["delay_est"] = lv["delay"]; SET["last_rf"] = self.rf
                dead = self.ff is not None and self.ff.poll() is not None
                if self.ff is not None and not dead and t - getattr(self, "_ffchk", 0) > 2:
                    self._ffchk = t; okh = getattr(self, "_okh", []); okh.append((t, rs.ok, rs.bad)); self._okh = okh = [h for h in okh if h[0] > t - 14]
                    d_ok, d_bad = okh[-1][1] - okh[0][1], okh[-1][2] - okh[0][2]
                    why = self.ff_stuck(t) if (d_ok + d_bad > 0 and d_ok >= 0.8 * (d_ok + d_bad)) else None    # (weak signal: nothing to convert)
                    if why:
                        log(f"live: the video converter is not delivering ({why}), restarting it"); self.ff_safe = True
                        if t - getattr(self, "ff_t0", t) < 60 and "page" not in why: self.ff_fails = getattr(self, "ff_fails", 0) + 1
                        self.stop_ff(force=True)
                    elif self.ff is not None: self.picture_check(t, d_ok + d_bad > 0 and d_ok >= 0.9 * (d_ok + d_bad))
                if getattr(self, "ff_redo", False) and not dead:
                    self.ff_redo = False; self.stop_ff(force=True)          # (picture setting changed: start the converter anew)
                if self.ff is None or dead or self.ff_prog != self.program:
                    if dead:
                        log("live: ffmpeg stopped, restarting it"); self.ff_safe = True
                        if t - getattr(self, "ff_t0", t) < 60: self.ff_fails = getattr(self, "ff_fails", 0) + 1
                    if os.path.getsize(self.ts_path) > 150_000 or n_done >= 24: self.start_ff()
        except Exception as ex:
            log("live decoder:", ex); traceback.print_exc(); self.stop_ev.set()
        finally:
            fts.close()

    def page_report(self, playing):
        """From the page, every few seconds while live is on: does it show a moving picture?"""
        now = time.time(); self.page_t = now
        if getattr(self, "page_first_t", None) is None: self.page_first_t = now
        if playing:
            if not getattr(self, "page_ok_t", 0):
                log("live: the page shows the picture" + (" (simple output path)" if getattr(self, "compat", False) else "")
                    + (f", {now - self.t_run:.0f} s after the click" if getattr(self, "t_run", None) and not getattr(self, "page_said", False) else ""))
                self.page_said = True
            self.page_ok_t = now

    def picture_check(self, now, stream_good):
        """Safety net: a page is open and has shown no picture for 30 s although the stream is good and the playlist is
        there. Whatever the reason, go back to the simple output path (no pacing, careful converter start, the newest
        2 MB of the stream first) and say so in the log. Once per session."""
        if getattr(self, "compat", False) or not stream_good or self.ff is None or not STATE["live"].get("hls"): return False
        first = getattr(self, "page_first_t", None)
        if first is None or now - getattr(self, "page_t", 0) > 8: return False             # no page open
        ref = max(getattr(self, "page_ok_t", 0), first, getattr(self, "ff_t0", 0))
        if now - ref < 30: return False
        self.compat = True; self.pacer.bypass = True; self.page_ok_t = 0
        log("live: the page has shown no picture for 30 s although the stream is good - switching to the simple output path (no pacing) and restarting the video converter")
        self.stop_ff(force=True); return True

    def ff_stuck(self, now):
        """Why the converter looks stuck (None if it is fine): it has been running 20 s, the stream is going in, and
        there has been no new piece of video for 12 s - or the page asked for a restart."""
        kick = getattr(self, "ff_kick", False); self.ff_kick = False
        if now - getattr(self, "ff_t0", now) < 20 or now - self.pacer.t_out > 3: return None       # (nothing going in: not its fault)
        if kick: return "the page has had no picture for a while"
        newest = 0.0
        try:
            for e_ in os.scandir(LIVE):
                if e_.name.startswith("seg_"): newest = max(newest, e_.stat().st_mtime)
        except OSError:
            return None
        return None if now - newest < 12 else ("no video piece at all yet" if not newest else f"no new video piece for {now - newest:.0f} s")

    # ---- ffmpeg: TS -> HLS for the page
    def start_ff(self):
        with self.ff_lock:
            self._start_ff()

    def _start_ff(self):
        if self.ff is not None and self.ff.poll() is None and self.ff_prog == self.program: return    # already done by another caller
        progs = note_programs(self.rf, self.ts_path)
        prog = pick_program(progs, self.program)
        if prog is None:
            if time.time() - getattr(self, "_noprog_t", 0) > 10:
                self._noprog_t = time.time(); log(f"live: no picture yet - no program with video found in what is decoded so far (programs seen: {sorted(progs) or 'none'})")
            return
        if self.program is not None and prog != self.program:
            log(f"live: program {self.program} has no video in the decoded stream, showing program {prog} instead")
        self.stop_ff()
        ff = ts_tools.find_ffmpeg()
        if not ff:
            log("ffmpeg not found: watch with VLC (link under the picture)"); self.ff_prog = self.program = prog; return
        for f in os.listdir(LIVE):
            if f.startswith("seg_") or f.endswith(".m3u8"):
                try: os.remove(os.path.join(LIVE, f))
                except OSError: pass
        pi = progs[str(prog)]
        log(f"live: starting the picture for program {prog} ({pi.get('num') or '?'} {pi.get('name') or ''}, video PID {pi.get('video_pid')}, {pi.get('res') or pi.get('video') or '?'})")
        # The picture for the page. Full size by default.
        # A converter that failed in its first minute is not started the same way again: graphics-card encoder ->
        # processor encoder -> the lighter 720-line picture.
        kept = int(PIC_STEPS.get(int(self.rf), 0)) if not getattr(self, "steps_down", 0) else 0
        if kept and not getattr(self, "_kept", False):
            self._kept = True; self.steps_down = kept       # (found earlier: the decoder falls behind on this channel with the full picture)
        fails = getattr(self, "ff_fails", 0) + getattr(self, "steps_down", 0)
        want = SET.get("picture", "full")
        # the steps from what was asked for down to the lightest: (full size?, both fields = 59.94 pictures/s?, encoder)
        ladder = {"full_gpu": [(True, True, "nvenc"), (True, True, "x264"), (True, False, "x264"), (False, False, "x264")],
                  "full": [(True, True, "x264"), (True, False, "x264"), (False, False, "x264")],
                  "full30": [(True, False, "x264"), (False, False, "x264")]}.get(want, [(False, False, "x264")])
        if ladder[0][2] == "nvenc" and ts_tools.pick_encoder(ff) != "nvenc": ladder = ladder[1:]      # (tested once, half a second)
        if ts_tools.whole_pictures(pi) and (pi.get("height") or 720) <= 720:      # 720p: the lighter steps would change nothing
            ladder = [l_ for l_ in ladder if l_[0] and l_[1]] or ladder[:1]
        lvl = min(fails, len(ladder) - 1); full, fields, enc = ladder[lvl]
        self.ff_full, self.ff_enc, self.ff_more = full, enc, lvl < len(ladder) - 1
        src = (f"{pi['width']}x{pi['height']}" + (f", {pi['fps']:g} frames a second" if pi.get("fps") else "")) if pi.get("width") else None
        how = (("the station's own size" + (f" ({src})" if src else "") + (", whole pictures, passed on as they come" if ts_tools.whole_pictures(pi)
                else ", interlaced pictures as their two fields (59.94 pictures a second)" if fields
                else ", one picture per interlaced frame (29.97 a second)") + "; encoded by "
                + ("the graphics card (NVENC)" if enc == "nvenc" else "the processor (x264)")) if full else "lighter picture: 720 lines at most, 30 pictures a second for interlaced stations")
        if how != getattr(self, "_how", None): self._how = how; log("live: picture for the page: " + how)
        with LOCK: STATE["live"]["picture"] = ("full" if fields else "full30") if full else "light"; STATE["live"]["encoder"] = enc
        ffp = subprocess.Popen(ts_tools.hls_cmd(ff, pi, LIVE, fast=False, full=full, enc=enc, fields=fields), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, creationflags=NOWIN | (0x00004000 if os.name == "nt" else 0))   # below normal:
        #                                              the dongle's reader and the decoder go first, the picture encoder takes what is left
        self.ff_t0 = time.time()
        q = queue.Queue()
        try:
            if getattr(self, "compat", False):                # simple path: the newest 2 MB decoded, then the stream as it comes
                with open(self.ts_path, "rb") as f_:
                    f_.seek(max(0, os.path.getsize(self.ts_path) - 2_000_000) // 188 * 188); q.put(f_.read())
            else:
                q.put(self.pacer.tail())                      # the last second that went out, then the stream as it comes
        except Exception: pass
        self.ffq = q; self.ff = ffp
        threading.Thread(target=self._ff_err, args=(self.ff,), daemon=True).start()
        threading.Thread(target=self._ff_feed, args=(self.ff, self.ffq), daemon=True).start()
        self.ff_prog = self.program = prog; self.sid += 1
        with LOCK:
            STATE["live"]["program"] = prog; STATE["live"]["sid"] = self.sid; SET["last_program"] = prog
        threading.Thread(target=self._hls_watch, args=(self.ff,), daemon=True).start()

    def _ff_err(self, p):
        for line in p.stderr:
            line = line.decode("utf-8", "ignore").strip() if isinstance(line, bytes) else line.strip()
            if not line or any(x in line for x in ("Packet corrupt", "non-existing PPS", "Invalid frame dimensions", "Last message repeated",
                                                   "concealing", "error while decoding", "Warning MVs", "ac-tex damaged", "Invalid mb type",
                                                   "end mismatch", "slice mismatch", "corrupt decoded frame", "invalid cbp")):
                continue
            self.ff_msgs = getattr(self, "ff_msgs", 0) + 1
            if self.ff_msgs <= 20: log("ffmpeg:", line[-200:])

    def _hls_watch(self, p):
        while p.poll() is None and not self.stop_ev.is_set():
            if os.path.exists(os.path.join(LIVE, "live.m3u8")):
                with LOCK: STATE["live"]["hls"] = True
                return
            time.sleep(0.3)

    def feed_ff(self, data):
        if self.ff and self.ff.poll() is None and data: self.ffq.put(data)

    def _ff_feed(self, p, q):
        while p.poll() is None:
            try:
                d = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if d is None: break
            try:
                p.stdin.write(d); p.stdin.flush()
            except Exception:
                break

    def stop_ff(self, force=False):
        if self.ff:
            ffp = self.ff
            try: self.ffq.put(None)
            except Exception: pass
            def _kill():
                try: ffp.kill()
                except Exception: pass
            def _close():
                try: ffp.stdin.close()
                except Exception: pass
            if force: _kill()
            th = threading.Thread(target=_close, daemon=True); th.start(); th.join(2.0)
            if th.is_alive():                             # the feeder is stuck in a write (the converter is not reading): end it
                _kill(); th.join(2.0)
            try: ffp.wait(timeout=3)
            except Exception: _kill()
            self.ff = None
            with LOCK: STATE["live"]["hls"] = False

    def switch_program(self, prog):
        if prog == self.ff_prog and self.ff is not None and self.ff.poll() is None: return     # already showing it
        log(f"live: switching to program {prog}")
        self.program = prog
        with LOCK: STATE["live"]["program"] = prog; STATE["live"]["hls"] = False
        threading.Thread(target=self.start_ff, daemon=True).start()

    def stop(self):
        self.stop_ev.set()


FL_SAMPLES = 77431.0
LIVE_OBJ = [None]
PIC_STEPS = {}                                     # RF channel -> picture steps lighter, found while the app runs
ENGINE_KIND_ASKED = [SET.get("decoder", "auto")]


def stop_live():
    if LIVE_OBJ[0]:
        LIVE_OBJ[0].stop(); t = time.time()
        while STATE["live"].get("running") and time.time() - t < 15: time.sleep(0.1)
        LIVE_OBJ[0] = None


# ----------------------------------------------------------------------------------------------- tuning
PILOT_F = 0.509441e6                               # where an ATSC 1.0 pilot lands in the folded capture


class SidebandUnavailable(Exception):
    pass


def _psd(raw, nf=1 << 16, max_blocks=60):
    """Power spectrum of a capture (the folded band, 48.8 Hz bins), frequencies in order."""
    x = (raw[0::2].astype(np.float32) - 127.4) + 1j * (raw[1::2].astype(np.float32) - 127.4)
    k = min(len(x) // nf, max_blocks)
    if k < 1: return None, None
    w = np.hanning(nf).astype(np.float32); S = np.zeros(nf)
    for i in range(k): S += np.abs(np.fft.fft(x[i * nf:(i + 1) * nf] * w)) ** 2
    return np.fft.fftshift(np.fft.fftfreq(nf, 1 / FS)), np.fft.fftshift(S) / k


def _peak(f, S, fc, half, excl=None):
    """Strongest bin within fc +- half (not within 400 Hz of excl): (frequency, dB above the floor around fc, dB)."""
    m = np.abs(f - fc) < half
    if excl is not None: m &= np.abs(f - excl) > 400
    i = np.flatnonzero(m); j = i[np.argmax(S[i])]
    ref = np.median(S[(np.abs(f - fc) < 250e3) & (np.abs(f - fc) > 10e3)])
    return float(f[j]), float(10 * np.log10(S[j] / max(ref, 1e-30))), float(10 * np.log10(S[j] + 1e-30))


def pilot_snr(raw):
    f, S = _psd(raw)
    if f is None: return 0.0, 0.0
    fp, snr, _ = _peak(f, S, PILOT_F, 40e3)
    return snr, fp


def level_db(raw):
    """Level of the raw samples (dB, relative): an empty channel shows the receiver's own noise."""
    d = raw[::8].astype(np.float32) - 127.4
    return float(10 * np.log10(float(np.mean(d * d)) + 1e-9))


def leak_report(raw):
    """Narrow peaks besides the channel's own pilot, in dB relative to it: a second pilot close to it (two stations on
    the same channel), and the pilots of the next channel up and down (they fold to 0.4 MHz below / above it)."""
    f, S = _psd(raw)
    if f is None: return {}
    fp, snr_p, a_p = _peak(f, S, PILOT_F, 40e3); out = {}
    f2, s2, a2 = _peak(f, S, fp, 60e3, excl=fp)
    if s2 >= 14: out["second"] = (round((f2 - fp) / 1e3, 1), round(a2 - a_p, 1))
    for name, fc in (("up", PILOT_F - 0.4e6), ("down", PILOT_F + 0.4e6)):
        fq, sq, aq = _peak(f, S, fc, 60e3)
        if sq >= 14: out[name] = round(aq - a_p, 1)
    return out


def lock_capture(raw, seconds, P=None):
    """Lock onto a capture and follow it: signal (median field-sync SNR, dB), stream, fields, samples per field.
    P: this channel's samples per field from an earlier look; without it they are read off the positions of the field
    syncs - and a capture in which no field syncs are found is rejected at once (snr None) instead of searched."""
    F = ENGINE.mod(); QUIET.on = True
    try:
        try:
            st = F.open_stream(raw, seconds, dict(auto="only"))      # read off this capture itself (the first look's value
        except LookupError:                                          # can be far off on a weak channel)
            if not P: raise
            st = F.open_stream(raw, seconds, dict(P=float(P), h=None))
        st.end(); st.track(); jobs = st.jobs()
    except LookupError:
        return dict(snr=None, st=None, jobs=[], P=None, err="no field syncs")
    except Exception as ex:
        return dict(snr=None, st=None, jobs=[], P=None, err=f"{type(ex).__name__}: {ex}")
    finally:
        QUIET.on = False
    sy = [s_[4] for s_ in st.syncs]
    return dict(snr=float(np.median(sy)) if sy else None, st=st, jobs=jobs, P=float(st.P), err=None)


def level_rms(raw):
    """Level of the raw samples as the live status shows it (rms of the complex samples, in converter steps)."""
    d = raw[::16].astype(np.float32) - 127.4
    return float(np.sqrt(2.0 * np.mean(d * d)))


IFM_MIN, IFM_MAX, IF_STEP = 1, 10, 1.5              # one IF gain step is about x1.5 in level (3.5 dB)


def level_max():
    """The highest level (rms of the raw samples) at which the dongle still delivers a clean signal. Above it the data
    comes out distorted while the signal figure, measured on the field syncs, still reads fine.
    The limit is in the tuner / converter, not in the size of the samples (range test: with more digital gain the
    same tuner setting decodes cleanly at levels 22-32, and one IF step too many breaks at any digital gain). At
    digital gain x1.0 it sits at level 20.5-21 on the tested dongle: the ceiling is 20 x the digital gain - 32 at x1.6. Too LOW a level costs signal as well (the samples'
    rounding), so: as high as possible under the ceiling. Advanced settings > Level ceiling."""
    try:
        sc = fir_scale()
        if abs(float(SET.get("level_ceiling_fir") or 0) - sc) > 0.01:      # digital gain changed (or older settings):
            SET["level_ceiling"] = round(20.0 * sc, 1); SET["level_ceiling_fir"] = sc      # the ceiling moves with it
        return float(min(80.0, max(10.0, SET.get("level_ceiling") or 20.0 * sc)))
    except Exception: return 32.0


def best_ifm_step(level, step, room=1.0):
    """IF gain step for a converter level measured at `step`: down as far as needed to get under the level ceiling; up
    as far as the level stays under `room` x the ceiling (more level is a little less of the converter's own noise)."""
    if level <= 0.5: return step
    C = level_max()
    if level > C: k = -int(np.ceil(np.log(level / C) / np.log(IF_STEP) - 1e-9))
    else: k = int(np.floor(np.log(room * C / level) / np.log(IF_STEP) + 1e-9)); k = max(k, 0)
    return int(min(IFM_MAX, max(IFM_MIN, step + k)))


class TuneRig:
    """The dongle while tuning: one capture process, moved from channel to channel and setting to setting while it
    streams (opening the dongle afresh costs about 7 s). A kind of change the dongle refuses while streaming (even after
    the capture process has retried it) is done by opening it again from then on; an IF gain change that does not show
    in the level counts as refused."""
    SETTLE = 0.3                                         # s of samples left out after a change (the tuner settles)
    NAMES = dict(freq="channel", sideband="tuner oscillator side", ifm="IF gain step")

    def __init__(self, path):
        self.w = None; self.path = path; self.sb_ok = True; self.opened = False
        self.inplace = dict(freq=True, sideband=True, ifm=True); self.said = set(); self.lvl = {}; self.n_open = 0; self.n_inplace = 0

    def _open(self, rf, gain, sideband, ifm):
        self.close()
        self.w = Worker(rf, gain=gain, sideband=sideband, ifm=ifm, quiet=self.opened); self.opened = True; self.n_open += 1
        bad = {k: v for k, v in (self.w.rc or {}).items() if v != 0}
        if sideband and "sideband" in bad:
            self.sb_ok = False; raise SidebandUnavailable(str(bad["sideband"]))
        if bad: log(f"tuning: RF {rf}: a dongle setting was not accepted at open: {bad}")

    def capture(self, rf, seconds, gain, sideband, ifm, fresh=False):
        """`seconds` of samples from channel rf with these settings -> (raw, True if the dongle was opened for it)."""
        if sideband and not self.sb_ok: raise SidebandUnavailable("refused before")
        rf, sideband, ifm, gain = int(rf), int(sideband), int(ifm), float(gain); w = self.w
        if w is not None and w.alive and not fresh and w.gain == gain:
            need = [k for k, cur, want in (("freq", w.rf, rf), ("sideband", w.sideband, sideband), ("ifm", w.ifm, ifm)) if int(cur) != want]
            if all(self.inplace[k] for k in need):
                old_ifm = w.ifm
                ev = w.retune(rf if ("freq" in need or "sideband" in need) else None, sideband if "sideband" in need else None,
                              ifm if "ifm" in need else None)
                rc = (ev or {}).get("rc") or {}
                bad = list(need) if (ev is None or rc.get("err")) else [k for k in need if rc.get(k, 0) != 0]
                if ev is not None and not bad:
                    for k in need:
                        n_ = int((ev.get("tries") or {}).get(k, 1))
                        if n_ > 1 and k not in self.said:
                            self.said.add(k); log(f"tuning: the dongle took the change of the {self.NAMES[k]} at attempt {n_} (the first one is refused while it streams)")
                    w.snap(seconds, self.path, after=int(ev.get("mark", 0)) + (2 * int(self.SETTLE * FS) if need else 0))
                    raw = read_cu8(self.path); lv = level_rms(raw); ok = True
                    if need == ["ifm"] and (rf, sideband, old_ifm) in self.lvl and self.lvl[(rf, sideband, old_ifm)] > 0.5:
                        want = (ifm - old_ifm) * np.log(IF_STEP); got = np.log(max(lv, 1e-3) / self.lvl[(rf, sideband, old_ifm)])
                        ok = got / want >= 0.4 or lv > 60          # (a level near the converter's limit cannot rise further)
                        if not ok:
                            self.inplace["ifm"] = False
                            log(f"tuning: an IF gain change while the dongle streams was accepted but did not change the level "
                                f"({self.lvl[(rf, sideband, old_ifm)]:.1f} -> {lv:.1f}); the dongle is opened again for those")
                    if ok:
                        self.lvl[(rf, sideband, ifm)] = lv; self.n_inplace += 1
                        return raw, False
                else:
                    for k in bad:
                        if self.inplace[k]:
                            self.inplace[k] = False
                            log(f"tuning: the dongle refuses a change of the {self.NAMES[k]} while it streams ({rc.get(k, rc.get('err', 'no answer'))}); it is opened again for those")
        self._open(rf, gain, sideband, ifm)
        self.w.snap(seconds, self.path)
        raw = read_cu8(self.path); self.lvl[(rf, sideband, ifm)] = level_rms(raw)
        return raw, True

    def close(self):
        if self.w is not None:
            try: self.w.close()
            except Exception: pass
            self.w = None


def measure(rig, rf, sideband, ifm, seconds, P=None, fresh=False, keep_raw=False):
    gain = float(SET["gain"])
    raw, was_fresh = rig.capture(rf, seconds, gain, sideband, ifm, fresh=fresh)
    m = lock_capture(raw, seconds, P)
    m.update(gain=gain, sideband=int(sideband), ifm=int(ifm), level=level_rms(raw), fresh=was_fresh, seconds=seconds)
    if keep_raw: m["raw"] = raw
    return m


def speed_test(jobs, track, want=520):
    """Decoder speed in fields/s with the card kept busy the way live TV keeps it: the same fields several times over
    (a check of 96 fields is over before the card is loaded and reads far too slow)."""
    k = max(2, -(-want // max(len(jobs), 1)))
    js = [dict(j, index=int(j["index"]) + c * 100000) for c in range(k) for j in jobs]
    nb = max(32, int(SET["batch"]) // 2); parts = [js[i:i + nb] for i in range(0, len(js), nb)]
    stamps = []; t = time.time()
    for _, r in ENGINE.decode_pipe(iter(parts), int(track), LIVE_DEADLINE_S, LIVE_TTHR): stamps.append((time.time(), len(r)))
    if len(stamps) >= 3 and stamps[-1][0] - stamps[0][0] >= 0.3:
        return sum(c for _, c in stamps[1:]) / (stamps[-1][0] - stamps[0][0])
    return len(js) / max(time.time() - t, 1e-3)


def decode_check(rf, jobs, T, step, nfields, track=None):
    """Decode a few fields the way live TV does: packets OK (%), programs and names, decoder speed (fields/s)."""
    F = ENGINE.mod(); jobs = jobs[:nfields]; track = int(track or SET["track_live"])
    with LOCK: T.update(step=step + f" (decoding {len(jobs)} fields)")
    nb = max(1, len(jobs) // 3); parts = [jobs[i:i + nb] for i in range(0, len(jobs), nb)]
    res = []; stamps = []; t = time.time()                 # overlapped batches, as in live TV
    for _, r in ENGINE.decode_pipe(iter(parts), track, LIVE_DEADLINE_S, LIVE_TTHR):
        res += r; stamps.append((time.time(), len(r)))
    dt = time.time() - t
    if len(stamps) >= 3 and stamps[-1][0] - stamps[0][0] >= 0.5:    # steady state: from the first finished batch to the last
        dt = (stamps[-1][0] - stamps[0][0]) * len(jobs) / max(sum(c for _, c in stamps[1:]), 1)
    # (the batches of so few fields finish together on a fast card: then the whole time counts, start-up included)
    rs = F.RS3(); tsb = bytearray()
    for r in res: tsb += rs.push_res(r)
    tsp = os.path.join(DATA, f"tune_rf{rf}.ts"); open(tsp, "wb").write(tsb)
    try: progs = note_programs(rf, tsp)
    finally:
        try: os.remove(tsp)
        except OSError: pass
    return 100 * rs.ok / max(rs.ok + rs.bad, 1), progs, len(jobs) / max(dt, 1e-3)


def _setting(m):
    return ("oscillator below" if m["sideband"] else "oscillator above") + f", IF step {m['ifm'] - 10000}"


def why_not(best, tries, leaks, psnr, ok, above):
    """Plain reason a channel with a signal cannot be watched here (None when it can)."""
    snr = best["snr"]
    if snr is not None and snr >= 19 and ok is not None and ok >= 50: return None
    sec = leaks.get("second")
    if sec and sec[1] > -20 and (snr is None or snr < 15):
        return f"two stations on this channel (a second pilot {abs(sec[0]):.0f} kHz away, {-sec[1]:.0f} dB weaker): they cannot be told apart"
    if snr is None or snr < 3:
        if psnr < 25 and (above or 0) >= 12:
            return "a strong signal without the ATSC 1.0 pilot, and nothing to lock onto: not an ATSC 1.0 station, which this app cannot show"
        if psnr >= 30: return "a strong pilot, but nothing to lock onto: most likely a second, far-away station on the same channel"
        return "nothing to lock onto (too weak, or not ATSC 1.0)"
    s_0 = [t["snr"] for t in tries if t["sideband"] == 0 and t["snr"] is not None]
    s_1 = [t["snr"] for t in tries if t["sideband"] == 1 and t["snr"] is not None]
    hint = ""
    if s_0 and s_1 and max(s_1) >= max(s_0) + 3: hint = "; the next channel up leaks in (better with the tuner oscillator below, still not enough)"
    elif s_0 and s_1 and max(s_0) >= max(s_1) + 3: hint = "; with the tuner oscillator below, the next channel down leaks in"
    elif leaks.get("up", -99) > -25: hint = "; the next channel up is visible in it"
    elif leaks.get("down", -99) > -25: hint = "; the next channel down is visible in it"
    if snr < 19: return f"an ATSC 1.0 station, but its signal is too disturbed here ({snr:.0f} dB, about 25 dB needed){hint}"
    if ok is None: return f"no complete fields to decode ({snr:.0f} dB){hint}"
    return f"close, but too many errors ({ok:.0f}% of packets OK at {snr:.1f} dB, about 25 dB needed){hint}"


MIN_ABOVE = 8.0
LOOK_S, FINAL_S = 1.25, 2.5                         # s of signal per look (about 50 fields) / for the decode check


def tune_channel(rig, rf, psnr, above, dev, T, step):
    """One channel with a signal. A short look at the usual setting; if there is something to work with: the IF gain
    step that puts the converter level where it decodes best, and the tuner oscillator on the other side of the channel
    (the image the mixer lets through then comes from the other neighbour). The best setting is then checked the way
    live TV will use it: the dongle opened with it, 2.5 s decoded."""
    I0 = int(SET["ifm"]); tries = []

    def look(sb, ifm, P=None, secs=LOOK_S, fresh=False, keep=False):
        m = measure(rig, rf, sb, ifm, secs, P=P, fresh=fresh, keep_raw=keep); tries.append(m); return m
    val = lambda m: -99.0 if m["snr"] is None else m["snr"]
    m1 = None
    best = look(0, I0, keep=True); leaks = leak_report(best.pop("raw")); P = best["P"] if val(best) >= 5 else None
    sec = leaks.get("second"); two = bool(sec and sec[1] > -20) and val(best) < 15
    if val(best) >= 10 and not two:
        C = level_max()
        # The IF gain step that brings the level up to, not over, the ceiling. A step is tried when the level it should
        # give is within 15 % of the ceiling and judged by the level measured there (the prediction alone can hold a
        # channel too low: a few dB of signal lost, and with it most of the packets).
        st1 = best_ifm_step(best["level"], I0 - 10000, room=1.15)
        for _ in range(3):
            if st1 == best["ifm"] - 10000: break
            mi = look(0, 10000 + st1, P=P)
            over_now, over_new = best["level"] > C, mi["level"] > C
            if over_new and not over_now:                    # one step too many (levels move between looks): one less
                st1 -= 1; continue
            if not over_now and val(mi) < val(best) - 0.3: break
            best = mi
            st1 = best_ifm_step(mi["level"], st1, room=1.15)
        if rig.sb_ok and 15.0 <= val(best) < 27.5:
            try:
                m1 = look(1, best["ifm"], P=P)
                if val(m1) >= val(best) + 0.7:               # looks better: look at the usual side once more (signals move)
                    m0 = look(0, best["ifm"], P=P)
                    if val(m1) >= val(m0) + 0.5: best = m1
            except SidebandUnavailable as ex:
                log(f"tuning: this driver cannot put the tuner oscillator below the channel ({ex}); measuring without that")
    ok = progs = speed = None; final = best
    if val(best) >= 19:
        nf = 96 if dev.kind == "gpu" else 6
        if not best["fresh"]: final = look(best["sideband"], best["ifm"], P=best["P"] or P, secs=FINAL_S, fresh=True)
        if final["jobs"] and val(final) >= 15: ok, progs, speed = decode_check(rf, final["jobs"], T, step, nf)
        if final["sideband"] == 1 and (ok is None or ok < 97):       # did not hold up when opened that way: the usual side
            f0 = look(0, best["ifm"], P=P, secs=FINAL_S, fresh=True)
            if f0["jobs"] and val(f0) >= 15:
                ok0, progs0, speed0 = decode_check(rf, f0["jobs"], T, step, nf)
                if ok is None or ok0 > ok: final, ok, progs, speed = f0, ok0, progs0, speed0
    if (ok is not None and ok < 97 and final["sideband"] == 0 and m1 is not None and val(m1) >= val(final) - 0.5 and val(final) >= 19):
        # Errors with the oscillator above, and the look below was as good or better: the decode check decides.
        try:
            f1 = look(1, final["ifm"], P=P, secs=FINAL_S, fresh=True)
            if f1["jobs"] and val(f1) >= 15:
                ok1, progs1, speed1 = decode_check(rf, f1["jobs"], T, step, 96 if dev.kind == "gpu" else 6)
                if ok1 > ok: final, ok, progs, speed = f1, ok1, progs1, speed1
        except SidebandUnavailable:
            pass
    if ok is not None and ok < 97 and final["level"] > 0.8 * level_max() and final["ifm"] - 10000 > IFM_MIN and val(final) >= 24:
        # A good signal figure, a level near the ceiling and still errors: the same with one IF gain step less.
        f1 = look(final["sideband"], final["ifm"] - 1, P=P, secs=FINAL_S, fresh=True)
        if f1["jobs"] and val(f1) >= 15:
            ok1, progs1, speed1 = decode_check(rf, f1["jobs"], T, step, 96 if dev.kind == "gpu" else 6)
            if ok1 > ok: final, ok, progs, speed = f1, ok1, progs1, speed1
    snr = final["snr"]; trk = None; trk_note = ""
    if dev.kind == "gpu" and ok is not None and ok < 97 and val(final) >= 20 and int(SET["track_live"]) < 128:
        # Close to a picture: the same fields with twice the search paths (half the decoder speed).
        ok2, progs2, _ = decode_check(rf, final["jobs"], T, step, 96, track=128)
        trk_note = f"; with 128 search paths {ok2:.0f}% of packets OK"
        if ok2 >= 97 and ok2 >= ok + 2:
            sp2 = speed_test(final["jobs"], 128); x2 = sp2 / 41.32
            if x2 >= 1.15: trk = 128; ok, progs, speed = ok2, progs2, None; trk_note += f" at {x2:.1f}x real time: used for this channel"
            else: trk_note += f", but only {x2:.1f}x real time on this card (1.15x needed for live)"
    with LOCK:
        ch = SET["channels"].setdefault(str(rf), {"rf": rf})
        ch.update(sync_db=None if snr is None else round(snr, 1), gain=final["gain"], sideband=final["sideband"], ifm=final["ifm"])
        ch.pop("fail", None); ch.pop("track", None); st = final["st"]
        if trk: ch["track"] = trk
        if st is not None and snr is not None and snr >= 10:
            ch["prior"] = dict(P=float(st.P), h_re=np.real(st.h).tolist(), h_im=np.imag(st.h).tolist(), wh=WH())
    names = ", ".join(f'{v.get("major", "?")}.{v.get("minor", "?")} {v.get("name", "")}' for v in (progs or {}).values() if v.get("video_pid"))
    why = why_not(final, tries, leaks, psnr, ok, above)
    if why is None and not names: why = f"{ok:.0f}% of packets OK, but no TV program found in it"
    with LOCK:
        ch = SET["channels"][str(rf)]
        if ok is not None: ch["valid_pct"] = round(ok, 1); ch["usable"] = round(ok / 100, 3)
        if why: ch["fail"] = why
    save_settings()
    tried = ", ".join(f"{'no lock' if t['snr'] is None else '%.1f dB' % t['snr']} ({_setting(t)}, level {t['level']:.0f}{', as live opens it' if t['fresh'] and t['seconds'] == FINAL_S else ''})"
                      for t in tries)
    lk = "; ".join(x for x in [f"second pilot {leaks['second'][0]:+.1f} kHz at {leaks['second'][1]:+.0f} dB" if "second" in leaks else "",
                               f"next channel up visible at {leaks['up']:+.0f} dB" if "up" in leaks else "",
                               f"next channel down visible at {leaks['down']:+.0f} dB" if "down" in leaks else ""] if x)
    if why is None:
        log(f"RF {rf}: watchable - signal {snr:.1f} dB ({_setting(final)}), {ok:.1f}% of packets OK{trk_note}; programs: {names}  [looks: {tried}]")
    else:
        log(f"RF {rf}: NOT watchable here - {why}{trk_note}  [pilot {psnr:.0f} dB; looks: {tried}" + (f"; {lk}" if lk else "") + "]")
    return dict(ok=ok, snr=snr, watch=why is None, jobs=final["jobs"] if (why is None and not trk) else None)


def tune(mode, rf_list=None):
    """mode 'full': scan every channel; 'quick': only rf_list. Saves the channel list, each channel's prior (samples per
    field, channel response) and best tuner setting, channel names, and the decoder speed (decides near-live vs record)."""
    T = STATE["tune"]; rig = None; t_begin = time.time()
    with LOCK:
        if T.get("running"): return
        T.update(running=True, progress=0, step="hardware check", found=[])
    stop_live()
    with LOCK: STATE["mode"] = "tuning"
    try:
        H = hw.check(DATA); SET["hardware"] = H; save_settings()
        with LOCK: T.update(step="preparing the decoder (first time: compiling GPU code, about a minute)", progress=2)
        ENGINE.reset(); dev = ENGINE.device(); H["decoder"] = dict(kind=dev.kind, name=dev.name)
        log("hardware:", H.get("gpu", {}).get("name", "no GPU"), "- decoder:", dev.kind, dev.name)
        try: ENGINE.mod().warmup()
        except Exception: pass
        chans = [int(r) for r in rf_list] if mode == "quick" else list(SCAN_CHANNELS)
        with LOCK:                                         # a clean slate (the IF gain step is measured again too)
            for rf in chans:                               # (kept: the delay live TV needed on the channel)
                keep_ = {k_: v_ for k_, v_ in (SET["channels"].get(str(rf)) or {}).items() if k_ == "delay_s"}
                SET["channels"][str(rf)] = dict({"rf": rf}, **keep_)
            if mode != "quick":
                for k in [k for k in SET["channels"] if int(k) not in chans]: del SET["channels"][k]
        tmp = os.path.join(DATA, "tune.cu8"); rig = TuneRig(tmp); G0 = float(SET["gain"]); I0 = int(SET["ifm"])
        # 1. which channels carry a signal: the ATSC 1.0 pilot and the level, a quarter of a second each
        scan = {}
        for i, rf in enumerate(chans):
            with LOCK: T.update(step=f"looking for a TV signal on RF {rf}", progress=5 + int(15 * i / len(chans)))
            try:
                raw, _ = rig.capture(rf, 0.25, G0, 0, I0); scan[rf] = (pilot_snr(raw)[0], level_db(raw))
            except Exception as ex:
                log(f"RF {rf}: {ex}"); continue
            with LOCK: SET["channels"][str(rf)].update(pilot_db=round(scan[rf][0], 1), level_db=round(scan[rf][1], 1))
        t_scan = time.time() - t_begin
        floor = {}                                         # the receiver's own noise per band: the quietest channels
        for band in ((2, 6), (7, 13), (14, 36)):
            lv = sorted(scan[r][1] for r in scan if band[0] <= r <= band[1])
            if len(lv) >= 6: floor[band] = lv[len(lv) // 5]      # (needs some empty channels to be the noise)
        above = lambda rf: next((scan[rf][1] - fl for b, fl in floor.items() if b[0] <= rf <= b[1]), None)
        log("signals found (pilot, level above the receiver's noise): " + ", ".join(
            f"RF {rf} {scan[rf][0]:.0f} dB" + (f"/+{above(rf):.0f}" if (above(rf) or 0) >= 3 else "") for rf in sorted(scan) if scan[rf][0] >= 12 or (above(rf) or 0) >= 6))
        # A picture needs about 25 dB of signal over everything else. Measured during development (22 channels): the
        # best signal quality a channel reached, IF gain raised, was at most 8 dB over its level above the receiver's
        # noise in this scan. Channels under +8 dB cannot get near a picture and are not measured further.
        cand = []
        for rf in sorted(scan):
            ps, ab = scan[rf][0], above(rf)
            if mode == "quick" or (ab is None and ps >= 12) or (ab is not None and ab >= MIN_ABOVE): cand.append((ps, rf))
            elif ab is not None and (ps >= 12 or ab >= 6):
                with LOCK: SET["channels"][str(rf)]["fail"] = f"too weak here (only {max(ab, 0):.0f} dB above the receiver's noise; a picture needs about 25)"
        weak = sorted(int(k) for k, c in SET["channels"].items() if c.get("fail"))
        if weak: log(f"too weak here to measure further (under {MIN_ABOVE:.0f} dB above the receiver's noise): RF {', '.join(map(str, weak))}")
        cand.sort(key=lambda c: -(above(c[1]) if above(c[1]) is not None else c[0]))
        with LOCK: T.update(found=[rf for _, rf in cand])
        if not cand:
            raise RuntimeError("no ATSC 1.0 signal found (is the antenna connected?)")
        # 2. every channel with enough signal: best tuner setting, then checked as live TV will open it
        spd = None; watch = []
        for i, (psnr, rf) in enumerate(cand):
            step = f"measuring RF {rf} ({i + 1} of {len(cand)}: signal, best tuner setting, names)"
            with LOCK: T.update(step=step, progress=20 + int(78 * i / len(cand)))
            try:
                r = tune_channel(rig, rf, psnr, above(rf), dev, T, step)
                if r.get("watch"): watch.append((r["ok"] or 0, r["snr"] or 0, rf))
                if spd is None and r.get("jobs") and dev.kind == "gpu":
                    with LOCK: T.update(step=step + " (measuring the decoder's speed)")
                    spd = speed_test(r["jobs"], SET["track_live"])
            except Exception as ex:
                log(f"RF {rf}: {ex}"); traceback.print_exc()
                with LOCK: SET["channels"].setdefault(str(rf), {"rf": rf})["fail"] = f"could not be measured ({type(ex).__name__})"
            save_settings()
        n_open, n_in = rig.n_open, rig.n_inplace; rig.close(); rig = None
        if spd:
            H["speed_fields_s"] = round(spd, 1); H["realtime_x"] = round(spd / 41.32, 2)
            H["verdict_after_tune"] = hw.verdict_from_speed(H, spd / 41.32)
            log(f"decoder speed with the card loaded: {spd:.0f} fields/s = {spd / 41.32:.1f}x real time -> {H['verdict_after_tune']}")
        else:
            H.pop("verdict_after_tune", None)              # (not measured: the hardware check's verdict stands)
        SET["tuned"] = True; SET["tune_version"] = TUNE_VERSION
        if watch: SET["last_rf"] = max(watch)[2]
        save_settings()
        nw = sorted(int(k) for k, c in SET["channels"].items() if c.get("fail"))
        log(f"tuning done in {time.time() - t_begin:.0f} s (scan {t_scan:.0f} s; the dongle was opened {n_open} times, {n_in} captures without opening it): "
            f"{len(watch)} channels watchable (RF {', '.join(str(w[2]) for w in sorted(watch, key=lambda w: w[2])) or 'none'})"
            + (f"; found but not watchable here: RF {', '.join(map(str, nw))}" if nw else ""))
        with LOCK: T.update(step="done", progress=100)
    except Exception as ex:
        log("tuning failed:", ex); traceback.print_exc()
        with LOCK: T.update(step=f"failed: {ex}")
    finally:
        if rig is not None: rig.close()
        with LOCK:
            T["running"] = False
            if STATE["mode"] == "tuning": STATE["mode"] = "idle"
        try: os.remove(os.path.join(DATA, "tune.cu8"))
        except OSError: pass


# ----------------------------------------------------------------------------------------------- recording
REC = dict(worker=None, own=False, path=None, t0=0, until=0)


def rec_start(rf, seconds):
    if STATE["recording"]: return "already recording"
    name = time.strftime("rec_%Y%m%d_%H%M%S") + f"_rf{rf}"; path = os.path.join(RECS, name + ".cu8")
    lv = LIVE_OBJ[0]
    if lv and lv.worker and lv.rf == rf and STATE["live"].get("running"):
        w, own = lv.worker, False                      # record what is being watched (same dongle stream)
    else:
        stop_live(); w, own = Worker(rf), True; time.sleep(1.2)
    w.cmd(cmd="rec_start", path=path); w.wait_event("rec_started", 10)
    json.dump(dict(rf=rf, fs=FS, gain=SET["gain"], fir=SET["fir"], tuner_bw=SET["tuner_bw"], ifm=SET["ifm"], started=time.time()),
              open(path[:-4] + ".json", "w"))
    REC.update(worker=w, own=own, path=path, t0=time.time(), until=time.time() + seconds if seconds else 0)
    with LOCK: STATE["recording"] = dict(name=name, rf=rf, t0=REC["t0"], seconds=seconds)
    log(f"recording RF {rf} to {name}.cu8" + (f" for {seconds:.0f} s" if seconds else ""))
    threading.Thread(target=_rec_watch, daemon=True).start()
    return "ok"


def _rec_watch():
    while STATE["recording"]:
        if REC["until"] and time.time() >= REC["until"]: rec_stop(); break
        if REC["worker"] and not REC["worker"].alive: rec_stop(); break
        time.sleep(0.2)


def rec_stop():
    w = REC["worker"]
    if not w: return "not recording"
    try:
        w.cmd(cmd="rec_stop"); ev = w.wait_event("rec_stopped", 10)
    except Exception:
        ev = None
    if REC["own"]: w.close()
    with LOCK: STATE["recording"] = None
    REC.update(worker=None)
    log(f"recording stopped ({(ev or {}).get('seconds', 0):.1f} s)")
    return "ok"


def _size(p):
    try:
        return os.path.getsize(p)
    except OSError:
        return 0


def recordings():
    out = []
    try:
        files = sorted(os.listdir(RECS), reverse=True)
    except OSError:
        return out
    for f in files:
        if not f.endswith(".cu8"): continue
        b = f[:-4]; p = os.path.join(RECS, f); sz = _size(p)
        if not sz and not os.path.exists(p): continue                  # deleted meanwhile
        meta = {}
        try: meta = json.load(open(os.path.join(RECS, b + ".json")))
        except Exception: pass
        vids = sorted(x for x in files if x.startswith(b + "_p") and x.endswith(".mp4"))
        ts = b + ".ts" if (b + ".ts") in files else None
        out.append(dict(name=b, rf=meta.get("rf"), seconds=round(sz / 2 / FS, 1), mb=round(sz / 2 ** 20), ts=("/recordings/" + ts) if ts else None,
                        videos=[dict(url="/recordings/" + v, label=v[len(b) + 1:-4],
                                     cc=("/recordings/" + v[:-4] + ".vtt") if _size_or0(os.path.join(RECS, v[:-4] + ".vtt")) > 30 else None) for v in vids],
                        job=STATE["jobs"].get(b)))
    return out


def decode_recording(name, quality=None):
    """Whole recording through the same front end and decoder (bigger beam), one TS, then one MP4 per program."""
    F = ENGINE.mod(); path = os.path.join(RECS, name + ".cu8"); meta = {}
    try: meta = json.load(open(os.path.join(RECS, name + ".json")))
    except Exception: pass
    rf = meta.get("rf"); prior = prior_for(rf) if rf else None
    job = dict(progress=0, step="starting", t0=time.time()); STATE["jobs"][name] = job
    try:
        b = np.memmap(path, np.uint8, "r"); n = len(b) // 2
        secs0 = min(2.0, n / FS); raw0 = np.asarray(b[:2 * int(secs0 * FS)])
        job.update(step="locking on" + (" (the GPU is busy with live TV: decoding starts when live TV is stopped)" if STATE["live"].get("running") else ""))
        st = F.open_stream(raw0, secs0, prior); p = len(raw0); blk = 2 * int(0.5 * FS)
        total = max(1, int(n / st.P) - 1); done = 0; pending = []
        rs = F.RS3(); ts = os.path.join(RECS, name + ".ts"); fo = open(ts, "wb")
        track = int(SET["track_rec"])

        def batches():                                   # front end feeds the decoder pool in batches of 32 fields
            nonlocal p
            pend = []
            while True:
                if p < len(b):
                    st.feed(np.asarray(b[p:p + blk])); p += blk
                else:
                    st.end()
                st.track(); pend += st.jobs()
                while len(pend) >= 32 or (st.ended and pend):
                    yield pend[:32]; pend = pend[32:]
                if st.ended: return

        job.update(step=f"decoding about {total} fields")
        for jobs, res in ENGINE.decode_pipe(batches(), track):
            for r in res:
                fo.write(rs.push_res(r))
            done += len(jobs); el = time.time() - job["t0"]
            job.update(step=f"decoded {done} of about {total} fields", progress=int(95 * done / total), eta_s=round(el / done * max(total - done, 0)))
        fo.close()
        ok_pct = 100 * rs.ok / max(rs.ok + rs.bad, 1)
        log(f"{name}: {done} fields, {rs.ok} packets OK, {rs.bad} lost ({ok_pct:.2f}%)")
        job.update(step="making videos", progress=96)
        progs = ts_tools.scan(ts, SET["channels"].get(str(rf), {}).get("programs") if rf else None)
        ff = ts_tools.find_ffmpeg(); made = 0; ncc = 0
        for pn, v in progs.items():
            if not v.get("video_pid"): continue
            label = f'{v.get("major", "")}.{v.get("minor", "")}_{v.get("name", "")}'.strip("._").replace(" ", "") or "prog"
            ok, msg = ts_tools.export_mp4(ff, ts, v, os.path.join(RECS, f"{name}_p{int(pn):03d}_{label}.mp4"))
            made += ok
            if not ok: log(f"{name}: MP4 for program {pn} failed ({msg}); the .ts still plays in VLC")
            else:
                job.update(step="making videos (captions)")
                ncc += 1 if (ts_tools.captions_vtt(ff, os.path.join(RECS, f"{name}_p{int(pn):03d}_{label}.mp4")) or 0) > 0 else 0
        log(f"{name}: {made} video file(s) made by v{VERSION} at the station's own size and rate, {ncc} with closed captions (holes in the sound filled with silence)")
        job.update(step=f"done: {ok_pct:.1f}% of packets decoded, {made} videos (the .ts has every channel)", progress=100, done=True)
    except Exception as ex:
        job.update(step=f"failed: {ex}", done=True); traceback.print_exc()


def captions_for_old_recordings():
    """Videos without a caption file next to them: make the caption files for them, once."""
    try:
        ff = ts_tools.find_ffmpeg(); n = 0
        todo = [f for f in sorted(os.listdir(RECS)) if re.search(r"_p\d{3}_.*\.mp4$", f) and not f.startswith("cc_tmp_") and not os.path.exists(os.path.join(RECS, f[:-4] + ".vtt"))]
        for f in todo:
            while STATE["mode"] != "idle": time.sleep(5)                   # (not while live TV or tuning needs the processor)
            r = ts_tools.captions_vtt(ff, os.path.join(RECS, f)); n += 1 if r else 0
            if r is None:                                      # (not readable: a stub, so that it is not tried at every start)
                try: open(os.path.join(RECS, f[:-4] + ".vtt"), "w").write("WEBVTT\n")
                except OSError: pass
        if todo: log(f"recordings: closed captions read out of {len(todo)} older video file(s), {n} of them have captions")
    except Exception as ex:
        log("captions for older recordings:", ex)


# ----------------------------------------------------------------------------------------------- web server
def _size_or0(p):
    try:
        return os.path.getsize(p)
    except OSError:
        return 0


REQ = dict(m3u8=0, seg=0, miss=0)                          # requests of the page(s) for the live picture


def seg_age():
    """Seconds since the newest piece of live video was written (None: there is none)."""
    newest = 0.0
    try:
        for e_ in os.scandir(LIVE):
            if e_.name.startswith("seg_"): newest = max(newest, e_.stat().st_mtime)
    except OSError:
        pass
    return round(time.time() - newest, 1) if newest else None


def state_json():
    age = seg_age() if STATE["live"].get("running") else None
    with LOCK:
        s = dict(STATE); s["settings"] = {k: SET[k] for k in SET if k not in ("channels",)}
        s["live"] = dict(STATE["live"], seg_age=age); s["version"] = VERSION
        chans = []; nw = []
        for rf, ch in sorted(SET["channels"].items(), key=lambda kv: int(kv[0])):
            if ch.get("fail"):                             # found by the tune, but not watchable with this antenna (why)
                nw.append(dict(rf=int(rf), why=ch["fail"], sync_db=ch.get("sync_db"))); continue
            if not (ch.get("programs") or (ch.get("usable") or 0) > 0.05): continue      # (empty channels)
            progs = [dict(program=int(p), name=v.get("name"), num=(f'{v["major"]}.{v["minor"]}' if "major" in v else None),
                          video=v.get("video"), res=(f'{v["width"]}x{v["height"]}' if v.get("width") else None))
                     for p, v in sorted((ch.get("programs") or {}).items(), key=lambda kv: int(kv[0])) if v.get("video_pid") or v.get("name")]
            vp = ch.get("valid_pct")
            chans.append(dict(rf=int(rf), pilot_db=ch.get("pilot_db"), sync_db=ch.get("sync_db"), usable=ch.get("usable"),
                              valid_pct=vp, weak=vp is not None and vp < 97, programs=progs))
        s["channels"] = chans; s["not_watchable"] = nw; s["recordings"] = recordings(); s["log"] = STATE["log"][-80:]
        return json.dumps(s, default=float)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); p = unquote(u.path)
        if p in ("/", "/index.html"): return self.file(os.path.join(WEB, "index.html"))
        if p == "/api/state": return self.send(200, state_json())
        if p == "/live/stream.ts": return self.stream_ts()
        if p.count("/") == 1 and p.endswith((".js", ".txt")):      # the page's own files (the player library)
            f = os.path.join(WEB, p[1:])
            if os.path.isfile(f) and not os.environ.get("ATSC_NO_HLSJS"): return self.file(f)
        for pre, d in (("/live/", LIVE), ("/recordings/", RECS)):
            if p.startswith(pre):
                f = os.path.normpath(os.path.join(d, p[len(pre):]))
                if pre == "/live/": REQ["m3u8" if p.endswith(".m3u8") else "seg"] += 1
                if f.startswith(d) and os.path.isfile(f): return self.file(f)
                if pre == "/live/": REQ["miss"] += 1
        self.send(404, "{}")

    def stream_ts(self):
        """The live transport stream as it is decoded (open http://127.0.0.1:8765/live/stream.ts in VLC)."""
        path = os.path.join(LIVE, "live.ts")
        self.send_response(200); self.send_header("Content-Type", "video/mp2t"); self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            pos = max(0, _size_or0(path) - 188 * 2000); pos -= pos % 188; idle = 0
            while STATE["live"].get("running") and idle < 300:
                sz = _size_or0(path)
                if sz < pos: pos = 0
                if sz > pos:
                    with open(path, "rb") as f:
                        f.seek(pos); d = f.read(sz - pos)
                    d = d[:len(d) - len(d) % 188]; self.wfile.write(d); self.wfile.flush(); pos += len(d); idle = 0
                else:
                    idle += 1; time.sleep(0.1)
        except Exception:
            pass

    def file(self, f):
        ct = {".html": "text/html; charset=utf-8", ".mp4": "video/mp4", ".jpg": "image/jpeg", ".ts": "video/mp2t", ".vtt": "text/vtt; charset=utf-8",
              ".js": "text/javascript", ".m3u8": "application/vnd.apple.mpegurl"}.get(os.path.splitext(f)[1], "application/octet-stream")
        rng = self.headers.get("Range"); whole = None
        for _try in range(60):                             # Windows: ffmpeg replaces the live playlist and segments while we serve them
            try:
                with open(f, "rb") as fh: whole = fh.read()
                break
            except PermissionError: time.sleep(0.01)
            except OSError: break
        if whole is None:                                  # still locked or gone: the player asks again
            self.send_response(503); self.send_header("Retry-After", "1"); self.send_header("Content-Length", "0"); self.end_headers(); return
        if f.endswith("index.html"): whole = whole.replace(b"__APP_VERSION__", VERSION.encode())
        size = len(whole)
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-"); a = int(a or 0); b = int(b) if b else size - 1
            data = whole[a:b + 1]
            self.send_response(206); self.send_header("Content-Type", ct); self.send_header("Accept-Ranges", "bytes"); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Range", f"bytes {a}-{a + len(data) - 1}/{size}"); self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data); return
        data = whole
        self.send_response(200); self.send_header("Content-Type", ct); self.send_header("Accept-Ranges", "bytes"); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            q = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            q = {}
        p = urlparse(self.path).path; r = "ok"
        try:
            if p == "/api/tune":
                if STATE["tune"]["running"]: r = "error: tuning is already running"
                else:
                    rfs = [int(x) for x in q.get("rf", [])] if q.get("mode") == "quick" else None
                    threading.Thread(target=tune, args=(q.get("mode", "full"), rfs), daemon=True).start()
            elif p == "/api/hwcheck":
                SET["hardware"] = hw.check(DATA); save_settings()
            elif p == "/api/live/start" and STATE["tune"]["running"]:
                r = "error: tuning is running (it needs the dongle) - wait until it is done"
            elif p == "/api/live/start":
                cur = LIVE_OBJ[0]
                if cur and STATE["live"].get("running") and cur.rf == int(q["rf"]) and not q.get("replay") and not cur.replay:
                    cur.switch_program(q.get("program"))           # same RF channel: just switch program, keep streaming
                else:
                    stop_live(); lv = Live(int(q["rf"]), q.get("program"), q.get("replay")); LIVE_OBJ[0] = lv; lv.start()
            elif p == "/api/live/stop":
                stop_live()
            elif p == "/api/live/refresh":                         # the page has had no picture for a while
                if LIVE_OBJ[0] and STATE["live"].get("running"): LIVE_OBJ[0].ff_kick = True
            elif p == "/api/pagestate":
                if LIVE_OBJ[0] and STATE["live"].get("running"): LIVE_OBJ[0].page_report(bool(q.get("playing")))
            elif p == "/api/clientlog":
                log("page:", str(q.get("msg", ""))[:300])
            elif p == "/api/record/start":
                r = rec_start(int(q["rf"]), float(q.get("seconds") or 0))
            elif p == "/api/record/stop":
                r = rec_stop()
            elif p == "/api/recording/decode":
                job = STATE["jobs"].get(q["name"])
                if job is None or job.get("done"):
                    threading.Thread(target=decode_recording, args=(q["name"],), daemon=True).start()
            elif p == "/api/recording/delete":
                for f in os.listdir(RECS):
                    if f.startswith(q["name"]): os.remove(os.path.join(RECS, f))
            elif p == "/api/settings":
                pic0 = SET.get("picture")
                fs0 = fir_scale()
                for k in ("track_live", "track_rec", "batch", "decoder", "gain", "picture", "fir_scale", "level_ceiling"):
                    if k in q and q[k] not in ("", None):
                        try: SET[k] = type(DEFAULTS[k])(q[k])
                        except (TypeError, ValueError): pass
                SET["fir_scale"] = fir_scale()
                if abs(SET["fir_scale"] - fs0) > 0.01: SET["level_ceiling_fir"] = None        # (the ceiling follows the digital gain)
                SET["level_ceiling"] = level_max()
                if SET.get("picture") not in ("full", "full_gpu", "full30", "light"): SET["picture"] = "full"
                if "decoder" in q and q["decoder"] != ENGINE_KIND_ASKED[0]: ENGINE_KIND_ASKED[0] = q["decoder"]; ENGINE.reset()
                lo = LIVE_OBJ[0]
                if "picture" in q:                                   # saved again: every channel gets the picture asked for again
                    PIC_STEPS.clear()
                    if lo is not None and lo.ff is not None and getattr(lo, "steps_down", 0): lo.steps_down = 0; lo.ff_fails = 0; lo.ff_redo = True
                if SET["picture"] != pic0 and lo is not None and lo.ff is not None:      # takes effect at once, on the running picture
                    lo.steps_down = 0; lo.ff_fails = 0; lo.ff_redo = True
                save_settings()
            elif p == "/api/forget_tuning":
                SET["tuned"] = False; save_settings()
            else:
                return self.send(404, "{}")
        except Exception as ex:
            traceback.print_exc(); r = f"error: {ex}"
        self.send(200, json.dumps({"result": r}))


VERSION = "1.0"


def main():
    port = PORT
    for _ in range(10):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), H); break
        except OSError:
            port += 1
    url = f"http://127.0.0.1:{port}/"
    log(f"ATSC 1.0 TV RTL-SDR v{VERSION} is running at {url}  (close this window to quit)")
    try:
        import platform
        log(f"processor: {platform.processor() or '?'}, {os.cpu_count()} threads")
    except Exception: pass
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url + "?v=" + VERSION)).start()
    def _warm():
        try: ENGINE.mod().warmup()
        except Exception as ex: log("warm-up:", ex)
    threading.Thread(target=_warm, daemon=True).start()
    threading.Thread(target=captions_for_old_recordings, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_live()
        if STATE["recording"]: rec_stop()


if __name__ == "__main__":
    main()
