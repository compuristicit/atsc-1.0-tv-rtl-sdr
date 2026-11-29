"""Capture worker: keeps ONE RTL-SDR open and streaming (librtlsdr async, 16 USB transfers always queued, so no
samples are dropped) into a ring buffer in memory. The app talks to it over stdin/stdout, one JSON object per line:

    {"cmd": "snap", "seconds": 1.0, "path": "x.cu8"}   -> writes the newest `seconds` of samples to x.cu8
    {"cmd": "rec_start", "path": "rec.cu8"}             -> also appends everything from now on to rec.cu8
    {"cmd": "rec_stop"}
    {"cmd": "tap_start", "dir": "d", "seg_s": 0.25}       -> also writes every sample from now on, in order, as numbered
                                                          files d/tap_000000.cu8 ... (each complete when renamed from .part)
    {"cmd": "tap_stop"}
    {"cmd": "tune", "rf": 25, "gain": 49.6, "sideband": 0}  -> another channel / setting while streaming (tuning)
    {"cmd": "quit"}                                     -> stops streaming, closes the dongle

Only volatile settings are used (sample rate, frequency, gain, the tuner's mixer side, the RTL2832U's FIR filter).
Closing the dongle and the next open re-write every register with its default; nothing is stored on the device.
With --file the worker replays a capture file in real time instead (testing, or watching an old capture)."""
import sys, os, json, time, threading, argparse, ctypes, queue
import numpy as np

FIR_DEFAULT = [-54, -36, -41, -40, -32, -14, 14, 53, 101, 156, 215, 273, 327, 372, 404, 421]
FIR_SHAPES = {"k36": [3, 47, 79, 79, 79, 28, -58, -79, -209, -172, -36, 222, 525, 857, 1131, 1269]}


def say(**kw):
    sys.stdout.write(json.dumps(kw) + "\n"); sys.stdout.flush()


def channel_center_hz(rf):
    """US broadcast RF channel -> centre frequency (the capture is tuned to the centre and folded at 3.2 MS/s)."""
    rf = int(rf)
    if 2 <= rf <= 4: return (57 + 6 * (rf - 2)) * 1e6
    if 5 <= rf <= 6: return (79 + 6 * (rf - 5)) * 1e6
    if 7 <= rf <= 13: return (177 + 6 * (rf - 7)) * 1e6
    if 14 <= rf <= 36: return (473 + 6 * (rf - 14)) * 1e6
    raise ValueError(f"RF channel {rf} is not a US TV channel (2-36)")


class Ring:
    def __init__(self, nbytes):
        self.buf = np.zeros(nbytes, np.uint8); self.n = 0; self.lock = threading.Lock(); self.t_last = 0.0
        self.rec = None; self.rec_bytes = 0
        self.tap = None; self.tap_dir = None; self.tap_seg = 0; self.tap_n = 0; self.tap_fill = 0
        # Disk writes happen on their own thread: a slow file open/close/rename (antivirus scanning each new file,
        # a busy disk) must never hold up the USB callback, or the dongle's buffers overflow and samples are lost.
        self.wq = queue.Queue(); self.wlock = threading.Lock()
        threading.Thread(target=self._writer, daemon=True).start()

    def push(self, data):
        k = len(data); N = len(self.buf)
        with self.lock:
            p = self.n % N
            if p + k <= N: self.buf[p:p + k] = data
            else: self.buf[p:] = data[:N - p]; self.buf[:k - (N - p)] = data[N - p:]
            self.n += k; self.t_last = time.time()
            if self.rec is not None or self.tap_dir is not None:
                self.wq.put((self.rec, self.tap_dir, data))

    def _writer(self):
        while True:
            rec, tap_dir, data = self.wq.get()
            with self.wlock:
                if rec is not None and not rec.closed:
                    rec.write(data.tobytes()); self.rec_bytes += len(data)
                if tap_dir is not None and self.tap_dir == tap_dir:
                    self._tap_write(data)
            self.wq.task_done()

    def flush(self):
        self.wq.join()

    def _tap_write(self, data):
        p = 0
        while p < len(data):
            if self.tap is None:
                self.tap_path = os.path.join(self.tap_dir, f"tap_{self.tap_n:06d}.cu8")
                self.tap = open(self.tap_path + ".part", "wb"); self.tap_fill = 0
            take = min(len(data) - p, self.tap_seg - self.tap_fill)
            self.tap.write(data[p:p + take].tobytes()); self.tap_fill += take; p += take
            if self.tap_fill >= self.tap_seg:
                self.tap.close(); os.replace(self.tap_path + ".part", self.tap_path); self.tap = None; self.tap_n += 1

    def tap_stop(self):
        with self.lock:
            self.tap_dir = None
        self.flush()
        with self.wlock:
            if self.tap is not None:
                self.tap.close(); self.tap = None

    def last(self, nbytes):
        with self.lock:
            nbytes = min(nbytes, self.n, len(self.buf)) // 2 * 2
            p = self.n % len(self.buf)
            if nbytes <= p: out = self.buf[p - nbytes:p].copy()
            else: out = np.concatenate([self.buf[len(self.buf) - (nbytes - p):], self.buf[:p]])
            return out, self.t_last


def fir_scaled(coeffs, scale):
    """The FIR shape with every coefficient x scale: more or less digital gain in the chip, before its samples are
    rounded to 8 bits (range test). The chip takes 8 coefficients of 8 bits and 8 of 12 bits: k36 fits up to x1.6."""
    c = [int(round(x * scale)) for x in coeffs]
    return [max(-128, min(127, x)) for x in c[:8]] + [max(-2048, min(2047, x)) for x in c[8:]]


def set_fir(sdr, coeffs):
    """Load the RTL2832U's 16 FIR coefficients (volatile): find the driver's copy by its default values, replace,
    write it to the chip with the exported rtlsdr_set_fir."""
    from rtlsdr.librtlsdr import librtlsdr
    dev = sdr.dev_p; addr = dev.value if hasattr(dev, "value") else int(ctypes.cast(dev, ctypes.c_void_p).value)
    arr = np.frombuffer(ctypes.string_at(addr, 4096), np.int32)
    hit = [i for i in range(len(arr) - 16) if np.array_equal(arr[i:i + 16], FIR_DEFAULT)]
    if len(hit) != 1:
        return False, addr, None
    ctypes.memmove(addr + 4 * hit[0], np.array(coeffs, np.int32).tobytes(), 64)
    librtlsdr.rtlsdr_set_fir.argtypes = [ctypes.c_void_p]; librtlsdr.rtlsdr_set_fir.restype = ctypes.c_int
    return librtlsdr.rtlsdr_set_fir(dev) == 0, addr, hit[0]


def open_dongle(index, tries=6):
    from rtlsdr import RtlSdr
    last = None
    for _ in range(tries):
        try:
            return RtlSdr(device_index=index)
        except Exception as ex:
            last = ex; time.sleep(1.5)
    raise last


def _winusb_handles(raw):
    """Candidates for the WinUSB handle of interface 0 inside libusb's device handle (see usb_direct). The entry for
    interface 0 is a file handle followed by the WinUSB handle (a pointer); the entry for interface 1 after it is unused
    (zeros in libusb 1.0.23, all ones in later versions); and a few words before it sits the list of claimed
    interfaces, which is 1 (only interface 0). Layout with libusb 1.0.23: ... 1 <list> <list> <dev> 0 0
    2e8 <WinUSB handle> 0 0 ..."""
    w = [int(x) for x in np.frombuffer(raw[:len(raw) // 8 * 8], np.uint64)]; out = []; INV = 0xFFFFFFFFFFFFFFFF
    for i in range(4, len(w) - 3):
        fh, wh = w[i], w[i + 1]
        if not (0 < fh < 0x100000 and fh % 4 == 0): continue                      # a file handle
        if not (0x10000 < wh < 0x7FFFFFFFFFFF and wh % 8 == 0): continue          # a pointer (the WinUSB handle)
        if w[i + 3] not in (0, INV): continue                                     # interface 1: not claimed
        if not (w[i + 2] in (0, INV) or (w[i + 2] < 0x100000 and w[i + 2] % 4 == 0)): continue
        if 1 not in [x & 0xFFFFFFFF for x in w[max(0, i - 8):i]]: continue        # claimed interfaces = just interface 0
        #   (a 4-byte field: the 4 bytes beside it are padding and can hold anything)
        out.append(wh)
    return out


def usb_direct(dev_p, on=True):
    """Windows: switch the dongle's bulk-in pipe to WinUSB's RAW_IO mode (or back).

    Why: the samples the dongle loses (188 bytes at a time) are lost at the hand-over from one USB read to the next - in
    a capture every measured gap sat about 1 kB into a new 262144-byte read. Without RAW_IO, WinUSB passes queued reads to
    the USB controller one at a time, and the dongle's buffer (about 1 kB = 0.16 ms of samples) overflows whenever that
    hand-over is late, which a busy PC makes it. With RAW_IO all queued reads go to the controller at once: no hand-over.
    This library's libusb does not offer the switch, so the WinUSB handle is taken from libusb's device handle: the
    entry for interface 0 is a file handle followed by the WinUSB handle, and the entry for interface 1 after it is
    unused (all ones). Only that exact pattern is accepted. A pipe policy only: nothing is written to the dongle.
    Returns a dict (handle, max_transfer) or None."""
    if os.name != "nt": return None
    C = ctypes
    wu = C.WinDLL("winusb", use_last_error=True)
    Get = wu.WinUsb_GetPipePolicy; Get.argtypes = [C.c_void_p, C.c_ubyte, C.c_ulong, C.POINTER(C.c_ulong), C.c_void_p]; Get.restype = C.c_int
    Set = wu.WinUsb_SetPipePolicy; Set.argtypes = [C.c_void_p, C.c_ubyte, C.c_ulong, C.c_ulong, C.c_void_p]; Set.restype = C.c_int
    devh = C.cast(dev_p, C.POINTER(C.c_void_p))[1]          # struct rtlsdr_dev { libusb_context *ctx; libusb_device_handle *devh; ...
    if not devh: return None
    raw = None
    for nbytes in (640, 384, 256):
        try: raw = C.string_at(devh, nbytes); break
        except OSError: continue
    if raw is None: return None
    for wh in _winusb_handles(raw):
        try:
            val = C.c_ubyte(0xEE); ln = C.c_ulong(1)
            if not Get(wh, 0x81, 0x07, C.byref(ln), C.byref(val)) or ln.value != 1 or val.value not in (0, 1): continue
            v = C.c_ubyte(1 if on else 0)
            if not Set(wh, 0x81, 0x07, 1, C.byref(v)): continue
            val = C.c_ubyte(0xEE); ln = C.c_ulong(1); Get(wh, 0x81, 0x07, C.byref(ln), C.byref(val))
            if val.value != (1 if on else 0): continue
            mts = C.c_ulong(0); ln = C.c_ulong(4); Get(wh, 0x81, 0x08, C.byref(ln), C.byref(mts))
            return dict(handle=wh, max_transfer=int(mts.value))
        except OSError:
            continue
    return None


def usb_diag(dev_p, lib):
    """What usb_direct looked at, for the log (when it did not find the WinUSB handle): libusb's version and the first
    words of the two structures (memory addresses and handles of this process only)."""
    C = ctypes; out = []
    try:
        class V(C.Structure): _fields_ = [("major", C.c_uint16), ("minor", C.c_uint16), ("micro", C.c_uint16), ("nano", C.c_uint16)]
        lib.libusb_get_version.restype = C.POINTER(V); v = lib.libusb_get_version().contents
        out.append(f"libusb {v.major}.{v.minor}.{v.micro}.{v.nano}")
    except Exception as ex: out.append(f"libusb version unknown ({type(ex).__name__})")
    try:
        d = np.frombuffer(C.string_at(C.cast(dev_p, C.c_void_p).value, 48), np.uint64); out.append("dev " + " ".join(f"{int(x):x}" for x in d))
        devh = int(d[1]); n = 0
        for nbytes in (640, 384, 256):
            try: raw = C.string_at(devh, nbytes); n = nbytes; break
            except OSError: continue
        if n: out.append("handle " + " ".join(f"{int(x):x}" for x in np.frombuffer(raw[:n // 8 * 8], np.uint64)))
        else: out.append("handle not readable")
    except Exception as ex: out.append(f"dump failed ({type(ex).__name__}: {ex})")
    return "; ".join(out)


CTL = {}                                                   # the open dongle, for settings changed while it streams
try: FIR_SCALE = float(os.environ.get("ATSC_FIR_SCALE") or 1.0)       # (range test; 1 = the filter as it always was)
except ValueError: FIR_SCALE = 1.0


def _try(fn, tries=4, pause=0.03):
    """A tuner setting while the dongle streams. On this dongle the first such change after a quiet spell is refused
    (-9, the driver's write that opens the path to the tuner chip fails), the same call right after it goes through
    (in testing, 29 channel changes in a row worked when a refused gain call came before each). So: up to `tries` attempts.
    Returns (result of the last attempt, attempts made); 0 = done."""
    r = None
    for k in range(tries):
        try: r = int(fn())
        except Exception as ex: r = f"{type(ex).__name__}: {ex}"[:80]
        if r == 0: return 0, k + 1
        time.sleep(pause)
    return r, tries


def set_sideband(sb, tries=1):
    """R820T mixer side: 0 = oscillator above the channel (the driver's default), 1 = below it. The tuner's image
    rejection is not perfect: some of the band on the far side of the oscillator gets through on top of the channel -
    with 0 that is mostly the next channel up, with 1 the next channel down. The driver keeps the converter's spectrum
    the right way round in both cases. Returns (the driver's result, attempts); 0 = done."""
    lib, dev = CTL.get("lib"), CTL.get("dev")
    if lib is None or not hasattr(lib, "rtlsdr_set_tuner_sideband"): return "not in this driver", 0
    lib.rtlsdr_set_tuner_sideband.argtypes = [ctypes.c_void_p, ctypes.c_int]; lib.rtlsdr_set_tuner_sideband.restype = ctypes.c_int
    r, n = _try(lambda: lib.rtlsdr_set_tuner_sideband(dev, int(sb)), tries)
    if r == 0: CTL["sideband"] = int(sb)
    return r, n


def set_ifm(value, tries=1):
    """Tuner IF gain step (10000 + step). Returns (the driver's result, attempts)."""
    lib, dev = CTL.get("lib"), CTL.get("dev")
    if lib is None or not hasattr(lib, "rtlsdr_set_tuner_if_mode"): return "not in this driver", 0
    lib.rtlsdr_set_tuner_if_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]; lib.rtlsdr_set_tuner_if_mode.restype = ctypes.c_int
    r, n = _try(lambda: lib.rtlsdr_set_tuner_if_mode(dev, int(value)), tries)
    if r == 0: CTL["ifm"] = int(value)
    return r, n


def set_reg(reg, mask, value, tries=4):
    """One R820T register, masked (volatile like every setting here: the next open of the dongle writes the defaults
    again). Used for the image-rejection trim: R8 / R9 bits 0-5. Returns (the driver's result, attempts)."""
    lib, dev = CTL.get("lib"), CTL.get("dev")
    if lib is None or not hasattr(lib, "rtlsdr_set_tuner_i2c_register"): return "not in this driver", 0
    lib.rtlsdr_set_tuner_i2c_register.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
    lib.rtlsdr_set_tuner_i2c_register.restype = ctypes.c_int
    return _try(lambda: lib.rtlsdr_set_tuner_i2c_register(dev, int(reg) & 0xFF, int(mask) & 0xFF, int(value) & 0xFF), tries)


def retune(rf=None, sideband=None, ifm=None):
    """Another channel / mixer side / IF gain step while the stream runs - tuning measures many channels and settings,
    and a fresh open of the dongle costs several seconds each time. Only what differs from the current state is
    changed. Returns (results per setting, attempts per setting); a result of 0 = done."""
    lib, dev = CTL.get("lib"), CTL.get("dev")
    if lib is None: return {"err": "dongle not open"}, {}
    rc = {}; nt = {}
    if sideband is not None and int(sideband) != CTL.get("sideband", 0):
        rc["sideband"], nt["sideband"] = set_sideband(int(sideband), 4)
    if rf is not None and (int(rf) != CTL.get("rf") or "sideband" in rc):
        lib.rtlsdr_set_center_freq.argtypes = [ctypes.c_void_p, ctypes.c_uint32]; lib.rtlsdr_set_center_freq.restype = ctypes.c_int
        rc["freq"], nt["freq"] = _try(lambda: lib.rtlsdr_set_center_freq(dev, int(channel_center_hz(rf))))
        if rc["freq"] == 0: CTL["rf"] = int(rf)
    if ifm is not None and int(ifm) != CTL.get("ifm"):
        rc["ifm"], nt["ifm"] = set_ifm(int(ifm), 4)
    return rc, nt


def stream_dongle(a, ring, stop):
    from rtlsdr.librtlsdr import librtlsdr, rtlsdr_read_async_cb_t
    sdr = open_dongle(a.device)
    fir_where = None; rc = {}
    try:
        # Same settings, same order, as the test captures that decoded:
        # the tuner's IF filter at 5 MHz is what lets the whole 6 MHz channel (pilot included) fold into 3.2 MS/s;
        # left at its default (= the sample rate) it cuts the channel edges off and nothing can be decoded.
        sdr.gain = a.gain
        lib = librtlsdr; dev = sdr.dev_p
        if a.tuner_bw and hasattr(lib, "rtlsdr_set_tuner_bandwidth"):
            lib.rtlsdr_set_tuner_bandwidth.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            rc["tuner_bw"] = int(lib.rtlsdr_set_tuner_bandwidth(dev, int(a.tuner_bw)))
        sdr.sample_rate = a.fs; sdr.center_freq = a.fc; time.sleep(0.03)
        CTL.update(lib=lib, dev=dev, sdr=sdr, sideband=0, rf=int(a.rf))   # (tuner registers, like every setting here: nothing is stored in the dongle)
        if a.sideband:                                     # the tuner's oscillator below the channel instead of above it: the
            rc["sideband"] = set_sideband(int(a.sideband), 2)[0]   # mirror image the mixer lets through then comes from the channel below
        sdr.gain = a.gain
        if a.ifm: rc["ifm"] = set_ifm(int(a.ifm), 2)[0]
        if a.fir in FIR_SHAPES:
            ok, addr, at = set_fir(sdr, fir_scaled(FIR_SHAPES[a.fir], FIR_SCALE)); fir_where = (addr, at) if ok else None
        if os.environ.get("ATSC_RTL_AGC") and hasattr(lib, "rtlsdr_set_agc_mode"):      # (range test: the chip's own digital gain control)
            lib.rtlsdr_set_agc_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]; rc["agc"] = int(lib.rtlsdr_set_agc_mode(dev, 1))
        librtlsdr.rtlsdr_reset_buffer(sdr.dev_p)
        st = {"err": None}

        got = {"n": 0}

        def cb(buf, n, ctx):
            try:
                got["n"] += 1
                ring.push(np.ctypeslib.as_array(buf, shape=(int(n),)).copy())
                if stop.is_set(): librtlsdr.rtlsdr_cancel_async(sdr.dev_p)
            except Exception as ex:      # never let an exception escape into C
                st["err"] = ex; librtlsdr.rtlsdr_cancel_async(sdr.dev_p)
        fcb = rtlsdr_read_async_cb_t(cb)
        say(event="streaming", fc=a.fc, fs=a.fs, gain=float(sdr.gain), fir=bool(fir_where), rc=rc)
        # USB reads. Direct mode (see usb_direct) removes the hand-over between reads where the samples are lost. If
        # it cannot be switched on: few, large reads, so that there are few hand-overs (4 MB = one every 0.66 s instead
        # of 24 a second). A plan the driver refuses returns at once without data: the next one is tried.
        direct = None
        if a.rawio:
            try:
                direct = usb_direct(sdr.dev_p, True)
                if direct is None and os.name == "nt": say(event="usb_note", msg="direct mode: handle not found; " + usb_diag(sdr.dev_p, librtlsdr))
            except Exception as ex: say(event="usb_note", msg=f"direct mode not available ({type(ex).__name__}: {ex})")
        plans = ([(16, 1 << 18, True)] if direct else []) + [(4, int(a.usb_buf_kb) * 1024 if a.usb_buf_kb else 1 << 22, False), (8, 1 << 20, False), (16, 1 << 18, False)]
        r = 0
        for nb, bl, dm in plans:
            if direct and not dm:                           # direct mode was refused by a read: back to normal reads
                try: usb_direct(sdr.dev_p, False)
                except Exception: pass
                direct = None
            say(event="usb", direct=bool(dm), buf_kb=bl // 1024, n=nb, max_kb=(direct or {}).get("max_transfer", 0) // 1024)
            r = librtlsdr.rtlsdr_read_async(sdr.dev_p, fcb, st, nb, bl)
            if stop.is_set() or got["n"] > 0 or st["err"]: break
        if not stop.is_set():
            say(event="error", msg=f"USB streaming stopped ({r}, {st['err']})")
    finally:
        if fir_where:                      # put the driver's copy back, then close (the next open re-writes defaults)
            ctypes.memmove(fir_where[0] + 4 * fir_where[1], np.array(FIR_DEFAULT, np.int32).tobytes(), 64)
        sdr.close()
        say(event="closed", msg="dongle closed; every register is re-written with its default on the next open")


def replay_file(a, rf):
    """The capture to replay for this channel: a.file, or with "{rf}" in its name the file for that channel (tests)."""
    if "{rf}" not in a.file: return a.file
    p = a.file.replace("{rf}", str(int(rf)))
    return p if os.path.exists(p) else None


def stream_file(a, ring, stop):
    rate = 2 * a.fs; blk = 1 << 18; t0 = time.time(); sent = 0; rng = np.random.default_rng(0)
    CTL.update(replay_rf=a.rf, replay_new=True, ifm=int(a.ifm), sideband=int(a.sideband), rf=int(a.rf)); ifm0 = int(a.ifm)
    say(event="streaming", fc=a.fc, fs=a.fs, gain=0.0, fir=False, replay=os.path.basename(a.file), rc={})
    b = None; p = 0
    while not stop.is_set():
        if CTL.get("replay_new"):                          # (tuning test: another channel)
            CTL["replay_new"] = False; fn = replay_file(a, CTL["replay_rf"]); b = np.memmap(fn, np.uint8, "r") if fn else None; p = 0
        if b is None:                                      # no capture for this channel: receiver noise only
            ring.push(np.clip(np.round(127.4 + 0.6 * rng.standard_normal(blk)), 0, 255).astype(np.uint8))   # (an empty channel reads about 0.6)
        else:
            if p + blk > len(b): p = 0                      # loop the file (the decoder sees a sample gap there)
            d = np.asarray(b[p:p + blk]); p += blk; g = 1.5 ** (int(CTL.get("ifm", 10002)) - 10002) * FIR_SCALE
            if g != 1.0: d = np.clip(np.round((d.astype(np.float32) - 127.4) * g + 127.4), 0, 255).astype(np.uint8)
            ring.push(d)
        sent += blk
        ahead = sent / rate - (time.time() - t0)
        if ahead > 0: time.sleep(ahead)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--rf", type=int, default=34)
    ap.add_argument("--fs", type=float, default=3.2e6)
    ap.add_argument("--gain", type=float, default=49.6)
    ap.add_argument("--fir", default="k36")
    ap.add_argument("--tuner-bw", type=float, default=5e6, help="R820T IF filter (Hz); 5 MHz lets the channel fold in")
    ap.add_argument("--ifm", type=int, default=10002, help="tuner IF mode: 10000 + IF gain step (2 = what decoded)")
    ap.add_argument("--sideband", type=int, default=0, help="tuner mixer side: 0 oscillator above the channel (default), 1 below")
    ap.add_argument("--ring", type=float, default=6.0, help="seconds kept in memory")
    ap.add_argument("--rawio", type=int, default=1, help="1: WinUSB direct mode for the sample pipe (see usb_direct)")
    ap.add_argument("--usb-buf-kb", type=int, default=0, help="size of one USB read without direct mode (0 = 4096)")
    ap.add_argument("--file", default=None, help="replay this .cu8 instead of the dongle")
    a = ap.parse_args(); a.fc = channel_center_hz(a.rf)
    ring = Ring(int(a.ring * a.fs) * 2); stop = threading.Event()
    th = threading.Thread(target=(stream_file if a.file else stream_dongle), args=(a, ring, stop), daemon=True)
    th.start()
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except Exception:
            continue
        c = m.get("cmd")
        if c == "snap":
            want = int(float(m["seconds"]) * a.fs) * 2; after = int(m.get("after", 0))   # (only samples from after a retune)
            t_wait = time.time() + 10 + float(m["seconds"])
            while (ring.n < want or ring.n - after < want) and time.time() < t_wait and th.is_alive(): time.sleep(0.02)
            data, t_end = ring.last(min(want, max(0, ring.n - after)))
            data.tofile(m["path"]); say(event="snap", path=m["path"], seconds=len(data) / 2 / a.fs, t_end=t_end)
        elif c == "rec_start":
            f_new = open(m["path"], "wb")                  # (opened before the lock: the USB callback waits on that lock)
            with ring.lock:
                ring.rec = f_new; ring.rec_bytes = 0
            say(event="rec_started", path=m["path"])
        elif c == "rec_stop":
            with ring.lock:
                f = ring.rec; ring.rec = None
            ring.flush()
            with ring.wlock:
                n = ring.rec_bytes
                if f: f.close()
            say(event="rec_stopped", bytes=n, seconds=n / 2 / a.fs)
        elif c == "tap_start":
            with ring.lock, ring.wlock:
                ring.tap_dir = m["dir"]; ring.tap_seg = int(float(m.get("seg_s", 0.25)) * a.fs) * 2; ring.tap_n = 0; ring.tap = None
            say(event="tap_started", dir=m["dir"])
        elif c == "tap_stop":
            ring.tap_stop(); say(event="tap_stopped")
        elif c == "ifm":                                   # tuner IF gain step while streaming: {"cmd": "ifm", "value": 10003}
            rc = None; n_ = 0
            try:
                if a.file and "ifm" in os.environ.get("ATSC_FAKE_REFUSE", "").split(","): rc = -9; n_ = 4      # (tests)
                elif a.file: CTL["ifm"] = int(m["value"]); rc = 0; n_ = 1
                elif th.is_alive(): rc, n_ = set_ifm(int(m["value"]), 4)
            except Exception as ex:
                rc = str(ex)[:100]
            say(event="ifm", value=int(m["value"]), rc=rc, tries=n_, mark=ring.n)
        elif c == "tune":                                  # {"cmd": "tune", "rf": 25, "sideband": 0, "ifm": 10003} (each optional)
            rc = {}; nt = {}
            try:
                if a.file:                                 # replay (tests): the capture for that channel
                    fail = set(os.environ.get("ATSC_FAKE_REFUSE", "").split(","))   # (tests: settings the "driver" refuses)
                    for k_, key in (("rf", "freq"), ("sideband", "sideband"), ("ifm", "ifm")):
                        if m.get(k_) is None or int(m[k_]) == CTL.get(k_): continue
                        if key in fail: rc[key] = -9; nt[key] = 4; continue
                        rc[key] = 0; nt[key] = 2 if "first" in fail else 1; CTL[k_] = int(m[k_])
                        if k_ == "rf": CTL.update(replay_rf=int(m["rf"]), replay_new=True)
                    time.sleep(0.05)
                elif th.is_alive():
                    rc, nt = retune(m.get("rf"), m.get("sideband"), m.get("ifm"))
                else:
                    rc = {"err": "not streaming"}
            except Exception as ex:
                rc["err"] = f"{type(ex).__name__}: {ex}"[:160]
            say(event="tuned", rf=CTL.get("rf"), sideband=CTL.get("sideband", 0), ifm=CTL.get("ifm"), rc=rc, tries=nt,
                ok=all(v == 0 for v in rc.values()), mark=ring.n)
        elif c == "reg":                                   # {"cmd": "reg", "reg": 8, "mask": 63, "value": 5}: a tuner register, masked
            rc = None; n_ = 0
            try:
                if a.file: rc = 0; n_ = 1
                elif th.is_alive(): rc, n_ = set_reg(m["reg"], m["mask"], m["value"])
            except Exception as ex:
                rc = str(ex)[:100]
            say(event="reg", reg=int(m["reg"]), value=int(m["value"]), rc=rc, tries=n_, mark=ring.n)
        elif c == "status":
            say(event="status", bytes=ring.n, seconds=ring.n / 2 / a.fs, alive=th.is_alive(), recording=ring.rec is not None)
        elif c == "quit":
            break
    stop.set(); th.join(timeout=5); ring.tap_stop()
    with ring.lock:
        f = ring.rec; ring.rec = None
    ring.flush()
    if f: f.close()


if __name__ == "__main__":
    main()
