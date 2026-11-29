"""Checks every part of the bundled runtime and prints what works. Run with "Check setup.bat"."""
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): _os.environ.setdefault(_v, "1")
import sys, os, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def step(name, fn):
    t = time.time()
    try:
        r = fn(); print(f"  OK    {name}: {r}  ({time.time() - t:.1f}s)")
    except Exception as ex:
        print(f"  FAIL  {name}: {ex.__class__.__name__}: {ex}"); traceback.print_exc(limit=2)
try:
    import fold3 as _f3; _ver = getattr(_f3, "VERSION", "older than 3.30")
except Exception as _ex:
    _ver = f"? ({_ex})"
print("ATSC 1.0 TV RTL-SDR decoder version", _ver)
print("ATSC 1.0 TV RTL-SDR setup check  -  python", sys.version.split()[0], "at", sys.executable)
step("numpy", lambda: __import__("numpy").__version__)
step("numba (compiles a function)", lambda: __import__("numba").njit(lambda x: x + 1)(1))
step("reedsolo", lambda: __import__("reedsolo").__version__ if hasattr(__import__("reedsolo"), "__version__") else "ok")
def gpu():
    import cupy as cp
    p = cp.cuda.runtime.getDeviceProperties(0); a = cp.arange(10 ** 6, dtype=cp.float32); s = float(a.sum())
    k = cp.RawKernel(r'extern "C" __global__ void f(float *x) { x[threadIdx.x] *= 2.f; }', "f"); x = cp.ones(32, cp.float32); k((1,), (32,), (x,))
    return f'{p["name"].decode()}, sum {s:.0f}, NVRTC kernel {float(x.sum()):.0f}'
step("CuPy + GPU + kernel compiler", gpu)
def rtl():
    from rtlsdr.librtlsdr import librtlsdr
    n = librtlsdr.rtlsdr_get_device_count()
    return f"driver library loaded ({getattr(librtlsdr, '_name', '?')}), {n} RTL-SDR device(s) found"
step("RTL-SDR library", rtl)
step("ffmpeg", lambda: __import__("ts_tools").find_ffmpeg())
step("decoder modules", lambda: (__import__("atsc_dec"), __import__("fold3")) and "ok")


def cpu_lib():
    import fold3
    d = fold3.Device3("cpu"); return f"{d.name}, library loaded"
step("CPU decoder library (fold3.dll)", cpu_lib)


def gpu_decoder():
    import fold3
    d = fold3.Device3("gpu"); agree, dt = fold3.selftest(d)
    if agree < 0.999: raise RuntimeError(f"only {100 * agree:.3f}% of the stored field matches the reference")
    agree2, dt2 = fold3.selftest(d)
    return f"{d.name}: stored field decoded, {100 * agree:.3f}% identical to the reference ({dt:.1f} s first time incl. compiling, {dt2:.2f} s again)"
step("GPU decoder self-test (one real field)", gpu_decoder)


JOBS = []


def gpu_speed():
    """Real broadcast: ~12 s of the largest recording in data/recordings, decoded the way live TV does it."""
    import fold3, glob, numpy as np
    FS = 3.2e6; root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    recs = [f for f in glob.glob(os.path.join(root, "data", "recordings", "*.cu8")) if os.path.getsize(f) >= 2 * FS * 15]
    if not recs:
        return "no recording of 15 s or more in data/recordings yet - record one channel for 20 s and run this again"
    fn = max(recs, key=os.path.getsize); b = np.memmap(fn, np.uint8, "r")
    t = time.time(); s0 = int(1.0 * FS)
    st = fold3.open_stream(np.asarray(b[2 * s0:2 * (s0 + int(2.0 * FS))]), 2.0); p = 2 * (s0 + int(2.0 * FS)); jobs = st.jobs()
    t_acq = time.time() - t; t = time.time(); secs = 0.0
    while len(jobs) < 700 and p + 2 * int(0.25 * FS) <= len(b):
        st.feed(np.asarray(b[p:p + 2 * int(0.25 * FS)])); p += 2 * int(0.25 * FS); st.track(); jobs += st.jobs(); secs += 0.25
    t_fe = time.time() - t; JOBS[:] = jobs
    print(f"\n        {os.path.basename(fn)}: {len(jobs)} fields; CPU front end: first lock {t_acq:.1f} s, then "
          f"{secs / max(t_fe, 1e-6):.1f}x real time", flush=True)
    d = fold3.Device3("gpu"); d.decode(jobs[:1]); out = []
    for track in (64,):
        d.track = track; d.set_tthr(48.0, 96.0); rs = fold3.RS3(); ts = []; nf = []
        parts = [jobs[i:i + 32] for i in range(0, len(jobs), 32)]
        t0 = time.time()
        for js, res in d.decode_pipe(iter(parts), deadline=10.0):
            ts.append(time.time()); nf.append(len(res))
            for r in res: rs.push(fold3.field_dibits(r["levels"], r["health"]))
        tot = sum(nf); tm = d.timing; w = np.array(tm["wide"], float) / 1e6
        rate = tm["full_n"] / max(tm["full_t"], 1e-6)
        out.append(f"\n        live-style decode at up to {track} paths (within 48 / 96 of the best): {rate:.1f} fields/s = {rate / 41.32:.2f}x real time with the pool full "
                   f"({tm['full_t']:.1f} s of the run); whole run {tot} fields in {ts[-1] - t0:.1f} s, {tm['dropped']} given up at the deadline (5x the usual time in the pool, at least 10 s); "
                   f"{100 * rs.ok / max(rs.ok + rs.bad, 1):.2f}% of packets OK"
                   f"\n          pool {tm['slots']} fields (on average {tm['active_sum'] / max(tm['launches'], 1):.0f} busy per search launch); model {tm['model_s']:.1f} s [prep {tm.get('host_s', 0):.1f}, filter {tm.get('foot_s', 0):.1f}, "
                   f"band {tm.get('band_s', 0):.1f}, factor {tm.get('chol_s', 0):.1f}]; search {tm['search_s']:.1f} s in {tm['launches']} launches; "
                   f"wide search per field {w.mean():.1f} M path-steps (worst {w.max():.1f} M); each field spends {tm['search_s'] * tm['active_sum'] / max(tm['launches'], 1) / max(tm['fields'], 1):.2f} s searching in the pool")
        print(out[-1], flush=True)
    return "done"
step("GPU decoder speed (needs 41.3 fields/s for live)", gpu_speed)


def live_trickle():
    """The newest recording, decoded the way the app decodes recordings and the way live TV decodes the dongle."""
    import fold3, glob, json, numpy as np
    FS = 3.2e6; root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    recs = [f for f in glob.glob(os.path.join(root, "data", "recordings", "*.cu8")) if os.path.getsize(f) >= 2 * FS * 15]
    if not recs: return "no recording of 15 s or more"
    fn = max(recs, key=os.path.getmtime); b = np.memmap(fn, np.uint8, "r")
    rf = os.path.basename(fn).split("_rf")[-1].split(".")[0]
    try:
        pr = json.load(open(os.path.join(root, "data", "settings.json")))["channels"][rf]["prior"]
        prior = dict(P=pr["P"], h=np.array(pr["h_re"]) + 1j * np.array(pr["h_im"]))
    except Exception:
        prior = None
    def make_jobs(secs, pri):
        for t_try in (1.0, 5.0, 9.0, 14.0):             # a recording can start in the middle of a disturbance: lock where it is clean
            s0 = int(t_try * FS)
            if 2 * (s0 + int((secs + 8) * FS)) > len(b) and t_try > 1.0: break
            st = fold3.open_stream(np.asarray(b[2 * s0:2 * (s0 + int(secs * FS))]), secs, pri)
            if st.syncs and float(np.median([s_[4] for s_ in st.syncs])) >= 15.0: break
            print(f"        (no clean lock {t_try:.0f} s into the recording: trying later)", flush=True)
        p = 2 * (s0 + int(secs * FS)); jobs = st.jobs()
        while len(jobs) < 360 and p + 2 * int(0.25 * FS) <= len(b):
            st.feed(np.asarray(b[p:p + 2 * int(0.25 * FS)])); p += 2 * int(0.25 * FS); st.track(); jobs += st.jobs()
        return jobs[40:340], st.drops
    print(f"\n        {os.path.basename(fn)} (newest recording)", flush=True)
    jA, dA = make_jobs(2.0, None)
    jP, dP = make_jobs(0.75, prior) if prior is not None else (None, 0)
    d = fold3.Device3("gpu"); d.track = 64; out = []
    runs = [("A  recording-style: all at once, no limits, no deadline", jA, (None, None), False, None),
            ("B  live-style: fed at broadcast speed, limits 48/96, deadline 10 s", jA, (48.0, 96.0), True, 10.0)]
    if jP: runs.append(("C  as B, locked the way live TV locks (0.75 s + the saved channel)", jP, (48.0, 96.0), True, 10.0))
    for name, jobs, tthr, trickle, dl in runs:
        d.set_tthr(*tthr); rs = fold3.RS3(); t0 = time.time()
        def feed():
            if not trickle:
                for i in range(0, len(jobs), 32): yield jobs[i:i + 32]
                return
            t_start = time.time(); i = 0
            while i < len(jobs):
                due = int((time.time() - t_start) * 41.3) + 30
                if due > i: yield jobs[i:min(due, len(jobs))]; i = min(due, len(jobs))
                time.sleep(0.25)
        rw = []
        for js, res in d.decode_pipe(feed(), deadline=dl):
            for r in res: rs.push(fold3.field_dibits(r["levels"], r["health"])); rw.append(r.get("rewinds", 0) + r.get("restarts", 0))
        d.wcap_auto = None; d.set_wcap(1 << 62)
        tm = d.timing; w = np.array(tm["wide"], float) / 1e6
        out.append(f"\n        {name}: {100 * rs.ok / max(rs.ok + rs.bad, 1):.2f}% packets OK, {tm['dropped']} given up, {time.time() - t0:.1f} s, "
                   f"recoveries per field {np.mean(rw) if rw else 0:.2f} ({100 * np.mean(np.array(rw) >= 3) if rw else 0:.0f}% of fields need 3 or more), "
                   f"started / restarted from the previous field's end state {tm.get('seeded', 0)} / {tm.get('reseeded', 0)} (seed failed {tm.get('unseeded', 0)}), "
                   f"decoded from the far end {tm.get('rev_done', 0)} (bad start {tm.get('rev_start', 0)}, burst {tm.get('rev_burst', 0)}, sample gap {tm.get('rev_gap', 0)}, stuck {tm.get('rev_stuck', 0)}; {tm.get('rev_seeded', 0)} from the next field's state), longest a field took {tm.get('hold_max', 0):.1f} s, "
                   f"wide {w.mean() if len(w) else 0:.1f} M path-steps per field (worst {w.max() if len(w) else 0:.0f} M)" + (f"; {tm['dbg']}" if tm.get('dbg') else ""))
        print(out[-1], flush=True)
    return f"done (front-end drops {dA} / {dP})"
step("GPU decoder on the newest recording, recording-style vs live-style", live_trickle)


def gpu_profile():
    import fold3, numpy as np, cupy as cp
    d = fold3.Device3("gpu", profile=True); z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selftest_field.npz"))
    ct = dict(ctab=z["ctab"], tau0=float(z["tau0"]), tmin=float(z["tmin"]), tmax=float(z["tmax"]))
    job = dict(index=0, abs0=0.0, lo=0, y=z["y"], syn=float(z["syn"]), rf=float(z["rf"]), th0=float(z["th0"]), th1=float(z["th1"]),
               s2=float(z["s2"]), sg0=int(z["sg0"]), sg1=int(z["sg1"]), drop=False, syn_next=float(z["syn_next"]), perf=(0, 0), q=(1, 1), ct=ct)
    mhz = cp.cuda.runtime.deviceGetAttribute(13, 0) / 1000.0
    d.set_tthr(48.0, 96.0); d.decode([job]); out = [f"GPU max clock {mhz:.0f} MHz, live settings (within 48 / 96 of the best)"]
    for nb in (1, 48):
        d.prof(reset=True); t = time.time(); d.decode([job] * nb); dt = time.time() - t; v = d.prof()
        rows = max(v[2], 1); fs = max(v[16], 1); ws = max(v[29], 1)
        fast = " ".join(f"{nm} {v[i] / fs:.0f}" for nm, i in (("cand", 8), ("sel1", 9), ("hist2", 10), ("sel2", 11), ("compact", 12), ("apply", 13), ("ctrl", 14), ("ckpt", 15)))
        wide = " ".join(f"{nm} {v[i] / ws:.0f}" for nm, i in (("taps", 20), ("cand", 21), ("sel1", 22), ("hist2", 23), ("sel2", 24), ("compact", 25), ("apply", 26), ("ctrl", 27), ("post", 28)))
        out.append(f"\n        {nb} field(s) in {dt:.2f} s, search {d.timing.get('beam_s', 0):.2f} s, model {d.timing.get('model_s', 0):.2f} s"
                   f"\n          factor, cycles per row: publish {v[0] / rows:.0f}, update {v[1] / rows:.0f}  ({rows / nb:.0f} rows per field)"
                   f"\n          fast search, cycles per step: {fast}  (total {sum(v[i] for i in range(8, 16)) / fs:.0f}, {fs / nb:.0f} steps per field)"
                   f"\n          wide search, cycles per step: {wide}  (total {sum(v[i] for i in range(20, 29)) / ws:.0f}, {ws / nb:.0f} steps per field, "
                   f"{v[30] / ws:.0f} paths on average)")
    return "".join(out)
step("GPU profile (where the time goes)", gpu_profile)
input("\nPress Enter to close")
