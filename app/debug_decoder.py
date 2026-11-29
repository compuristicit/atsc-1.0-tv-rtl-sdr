"""Find the GPU decoder crash on the newest recording and pin it to a source line (Debug decoder.bat).
Steps: fields from the newest recording (cached) -> full runs -> the smallest group that still crashes -> that group
under NVIDIA compute-sanitizer (memcheck), which names the kernel and the line of fold3.cu. Results: debug_results.txt."""
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): _os.environ.setdefault(_v, "1")
import os, sys, time, glob, pickle, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
CACHE = os.path.join(ROOT, "data", "debug_jobs2.pkl"); OUT = os.path.join(ROOT, "debug_results.txt")
FS = 3.2e6


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    with open(OUT, "a") as f: f.write(s + "\n")


def prep():
    import numpy as np, fold3
    recs = [f for f in glob.glob(os.path.join(ROOT, "data", "recordings", "*.cu8")) if os.path.getsize(f) >= 2 * FS * 15]
    fn = max(recs, key=os.path.getmtime)
    if os.path.exists(CACHE):
        d = pickle.load(open(CACHE, "rb"))
        if d.get("fn") == fn: return fn, d["jobs"]
    b = np.memmap(fn, np.uint8, "r"); s0 = int(1.0 * FS)
    fold3.AFC_ON = 0; fold3.MODEL_ON = 0      # the old front end on purpose: its stale channel model makes the hard fields that crashed
    st = fold3.open_stream(np.asarray(b[2 * s0:2 * (s0 + int(2.0 * FS))]), 2.0); p = 2 * (s0 + int(2.0 * FS)); jobs = st.jobs()
    while len(jobs) < 360 and p + 2 * int(0.25 * FS) <= len(b):
        st.feed(np.asarray(b[p:p + 2 * int(0.25 * FS)])); p += 2 * int(0.25 * FS); st.track(); jobs += st.jobs()
    jobs = jobs[40:340]; pickle.dump(dict(fn=fn, jobs=jobs), open(CACHE, "wb"))
    return fn, jobs


def run(g0, g1, dl, lineinfo):
    import fold3
    _, jobs = prep(); jobs = jobs[g0:g1]
    d = fold3.Device3("gpu", lineinfo=lineinfo); d.track = 64; d.set_tthr(48.0, 96.0)
    rs = fold3.RS3(); t = time.time()
    try:
        for js, res in d.decode_pipe(iter([jobs[i:i + 32] for i in range(0, len(jobs), 32)]), deadline=dl):
            for r in res: rs.push(fold3.field_dibits(r["levels"], r["health"]))
    except Exception as ex:
        print(f"RESULT crash {ex.__class__.__name__}: {ex}", flush=True); os._exit(3)
    print(f"RESULT ok {100 * rs.ok / max(rs.ok + rs.bad, 1):.2f}% packets OK, {d.timing.get('dropped')} given up, {time.time() - t:.1f} s"
          + (f"; {d.timing['dbg']}" if d.timing.get("dbg") else ""), flush=True)


def compare(g0, g1):
    """Per-field results on the GPU (batch path and live pool), to set next to the CPU's on the same fields."""
    import fold3, numpy as np
    _, jobs = prep(); jobs = jobs[g0:g1]
    d = fold3.Device3("gpu"); d.track = 64; d.set_tthr(None)
    for name in ("GPU batch (count budget)", "GPU pool (time budget, no deadline)", "GPU pool, safe order"):
        t = time.time(); d.set_safe(name.endswith("safe order"))
        if name.startswith("GPU batch"):
            res = d.decode(jobs)
        else:
            res = []
            for js, r in d.decode_pipe(iter([jobs[i:i + 32] for i in range(0, len(jobs), 32)]), deadline=None): res += r
        rs = fold3.RS3()
        for r in res: rs.push(fold3.field_dibits(r["levels"], r["health"]))
        print(f"{name}, fields {g0}-{g1}, 64 paths, no limits: {100 * rs.ok / max(rs.ok + rs.bad, 1):.1f}% packets OK ({rs.ok} ok {rs.bad} bad), {time.time() - t:.0f} s")
        print("  per field (rewinds/restarts/bad segments):", [(r["rewinds"], r["restarts"], int((r["health"] > 2).sum())) for r in res])
        d.dbg_check(name)


def sub(args, env=None, timeout=3600, prefix=()):
    e = dict(os.environ); e.update(env or {})
    t = time.time(); tmp = os.path.join(ROOT, "data", "debug_out.txt")
    with open(tmp, "w") as fo:
        p = subprocess.Popen(list(prefix) + [sys.executable, os.path.abspath(__file__)] + [str(a) for a in args], env=e, stdout=fo, stderr=subprocess.STDOUT)
        timed_out = False
        while p.poll() is None:
            time.sleep(2)
            if time.time() - t > timeout:
                timed_out = True
                if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                else: p.kill()
                break
    time.sleep(0.5); out = open(tmp, errors="replace").read() + ("\n(stopped at the time limit)" if timed_out else "")
    res = [l for l in out.splitlines() if l.startswith("RESULT")]
    return (res[-1] if res else ("RESULT none (time limit)" if timed_out else "RESULT crash (no result line)")), out, time.time() - t


def main():
    open(OUT, "w").close()
    fn, jobs = prep(); log(f"recording {os.path.basename(fn)}: {len(jobs)} fields (prepared the old way: hard to decode on purpose)")
    for attempt in range(3):
        r, out, dt = sub(["run", 0, len(jobs), "10"]); log(f"run {attempt + 1}: all {len(jobs)} fields, limits 48/96, deadline 10: {r}  ({dt:.0f} s)")
        if "crash" in r: break
    sdir = os.path.join(ROOT, "tools", "sanitizer"); san = os.path.join(sdir, "compute-sanitizer.exe")
    if not os.path.exists(san): log("compute-sanitizer.exe not found at", san); return
    g0, g1 = max(0, len(jobs) - 100), len(jobs)
    log(f"\nmemory checker (compute-sanitizer) on fields {g0}-{g1}: slow, up to 45 minutes; the screen stays usable ...")
    r, out, dt = sub(["run", g0, g1, "10", "lineinfo"], env=dict(ATSC_LAUNCH_MS="5", ATSC_SUB="1", PATH=sdir + os.pathsep + os.path.join(sdir, "x86_64") + os.pathsep + os.environ.get("PATH", "")),
                     timeout=45 * 60, prefix=(san, "--tool", "memcheck", "--print-limit", "6", "--show-backtrace", "device"))
    log(f"memory checker run: {r}  ({dt:.0f} s)")
    keep = [l for l in out.splitlines() if l.strip() and "RESULT" not in l and "pilot at" not in l and "field syncs" not in l]
    log("\n".join(keep[:200]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]), None if sys.argv[4] == "none" else float(sys.argv[4]), len(sys.argv) > 5)
    else:
        main()
        input("\nDone. Send debug_results.txt (in the ATSC_TV folder). Press Enter to close")
