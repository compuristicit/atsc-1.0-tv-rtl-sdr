"""Runs the decoder on ~200 real fields from the largest recording, under the same load as live TV, so that NVIDIA
Nsight Compute ("Profile GPU.bat") can measure the search and factorization kernels. Prints progress only."""
import sys, os, time, pickle, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fold3

FS = 3.2e6
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cache = os.path.join(root, "data", "profile_jobs.pkl")
if os.path.exists(cache):
    jobs = pickle.load(open(cache, "rb"))
else:
    recs = [f for f in glob.glob(os.path.join(root, "data", "recordings", "*.cu8")) if os.path.getsize(f) >= 2 * FS * 10]
    if not recs: sys.exit("no recording of 10 s or more in data/recordings")
    fn = max(recs, key=os.path.getsize); b = np.memmap(fn, np.uint8, "r"); s0 = int(1.0 * FS)
    st = fold3.open_stream(np.asarray(b[2 * s0:2 * (s0 + int(2.0 * FS))]), 2.0); p = 2 * (s0 + int(2.0 * FS)); jobs = st.jobs()
    while len(jobs) < 220 and p + 2 * int(0.25 * FS) <= len(b):
        st.feed(np.asarray(b[p:p + 2 * int(0.25 * FS)])); p += 2 * int(0.25 * FS); st.track(); jobs += st.jobs()
    pickle.dump(jobs, open(cache, "wb"))
print(f"{len(jobs)} fields ready", flush=True)
d = fold3.Device3("gpu", lineinfo=True); d.track = 64; d.set_tthr(48.0, 96.0)
t = time.time(); n = 0
for js, res in d.decode_pipe(iter([jobs[i:i + 32] for i in range(0, len(jobs), 32)])):
    n += len(res); print(f"  {n} fields decoded ({time.time() - t:.0f} s)", flush=True)
print("done", flush=True)
