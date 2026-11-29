"""Finds the tuner IF gain step that gives the decoder the best signal on one channel, and saves it for that channel.

The dongle's 8-bit samples only used about half of their range at the step used so far (2); the unused range costs
signal-to-noise, and the decoder sits right at its threshold. Each step is 3.5 dB. For every step: 3 s of samples,
level and clipping, field-sync SNR, and a real decode of 96 fields (packets OK, recoveries per field).
Only volatile dongle settings are used (nothing is written to the dongle). Close the ATSC 1.0 TV RTL-SDR app before running this.
"""
import os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import atsc_tv_app as APP

OUT = os.path.join(APP.ROOT, "gain_results.txt")
LINES = []


def say(s=""):
    print(s, flush=True); LINES.append(s)
    try: open(OUT, "w").write("\n".join(LINES) + "\n")
    except OSError: pass


def measure(rf, step, tmp, F):
    """One IF gain step: capture, level, lock, decode. Returns a dict (snr None when it does not lock)."""
    ch = APP.SET["channels"].setdefault(str(rf), {"rf": rf}); ch["ifm"] = 10000 + step
    w = APP.Worker(rf)
    try:
        w.snap(3.0, tmp)
    finally:
        w.close()
    raw = APP.read_cu8(tmp); FS = APP.FS
    v = raw.astype(np.float32) - 127.4; rms = float(np.sqrt(2 * np.mean(v * v)))
    rails = float(np.mean((raw == 0) | (raw == 255))); peak = float(np.abs(v).max())
    r = dict(step=step, rms=rms, peak=peak, rails=rails, snr=None, ok=None, rec=None, fields=0, st=None)
    try:
        st = F.open_stream(raw[:2 * int(2.0 * FS)], 2.0, None)
        st.feed(raw[2 * int(2.0 * FS):]); st.end(); st.track(); jobs = st.jobs()
    except Exception as ex:
        r["err"] = str(ex); return r
    if not st.syncs or not jobs: return r
    r["snr"] = float(np.median([s[4] for s in st.syncs])); r["st"] = st; jobs = jobs[:96]
    nb = max(1, len(jobs) // 3); parts = [jobs[i:i + nb] for i in range(0, len(jobs), nb)]
    rs = F.RS3(); rw = []
    for _, res in APP.ENGINE.decode_pipe(iter(parts), APP.SET["track_live"], None, APP.LIVE_TTHR):
        for x in res: rs.push_res(x); rw.append(x.get("rewinds", 0) + x.get("restarts", 0))
    r.update(ok=100 * rs.ok / max(rs.ok + rs.bad, 1), rec=float(np.mean(rw)) if rw else 0.0, fields=len(jobs))
    return r


def main():
    SET = APP.SET
    rf = int(sys.argv[1]) if len(sys.argv) > 1 else int(SET.get("last_rf") or 0)
    if not rf:
        say("No channel yet: start the app once, tune, watch a channel, close the app, then run this again."); return
    steps = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3, 4, 5, 6]
    ch = SET["channels"].setdefault(str(rf), {"rf": rf}); cur = int(ch.get("ifm", SET["ifm"])) - 10000
    if cur not in steps: steps = [cur] + steps        # the step in use is always measured: the others are compared with it
    say(f"ATSC 1.0 TV RTL-SDR v{APP.VERSION}: IF gain steps on RF {rf} (in use now: step {cur}); about half a minute per step")
    F = APP.ENGINE.mod(); tmp = os.path.join(APP.DATA, "gain.cu8"); res = []
    try:
        for step in steps:
            try:
                r = measure(rf, step, tmp, F)
            except Exception as ex:
                say(f"  step {step}: failed ({ex})"); traceback.print_exc(); continue
            res.append(r)
            say(f"  step {step}: level {r['rms']:.1f} rms, peak {r['peak']:.0f} of 127, clipped {100 * r['rails']:.4f}% of samples; "
                + (f"field-sync SNR {r['snr']:.2f} dB; {r['fields']} fields decoded: {r['ok']:.1f}% packets OK, {r['rec']:.2f} recoveries per field"
                   if r["snr"] is not None else f"no lock ({r.get('err', 'no field syncs')})"))
            if r["rails"] > 0.01:
                say("  (clipping heavily: higher steps skipped)"); break
    finally:
        ch["ifm"] = 10000 + cur
        try: os.remove(tmp)
        except OSError: pass
    good = [r for r in res if r["snr"] is not None and r["rails"] < 2e-4]
    now = next((r for r in good if r["step"] == cur), None)
    if not good:
        say("Nothing locked: settings left as they were."); return
    best = max(good, key=lambda r: r["snr"])
    if now is not None and best["snr"] - now["snr"] < 0.3:
        best = now
    ch["ifm"] = 10000 + best["step"]; st = best["st"]
    ch.update(sync_db=round(best["snr"], 1), prior=dict(P=float(st.P), h_re=np.real(st.h).tolist(), h_im=np.imag(st.h).tolist(), wh=APP.WH()))
    APP.save_settings()
    if best["step"] == cur:
        say(f"Result: step {cur} stays (no other step is at least 0.3 dB better).")
    else:
        say(f"Result: RF {rf} now uses step {best['step']} ({best['snr']:.2f} dB" + (f", was {now['snr']:.2f} dB at step {cur}" if now else "") + "). Saved.")
    say(f"(this text is also in {OUT})")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        say(traceback.format_exc())
