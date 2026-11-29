"""Range test: can the dongle's samples carry more of the signal?

What is known: the samples the dongle delivers are 8-bit numbers, and at the levels that decode they only use
about half of that range (highest sample about 60 of 127). Rounding to whole steps is then a real part of the noise:
on captures, 1/quality grows by (1/6)/level^2 - a channel at level 16 that reads 27.7 dB would read about 29.7 dB
without the rounding. And above about level 20.5 the signal comes out broken.

This test changes the digital gain inside the dongle's chip (the FIR filter's coefficients x0.6 ... x1.6, set when the
dongle opens, gone at the next open) and the tuner's IF gain step, and measures every combination on a few channels:
level, highest sample, signal quality, and how it decodes. It shows
  - whether more digital gain gives a better signal at the same tuner setting, and
  - whether the breakup above level 20.5 follows the tuner setting (analog) or the level of the samples (digital).
Last, the chip's own digital gain control (AGC) is tried once.

Only volatile settings are used. Close the ATSC 1.0 TV RTL-SDR app before running this. Writes range_results.txt in
the main folder. About 4 minutes a channel.

  range_test.py [rf ...]        e.g.  range_test.py 30 18      (default: the channels tuning found watchable)
"""
import os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import atsc_tv_app as APP

OUT = os.path.join(APP.ROOT, "range_results.txt")
LINES = []
FS = APP.FS
QUICK = bool(os.environ.get("ATSC_RANGE_QUICK"))      # (a short run for testing the tool itself)
SECS = 1.0 if QUICK else 1.5
NF = 4 if QUICK else 64


def say(s=""):
    print(s, flush=True); LINES.append(s)
    try: open(OUT, "w").write("\n".join(LINES) + "\n")
    except OSError: pass


APP.log = lambda *a: None                              # (the dongle's own start-up lines are left out of the results)


def decode(jobs, track):
    """Packets OK (%) and recoveries per field for these fields, decoded the way live TV does."""
    F = APP.ENGINE.mod(); nb = max(16, len(jobs) // 2); parts = [jobs[i:i + nb] for i in range(0, len(jobs), nb)]
    rs = F.RS3(); rw = []
    for _, res in APP.ENGINE.decode_pipe(iter(parts), int(track), APP.LIVE_DEADLINE_S, APP.LIVE_TTHR):
        for x in res:
            rs.push_res(x)
            if isinstance(x, dict): rw.append(x.get("rewinds", 0) + x.get("restarts", 0))
    return 100 * rs.ok / max(rs.ok + rs.bad, 1), float(np.mean(rw)) if rw else 0.0


def open_dongle(rf, sb, step, scale, agc=False):
    os.environ["ATSC_FIR_SCALE"] = repr(float(scale))
    if agc: os.environ["ATSC_RTL_AGC"] = "1"
    else: os.environ.pop("ATSC_RTL_AGC", None)
    return APP.Worker(rf, sideband=sb, ifm=10000 + step, quiet=True)


def point(w, tmp, after=None):
    """One capture with the dongle as it is set now -> level, highest sample, signal, decode. A capture that does not
    lock is taken once more (one bad moment must not decide a row)."""
    r = _point(w, tmp, after)
    if r["snr"] is None or r["snr"] < 10:
        r2 = _point(w, tmp, None)
        if r2["snr"] is not None and (r["snr"] is None or r2["snr"] > r["snr"]): r = r2
    return r


def _point(w, tmp, after=None):
    w.snap(SECS, tmp, after=after); raw = APP.read_cu8(tmp)
    x = raw.astype(np.float32) - 127.4; lvl = float(np.sqrt(2.0 * np.mean(x * x)))
    r = dict(level=lvl, peak=float(np.abs(x).max()), edge=int(((raw == 0) | (raw == 255)).sum()), n=len(raw), snr=None, ok=None, rec=None)
    m = APP.lock_capture(raw, SECS); r["snr"] = m["snr"]
    if m["jobs"] and m["snr"] is not None and m["snr"] >= 15:
        r["ok"], r["rec"] = decode(m["jobs"][:NF], int(APP.SET["track_live"]))
    return r


def true_snr(snr, lvl):
    """The signal quality this capture would show without the rounding of its samples (1/q = 1/q0 + (1/6)/level^2)."""
    if snr is None or lvl <= 0: return None
    v = 10 ** (-snr / 10) - (1 / 6) / lvl ** 2
    return -10 * np.log10(v) if v > 1e-5 else None


def line(tag, r):
    t = true_snr(r["snr"], r["level"])
    return (f"  {tag} | level {r['level']:5.1f} | highest sample {r['peak']:5.1f} of 127" + (f" ({r['edge']} at the limit)" if r["edge"] else "")
            + " | signal " + ("no lock " if r["snr"] is None else f"{r['snr']:5.1f} dB") + ("" if t is None else f" ({t:4.1f} without the rounding)")
            + " | " + ("not decoded" if r["ok"] is None else f"{r['ok']:5.1f}% of packets OK, {r['rec']:.1f} recoveries a field"))


def channel(rf, tmp):
    ch = APP.SET["channels"].get(str(rf)) or {}
    s0 = int(ch.get("ifm", APP.SET["ifm"])) - 10000; sb = int(ch.get("sideband", 0))
    say(); say(f"RF {rf}  (tuned: IF gain step {s0}, oscillator {'below' if sb else 'above'}" + (f", signal {ch['sync_db']} dB" if ch.get("sync_db") else "")
               + (f"; tuning said: {ch['fail'][:70]}" if ch.get("fail") else "") + ")")
    steps = [s for s in (s0, s0 + 1, s0 - 1) if APP.IFM_MIN <= s <= APP.IFM_MAX]
    scales = [1.0, 1.6, 1.0] if QUICK else [1.0, 1.6, 1.3, 0.6, 1.0]      # (x1.0 again at the end: how much the channel itself moved meanwhile)
    if QUICK: steps = steps[:2]
    rows = {}
    for i_sc, sc in enumerate(scales):
        w = None
        try:
            w = open_dongle(rf, sb, steps[0], sc)
            for k, st in enumerate(steps):
                after = None
                if k:
                    ev = w.retune(ifm=10000 + st); rc = (ev or {}).get("rc") or {}
                    if ev is None or rc.get("err") or rc.get("ifm", 0) != 0:        # refused while streaming: open it that way
                        w.close(); w = open_dongle(rf, sb, st, sc)
                    else:
                        after = int(ev.get("mark", 0)) + 2 * int(0.3 * FS)
                r = point(w, tmp, after); again = (sc, st) in rows
                if not again: rows[(sc, st)] = r
                say(line(f"digital gain x{sc:.1f}, IF step {st}" + (" (again)" if again else "        "), r))
        except Exception as ex:
            say(f"  digital gain x{sc:.1f}: stopped ({type(ex).__name__}: {ex})")
        finally:
            if w is not None: w.close()
    # the chip's own digital gain control
    w = None
    try:
        w = open_dongle(rf, sb, s0, 1.0, agc=True)
        if (w.rc or {}).get("agc", 0) != 0: say(f"  chip AGC: the driver did not take it ({(w.rc or {}).get('agc')})")
        for k in range(2):
            if k: time.sleep(1.5)
            say(line(f"chip AGC on, IF step {s0}, look {k + 1}  ", point(w, tmp)))
    except Exception as ex:
        say(f"  chip AGC: stopped ({type(ex).__name__}: {ex})")
    finally:
        if w is not None: w.close()
        os.environ.pop("ATSC_RTL_AGC", None); os.environ["ATSC_FIR_SCALE"] = "1.0"
    # what the table says, in two lines
    ref = rows.get((float(APP.SET.get("fir_scale") or 1.0), s0)) or rows.get((1.0, s0)); clean = {k: r for k, r in rows.items() if r["ok"] is not None and r["ok"] >= 99.5 and r["snr"] is not None}
    if ref and clean:
        kb = max(clean, key=lambda k: clean[k]["snr"]); b = clean[kb]
        say(f"  -> best clean setting: digital gain x{kb[0]:.1f} at IF step {kb[1]}: {b['snr']:.1f} dB at level {b['level']:.1f}"
            + ("" if ref["snr"] is None else f"  ({b['snr'] - ref['snr']:+.1f} dB against the setting in use, {ref['snr']:.1f} dB at level {ref['level']:.1f})"))
    hi = s0 + 1
    if all((sc, hi) in rows for sc in (0.6, 1.0)):
        a, b = rows[(1.0, hi)], rows[(0.6, hi)]
        f = lambda r: "no lock" if r["snr"] is None else ("not decoded" if r["ok"] is None else f"{r['ok']:.0f}%")
        say(f"  -> one IF step higher: {f(a)} at digital gain x1.0 (level {a['level']:.1f}), {f(b)} at x0.6 (level {b['level']:.1f})"
            "   [breaks at both: the limit is in the tuner/converter;  clean at x0.6 only: the limit is the level of the samples]")


def watchable(SET):
    """RF channels tuning found watchable, best signal first."""
    ch = [c for c in (SET.get("channels") or {}).values() if not c.get("fail") and (c.get("valid_pct") or 0) >= 97]
    return [int(c["rf"]) for c in sorted(ch, key=lambda c: -(c.get("sync_db") or 0))]


def main():
    SET = APP.SET; args = [int(a) for a in sys.argv[1:] if a.isdigit()]
    say(f"ATSC 1.0 TV RTL-SDR v{APP.VERSION} range test  -  {time.strftime('%Y-%m-%d %H:%M')}")
    if not SET.get("tuned"): say("Not tuned yet: start the app, run the tune, close the app, then run this again."); return
    dev = APP.ENGINE.device(); say(f"decoder: {dev.kind} {dev.name}; level ceiling in use: {APP.level_max():g}")
    try: APP.ENGINE.mod().warmup()
    except Exception: pass
    tmp = os.path.join(APP.DATA, "range.cu8")
    if not args: args = watchable(SET)
    if not args: say("No watchable channel saved by tuning. Give the RF channels to measure, e.g.  Range test.bat 30 18"); return
    for rf in args:
        try:
            channel(rf, tmp)
        except Exception as ex:
            say(f"  RF {rf} stopped: {type(ex).__name__}: {ex}"); say(traceback.format_exc())
    try: os.remove(tmp)
    except OSError: pass
    say(); say(f"Done. The results are in {OUT} - send that file.")


if __name__ == "__main__":
    try: main()
    finally: time.sleep(0.3)
