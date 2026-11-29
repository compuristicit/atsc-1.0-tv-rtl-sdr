"""Floor test: measures on your computer what the decoder and the tuner can still give on weak channels.

Part A - the decoder's limit. A good channel (the best watchable one unless another is given), captured once; noise is added in software
         to bring its signal down in steps, and every step is decoded with 64 / 128 / 256 / 1024 search paths.
         The table shows from which signal quality on the picture breaks for each setting, and how fast each one runs.
Part B - a channel that is close but not watchable (the strongest such one unless another is given): the tuner's image-rejection trim
         (registers R8 / R9, never set by the driver) is searched for the best signal, then the channel is decoded.

Only volatile tuner settings are used; the next open of the dongle puts every register back to its default.
Close the ATSC 1.0 TV RTL-SDR app before running this. Writes floor_results.txt in the main folder.

  floor_test.py [good_rf] [close_rf]        e.g.  floor_test.py 30 18
"""
import os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import atsc_tv_app as APP

OUT = os.path.join(APP.ROOT, "floor_results.txt")
LINES = []
FS = APP.FS
QUICK = bool(os.environ.get("ATSC_FLOOR_QUICK"))      # (a short run for testing the tool itself)


def say(s=""):
    print(s, flush=True); LINES.append(s)
    try: open(OUT, "w").write("\n".join(LINES) + "\n")
    except OSError: pass


APP.log = lambda *a: say("   " + " ".join(str(x) for x in a))


def add_noise(raw, target_db, snr0, seed=1):
    """The capture with white noise added so that its signal quality drops from snr0 to about target_db (measured on
    test captures: quality^-1 grows by 1.28 x the added noise relative to the capture's power)."""
    x = raw.astype(np.float32) - 127.4; p = float(np.mean(x * x))
    rel = (10 ** (-target_db / 10) - 10 ** (-snr0 / 10)) / 1.28
    if rel <= 0: return raw
    x = x + np.random.default_rng(seed).standard_normal(x.shape).astype(np.float32) * np.sqrt(p * rel)
    x *= np.sqrt(p / float(np.mean(x * x)))
    return np.clip(np.round(x + 127.4), 0, 255).astype(np.uint8)


def decode(jobs, track, live=True):
    """Packets OK (%), fields per second, recoveries per field, for these fields with `track` search paths.
    live: with live TV's time limit and pruning; else without pruning and with a long time limit (what a recording gets)."""
    F = APP.ENGINE.mod(); nb = max(16, len(jobs) // 4); parts = [jobs[i:i + nb] for i in range(0, len(jobs), nb)]
    rs = F.RS3(); rw = []; t = time.time(); stamps = []
    gen = APP.ENGINE.decode_pipe(iter(parts), int(track), APP.LIVE_DEADLINE_S if live else 30.0, APP.LIVE_TTHR if live else None)
    for _, res in gen:
        stamps.append((time.time(), len(res)))
        for x in res:
            rs.push_res(x)
            if isinstance(x, dict): rw.append(x.get("rewinds", 0) + x.get("restarts", 0))
    dt = time.time() - t
    return 100 * rs.ok / max(rs.ok + rs.bad, 1), len(jobs) / max(dt, 1e-3), float(np.mean(rw)) if rw else 0.0


def capture(rf, seconds, tmp, sideband=None, ifm=None):
    w = APP.Worker(rf, sideband=sideband, ifm=ifm)
    try: w.snap(seconds, tmp)
    finally: w.close()
    return APP.read_cu8(tmp)


def part_a(rf, tmp, kind):
    say(f"PART A - the decoder's limit, on RF {rf} with noise added in software")
    secs = 1.0 if QUICK else 5.0
    raw = capture(rf, secs, tmp); m = APP.lock_capture(raw, secs)
    if m["snr"] is None or not m["jobs"]:
        say(f"  RF {rf} does not lock right now - skipped"); return
    s0 = m["snr"]; say(f"  captured {secs:.0f} s: signal {s0:.1f} dB, level {APP.level_rms(raw):.1f}, {len(m['jobs'])} fields")
    tracks = [64] if kind != "gpu" else [64, 128, 256, 1024]
    nf = {64: 200, 128: 200, 256: 120, 1024: 60}
    targets = [None] + [t for t in (26.0, 25.0, 24.0, 23.0, 22.0) if t < s0 - 0.4]
    if QUICK: targets = targets[:2]; nf = {64: 4}
    say("  64 and 128 paths: as live TV decodes (6 s limit per field); 256 and 1024: no pruning, 30 s limit (too slow for live)")
    say("  signal    " + "".join(f"| {t:>4d} paths: packets OK, speed   " for t in tracks) + "| 64 paths, 30 s limit")
    for tg in targets:
        r2 = raw if tg is None else add_noise(raw, tg, s0)
        m2 = m if tg is None else APP.lock_capture(r2, secs)
        if m2["snr"] is None or not m2["jobs"]:
            say(f"  {'-' if tg is None else tg:>5}     | no lock"); continue
        row = f"  {m2['snr']:5.1f} dB  "
        for tr in tracks:
            jobs = m2["jobs"][:nf[tr]]; t0 = time.time()
            try:
                ok, fps, rec = decode(jobs, tr, live=tr <= 128); row += f"| {ok:5.1f}%  {fps / 41.32:5.2f}x  rec {rec:4.1f}        "
            except Exception as ex:
                row += f"| failed ({type(ex).__name__})            "
            if time.time() - t0 > 240: tracks = [t_ for t_ in tracks if t_ <= tr]      # too slow to go on with wider ones
        try:
            ok, fps, rec = decode(m2["jobs"][:nf[64] if not QUICK else 4], 64, live=False); row += f"| {ok:5.1f}%  {fps / 41.32:5.2f}x"
        except Exception as ex:
            row += f"| failed ({type(ex).__name__})"
        say(row)
    say("  (speed: multiples of real time, 1.15x or more is needed for live TV; rec: recoveries per field)")


def set_imr(w, g, p):
    """Image-rejection trim: g, p in -31..31 (sign = which of I / Q is trimmed, bit 5). Returns True when both writes went through."""
    ok = True
    for reg, v in ((8, g), (9, p)):
        w.cmd(cmd="reg", reg=reg, mask=0x3F, value=(0x20 if v < 0 else 0) | min(abs(int(v)), 31))
        ev = w.wait_event("reg", 5); ok = ok and ev is not None and ev.get("rc") == 0
        mark = (ev or {}).get("mark", 0)
    return ok, mark


def part_b(rf, tmp, kind):
    ch = APP.SET["channels"].get(str(rf)) or {}
    say(); say(f"PART B - the tuner's image-rejection trim, on RF {rf}" + (f"  (tuning said: {ch.get('fail')})" if ch.get("fail") else ""))
    w = APP.Worker(rf); look = 0.6 if not QUICK else 0.5; P = [None]; n_bad = 0

    def snr_at(g, p, secs=look):
        nonlocal n_bad
        ok, mark = set_imr(w, g, p)
        if not ok: n_bad += 1; return None
        w.snap(secs, tmp, after=int(mark) + 2 * int(0.15 * FS)); raw = APP.read_cu8(tmp)
        m = APP.lock_capture(raw, secs, P[0])
        if m["snr"] is not None and P[0] is None and m["snr"] >= 8: P[0] = m["P"]
        return m["snr"]
    try:
        base = [snr_at(0, 0) for _ in range(3)]; base = [b for b in base if b is not None]
        if not base:
            say("  the channel does not lock, or the tuner does not take the register write - nothing to search"
                + (f" (register writes refused: {n_bad})" if n_bad else "")); return
        b0 = float(np.median(base)); spread = max(base) - min(base)
        say(f"  as it is (trim 0, 0): signal {b0:.1f} dB (three looks: {', '.join('%.1f' % b for b in base)})")
        best = (b0, 0, 0); grid = [-24, -16, -8, -4, 4, 8, 16, 24] if not QUICK else [8]
        for name, axis in (("gain", 0), ("phase", 1)):
            row = []
            for v in grid:
                g, p = (v, best[2]) if axis == 0 else (best[1], v)
                s = snr_at(g, p); row.append((v, s))
                if s is not None and s > best[0]: best = (s, g, p)
            say(f"  {name:5s} trim, other one at {best[2] if axis == 0 else best[1]:+d}: " + ", ".join(f"{v:+d}: {'no lock' if s is None else '%.1f' % s}" for v, s in row))
        # fine steps around the best
        for axis in (0, 1):
            c = best[1] if axis == 0 else best[2]; row = []
            for v in sorted({max(-31, min(31, c + d)) for d in (-3, -2, -1, 1, 2, 3)}):
                g, p = (v, best[2]) if axis == 0 else (best[1], v)
                s = snr_at(g, p); row.append((v, s))
                if s is not None and s > best[0]: best = (s, g, p)
            say(f"  fine {'gain' if axis == 0 else 'phase'} steps: " + ", ".join(f"{v:+d}: {'no lock' if s is None else '%.1f' % s}" for v, s in row))
            if QUICK: break
        # confirm: the best trim against no trim, alternating (signals move)
        pairs = [(snr_at(0, 0, 1.25), snr_at(best[1], best[2], 1.25)) for _ in range(1 if QUICK else 3)]
        a = [x for x, _ in pairs if x is not None]; b = [y for _, y in pairs if y is not None]
        if a and b:
            gain = float(np.median(b) - np.median(a))
            say(f"  best trim: gain {best[1]:+d}, phase {best[2]:+d}.  Checked 3 times in turn: without {np.median(a):.1f} dB, with {np.median(b):.1f} dB  ->  {gain:+.1f} dB"
                + ("  (within the looks' own scatter of %.1f dB: no real gain)" % spread if gain < max(0.5, spread) else ""))
        # decode with and without the trim
        for lab, g, p in (("without the trim", 0, 0), ("with the best trim", best[1], best[2])):
            ok_, mark = set_imr(w, g, p); secs = 1.0 if QUICK else 3.0
            w.snap(secs, tmp, after=int(mark) + 2 * int(0.15 * FS)); raw = APP.read_cu8(tmp); m = APP.lock_capture(raw, secs, P[0])
            if m["snr"] is None or not m["jobs"]: say(f"  decode {lab}: no lock"); continue
            row = f"  decode {lab}: signal {m['snr']:.1f} dB"
            for tr in ([64] if kind != "gpu" else [64, 128, 256]):
                ok, fps, rec = decode(m["jobs"][:96 if not QUICK else 4], tr, live=True); row += f" | {tr} paths: {ok:.1f}% of packets OK ({fps / 41.32:.2f}x)"
            say(row)
    finally:
        w.close()


def main():
    SET = APP.SET; args = [a for a in sys.argv[1:] if a.isdigit()]
    chs = list((SET.get("channels") or {}).values())
    ok_ = sorted([c for c in chs if not c.get("fail") and (c.get("valid_pct") or 0) >= 97], key=lambda c: -(c.get("sync_db") or 0))
    near_ = sorted([c for c in chs if c.get("fail") and c.get("sync_db")], key=lambda c: -c["sync_db"])
    good = int(args[0]) if len(args) > 0 else (int(ok_[0]["rf"]) if ok_ else None)
    close = int(args[1]) if len(args) > 1 else (int(near_[0]["rf"]) if near_ else None)
    say(f"ATSC 1.0 TV RTL-SDR v{APP.VERSION} floor test  -  {time.strftime('%Y-%m-%d %H:%M')}")
    if not SET.get("tuned"): say("Not tuned yet: start the app, run the tune, close the app, then run this again."); return
    dev = APP.ENGINE.device(); say(f"decoder: {dev.kind} {dev.name}")
    try: APP.ENGINE.mod().warmup()
    except Exception: pass
    tmp = os.path.join(APP.DATA, "floor.cu8")
    for fn, rf in ((part_a, good), (part_b, close)):
        if rf is None: say(f"  {'part A: no watchable channel' if fn is part_a else 'part B: no channel close to watchable'} saved by tuning - skipped (give the RF channels on the command line)"); continue
        try:
            fn(rf, tmp, dev.kind)
        except Exception as ex:
            say(f"  stopped: {type(ex).__name__}: {ex}"); say(traceback.format_exc())
    try: os.remove(tmp)
    except OSError: pass
    say(); say(f"Done. The results are in {OUT} - send that file.")


if __name__ == "__main__":
    try: main()
    finally: time.sleep(0.3)
