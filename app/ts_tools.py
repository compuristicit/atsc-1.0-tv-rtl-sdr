"""Transport-stream helpers: program list (PAT/PMT), channel names (ATSC PSIP TVCT), ffmpeg for clips and stills."""
import os, shutil, subprocess, re, sys


def _crc32_mpeg(data):
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc


def _sections(ts_bytes, wanted_pids):
    """Complete, CRC-checked PSI sections on the wanted PIDs (packets may be missing: broken sections are dropped)."""
    buf = {}; out = []
    n = len(ts_bytes) // 188
    for i in range(n):
        p = ts_bytes[i * 188:(i + 1) * 188]
        if p[0] != 0x47: continue
        pid = ((p[1] & 0x1F) << 8) | p[2]
        if pid not in wanted_pids: continue
        pusi = p[1] & 0x40; afc = (p[3] >> 4) & 3; o = 4
        if afc in (2, 3): o += 1 + p[4]
        if afc == 2 or o >= 188: continue
        pl = p[o:]
        if pusi:
            ptr = pl[0]
            if pid in buf and ptr: buf[pid] += pl[1:1 + ptr]
            if pid in buf: _flush(pid, buf, out)
            buf[pid] = bytearray(pl[1 + ptr:])
        elif pid in buf:
            buf[pid] += pl
        _flush(pid, buf, out)
    return out


def _flush(pid, buf, out):
    b = buf.get(pid)
    while b is not None and len(b) >= 3 and b[0] != 0xFF:
        L = ((b[1] & 0x0F) << 8) | b[2]
        if len(b) < 3 + L: return
        sec = bytes(b[:3 + L])
        if L >= 4 and _crc32_mpeg(sec) == 0: out.append((pid, sec))
        del b[:3 + L]


def scan(ts_path, known=None):
    """{program_number: {name, major, minor, pmt_pid, video_pid, video, audio_pids}} from what is decodable."""
    known = dict(known or {})
    try:
        data = open(ts_path, "rb").read()
    except OSError:
        return known
    progs = {}
    for pid, s in _sections(data, {0x0000}):
        if s[0] != 0x00: continue
        body = s[8:-4]
        for j in range(0, len(body) - 3, 4):
            pn = (body[j] << 8) | body[j + 1]; pmt = ((body[j + 2] & 0x1F) << 8) | body[j + 3]
            if pn: progs[pn] = {"pmt_pid": pmt}
    pmts = {v["pmt_pid"]: pn for pn, v in progs.items()}
    for pid, s in _sections(data, set(pmts) | {0x1FFB}):
        if s[0] == 0x02 and pid in pmts:                      # PMT
            pn = pmts[pid]; pil = ((s[10] & 0x0F) << 8) | s[11]; j = 12 + pil; end = len(s) - 4
            vids, auds = [], []
            while j + 5 <= end:
                stype = s[j]; epid = ((s[j + 1] & 0x1F) << 8) | s[j + 2]; eil = ((s[j + 3] & 0x0F) << 8) | s[j + 4]
                if stype in (0x01, 0x02, 0x1B, 0x24): vids.append((epid, {0x01: "MPEG-1", 0x02: "MPEG-2", 0x1B: "H.264", 0x24: "HEVC"}[stype]))
                elif stype in (0x81, 0x87, 0x03, 0x04, 0x0F): auds.append(epid)
                j += 5 + eil
            d = progs.setdefault(pn, {"pmt_pid": pid})
            if vids: d["video_pid"], d["video"] = vids[0]
            d["audio_pids"] = auds
        elif s[0] == 0xC8 and len(s) > 14:                    # ATSC TVCT: channel names and numbers
            nch = s[9]; j = 10
            for _ in range(nch):
                if j + 32 > len(s) - 4: break
                name = s[j:j + 14].decode("utf-16-be", "ignore").replace("\x00", "").strip()
                major = ((s[j + 14] & 0x0F) << 6) | (s[j + 15] >> 2); minor = ((s[j + 15] & 0x03) << 8) | s[j + 16]
                pn = (s[j + 24] << 8) | s[j + 25]; dl = ((s[j + 30] & 0x03) << 8) | s[j + 31]
                d = progs.setdefault(pn, {}); d.update(name=name, major=major, minor=minor)
                j += 32 + dl
    vres = _video_sizes(data, {v["video_pid"]: pn for pn, v in progs.items() if v.get("video_pid")})
    for pn, wh in vres.items(): progs[pn].update(width=wh[0], height=wh[1], fps=wh[2])
    for pn, v in progs.items():
        old = known.get(str(pn), {}); old.update({k: v[k] for k in v}); known[str(pn)] = old
    return known


_FPS = {1: 23.976, 2: 24, 3: 25, 4: 29.97, 5: 30, 6: 50, 7: 59.94, 8: 60}


def _video_sizes(data, vpids):
    """Width, height and frame rate of each MPEG-2 video PID, from its sequence header."""
    out = {}; buf = {}
    n = len(data) // 188
    for i in range(n):
        p = data[i * 188:(i + 1) * 188]
        if p[0] != 0x47: continue
        pid = ((p[1] & 0x1F) << 8) | p[2]
        if pid not in vpids or vpids[pid] in out: continue
        afc = (p[3] >> 4) & 3; o = 4
        if afc in (2, 3): o += 1 + p[4]
        if afc == 2 or o >= 188: continue
        b = buf.setdefault(pid, bytearray()); b += p[o:]
        j = b.find(b"\x00\x00\x01\xb3")
        if j >= 0 and j + 8 <= len(b):
            w = (b[j + 4] << 4) | (b[j + 5] >> 4); h = ((b[j + 5] & 15) << 8) | b[j + 6]
            out[vpids[pid]] = (w, h, _FPS.get(b[j + 7] & 15))
        elif len(b) > 65536:
            del b[:-16]
    return out


def find_ffmpeg():
    try:                                   # the bundled one first: known to have H.264 (libx264) and -fps_mode
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


_NOWIN = 0x08000000 if sys.platform == "win32" else 0         # CREATE_NO_WINDOW


# Lost packets leave holes in the sound. A browser plays the sound it gets back to back, so after every hole the sound runs
# ahead of the picture (desktop players follow the time stamps and stay in sync). Holes are filled with silence instead.
AUDIO_FILL = "aresample=async=1:min_hard_comp=0.04"


def clip(ffmpeg, ts_path, program, out_mp4, height=720, timeout=120):
    """One program of a decoded chunk -> H.264/AAC mp4 the browser can play (broken frames concealed)."""
    if not ffmpeg: return False, "no ffmpeg"
    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-y", "-err_detect", "ignore_err", "-fflags", "+genpts+discardcorrupt",
           "-i", ts_path, "-map", f"0:p:{program}:v:0", "-map", f"0:p:{program}:a:0?",
           "-vf", f"scale=-2:'min({height},ih)'", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
           "-pix_fmt", "yuv420p", "-af", AUDIO_FILL, "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", out_mp4]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=_NOWIN)
    except Exception as ex:
        return False, str(ex)
    ok = os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 2000
    return ok, (r.stderr or "")[-300:]


NATIVE = "bwdif=1:-1:1"       # the picture as the station sends it: size untouched; an interlaced picture becomes its two
#                               fields (1080i/480i: 59.94 pictures a second, as a TV shows it); progressive ones pass as they are


def whole_pictures(prog):
    """True for a station that sends whole pictures 50-60 times a second (720p). Those are passed on untouched: through the field
    splitter, a station that marks them 'interlaced' (some do) would have every picture come out twice - about 120 a
    second, twice the encoding work, a third of them thrown away by the browser."""
    fps = prog.get("fps")
    return bool(fps and fps >= 49) or (not fps and prog.get("height") == 720)


def export_mp4(ffmpeg, ts_path, prog, out_mp4, timeout=7200):
    """One program of a decoded TS -> H.264/AAC MP4 at the station's own picture size and rate (interlaced stations as
    59.94 pictures a second). Streams are picked by PID, broken data is skipped, and the result is checked:
    returns (ok, message with the end of ffmpeg's own messages)."""
    if not ffmpeg: return False, "no ffmpeg"
    v = prog.get("video_pid"); auds = prog.get("audio_pids") or []
    if not v: return False, "program has no video stream"
    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-y", "-fflags", "+genpts+discardcorrupt", "-err_detect", "ignore_err",
           "-i", ts_path, "-map", f"0:i:{v}"] + (["-map", f"0:i:{auds[0]}?"] if auds else []) + [
           ] + ([] if whole_pictures(prog) else ["-vf", NATIVE]) + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
           "-pix_fmt", "yuv420p", "-af", AUDIO_FILL, "-c:a", "aac", "-b:a", "160k", "-ac", "2", "-max_muxing_queue_size", "4096",
           "-movflags", "+faststart", out_mp4]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=_NOWIN)
    except Exception as ex:
        return False, f"ffmpeg did not run: {ex}"
    ok = r.returncode == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 10000
    if not ok and os.path.exists(out_mp4) and os.path.getsize(out_mp4) <= 10000:
        try: os.remove(out_mp4)
        except OSError: pass
    return ok, f"exit {r.returncode}: " + (r.stderr or "")[-400:].strip()


KEY_1S = ["-force_key_frames", "expr:gte(t,n_forced*1)"]          # a key picture every second, whatever the picture rate
ENC_X264 = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "20"] + KEY_1S
ENC_NVENC = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-maxrate", "40M",
             "-bufsize", "40M", "-bf", "0", "-forced-idr", "1"] + KEY_1S
_ENC = {}


def pick_encoder(ffmpeg, wait=20):
    """'nvenc' if the graphics card's own H.264 encoder really works here (a half-second test with the exact options
    live TV uses), else 'x264' (the processor). Tested once per start of the app."""
    if not ffmpeg: return "x264"
    if ffmpeg in _ENC: return _ENC[ffmpeg]
    enc = "x264"
    try:
        r = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=60", "-t", "0.5",
                            "-pix_fmt", "yuv420p"] + ENC_NVENC + ["-f", "null", "-"], capture_output=True, timeout=wait, creationflags=_NOWIN)
        if r.returncode == 0: enc = "nvenc"
    except Exception:
        pass
    _ENC[ffmpeg] = enc; return enc


def captions_vtt(ffmpeg, mp4_path, timeout=3600):
    """Closed captions of an MP4 made by this app -> a .vtt file next to it, which a browser can show (the captions
    ride inside the H.264 picture, where a browser does not look for them). Returns the number of captions (0: none in
    this program; the .vtt is still written, so that it is not tried again), or None if it could not be done."""
    if not ffmpeg or not os.path.exists(mp4_path): return None
    d, name = os.path.split(os.path.abspath(mp4_path)); out = mp4_path[:-4] + ".vtt"
    tmp = f"cc_tmp_{os.getpid()}_{abs(hash(name)) % 100000}.mp4"; tmp_p = os.path.join(d, tmp); tmp_v = tmp_p[:-4] + ".vtt"
    try:                                               # (the filter that reads captions takes a file name with no odd characters)
        try: os.link(mp4_path, tmp_p)
        except OSError: shutil.copyfile(mp4_path, tmp_p)
        r = subprocess.run([ffmpeg, "-hide_banner", "-v", "error", "-y", "-f", "lavfi", "-i", f"movie={tmp}[out0+subcc]", "-map", "0:s:0", "-f", "webvtt", tmp_v],
                           capture_output=True, text=True, timeout=timeout, creationflags=_NOWIN, cwd=d)
        txt = open(tmp_v, encoding="utf-8", errors="ignore").read() if os.path.exists(tmp_v) else ""
        if r.returncode != 0 and "-->" not in txt: return None
        cues = _tidy_vtt(txt)
        with open(out, "w", encoding="utf-8") as f: f.write("WEBVTT\n\n" + "\n\n".join(f"{a} --> {b}\n{t}" for a, b, t in cues) + "\n")
        return len(cues)
    except Exception:
        return None
    finally:
        for f_ in (tmp_p, tmp_v):
            try: os.remove(f_)
            except OSError: pass


def _vtt_s(t):
    p_ = [float(x) for x in t.split(":")]
    return sum(v * 60 ** k for k, v in enumerate(reversed(p_)))


def _tidy_vtt(txt):
    """Cues of a WebVTT text as (start, end, text): formatting codes removed, empty cues and exact repeats dropped."""
    cues = []
    for block in re.split(r"\n\s*\n", txt.replace("\r", "")):
        lines = [l for l in block.split("\n") if l.strip()]
        i = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if i is None: continue
        m = re.match(r"\s*([\d:.]+)\s*-->\s*([\d:.]+)", lines[i])
        if not m: continue
        text = "\n".join(re.sub(r"\{[^}]*\}|<[^>]*>", "", l).strip() for l in lines[i + 1:]); text = "\n".join(l for l in text.split("\n") if l)
        if not text: continue
        text = text.replace("\\h", " ").replace("\\N", "\n"); text = "\n".join(l.strip() for l in text.split("\n") if l.strip())
        if not text: continue
        if cues and cues[-1][2] == text and _vtt_s(m.group(1)) - _vtt_s(cues[-1][1]) < 0.25: cues[-1] = (cues[-1][0], m.group(2), text); continue   # same text, back to back
        cues.append((m.group(1), m.group(2), text))
    return cues


def hls_cmd(ffmpeg, prog, out_dir, height=720, fast=True, full=False, enc="x264", fields=True):
    """Live: TS on stdin -> HLS (1 s segments) for the in-app player. Streams by PID.
    full: the picture at the station's own size and rate, whatever it sends (1080i, 720p, 480i ...). Not full: shrunk to
    720 lines, interlaced ones at 30 pictures/s (lighter, but soft full screen).
    enc: 'x264' = the processor; 'nvenc' = the graphics card's encoder. In testing, NVENC next to the decoder made the
    dongle lose samples (one every few seconds instead of 0-1 a session) and slowed the decoder."""
    v = prog.get("video_pid"); auds = prog.get("audio_pids") or []
    quick = ["-probesize", "2500000", "-analyzeduration", "1500000"] if fast else []      # (fast: the picture is there about 3 s sooner)
    if full:                                           # fields=False: one picture per interlaced frame (half the work)
        video = ([] if whole_pictures(prog) else ["-vf", NATIVE if fields else "bwdif=0:-1:1"]) + ["-pix_fmt", "yuv420p"] + (ENC_NVENC if enc == "nvenc" else ENC_X264)
    else:
        video = ["-vf", f"yadif=0:-1:1,scale=-2:'min({height},ih)'", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                 "-g", "30", "-pix_fmt", "yuv420p"]
    return [ffmpeg, "-hide_banner", "-v", "fatal", "-max_error_rate", "1", "-fflags", "+genpts+discardcorrupt", "-err_detect", "ignore_err"] + quick + [
            "-f", "mpegts", "-i", "pipe:0", "-map", f"0:i:{v}"] + (["-map", f"0:i:{auds[0]}?"] if auds else []) + video + [
            "-af", AUDIO_FILL, "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-max_muxing_queue_size", "4096",
            "-f", "hls", "-hls_time", "1", "-hls_list_size", "14", "-hls_flags", "delete_segments+independent_segments+omit_endlist",
            "-hls_segment_filename", os.path.join(out_dir, "seg_%05d.ts"), os.path.join(out_dir, "live.m3u8")]


def stills(ffmpeg, ts_path, program, out_pattern, n=4, timeout=60):
    """Complete I-frames of one program as JPEGs."""
    if not ffmpeg: return 0
    cmd = [ffmpeg, "-hide_banner", "-v", "error", "-y", "-err_detect", "ignore_err", "-i", ts_path,
           "-map", f"0:p:{program}:v:0", "-vf", "select='eq(pict_type,I)',scale=-2:'min(720,ih)'",
           "-fps_mode", "vfr", "-frames:v", str(n), "-q:v", "3", out_pattern]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=_NOWIN)
    except Exception:
        return 0
    d = os.path.dirname(out_pattern) or "."; pre = os.path.basename(out_pattern).split("%")[0]
    return len([f for f in os.listdir(d) if f.startswith(pre)])


def concat_ts(parts, out_path):
    with open(out_path, "wb") as o:
        for p in parts:
            if os.path.exists(p):
                with open(p, "rb") as f: shutil.copyfileobj(f, o)
