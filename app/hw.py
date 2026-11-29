"""Hardware check: what this computer can do with the decoder (GPU, memory, disk), and what to recommend."""
import os, sys, platform, shutil, ctypes


def ram_gb():
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2 ** 30
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"): return int(line.split()[1]) / 2 ** 20
    except Exception:
        pass
    return 0.0


def gpu_info():
    try:
        import cupy as cp
        p = cp.cuda.runtime.getDeviceProperties(0); free, total = cp.cuda.runtime.memGetInfo()
        return dict(ok=True, name=p["name"].decode(), cc=f'{p["major"]}.{p["minor"]}', sms=int(p["multiProcessorCount"]),
                    vram_gb=round(total / 2 ** 30, 1), free_gb=round(free / 2 ** 30, 1),
                    driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion())
    except Exception as ex:
        return dict(ok=False, error=f"{ex.__class__.__name__}: {str(ex)[:200]}")


def check(data_dir):
    g = gpu_info(); disk = shutil.disk_usage(data_dir).free / 2 ** 30
    r = dict(os=f"{platform.system()} {platform.release()}", cpu=platform.processor() or platform.machine(),
             cores=os.cpu_count() or 1, ram_gb=round(ram_gb(), 1), disk_free_gb=round(disk, 1), gpu=g)
    notes = []
    if not g.get("ok"):
        verdict = "record"; notes.append("No usable NVIDIA GPU (CUDA) was found. Decoding then runs on the CPU, which is far "
                                         "slower than real time: record, then decode the recording (it takes a while).")
    else:
        if g["vram_gb"] < 4: notes.append(f'{g["vram_gb"]} GB of graphics memory is tight (4 GB or more recommended).')
        if g["sms"] < 20: notes.append(f'{g["sms"]} GPU multiprocessors: each second of TV takes several minutes here.')
        verdict = "record" if (g["vram_gb"] < 4 or g["sms"] < 16) else "live"
    if r["ram_gb"] and r["ram_gb"] < 8: notes.append(f'{r["ram_gb"]} GB of RAM: close other programs while decoding.')
    if disk < 5: notes.append(f"Only {disk:.1f} GB free on this drive: a minute of recording takes about 0.4 GB.")
    r.update(verdict=verdict, notes=notes)
    return r


def verdict_from_speed(hwr, realtime_x):
    """After tuning: the measured decoder speed (multiples of real time, with many fields in parallel) decides."""
    return "live" if realtime_x >= 1.15 else "record"


def verdict_from_timing(hwr, delay_s):
    """After tuning: the measured near-live delay decides the recommendation."""
    if not hwr.get("gpu", {}).get("ok"): return "record"
    return "live" if delay_s <= 90 else "record"
