# Third-party software

This repository contains the project's own code (GPL-3.0-or-later, see `LICENSE`) and **one** third-party file. Everything else the app needs is downloaded by `Setup.bat` from python.org and the Python Package Index onto the user's own computer, each package from its own publisher and under its own licence.

## In this repository

| File | What | Licence |
|---|---|---|
| `app/web/hls.min.js` | [hls.js](https://github.com/video-dev/hls.js) 1.5.20, the player library the page uses | Apache-2.0 (text in `app/web/hls.LICENSE.txt`) |

`app/fold3.dll` is this project's own code: the CPU build of `app/fold3.cu`, made with the Zig C++ compiler (see `docs/BUILDING.md`). It has parts of the compiler's runtime libraries linked in (LLVM libc++ / libunwind: Apache-2.0 with LLVM exception; mingw-w64 runtime: permissive licences).

## Downloaded by `Setup.bat` (not in this repository)

Versions are the ones pinned in `requirements.txt`. Licences are as stated in each package's own metadata; the licence texts are installed with the packages, under `runtime\Lib\site-packages\<package>.dist-info\`.

| Package | Used for | Licence |
|---|---|---|
| [pyrtlsdr](https://github.com/pyrtlsdr/pyrtlsdr) 0.5.1 | Python wrapper for the RTL-SDR driver library | GPL-3.0-or-later |
| [pyrtlsdrlib](https://github.com/pyrtlsdr/pyrtlsdrlib) 0.0.7 | Carries pre-built [librtlsdr](https://github.com/librtlsdr/librtlsdr) binaries | wrapper: MIT; the librtlsdr binaries inside: GPL-2.0-or-later |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) 0.8.1 | Carries an ffmpeg program | wrapper: BSD-2-Clause; the ffmpeg program inside (9.0.2 "essentials" build from gyan.dev, built with `--enable-gpl --enable-version3`, includes libx264): GPL-3.0-or-later |
| [CuPy](https://cupy.dev/) (`cupy-cuda13x`) 14.0.1 | Runs the decoder kernels on the GPU | MIT |
| NVIDIA CUDA packages (`nvidia-cuda-nvrtc`, `nvidia-cuda-runtime`, `nvidia-cublas`, `nvidia-cufft`, `nvidia-curand`, `nvidia-cusolver`, `nvidia-cusparse`, `nvidia-nvjitlink`), pulled in by `cupy-cuda13x[ctk]` | CUDA compiler and runtime libraries | NVIDIA proprietary (NVIDIA's CUDA licence agreement; not open source) |
| `cuda-pathfinder` 1.9.1, `cuda-toolkit` 13.5.0 | Find the CUDA libraries | Apache-2.0 (cuda-pathfinder); `cuda-toolkit` is NVIDIA's package that selects the libraries above |
| [NumPy](https://numpy.org/) 2.5.5 | Arrays | BSD-3-Clause (and 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) |
| [Numba](https://numba.pydata.org) 0.68.1 | Compiles the front end's inner loops | BSD-2-Clause |
| [llvmlite](https://github.com/numba/llvmlite) 0.50.0 | Needed by Numba | BSD-2-Clause and Apache-2.0 with LLVM exception |
| [reedsolo](https://github.com/tomerfiliba/reedsolomon) 1.7.0 | Reed-Solomon tables | Public domain (Unlicense / MIT-0) |
| [Python](https://www.python.org/) 3.12.10, the Windows embeddable package from python.org | Runs the app | PSF licence |
| [pip](https://pip.pypa.io/), from bootstrap.pypa.io | Installs the packages above | MIT |

## Why the project is GPL

The app imports `pyrtlsdr` (GPL-3.0-or-later), drives `librtlsdr` (GPL-2.0-or-later) and runs a GPL build of ffmpeg. GPL-3.0-or-later for the project's own code is compatible with all three.

## Names

RTL-SDR, NVIDIA, CUDA, GeForce, ATSC and the station names in the documentation belong to their owners. This project is not affiliated with or endorsed by any of them.
