# ATSC 1.0 TV RTL-SDR

Watch over-the-air digital TV (ATSC 1.0, the 8VSB system used in North America) live in a browser, with **one stock RTL-SDR dongle** and an **NVIDIA graphics card**. No NVIDIA card? It still works on the processor: record a channel, and it is decoded afterwards.

An ATSC channel is 6 MHz wide. An RTL-SDR can deliver about 3.2 MHz. This app samples the channel at 3.2 MS/s anyway, lets the parts that do not fit fold back onto the part that does, and has the graphics card work out which transmitted symbols explain what arrived. No hardware changes, no second dongle, no amplifier.

- Live picture and sound in the browser at the station's own size and rate (1080i shown as 59.94 pictures a second, 720p as it comes)
- Every sub-channel of the station (7.1, 7.2, ...), closed captions
- Recordings: the raw samples, one transport stream with every program, one MP4 and one caption file per program
- A tuning step that finds your channels and the best tuner setting for each one
- Nothing is written to the dongle. Every setting is one that is gone when the dongle is unplugged or closed.

Version 1.0. Windows 10/11, 64-bit.

## What to expect

This has been run on **one computer, one dongle and one antenna**. Read these numbers as that one result, not as a promise.

| | |
|---|---|
| Tested dongle | RTL-SDR Blog V3 (R820T2/R860 tuner) |
| Channels received there | 3 stations carrying 19 programs, 100 % of packets decoded |
| Signal needed | about 25 dB as measured through the dongle (a normal TV needs about 15 dB) |
| Not received there | every station under about 25 dB |
| Decoder speed | 2.2 to 4.3 times real time on the test computer's graphics card |
| Delay behind the antenna | 7 to 12 seconds |
| Channel change | about 20 seconds to the first picture |
| First start | tuning takes about 6 minutes, once |

It only works on **strong, clean signals**. The folding costs about 10 dB compared with a real TV tuner. A station a normal TV shows without trouble can be out of reach here.

Without an NVIDIA card the decoder falls back to the processor, which is far slower than real time: record first, decode afterwards, and wait.

Only ATSC 1.0 stations can be shown.

## What you need

1. An RTL-SDR dongle. Only the RTL-SDR Blog V3 has been tested. The tuning needs the tuner-control calls of a current `librtlsdr` (the one this setup installs has them).
2. The dongle's WinUSB driver, installed once with [Zadig](https://zadig.akeo.ie/) (the usual RTL-SDR setup).
3. For live TV: an NVIDIA graphics card with a current driver. The setup installs CUDA 13 packages, so the card and driver must be supported by CUDA 13. 4 GB of graphics memory or more.

   **No NVIDIA card:** the decoder runs on the processor instead; the app picks it by itself. That is far slower than real time, so instead of watching live you record a channel and the app decodes the recording afterwards into videos. Setup still downloads the GPU packages, and the GPU lines in the setup check say FAIL. This mode has only been tried on a computer that also has an NVIDIA card.
4. Windows 10 or 11, 64-bit, and an internet connection for the setup. Nothing else needs to be installed first: setup brings its own Python.
5. About 2 GB of free disk space for the packages, plus room for recordings (0.4 GB a minute).
6. An antenna, and a strong signal.

## Install

1. Download this repository (green **Code** button > **Download ZIP**) and unpack it, or `git clone` it. Do not put it under `Program Files`: the app writes its settings and recordings next to itself.
2. Double-click **`Setup.bat`**. It downloads its own copy of Python 3.12 from python.org into the `runtime` folder (checked against python.org's published checksum), then the packages listed in `requirements.txt` (several hundred MB). Nothing is installed outside this folder, it does not need administrator rights, and any Python already on the computer is left alone. At the end it runs the setup check.
3. Double-click **`Start ATSC 1.0 TV RTL-SDR.bat`**, which setup made next to `Setup.bat`. The browser opens `http://127.0.0.1:8765`.
4. The first start asks you to **Tune**. It scans every channel and takes about 6 minutes. Then click a channel.

Close the black window to quit. The dongle is closed and is back at its defaults the next time anything opens it.

To remove the app, delete the folder.

## The files you double-click

In the main folder:

| File | What it does |
|---|---|
| `Setup.bat` | One-time setup: its own Python and the packages, in `runtime\`. Makes the Start file when it is done |
| `Start ATSC 1.0 TV RTL-SDR.bat` | Starts the app (made by `Setup.bat`) |

In the `Supplemental` folder, tools you run separately when you need them. They use the app in the main folder and write their results there:

| File | What it does |
|---|---|
| `Check setup.bat` | Tests every part; on the GPU it decodes a stored field of real signal and measures the decoder speed (41.3 fields a second is real time) |
| `Tune IF gain.bat` | Measures every IF gain step of the tuner on the channel watched last |
| `Range test.bat` | Measures how much of the 8-bit sample range the signal uses and what more digital gain gives (about 12 minutes) |
| `Floor test.bat` | Measures what the decoder and tuner can still give on a weak channel (about 10 minutes) |
| `Profile GPU.bat` | For developers: profiles the GPU kernels. Needs NVIDIA Nsight Compute and administrator rights |

Close the app before running a test: only one program can use the dongle at a time.

## Settings

**Advanced settings** is at the bottom of the page. The ones that matter:

- **Picture**: full size at the full rate (default), full size at half rate, full size encoded by the graphics card, or a lighter 720-line picture. The app steps down by itself for the session if the full picture costs reception.
- **Digital gain** (default x1.6): gain inside the dongle's chip, before it rounds its samples to 8 bits. Worth 1.2 to 1.6 dB on the tested dongle.
- **Level ceiling** (default 32 at digital gain x1.6): the highest sample level the app allows. Above it the tested dongle distorts the signal although the signal number still looks fine. The app moves the tuner's IF gain a step up or down while a channel plays to stay just under it.

Settings and what tuning measured are in `data\settings.json`. Delete that file to start over.

## How it works

Short version:

1. **Capture.** The dongle is tuned to the middle of the channel. Sampling at 3.2 MS/s keeps the middle 3.2 MHz and folds the outer 1.4 MHz on each side back onto it. The filters that normally prevent this, in the tuner and in the dongle's chip, are opened on purpose.
2. **Front end** (processor). Finds the pilot, removes the carrier, finds the field sync that the station sends 41.3 times a second, times it to about 0.002 samples, and uses that known sequence to measure the channel, echoes included.
3. **Decoder** (graphics card). For each field it builds a model of what the folded, echoed, noisy signal should look like for any symbol sequence, then searches for the sequence the station's own trellis code allows that fits best. It keeps the best 64 candidates at each step, and decodes many fields at once.
4. **Error correction.** De-interleaving, Reed-Solomon, de-randomizing: the standard ATSC steps. Out comes the station's MPEG transport stream, bit for bit.
5. **Picture.** ffmpeg turns the stream into one-second pieces the browser plays.

The long version, with the numbers and the dead ends, is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Source layout

```
app/atsc_tv_app.py   the app: web server, tuning, live TV, recordings
app/atsc_radio.py    capture worker (the only code that talks to the dongle)
app/fold3.py         front end and decoder driver
app/fold3.cu         decoder kernels: one source for the GPU (compiled at start by NVRTC) and the CPU library
app/fold3.dll        the CPU build of fold3.cu (see docs/BUILDING.md)
app/atsc_dec.py      ATSC building blocks: sync patterns, trellis, interleaver, Reed-Solomon, randomizer
app/ts_tools.py      transport-stream helpers and the ffmpeg command lines
app/hw.py            hardware check
app/web/             the page (index.html) and the hls.js player
app/selfcheck.py, tune_gain.py, range_test.py, floor_test.py, profile_gpu.py   the tools the Supplemental scripts run
app/make_launcher.py writes the Start file (Setup.bat runs it)
app/debug_decoder.py for developers: pins a GPU decoder crash to a source line. Needs NVIDIA's compute-sanitizer
                     (from the CUDA Toolkit) copied to tools\sanitizer; it is not part of this repository
app/atsc_gpu.py      the earlier decoder, kept for reference; the app does not use it
```

`CHANGELOG.md` lists the changes.

## Use

Receiving free over-the-air broadcasts for your own viewing is what an antenna is for. The programs are still their owners' property: do not redistribute recordings.

## Licence

Copyright (C) 2026 Compuristic

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See [LICENSE](LICENSE) for the full text.

The packages `Setup.bat` downloads have their own licences: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
