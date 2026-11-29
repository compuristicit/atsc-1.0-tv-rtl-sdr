# Changelog

## 1.0

First public release.

- Live ATSC 1.0 TV in the browser from one RTL-SDR, decoded on an NVIDIA graphics card (on the processor without one: record, then decode).
- The station's own picture size and rate (1080i as 59.94 pictures a second, 720p as it comes), every sub-channel, closed captions.
- Recordings: the raw samples, one transport stream with every program, one MP4 and one caption file per program.
- Tuning that finds the channels and saves the best tuner setting for each one.
- `Setup.bat` downloads its own Python and the packages into the folder (nothing to install first) and makes the Start file. Test and measurement tools are in `Supplemental`.
