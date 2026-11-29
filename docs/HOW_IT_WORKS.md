# How it works

How one RTL-SDR that hears 3.2 MHz shows a TV channel that is 6 MHz wide.

## The problem in one picture

An ATSC 1.0 station fills 5.38 MHz of its 6 MHz channel. It sends 10.76 million symbols a second. Each symbol is one of 8 levels.

The dongle delivers 3.2 million samples a second. Each sample is two numbers (I and Q), so 6.4 million numbers a second.

**6.4 million measurements a second, 10.76 million unknowns a second.** As plain equations this cannot be solved. That is why the usual answer is "an RTL-SDR cannot receive ATSC".

Two facts change the answer:

1. **Nothing has to be missing from the capture.** Normally the dongle filters away everything outside its 3.2 MHz. The app opens those filters, in the tuner and in the chip. The parts of the signal outside the 3.2 MHz then fold back in, on top of the middle. All 5.38 MHz is in the samples, with most of it overlapping.
2. **The unknowns are not free.** A symbol is one of only 8 levels, and the station's own error-protection code (the trellis code) allows only 4 of those 8 levels at each step, depending on what came before. A sequence that is allowed and explains the samples is almost certainly the one that was sent.

So the job is a search: find the allowed symbol sequence that best explains the overlapped samples. The search is heavy, and a graphics card does it.

```
   what the station sends (5.38 MHz)

   |<----- A ----->|<-- middle -->|<----- B ----->|
 -2.69           -1.6    0      +1.6            +2.69  MHz from the channel centre
   ^ pilot

   what the dongle delivers (3.2 MHz)

                   |  B  | middle |  A  |
                   |  +  |        |  +  |      A lands on the right part, B on the left part.
                   | mid |        | mid |      About 1 MHz in the centre stays clean, the
                 -1.6                  +1.6    rest carries two layers at once.
```

The price: a normal TV needs a signal about 15 dB above the noise. This receiver needs about 25 dB. It only works on strong stations.

## The chain

```
antenna -> RTL-SDR -> capture worker -> front end -> GPU decoder -> error correction -> ffmpeg -> browser
                      (USB, no gaps)    (processor)  (graphics card)  (processor)       (processor)
```

Every stage has its own thread or process and they all run at the same time.

### 1. Capture

`app/atsc_radio.py` is the only code that talks to the dongle. It keeps one dongle open and streaming at 3.2 MS/s into memory.

- **Wide tuner filter (5 MHz)** so the outer parts of the channel reach the chip.
- **A custom filter in the dongle's chip** (`k36`). The chip's own filter exists to stop folding: it cuts everything beyond 1.6 MHz from the centre by 20 to 40 dB. The app loads 16 numbers of its own that let the whole channel through (about 6 dB down at the channel's edge). This is the switch that turns the fold on.
- **Digital gain x1.6** in that same filter. The chip rounds every sample to 8 bits. At the levels where the tuner is still clean, the signal only used about a third of that range and the rounding itself was costing 1.2 to 1.6 dB. Scaling the filter up uses more of the range before the rounding happens.
- **Level control.** Too little tuner gain wastes sample range. Too much and the tuner distorts the signal, and the usual signal number does not show it. The app keeps the level just under a ceiling by moving the tuner's IF gain one step at a time while a channel plays.
- **No lost samples.** On Windows the dongle drops 188 bytes whenever the hand-over from one USB read to the next is late. The worker switches the USB pipe to a mode where 16 reads are always queued at the controller, so there is no hand-over.

Only settings that live in the chips' working registers are used. Nothing is written to the dongle's memory; closing it puts everything back.

### 2. Front end (`Stream3` in `app/fold3.py`)

Turns raw samples into "field jobs" the decoder can work on.

A station sends its data in **fields**: 313 segments of 832 symbols, 24.2 ms long, 41.3 fields a second. The first segment of every field is a fixed pattern every receiver knows (the field sync). The station also adds a small constant tone, the **pilot**.

- **Pilot.** In the folded capture the pilot shows up at about +511 kHz. The front end mixes it down to zero and tracks its frequency continuously, because the dongle's oscillator drifts for minutes after it starts.
- **Carrier phase** comes from the pilot averaged over 41 ms. An early version averaged over 0.64 ms and lost 4 dB to that alone.
- **Field syncs** are located to about 0.002 of a sample. An early version used a 0.05-sample grid and lost up to 6.5 dB.
- **Channel model.** Because the field sync is known, comparing what arrived with what was sent gives the channel's response: the folding, the filters, and every echo in the room. The model is refitted every 4 fields from the syncs around it, because an indoor channel changes when somebody walks past the antenna.
- **Noise whitening.** The noise is not equally strong across the 3.2 MHz. A short filter flattens it, worth 0.7 to 0.9 dB.

### 3. Decoder (`Device3` in `app/fold3.py`, kernels in `app/fold3.cu`)

One field at a time, many fields in parallel.

**Step 1: build the model.** Known symbols and the pilot are subtracted. The rest is rearranged (matched filter, a banded matrix, a Cholesky factorization) into a form where each incoming number depends only on the current symbol and the hundred or so before it. Engineers call this an MMSE decision-feedback model. In plain words: once you have decided the past symbols, you can subtract their effect and look at the next one almost on its own.

**Step 2: search.** "Once you have decided the past symbols" is the catch: decide one wrong and everything after it goes wrong. So the decoder does not decide. It carries **64 candidate histories** side by side. At every symbol, each candidate is extended by every level the trellis code allows, each extension is scored by how well it explains the sample, and the best 64 survive (the M-algorithm, a beam search). ATSC runs 12 trellis encoders in rotation, so the search tracks 12 code states per candidate.

An exact search (what a normal receiver's Viterbi decoder does) would have to keep every combination of the overlapping symbols. With this much overlap that is an astronomical number. Keeping 64 good ones is what makes the problem fit on a graphics card.

**Step 3: recover.** A burst of interference can push the true history out of the 64. The decoder notices (the scores go bad) and has several ways back: restart with a wider search, start from the previous field's end state, or decode the field **backward from its far end** and join the two halves where they meet.

On the test computer's graphics card 144 fields are in work at once, each field has up to 6 seconds to finish, and the whole decoder runs at 2.2 to 4.3 times real time.

The same source file also builds as a plain C library (`fold3.dll`) for computers without an NVIDIA card. It gives identical results, far slower than real time, so on those computers you record a channel and it is decoded afterwards.

### 4. Error correction (`RS3`)

The standard ATSC steps, as in any TV: de-interleave, Reed-Solomon (207,187), which repairs up to 10 wrong bytes in every packet, and de-randomize. Segments the search lost track of are passed on marked as unknown, which lets Reed-Solomon repair more of them.

Out comes the station's own MPEG transport stream, 19.39 Mbit/s, with every sub-channel in it. A packet either passes Reed-Solomon or is dropped, which is how the app can say "100.0 % of packets OK".

### 5. Picture

- A pacer releases the stream at a steady rate, a few seconds behind the antenna, so a field that needed a slow recovery does not show as a stutter. The delay each channel needed is remembered.
- ffmpeg converts the chosen program (MPEG-2 video, AC-3 sound) to H.264 and AAC in one-second pieces. Interlaced stations are shown as their two fields, 59.94 pictures a second; 720p stations are passed on as they come.
- The page plays the pieces with hls.js. Closed captions ride along inside the video.

The raw transport stream is also served at `http://127.0.0.1:8765/live/stream.ts` for VLC.

### 6. Tuning

The first start scans RF channels 7 to 36 for a pilot, then measures each station that is strong enough: tuner oscillator above or below the channel (it decides which neighbouring channel leaks in), which IF gain step, and a real decode to count packets. The best setting per channel is saved.

## Why 25 dB and not 15

In the folded capture most frequencies carry two layers of the signal at once. To tell two layers apart, the noise has to be further below them than it has to be for one. The 8-bit samples, the dongle's own noise and its filters take a little more.

A rough information-theory estimate puts the limit for *any* decoder of this folded capture near 18 to 20 dB. This one needs about 25. There is room left, but not 10 dB of it.

## What was tried and did not work

- **Hopping one tuner across the channel** and stitching the pieces. Symbols last 93 nanoseconds; a tuner needs milliseconds to move. The pieces are from different moments and cannot be joined.
- **A full search on the processor.** The first decode that worked took 72 minutes for 2.06 seconds of TV.
- **The graphics card's video encoder (NVENC) for the live picture.** With the card also encoding, the dongle lost samples every few seconds and the decoder slowed down. The processor encodes instead.
- **Slowing playback by 5 to 10 % when the buffer ran low.** It hid stutters and made the sound noticeably wrong.
- **More tuner gain.** Above a certain level the tuner distorts, and the signal number does not show it.

## Numbers from the test setup

RTL-SDR Blog V3, indoor antenna, version 1.0:

| Station | Signal | Packets OK |
|---|---|---|
| A (1080i) | 28.9 dB | 100 % |
| B (720p) | 28.7 dB | 100 % |
| C (1080i) | 27.6 dB | 100 % |
| D | 24.7 dB | 0 % |
| E | 23.8 dB | 0 % |
| F | 22.8 dB | 2 % |

The step from 0 % to 100 % happens within about 2 dB. That is how digital TV behaves, and it is why every tenth of a dB in the front end mattered.
