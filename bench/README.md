# bench: score components against a known right answer

`bench` runs public components (VAD first) on test sets with ground truth and scores
them. It answers questions such as: which VAD to put in front of your ASR, at which
threshold, and what it costs you on music, noise, silence and phone audio.

It is a tool that sits next to the package (`bench/`, not `src/`). Nothing in `paribus`
depends on it. It reads test sets as ordinary paribus manifests and calls components
through the same protocols paribus uses, so a VAD that scores well here is the exact
object paribus will run later.

Benchmarks:

- **VAD**: this page.
- **Audio taggers** (music, noise and speech scores): [tagger.md](tagger.md).
- **Language ID** (which language a clip is in, and where it switches): [lid.md](lid.md).
- **Speech recognition** (models, runtimes and where the language comes from): [asr.md](asr.md).
- **Feature packs** (what they say per stratum, how fast, cached): [features.md](features.md).
- **Signals** (rung-1 signals against gold, per stratum): [signals.md](signals.md).
- **Slice recovery** (which injected slices the search finds, which it invents): [recovery.md](recovery.md).

## Why

A VAD fails in two directions, and both are expensive:

- **It calls non-speech speech.** Music on hold, a fan, a noise floor reach the ASR, and
  the ASR invents words there. Those are hallucinations, and you pay for the audio.
- **It calls speech non-speech.** Quiet words, the start of a phrase after a pause, speech
  under music are cut off, and the transcript loses them.

Vendor numbers are measured on someone else's audio. `bench` measures on yours, or on
sets built from public speech by [`testsets`](../testsets/README.md), where every 10 ms
of every clip has a known answer. Every condition holds the same phrases (the sets are
paired), so a drop on `music_snr0` comes from the music, not from different phrases.

## Quick start

```bash
uv sync --extra vad --extra cpu      # Silero, WebRTC and a CPU build of torch
# On a GPU machine take the CUDA build instead: `--extra cu132` in place of `--extra cpu`.
python -m bench.vad \
  --manifest ~/.cache/paribus/testsets/t0-components/manifest.jsonl \
  --manifest ~/.cache/paribus/testsets/t0-long/manifest.jsonl \
  --grid bench/grids/vad-t0.yaml \
  --out ~/.cache/paribus/bench/vad-t0
```

Run it from the repository root, like `testsets`. `--manifest` repeats: each manifest
is one test set, named after its folder, and results are reported per set. The grid says
which VAD configs to compare. On a laptop CPU the T0 grid (6 configs over 6.3 hours of
audio) takes about 4 minutes.

The same run is a make target. Its variables pick other sets, another grid or another
data folder; results go to `$(DATA)/bench/<grid name>`:

```bash
make bench-vad                                    # the run above
make bench-vad SETS=t0-long GRID=my-grid.yaml     # your grid on one set
make bench-vad DATA=/data/paribus                 # sets and results in another folder
```

| Variable | Default | Meaning |
|---|---|---|
| `SETS` | `t0-components t0-long t0-stereo` | Folders under `$(DATA)/testsets`, one `--manifest` each |
| `GRID` | `bench/grids/vad-t0.yaml` | The grid file |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

The console shows the headline numbers per set, condition and VAD. The files in `--out`
hold everything; see [Read what you get](#5-read-what-you-get).

## How it works

```
manifests ──► each record: decode once, as it is ──► every VAD of the grid ──► score ──► files
              (own rate, all channels; skip          (only speech() is timed)   (10 ms frames)
               records with no speech_segments)
```

| File | Role |
|---|---|
| `src/paribus/components/vad/__init__.py` | The `Vad` protocol, the `register_vad` / `build_vad` registry and the settings of the built-in VADs. |
| `src/paribus/components/vad/silero.py`, `webrtc.py` | The built-in VADs: thin wrappers that pass settings through and convert the output. |
| `src/paribus/components/vad/scoring.py` | Scoring: truth and prediction as frame masks, compared frame by frame. |
| `bench/vad.py` | The runner: reads the grid and the manifests, runs every VAD on every clip, writes the results. |

### What counts as right

Truth is the record's `speech_segments`: spans in seconds where someone speaks. Both
truth and prediction are cut into 10 ms frames, and each frame is one of:

| | VAD says speech | VAD says non-speech |
|---|---|---|
| **truth is speech** | TP | FN (speech lost) |
| **truth is non-speech** | FP (false speech) | TN |

Truth covers the whole clip, not only the parts a corruption added. In a test set built
from LibriSpeech, the spans are forced word alignments, so the pauses the speaker made
are non-speech too. When music is mixed under the phrase, music in a pause between
sentences is still non-speech, and a VAD that fires there makes a real FP, exactly the
kind that feeds hallucinations.

Two corrections keep the score about the VAD rather than about the truth:

- **Short pauses are merged.** Word alignments mark 30-100 ms gaps between words. No VAD
  should cut there, so truth pauses shorter than `min_gap_ms` (250 ms) count as speech.
- **Edges have a collar.** Frames within `collar_ms` (50 ms) of a truth edge are not
  scored. Whether a word starts at 1.23 s or 1.25 s is a matter of alignment, not a VAD
  error.

### Two kinds of truth

`meta.speech_truth` in the manifest says how exact the spans are:

| Kind | Where it comes from | What is computed |
|---|---|---|
| `alignment` (the default) | Forced alignments, your own labels at word level | precision, recall, F1, false alarms |
| `utterance_bounds` | Only where an utterance starts and ends (FLEURS) | `recall_bounds` and false alarms |

With `utterance_bounds`, pauses inside the utterance are marked as speech. A VAD that
correctly says "silence" there looks like it lost speech, so `recall_bounds` is a lower
bound of the real recall, and precision is not reported at all. Outside the bounds (the
padding a test set added) the truth is exact, so false alarms are counted for both kinds.

### Clips without speech

A record with `speech_segments: []` has no speech at all: generated music, noise, a
noise floor, digital silence. On those clips recall means nothing. Instead you get the
**false-trigger rate** (the share of such clips where the VAD found any speech) and
**false-trigger seconds** (how much, on average). Their frames also count towards
precision and false alarms: speech found in pure music is wrong, and it is the error
that makes an ASR hallucinate.

### Rate, channels and timing

Every clip is decoded once, at its own sample rate and with all its channels, and every
VAD in the grid gets that same audio, the way your pipeline would hand it over. Nothing
upstream resamples or mixes it. A VAD whose model needs another rate (both built-ins run
their model at 16 kHz) resamples its own copy; the audio itself stays as it came, for
whatever runs after the VAD.

Channels are never mixed: averaging the two sides of a call mixes two speakers. A VAD
returns spans for each channel. What its spans are compared with depends on the record:

- **A record with `channel`** (a call with one speaker per channel, like `t0-stereo`)
  points at one channel of the file and carries that channel's own truth. The VAD gets
  only that channel and is scored against its speaker alone, so the other speaker leaking
  in (`bleed`) counts as false triggers, as it would in your pipeline.
- **A record without `channel`** has one truth for the whole file, so the score compares
  "speech on any channel" with it.

Either way, the per-channel spans are kept in `clips.jsonl`.

Only the `speech()` call is timed, so the RTF (VAD seconds per second of audio) includes
the VAD's own resampling but not decoding or loading the model. Silero runs on one CPU thread: its package pins
onnxruntime to one thread, which keeps the comparison with WebRTC fair.

## Making it yours

### 1. Run it on test sets someone else built

Any manifest made by `testsets` works as is: it has `speech_segments`, and its
`meta.condition` and `meta.speech_truth` give the rows and the kind of truth. Pass
the manifest with `--manifest`; the folder name becomes the set name in the results.
Records without `speech_segments` are skipped and counted in `run.json`.

### 2. Run it on your own audio

If you have audio from your own pipeline with speech labelled (from a labeling tool, or
from word timestamps you trust), write a manifest for it:

```jsonl
{"id": "call-0001", "audio": "calls/0001.wav", "speech_segments": [[0.42, 3.10], [3.85, 7.02]], "meta": {"condition": "support_line"}}
{"id": "call-0002", "audio": "calls/0002.wav", "speech_segments": [[0.10, 12.6]], "meta": {"condition": "support_line", "speech_truth": "utterance_bounds"}}
{"id": "hold-0001", "audio": "hold/0001.wav", "speech_segments": [], "meta": {"condition": "hold_music"}}
```

- `speech_segments` are spans in seconds. `[]` means "no speech here", which is a useful
  record, not an empty one: it measures false triggers.
- `meta.condition` is how rows are grouped. Use what matters to you (`support_line`,
  `hold_music`, `car`), or leave it out and look at the `all` rows.
- Add `"speech_truth": "utterance_bounds"` to records whose spans only mark where talking
  starts and ends, not every pause.
- Audio paths are relative to the manifest. Any format paribus decodes works (wav, flac,
  mp3, ogg, opus, m4a, webm, mkv, mp4), at any rate and channel count. The VADs get the
  audio as it is. A stereo call with one speaker per side is two records on the same file,
  each with `"channel": 0` or `1` and its own `speech_segments`. A file with several audio
  tracks is one record per track, each with `"track": k` and its own truth; a line that
  names no track is split into one record per track, and then cannot carry truth.

Every manifest field is described on `SampleRecord` in `src/paribus/engine/types.py`.

### 3. Use the built-in VADs and settings

A grid is a YAML file. Every entry of `vads` is the settings of one VAD; `type` picks
which, and `name` is its label in the results (it defaults to the type, so two entries
of one type need names).

```yaml
scoring: {frame_ms: 10, collar_ms: 50, min_gap_ms: 250}
vads:
  - {type: silero, name: silero-t0.5}
  - {type: silero, name: silero-t0.7-pad100, threshold: 0.7, speech_pad_ms: 100}
  - {type: webrtc, name: webrtc-a2}
```

**`silero`** ([Silero VAD v6](https://github.com/snakers4/silero-vad), MIT): a small
neural model, run as ONNX. The settings are passed to its `get_speech_timestamps` as they
are.

| Setting | Default | What it does |
|---|---|---|
| `threshold` | 0.5 | Speech probability above which a 32 ms window is speech. Lower finds more quiet speech and more false speech in noise. |
| `min_speech_ms` | 250 | Speech shorter than this is dropped. |
| `min_silence_ms` | 100 | Pauses shorter than this do not end a span. |
| `speech_pad_ms` | 30 | Each span is widened by this on both sides. |

**`webrtc`** (the WebRTC VAD, BSD): the classic lightweight detector, used as a baseline.
It judges fixed frames one by one and is used without smoothing or padding, so you see
the detector itself.

| Setting | Default | What it does |
|---|---|---|
| `aggressiveness` | 2 | 0 to 3: how eager it is to call a frame non-speech. |
| `frame_ms` | 30 | 10, 20 or 30 ms frames. |

**`scoring`** is the same for every VAD of a grid:

| Setting | Default | What it does |
|---|---|---|
| `frame_ms` | 10 | Frame length of the comparison. |
| `collar_ms` | 50 | Frames this close to a truth edge are not scored. Set 0 to score everything. |
| `min_gap_ms` | 250 | Truth pauses shorter than this count as speech. Set 0 to keep every pause. |

A typo in a key, a threshold outside (0, 1) or two VADs with one label fail when the grid
loads, before any model is built.

### 4. Add your own VAD

Your production VAD, a vendor's, or an idea of your own goes in your own file. You import
only from `paribus.components.vad`, and you do not touch its modules.

A VAD is any object with a `speech(audio)` method. It takes an `AudioData` exactly as
the pipeline has it (any rate, any number of channels) and returns one list of sorted
`(start, end)` spans in seconds per channel. Its settings are a subclass of `VadConfig`.
Here is a plain energy gate, in `my_vads.py` next to your grid:

```python
"""My own VADs for bench grids."""

from typing import Literal

import numpy as np
from pydantic import Field

from paribus.engine.audio import AudioData
from paribus.components.vad import (
    Span,
    VadConfig,
    frames_to_spans,
    per_channel,
    register_vad,
)


class EnergyConfig(VadConfig):
    """An energy gate: frames louder than `threshold_dbfs` are speech."""

    type: Literal["energy"] = "energy"
    threshold_dbfs: float = Field(default=-40.0, lt=0)
    frame_ms: int = Field(default=20, gt=0)


class EnergyVad:
    """Speech wherever a frame's RMS level is above the threshold."""

    sample_rate = 16000

    def __init__(self, config: EnergyConfig) -> None:
        """Keep the frame length in samples and the threshold as a linear level."""
        self._frame = self.sample_rate * config.frame_ms // 1000
        self._level = 10 ** (config.threshold_dbfs / 20)

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the loud runs of every channel, on a 16 kHz copy of the audio."""
        return per_channel(audio, self.sample_rate, self._channel)

    def _channel(self, samples: np.ndarray) -> list[Span]:
        """Return runs of loud frames of one channel as spans in seconds."""
        count = len(samples) // self._frame
        frames = samples[: count * self._frame].reshape(count, self._frame)
        loud = np.sqrt(np.mean(frames**2, axis=1)) > self._level
        edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(int), [0]])))
        runs = zip(edges[::2] * self._frame, edges[1::2] * self._frame, strict=True)
        return frames_to_spans(runs, self.sample_rate)


register_vad("energy", EnergyConfig, EnergyVad)
```

Then name the module in the grid and list the VAD like a built-in one:

```yaml
plugins: [my_vads]           # imported before the VADs are built
vads:
  - {type: silero, name: silero-t0.5}
  - {type: energy, name: energy-40}
  - {type: energy, name: energy-30, threshold_dbfs: -30}
```

Your part of the contract:

- **Settings are pydantic fields** with bounds, so a bad grid fails at load time.
  `type` is a `Literal` with your type's name and a default, the way the built-ins do it.
- **`speech()` gets the audio as it is** and must not change it. `audio.samples` is
  float32 in [-1, 1], shaped (channels, frames), at `audio.sample_rate`. Return one list
  of spans per channel, in seconds from the start, sorted and not overlapping; mono audio
  gives a list with one entry.
- **Never mix channels.** Use `per_channel(audio, rate, detect)`: it resamples a copy to
  the rate your model needs (once, every channel kept) and calls `detect` with one
  channel at a time, shaped `(frames,)`. If your model reports frame or sample positions,
  convert them with `frames_to_spans(pairs, sample_rate)`, which does not round.
- **Load heavy things in `__init__`,** not in `speech()`: the timer runs around
  `speech()`, and a model loaded there would count against your RTF on every clip.
- **Import heavy libraries lazily** if you want the grid to load without them. The
  built-ins do it: the module with the model is imported inside the factory you pass to
  `register_vad`, and a missing package gives an install hint instead of a traceback.
- **Keep the signal logic testable.** A function like the run detection above can be
  tested on a hand-made array, without a model.

A plugin is found on `sys.path` or in the grid's folder. A type that is already
registered (`silero`, or another plugin's) is an error, so a plugin cannot silently
replace a VAD. A plugin is ordinary Python and runs when the grid loads, so only use
grids whose plugins you trust.

### 5. Read what you get

`--out` holds three files.

**`summary.csv`**: one row per set, condition and VAD, plus a row with condition `all`
per set and VAD. An empty cell means "no basis for it in this group", which is not the
same as 0: a group of music-only clips has no recall, and a group of FLEURS clips has no
precision.

| Column | Meaning | Good is |
|---|---|---|
| `clips`, `audio_seconds` | Size of the group | |
| `precision` | Of the frames the VAD called speech, the share that is speech (alignment truth only) | high |
| `recall` | Of the speech frames, the share the VAD found (alignment truth only) | high |
| `f1` | Harmonic mean of the two | high |
| `recall_bounds` | Recall on `utterance_bounds` truth; a lower bound | high |
| `false_alarm_rate` | Of the non-speech frames, the share called speech | low |
| `false_trigger_rate` | Of the clips without speech, the share where the VAD found any | low |
| `false_trigger_seconds` | Mean seconds of "speech" found in a clip without speech | low |
| `ratio_error` | Mean difference between the speech share the VAD sees and the true one | low |
| `rtf` | Seconds of VAD time per second of audio; 0.003 means about 300x real time | low |

Frame counts are pooled over the group, so a 3-minute clip weighs more than a 3-second
one. The metrics are about seconds of audio, not about files.

How to read it for a VAD in front of an ASR:

- **Hallucinations on silence and music** come from `false_trigger_rate` on the `only_*`
  conditions and from `precision` under `music_*` and `noise_*`.
- **Lost words** come from `recall` under hard conditions (`music_snr0`, `noise_snr0`,
  `quiet`, `telephone`).
- **Billed audio** follows the predicted speech share: a VAD with a low `ratio_error`
  sends about as much audio to the ASR as there really is speech.
- **Thresholds trade these against each other.** Compare rows of one VAD at several
  settings, on the conditions that look like your traffic.

**`clips.jsonl`**: one line per clip and VAD, with the set, record id, condition, VAD
label, the predicted `speech` spans (a list per channel) and the clip's frame counts (`tp`, `fp`, `fn`, `tn`),
speech ratios, duration and elapsed time. Because the predicted spans are stored, you can
score them again with other settings (another collar, or truth with `min_gap_ms: 0`)
using `score_clip` and `summarize` from `paribus.components.vad.scoring`, without
running any model again. It is also the place to find the worst clips, for example the
music clips with the most false speech, and listen to them.

**`run.json`**: what produced the results. The grid, the absolute manifest paths, the
number of scored and skipped records, the git commit, the versions of the packages that
decide the numbers (silero-vad, onnxruntime, webrtcvad-wheels, torch, numpy, soxr, av),
Python and the machine. Keep it with any number you quote.

## Shipped grids

| Grid | Compares |
|---|---|
| `grids/vad-t0.yaml` | Silero at thresholds 0.3, 0.5 and 0.7 against WebRTC at aggressiveness 1, 2 and 3. |
