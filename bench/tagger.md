# bench: audio taggers

`bench.tagger` checks whether an audio tagger notices music or noise that a test set
added on purpose, how quietly it may be added before the tagger misses it, and whether
the tagger takes one for the other. It answers which tagger to use for features like
`music_prob` and `noise_prob`, and with which settings.

The [VAD guide](README.md) explains what `bench` is and why it exists; this page assumes
it.

## What it can and cannot tell you

A tagger is judged only on corruption that is known. A test set built by
[`testsets`](../testsets/README.md) records the background it mixed into each clip
(`background_id` in the clip's meta), and that is the only truth used:

- **Music or noise mixed under speech** is compared with the same phrase without it (the
  `clean` condition, same `source_id`, same channel). The question is whether the score
  of the added group rose. Whatever the source recording already had (a hum, a room) is in
  both versions, so it cancels out.
- **A clip that is only background** (`only_music`, `only_noise`) has nothing to compare
  with, so its score is held to a threshold. That is fair there: the clip holds nothing
  but that background.

What it does **not** do is score clips nobody corrupted. A high noise score on an
untouched recording may be real noise in it, and on your own data that is exactly what
you want the tagger to find. So there are no "false positives on clean audio" here, and
no precision: those can only be judged on real data, by whether filtering on the score
removes the errors you care about. A set without any known background (a plain `clean`
build, or your own unlabelled audio) is refused with an error instead of producing
numbers that mean nothing.

## Quick start

```bash
uv sync --extra tagger --extra cpu   # transformers and a CPU build of torch
make bench-tagger
```

which runs:

```bash
python -m bench.tagger \
  --manifest ~/.cache/paribus/testsets/t0-components/manifest.jsonl \
  --manifest ~/.cache/paribus/testsets/t0-long/manifest.jsonl \
  --manifest ~/.cache/paribus/testsets/t0-stereo/manifest.jsonl \
  --grid bench/grids/tagger-t0.yaml \
  --out ~/.cache/paribus/bench/tagger-t0
```

The first run downloads the models: EfficientAT `mn10_as` (20 MB, from its author's
GitHub release) and AST (350 MB, from Hugging Face). Both are cached.

| Variable | Default | Meaning |
|---|---|---|
| `SETS` | `t0-components t0-long t0-stereo` | Folders under `$(DATA)/testsets`, one `--manifest` each |
| `TAGGER_GRID` | `bench/grids/tagger-t0.yaml` | The grid file |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

Only clips that can be judged are run: the `clean` baseline and the clips with a known
background. `telephone`, `opus12k` and other conditions without a background are
skipped, and their count is in `run.json`.

## How it works

```
manifest ──► keep clean + clips with a background ──► every tagger: tags()
             (decoded once, own rate, all channels)    (only this is timed)
                                                              │
         summary.csv ◄── pair each clip with its clean phrase ◄┘
```

A tagger scores 10-second windows (the length both built-in models were trained on) and
gives a probability for each of AudioSet's 527 classes. Those become a few **groups**:
a group's score in a window is its most likely class (a window with a guitar is music,
however unlikely "Pop music" is), and the windows of a clip are pooled by `max` (a short
jingle in a long call counts) or `mean` (how much of the call has it). The bench runs each
model once, keeps the window scores, and pools them every way the grid's `pools` lists
(default `[max, mean]`), so one tagger gives a summary row per pool. The shipped groups
are `music` (156 classes, singing included), `noise` (320 classes: things, nature,
animals, channel and background sounds, body sounds other than the voice) and `speech` (8). They are in
`src/paribus/components/tagger/audioset_groups.yaml`, with how they were built.

Channels are never mixed. A record that names a `channel` (one side of a call in
`t0-stereo`) is tagged on that channel and compared with that side's clean version. A
record without one has one truth for the whole file, so its channels are combined by
taking each group's highest score: "heard on any channel".

For every judged clip, with `margin` and `threshold` from the grid:

| | Mixed under speech (paired) | Background only |
|---|---|---|
| **found** | the added group's score rose by more than `margin` | it reached `threshold` |
| **confused** | another truth group's score rose by more than `margin` | another reached `threshold` |
| **rise** | added group's score minus the clean phrase's | (none) |

## Making it yours

### 1. Run it on test sets someone else built

Any manifest made by `testsets` with backgrounds works. The grid's `truth` maps the
sources of their backgrounds (the part of `background_id` before `/`) to groups:

```yaml
truth:
  music: [musan_music, my_hold_music]
  noise: [musan_noise]
```

A background whose source is in no group is an error, not a clip silently counted as
"nothing added". If the set's untouched condition is not called `clean`, set
`scoring: {baseline: <its name>}`.

### 2. Run it on your own audio

Your own recordings carry no known corruption, so they cannot be scored as they are.
Make them a test set: give `testsets` your audio as the speech input and your own
backgrounds (your hold music, your office noise) as backgrounds, with a `clean`
condition and the mixes you care about. The result tells you whether the tagger hears
*your* kind of music under *your* kind of speech. See the testsets guide, "Add your own
data".

### 3. Use the built-in taggers and settings

| Type | Model | Settings |
|---|---|---|
| `efficientat` | EfficientAT `mn10_as` (MobileNetV3 distilled from transformers, 0.471 mAP on AudioSet), 32 kHz | `width` (must match the weights), `weights_url`, `sha256`, `batch_size`, `threads` |
| `ast` | Audio Spectrogram Transformer, `MIT/ast-finetuned-audioset-10-10-0.4593` (0.459 mAP), 16 kHz | `model`, `revision` (pin a commit sha), `batch_size`, `threads` |

Every tagger also takes `name` (its label in the results), `groups`, `window_s`
(default 10) and `pool` (`max` or `mean`, what `tags()` returns outside the bench; the
bench pools by the grid's `pools` instead). `threads` defaults to 1, so speeds compare
fairly with the single-threaded VADs; raise it to see the speed on more cores, and the
summary shows it next to `rtf`. The EfficientAT network is an adapted copy of the
author's code (`src/paribus/components/tagger/vendor/efficientat`, MIT; its `NOTICE.md`
says what changed); its weights are downloaded and checked against `sha256`.

Your own groups need no code. Any AudioSet class name works, and a misspelled one fails
at once:

```yaml
taggers:
  - name: efficientat-phone
    type: efficientat
    groups:
      music: [Music, Background music, "Jingle (music)"]
      noise: [Noise, Static, Hum]
      phone_tones: [Dial tone, Busy signal, "Telephone dialing, DTMF", "Beep, bleep"]
```

A group in `truth` must be one of every tagger's groups; the run says which tagger lacks
which group.

### 4. Add your own tagger

Your own model goes in your own file, next to the grid. You import only from
`paribus.components.tagger`. A tagger needs `labels` (its class names, in output
order), `tags(audio)` (pooled scores) and `window_scores(audio)` (the scores per window,
which the bench pools itself); `tag_channels` and `window_channels` do the resampling,
windows and groups, so you only write `classify`: windows shaped `(windows, frames)` in,
probabilities shaped `(windows, classes)` out. Here is a toy one in `my_taggers.py`
that calls loud windows music:

```python
"""My own taggers for bench grids."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import Field

from paribus.engine.audio import AudioData
from paribus.components.tagger import (
    Probs,
    TaggerConfig,
    Tags,
    WindowScores,
    register_tagger,
    tag_channels,
    window_channels,
)


class LoudConfig(TaggerConfig):
    """A level meter: windows louder than `music_dbfs` are music."""

    type: Literal["loud"] = "loud"
    groups: dict[str, list[str]] = Field(
        default_factory=lambda: {"music": ["Loud"], "noise": ["Quiet"]}
    )
    music_dbfs: float = Field(default=-20.0, lt=0)


class LoudTagger:
    """Music wherever a window's RMS level is above the threshold."""

    sample_rate = 16000

    def __init__(self, config: LoudConfig) -> None:
        """Keep the config and the threshold as a linear level."""
        self._config = config
        self._level = 10 ** (config.music_dbfs / 20)

    @property
    def labels(self) -> Sequence[str]:
        """The two classes `classify` scores, in its output order."""
        return ["Loud", "Quiet"]

    def tags(self, audio: AudioData) -> list[Tags]:
        """Score every channel, on a 16 kHz copy of the audio."""
        return tag_channels(audio, self.sample_rate, self._classify, self.labels, self._config)

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """The same scores per window, before pooling."""
        return window_channels(audio, self.sample_rate, self._classify, self.labels, self._config)

    def _classify(self, windows: np.ndarray) -> Probs:
        """One row per window: (loud, quiet) as 0 or 1."""
        loud = np.sqrt(np.mean(windows**2, axis=1)) > self._level
        return np.stack([loud, ~loud], axis=1).astype(np.float32)


register_tagger("loud", LoudConfig, LoudTagger)
```

Then name the module in the grid and list the tagger like a built-in one:

```yaml
plugins: [my_taggers]        # imported before the taggers are built
truth: {music: [musan_music], noise: [musan_noise]}
taggers:
  - {type: efficientat, name: efficientat-mn10}
  - {type: loud, name: loud-20}
```

Your part of the contract:

- **Settings are pydantic fields** with bounds, and `type` is a `Literal` with a default,
  so a bad grid fails at load time.
- **`tags()` gets the audio as it is** and must not change it: float32 in [-1, 1],
  shaped (channels, frames), at `audio.sample_rate`. Return one dict per channel with a
  score in [0, 1] for every group. `tag_channels` does this for you and never mixes
  channels.
- **Scores are independent per class.** AudioSet is multi-label (speech and music at
  once), so a model's logits go through a sigmoid, not a softmax.
- **`window_scores()` is `tags()` before pooling:** per channel, a list of window scores
  for every group. The bench times and pools only this one.
- **Load the model in `__init__`,** not in `window_scores()`: only that call is timed.
- **Import heavy libraries lazily** if the grid should load without them: import the
  model's module inside the factory you pass to `register_tagger`, as the built-ins do.

A plugin is found on `sys.path` or in the grid's folder. A type that is already
registered is an error, so a plugin cannot silently replace a tagger. A plugin is
ordinary Python and runs when the grid loads, so only use grids whose plugins you trust.

### 5. Read what you get

`--out` holds three files.

**`summary.csv`**: one row per set, condition, tagger, pool and added group (`target`),
plus `all` rows per set, tagger, pool and group. An empty cell means there is no basis for it
(background-only clips have no rise).

| Column | Meaning |
|---|---|
| `clips` | Corrupted clips judged |
| `paired` | Of them, those compared with their clean phrase |
| `win_rate` | Share of paired clips whose added group's score rose at all. Needs no margin |
| `mean_rise` | Mean rise of that score over the clean phrase |
| `found_rate` | Share of clips where the background was found (see the table above) |
| `confused_rate` | Share of clips where it was taken for another group |
| `rtf` | Seconds of `window_scores()` per second of audio, over every clip run in that group; the same for every pool, since the model ran once |
| `threads` | The tagger's `threads`, so an `rtf` is read with the cores it used |

Read the SNR conditions as a curve: `found_rate` on `music_snr20`, `music_snr10` and
`music_snr0` says how quiet music under speech may be before the tagger stops noticing.

**`clips.jsonl`**: one line per clip and tagger, with the group scores of every window
per channel (`windows`), the added group and the time taken. It holds what is needed to
rescore with another `margin`, `threshold`, pooling or way of combining channels without
running the models again.

**`run.json`**: the grid, the manifests, how many records were not needed, how many
corrupted clips had no clean phrase to pair with (`unpaired`, left out rather than
guessed), the assumption above in words, the git sha, package versions and the machine.

### 6. Find out why a group is missed

`bench.tagger` says how often `noise` is found; `bench.tagger_classes` says what the
tagger heard instead. It takes the same grid and sets, runs only the baseline and the
clips whose background belongs to `--target` (default `noise`), and adds to every tagger
one group per model class (`class:Dog` is just `Dog`), so every class's score comes out
of the same `window_scores`. The model is loaded twice (once to read its class names).

```bash
make bench-tagger-classes          # out: $(DATA)/bench/tagger-t0-classes
```

Each clip is judged as above, with the grid's first pool, and each class gets a
**signal** on it: its rise over the same phrase without the background, or its score
itself on a background-only clip.

- **`classes.csv`**: per tagger and class that was among a clip's `--top` (default 3)
  strongest signals at least once: the `group` the class is in (empty: in none),
  `mean_signal`, and `top_in_missed` / `top_in_found`, the share of missed and found
  clips where it was among the strongest. A class high in `top_in_missed` that is in no
  group, or in the wrong one, is a gap in the groups.
- **`backgrounds.csv`**: per tagger and background file: the conditions it was in, its
  `found_rate` and its strongest classes. A file missed at every SNR that raises nothing
  much is a problem of the test set (near-silent, or not noise), not of the tagger.
- **`run.json`**: grid, target, pool, counts (`judged`, `unpaired`, `not_run`), code
  and machine.

## What the runs found

On the T0 sets (MUSAN music and noise under LibriSpeech-style speech), see `make
bench-tagger` and `make bench-tagger-classes`:

- **Music is easy** for both taggers, even at SNR 20 (found 0.96-0.98).
- **Noise is weak** for both: about half of the noise under speech is found, and 35-40%
  of noise-alone clips reach the threshold. Per class, the misses are mostly classes
  already in `noise` (vehicle, zipper, tapping, keyboard, beeps) rising by 0.01-0.05,
  below the margin: the models hear the noise, with low confidence. Changing the groups
  cannot fix that; an SNR estimate is the noise signal to use.
- **One gap in the groups was real:** non-voice body sounds (footsteps, running, chewing,
  biting, stomach rumble, heartbeat, hands) were in no group. Adding them to `noise`
  raised found noise by about a point overall, 5 on noise alone and 2-7 on stereo, with
  no change in confusion or on music. Voice-like sounds (breathing, sighs, coughs,
  laughter) stay out: on real recordings they come from the speaker.
- **Some MUSAN "noise" files are music** (wind chimes, bells, a synth): the taggers call
  them music, and the bench counts that as a missed noise. Read a noise `found_rate`
  with that in mind.

| noise found_rate, pool max | mn10 before | mn10 after | AST before | AST after |
|---|---|---|---|---|
| components, all | 0.489 | 0.498 | 0.567 | 0.576 |
| components, only_noise | 0.30 | 0.35 | 0.35 | 0.40 |
| stereo, noise_snr10 | 0.683 | 0.700 | 0.700 | 0.767 |

## Shipped grids

- `grids/tagger-t0.yaml`: EfficientAT `mn10_as` against AST, each pooled by `max` and by
  `mean`, on the T0 sets' MUSAN music and noise.
