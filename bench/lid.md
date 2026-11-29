# bench: language ID

`bench.lid` checks whether a language-ID model gives each clip its language, how sure it
is, how much speech it needs, and whether it still hears a phrase in another language
inside a clip (code-switching). It answers which model to use for a `language` feature,
with which window length, and whether to tell it which languages to expect.

The [VAD guide](README.md) explains what `bench` is and why it exists; this page assumes
it.

## What it can and cannot tell you

The truth is what the test set says: each record's `language`, and for a clip with an
inserted phrase, its `language_spans` (where each language is spoken). A test set built
by [`testsets`](../testsets/README.md) writes both; an `insert` op adds the phrase (see
the testsets guide, "A switch of language").

Each clip is asked two things:

- **The whole clip.** Is the pooled top language the clip's language, and what
  probability did the right language get? Below `threshold` the model is taken to say
  "I don't know". That is an answer a pipeline can use: leave the language to the ASR
  model instead of forcing a wrong one.
- **Clips with an insert.** Did any window that is mostly the inserted language get that
  language (`insert_found`)? And how many windows with speech got the language most of
  their speech is in (`window_accuracy`)? A French call with one English sentence should
  come out French, and the English sentence should still be seen somewhere. A window is
  judged by its top language, without the threshold.

What it does **not** tell you is how the model does on your calls. FLEURS, which the
shipped set is built from, is read speech: clear, one speaker, no hesitations. Real calls
are harder, so treat these numbers as an upper bound. A set whose records carry no
`language` is refused with an error instead of producing numbers that mean nothing.

## Quick start

```bash
uv sync --extra lid --extra cpu   # speechbrain, torchaudio and a CPU build of torch
make bench-lid
```

which runs:

```bash
python -m bench.lid \
  --manifest ~/.cache/paribus/testsets/t0-lid/manifest.jsonl \
  --grid bench/grids/lid-t0.yaml \
  --out ~/.cache/paribus/bench/lid-t0
```

The first run downloads SpeechBrain's ECAPA model from Hugging Face and caches it.

| Variable | Default | Meaning |
|---|---|---|
| `LID_SETS` | `t0-lid` | Folders under `$(DATA)/testsets`, one `--manifest` each |
| `LID_GRID` | `bench/grids/lid-t0.yaml` | The grid file |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

## How it works

```
manifest ──► decode once (own rate, all channels) ──► every model: window_scores()
                                                         (only this is timed)
                                                                 │
   summary.csv ◄── judge per pool × open/closed, from the same windows ◄┘
```

A model scores fixed windows of audio (`window_s`) against every language it knows, with
probabilities that sum to one. The windows of a clip are pooled into one answer:

- **`mean`** averages the probabilities;
- **`log_mean`** averages their logarithms, so a language has to be likely in every
  window, not just very likely in one.

Each window is weighed by how much audio it holds, so a last window of half a second
does not count as much as a full one.

When the grid lists `allowed` languages, every clip is judged twice:

- **`open`**: over every language the model knows (107 for ECAPA);
- **`closed`**: only over the allowed ones, renormalized.

`closed` is what you get when the caller knows its calls are in English or Spanish, so a
Spanish call cannot come back as Galician.

The model runs once per clip. Every pool and both modes are then judged from the same
window scores. The window length changes what the model hears, so comparing lengths
means listing the model once per length.

Channels are never mixed into the audio. A record that names a `channel` is decoded as
that channel alone. A record without one has one language for the whole file, so its
channels' window scores are averaged.

## Making it yours

### 1. Run it on test sets someone else built

Any manifest whose records have `language` works. `language_spans` is optional: without
it, the insert columns stay empty. Name the languages your callers use in `allowed`:

```yaml
allowed: [en, es]
scoring: {threshold: 0.6}
pools: [mean]
lids:
  - {type: ecapa, window_s: 5, revision: <commit sha>}
```

### 2. Run it on your own audio

Your own recordings need a language per record to be scored. If you know it (a support
line per country, a customer's declared language), write it into the manifest's
`language` field. To test code-switching with your own speech, make a test set: give
`testsets` your audio as the speech input, add an `insert` pool of phrases in the other
language, and add `insert` conditions at `start`, `middle` and `end`. See the testsets
guide, "Add your own data" and "A switch of language".

### 3. Use the built-in model and settings

| Type | Model | Settings |
|---|---|---|
| `ecapa` | SpeechBrain ECAPA-TDNN trained on VoxLingua107 (107 languages), 16 kHz | `model`, `revision` (pin a commit sha), `batch_size`, `threads` |

Every model also takes:

- `name`: its label in the results;
- `window_s`: default 10;
- `pool`: `mean` or `log_mean`. This is what `scores()` returns outside the bench; the
  bench pools by the grid's `pools` instead;
- `threads`: default 1, so speeds compare fairly. The summary shows it next to `rtf`.

Codes are ISO 639-1 (`en`, `zh`). A language without such a code keeps the model's own
code, in lower case (`haw`).

### 4. Add your own model

Your own model goes in your own file, next to the grid. You import only from
`paribus.engine.features.lid`. A model needs:

- `languages`: its codes, in output order;
- `scores(audio)`: pooled scores;
- `window_scores(audio)`: the scores per window, which the bench judges.

`language_channels` and `language_windows` do the resampling, windows and labels, so you
only write `classify`. It takes windows shaped `(windows, frames)` and how much of each
window is audio rather than padding, and returns probabilities shaped
`(windows, languages)`.

Here is a baseline in `my_lids.py` that always answers the same language. It tells you
what "assume everyone speaks English" would score:

```python
"""My own language-ID models for bench grids."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import Field

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.lid import (
    LangScores,
    Lengths,
    LidConfig,
    Probs,
    language_channels,
    language_windows,
    register_lid,
)


class ConstantConfig(LidConfig):
    """A baseline that hears `language` everywhere, out of `known`."""

    type: Literal["constant"] = "constant"
    language: str = "en"
    known: list[str] = Field(default_factory=lambda: ["en", "es", "fr"], min_length=1)


class ConstantLid:
    """Every window is `language` with probability 1."""

    sample_rate = 16000

    def __init__(self, config: ConstantConfig) -> None:
        """Keep the config; the answer must be one of the known languages."""
        if config.language not in config.known:
            raise ValueError(f"{config.language!r} is not in known {config.known}")
        self._config = config

    @property
    def languages(self) -> Sequence[str]:
        """The languages `classify` scores, in its output order."""
        return self._config.known

    def scores(self, audio: AudioData) -> list[LangScores]:
        """Score every channel, pooled over its windows."""
        return language_channels(
            audio, self.sample_rate, self._classify, self.languages, self._config
        )

    def window_scores(self, audio: AudioData) -> list[list[LangScores]]:
        """The same scores per window, before pooling."""
        return language_windows(
            audio, self.sample_rate, self._classify, self.languages, self._config
        )

    def _classify(self, windows: Samples, lengths: Lengths) -> Probs:
        """One row per window: 1 for `language`, 0 for the rest."""
        probs = np.zeros((windows.shape[0], len(self.languages)), dtype=np.float32)
        probs[:, self._config.known.index(self._config.language)] = 1.0
        return probs


register_lid("constant", ConstantConfig, ConstantLid)
```

Then name the module in the grid and list the model like a built-in one:

```yaml
plugins: [my_lids]        # imported before the models are built
allowed: [en, es, fr]
lids:
  - {type: ecapa, name: ecapa-5s, window_s: 5}
  - {type: constant, name: always-en, known: [en, es, fr]}
```

Your part of the contract:

- **Settings are pydantic fields**, and `type` is a `Literal` with a default, so a bad
  grid fails at load time.
- **`window_scores()` gets the audio as it is** and must not change it: float32 in
  [-1, 1], shaped (channels, frames), at `audio.sample_rate`. It returns, per channel, a
  list of window scores for every language. `language_windows` does this for you and
  never mixes channels.
- **A window's scores sum to 1.** A window is in one language, so a model's logits go
  through a softmax. This is the opposite of a tagger, whose classes are independent.
- **Every language in `allowed` must be one the model knows**, or the run stops and
  names the missing ones. A typo can't pass for a language with probability zero.
- **Load the model in `__init__`,** not in `window_scores()`: only that call is timed.
- **Import heavy libraries lazily** if the grid should load without them: import the
  model's module inside the factory you pass to `register_lid`, as `ecapa` does.

A plugin is found on `sys.path` or in the grid's folder. A type that is already
registered is an error, so a plugin cannot silently replace a model. A plugin is
ordinary Python and runs when the grid loads, so only use grids whose plugins you trust.

### 5. Read what you get

`--out` holds three files.

**`summary.csv`** has one row per:

- set;
- model (`lid`);
- `pool`;
- `mode` (`open` or `closed`);
- `condition`;
- `language`;
- `duration` (`<3s`, `3-10s`, `>10s`).

Condition, language and duration also come as `all`, so you can read one language over
every condition, or one condition over every language. Filter it: there are thousands of
rows. An empty cell means there is no basis for it (no clip with an insert, or no clip
answered).

| Column | Meaning |
|---|---|
| `clips` | Clips judged |
| `accuracy` | Share whose top language was right, answered or not |
| `mean_p_truth` | Mean probability given to the right language |
| `top_wrong` | The most frequent wrong answer |
| `top_wrong_rate` | Share of all clips that got it |
| `abstain_rate` | Share where the top probability stayed below `threshold` |
| `accuracy_answered` | Accuracy over the clips that reached the threshold |
| `insert_found_rate` | Of clips with an insert, share where a window that is mostly the insert got its language |
| `window_accuracy` | Over the speech windows of clips with an insert, share that got the language most of their speech is in |
| `rtf` | Seconds of `window_scores()` per second of audio, over the row's clips |
| `threads` | The model's `threads`, so an `rtf` is read with the cores it used |

How to read the shipped results:

- **`duration` rows** say how much speech the model needs.
- **The `split3` condition** (3-second pieces of each phrase) asks the same question on
  the same phrases.
- **`switch_en_*` rows across window lengths** say whether a long window drowns a short
  English phrase. A 10-second window can't find a 2-second insert, however good the
  model.

**`clips.jsonl`**: one line per clip and model. It holds the window scores per channel
(`windows`), `window_s`, `language` and `language_spans`. That is enough to rescore
with another threshold, pool or allowed list without running the models again.

**`run.json`**: the grid, the manifests, the assumption above in words, the git sha,
package versions and the machine.

## Shipped grids

- `grids/lid-t0.yaml`: ECAPA with 10, 5, 3 and 2-second windows, pooled by `mean` and
  `log_mean`, open and closed over en, es, pt, de, fr, zh, ja, on `t0-lid`.
