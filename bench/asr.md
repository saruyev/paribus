# bench: speech recognition

`bench.asr` compares ASR models on built test sets: what each one writes, how it goes
wrong, how fast it is, and where its language should come from. It answers three
questions:

- **Which model**: Whisper turbo or large-v3 or small, and later Qwen3-ASR and Parakeet.
- **Which runtime**: the same weights in faster-whisper, transformers or whisper.cpp
  behave differently (chunking, decoding defaults, quantization), so the runtime is
  compared like a model.
- **Which language source**: the model's own detection, an external LID model, or a mix.

The [VAD guide](README.md) explains what `bench` is and why it exists; this page assumes
it.

## What it can and cannot tell you

References are the test sets' own transcripts of read speech (LibriSpeech, FLEURS).
That is cleaner than your calls, so the error rates are a lower bound for real data.
What carries over is the *difference* between two rows on the same clips: one runtime
dropping speech that another keeps, a mode that stops a translated insert.

Speed is the speed of the machine the bench ran on, nothing more. A laptop's numbers do
not say how a GPU server will do; run the same grid there.

Errors are reported by kind, because they are different failures:

| Column | What it is | What it usually means |
|---|---|---|
| `error_rate` | all edits per reference word (characters for zh/ja) | WER / CER |
| `deletion_rate` | reference words missing | speech dropped: a skipped stretch, a word lost at a chunk seam |
| `insertion_rate` | words that are not in the reference | made-up text |
| `substitution_rate` | words heard wrong | |
| `hallucination_rate` | clips without speech where the model wrote anything | "Thank you." over music |
| `wrong_language_rate` | clips transcribed in another language than the clip's | an insert translated, a call in the wrong language |
| `rtf` | engine time / audio time | the engine's own time where it reports one (`engine_ms`), else the bench's |
| `wall_rtf` | bench time / audio time | the whole round trip, transport included |
| `rerun_rate` | `hybrid` clips the LID overruled | |

Text is compared after NFKC, case folding and removing punctuation, so "Thank you." and
"thank you" are the same. Rates are corpus-level: all edits over all reference words.

A recording your pipeline cuts into pieces (records with an `offset`, like a set's
`split3`) is scored as the whole transcription: each piece is transcribed on its own, as
the pipeline sends it, then the pieces of a `group_id` are joined in `offset` order and
scored once against the recording's reference. The group counts as one clip, and a
sample takes it whole.

## Quick start

```bash
uv sync --extra faster-whisper --extra whisper-transformers --extra transformers-asr --extra cpu
make bench-lid    # once: forced-lid and hybrid read its answers
make bench-asr
```

which runs:

```bash
python -m bench.asr \
  --manifest ~/.cache/paribus/testsets/t0-lid/manifest.jsonl \
  --manifest ~/.cache/paribus/testsets/t0-components/manifest.jsonl \
  --manifest ~/.cache/paribus/testsets/t0-long/manifest.jsonl \
  --grid bench/grids/asr-t0.yaml \
  --out ~/.cache/paribus/bench/asr-t0
```

| Variable | Default | Meaning |
|---|---|---|
| `ASR_SETS` | `t0-lid t0-components t0-long` | Folders under `$(DATA)/testsets`, one `--manifest` each |
| `ASR_GRID` | `bench/grids/asr-t0.yaml` | The grid file |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

The first run downloads every model in the grid.

## How it works

Models are loaded one at a time, run on every clip in every mode, and closed before the
next one loads, so two models never share memory. Only `transcribe` is timed; loading
the weights is not.

### Where the language comes from: `modes`

| Mode | The model is told | Answers |
|---|---|---|
| `auto` | nothing | how good the model's own detection is in the end |
| `forced-lid` | what an external LID model said (from a LID bench run); where the LID abstained, the clip is skipped | what an external LID buys |
| `hybrid` | nothing first; then, if its `language_probability` is below `hybrid.threshold` or its language is not the LID's, the LID's language, and both runs are paid for | whether the LID is only needed sometimes |
| `oracle` | the language the set says | the most any LID could give |

Read the rows of one model side by side: if `auto` is about as good as `oracle`, the
model's own detection is enough. If `forced-lid` or `hybrid` are close to `oracle` and
`auto` is not, the external LID pays for itself; then compare their `rtf` with the
LID's own cost. A model that cannot detect a language at all (Parakeet) needs an
external LID whatever these say.

The LID source is a LID bench run, judged exactly as the LID bench judged it:

```yaml
lid:
  clips: ~/.cache/paribus/bench/lid-t0/clips.jsonl
  lid: ecapa-5s          # the model's label in that run
  pool: log_mean
  allowed: [en, es, pt, de, fr, zh, ja]
  threshold: 0.5         # below it the LID abstains
```

A clip the LID run does not have (music, sets it did not see) is skipped in
`forced-lid`. Skips are counted with their reason in `run.json`: no language in the set,
no answer from the LID, a language the model does not know, a model that cannot be told
the language.

Quote language codes that YAML reads as booleans: an unquoted `no` (Norwegian) is
`false`, and the grid is refused with that hint. `"no"` works.

### Running a sample: `sample`

```yaml
sample: {n: 5, seed: 0}                    # 5 clips per set, condition and language
sample: {n: 20, per: [condition], seed: 1} # 20 per condition
```

A random sample of a set over-represents its biggest strata; a fixed number per stratum
keeps every condition and language in the table. The same seed picks the same clips, so
two grids run on the same sample. Remove `sample` to run every clip.

### Output

- `clips.jsonl`: every transcript of every clip, model and mode, per channel, with its
  segments, signals and language, so you can rescore without running models again.
- `summary.csv`: one row per set, model, mode, condition, language and duration bucket;
  condition, language and bucket each also come as `all`.
- `run.json`: the grid, the manifests, every model's `runtime()` (framework, versions,
  device, precision, build) and `settings()` as it applied them (its framework's own
  defaults included), the skips, the failures, the code version and the machine.

A model that raises an error on a clip (a transformers port that cannot take audio past
its encoder's length, a sidecar that died) does not stop the run: the clip is left out
of the scores and listed under `failed` in `run.json`, with the model, the mode and the
error. How often a model breaks, and on what, is part of its result.

## Customizing

### A model in a built-in runtime

Every runtime is its own type, and its settings are its fields, named and defaulted as
the runtime names and defaults them:

```yaml
models:
  - {type: faster-whisper, name: fw-turbo, model: large-v3-turbo, compute_type: int8}
  - {type: whisper-transformers, name: hf-turbo, long_form: chunked, batch_size: 8}
```

| Type | Extra | Runtime |
|---|---|---|
| `faster-whisper` | `faster-whisper` | CTranslate2: `beam_size`, `temperature`, thresholds, `vad_filter`, `compute_type`, `device` |
| `whisper-transformers` | `whisper-transformers` | Hugging Face transformers: `long_form` (`sequential` / `chunked`), `num_beams`, `dtype`, `device` |
| `transformers-asr` | `transformers-asr` | any other ASR model transformers carries: `chunk_length_s`, `timestamps`, `prompt`, `dtype`, `device`; see below |
| `openai-http` | none | any server with OpenAI's `/v1/audio/transcriptions` (vLLM, speaches, whisper.cpp server, yours); see below |
| `sidecar` | none | any engine in its own process, see below |

`threads` is one by default, so speeds compare fairly; raise it for every model you
compare, not one.

### A setting no field describes: `options`

```yaml
  - type: faster-whisper
    name: fw-hotwords
    options: {hotwords: "paribus", hallucination_silence_threshold: 2.0}
```

`options` go to the runtime exactly as written. They are not checked by paribus, so a typo
fails in the runtime or not at all: check `settings()` in `run.json`, which shows what
was applied.

### Comparing models, runtimes and settings

One entry is one model in one runtime with one set of settings, so a comparison is two
entries that differ in one thing:

```yaml
models:
  # the model: same runtime, same settings
  - {type: faster-whisper, name: fw-turbo, model: large-v3-turbo}
  - {type: faster-whisper, name: fw-small, model: small}
  # the runtime: same weights, the runtime's own defaults
  - {type: whisper-transformers, name: hf-turbo, model: openai/whisper-large-v3-turbo}
  # a setting: same model and runtime
  - {type: faster-whisper, name: fw-turbo-greedy, model: large-v3-turbo, beam_size: 1}
  # your fine-tune against the base: same runtime, your weights
  - {type: faster-whisper, name: fw-mine, model: /models/my-whisper-ct2}
```

Change one thing per pair. Two runtimes with their own defaults compare the runtimes as
you would deploy them; to compare only the engine, give both the same decoding settings.

### Other models on transformers: `transformers-asr`

transformers carries many ASR families besides Whisper: Parakeet (CTC and TDT), wav2vec2,
LASR, Moonshine, Canary, Qwen3-ASR and more. `transformers-asr` reads any of them from its
Hugging Face repo, in transformers' format:

```yaml
models:
  - type: transformers-asr
    name: hf-parakeet-ctc
    model: nvidia/parakeet-ctc-1.1b
    languages: [en]
    timestamps: word
  - type: transformers-asr
    name: hf-qwen3-asr
    model: Qwen/Qwen3-ASR-1.7B-hf
    languages: [en, es, pt, de, fr, zh, ja]
    prompt: {prompt: "Paribus, Silero"}  # context words, Qwen3-ASR's own argument
```

`languages` has no default: give the ones the model card states. A model is read one of
two ways, by its `model_type`:

- **prompted** (Canary, Qwen3-ASR): it is asked in words, so it can be told the language
  and runs in every mode. `prompt` holds the family's own request arguments (Canary's
  `punctuation`, Qwen3-ASR's `prompt`), passed as they are. Canary cannot detect a
  language: told none, it is asked for English.
- **unprompted** (everything else): it goes through transformers' ASR pipeline and runs
  in `auto` only. `chunk_length_s` reads long audio in overlapping chunks; `timestamps`
  (`word` / `char`) gives timed segments where the pipeline has them, CTC today.

A prompted model's answer is limited by `max_new_tokens`: `auto` (the default) allows
12 tokens per second of audio plus 64, room for fast speech that still stops a loop;
a number is one limit for every clip. The model's own generation config is not used for
this, because it often has no limit (Canary: transformers then stops at 20 tokens) or
one too small for long audio (Qwen3-ASR: 512).

`options` go to `generate`, so `options: {max_new_tokens: 1024}` overrules both. Whisper
is refused: use `whisper-transformers`. Nothing cuts
long audio for a prompted model, so how it copes past its training length is measured.

A prompted family transformers knows but paribus does not is added from your plugin:

```python
from paribus.engine.features.transformers_asr import Family, Heard, register_family

register_family(
    "my_asr",  # the model's `model_type`
    Family(
        ask=lambda processor, ask: processor.apply_transcription_request(
            audio=ask.samples, language=ask.language, **ask.prompt
        ),
        read=lambda processor, ids: Heard(processor.decode(ids, skip_special_tokens=True)),
    ),
)
```

### A model behind a server: `openai-http`

Models served the way you deploy them, by vLLM (Voxtral, Whisper and others), speaches,
whisper.cpp's server or your own service, are measured through OpenAI's transcription
API. Start the server yourself, then list it:

```yaml
models:
  - type: openai-http
    name: vllm-voxtral-mini
    base_url: http://localhost:8000/v1
    model: mistralai/Voxtral-Mini-3B-2507
    languages: [en, es, fr, pt, hi, de, nl, it]
    options: {temperature: 0.0}
```

Each channel is one request, a 16-bit WAV at the audio's own rate; the server resamples.
`language` is sent in the forced modes and left out in `auto`. `response_format:
verbose_json` (the default) gives the language and timed segments with whatever signals
the server returns (`avg_logprob`, `no_speech_prob`...); `json` gives the text alone.
`options` are further form fields, by the server's names. The time measured is the round
trip, server and network included.

A server that wants a key reads it from the variable `api_key_env` names
(`api_key_env: MY_SERVER_KEY`); the key never goes in the grid or the results.
`runtime()` names the host and the version the server gives at `/version`, if it does.

The API does not say what the server does on top of the model, and servers do a lot: one
may run its own VAD before the model or change the decoding defaults, so the same
weights behind it are not the runtime you would get in-process. `settings()` therefore
reports `server_defaults: unknown`. Write down what you know in `server_notes`; it goes
into `run.json` as declared, unchecked and unsent:

```yaml
  - type: openai-http
    name: speaches-turbo
    base_url: http://127.0.0.1:8000/v1
    model: deepdml/faster-whisper-large-v3-turbo-ct2
    languages: [en, es, "no"]
    server_notes: {vad: silero, temperature: 0, faster_whisper: 1.1.1}
```

### whisper.cpp

whisper.cpp runs in its own process, built from **your** checkout with **your** flags, so
what is measured is the whisper.cpp you deploy. Build the sidecar
([native/whisper_shim](../native/whisper_shim/README.md)):

```bash
make whisper-sidecar WHISPER_CPP_DIR=~/src/whisper.cpp CMAKE_ARGS="-DGGML_CUDA=ON"
```

and list it:

```yaml
  - type: sidecar
    name: wcpp-turbo-q5
    command: [build/whisper-sidecar/ws-sidecar, --model, ~/models/ggml-large-v3-turbo-q5_0.bin,
              --ctx-params, '{"flash_attn": true}']
    language_codes: {jv: jw}                 # Whisper writes Javanese as jw
    options:                                 # whisper_full_params, by their C names
      n_threads: 1
      strategy: beam
      beam_search.beam_size: 5
      no_context: false
```

Quantization is the ggml file you pick. `run.json` holds whisper.cpp's version, the
checkout's commit and the build switches that were on.

### Your own engine, in any language: a sidecar

An engine that is not in Python — your C++ service, a Rust, Go or C# binding — is
benchmarked as it is, in its own process, if it speaks the
[sidecar protocol](../docs/sidecar-protocol.md): length-prefixed JSON frames over
stdin/stdout, three requests (`hello`, `run`, `shutdown`). The loop is short in any
language:

```text
loop:
    read 4 bytes (little-endian length), then that many bytes of JSON
    hello    -> answer protocol 1, sample rate, languages, engine and binding versions
    run      -> read n_samples float32 values, run the engine, time it,
                answer segments, the settings applied (defaults included) and engine_ms
    shutdown -> answer ok, free the model, exit 0
```

Report the engine and the binding apart in `hello`: many bindings ship their own copy of
the engine, and the report has to say which one ran. Check a sidecar before it goes into
a grid:

```bash
make sidecar-check SIDECAR="./my-sidecar --model model.bin"
```

It sends `hello`, a run with a forced language, a run with a setting no engine has
(which must be refused), and `shutdown`, and prints PASS or FAIL for each.

### Your own engine in Python: a plugin

A Python engine registers its own type from a module of yours; no paribus module is
edited:

```python
# my_asr.py, next to your grid
from typing import Any, Literal
from paribus.engine.audio import AudioData
from paribus.engine.features.asr import AsrConfig, check_language, register_asr, transcribe_channels
from paribus.engine.types import Transcript


class MyConfig(AsrConfig):
    type: Literal["my-asr"] = "my-asr"
    model: str
    languages: list[str] = ["en", "es"]


class MyAsr:
    sample_rate = 16000

    def __init__(self, config: MyConfig) -> None:
        self._config = config
        self._model = load_my_model(config.model)  # load once, here: only transcribe is timed

    @property
    def languages(self):
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        return True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        check_language(self, language)
        return transcribe_channels(audio, self.sample_rate, self._one, language)

    def _one(self, samples, language):
        text, detected = self._model.run(samples, language)
        return Transcript(text=text, language=detected)

    def runtime(self) -> dict[str, str]:
        return {"framework": "mine", "version": "1.0"}

    def settings(self) -> dict[str, Any]:
        return {"model": self._config.model}

    def close(self) -> None:
        self._model = None


register_asr("my-asr", MyConfig, MyAsr)
```

```yaml
plugins: [my_asr]
models:
  - {type: my-asr, name: mine, model: /models/mine}
```

`transcribe_channels` gives your model one channel at a time at its own rate; the audio
the bench holds is never changed. Put the engine's own time in the transcript's signals
as `engine_ms` if you can measure it apart from your wrapper.

## Reading the shipped grid

`bench/grids/asr-t0.yaml` runs Whisper turbo, large-v3 and small in faster-whisper,
turbo greedy against faster-whisper's beam 5, turbo in transformers read both ways, and
(once you build it) turbo in whisper.cpp, in all four modes, on five clips per stratum.
