# bench: feature packs over a test set

`bench.features` runs the feature packs (`paribus.engine.features`, architecture
section 6) over one built test set and says, per stratum, what they found and how long a
record took. It is not a benchmark with a right answer: it checks that the packs run on a
laptop in reasonable time, that they are cached by content hash, and that their values
move where the test set put something (music, silence, noise, another language).

## Quick start

```bash
make features                                     # T3 with the default config
make features FEATURES_SET=t0-components          # another built set
```

| Variable | Default | Meaning |
|---|---|---|
| `FEATURES_SET` | `t3-population` | Folder under `$(DATA)/testsets` |
| `FEATURES` | `config/features/default.yaml` | The features config: VAD, tagger, packs |
| `FEATURES_ASR` | `bench/grids/features-asr-cpu.yaml` | The pipeline whose transcripts `asr_output` measures |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

Or directly:

```bash
python -m bench.features \
  --manifest ~/.cache/paribus/testsets/t3-population/manifest.jsonl \
  --features config/features/default.yaml \
  --pipeline bench/grids/features-asr-cpu.yaml \
  --stratum condition \
  --out ~/.cache/paribus/bench/features-t3-population
```

Without `--pipeline`, `asr_output` measures the records' own outputs (`output` in the
manifest), and records without one get no `asr_output` rows. `--stratum` is the
metadata key results are grouped by (`condition` in the built sets).

## What it does

- One `RecordContext` per record: the audio is decoded at most once, and the VAD, the
  tagger, the level statistics and the transcription are each asked for at most once,
  then shared by every pack.
- Everything expensive is kept in the feature cache (`~/.cache/paribus/features.sqlite`),
  keyed by the audio's hash, track and channel and by the component's settings and
  package versions. The second run of the same set loads no model and decodes nothing;
  its time is the cost of a re-run.
- A record that fails (audio that does not decode, a model that crashes) is written with
  its error and counted per stratum; the run goes on.

## What you get

- `features.jsonl`: one line per row (record, channel or `null` for a mixed transcript,
  stratum, values), or one line with the error of a record that failed.
- `summary.csv`: per stratum, the number of records and errors and the median of every
  numeric feature over its rows.
- `run.json`: the manifest, the features config, the pipeline, timing (records, errors,
  total seconds, mean and p95 milliseconds per record), git sha, package versions and
  the machine.
