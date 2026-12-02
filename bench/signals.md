# bench: rung-1 signals against gold

`bench.signals` checks how well each quality signal of the ladder's first rung
(`paribus.engine.signals`, architecture section 4) agrees with gold on a built test set.
Gold comes from the records' references (`paribus.engine.gold`): `hallucination` is text
that was never said, `high_error` an error rate of 0.3 or more. Each signal is judged on
its own symptom, overall and per stratum (`paribus.engine.reliability`).

A built test set is synthetic, so these numbers say how a signal reacts to a known
corruption (music, silence, noise, another language), not how it does on real traffic
(architecture section 1). They also depend on the model: a signal that works for one
model and runtime can be useless for another (Whisper turbo in faster-whisper returns
`no_speech_prob` 0.0 everywhere), so run it per pipeline.

## Quick start

```bash
make signals                                                 # T3, fw small on CPU
make signals FEATURES_ASR=bench/grids/my-pipeline.yaml       # another pipeline
```

| Variable | Default | Meaning |
|---|---|---|
| `FEATURES_SET` | `t3-population` | Folder under `$(DATA)/testsets` |
| `FEATURES` | `config/features/default.yaml` | The features config: VAD, tagger, packs |
| `SIGNALS` | `config/signals/default.yaml` | The signals config |
| `FEATURES_ASR` | `bench/grids/features-asr-cpu.yaml` | The pipeline whose transcripts are judged |
| `DATA` | `~/.cache/paribus` | Where test sets are read from and results written to |

Or directly:

```bash
python -m bench.signals \
  --manifest ~/.cache/paribus/testsets/t3-population/manifest.jsonl \
  --features config/features/default.yaml \
  --signals config/signals/default.yaml \
  --pipeline bench/grids/features-asr-cpu.yaml \
  --stratum condition --min-n 30 \
  --out ~/.cache/paribus/bench/signals-t3-population-features-asr-cpu
```

Features and transcripts come from the feature cache when `make features` has run on
the same set and pipeline, so a run after it costs seconds.

## What it does

- Computes the features of every record and asks every signal about every row.
- Scores the record's transcript against its reference with the ASR bench's scoring
  and turns that into gold labels. Records without a reference (and not known to be
  silent), failed transcriptions and multi-channel records get no gold.
- For each signal, on its own symptom, over all rows and per stratum: confusion counts
  of its flag, precision and recall with Wilson 95% intervals, AUROC of its score
  (threshold-free), rows it could not answer, and `too_few` when a stratum has fewer
  than `--min-n` answered rows.

## What you get

- `signals.jsonl`: one line per row (record, channel, stratum, each signal's score and
  flag, the gold labels or `null`), or one line with the error of a record that failed.
- `reliability.csv`: one row per signal and stratum (`(all)` first).
- `run.json`: the manifest, the configs, the gold thresholds, counts of records, errors
  and gold rows, git sha, package versions and the machine.

## Reading it

- A high AUROC with a poor precision or recall means the signal ranks well but its
  threshold is wrong: move the threshold in the signals config.
- An AUROC near 0.5 means the signal says nothing about the symptom for this model.
- Many `unanswered` rows mean the feature is missing (a model that does not give the
  signal, no speech to divide by).
