# paribus - Architecture (Stage 1)

**paribus** (from *ceteris paribus*, "all else being equal"): an agent that investigates quality and cost problems in an AI pipeline by looking at what actually goes into it. It takes a symptom ("the transcripts hallucinate", "we pay too much", "p99 is bad on some calls"), finds the input slices responsible, prices them, and proves each proposed fix with a controlled experiment.

Stage 1 covers speech-to-text (ASR) pipelines.

Status: 2026-12-15. The components are chosen (T0): VAD, audio tagger, language ID and the ASR models and runtimes to compare, each picked on its own benchmark ([bench](../bench/README.md)). Built: data loading, sampling, test sets, the ASR pipeline (ASR, signals, cost), the feature packs `audio`, `asr_output` and `asr_model`, rung-1 signals with gold reliability, and a first slice search with impact. A measurement of that search found it too noisy (section 14), so it is being reworked. Not built yet: the experiment engine, the results store, load and GPU measurement, the judge, the agent and the CLI. The work is ordered in levels, each depending only on the ones before it (section 18).

---

## 1. Purpose

A team runs an ASR pipeline. Something is wrong: invented text, high cost, slow tails, unhappy customers. The usual path is days of manual work: listen to bad examples, guess, write a script for distributions, find that a large part of the input is silence, music or noise, try a filter, hope it did not cut real speech.

paribus does that loop:

1. **Symptom**: a description plus a sample of real inputs and the pipeline's outputs.
2. **Signals**: it decides, per record, whether the symptom is present, using the best quality signal available (section 4).
3. **Features**: it computes interpretable features of each input and output (speech ratio, music, noise, language, duration, …).
4. **Slices**: it finds slices of the input where the symptom concentrates, and prices them: share of traffic, share of the symptom, money, latency.
5. **Fixes**: it proposes interventions (drop, trim, preprocess, reroute, change model or parameters) and verifies each with a controlled experiment, including the damage the fix causes.
6. **Report**: every claim cites slices and experiments, and every number is computed by deterministic code.

### Two ways to use it

- **Fit to constraints.** A team hands over a working pipeline (say transformers, Whisper large-v2, a custom VAD, the model's own language detection) and a test set, and states limits: at most 70 GPUs at peak, WER at most 8%. paribus first runs the pipeline as it is and reports where it misses the limits. It then proposes experiments with other models, runtimes, parameters and approaches, one change at a time, until a combination fits the budget with a balanced accuracy/latency trade-off, or says that none does.
- **Find the faulty part.** On real data a symptom shows up that the test set never had (hallucinations). paribus finds the node responsible by slicing the inputs and by swapping one module at a time on the same records, and proposes experiments with alternatives, up to replacing every component.

A third case is a **provider comparison**: the same audio goes through several ASR providers and a judge compares the transcripts, with no ground truth. Which provider is "ours" is not special: the variant under test is whatever the experiment changed (a parameter, a model, a framework), and the others are fixed stored outputs.

### The experiment flow

Every experiment follows the same flow, and every component belongs to one step of it:

1. **Input data**: records with or without outputs, flags and gold; several named outputs per record; the load shape.
2. **Pre-processing**: everything done to the audio before ASR (resampling, chunking, VAD trim, denoise).
3. **Transcription**: the ASR model and runtime.
4. **Post-processing**: timestamps, merging chunks back, formatting and inverse text normalisation.
5. **Metrics**: WER and its error kinds, latency, throughput, cost.
6. **Evaluation**: signals without a reference, disagreement between models, a judge, labels on demand.

A module is an independent unit of one step that can be switched on or off by the user. The agent changes modules, not code.

### Why this does not exist yet
- ASR vendors give per-request signals (event tags, word confidence, empty output on silence), not population-level analysis of the customer's input. They bill silence like speech, so they have no reason to tell you half your traffic is garbage.
- Voice-agent evaluation platforms (Hamming, Coval, Cekura, Future AGI) score, alert and run regressions; slicing by audio condition is left to the user.
- Research systems for slice discovery and verified repair (EvalRx, HiBug2, CB-SLICE) work on labelled evaluation sets and repair the model, not the inputs of a deployed pipeline.
- Open-source code has WER calculators and hand-written VAD filters inside individual pipelines, which is evidence of the pain, not a tool for it.

### Why an agent
Feature computation, statistics and experiments are deterministic code. The agent does what that code cannot: read the symptom, choose which signals and features matter, form hypotheses, look at examples, decide which slices are worth testing, design the experiment for each fix, and explain the result. It never produces a number.

### What counts as evidence
- **Real data decides.** Whether a feature, a model or a fix is worth anything is judged on the user's own pipeline data: does a slice explain the symptom, does a fix move it in a controlled experiment. Public corpora are cleaner than real calls, so a comforting number on LibriSpeech proves nothing about a deployed pipeline.
- **Synthetic sets measure sensitivity only.** A built test set ([testsets](../testsets/README.md)) tells what a known, added corruption does: does a tagger's music score rise when music is mixed in, at what SNR a VAD starts losing words. It is never used for an absolute claim such as "false positives on clean audio", because the "clean" source has its own noise that real data would count.
- **Strata, not random samples.** Real traffic depends on the customer, the region, the hour, the codec. A random sample hides the strata where an estimate is badly wrong, and fixes are decided per stratum anyway. Every check on user data samples per stratum (from metadata and from audio features), reports per stratum, and flags strata with too few clips.

### Non-goals
- Not an ASR model and not a VAD. paribus ships no segmentation or filtering algorithm of its own; fixes use public components (for example Silero VAD) or the user's own.
- Not a monitoring SaaS. It runs locally, on the user's data, on demand.
- Not a labelling tool, although it can ask for a small, well-chosen set of labels.
- No production data, configs, algorithms or architecture from any employer. Examples and tests use public datasets and synthetic corruption.

---

## 2. User journey

1. **Try it**: `uvx paribus demo` replays a recorded investigation on the bundled example (public speech with injected silence, music and noise). No key, no download.
2. **Point at data**: `paribus init` writes `paribus.yaml`: where the inputs are (a folder or a manifest), where the existing outputs are (if any), the pipeline as a list of nodes (section 10.6) that runs for experiments, and what the cost model is.
3. **Profile**: `paribus profile` computes features for a sample, drawn per stratum (customer, region, hour, codec, channels, duration, as the metadata and the audio allow), and shows the input landscape per stratum: duration, speech ratio, music, noise, language, duplicates. This step alone often answers the question.
4. **Investigate**: `paribus investigate "transcripts contain text that was never said"` runs the loop: signals → slices → fixes → experiments.
5. **Label on demand**: when the signals disagree or confidence is low, paribus asks for labels on a small, chosen set (`paribus label`: plays audio, shows the transcript, one key per verdict).
6. **Report**: `paribus report` writes markdown with the slices, their price, the verified fixes and their side effects, and the experiments behind each claim.
7. **Resume**: long sessions are checkpointed; `paribus resume <session>` continues after a crash.

Example finding:

> **Slice S2**: inputs with speech ratio < 10% (VAD). 41% of traffic, 78% of hallucination flags (lift 4.3, 95% CI 3.8–4.9).
> **Fix F1** (Silero VAD trim, then drop if no speech): hallucination flags −71% (CI −76…−65%), audio minutes billed −38%, WER on the gold subset unchanged (+0.2 pp, n.s.), speech wrongly removed: 0.6% of words (CI 0.3–1.1%). Evidence: e7, e9, e12.

---

## 3. Concepts

| Concept | Meaning |
|---|---|
| **Record** | one unit the pipeline sends to its ASR, after the pipeline's own chunking (paribus never re-chunks the input it is given): audio, track, channel, metadata, the reference (plain or timed, `reference_segments`; it may come later from a source's `labels` file, so a set can be partly labelled) and the pipeline's output if known (`output`), plus further named outputs of the same record (`outputs`: other providers, variants) |
| **Group** | the records of one recording (`group_id`, each with its `offset`): the pieces a pipeline sends it in, and the tracks of a multi-track file; a recording is scored and compared as a whole. Splits and samples draw groups whole; a plan's `keep_together` (meta keys) also joins groups of different recordings that would leak across a split (one customer, one speaker, duplicates), without making them one recording |
| **Transcript** | text, timed segments and words, and the raw signals the model gave (no normalised confidence: the adapter declares each signal's scale); in a recording's merged transcript each segment names its speaker, `(track, channel)` |
| **Symptom** | the problem in the user's words, mapped to one or more signals |
| **Signal** | a per-record judgement that the symptom is present, with its source and reliability (section 4) |
| **Feature** | an interpretable value computed from an input or an output |
| **Slice** | a rule over features (`speech_ratio < 0.1`, `music_prob > 0.5 and duration > 30s`) |
| **Fix** | an intervention: filter, preprocessing, routing, model or parameter change |
| **Experiment** | a fix applied to a held-out sample, compared with the unchanged pipeline on the same inputs |
| **Finding** | a claim plus the slice and experiment ids and the statistics that support it |

---

## 4. Quality signal ladder

Most real pipelines have no reference transcripts. paribus uses the best signal available and climbs when it is not confident enough.

| Rung | Signal | Cost | Notes |
|---|---|---|---|
| 1 | **Output heuristics**: text where VAD finds no speech, repetition loops, compression ratio, words per second of speech out of range, known filler phrases, empty output | free | model-agnostic |
| 1 | **Model-specific confidence**: e.g. `no_speech_prob`, `avg_logprob` for Whisper-family models, word confidences from APIs | free | declared by the ASR adapter profile |
| 2 | **Cross-model disagreement**: run a second ASR model, preferably from another family, and measure disagreement (WER between the two) | compute | strong without labels; the two models' errors should not be correlated |
| 3 | **Gold labels**: reference transcripts if the user has them, or a small set paribus asks for | human time | paribus chooses which records to label (disagreements, slice boundaries), not a random sample |

A model-specific signal is only as good as the model and runtime that produce it: Whisper turbo in faster-whisper returns `no_speech_prob` 0.0 on every clip, so its usefulness is measured per model and runtime, never assumed from the model family.

Built so far (`engine/signals/`): rung 1. A signal reads one feature row (one channel of one record) and the text the model wrote, and answers twice: a `score` (higher is worse, so reliability can rank rows without a threshold) and a `flag` at its threshold, the yes/no slice search counts; either is None when the signal cannot say, which is no answer, not a healthy row. Each names the symptom it is evidence of (`hallucination`, `high_error`). Built-in types: `threshold` (one feature above or below a value: compression ratio, repetition, words per second of speech, the `asr_model` confidences), `text_without_speech`, `empty_with_speech` and `phrases`; a plugin adds its own with `register_signal`. `config/signals/default.yaml` holds the defaults: Whisper's own thresholds where they exist (compression 2.4, log-probability −1.0, no-speech 0.6), starting points elsewhere.

Gold (`engine/gold.py`) judges two symptoms from a reference transcript with the ASR bench's scoring: `hallucination` (any text on a clip without speech; on speech, at least 3 inserted units that are also at least 20% of the reference) and `high_error` (error rate at least 0.3), thresholds in `GoldConfig`. A record without a reference, a failed transcription and, until test sets carry truth per channel, a multi-channel record get no gold. `engine/reliability.py` measures each signal against gold on its own symptom, overall and per stratum: confusion counts, precision and recall with Wilson 95% intervals, AUROC of the score, rows the signal could not answer, and strata with too few rows marked. `bench/signals.md` runs it over a test set.

Every signal has a measured reliability: once some gold labels exist, paribus reports how well each cheaper signal agrees with gold, and weights them accordingly. A finding states which rung it rests on.

---

## 5. System overview

```
 paribus CLI ──► Session (LangGraph, SQLite checkpointer)
                   │  frame → profile → signal → slice → fix → experiment → report
                   │
                   │ MCP tools (typed, validated)
                   ▼
 ┌─────────────────────── Analysis Engine (deterministic, no LLM) ──────────────────────────┐
 │ Data        manifest loader, sampling, held-out splits, content hashes                     │
 │ Features    feature packs (audio, ASR output, model-specific); cached per content hash      │
 │ Signals     ladder rungs 1-3, reliability vs gold                                            │
 │ Slices      rule search over features, lift/support/CI, multiple-testing correction         │
 │ Impact      share of traffic, share of symptom, cost, latency per slice                     │
 │ Experiments paired A/B of fixes on held-out samples, side-effect metrics, statistics        │
 └───────────┬─────────────────────────────────────────────────┬───────────────────────────┘
             │ ASR adapters / fix components                   │
             ▼                                                 ▼
  in-process │ HTTP server │ sidecar │ user pipeline   Store (SQLite + feature cache + raw results)
                                                               │
 LLM layer (provider-neutral, profiles, record/replay) ◄── Session    ▼
                                                        Report (markdown + plots)
```

Rules that hold the design together:
- **Numbers come only from the engine.** The report reads the store. A finding whose statistics the store does not support is rejected by the claim verifier.
- **The agent never touches raw audio.** It sees features, aggregates, and short transcript excerpts (which can be turned off, section 12).
- **Actions are tool calls with validated arguments.** No shell, no arbitrary code on the user's data in Stage 1.
- **No vendor SDK in the core**, for the agent's LLM and for ASR models alike: both are adapters.

### 5.1 Audio contract

- **Nobody changes the audio silently.** What a module receives is what the step before handed on. Only a pre-processing module the user switched on changes it: chunking, trim, denoise, or a resample to the working rate (for example 16 kHz, once, at the start). A module whose model needs another rate resamples the copy it got, and hands the original on.
- **The rate is a setting of the module, not a constant.** Silero VAD, ECAPA language ID and faster-whisper work at 16 kHz, the EfficientAT tagger at 32 kHz. Analysis modules that sit beside the chain (tagger, VAD, LID for features) read the original record, so they never depend on what pre-processing did.
- **Channels are never mixed.** Averaging the two sides of a call mixes two speakers. Every component answers per channel (VAD spans, tag scores, language scores, transcripts), and features keep the channel.
- **No track is dropped.** A webm, mkv or mp4 from a meeting, streaming or browser recorder carries one audio track per participant. A record reads one track (`track`); a file with several tracks becomes one record per track in one group (`engine/tracks.py`), and reading it without naming a track is an error. The track is part of the record's identity, so of the feature cache key.
- **Time stays the file's time.** A track can have holes (a muted participant, lost packets). The samples are the frames back to back, as any decoder gives them, so no silence is invented for a model to hallucinate on; the decoded audio's `timeline` says where each continuous piece sits in the file, from the frames' timestamps. Time in the group = `offset` + the timeline's file time for a local time.
- **Merged back, scored per speaker.** Per-track transcripts merge into one transcript of the recording, segments in time order and labelled `(track, channel)`, overlaps listed (`components/asr/merge.py`). A recording is scored per speaker (cpWER with the speakers known) and with speakers ignored; the difference counts words heard right on the wrong track, as bleed makes them (`components/asr/recording_scoring.py`). Several speakers on one channel is diarization (section 10.4), not this.
- **Decoding is done once**, in memory; files are never rewritten.

### 5.2 Extension points

Every component kind has a registry: `register_vad`, `register_tagger`, `register_lid`, `register_asr` (and `register_family` for prompted transformers models), `register_source` for data, `register_op` for test-set operations. A user adds their own model, source or operation from a module of their own, named in the config (`plugins:`) and imported by `engine/plugins.py` (next to the config file too, so it needs no packaging); nobody edits a paribus module to customize it. Built-in components are registered the same way.

---

## 6. Feature packs

A feature pack declares features, how to compute them, their type and a human-readable description the agent can read. Packs are registered by name; a new pack is a class plus a registration.

**`audio` (Stage 1)**: duration, sample rate, channels, codec; loudness, peak, clipping ratio; estimated SNR; speech ratio, number of speech segments and longest non-speech gap (from a public VAD); music and noise probability (from a public audio-tagging model); spoken-language probability (from a public language-ID model); near-duplicate fingerprint. All per channel.

**`asr_output` (Stage 1)**: empty output; words, words per second of detected speech; repetition ratio; compression ratio; non-speech-text ratio (text during VAD silence, using timestamps when available); language of the text vs detected spoken language.

**`asr_model` (Stage 1, per adapter)**: confidence-type values the model exposes (e.g. `no_speech_prob`, `avg_logprob`, word confidence).

Feature extractors use public models and libraries only. Each was chosen on its own benchmark in T0 (the guides in [bench](../bench/README.md) say how, and how to rerun them on your audio):

| Component | Choice | Why, and the limits found |
|---|---|---|
| VAD | **Silero v6**, threshold 0.5 by default, 0.7 when the VAD trims audio before ASR; WebRTC as the baseline | Silero holds up under music, noise and telephone audio; WebRTC calls most music and noise speech. Any VAD fires on the other speaker leaking into a channel (bleed): that is a fix to make, not a VAD to choose ([vad](../bench/README.md)) |
| Audio tagger | **EfficientAT mn10** for music; AST as the fallback | Finds added music even at SNR 20 and is much faster than AST. Both are weak on noise, so noise comes from the SNR estimate, not the tagger, until a follow-up shows otherwise ([tagger](../bench/tagger.md)) |
| Language ID | **SpeechBrain ECAPA VoxLingua107**, 5 s windows, `log_mean` pooling, restricted to the languages the pipeline expects; 3 s windows to find a switch inside a clip | The closed list is worth the most (open mode errs into tail languages). Under 3 s of speech the answer is not trusted ([lid](../bench/lid.md)) |

Built so far (`engine/features/`): the packs `audio` (everything above but language and the near-duplicate fingerprint; SNR is estimated from the VAD (speech power over pause power), a rough number), `asr_output` (all but text vs spoken language; the text-in-silence ratio needs word timestamps and is empty without them) and `asr_model` (duration-weighted mean, min and max of each signal its config names, `segment_no_speech_prob_max` and the like; None where the model gives none); the rest come next. A pack answers per channel, one row per channel of the audio, or one row about all channels when a transcript does not say which channel spoke; a failed transcription is a row with `failed` set, not a gap. Every pack of a run shares one VAD and one tagger (`config/features/default.yaml` names them and the packs), so speech ratio and words per second of speech use the same speech; a `RecordContext` decodes a record at most once and asks each component at most once. What is expensive (VAD spans, tagger scores, level statistics, transcripts) is cached by content hash with a fingerprint of the component's settings and package versions, so re-running an investigation does not recompute it; the derived numbers are recomputed, which costs microseconds. A new pack is a class plus `register_pack`. Loudness is BS.1770 integrated loudness from `pyloudnorm` (the `features` extra). `bench/features.md` runs the packs over a test set.

**One value per record.** A stratum axis needs one number per record, but packs answer per channel. `record_values` (`engine/features/record_values.py`) combines the channels' numbers by the rule each feature declares (`FeatureSpec.across_channels`: `min`, `max`, `mean`, or `same`, the value if every channel agrees, else none; unset is `mean` for numbers and `same` for text and bools). Loudness takes `min` (the quietest channel), peak and clipping `max`, duration, sample rate, channel count and codec `same`. Audio is never mixed for this, only the numbers. A feature a pack gives only on the mixed row (`channel=None`, e.g. transcript features) is used as it is. A record with several channels also keeps each channel's own number under `<feature>.ch<N>`, so an axis can be cut on one channel (`key: speech_ratio.ch1`).

**A short feature set.** The full list is for exploring; a run can compute fewer. `keep` in the features config names, per pack, the features of that pack to compute (`keep: {audio: [snr_db, speech_ratio]}`); a pack it does not name keeps all of its features, and a name that does not exist is an error. `bench.portrait` proposes the list from a features run: it looks at the input features only (what the ASR wrote is a signal, not a property of the input), groups features that move together (Spearman) and keeps the one of each group that separates best ([portrait](../bench/portrait.md)).

**Duplicates** are a feature of the whole set, not of one record, so they are not a pack: `duplicate_features` (`engine/features/duplicates.py`) gives every record `duplicate_count` (records with the same file bytes, track and channel, itself included) and `is_duplicate`, and `merge_feature_values` joins them with the packs' values. Near-duplicates (the same recording re-encoded or trimmed) need an audio fingerprint and are not found yet.

---

## 7. Slices and impact

The engine searches for slices; the agent steers the search and interprets it.

- **Candidates** come from three sources: the agent's hypotheses ("silence produces hallucinations"), single-feature thresholds scanned by the engine, and shallow decision-tree rules (depth ≤ 3) fitted to separate symptomatic from healthy samples.
- **Statistics per slice**: support (share of traffic), symptom rate inside and outside, lift, confidence intervals (bootstrap), and multiple-testing correction across all slices tried.
- **Impact per slice**: share of the symptom it explains, audio minutes and money (from the cost model), processing time.
- **Overlap**: slices are reported with their overlaps, so the report does not double count.
- A slice is a candidate, not a cause. Only an experiment turns it into a finding about what to change.

Built so far (`engine/slices/`, `engine/impact.py`, `engine/slice_search.py`): a frame row is a record/channel with merged features, a nullable signal flag, a group and optional costs (audio seconds, money and wall time). A slice is a conjunction of numeric comparisons and categorical or boolean equality/inequality; missing values never match, even for inequality. Candidates come from hypotheses, a shallow tree (depth at most 3) and single-feature thresholds; search ranks and selects them, retaining hypotheses, and returns overlaps and impact. Support counts all rows, but rates use answered rows; lift is the inside rate divided by the outside rate, and is undefined if either rate is unavailable or the outside rate is zero. The lift interval bootstraps whole groups; the two-sided pooled z-test p-value is not cluster-adjusted. Benjamini–Hochberg correction counts every distinct candidate tried, including those screened out. Thresholds are chosen on the same data as the statistics, so a held-out experiment must confirm the slice. Impact includes traffic, symptom share and measured resource totals and shares; an unmeasured required value makes the affected impact `None`, not a partial sum. Impact is row-level, not population-weighted or deduplicated across channels. The no-agent baseline is threshold search plus the tree without agent hypotheses.

Known problems, found by running it on a built population (section 14), and the rework they call for:
- Slices over features that come from the model's own output (`no_speech_prob` and the like) are tautologies: they describe the symptom, not the input. The search takes only input features, from an explicit list.
- Many near-identical thresholds on correlated features fill the report. Correlated features are clustered and one slice per cluster is reported.
- A slice is confirmed on held-out records and needs a minimum effect size, not only a small p-value.
- No search runs on a signal with fewer than 5 positives.
- Constants (maximum overlap, depth, minimum support) live in config, not in code.

If the reworked search still reports mostly false slices, the approach is revisited, not tuned further.

---

## 8. Fixes and experiments

| Fix type | Examples |
|---|---|
| filter | drop inputs in a slice (no speech, duplicates, wrong language) |
| preprocess | trim non-speech with a public VAD, resample, loudness-normalise, denoise |
| route | send a slice to another model or path |
| model / runtime / parameters | another ASR model, the same weights in another runtime, decoding parameters or runtime defaults exposed by the adapter |
| chunking | re-chunk the pipeline's pieces, merge short ones (with overlap), pack short records of different groups into one request to meet a per-request billing minimum |
| user-defined | a Python callable the user registers as a fix |

Candidates the T0 benchmarks already point at:
- **Cross-channel gating** on stereo calls: keep a channel's speech only where that channel is louder than the other, because every VAD fires on the other speaker's leak.
- **Closed language list** for LID and forced language for ASR, from the languages the traffic actually has.
- **Split by language**: find a switch with 3 s LID windows, transcribe each part with its language forced, instead of letting the model translate or garble the insert.
- **VAD trim** at a stricter threshold before ASR, against hallucinations on music, noise and silence.
- **Runtime defaults**: the same Whisper weights loop on a long clip under music with faster-whisper's defaults (beam 5, temperature fallback, previous text as context) and do not with greedy decoding in transformers.

**Chunking is an experiment, not a default.** Cutting audio into pieces for ASR (by VAD, fixed windows, with overlap) and its parameters belong to the experiment. The questions are whether to cut at all and, if so, how, judged by a latency/accuracy trade-off (for example 2% worse accuracy for 20% lower latency may be worth it), including reassembly, and compared as uncut, cut and ground truth where there is one. Reassembly needs word timestamps (to remove words duplicated at an overlap and to measure what a seam loses), so they are a requirement, not an extra (section 10.4).

**Fixes that change the record set** (chunking, merging, packing) carry an offset map: `(out_start, out_end, source_record, source_start)` for every output span, covering cuts, merges and overlaps. Results are mapped back and compared per group (`group_id` + `offset`), words duplicated at an overlapping seam are removed, and the side effects are measured: words lost or misattributed at a seam, context from one record bleeding into another. Packing records of different groups is allowed only where the user's privacy or tenant rules allow it; that is a precondition of the fix, not a side effect.

**Experiment protocol**
- Held-out sample, never used to find the slice.
- Paired design: the same inputs through the unchanged pipeline and the fixed one.
- Primary metric: the symptom rate on the chosen signal rung.
- Cost from the cost model, which knows the provider's billing unit, per-request minimum and rounding, so a fix that shortens audio but adds requests is priced honestly.
- **Side effects are first-class**: WER on the gold subset if any, speech wrongly removed (measured with a reference model or gold on what the fix cut), inputs wrongly dropped, latency, cost.
- Statistics: paired bootstrap CIs, effect sizes, multiple-testing correction across fixes.
- Repeat runs where the pipeline is non-deterministic; timing metrics use warmup and interleaving.
- When several fixes combine, leave-one-out shows what each contributes.

A fix is recommended only if it improves the symptom significantly and its side effects stay within limits the user set (default: no significant WER increase on gold, speech removed < 1%).

---

## 9. Agent

### 9.1 Graph (LangGraph)

```
frame → profile → signal → slice → fix → experiment → report
                    ▲                         │
                    └── (budget / confidence)◄┘
```

- **frame**: turn the symptom into signals and hypotheses; decide the sample size.
- **profile**: read the feature landscape; note anomalies (huge silence share, mixed languages).
- **signal**: pick signal rungs; ask for labels when rungs disagree.
- **slice**: steer slice search, read results, inspect example excerpts of top slices.
- **fix**: propose fixes per slice, with the expected effect and the side effect to watch.
- **experiment**: run, read statistics, accept or reject.
- **report**: findings only from verified experiments, plus open questions.

### 9.2 State

```python
class SessionState(TypedDict):
    session_id: str
    symptom: Symptom
    sample: SampleRef  # manifest hash, split ids
    signals: list[SignalRef]
    hypotheses: list[Hypothesis]  # statement, status, evidence ids
    slices: list[SliceRef]
    experiments: list[ExperimentRef]
    findings: list[Finding]
    budget: Budget  # wall, compute minutes, llm_usd, labels requested, used_*
    status: Literal["running", "done", "aborted"]
```

### 9.3 Tools (MCP)

| Tool | Purpose |
|---|---|
| `describe_data` | sample size, available outputs, gold coverage, adapters |
| `profile(features?)` | feature distributions |
| `compute_signal(rung, params)` | per-sample symptom flags and reliability |
| `request_labels(selection, n)` | queue samples for human labelling |
| `search_slices(target_signal, features?, constraints?)` | ranked slices with statistics |
| `slice_examples(slice_id, n)` | feature rows and short transcript excerpts |
| `slice_impact(slice_id)` | traffic, symptom share, cost, latency |
| `run_fix_experiment(fix, slice_id?, n?)` | paired experiment on held-out data |
| `compare(experiment_ids)` | statistics between experiments |
| `record_finding(claim, refs)` | checked by the claim verifier |

### 9.4 Guardrails
- Budget caps (wall time, compute, LLM spend, number of labels asked); on exhaustion the session reports what it has.
- Claim verifier: a finding must cite slices or experiments whose stored statistics support it (direction, significance, the metric named).
- Loop guard: repeated identical tool calls or stalled hypotheses force a strategy change, then a report.
- Context cap per LLM request from the model profile (default 100K tokens); the agent sees summaries and small excerpts only.

---

## 10. ASR adapters

paribus ships no ASR model. A model is an `Asr` (`components/asr/`):

```python
class Asr(Protocol):
    languages: Sequence[str]  # what the model card says it knows
    forces_language: bool  # can it be told which language to expect

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]: ...

    # framework, versions, device, precision, build
    def runtime(self) -> dict[str, str]: ...

    # every setting applied, the runtime's defaults included
    def settings(self) -> dict[str, Any]: ...

    def close(self) -> None: ...
```

One transcript per channel; `language=None` leaves the language to the model.

The system under test is a **pipeline** (`components/asr/pipeline.py`): a model, what its signals mean and what it costs, built from one YAML mapping (`name`, `asr`, `cost`, `signals`). `Pipeline.transcribe(record)` returns a `Transcription`: the transcripts, the wall time and the engine's own time, the price, and the error when the model failed (section 10.2).

- **Signals** (`signals.py`): a `SignalSpec` says how to read one raw signal: its level (word, segment, transcript), scale (`probability`, `logprob`, `ratio`, `value`) and whether higher is `better`, `worse` or `neutral`. Each ASR type declares the signals it gives next to its `register_asr` (`register_signals`); the pipeline's YAML adds or overrides them, and a signal nobody declared is reported, not used. A declaration is a meaning, not trust: reliability is measured against gold (section 4).
- **Cost** (`cost.py`): `per-audio` bills the audio as hosted APIs do (unit, rounding increment, minimum and fee per request, optionally per channel); `compute` bills wall time at an hourly price. Other bills are added with `register_cost`. A failed request is priced too.

- **User pipeline**: the user's own pipeline, with its own preprocessing, registered as an ASR type from a plugin, so it can be the system under test; [examples/user_pipeline](../examples/user_pipeline/README.md) puts per-channel peak normalization in front of any registered model. A service is reached with `openai-http` or a sidecar instead.
- **Offline mode**: if the user already has outputs (production transcripts), profiling, signals and slices work without re-running anything. Only experiments need an adapter. Both are a `TranscriptSource` (`sources.py`): `ExistingOutputs` reads `record.output`, or the named `record.outputs[name]` when it is given a name (`existing:<name>` in reports), split by the channel its segments name, or kept as one transcript for all channels marked `per_channel=False` when they name none; such outputs carry no time and no price, since paribus did not measure them.
- **Stored runs** (`stored.py`): `StoredPipeline` keeps each successful run in the feature cache, keyed by the audio, the ASR settings, the language the model was told and `runtime()` (unstable entries such as a log path left out). The price is not stored but computed on read, so a new tariff needs no new transcription; a failed run is not stored.

### 10.1 The runtime is a dimension

The same weights behave differently in faster-whisper, transformers, whisper.cpp, vLLM or a user's own engine: chunking, a built-in VAD, decoding defaults, quantization. So a comparison is a grid of **model × runtime × settings**, and paribus helps choose the runtime, not only the model.

- One entry is one model in one runtime with one set of settings. Each runtime is its own type; its settings are typed fields named and defaulted as the runtime names them, and `options` passes anything else through as written (unchecked, reported back by `settings()`).
- **Measured as deployed.** Production ASR runs on GPUs, so runtimes that exist only on a Mac (MLX) are not supported, not even as plugins. No wrapper of ours may change a runtime's build, version or defaults, or add latency the native runtime does not have: whisper.cpp is built from the user's checkout with the user's flags, not taken from someone's Python binding.
- Every run records `runtime()` and `settings()`; without both, two runs cannot be told apart or repeated. Speed is reported twice: `rtf` from the engine's own time where it reports one, `wall_rtf` for the whole round trip.

| Type | Runtime |
|---|---|
| `faster-whisper` | CTranslate2 |
| `whisper-transformers` | Whisper in Hugging Face transformers |
| `transformers-asr` | any other ASR model transformers carries (Parakeet, Canary, Qwen3-ASR, wav2vec2...); prompted families added with `register_family` |
| `openai-http` | any server with OpenAI's `/v1/audio/transcriptions` (vLLM, speaches, whisper.cpp server, the user's own); what the server does on top of the model is unknown, so `settings()` says `server_defaults: unknown` and the user declares what they know in `server_notes` |
| `sidecar` | any engine in its own process, speaking the [sidecar protocol](sidecar-protocol.md) (length-prefixed JSON over stdin/stdout): the whisper.cpp shim in `native/whisper_shim`, NeMo in `sidecars/nemo` (its own venv and lock), the user's C++, Rust, Go or C# service. Python sidecars use the dependency-free `paribus-sidecar` SDK; `make sidecar-check` checks one before it enters a grid |

No paid cloud ASR APIs for now; a hosted model is reached through `openai-http` when needed.

### 10.2 Failures and language are results

- **A model that fails on a clip** (a port that cannot take audio past its encoder's length, a sidecar that died) does not stop the run: the clip is recorded as `failed` with the error, and how often a model breaks is part of its result. paribus does not chunk long audio for a model that does not; how it copes past its training length is measured.
- **No skip for "cannot detect a language".** A model run without a language that writes garbage (Canary prompted as English translating Spanish) has given its answer; it is measured, not excused.
- **Where the language comes from** is compared in four modes: `auto` (the model decides), `forced-lid` (an external LID's answer), `hybrid` (the LID only when the model is unsure or disagrees, both runs paid for) and `oracle` (the truth, the ceiling). A model that cannot be told the language runs in `auto` only, and the skips are counted.

### 10.3 Models chosen in T0

Candidates for the default and the disagreement reference, from a smoke on the Mac ([asr](../bench/asr.md)): **Qwen3-ASR 1.7B** (best overall, no text on non-speech), **Parakeet TDT 0.6B v3** (fast, no text on non-speech, 25 European languages only, cannot be told the language), **Canary 1B v2** (in transformers and in the NeMo sidecar; in transformers it fails on audio past its encoder's length, so long audio is an open question), and **Whisper large-v3-turbo**, fastest in whisper.cpp, because many deployed pipelines use it (it writes "Thank you." over music). The final picks come from the full grid on a GPU (RTX 3080), with Voxtral served by vLLM added.

### 10.4 After ASR (planned)

Three components the pipeline often runs after the model, each needing its own benchmark and component type:
- **Timestamps**: not every model gives them and the ones given are often imprecise; the question per setup is whether a forced aligner is needed (truth: LibriSpeech word alignments). Chunking with overlap depends on them (section 8).
- **Diarization**: who spoke when, for mono recordings of several speakers. Low priority; one speaker per channel or track is a different case (section 5.1).
- **Formatting / ITN**: the model's own punctuation and number formatting (Whisper has invented whole segments doing it) versus a separate text-normalization step, and currency, date and number formats.

### 10.5 Load profile

Cost per request does not say how many GPUs a budget such as "at most 70 at peak" needs; that depends on the traffic shape. `engine/load/` holds it.

- **Arrivals** (`arrivals.py`): one `Arrival(start_s, duration_s, key)` per request the pipeline received (a recording, a group or a chunk, whatever the user's pipeline counts as one), in seconds from the first arrival. Sources are registered like cost models (`register_arrivals`): `csv` reads the user's log (seconds or ISO times, durations in s or ms); `arrivals_from_records` takes the start from a record's `meta`. A log with no duration column is not enough: the duration is what keeps a GPU busy.
- **Shapes** (`shapes.py`): `poisson`, `diurnal` and `bursty` build arrivals when no log exists. They are constant-rate segments filled by a seeded Poisson process, with durations drawn from real records. A shape is a scenario to size against, never evidence of the user's traffic (section 1, "What counts as evidence"), and reports mark it as synthetic.
- **Profile** (`profile.py`): `build_profile` gives the peak number of requests in flight (a request is in flight for its audio duration, one that starts as another ends reuses its slot), when it first happens, the time-weighted mean and p50/p95/p99 of concurrency, requests and audio seconds per window, and the duration quantiles. Peak concurrency is the sizing number for streaming ASR; an offline pipeline that may queue work uses the audio per window instead.
- **Sizing** (`sizing.py`): `gpus_needed(profile, ServiceModel)` gives the GPUs at peak, p95 and on average. `ServiceModel` is `throughput_x` (audio seconds per GPU second, 1 / RTF, measured on the target GPU in the setup that would run in production, never assumed), a `utilisation` target below 1 for headroom, and a mode: `realtime` sizes by requests in flight, `offline` by the audio arriving per window, to be finished within it. `fleet_cost_per_hour` prices the peak fleet with a `compute` cost. The throughput comes from the runs of level 0A and level 1; this module only converts.

None of the public ASR datasets used here (AMI, Earnings-22) carries real arrival times, so real traffic comes from the user's log; the shapes are for what-if questions.

### 10.6 The pipeline as nodes

A pipeline is a list of **nodes**, one per step of the experiment flow (section 1): VAD trim, language ID, chunking, ASR, merge. Today's `Pipeline` (ASR, signals, cost) is the special case with one `asr` node. Without nodes the user's own pipeline (transformers, Whisper large-v2, their VAD, the built-in language ID) cannot be described, and one component cannot be swapped in an experiment.

- A node takes a `Flow` (the record, the audio pieces with their offset in the record's time, the language, the transcripts, the time each node took) and returns the next one. `describe()` gives its settings and runtime, as `Asr.settings()` does. Nodes are registered with `register_node`, so a user's plugin adds one the way a built-in does (section 5.2).
- **Audio contract** (section 5.1): a node that changes audio (`vad-trim`, `chunk`) is in the pipeline only because the user switched it on, and keeps the offset map (section 8). Channels are never mixed; every node answers per channel.
- **Language** comes from a `lid` node in one of the four modes of section 10.2.
- **Price and usage** count requests, that is pieces: a chunked record is several billed requests.
- YAML gets `nodes:`; the old `asr`/`cost`/`signals` form stays and means `nodes: [asr]`.
- **Swapping one node** is a change of one entry of `nodes:`. The description of the pipeline that produced a set's outputs (nodes, runtimes, settings) is stored beside the set, so an experiment re-runs the same records with one node changed.
- Overlap at a chunk seam is removed with word timestamps (section 10.4), so chunking with overlap waits for them; the first chunking node cuts without overlap.

### 10.7 Run and measure

Running the pipeline as it is comes before any change (section 1, fit to constraints).

- **Measurement** (`engine/measure.py`): per record and per node, the time, `rtf` and `wall_rtf` (section 10.1), with warmup and repeats; failures counted as results (section 10.2).
- **Throughput is not latency.** One request at a time gives latency. The `throughput_x` that `gpus_needed` takes (section 10.5) is the audio seconds one GPU finishes per second when it is kept busy, so it is measured under load with several clients at once, on the target GPU, in the setup that would run in production. A runtime reached over a process or a network boundary (`openai-http`, `sidecar`) can be loaded this way; an in-process runtime is measured one request at a time and reported as latency only, never as saturated throughput.
- **Metrics** (`engine/metrics.py`): a registry (`register_metric`), so a user adds entity, number or punctuation metrics without editing a paribus module. The strict score (today's NFKC, casefold, no punctuation) is what production gets; a normalized score next to it is what the model heard. Both are reported per stratum, with the error kinds (substitutions, deletions, insertions).

---

## 11. LLM layer

The agent's own LLM goes through one internal protocol; providers are adapters, and no vendor SDK is in the core.

```python
class ChatModel(Protocol):
    profile: ModelProfile

    def complete(self, request: ChatRequest) -> ChatResponse: ...
    def count_tokens(self, request: ChatRequest) -> int: ...
```

Adapters: `anthropic`, `openai_compat` (OpenAI, Ollama, vLLM, OpenRouter, …), `replay`, `fake`. Model profiles (`config/models/*.yaml`, pydantic-validated) hold context limits, tiered pricing, capabilities and strategy names (`structured_output`, `context_trim`, `cost`). A vendor changing terms means editing a profile. A rule DSL is a possible extension, added only if data plus named strategies stop being enough.

Planned agent profiles: Haiku 5.5 (main), Sonnet 5.5 (comparison), a local model via Ollama (free, fully offline).

---

## 12. Privacy

Audio and transcripts are the user's data, often personal.
- Everything runs locally; features and statistics never leave the machine.
- The agent's LLM receives feature summaries, slice statistics and, by default, short transcript excerpts. `privacy: no_text` removes transcript text from everything sent to a remote LLM; `privacy: local_only` refuses any non-local LLM profile.
- Transcript excerpts pass through a redaction step (emails, phone numbers, long digit strings) before they reach a remote model.
- Audio is never sent to the agent's LLM.

---

## 13. Reproducibility

- **Analysis** (features, signals, slices, statistics, reports) is a pure function of the stored data and cached features. `paribus report --session <id>` recomputes it exactly.
- **Agent decisions** are reproduced by record/replay: each LLM response is stored in a cassette keyed by the hash of the normalised request plus provider, model and profile hash; in replay a miss is a hard error.
- **Experiments** that call ASR models store their outputs (`StoredPipeline`, section 10), so re-analysis does not re-transcribe; a stored run is marked `cached` and keeps the times measured when it ran. Re-running them is a new experiment, compared honestly.
- `paribus demo` and CI run in replay mode: no key, no network, no model download.

---

## 14. Test suite and benchmark

paribus must prove it finds real causes and does not invent them. Two tools beside the package (`testsets/` and `bench/`, nothing in `paribus` depends on them) give it data with a known truth:

- **[testsets](../testsets/README.md)** builds sets from public speech, damaged on purpose. A YAML recipe names the speech sources (Hugging Face datasets at pinned revisions, folders, manifests; each with its license), the backgrounds (music, noise, filtered by license) and the conditions, each a chain of operations: mix at an SNR, pad with silence or a noise floor, codecs (μ-law, low-bitrate opus), gain, resample, long clips joined from consecutive phrases, pieces split the way a pipeline would, two-speaker stereo calls with cross-channel bleed, code-switch inserts of another language. Sources and operations are plugins (`register_source`, `register_op`). The design is **paired**: every condition holds the same phrases, so a difference comes from the condition. A recipe can instead be a **population**, where each phrase gets one condition in set shares and some clips come again as duplicates: the input for slice recovery, with the true slices and their shares known. The truth is built in: `speech_segments` (exact from forced alignments, or utterance bounds only, marked as such), `language_spans`, the background and SNR mixed in. Rebuilds are byte-identical, and `sources.json` records every input's revision and license. The data is never committed. A recipe with `design: observed` builds no corruption: it takes the user's real records as a source reads them (audio, the pipeline's own `output`, `meta` with symptom flags such as `meta.flag.hallucination`) into a manifest and `sources.json`, with the audio left in place or copied byte for byte. A pipeline output is never turned into gold.
- **[bench](../bench/README.md)** scores components on those sets with the same protocols paribus runs (VAD, tagger, LID, ASR), from YAML grids, writing `clips.jsonl`, `summary.csv` per stratum and `run.json` (runtime, applied settings, skips, failures, code version, machine). It is how the T0 components were chosen, and how a user checks them on their own audio.
- **WildASR** and similar public ASR robustness sets for realistic conditions (planned).

Per the evidence rules (section 1), these sets measure sensitivity to known corruption; whether a feature or a fix matters is decided on real data.

Measured:
- **Slice recovery** (`bench.recovery`, [bench/recovery.md](../bench/recovery.md)), a failed measurement, kept as a lesson. On the t3 population the no-agent baseline found the padding and silence slices only as one merged `speech_ratio` slice, and 35% (hallucination) to 50% (high_error) of its reported slices were false, mostly near-duplicate thresholds on correlated features. By the rule fixed before the run the baseline was weak. The evaluation itself is being removed; the search is reworked (section 7), and the corrupted population stays as a test of sensitivity only.
- **Fix verification**: does an experiment accept the fixes that truly help and reject the ones that do not? Is side-effect damage (speech removed) detected?
- **Signal reliability**: how well rungs 1-2 track gold (`bench.signals` for rung 1).
- **Baseline without agent**: compute all features, fit a decision tree, report its rules. paribus has to beat it, or match it with fewer false findings and a better explanation; if it does not, the report says so.
- **Resume**: kill a session at a random step, resume in replay, require the same report.

---

## 15. Configuration and secrets

- Layered settings via pydantic-settings: code defaults → `config/base.yaml` → `config/<env>.yaml` (`PARIBUS_ENV`: dev, ci, live) → `PARIBUS_*` env vars.
- `paribus.yaml` describes one dataset and pipeline; it is the user's file.
- Dependencies are extras: one per component (`vad`, `tagger`, `lid`, `hf`) and one per ASR runtime (`faster-whisper`, `whisper-transformers`, `transformers-asr`), so a grid installs only what it compares. The torch build is chosen per environment by mutually exclusive extras: `cpu` (CI, machines without a GPU) and `cu132` (CUDA 13.2, the GPU runs); `uv sync --all-extras` needs `--no-extra` for one of them. Engines with dependencies that conflict with ours (NeMo) live in a sidecar with their own environment and lock.
- Secrets: profiles name a secret, never a value. Resolution: env var → `*_FILE` → OS keychain (`[keychain]` extra). Held as `SecretStr`, no `.env` autoload; a test asserts that no secret reaches cassettes, logs, results or spans.

---

## 16. Observability
- OpenTelemetry spans for every graph node, LLM call, tool call and experiment, exported to Arize Phoenix (`[tracing]` extra).
- Every session records its config hash: `paribus.yaml`, profiles, feature-pack versions, prompt versions.

---

## 17. Repo layout

```
paribus/
  src/paribus/
    agent/        graph.py  state.py  guards.py  prompts/
    engine/       audio.py  data.py  hf.py  registry.py  types.py  strata.py  sampling.py
                  features/  (feature packs: audio, asr_output, asr_model; context.py, runner.py)
                  signals/  (rung-1 signals: registry, built-ins)  gold.py  reliability.py
                  slices/  (frame, rules, stats, candidates, tree)  slice_search.py  impact.py
                  tracks.py  plugins.py  experiments.py  verifier.py
    components/   vad/  tagger/  lid/  asr/  (each: protocol and registry in __init__.py,
                  the built-in runtimes, scoring.py for its benchmark)
    fixes/        filters.py  preprocess.py  routing.py
    tools/        mcp_server.py
    llm/          protocol.py  factory.py  profiles.py  strategies/  providers/  cassettes.py
    store/        results.py  feature_cache.py
    report/       report.py  plots.py
    label/        cli_labeler.py
    settings/     app.py  secret_providers.py
    cli.py
  config/         base.yaml  dev.yaml  ci.yaml  live.yaml  models/  features/  asr/
  testsets/       test-set builder and recipes (data itself is not committed)
  bench/          component benchmarks and their grids
  sidecars/       sdk/ (paribus-sidecar, no dependencies)  nemo/ (own pyproject and lock)
  native/         whisper_shim/ (C++ whisper.cpp sidecar, built from the user's checkout)
  examples/       user_pipeline/ (a plugin pipeline); demo dataset manifest + recorded session (planned)
  cassettes/
  docs/           architecture.md  sidecar-protocol.md  sessions/ (annotated example investigations)
  tests/          unit/paribus/<package>/test_<file>.py  integration/
  Makefile  pyproject.toml  README.md
```

---

## 18. Stage 1 scope - definition of done

No fixed timebox: usefulness on real data comes before dates. Work is ordered in **levels**; a level depends only on the ones before it, and inside a level the groups (sub-stages) are independent. The task board holds the cards under the same names.

**Level 0, run and measure.** Nothing later works without it.
- [ ] A. Run the user's pipeline as modules, as it is, and measure it with trustworthy metrics (normalisation, ITN, error kinds, per stratum).
- [ ] B. Real records enter test sets as they are: with outputs, a symptom flag, partial gold, several named outputs (including other providers').
- [ ] C. A short, interpretable portrait of each input.
- [x] D. A load profile (arrival shape, concurrency, peak) and the GPUs it needs at a measured throughput.
- [ ] E. Word-timestamp accuracy.
- [ ] F. Cleanup of what the levels above made redundant.

**Level 1, resources and symptoms.** Latency and throughput under load, cost and GPUs at peak; symptom signals without gold with their reliability; contrast sampling; the results store.

**Level 2, experiments and diagnosis.** The as-is report; the experiment engine (paired, held-out, side effects first-class); flagged-versus-healthy contrast; evaluation without a reference (cross-model disagreement, a judge, labelling by selection).

**Level 3, answers.** Fit to constraints; chunking as an experiment; the fix library; cause of a symptom by module swap; provider comparison; regression cases and calibrated synthetic sets.

**Level 4, the agent.** The LangGraph agent with checkpointed state, budget, claim verifier and loop guard; the LLM layer; the CLI and MCP tools; `demo` and CI in replay mode; the README with one annotated investigation.

Done so far: data loading from a folder, a manifest or a Hugging Face dataset; the components chosen on benchmarks (T0); sampling per stratum and held-out splits; test sets with corruption recipes and populations; multi-track input; the feature packs; rung-1 signals with gold reliability; the first slice search and impact.

**Priority if something has to give**: Level 0 and the experiment engine first; routing fixes last.

## 19. Stage 2
- More fixes (denoise, loudness, chunking strategies via public components) and parameter search for fixes.
- Streaming and segment-level inputs, not only whole files.
- Diarization for mono recordings (section 10.4).
- `paribus mcp` for interactive use from Claude Code and similar clients.
- Feature packs for other modalities (text pipelines, vision) through the same engine.
- Agent model comparison across profiles.
- Embeddings in slice search (clusters of similar audio), next to the interpretable features.

---

## 20. Decisions

| Decision | Choice |
|---|---|
| Name | paribus |
| Stage 1 domain | ASR pipelines |
| Agent framework | LangGraph (checkpointer required for long sessions) |
| Numbers | computed only by the engine; claims verified against the store |
| Models | ASR models and agent LLMs are both adapters; no vendor lock-in |
| Fix components | public libraries/models or user-provided only |
| Data | the user's own data for investigations; public datasets and synthetic corruption only for paribus's own tests and examples |
| Evidence | real data decides; synthetic sets measure sensitivity to known corruption; sampling and reporting per stratum |
| Audio | nobody changes it silently: only a switched-on pre-processing module does, and a module resamples to its own rate from what it got; analysis modules beside the chain read the original; per-channel answers, never a downmix; every track read, one record per track, file time kept through a timeline instead of invented silence |
| Extension | registries and plugins for every component kind; no user edits a paribus module |
| ASR runtime | a grid dimension (model × runtime × settings), every setting reachable (typed fields + `options`); measured as deployed, GPU in production, no Mac-only runtimes, no wrappers that change the runtime |
| Engines outside our environment | sidecar protocol v1 (whisper.cpp shim, NeMo, the user's own engine) |
| ASR cloud APIs | none for now |
| Model failures | recorded as `failed` per clip, never fatal; no skip for a model that cannot detect a language |
| VAD | Silero v6 (0.5 default, 0.7 for trim); WebRTC baseline |
| Audio tagger | EfficientAT mn10, music only; AST fallback |
| Language ID | ECAPA VoxLingua107, 5 s windows, `log_mean`, closed language list; 3 s windows for switches; under 3 s of speech not trusted |
| Torch | build per environment through mutually exclusive extras |
| Goal | pick a budget-fitting combination of models, runtimes, parameters and approaches for a balanced accuracy/latency trade-off, and find and change the faulty part of an existing pipeline |
| Experiment flow | input data, pre-processing, transcription, post-processing, metrics, evaluation; modules are units that can be switched on and off |
| Pipeline | a list of nodes (VAD trim, language ID, chunk, ASR, merge) registered like other components; the old one-model form stays |
| Throughput | measured under load on the target GPU; in-process runtimes report latency only |
| Chunking | an experiment (cut or not, and how), judged on latency against accuracy, not a default |
| Pipeline outputs | never taken as the reference; judged by signals, disagreement or a judge |
| Reproducibility | analysis recomputable from stored data; agent decisions via record/replay |
| Agent tracing | Arize Phoenix |
| Packaging | uv, src layout, Python ≥ 3.13 (dev on 3.14) |

Open:
1. Final ASR picks (default and disagreement reference) from the full grid on a GPU, with Voxtral via vLLM; runtime defaults (faster-whisper's looping under music) as an experiment there.
2. Default thresholds for "acceptable side effects".
3. Post-ASR components: whether a forced aligner is needed for timestamps, which diarization, which formatting / ITN (section 10.4).
4. A noise signal: the taggers are weak on noise. T8 looked per class (`bench.tagger_classes`):
   on missed noise the models mostly hear the right classes at low confidence, so the
   groups were fixed only where they had a gap (non-voice body sounds joined `noise`,
   +1 point found overall). The noise signal is to come from an SNR estimate;
   musical files in the MUSAN noise pool distort the truth.
5. Words lost at a chunk seam: WER does not show them; the benchmark needs its own check.
6. A stereo file as one record with per-channel truth, for pipelines that send stereo whole.
7. Canary on long audio in the NeMo sidecar.
