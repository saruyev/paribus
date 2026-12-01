# Your own pipeline as the system under test

paribus measures the pipeline you run, not a bare model. If your pipeline does something
before the model (normalization, filtering, trimming), register it as an ASR type from a
module of your own and name the module in `plugins:`. Nothing in paribus is edited.

- [`my_pipeline.py`](my_pipeline.py): a pipeline type `my-pipeline` that normalizes each
  channel's peak and hands the audio to any registered model (`inner`).
- [`pipeline.yaml`](pipeline.yaml): the pipeline with faster-whisper inside, a GPU cost
  model and the signal declarations.

What a plugin must keep:

- **The audio contract**: take the audio as it comes (its rate, all its channels), never
  mix channels, resample only a copy, return one transcript per channel.
- **`runtime()` and `settings()`** must change whenever your preprocessing does: stored
  transcriptions are keyed by them, so a changed step must not return old results.
- **Signals** are looked up by your type's name. Declare the inner model's signals in the
  YAML (as here), or call `register_signals("my-pipeline", ...)` in the plugin.

When you do not need a plugin: a pipeline that is a service is reached with
`openai-http` (anything with OpenAI's `/v1/audio/transcriptions`), and one in another
language with the [sidecar protocol](../../docs/sidecar-protocol.md).
