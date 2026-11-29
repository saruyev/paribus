# Sidecar protocol, version 1

A sidecar is a process that holds an ASR engine in memory and answers paribus over
stdin/stdout. paribus does not care what it is written in: the C++ reference
(`ws-sidecar`), your own C++ service, or a Rust, Go or C# binding. If it speaks this
protocol, `type: sidecar` can benchmark it.

It is an experiment harness, not a transcription service: no queues, retries or auth.

## Transport

- paribus starts the process from `command` and owns its stdin and stdout.
- **stdout carries only protocol frames.** Logs, whisper.cpp's prints included, go to
  stderr; paribus saves stderr to the run's log.
- Every message is one frame: a 4-byte little-endian unsigned length, then that many
  bytes of UTF-8 JSON.
- A `run` request is followed by a second, raw part: `n_samples` float32 values,
  little-endian, mono, at the `sample_rate` the sidecar declared in `hello`. paribus
  resamples its own copy and sends one channel per request.

## Requests and responses

Every response has `"ok": true`, or `"ok": false` with `"error": "<why>"`. A failed
request does not end the process; a fatal failure exits non-zero.

### hello

paribus sends it first and refuses a sidecar whose `protocol` differs.

```json
{"op": "hello", "protocol": 1}
```

```json
{"ok": true, "protocol": 1,
 "sample_rate": 16000,
 "workers": 2,
 "languages": ["en", "es", "..."], "forces_language": true,
 "engine":  {"name": "whisper.cpp", "version": "1.8.x", "commit": "<git sha>",
             "build_flags": ["GGML_CUDA=1"], "system_info": "<whisper_print_system_info>",
             "backends": ["CUDA"]},
 "binding": null,
 "model":   {"path": "ggml-large-v3-turbo-q5_0.bin"},
 "ctx_params": {"use_gpu": true, "flash_attn": true, "gpu_device": 0}}
```

- `engine` is the library doing the work; `binding` is what wraps it (`{"name":
  "whisper-rs", "version": "0.14"}`), `null` for the C++ reference. They are reported
  apart because many bindings ship their own copy of whisper.cpp: when two sidecars'
  `engine.commit` differ, the report labels the comparison "binding + engine", not
  "binding".
- `ctx_params` are the load-time settings actually applied.

### run

```json
{"op": "run", "id": 7, "n_samples": 195000,
 "params": {"language": "es", "strategy": "beam", "beam_search.beam_size": 5}}
```

then the samples. `params` are the engine's own settings by its own names (for
whisper.cpp, the `whisper_full_params` field names); a missing `language` means auto.
Every request starts from the engine's defaults: nothing carries over between runs.
An unknown key or a bad value is an error, never silently ignored.

```json
{"ok": true, "id": 7,
 "engine_ms": 812.4,
 "state_ms": 41.0,
 "language": "es",
 "params": {"strategy": "beam", "beam_search.beam_size": 5, "no_context": true, "...": "..."},
 "segments": [{"t0": 0.0, "t1": 5.0, "text": "La religión mayor ...",
               "no_speech_prob": 0.01,
               "tokens": [{"text": " La", "p": 0.97, "plog": -0.03, "special": false}]}],
 "timings": {"encode_ms": 300.1, "decode_ms": 410.2}}
```

- `engine_ms`: measured by the sidecar around the engine call only (samples in memory to
  result in memory), so framing and JSON are not in it. For a binding it includes the
  binding's own cost, which is what a binding comparison is about. paribus measures the
  round trip separately; the difference is the transport.
- `state_ms`: optional, the cost of preparing the engine for this request (the C++
  reference allocates a fresh `whisper_state` per run, see below), timed apart from
  `engine_ms`.
- `params`: every setting applied, defaults included, not only the ones sent.
- `segments[].tokens` and `no_speech_prob` are optional; paribus computes `avg_logprob`
  from non-special tokens when they are there.
- `timings` is optional: the engine's own breakdown, when it can report it per request.
  (whisper.cpp's `whisper_get_timings` belongs to the context, not to a per-request
  state, so the C++ reference leaves it out when `workers > 1`.)

With `workers > 1` paribus may send several runs before reading; responses carry the
request's `id` and may come back in any order.

### shutdown

```json
{"op": "shutdown"}
```

The sidecar answers `{"ok": true}`, frees the model and exits 0. paribus sends it from
`close()`; a sidecar still alive a few seconds later is killed and the run logs it.

## Checking a sidecar

```
paribus sidecar check -- ./my-sidecar --model ggml-large-v3-turbo.bin
```

It sends `hello`, one `run` on a short known clip with a forced language, a `run` with
an unknown parameter (which must fail without killing the process), then `shutdown`,
and validates every response against the protocol's JSON schema.
