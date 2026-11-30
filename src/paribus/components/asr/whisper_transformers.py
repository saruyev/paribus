"""Whisper on Hugging Face transformers: the `whisper-transformers` ASR type.

The same weights as faster-whisper, decoded differently, which is the point of having
both. Out of the box transformers decodes greedily, with no temperature fallback and no
thresholds, and it reads long audio one of two ways (`long_form`):

- `sequential`: window after window, each one starting where the last one's text ended,
  the way the original Whisper does it (`model.generate` on the whole clip);
- `chunked`: overlapping 30-second chunks decoded independently, then stitched at the
  overlaps (the `automatic-speech-recognition` pipeline with `chunk_length_s`). Faster
  in batches, and how words get lost or doubled at the seams.

transformers gives text and timestamps but, unlike faster-whisper, no per-segment
`avg_logprob` or `no_speech_prob`: which runtime exposes which signal is itself
something the benchmark shows.

The language Whisper detects is read back in both modes. `sequential` detects it the way
`generate` does when it is not told (one decoder step on the first 30 s), keeps the
probability as the transcript's `language_probability`, and passes the language on, so
the work done is the same as `generate`'s own. `chunked` leaves detection to the
pipeline, which detects per chunk and reports only the language, so it has no
probability; the first chunk's language is the transcript's.
"""

import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field

from paribus.components.asr import (
    AsrConfig,
    check_language,
    register_asr,
    transcribe_channels,
)
from paribus.components.asr.signals import register_signals
from paribus.components.asr.whisper_common import (
    LANGUAGE_PROBABILITY,
    WHISPER_LANGUAGES,
    iso_code,
    whisper_code,
)
from paribus.engine.audio import AudioData, Samples
from paribus.engine.types import TextSegment, Transcript

# One piece of decoded text: (start s, end s or None when Whisper gave none, text).
type Piece = tuple[float, float | None, str]


@dataclass(frozen=True)
class Decoded:
    """What one channel decoded to.

    Attributes:
        pieces: The text, piece by piece.
        language: Whisper's code of the language it wrote in, None if unknown.
        probability: How sure Whisper was of a language it detected; None when it was
            told the language, or the mode does not say.
    """

    pieces: list[Piece]
    language: str | None
    probability: float | None = None


# What the loader builds: one channel at 16 kHz and the language code Whisper wants
# (None: detect) -> what it decoded.
type Decode = Callable[[Samples, str | None], Decoded]


# What transformers does when the generation config leaves a value None.
_WHEN_UNSET: dict[str, Any] = {"num_beams": 1, "temperature": 0.0, "do_sample": False}


class WhisperTransformersConfig(AsrConfig):
    """Settings of Whisper on transformers.

    None leaves a value to the model's own generation config, which is what transformers
    does by default.

    Attributes:
        model: Hugging Face repo of the weights.
        revision: Commit sha of the weights; pin it so a rerun uses the same.
        device: `cpu`, `cuda` or `mps`.
        dtype: `float32`, `float16` or `bfloat16`.
        long_form: `sequential` or `chunked`, see the module docstring.
        chunk_length_s: For `chunked`, the chunk length; Whisper sees at most 30 s.
        stride_length_s: For `chunked`, the overlap on each side of a chunk; None is
            transformers' default, a sixth of the chunk.
        batch_size: For `chunked`, chunks decoded at once.
        num_beams: Beams in beam search; 1 is greedy.
        temperature: One temperature, or several tried in turn (the fallback).
        compression_ratio_threshold: With a fallback, retry text more repetitive than this.
        logprob_threshold: With a fallback, retry text less likely than this.
        no_speech_threshold: Drop a window the model thinks is silence beyond this.
        condition_on_prev_tokens: For `sequential`, prompt each window with the last text.
    """

    type: Literal["whisper-transformers"] = "whisper-transformers"
    languages: list[str] = Field(default_factory=lambda: list(WHISPER_LANGUAGES), min_length=1)
    model: str = "openai/whisper-large-v3-turbo"
    revision: str | None = None
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    long_form: Literal["sequential", "chunked"] = "sequential"
    chunk_length_s: float = Field(default=30.0, gt=0, le=30)
    stride_length_s: float | None = Field(default=None, ge=0)
    batch_size: int = Field(default=1, ge=1)
    num_beams: int | None = Field(default=None, ge=1)
    temperature: float | list[float] | None = None
    compression_ratio_threshold: float | None = None
    logprob_threshold: float | None = None
    no_speech_threshold: float | None = Field(default=None, ge=0, le=1)
    condition_on_prev_tokens: bool | None = None

    def generation(self) -> dict[str, Any]:
        """The arguments of `generate` this config sets, `options` included.

        None ones are left out, so the model's generation config decides them.
        """
        fields = {
            "num_beams": self.num_beams,
            "temperature": tuple(self.temperature)
            if isinstance(self.temperature, list)
            else self.temperature,
            "compression_ratio_threshold": self.compression_ratio_threshold,
            "logprob_threshold": self.logprob_threshold,
            "no_speech_threshold": self.no_speech_threshold,
            "condition_on_prev_tokens": self.condition_on_prev_tokens,
        }
        return {key: value for key, value in fields.items() if value is not None} | self.options


@dataclass(frozen=True)
class Loaded:
    """A loaded model and what is known about it, as `load_whisper_transformers` finds them.

    Attributes:
        decode: Decodes one channel with the configured long-form mode.
        runtime: Framework, versions, device and precision, for `runtime()`.
        defaults: The model's generation config, the defaults behind every None field.
    """

    decode: Decode
    runtime: dict[str, str]
    defaults: dict[str, Any]


class WhisperTransformersAsr:
    """Whisper on transformers, one channel at a time at 16 kHz."""

    sample_rate = 16000

    def __init__(self, config: WhisperTransformersConfig, loaded: Loaded) -> None:
        """Keep a loaded model; `load_whisper_transformers` builds one from the config."""
        self._config = config
        self._loaded: Loaded | None = loaded

    @property
    def languages(self) -> Sequence[str]:
        """The configured languages; Whisper's by default."""
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        """Whisper can be told the language."""
        return True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Transcribe every channel, the language forced or left to Whisper."""
        check_language(self, language)
        return transcribe_channels(audio, self.sample_rate, self._one, language)

    def runtime(self) -> dict[str, str]:
        """Versions of `transformers` and torch, device and precision."""
        return dict(self._open().runtime)

    def settings(self) -> dict[str, Any]:
        """What decoding actually used.

        That is the model's generation config, what transformers does when that config says
        nothing, what this adapter always sets, and the fields.

        A None in the generation config is not a setting; it means "greedy, no
        fallback", so the effective value is reported instead.
        """
        config = self._config
        reading: dict[str, Any] = {
            "long_form": config.long_form,
            "dtype": config.dtype,
            "task": "transcribe",
            "return_timestamps": True,
        }
        if config.long_form == "chunked":
            stride = config.stride_length_s
            reading |= {
                "chunk_length_s": config.chunk_length_s,
                "stride_length_s": config.chunk_length_s / 6 if stride is None else stride,
                "batch_size": config.batch_size,
            }
        defaults = self._open().defaults
        unset = {key: value for key, value in _WHEN_UNSET.items() if defaults.get(key) is None}
        return defaults | unset | reading | config.generation()

    def close(self) -> None:
        """Drop the model, so its weights are freed before the next model loads."""
        self._loaded = None
        gc.collect()

    def _open(self) -> Loaded:
        """The loaded model.

        Raises:
            RuntimeError: If the model was closed.
        """
        if self._loaded is None:
            raise RuntimeError("this whisper-transformers model was closed")
        return self._loaded

    def _one(self, samples: Samples, language: str | None) -> Transcript:
        """Transcribe one channel; keep Whisper's timestamps as segments and its language."""
        decoded = self._open().decode(samples, whisper_code(language))
        duration = samples.shape[0] / self.sample_rate
        segments = [
            TextSegment(start=start, end=max(duration if end is None else end, start), text=text)
            for start, end, text in ((s, e, t.strip()) for s, e, t in decoded.pieces)
            if text
        ]
        signals = {}
        if decoded.probability is not None:
            signals["language_probability"] = decoded.probability
        return Transcript(
            text=" ".join(segment.text for segment in segments),
            segments=segments,
            signals=signals,
            language=iso_code(decoded.language),
        )


def load_whisper_transformers(config: WhisperTransformersConfig) -> WhisperTransformersAsr:
    """Load the weights once, here, so only transcription is timed.

    Raises:
        ImportError: If transformers or torch is not installed.
    """
    try:
        import torch
        import transformers
    except ImportError as error:
        raise ImportError(
            "ASR type 'whisper-transformers' needs the extra: "
            "pip install 'paribus[whisper-transformers]'"
        ) from error
    torch.set_num_threads(config.threads)
    dtype = getattr(torch, config.dtype)
    processor = transformers.AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
        config.model, revision=config.revision
    )
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
        config.model, revision=config.revision, dtype=dtype
    ).to(config.device)
    model.eval()
    if config.long_form == "chunked":
        decode = _chunked(config, model, processor)
    else:
        decode = _sequential(config, model, processor)
    runtime = {
        "framework": "transformers",
        "version": transformers.__version__,
        "torch": torch.__version__,
        "device": config.device,
        "dtype": config.dtype,
        "model": config.model,
    }
    defaults = {
        key: value
        for key, value in model.generation_config.to_dict().items()
        if not isinstance(value, dict)
    }
    return WhisperTransformersAsr(config, Loaded(decode, runtime, defaults))


def _sequential(config: WhisperTransformersConfig, model: Any, processor: Any) -> Decode:
    """Decode with `generate` on the whole clip: window after window, as Whisper does."""
    import torch

    window = 30 * WhisperTransformersAsr.sample_rate

    def decode(samples: Samples, language: str | None) -> Decoded:
        """One channel; audio over 30 s goes through transformers' long-form path."""
        long = samples.shape[0] > window
        features = processor(
            samples,
            sampling_rate=WhisperTransformersAsr.sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
            **({"truncation": False, "padding": "longest"} if long else {}),
        )
        dtype = next(model.parameters()).dtype
        inputs = features.input_features.to(config.device, dtype)
        probability = None
        with torch.inference_mode():
            if language is None:
                language, probability = detect_language(model, inputs)
            ids = model.generate(
                inputs,
                attention_mask=features.attention_mask.to(config.device),
                language=language,
                task="transcribe",
                return_timestamps=True,
                **config.generation(),
            )
        pieces = decoded_pieces(
            processor.tokenizer.decode(ids[0], skip_special_tokens=True, output_offsets=True)
        )
        return Decoded(pieces, language, probability)

    return decode


def _chunked(config: WhisperTransformersConfig, model: Any, processor: Any) -> Decode:
    """Decode overlapping 30-second chunks independently and stitch them (the pipeline)."""
    import transformers

    pipe = transformers.pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=config.chunk_length_s,
        stride_length_s=config.stride_length_s,
        batch_size=config.batch_size,
        device=config.device,
    )

    def decode(samples: Samples, language: str | None) -> Decoded:
        """One channel through the pipeline, with Whisper's timestamps and language."""
        generate = config.generation() | {"task": "transcribe"}
        if language:
            generate["language"] = language
        result: Any = pipe(  # one input gives one dict, though typed as a list
            {"raw": samples, "sampling_rate": WhisperTransformersAsr.sample_rate},
            return_timestamps=True,
            return_language=True,
            generate_kwargs=generate,
        )
        chunks = result.get("chunks", [])
        pieces = [
            (float(chunk["timestamp"][0] or 0.0), _end(chunk["timestamp"][1]), chunk["text"])
            for chunk in chunks
        ]
        return Decoded(pieces, language or chunk_language(chunks))

    return decode


def detect_language(model: Any, inputs: Any) -> tuple[str, float]:
    """Whisper's language for the first 30 s of `inputs`, and how sure it is.

    The same computation as transformers' `detect_language`, which `generate` runs when
    it is not told the language: one decoder step after the start token, the logits kept
    to language tokens. Done here so the softmax is kept, not only its argmax.
    """
    import torch

    config = model.generation_config
    start = torch.full((inputs.shape[0], 1), config.decoder_start_token_id, device=inputs.device)
    logits = model(
        input_features=inputs[:, :, :3000], decoder_input_ids=start, use_cache=False
    ).logits[0, -1]
    ids = list(config.lang_to_id.values())
    probabilities = torch.softmax(logits[ids].float(), dim=-1)
    best = int(probabilities.argmax())
    token = list(config.lang_to_id)[best]  # "<|es|>"
    return token[2:-2], float(probabilities[best])


def chunk_language(chunks: Sequence[dict[str, Any]]) -> str | None:
    """Whisper's code for the language of the first chunk that has one.

    The pipeline names languages in full ("spanish"); Whisper's tokenizer maps them back.
    """
    from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

    for chunk in chunks:
        if chunk.get("language"):
            code: str | None = TO_LANGUAGE_CODE.get(str(chunk["language"]))
            return code
    return None


def decoded_pieces(decoded: dict[str, Any]) -> list[Piece]:
    """Turn one decoded sequence into pieces: its timestamped offsets, or all its text.

    `decode` gives `{"text": ..., "offsets": [...]}` for one sequence (`batch_decode`
    gives the same dict with lists, which is why one sequence is decoded at a time).
    Whisper may give no timestamps at all; then the whole text is one open piece.
    """
    offsets = decoded.get("offsets") or []
    if not offsets:
        return [(0.0, None, str(decoded.get("text", "")))]
    return [
        (float(offset["timestamp"][0]), _end(offset["timestamp"][1]), str(offset["text"]))
        for offset in offsets
    ]


def _end(value: Any) -> float | None:
    """A chunk's end time; Whisper leaves the last one open (None) when it is cut off."""
    return None if value is None else float(value)


register_asr("whisper-transformers", WhisperTransformersConfig, load_whisper_transformers)
register_signals("whisper-transformers", [LANGUAGE_PROBABILITY])
