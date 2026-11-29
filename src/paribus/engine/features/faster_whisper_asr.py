"""Whisper on faster-whisper (CTranslate2): the `faster-whisper` ASR type.

faster-whisper is how many deployed pipelines run Whisper. Its defaults differ from
other Whisper runtimes (beam search of 5, a temperature fallback, an optional built-in
Silero VAD), so its settings are fields here with the framework's own defaults: a grid
can change any of them, and `settings()` reports all of them. Anything not described by
a field goes through `options`, straight into `WhisperModel.transcribe`.

The module imports `faster_whisper` only when a model is built, so a grid loads without
it; the built type is registered the same way a user's plugin would register its own.
"""

import gc
import inspect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import Field

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.asr import (
    AsrConfig,
    check_language,
    register_asr,
    transcribe_channels,
)
from paribus.engine.types import TextSegment, Transcript, Word

# Whisper's languages as ISO 639-1 codes. Whisper writes Javanese as `jw`; `haw` and
# `yue` have no two-letter code and are left out.
# fmt: off
WHISPER_LANGUAGES = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "he",
    "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko",
    "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my",
    "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk",
    "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr",
    "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh",
]
# fmt: on
# Our code -> Whisper's, where they differ.
_WHISPER_CODE = {"jv": "jw"}
# `transcribe` arguments set per call or not about decoding, left out of `settings()`.
_PER_CALL = {"language", "log_progress"}


class FasterWhisperConfig(AsrConfig):
    """Settings of Whisper on faster-whisper; the defaults are faster-whisper's own.

    Attributes:
        model: A size faster-whisper knows (`large-v3-turbo`, `large-v3`, `small`), a
            Hugging Face repo of CTranslate2 weights, or a local folder.
        revision: Commit sha of the weights on the Hub; pin it so a rerun uses the same.
        device: `cpu`, `cuda` or `auto`.
        compute_type: CTranslate2 precision: `int8`, `int8_float16`, `float16`,
            `bfloat16`, `float32`, or `default` (what the weights were saved in).
        beam_size: Beams in beam search; 1 is greedy decoding.
        temperature: Sampling temperatures tried in turn when a result fails the
            thresholds below (the "temperature fallback").
        compression_ratio_threshold: A result more repetitive than this is retried.
        log_prob_threshold: A result less likely than this (mean log probability) is
            retried.
        no_speech_threshold: A window the model thinks is silence with more than this
            probability, and that fails `log_prob_threshold`, is dropped.
        condition_on_previous_text: Give the previous window's text as a prompt; helps
            consistency, and is how repetition loops spread.
        vad_filter: Cut silence with faster-whisper's built-in Silero VAD first.
        vad_parameters: Settings of that VAD, as faster-whisper's `VadOptions` names them.
        word_timestamps: Return words with times and probabilities.
    """

    type: Literal["faster-whisper"] = "faster-whisper"
    languages: list[str] = Field(default_factory=lambda: list(WHISPER_LANGUAGES), min_length=1)
    model: str = "large-v3-turbo"
    revision: str | None = None
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    compute_type: str = "default"
    beam_size: int = Field(default=5, ge=1)
    temperature: list[float] = Field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    compression_ratio_threshold: float | None = 2.4
    log_prob_threshold: float | None = -1.0
    no_speech_threshold: float | None = Field(default=0.6, ge=0, le=1)
    condition_on_previous_text: bool = True
    vad_filter: bool = False
    vad_parameters: dict[str, Any] | None = None
    word_timestamps: bool = False


class FasterWhisperModel(Protocol):
    """The part of `faster_whisper.WhisperModel` used here, so tests can fake it."""

    def transcribe(self, audio: Samples, **kwargs: Any) -> tuple[Iterable[Any], Any]:
        """Return the segments (a lazy iterator) and the transcription info."""
        ...


@dataclass(frozen=True)
class Loaded:
    """A loaded model and what is known about it, as `load_faster_whisper` finds them.

    Attributes:
        model: The model, its weights in memory.
        runtime: Framework, versions, device and precision, for `runtime()`.
        defaults: The framework's defaults for every `transcribe` argument, so
            `settings()` reports the ones no field or option set.
    """

    model: FasterWhisperModel
    runtime: dict[str, str]
    defaults: dict[str, Any] = field(default_factory=dict)


class FasterWhisperAsr:
    """Whisper on faster-whisper, one channel at a time at 16 kHz."""

    sample_rate = 16000

    def __init__(self, config: FasterWhisperConfig, loaded: Loaded) -> None:
        """Keep a loaded model; `load_faster_whisper` builds one from the config."""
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
        """faster-whisper and CTranslate2 versions, device and precision."""
        return dict(self._open().runtime)

    def settings(self) -> dict[str, Any]:
        """Every `transcribe` setting: the framework's defaults, then fields and options."""
        return self._open().defaults | self._decoding()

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
            raise RuntimeError("this faster-whisper model was closed")
        return self._loaded

    def _decoding(self) -> dict[str, Any]:
        """The keyword arguments of `WhisperModel.transcribe`, but the language."""
        config = self._config
        fields = {
            "beam_size": config.beam_size,
            "temperature": config.temperature,
            "compression_ratio_threshold": config.compression_ratio_threshold,
            "log_prob_threshold": config.log_prob_threshold,
            "no_speech_threshold": config.no_speech_threshold,
            "condition_on_previous_text": config.condition_on_previous_text,
            "vad_filter": config.vad_filter,
            "vad_parameters": config.vad_parameters,
            "word_timestamps": config.word_timestamps,
        }
        return fields | config.options

    def _one(self, samples: Samples, language: str | None) -> Transcript:
        """Transcribe one channel; the segments are read here, inside the timed call."""
        code = _WHISPER_CODE.get(language, language) if language else None
        segments, info = self._open().model.transcribe(samples, language=code, **self._decoding())
        parts = [_segment(segment) for segment in segments]
        return Transcript(
            text=" ".join(part.text for part in parts if part.text),
            segments=parts,
            signals={"language_probability": float(info.language_probability)},
        )


def _segment(segment: Any) -> TextSegment:
    """One faster-whisper segment, its signals kept under faster-whisper's names."""
    words = [
        Word(
            text=word.word.strip(),
            start=word.start,
            end=max(word.end, word.start),
            signals={"probability": word.probability},
        )
        for word in segment.words or []
    ]
    return TextSegment(
        start=segment.start,
        end=max(segment.end, segment.start),
        text=segment.text.strip(),
        words=words or None,
        signals={
            "avg_logprob": segment.avg_logprob,
            "compression_ratio": segment.compression_ratio,
            "no_speech_prob": segment.no_speech_prob,
            "temperature": float(segment.temperature or 0.0),
        },
    )


def load_faster_whisper(config: FasterWhisperConfig) -> FasterWhisperAsr:
    """Load the weights once, here, so only transcription is timed.

    Raises:
        ImportError: If faster-whisper is not installed.
    """
    try:
        import ctranslate2
        import faster_whisper
    except ImportError as error:
        raise ImportError(
            "ASR type 'faster-whisper' needs the extra: pip install 'paribus[faster-whisper]'"
        ) from error
    model = faster_whisper.WhisperModel(
        config.model,
        device=config.device,
        compute_type=config.compute_type,
        cpu_threads=config.threads,
        revision=config.revision,
    )
    runtime = {
        "framework": "faster-whisper",
        "version": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
        "device": config.device,
        "compute_type": str(getattr(model.model, "compute_type", config.compute_type)),
        "model": config.model,
    }
    signature = inspect.signature(faster_whisper.WhisperModel.transcribe).parameters
    defaults = {
        name: parameter.default
        for name, parameter in signature.items()
        if parameter.default is not inspect.Parameter.empty and name not in _PER_CALL
    }
    return FasterWhisperAsr(config, Loaded(model, runtime, defaults))


register_asr("faster-whisper", FasterWhisperConfig, load_faster_whisper)
