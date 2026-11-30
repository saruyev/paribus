"""Speech recognition models, as small as the T0 benchmark needs them.

paribus ships no ASR model of its own. An `Asr` wraps a public model (Qwen3-ASR,
Parakeet, Whisper) or the user's own one behind one small protocol: audio in, one
`Transcript` per channel out, with the language either left to the model or forced.

Like every component, an ASR model gets the audio as the pipeline has it and never mixes
channels: `transcribe_channels` resamples a private copy and runs the model on each
channel. A model says which languages it knows (`AsrConfig.languages`) and whether it
can be told which one to expect (`forces_language`), so a caller never asks a model for
something it cannot do and reads the failure as an error rate.

The same weights behave differently in different frameworks (faster-whisper,
transformers, whisper.cpp, MLX): chunking, a built-in VAD, decoding defaults and
quantization all differ. So the framework is part of what is compared, each pair of
model and framework is its own type, and every model reports what it ran on
(`runtime()`) and every setting it actually applied, the framework's defaults included
(`settings()`). Without both, two runs cannot be told apart or repeated.

The full pipeline adapter (cost model, model-specific signals, decoding parameters) is
a later step; this protocol is what choosing a model needs. Models are built from YAML
by `build_asr`, and a new one is added with `register_asr`, never by editing this module.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paribus.engine.audio import AudioData, Samples, per_channel
from paribus.engine.registry import Registry
from paribus.engine.types import Transcript, normalize_language

# What a model wrapper supplies: one channel at the model's rate, and the language to
# expect (None: the model decides) -> its transcript.
type TranscribeOne = Callable[[Samples, str | None], Transcript]


class Asr(Protocol):
    """A speech recognition model, as the rest of paribus sees it."""

    @property
    def languages(self) -> Sequence[str]:
        """Return the codes of the languages the model can transcribe."""
        ...

    @property
    def forces_language(self) -> bool:
        """Return True if the model can be told which language to expect."""
        ...

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Return one transcript per channel; `language` None leaves it to the model."""
        ...

    def runtime(self) -> dict[str, str]:
        """Return what the model runs on: framework, its version, device, quantization."""
        ...

    def settings(self) -> dict[str, Any]:
        """Return every setting actually applied, the framework's own defaults included."""
        ...

    def close(self) -> None:
        """Free the model (its weights, GPU memory); it cannot transcribe afterwards."""
        ...


class AsrConfig(BaseModel):
    """Settings every ASR model has.

    Attributes:
        type: The registered ASR type.
        name: Tells two configs of one type apart in reports; defaults to `type`.
        languages: ISO 639-1 codes of the languages the model can transcribe, as its
            authors state them. A caller is refused a language outside them.
        threads: CPU threads the model may use; one by default, so speeds compare fairly.
        options: Framework settings no field describes, passed to the framework as they
            are. They are not checked here, so a typo fails in the framework or not at
            all; `settings()` shows what was applied.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None
    languages: list[str] = Field(min_length=1)
    threads: int = Field(default=1, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("languages", mode="before")
    @classmethod
    def _quoted(cls, value: Any) -> Any:
        """Refuse a code YAML turned into a boolean, and say how to fix it.

        Unquoted, `no` (Norwegian) reads as false, and the plain type error would not say why.

        Raises:
            ValueError: If an entry is a boolean.
        """
        if isinstance(value, list) and any(isinstance(code, bool) for code in value):
            raise ValueError(
                "a language code read as true/false: YAML reads an unquoted no, yes, on "
                "or off as a boolean, so quote the codes ('no')"
            )
        return value

    @field_validator("languages")
    @classmethod
    def _codes(cls, value: list[str]) -> list[str]:
        """Normalize every code, so `EN` and `en` are one language."""
        return [normalize_language(code) for code in value]

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


def check_language(asr: Asr, language: str | None) -> None:
    """Refuse a request the model cannot serve, before any audio is decoded.

    Raises:
        ValueError: If `language` is not one the model knows, or is given to a model
            that cannot be told the language.
    """
    if language is None:
        return
    if not asr.forces_language:
        raise ValueError(f"this model cannot be told the language, got {language!r}")
    if language not in asr.languages:
        raise ValueError(f"the model does not transcribe {language!r}, only {list(asr.languages)}")


def transcribe_channels(
    audio: AudioData, sample_rate: int, transcribe: TranscribeOne, language: str | None
) -> list[Transcript]:
    """Transcribe every channel of a copy at `sample_rate`: the usual body of `transcribe`.

    A model wrapper only has to supply `transcribe`, for one channel at a time.
    """
    return per_channel(audio, sample_rate, lambda samples: transcribe(samples, language))


# ASR types by the `type` key of their config.
ASRS: Registry[AsrConfig, Asr] = Registry("ASR")


def register_asr[C: AsrConfig](
    asr_type: str, config_cls: type[C], factory: Callable[[C], Asr]
) -> None:
    """Make `asr_type` buildable by `build_asr`; a type can be registered only once.

    Raises:
        ValueError: If `asr_type` is already registered.
    """
    ASRS.register(asr_type, config_cls, factory)


def build_asr(raw: Mapping[str, Any]) -> Asr:
    """Build an ASR model from its YAML settings, validated by the config of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return ASRS.build(raw)


# The built-in types register themselves on import, the way a user's plugin does; none of
# them imports its framework until a model is built.
from paribus.engine.features import (  # noqa: E402, F401
    faster_whisper_asr,
    openai_http_asr,
    sidecar_asr,
    transformers_asr,
    whisper_transformers_asr,
)
