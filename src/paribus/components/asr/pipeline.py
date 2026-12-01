"""The ASR pipeline under test: a model, what its signals mean, and what it costs.

An `Asr` answers "what was said". An experiment also needs to know what the answer cost
and took, which of the model's signals mean what, and that a model which fell over gave
an answer too (architecture section 10.2). A `Pipeline` puts the three together, built
from one YAML mapping:

```yaml
name: turbo-fw
asr: {type: faster-whisper, model: large-v3-turbo, languages: [en, es]}
cost: {type: compute, price_per_hour: 0.35}
signals: []  # extra or overriding declarations, see `signals.py`
```

`Pipeline.transcribe` takes one record and returns a `Transcription`: one transcript per
channel, the wall time and the engine's own time, the price, and the error when the
model failed. A model failure is a result, kept and counted; a record that does not
decode or a language the model cannot be told is the caller's error and is raised.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paribus.components.asr import Asr, build_asr, check_language
from paribus.components.asr.cost import CostModel, Usage, build_cost
from paribus.components.asr.signals import SignalKey, SignalSpec, declared_signals
from paribus.engine.audio import load_audio
from paribus.engine.types import SampleRecord, Transcript

# The transcript signal in which a runtime reports its own engine time (sidecar protocol).
_ENGINE_MS = "engine_ms"


class PipelineConfig(BaseModel):
    """A pipeline as written in YAML.

    Attributes:
        name: The pipeline's name in reports and stored results.
        asr: The ASR model's settings, as `build_asr` takes them; `type` is required.
        cost: The cost model's settings, as `build_cost` takes them; None leaves
            transcriptions unpriced.
        signals: Signal declarations added to the ASR type's own, or replacing them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    asr: dict[str, Any]
    cost: dict[str, Any] | None = None
    signals: list[SignalSpec] = Field(default_factory=list)

    @field_validator("asr")
    @classmethod
    def _has_type(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Require the ASR `type` here, so signals can be looked up before the model loads.

        Raises:
            ValueError: If `type` is missing or not a string.
        """
        if not isinstance(value.get("type"), str):
            raise ValueError("asr needs a 'type', the registered ASR type to build")
        return value


@dataclass(frozen=True)
class Transcription:
    """What a pipeline gave for one record, run now, read from the cache or found ready.

    Attributes:
        transcripts: One transcript per channel; empty when the model failed.
        wall_ms: The round trip of the model call, as paribus timed it; None when
            paribus did not run it (the pipeline's existing output).
        engine_ms: The engine's own time, summed over channels, when every channel's
            transcript reports one; None otherwise.
        cost: The price of the request in the cost model's currency; None without a
            cost model or without usage. A failed request is priced too: its time and
            its call were paid.
        usage: What the request used, so it can be priced again by another cost model;
            None when paribus did not run it.
        error: `ErrorType: message` when the model failed, else None.
        per_channel: False when `transcripts` holds one transcript for all channels
            mixed, as an existing output that does not say which channel spoke gives.
        cached: True when the transcripts and times come from an earlier run.
    """

    transcripts: tuple[Transcript, ...]
    wall_ms: float | None
    engine_ms: float | None
    cost: float | None
    usage: Usage | None = None
    error: str | None = None
    per_channel: bool = True
    cached: bool = False

    @property
    def failed(self) -> bool:
        """Return True if the model failed on the record."""
        return self.error is not None


@dataclass(frozen=True)
class Pipeline:
    """An ASR model with its signal declarations and its cost model, run on records.

    Built by `build_pipeline`; the model is loaded once and freed by `close`.

    Attributes:
        config: The settings it was built from; part of the key of stored results.
        asr: The model.
        cost: The cost model, or None for unpriced runs.
        signals: Every declared signal by `(level, name)`: the ASR type's and the YAML's.
    """

    config: PipelineConfig
    asr: Asr
    cost: CostModel | None
    signals: Mapping[SignalKey, SignalSpec]

    @property
    def name(self) -> str:
        """Return the pipeline's name in reports."""
        return self.config.name

    def price(self, usage: Usage) -> float | None:
        """Return what `usage` costs under this pipeline's cost model; None without one."""
        return None if self.cost is None else self.cost.cost(usage)

    def transcribe(self, record: SampleRecord, language: str | None = None) -> Transcription:
        """Transcribe `record`'s audio as it is, every channel, and time and price it.

        Args:
            record: The record to transcribe; its audio is decoded at its own rate.
            language: The language to tell the model; None leaves it to the model.

        Raises:
            ValueError: If the model cannot be told `language`, or the audio does not
                decode. Neither is the model's failure.
        """
        check_language(self.asr, language)
        audio = load_audio(record)
        started = time.perf_counter()
        try:
            transcripts = tuple(self.asr.transcribe(audio, language))
            error = None
        except Exception as failure:
            transcripts, error = (), f"{type(failure).__name__}: {failure}"
        wall_s = time.perf_counter() - started
        usage = Usage(audio_s=audio.duration, channels=audio.samples.shape[0], wall_s=wall_s)
        return Transcription(
            transcripts=transcripts,
            wall_ms=wall_s * 1000,
            engine_ms=_engine_ms(transcripts),
            cost=self.price(usage),
            usage=usage,
            error=error,
        )

    def runtime(self) -> dict[str, str]:
        """Return what the model runs on, as the model reports it."""
        return self.asr.runtime()

    def settings(self) -> dict[str, Any]:
        """Return every setting the model applied, its runtime's defaults included."""
        return self.asr.settings()

    def close(self) -> None:
        """Free the model; the pipeline cannot transcribe afterwards."""
        self.asr.close()


def build_pipeline(raw: Mapping[str, Any]) -> Pipeline:
    """Build a pipeline from its YAML settings; the model is loaded last.

    The cost model and the signal declarations are checked first, so a typo there fails
    before a model spends minutes loading.

    Raises:
        ValueError: If a `type` is missing or not registered, or a signal is declared
            twice.
        ValidationError: If any settings do not match their config.
    """
    config = PipelineConfig.model_validate(raw)
    cost = None if config.cost is None else build_cost(config.cost)
    signals = declared_signals(config.asr["type"], config.signals)
    return Pipeline(config=config, asr=build_asr(config.asr), cost=cost, signals=signals)


def _engine_ms(transcripts: Sequence[Transcript]) -> float | None:
    """Sum the engine time over channels; None unless every channel reports one."""
    if not transcripts or any(_ENGINE_MS not in t.signals for t in transcripts):
        return None
    return sum(t.signals[_ENGINE_MS] for t in transcripts)
