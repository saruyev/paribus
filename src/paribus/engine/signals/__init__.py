"""Quality signals: per-row judgements that a symptom is present, from the ladder's rungs.

A signal reads what is already known about one row (one channel of one record): its
feature values and the text the model wrote. It answers twice (architecture section 4):

- `score`: how strongly the row shows the symptom, higher is worse. Reliability vs gold
  ranks rows by it (AUROC), so it needs no threshold to be judged.
- `flag`: whether the row shows the symptom at the signal's threshold, the yes/no that
  slice search counts.

Either is None when the signal cannot say (the feature is missing: no speech to divide
by, a model that gives no `no_speech_prob`, a failed transcription). None is "no
answer", never "healthy".

A signal names the symptom it is evidence of (`hallucination`, `high_error`) and its
rung. Nothing here claims a signal is any good: its reliability is measured against
gold, per model and runtime.

Signals are built from a YAML config (`config/signals/default.yaml`), by `type`, the
same way packs and components are; a plugin adds its own type with `register_signal`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.features import FeatureRow, FeatureValue
from paribus.engine.registry import Registry


class SignalInfo(BaseModel):
    """What a signal is, for slice search, reliability and the report.

    Attributes:
        name: The signal's name, unique in one config (`compression`).
        symptom: The symptom it is evidence of (`hallucination`, `high_error`).
        rung: Its rung on the quality ladder: 1 heuristics and model confidence,
            2 cross-model disagreement, 3 gold labels.
        means: One line on what it checks and its known limits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    symptom: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    rung: Literal[1, 2, 3]
    means: str = Field(min_length=1)


@dataclass(frozen=True)
class SignalInput:
    """What a signal reads about one row.

    Attributes:
        values: The row's feature values, every pack's merged.
        text: What the model wrote for the row; None when the transcription failed or
            there is none.
    """

    values: Mapping[str, FeatureValue]
    text: str | None


class Signal(Protocol):
    """A per-row judgement that a symptom is present."""

    @property
    def info(self) -> SignalInfo:
        """Return the signal's name, symptom, rung and meaning."""
        ...

    def score(self, row: SignalInput) -> float | None:
        """Return how strongly the row shows the symptom, higher is worse; None if unknown."""
        ...

    def flag(self, row: SignalInput) -> bool | None:
        """Return whether the row shows the symptom at the threshold; None if unknown."""
        ...


class SignalConfig(BaseModel):
    """Settings every signal has.

    Attributes:
        type: The registered signal type.
        name: The signal's name in results; unique in one config.
        symptom: The symptom it is evidence of; each type has a default.
        means: One line for the report; each type writes one from its settings when empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    symptom: str = Field(default="hallucination", pattern=r"^[a-z][a-z0-9_]*$")
    means: str = ""


@dataclass(frozen=True)
class SignalRow:
    """One signal's answer about one row.

    Attributes:
        record_id: The record's `id`.
        channel: The channel, or None for a row about all channels mixed.
        signal: The signal's name.
        symptom: The symptom the signal is evidence of.
        score: How strongly the row shows it, higher is worse; None if unknown.
        flag: Whether it shows it at the signal's threshold; None if unknown.
    """

    record_id: str
    channel: int | None
    signal: str
    symptom: str
    score: float | None
    flag: bool | None


# Signal types by the `type` key of their config.
SIGNALS: Registry[SignalConfig, Signal] = Registry("signal")


def register_signal[C: SignalConfig](
    signal_type: str, config_cls: type[C], factory: Callable[[C], Signal]
) -> None:
    """Make `signal_type` buildable by `build_signal`; a type can be registered only once.

    Raises:
        ValueError: If `signal_type` is already registered.
    """
    SIGNALS.register(signal_type, config_cls, factory)


def build_signal(raw: Mapping[str, Any]) -> Signal:
    """Build a signal from its YAML settings, validated by the config class of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return SIGNALS.build(raw)


class SignalsConfig(BaseModel):
    """A signals config as written in YAML.

    Attributes:
        signals: The signals to compute, each as `build_signal` takes it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    signals: list[dict[str, Any]] = Field(min_length=1)


def load_signals(path: Path) -> list[Signal]:
    """Read a signals config and build its signals, in order.

    Raises:
        ValueError: If a type is unknown or two signals share a name.
        ValidationError: If the file or a signal's settings do not match their config.
    """
    with path.open(encoding="utf-8") as handle:
        config = SignalsConfig.model_validate(yaml.safe_load(handle))
    return build_signals(config.signals)


def build_signals(raws: Sequence[Mapping[str, Any]]) -> list[Signal]:
    """Build every signal, refusing two of the same name.

    Raises:
        ValueError: If a type is unknown or two signals share a name.
        ValidationError: If a signal's settings do not match its config.
    """
    signals = [build_signal(raw) for raw in raws]
    names = [signal.info.name for signal in signals]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"signal names used twice: {', '.join(repeated)}")
    return signals


def evaluate(signals: Sequence[Signal], row: FeatureRow, text: str | None) -> list[SignalRow]:
    """Return every signal's answer about one feature row, in signal order."""
    given = SignalInput(row.values, text)
    return [
        SignalRow(
            record_id=row.record_id,
            channel=row.channel,
            signal=signal.info.name,
            symptom=signal.info.symptom,
            score=signal.score(given),
            flag=signal.flag(given),
        )
        for signal in signals
    ]


# Built-in signals register themselves on import, the same way a plugin's do.
from paribus.engine.signals import builtins as _builtins  # noqa: E402, F401
