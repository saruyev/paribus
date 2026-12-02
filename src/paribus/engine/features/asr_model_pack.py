"""The `asr_model` feature pack: the confidence-type signals the ASR model gave, per channel.

This is the model-specific half of the quality ladder's first rung (architecture
section 4). A model returns raw signals under its own names on words, segments or the
whole transcript (`no_speech_prob` and `avg_logprob` on a Whisper segment, a word's
`probability`); what each one means is declared next to the model (`SignalSpec` in
`components/asr/signals.py`). This pack turns the ones its config names into numbers
per channel that slice search and the signals can use:

- `mean`: weighted by the duration of each word or segment, so a long segment counts
  for what it covers; a plain mean when every one has zero length;
- `min` and `max`: the extremes, because one bad segment is what a hallucination
  looks like (a single window with a high `no_speech_prob` and text in it).

A feature is named `<level>_<signal>_<stat>` (`segment_no_speech_prob_max`). A value is
None when the transcript does not carry the signal (another model, timestamps off),
when the transcription failed, and for non-finite values, which are left out. Which
signals are worth anything is measured against gold per model and runtime, never
assumed here: Whisper turbo in faster-whisper returns `no_speech_prob` 0.0 everywhere.

Rows follow the `asr_output` pack: one per channel of the audio for a transcription
that says which channel spoke, one with `channel=None` for one that does not.
"""

import math
import re
from collections.abc import Iterator, Sequence
from typing import Literal, cast

from pydantic import Field, field_validator

from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.signals import SignalKey, SignalLevel
from paribus.engine.features import (
    FeatureRow,
    FeatureSpec,
    FeatureValue,
    PackConfig,
    RecordContext,
    register_pack,
)
from paribus.engine.types import Transcript

type Stat = Literal["mean", "min", "max"]

# What each statistic says, for a feature's `means`.
_STAT_MEANS: dict[Stat, str] = {
    "mean": "duration-weighted mean",
    "min": "lowest value",
    "max": "highest value",
}

# A signal name must make a valid feature name once prefixed with its level.
_NAME = r"^[a-z][a-z0-9_]*$"


class AsrModelConfig(PackConfig):
    """Settings of the `asr_model` pack.

    Attributes:
        signals: The signals to read, as `level:name` (`segment:avg_logprob`). The
            defaults are the Whisper-family ones; a model that does not give one gets
            None for its features.
        stats: The statistics computed for every signal.
    """

    type: Literal["asr_model"] = "asr_model"
    signals: list[str] = Field(
        default=["segment:no_speech_prob", "segment:avg_logprob", "word:probability"],
        min_length=1,
    )
    stats: list[Stat] = Field(default=["mean", "min", "max"], min_length=1)

    @field_validator("signals")
    @classmethod
    def _signal_keys(cls, value: list[str]) -> list[str]:
        """Check that every entry parses as `level:name` and names no signal twice."""
        keys = [parse_key(entry) for entry in value]
        if len(set(keys)) != len(keys):
            raise ValueError("a signal is listed twice")
        return value

    @field_validator("stats")
    @classmethod
    def _unique_stats(cls, value: list[Stat]) -> list[Stat]:
        """Check that no statistic is listed twice."""
        if len(set(value)) != len(value):
            raise ValueError("a statistic is listed twice")
        return value

    @property
    def keys(self) -> list[SignalKey]:
        """Return the configured signals as `(level, name)` keys, in config order."""
        return [parse_key(entry) for entry in self.signals]


def parse_key(entry: str) -> SignalKey:
    """Return `(level, name)` from `level:name`.

    Raises:
        ValueError: If the entry has no `:`, an unknown level, or a name that cannot
            be part of a feature name.
    """
    level, sep, name = entry.partition(":")
    if not sep or level not in ("word", "segment", "transcript"):
        raise ValueError(f"{entry!r} is not word:<name>, segment:<name> or transcript:<name>")
    if not re.fullmatch(_NAME, name):
        raise ValueError(f"signal name {name!r} must match {_NAME}")
    return (cast(SignalLevel, level), name)


def feature_name(key: SignalKey, stat: Stat) -> str:
    """Return the feature name of one statistic of one signal: `<level>_<name>_<stat>`."""
    level, name = key
    return f"{level}_{name}_{stat}"


class AsrModelPack:
    """Computes the configured statistics of the model's signals for each channel."""

    def __init__(self, config: AsrModelConfig) -> None:
        """Keep the config and derive the feature specs from it."""
        self.config = config
        self._specs = tuple(
            FeatureSpec(
                name=feature_name(key, stat),
                kind="float",
                means=f"{_STAT_MEANS[stat].capitalize()} of the model's {key[0]}-level "
                f"`{key[1]}`; empty when the model does not give it.",
            )
            for key in config.keys
            for stat in config.stats
        )

    @property
    def name(self) -> str:
        """Return the config's label."""
        return self.config.label

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Return one float feature per signal and statistic, signals in config order."""
        return self._specs

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return one row per channel, one mixed row, or none without a transcription."""
        transcription = context.transcription()
        if transcription is None:
            return []
        record_id = context.record.id
        if not transcription.per_channel:
            return [FeatureRow(record_id, None, self._values(transcription, 0))]
        channels = len(context.levels().channels)
        return [
            FeatureRow(record_id, channel, self._values(transcription, channel))
            for channel in range(channels)
        ]

    def _values(self, transcription: Transcription, index: int) -> dict[str, FeatureValue]:
        """Return the features of transcript `index`; all None if it failed or is missing."""
        transcripts = transcription.transcripts
        missing = transcription.failed or index >= len(transcripts)
        transcript = Transcript(text="") if missing else transcripts[index]
        values: dict[str, FeatureValue] = {}
        for key in self.config.keys:
            observed = list(observations(transcript, key))
            for stat in self.config.stats:
                values[feature_name(key, stat)] = statistic(observed, stat)
        return values


# One value of a signal and the seconds it covers (0 for a transcript-level value).
type Observation = tuple[float, float]


def observations(transcript: Transcript, key: SignalKey) -> Iterator[Observation]:
    """Yield `(value, seconds)` for every finite value of the signal `key` in `transcript`."""
    level, name = key
    if level == "transcript":
        candidates: Iterator[Observation] = iter(
            [(transcript.signals[name], 0.0)] if name in transcript.signals else []
        )
    else:
        candidates = _timed(transcript, level, name)
    yield from ((value, seconds) for value, seconds in candidates if math.isfinite(value))


def _timed(transcript: Transcript, level: SignalLevel, name: str) -> Iterator[Observation]:
    """Yield `(value, duration)` of `name` on every segment, or on every word, that has it."""
    for segment in transcript.segments or []:
        if level == "segment":
            if name in segment.signals:
                yield segment.signals[name], segment.end - segment.start
            continue
        for word in segment.words or []:
            if name in word.signals:
                yield word.signals[name], word.end - word.start


def statistic(observed: Sequence[Observation], stat: Stat) -> float | None:
    """Return one statistic of the observed values; None when there are none.

    The mean is weighted by each value's seconds; when they add up to zero (a
    transcript-level value, zero-length words) every value counts the same.
    """
    if not observed:
        return None
    values = [value for value, _ in observed]
    if stat == "min":
        return min(values)
    if stat == "max":
        return max(values)
    total = sum(seconds for _, seconds in observed)
    if total <= 0:
        return sum(values) / len(values)
    return sum(value * seconds for value, seconds in observed) / total


register_pack("asr_model", AsrModelConfig, AsrModelPack)
