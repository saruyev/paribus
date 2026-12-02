"""Tests for paribus.engine.signals: the signal registry, configs and per-row evaluation."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest

from paribus.engine import signals as signals_module
from paribus.engine.features import FeatureRow
from paribus.engine.signals import (
    SignalConfig,
    SignalInfo,
    SignalInput,
    SignalRow,
    build_signal,
    build_signals,
    evaluate,
    load_signals,
    register_signal,
)

_DEFAULT = Path(__file__).parents[5] / "config" / "signals" / "default.yaml"


class _WordsConfig(SignalConfig):
    """Settings of a fake signal that scores the number of words."""

    type: Literal["words"] = "words"


class _WordsSignal:
    """A fake signal: the score is `words`, the flag says whether there are any."""

    def __init__(self, config: _WordsConfig) -> None:
        """Keep the info."""
        self.info = SignalInfo(name=config.name, symptom=config.symptom, rung=1, means="words")

    def score(self, row: SignalInput) -> float | None:
        """Return the words feature."""
        value = row.values.get("words")
        return None if value is None else float(value)

    def flag(self, row: SignalInput) -> bool | None:
        """Return whether any words were written."""
        score = self.score(row)
        return None if score is None else score > 0


@pytest.fixture(autouse=True)
def _fake() -> Iterator[None]:
    """Register the fake signal type for one test."""
    with signals_module.SIGNALS.restored():
        register_signal("words", _WordsConfig, _WordsSignal)
        yield


def test_evaluate_answers_every_signal_for_the_row() -> None:
    """Each signal gives one row with its name, symptom, score and flag."""
    signals = build_signals(
        [{"type": "words", "name": "a"}, {"type": "words", "name": "b", "symptom": "high_error"}]
    )
    rows = evaluate(signals, FeatureRow("r", 1, {"words": 3}), "x y z")

    assert rows == [
        SignalRow("r", 1, "a", "hallucination", 3.0, True),
        SignalRow("r", 1, "b", "high_error", 3.0, True),
    ]


def test_a_missing_feature_is_no_answer() -> None:
    """None is not a healthy row: both answers stay None."""
    (row,) = evaluate(
        [build_signal({"type": "words", "name": "a"})], FeatureRow("r", None, {}), None
    )

    assert (row.score, row.flag) == (None, None)


def test_two_signals_cannot_share_a_name() -> None:
    """Results are keyed by signal name, so a repeat would mix two signals."""
    with pytest.raises(ValueError, match="signal names used twice: a"):
        build_signals([{"type": "words", "name": "a"}, {"type": "words", "name": "a"}])


def test_a_type_cannot_be_registered_twice() -> None:
    """A plugin cannot silently replace a signal type."""
    with pytest.raises(ValueError, match="signal type 'words' is already registered"):
        register_signal("words", _WordsConfig, _WordsSignal)


def test_unknown_types_list_the_built_ins() -> None:
    """An unknown type names the registered ones, built-ins included."""
    with pytest.raises(ValueError, match="known: empty_with_speech, phrases, text_without_speech"):
        build_signal({"type": "nope", "name": "a"})


def test_the_default_config_builds() -> None:
    """Every signal of config/signals/default.yaml is valid and uniquely named."""
    signals = load_signals(_DEFAULT)

    assert {signal.info.rung for signal in signals} == {1}
    assert {signal.info.symptom for signal in signals} == {"hallucination", "high_error"}
