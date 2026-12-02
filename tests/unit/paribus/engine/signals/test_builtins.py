"""Tests for paribus.engine.signals.builtins: the rung-1 signals."""

import pytest

from paribus.engine.features import FeatureValue
from paribus.engine.signals import Signal, SignalInput, build_signal
from paribus.engine.signals.builtins import number


def _answer(
    signal: Signal, text: str | None = None, **values: FeatureValue
) -> tuple[float | None, bool | None]:
    """Return the signal's score and flag for one row of `values` and `text`."""
    row = SignalInput(values, text)
    return signal.score(row), signal.flag(row)


def test_number_reads_numbers_and_bools_only() -> None:
    """A bool counts as 0 or 1; a category or a missing feature is no number."""
    assert number({"a": True, "b": 2, "c": "opus"}, "a") == 1.0
    assert number({"b": 2}, "b") == 2.0
    assert number({"c": "opus"}, "c") is None
    assert number({}, "x") is None


def test_threshold_above_flags_strictly_and_scores_the_value() -> None:
    """The score is the value; the flag starts past the threshold, not at it."""
    signal = build_signal(
        {
            "type": "threshold",
            "name": "c",
            "feature": "compression_ratio",
            "direction": "above",
            "threshold": 2.4,
        }
    )

    assert _answer(signal, compression_ratio=3.0) == (3.0, True)
    assert _answer(signal, compression_ratio=2.4) == (2.4, False)
    assert _answer(signal, compression_ratio=None) == (None, None)
    assert signal.info.means == "compression_ratio > 2.4"


def test_threshold_below_negates_the_score() -> None:
    """For `below`, a lower value is worse, so the score is the value negated."""
    signal = build_signal(
        {"type": "threshold", "name": "l", "feature": "lp", "direction": "below", "threshold": -1.0}
    )

    assert _answer(signal, lp=-1.5) == (1.5, True)
    assert _answer(signal, lp=-0.2) == (0.2, False)


def test_text_without_speech_needs_words_on_no_speech() -> None:
    """Words count only where the VAD heard (almost) nothing."""
    signal = build_signal({"type": "text_without_speech", "name": "t"})

    assert _answer(signal, words=4, speech_ratio=0.0) == (4.0, True)
    assert _answer(signal, words=4, speech_ratio=0.5) == (0.0, False)
    assert _answer(signal, words=0, speech_ratio=0.0) == (0.0, False)
    assert _answer(signal, words=None, speech_ratio=0.0) == (None, None)


def test_empty_with_speech_is_a_high_error_signal() -> None:
    """Nothing written over plenty of speech is missing text, not a hallucination."""
    signal = build_signal({"type": "empty_with_speech", "name": "e"})

    assert signal.info.symptom == "high_error"
    assert _answer(signal, empty=True, speech_ratio=0.8) == (0.8, True)
    assert _answer(signal, empty=True, speech_ratio=0.1) == (0.1, False)
    assert _answer(signal, empty=False, speech_ratio=0.8) == (0.0, False)


def test_phrases_match_whole_words_after_normalisation() -> None:
    """Case and punctuation do not matter; a phrase inside a longer word does not count."""
    signal = build_signal(
        {"type": "phrases", "name": "p", "phrases": ["Thank you for watching", "amara.org"]}
    )

    assert _answer(signal, "THANK YOU, for watching! Subtitles: Amara.org") == (2.0, True)
    assert _answer(signal, "thank you for watchings") == (0.0, False)
    assert _answer(signal, None) == (None, None)


def test_the_configs_own_meaning_wins() -> None:
    """A `means` written in the config replaces the one built from the settings."""
    signal = build_signal({"type": "text_without_speech", "name": "t", "means": "custom"})

    assert signal.info.means == "custom"


def test_a_threshold_needs_a_direction() -> None:
    """Without `direction` a threshold signal cannot say which side is bad."""
    with pytest.raises(ValueError, match="direction"):
        build_signal({"type": "threshold", "name": "c", "feature": "x", "threshold": 1.0})
