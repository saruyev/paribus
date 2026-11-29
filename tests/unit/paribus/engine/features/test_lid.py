"""Tests for paribus.engine.features.lid: codes, windows, pooling and restricting."""

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.lid import (
    Lengths,
    LidConfig,
    Probs,
    language_channels,
    language_code,
    language_windows,
    pool,
    restrict,
    window_lengths,
)

_LABELS = ["en: English", "fr: French", "iw: Hebrew", "haw: Hawaiian"]


def _loud_is_french(batch: Samples, lengths: Lengths) -> Probs:
    """English in quiet windows, French in loud ones, a little of the rest everywhere."""
    loud = np.abs(batch).max(axis=1) > 0.5
    rows = [[0.1, 0.8, 0.05, 0.05] if is_loud else [0.8, 0.1, 0.05, 0.05] for is_loud in loud]
    return np.array(rows, dtype=np.float32)


def test_language_code_reads_the_model_label() -> None:
    """`en: English` is `en`, the old `iw` is `he`, and a code without ISO 639-1 stays."""
    assert [language_code(label) for label in _LABELS] == ["en", "fr", "he", "haw"]


def test_windows_are_scored_per_channel_and_pooled() -> None:
    """Channel 1 turns French in its second window; channel 0 stays English."""
    samples = np.zeros((2, 20), dtype=np.float32)
    samples[1, 15] = 0.9
    config = LidConfig(type="fake", window_s=1.0)
    audio = AudioData(samples, 10)

    (left, right) = language_windows(audio, 10, _loud_is_french, _LABELS, config)
    pooled = language_channels(audio, 10, _loud_is_french, _LABELS, config)

    assert [max(window, key=window.__getitem__) for window in right] == ["en", "fr"]
    assert left[0] == pytest.approx({"en": 0.8, "fr": 0.1, "he": 0.05, "haw": 0.05})
    assert pooled[1]["en"] == pytest.approx(0.45) and pooled[1]["fr"] == pytest.approx(0.45)


def test_log_mean_needs_the_language_in_every_window() -> None:
    """French, sure in one window and absent in the other, wins `mean` but not `log_mean`."""
    windows = [{"en": 0.4, "fr": 0.001, "de": 0.599}, {"en": 0.4, "fr": 0.999, "de": 0.001}]

    assert pool(windows, "mean")["fr"] > pool(windows, "mean")["en"]
    assert pool(windows, "log_mean")["fr"] < pool(windows, "log_mean")["en"]
    assert sum(pool(windows, "log_mean").values()) == pytest.approx(1.0)


def test_restrict_renormalizes_over_the_expected_languages() -> None:
    """Spanish or English only: Galician's share goes away, and the rest sums to 1."""
    scores = {"es": 0.3, "gl": 0.5, "en": 0.2}

    assert restrict(scores, ["es", "en"]) == pytest.approx({"es": 0.6, "en": 0.4})


def test_restrict_refuses_a_language_the_model_does_not_know() -> None:
    """A typo in the expected languages is an error, not a language with no chance."""
    with pytest.raises(ValueError, match="'eng'"):
        restrict({"en": 1.0}, ["eng"])


def test_window_lengths_say_how_much_of_the_last_window_is_audio() -> None:
    """2.5 s in 1 s windows: two full ones and half of the third."""
    assert window_lengths(5, sample_rate=2, window_s=1.0).tolist() == [1.0, 1.0, 0.5]
    assert window_lengths(3, sample_rate=10, window_s=1.0).tolist() == [pytest.approx(0.3)]


def test_a_short_last_window_weighs_less_in_the_pooled_answer() -> None:
    """1.5 s: a full English window and half a French one -> two thirds English."""
    samples = np.zeros((1, 15), dtype=np.float32)
    samples[0, 12] = 0.9
    config = LidConfig(type="fake", window_s=1.0)

    (pooled,) = language_channels(AudioData(samples, 10), 10, _loud_is_french, _LABELS, config)

    assert pooled["en"] == pytest.approx((0.8 + 0.1 * 0.5) / 1.5)
