"""Tests for paribus.engine.features.record_values: one value per feature for a record."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paribus.engine.features import FeatureRow, FeatureSpec, FeatureValue
from paribus.engine.features.record_values import (
    feature_values,
    merge_feature_values,
    record_values,
)
from paribus.engine.strata import MISSING, BinsConfig, BinsStratifier
from paribus.engine.types import SampleRecord

SPECS = [
    FeatureSpec(name="speech_ratio", kind="float", means="Speech share."),
    FeatureSpec(name="loudness", kind="float", means="Loudness.", across_channels="min"),
    FeatureSpec(name="peak", kind="float", means="Peak.", across_channels="max"),
    FeatureSpec(name="codec", kind="str", means="Codec."),
    FeatureSpec(name="words", kind="int", means="Words of the transcript."),
]


def _row(channel: int | None, **values: FeatureValue) -> FeatureRow:
    """Return a row of record `r` for a channel with the given feature values."""
    return FeatureRow("r", channel, values)


def test_channels_are_combined_by_each_features_rule() -> None:
    """Default is the mean, `min` and `max` are per feature, equal text stays as it is."""
    rows = [
        _row(0, speech_ratio=0.2, loudness=-20.0, peak=-3.0, codec="pcm"),
        _row(1, speech_ratio=0.6, loudness=-30.0, peak=-1.0, codec="pcm"),
    ]

    values = record_values(rows, SPECS)

    assert values["speech_ratio"] == pytest.approx(0.4)
    assert values["loudness"] == -30.0
    assert values["peak"] == -1.0
    assert values["codec"] == "pcm"


def test_numbers_keep_their_own_channel_under_a_suffixed_key() -> None:
    """A stereo record gets `<name>.ch<N>`; text features do not."""
    rows = [_row(0, speech_ratio=0.2, codec="pcm"), _row(1, speech_ratio=0.6, codec="pcm")]

    values = record_values(rows, SPECS)

    assert values["speech_ratio.ch0"] == 0.2
    assert values["speech_ratio.ch1"] == 0.6
    assert "codec.ch0" not in values


def test_a_mono_record_has_no_suffixed_keys() -> None:
    """One channel is its own value, nothing extra."""
    assert record_values([_row(0, speech_ratio=0.5)], SPECS) == {"speech_ratio": 0.5}


def test_a_missing_channel_value_is_skipped_by_numeric_rules_and_fails_same() -> None:
    """A channel with None does not drag the mean; `same` needs every channel."""
    rows = [_row(0, speech_ratio=None, codec="pcm"), _row(1, speech_ratio=0.6, codec=None)]

    values = record_values(rows, SPECS)

    assert values["speech_ratio"] == 0.6
    assert "codec" not in values


def test_channels_that_disagree_have_no_same_value() -> None:
    """Different codecs per channel are not silently reduced to one."""
    rows = [_row(0, codec="pcm"), _row(1, codec="opus")]

    assert "codec" not in record_values(rows, SPECS)


def test_a_feature_without_channels_comes_from_the_mixed_row() -> None:
    """Transcript features live on the `channel=None` row."""
    rows = [_row(0, speech_ratio=0.5), _row(1, speech_ratio=0.1), _row(None, words=12)]

    values = record_values(rows, SPECS)

    assert values["words"] == 12
    assert values["speech_ratio"] == pytest.approx(0.3)


def test_feature_values_cover_every_record_and_feed_a_bins_axis() -> None:
    """The result is what `group_strata` takes: a per-channel key works as an axis key."""
    rows = {
        "a": [_row(0, speech_ratio=0.1), _row(1, speech_ratio=0.9)],
        "b": [],
    }
    values = feature_values(rows, SPECS)
    axis = BinsStratifier(BinsConfig(key="speech_ratio.ch1", edges=[0.5]))
    record = SampleRecord(id="a", audio=Path("a.wav"))

    assert axis.label(record, values["a"]) == ">= 0.5"
    assert axis.label(SampleRecord(id="b", audio=Path("b.wav")), values["b"]) == MISSING


def test_a_rule_that_needs_a_number_is_refused_on_text() -> None:
    """`min` of a codec means nothing."""
    with pytest.raises(ValidationError, match="needs a number"):
        FeatureSpec(name="codec", kind="str", means="x", across_channels="min")


def test_merging_feature_values_joins_sources_and_refuses_a_clash() -> None:
    """Pack values and set-level values of one record end up together."""
    merged = merge_feature_values({"a": {"x": 1.0}, "b": {"x": 2.0}}, {"a": {"y": True}})

    assert merged == {"a": {"x": 1.0, "y": True}, "b": {"x": 2.0}}
    with pytest.raises(ValueError, match="given twice"):
        merge_feature_values({"a": {"x": 1.0}}, {"a": {"x": 2.0}})
