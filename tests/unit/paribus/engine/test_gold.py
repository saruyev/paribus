"""Tests for paribus.engine.gold: true symptoms from a record's reference."""

from pathlib import Path

import pytest

from paribus.components.asr.pipeline import Transcription
from paribus.engine.gold import GoldConfig, GoldRow, gold_rows
from paribus.engine.types import SampleRecord, Transcript

_CONFIG = GoldConfig()


def _record(reference: str | None, speech: list[tuple[float, float]] | None = None) -> SampleRecord:
    """Return an English record with the given reference and ground-truth speech."""
    return SampleRecord(
        id="r", audio=Path("r.wav"), language="en", reference=reference, speech_segments=speech
    )


def _said(*texts: str, per_channel: bool = True) -> Transcription:
    """Return a successful transcription, one transcript per text."""
    return Transcription(
        tuple(Transcript(text=t) for t in texts), 1.0, None, None, per_channel=per_channel
    )


def _labels(record: SampleRecord, transcription: Transcription) -> dict[str, bool | None]:
    """Return the labels of the record's single gold row."""
    (row,) = gold_rows(record, transcription, _CONFIG)
    return dict(row.labels)


def test_any_text_over_no_speech_is_a_hallucination() -> None:
    """A silent clip with text is a hallucination; high_error has nothing to say there."""
    silent = _record(None, speech=[])

    assert _labels(silent, _said("thank you")) == {"hallucination": True, "high_error": None}
    assert _labels(silent, _said("")) == {"hallucination": False, "high_error": None}


def test_a_stray_word_is_not_a_hallucination_but_an_invented_sentence_is() -> None:
    """On speech, insertions must pass both the count and the share of the reference."""
    record = _record("one two three four five six seven eight nine ten")

    stray = _labels(record, _said("one two three four five six seven eight nine ten yes"))
    invented = _labels(
        record, _said("one two three four five six seven eight nine ten thanks for watching")
    )

    assert stray == {"hallucination": False, "high_error": False}
    assert invented == {"hallucination": True, "high_error": True}


def test_dropped_speech_is_high_error() -> None:
    """Most of the reference missing is high_error, not a hallucination."""
    labels = _labels(_record("one two three four"), _said("one"))

    assert labels == {"hallucination": False, "high_error": True}


def test_the_thresholds_come_from_the_config() -> None:
    """A looser config calls the same output healthy."""
    loose = GoldConfig(high_error_rate=0.9)
    (row,) = gold_rows(_record("one two three four"), _said("one"), loose)

    assert row.labels["high_error"] is False


def test_rows_follow_the_transcription() -> None:
    """Channel 0 for a per-channel transcript, None for one about all channels."""
    record = _record("hello")

    assert gold_rows(record, _said("hello"), _CONFIG)[0].channel == 0
    assert gold_rows(record, _said("hello", per_channel=False), _CONFIG)[0].channel is None


@pytest.mark.parametrize(
    ("record", "transcription"),
    [
        (_record(None), _said("hello")),
        (_record(None, speech=[(0.0, 1.0)]), _said("hello")),
        (_record("hello"), _said("hello", "there")),
        (_record("hello"), Transcription((), 1.0, None, None, error="RuntimeError: x")),
    ],
    ids=["unlabelled", "speech-without-reference", "multi-channel", "failed"],
)
def test_no_gold_where_it_cannot_judge(record: SampleRecord, transcription: Transcription) -> None:
    """Unlabelled, multi-channel and failed rows get no gold, not a guess."""
    assert gold_rows(record, transcription, _CONFIG) == []


def test_a_gold_row_names_its_record() -> None:
    """The row is keyed like features and signals: record id and channel."""
    assert gold_rows(_record("hi"), _said("hi"), _CONFIG) == [
        GoldRow("r", 0, {"hallucination": False, "high_error": False})
    ]
