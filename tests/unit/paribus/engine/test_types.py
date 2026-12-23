"""Tests for the shared data types in paribus.engine.types."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word


def test_minimal_record_needs_only_id_and_audio() -> None:
    """Only id and audio are required; everything else has an empty default."""
    record = SampleRecord(id="a1", audio=Path("a1.wav"))

    assert record.channel is None
    assert record.output is None
    assert record.meta == {}


def test_record_rejects_empty_id() -> None:
    """An empty id cannot identify a record."""
    with pytest.raises(ValidationError):
        SampleRecord(id="", audio=Path("a.wav"))


def test_record_rejects_unknown_fields() -> None:
    """A manifest typo (`lang`) fails instead of being silently dropped."""
    with pytest.raises(ValidationError):
        SampleRecord.model_validate({"id": "a", "audio": "a.wav", "lang": "en"})


def test_record_is_immutable() -> None:
    """Records are frozen, so they are safe to cache by hash."""
    record = SampleRecord(id="a", audio=Path("a.wav"))

    with pytest.raises(ValidationError):
        record.id = "b"


@pytest.mark.parametrize(
    ("given", "expected"), [("en", "en"), (" RU ", "ru"), ("iw", "he"), ("jw", "jv")]
)
def test_language_is_normalized(given: str, expected: str) -> None:
    """Codes are trimmed, lowercased, and obsolete codes are mapped."""
    assert SampleRecord(id="a", audio=Path("a.wav"), language=given).language == expected


@pytest.mark.parametrize("given", ["eng", "en-US", "1x", ""])
def test_language_rejects_non_iso_639_1(given: str) -> None:
    """Three-letter codes, regional variants and junk are rejected."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.wav"), language=given)


def test_negative_channel_is_rejected() -> None:
    """Channel indices start at 0."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.wav"), channel=-1)


def test_negative_track_is_rejected() -> None:
    """Track indices start at 0, like the container's audio streams."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.mkv"), track=-1)


def test_offset_without_group_is_rejected() -> None:
    """An offset is meaningless without the group whose timeline it is on."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.wav"), offset=12.5)


def test_negative_offset_is_rejected() -> None:
    """An offset cannot be before the start of the group."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.wav"), group_id="call-1", offset=-1.0)


@pytest.mark.parametrize("span", [(-0.1, 1.0), (2.0, 1.0)])
def test_bad_speech_segments_are_rejected(span: tuple[float, float]) -> None:
    """Ground-truth speech spans must satisfy 0 <= start <= end."""
    with pytest.raises(ValidationError):
        SampleRecord(id="a", audio=Path("a.wav"), speech_segments=[span])


@pytest.mark.parametrize(("start", "end"), [(-0.1, 1.0), (2.0, 1.0)])
def test_word_and_segment_reject_bad_spans(start: float, end: float) -> None:
    """Words and segments must satisfy 0 <= start <= end."""
    with pytest.raises(ValidationError):
        Word(text="hi", start=start, end=end)
    with pytest.raises(ValidationError):
        TextSegment(start=start, end=end, text="hi")


def test_full_record_round_trips_through_json() -> None:
    """A record with every field set survives JSON serialization unchanged."""
    transcript = Transcript(
        text="hello world",
        segments=[
            TextSegment(
                start=0.0,
                end=1.2,
                text="hello world",
                channel=1,
                words=[
                    Word(text="hello", start=0.0, end=0.5, signals={"logprob": -0.1}),
                    Word(text="world", start=0.6, end=1.2),
                ],
                signals={"avg_logprob": -0.2, "no_speech_prob": 0.01},
            )
        ],
    )
    record = SampleRecord(
        id="call-7/ch1",
        audio=Path("calls/7.webm"),
        channel=1,
        group_id="call-7",
        offset=30.0,
        language="en",
        reference="hello world",
        output=transcript,
        speech_segments=[(0.0, 1.2)],
        meta={"tier": "gold", "agent_count": 2, "score": 0.5, "vip": True},
    )

    restored = SampleRecord.model_validate_json(record.model_dump_json())

    assert restored == record
    assert restored.meta["vip"] is True
    assert restored.meta["agent_count"] == 2


def test_language_spans_are_checked_and_normalized() -> None:
    """A switch span has a valid time range and an ISO 639-1 code (`IW` becomes `he`)."""
    record = SampleRecord(id="a", audio=Path("a.wav"), language_spans=[(0.0, 1.0, "IW")])

    assert record.language_spans == [(0.0, 1.0, "he")]
    with pytest.raises(ValidationError, match="start must be"):
        SampleRecord(id="a", audio=Path("a.wav"), language_spans=[(-1.0, 1.0, "en")])
    with pytest.raises(ValidationError, match="ISO 639-1"):
        SampleRecord(id="a", audio=Path("a.wav"), language_spans=[(0.0, 1.0, "eng")])


def test_segment_track_is_optional_and_not_negative() -> None:
    """A segment names its track only in a merged transcript; indices start at 0."""
    assert TextSegment(start=0.0, end=1.0, text="hi").track is None
    with pytest.raises(ValidationError):
        TextSegment(start=0.0, end=1.0, text="hi", track=-1)


def test_reference_is_filled_from_reference_segments() -> None:
    """Timed gold segments give the plain reference their text, and survive a round trip."""
    record = SampleRecord(
        id="a",
        audio=Path("a.wav"),
        reference_segments=[
            TextSegment(start=0.0, end=1.0, text="good"),
            TextSegment(start=1.0, end=2.0, text="morning"),
        ],
    )

    assert record.reference == "good morning"
    assert SampleRecord.model_validate_json(record.model_dump_json()) == record


def test_reference_that_disagrees_with_its_segments_is_rejected() -> None:
    """One gold transcript cannot say two different things."""
    with pytest.raises(ValidationError, match="reference differs"):
        SampleRecord(
            id="a",
            audio=Path("a.wav"),
            reference="good evening",
            reference_segments=[TextSegment(start=0.0, end=1.0, text="good morning")],
        )


def test_a_record_has_no_named_outputs_by_default() -> None:
    """`outputs` is empty, and asking for a name that is not there gives None."""
    record = SampleRecord(id="r", audio=Path("a.wav"))
    assert record.outputs == {}
    assert record.output_named("google") is None


def test_output_named_reads_the_default_or_a_name() -> None:
    """No name means the default `output`; a name means that entry of `outputs`."""
    ours, theirs = Transcript(text="ours"), Transcript(text="theirs")
    record = SampleRecord(id="r", audio=Path("a.wav"), output=ours, outputs={"google": theirs})
    assert record.output_named(None) == ours
    assert record.output_named("google") == theirs


@pytest.mark.parametrize("name", ["", " ", " google"])
def test_an_output_name_must_be_usable(name: str) -> None:
    """An empty name, or one with spaces around it, cannot tell outputs apart in a report."""
    with pytest.raises(ValidationError, match="output name"):
        SampleRecord(id="r", audio=Path("a.wav"), outputs={name: Transcript(text="x")})
