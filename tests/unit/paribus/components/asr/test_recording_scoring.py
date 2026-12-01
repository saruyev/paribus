"""Tests for paribus.components.asr.recording_scoring: per-speaker and attribution errors."""

from pathlib import Path

import pytest

from paribus.components.asr.merge import RecordPart, merge_recording
from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.recording_scoring import (
    RecordingReference,
    merge_references,
    score_recording,
)
from paribus.components.asr.scoring import Errors
from paribus.engine.audio import Piece
from paribus.engine.types import SampleRecord, TextSegment, Transcript

_TIMELINE = (Piece(0.0, 0.0, 10.0),)


def _record(
    track: int, segments: list[TextSegment] | None = None, reference: str | None = None
) -> SampleRecord:
    """A record on one track of `meeting.mkv`, with its timed or plain reference."""
    return SampleRecord(
        id=f"meeting#t{track}",
        audio=Path("meeting.mkv"),
        track=track,
        group_id="meeting",
        reference=reference,
        reference_segments=segments,
    )


def _said(start: float, end: float, text: str) -> TextSegment:
    """A segment in a record's local time."""
    return TextSegment(start=start, end=end, text=text)


def _hypothesis(*tracks: tuple[SampleRecord, list[TextSegment]]) -> Transcript:
    """Merge what the model wrote on each record, one transcript per record."""
    parts = [
        RecordPart(
            record=record,
            transcription=Transcription(
                transcripts=(Transcript(text="", segments=segments),),
                wall_ms=None,
                engine_ms=None,
                cost=None,
            ),
            timeline=_TIMELINE,
        )
        for record, segments in tracks
    ]
    return merge_recording(parts)


def _meeting() -> tuple[SampleRecord, SampleRecord, RecordingReference]:
    """Two people taking turns, the reference timed per track."""
    alice = _record(0, [_said(0.0, 1.0, "good morning"), _said(4.0, 5.0, "see you")])
    bob = _record(1, [_said(2.0, 3.0, "hello there")])
    return alice, bob, merge_references([(alice, _TIMELINE), (bob, _TIMELINE)])


def test_a_perfect_transcript_has_no_errors() -> None:
    """Every word on its speaker: nothing attributed wrong, nothing missed."""
    alice, bob, reference = _meeting()
    hypothesis = _hypothesis(
        (alice, [_said(0.0, 1.0, "Good morning."), _said(4.0, 5.0, "See you.")]),
        (bob, [_said(2.0, 3.0, "Hello there.")]),
    )

    score = score_recording(hypothesis, reference, "en")

    assert score.attributed.total == 0
    assert score.agnostic == Errors(reference=6)
    assert score.attribution_errors == 0


def test_bleed_is_an_attribution_error_only() -> None:
    """Bob's "hello" written on Alice's track: right word, wrong speaker.

    Alice's microphone picked Bob up and the model put his first word on her track.
    Per speaker that is one insertion on Alice and one deletion on Bob; speakers aside
    every word is right and in order. The two edits are the attribution errors.
    """
    alice, bob, reference = _meeting()
    hypothesis = _hypothesis(
        (
            alice,
            [_said(0.0, 1.0, "good morning"), _said(2.0, 3.0, "hello"), _said(4.0, 5.0, "see you")],
        ),
        (bob, [_said(2.1, 3.0, "there")]),
    )

    score = score_recording(hypothesis, reference, "en")

    assert score.per_speaker[(0, None)] == Errors(insertions=1, reference=4)
    assert score.per_speaker[(1, None)] == Errors(deletions=1, reference=2)
    assert score.agnostic is not None
    assert score.agnostic.total == 0
    assert score.attribution_errors == 2


def test_a_speaker_missing_from_the_reference_is_all_insertions() -> None:
    """A third track the reference does not have: everything on it is made up."""
    alice, bob, reference = _meeting()
    carol = _record(2)
    hypothesis = _hypothesis(
        (alice, [_said(0.0, 1.0, "good morning"), _said(4.0, 5.0, "see you")]),
        (bob, [_said(2.0, 3.0, "hello there")]),
        (carol, [_said(6.0, 7.0, "thank you")]),
    )

    score = score_recording(hypothesis, reference, "en")

    assert score.per_speaker[(2, 0)] == Errors(insertions=2, reference=0)


def test_an_untimed_reference_has_no_agnostic_count() -> None:
    """Plain text per track cannot be put in time order, so only speakers are scored."""
    alice = _record(0, reference="good morning see you")
    bob = _record(1, reference="hello there")
    reference = merge_references([(alice, _TIMELINE), (bob, _TIMELINE)])
    hypothesis = _hypothesis(
        (alice, [_said(0.0, 1.0, "good morning"), _said(4.0, 5.0, "see you")]),
        (bob, [_said(2.0, 3.0, "hello there")]),
    )

    score = score_recording(hypothesis, reference, "en")

    assert reference.timed is False
    assert score.attributed.total == 0
    assert score.agnostic is None
    assert score.attribution_errors is None


def test_per_channel_reference_segments_score_each_channel() -> None:
    """A stereo record whose reference names the channel of each segment."""
    record = SampleRecord(
        id="call",
        audio=Path("call.wav"),
        reference_segments=[
            TextSegment(start=0.0, end=1.0, text="left side", channel=0),
            TextSegment(start=1.0, end=2.0, text="right side", channel=1),
        ],
    )
    reference = merge_references([(record, _TIMELINE)])
    part = RecordPart(
        record=record,
        transcription=Transcription(
            transcripts=(
                Transcript(text="left side", segments=[_said(0.0, 1.0, "left side")]),
                Transcript(text="right", segments=[_said(1.0, 2.0, "right")]),
            ),
            wall_ms=None,
            engine_ms=None,
            cost=None,
        ),
        timeline=_TIMELINE,
    )

    score = score_recording(merge_recording([part]), reference, "en")

    assert score.per_speaker == {
        (None, 0): Errors(reference=2),
        (None, 1): Errors(deletions=1, reference=2),
    }


def test_a_reference_for_all_channels_joins_the_transcripts_channels() -> None:
    """No channel in the reference: the stereo transcript is scored as one speaker."""
    record = SampleRecord(id="call", audio=Path("call.wav"), reference="hi there")
    reference = merge_references([(record, _TIMELINE)])
    part = RecordPart(
        record=record,
        transcription=Transcription(
            transcripts=(
                Transcript(text="hi", segments=[_said(0.0, 1.0, "hi")]),
                Transcript(text="there", segments=[_said(1.0, 2.0, "there")]),
            ),
            wall_ms=None,
            engine_ms=None,
            cost=None,
        ),
        timeline=_TIMELINE,
    )

    score = score_recording(merge_recording([part]), reference, "en")

    assert score.per_speaker == {(None, None): Errors(reference=2)}


def test_a_record_without_a_reference_is_refused() -> None:
    """Unknown truth is not empty truth: scoring against nothing would count insertions."""
    with pytest.raises(ValueError, match="records without a reference: meeting#t0"):
        merge_references([(_record(0), _TIMELINE)])
