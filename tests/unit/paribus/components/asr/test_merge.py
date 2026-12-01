"""Tests for paribus.components.asr.merge: per-record transcripts into one recording."""

from pathlib import Path

import pytest

from paribus.components.asr.merge import RecordPart, merge_recording, overlaps
from paribus.components.asr.pipeline import Transcription
from paribus.engine.audio import Piece
from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word


def _segment(start: float, end: float, text: str) -> TextSegment:
    """A segment in a record's local time."""
    return TextSegment(start=start, end=end, text=text)


def _part(
    track: int | None,
    transcripts: list[Transcript],
    timeline: tuple[Piece, ...] = (Piece(0.0, 0.0, 10.0),),
) -> RecordPart:
    """A record on one track of `meeting.mkv` with its transcripts, one per channel."""
    record = SampleRecord(
        id=f"meeting#t{track}", audio=Path("meeting.mkv"), track=track, group_id="meeting"
    )
    transcription = Transcription(
        transcripts=tuple(transcripts), wall_ms=None, engine_ms=None, cost=None
    )
    return RecordPart(record=record, transcription=transcription, timeline=timeline)


def _said(*segments: TextSegment, language: str | None = "en") -> Transcript:
    """A transcript of the given segments."""
    return Transcript(
        text=" ".join(segment.text for segment in segments),
        segments=list(segments),
        language=language,
    )


def _lines(transcript: Transcript) -> list[tuple[float, float, int | None, int | None, str]]:
    """The merged segments as (start, end, track, channel, text), for short asserts."""
    return [(s.start, s.end, s.track, s.channel, s.text) for s in transcript.segments or []]


def test_tracks_interleave_on_the_recording_timeline() -> None:
    """A participant who joined at 2 s speaks between the other one's two turns."""
    first = _part(0, [_said(_segment(0.0, 1.0, "hi"), _segment(5.0, 6.0, "bye"))])
    late = _part(1, [_said(_segment(1.0, 2.0, "hello"))], (Piece(0.0, 2.0, 8.0),))

    merged = merge_recording([first, late])

    assert _lines(merged) == [
        (0.0, 1.0, 0, 0, "hi"),
        (3.0, 4.0, 1, 0, "hello"),
        (5.0, 6.0, 0, 0, "bye"),
    ]
    assert merged.text == "hi hello bye"
    assert merged.language == "en"


def test_a_segment_across_a_hole_spans_the_hole() -> None:
    """Muted from 1 s to 4 s of the file: a segment over the seam lasts in file time."""
    timeline = (Piece(0.0, 0.0, 1.0), Piece(1.0, 4.0, 1.0))
    part = _part(0, [_said(_segment(0.5, 1.5, "and then"))], timeline)

    assert _lines(merge_recording([part])) == [(0.5, 4.5, 0, 0, "and then")]


def test_an_end_on_the_seam_stays_before_the_hole() -> None:
    """A segment that stops where the audio stopped does not end after the hole."""
    timeline = (Piece(0.0, 0.0, 1.0), Piece(1.0, 4.0, 1.0))
    part = _part(0, [_said(_segment(0.5, 1.0, "stop"), _segment(1.0, 1.5, "go"))], timeline)

    assert _lines(merge_recording([part])) == [(0.5, 1.0, 0, 0, "stop"), (4.0, 4.5, 0, 0, "go")]


def test_words_move_with_their_segment() -> None:
    """Word times go through the same timeline as their segment's."""
    word = Word(text="hello", start=1.0, end=1.5)
    segment = TextSegment(start=1.0, end=1.5, text="hello", words=[word])
    part = _part(1, [_said(segment)], (Piece(0.0, 2.0, 8.0),))

    [merged] = merge_recording([part]).segments or []

    assert [(w.start, w.end) for w in merged.words or []] == [(3.0, 3.5)]


def test_the_group_offset_is_added() -> None:
    """A chunk at 60 s of the recording puts its local 1 s at 61 s."""
    part = _part(0, [_said(_segment(1.0, 2.0, "later"))])
    chunk = RecordPart(
        record=part.record.model_copy(update={"offset": 60.0}),
        transcription=part.transcription,
        timeline=part.timeline,
    )

    assert _lines(merge_recording([chunk])) == [(61.0, 62.0, 0, 0, "later")]


def test_each_channel_of_a_record_is_its_own_speaker() -> None:
    """A stereo track has two transcripts: channel 0 and channel 1."""
    part = _part(None, [_said(_segment(0.0, 1.0, "left")), _said(_segment(0.5, 1.5, "right"))])

    assert _lines(merge_recording([part])) == [
        (0.0, 1.0, None, 0, "left"),
        (0.5, 1.5, None, 1, "right"),
    ]


def test_mixed_output_names_no_channel() -> None:
    """An output for all channels mixed cannot say which channel spoke."""
    part = _part(0, [_said(_segment(0.0, 1.0, "both"))])
    mixed = RecordPart(
        record=part.record,
        transcription=Transcription(
            transcripts=part.transcription.transcripts,
            wall_ms=None,
            engine_ms=None,
            cost=None,
            per_channel=False,
        ),
        timeline=part.timeline,
    )

    assert _lines(merge_recording([mixed])) == [(0.0, 1.0, 0, None, "both")]


def test_a_transcript_without_segments_covers_its_record() -> None:
    """Text with no times is placed over the whole record; empty text adds nothing."""
    timeline = (Piece(0.0, 1.0, 2.0),)
    whole = _part(0, [Transcript(text="no times here")], timeline)
    silent = _part(1, [Transcript(text="")], timeline)

    assert _lines(merge_recording([whole, silent])) == [(1.0, 3.0, 0, 0, "no times here")]


def test_languages_that_differ_give_none() -> None:
    """Two tracks in two languages: the recording has no single language."""
    english = _part(0, [_said(_segment(0.0, 1.0, "hi"), language="en")])
    hebrew = _part(1, [_said(_segment(1.0, 2.0, "shalom"), language="he")])

    assert merge_recording([english, hebrew]).language is None


def test_parts_of_two_recordings_are_refused() -> None:
    """Merging two recordings into one would invent a conversation."""
    part = _part(0, [_said(_segment(0.0, 1.0, "hi"))])
    other = RecordPart(
        record=part.record.model_copy(update={"group_id": "other"}),
        transcription=part.transcription,
        timeline=part.timeline,
    )

    with pytest.raises(ValueError, match="parts of one recording expected"):
        merge_recording([part, other])


def test_a_failed_part_is_refused() -> None:
    """A track the model failed on is not silently missing from the recording."""
    part = _part(0, [])
    failed = RecordPart(
        record=part.record,
        transcription=Transcription(
            transcripts=(), wall_ms=1.0, engine_ms=None, cost=None, error="RuntimeError: boom"
        ),
        timeline=part.timeline,
    )

    with pytest.raises(ValueError, match=r"failed transcriptions: meeting#t0"):
        merge_recording([failed])


def test_overlaps_pair_speakers_talking_at_once() -> None:
    """Crosstalk between tracks is found; touching segments of one speaker are not."""
    first = _part(0, [_said(_segment(0.0, 2.0, "so"), _segment(2.0, 3.0, "anyway"))])
    second = _part(1, [_said(_segment(1.5, 2.5, "wait"))])

    found = overlaps(merge_recording([first, second]))

    assert [(a.text, b.text) for a, b in found] == [("so", "wait"), ("wait", "anyway")]


def test_no_segments_no_overlaps() -> None:
    """A transcript without segments has nothing to overlap."""
    assert overlaps(Transcript(text="")) == []


def test_a_segment_that_names_its_channel_keeps_it() -> None:
    """One transcript holding both channels of a record keeps each segment's channel."""
    both = _said(
        TextSegment(start=0.0, end=1.0, text="left", channel=0),
        TextSegment(start=1.0, end=2.0, text="right", channel=1),
    )

    assert [s.channel for s in merge_recording([_part(None, [both])]).segments or []] == [0, 1]
