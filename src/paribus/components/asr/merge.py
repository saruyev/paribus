"""Merging the transcripts of a recording's records into one transcript of the recording.

A recording with a track per participant is transcribed one track at a time (see
`paribus.engine.tracks`), and a long one may also arrive in chunks. Each answer is in
its record's local time: seconds of its decoded audio. Read together they are the
recording's transcript, so this module puts every segment on the recording's timeline
(the record's `offset` plus the file time its timeline gives), names its speaker by
`(track, channel)` and orders the segments by time. Two speakers talking at once stay
two overlapping segments; `overlaps` lists them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from paribus.components.asr.pipeline import Transcription
from paribus.engine.audio import Piece, file_time
from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word


@dataclass(frozen=True)
class RecordPart:
    """One record of a recording and what the pipeline gave for it.

    Attributes:
        record: The record, with its group, offset, track and channel.
        transcription: The pipeline's answer for it.
        timeline: Where its decoded audio sits in its file (`AudioData.timeline`).
    """

    record: SampleRecord
    transcription: Transcription
    timeline: tuple[Piece, ...]


def merge_recording(parts: Sequence[RecordPart]) -> Transcript:
    """Return one transcript of the recording, its segments in time order.

    Every segment and word is moved to the recording's time and labelled with its
    speaker. A transcript without segments becomes one segment over its whole record;
    an empty one adds nothing. The text is the segments' text in order, the language
    the one every part agrees on (None otherwise). Signals are left out: a value of one
    record says nothing about the recording.

    Raises:
        ValueError: If the parts are not all of one group, or a transcription failed:
            merging around a missing part would hide it, so the caller decides.
    """
    _check_parts(parts)
    segments = sorted(
        (segment for part in parts for segment in _segments(part)),
        key=lambda segment: (segment.start, segment.end, segment.track or 0, segment.channel or 0),
    )
    languages = {t.language for part in parts for t in part.transcription.transcripts}
    return Transcript(
        text=" ".join(segment.text for segment in segments),
        segments=segments,
        language=languages.pop() if len(languages) == 1 else None,
    )


def overlaps(transcript: Transcript) -> list[tuple[TextSegment, TextSegment]]:
    """Return the pairs of segments of different speakers that overlap in time.

    Segments of one speaker that touch are a model's own segmentation, not crosstalk,
    and are left out. Segments are taken in start order, so each is compared only with
    those that start before it ends.
    """
    ordered = sorted(transcript.segments or [], key=lambda segment: segment.start)
    found = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if second.start >= first.end:
                break
            if (first.track, first.channel) != (second.track, second.channel):
                found.append((first, second))
    return found


def _check_parts(parts: Sequence[RecordPart]) -> None:
    """Raise ValueError unless the parts are one group and none of them failed."""
    groups = {part.record.group_id or part.record.id for part in parts}
    if len(groups) > 1:
        raise ValueError(f"parts of one recording expected, got groups {sorted(groups)}")
    failed = [part.record.id for part in parts if part.transcription.failed]
    if failed:
        raise ValueError(f"cannot merge around failed transcriptions: {', '.join(failed)}")


def _segments(part: RecordPart) -> list[TextSegment]:
    """Return a part's segments on the recording's time, labelled with their speaker.

    A segment that names its channel keeps it: one transcript can hold every channel
    of a record (a reference with per-channel segments, an output split by channel).
    """
    found = []
    for index, transcript in enumerate(part.transcription.transcripts):
        channel = _channel(part, index)
        for segment in transcript.segments or [_whole(transcript, part.timeline)]:
            if segment.text.strip():
                own = segment.channel if segment.channel is not None else channel
                found.append(_moved(segment, part, own))
    return found


def _channel(part: RecordPart, index: int) -> int | None:
    """The channel the part's transcript number `index` is for, None for mixed output."""
    if not part.transcription.per_channel:
        return None
    return part.record.channel if part.record.channel is not None else index


def _whole(transcript: Transcript, timeline: Sequence[Piece]) -> TextSegment:
    """A transcript without segments as one segment over all of its record's audio."""
    duration = sum(piece.duration for piece in timeline)
    return TextSegment(start=0.0, end=duration, text=transcript.text)


def _moved(segment: TextSegment, part: RecordPart, channel: int | None) -> TextSegment:
    """The segment and its words on the recording's time, with the part's speaker."""
    words = None
    if segment.words is not None:
        words = [_moved_word(word, part) for word in segment.words]
    return segment.model_copy(
        update={
            "start": _recording_time(part, segment.start),
            "end": _recording_time(part, segment.end, end=True),
            "track": part.record.track,
            "channel": channel,
            "words": words,
        }
    )


def _moved_word(word: Word, part: RecordPart) -> Word:
    """The word on the recording's time."""
    return word.model_copy(
        update={
            "start": _recording_time(part, word.start),
            "end": _recording_time(part, word.end, end=True),
        }
    )


def _recording_time(part: RecordPart, local: float, *, end: bool = False) -> float:
    """A local time of the part's audio as a time of the recording."""
    return (part.record.offset or 0.0) + file_time(part.timeline, local, end=end)
