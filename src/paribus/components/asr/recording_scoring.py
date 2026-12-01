"""Scoring a recording's merged transcript per speaker, and the words given to the wrong one.

A recording with a track per participant is transcribed per track and merged
(`paribus.components.asr.merge`); its reference is merged the same way, from each
record's `reference_segments`. Each speaker, `(track, channel)`, is known from the
track, so there is nothing to guess about who is who; what can still go wrong is a
word heard right on the wrong track. A microphone that picks up the person next to it
(bleed) makes the model write that person's words twice: once where they belong, once
on the wrong track.

Two counts tell that apart:

- **attributed** errors: each speaker's text against that speaker's reference, summed
  (cpWER with the speakers known). A word on the wrong track is an error twice: missing
  from its speaker and inserted on the other.
- **agnostic** errors: all text in time order against all of the reference in time
  order, speakers ignored. A word on the wrong track is not an error here.

Their difference, `attribution_errors`, is the cost of attribution. The agnostic count
puts words in time order, which is an approximation: when two people talk at once the
reference and the model can order their words differently, so the agnostic count can
be a little too high and the difference a little too low, even below zero. The exact
measure (ORC-WER, the best assignment of reference utterances to output streams) needs
a native dependency; it is a separate task.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from paribus.components.asr.merge import RecordPart, merge_recording
from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.scoring import Errors, align, units
from paribus.engine.audio import Piece
from paribus.engine.types import SampleRecord, TextSegment, Transcript

# Who spoke a segment: its track and channel.
type Speaker = tuple[int | None, int | None]

# A record of the recording and where its audio sits in its file (`AudioData.timeline`).
type TimedRecord = tuple[SampleRecord, tuple[Piece, ...]]


@dataclass(frozen=True)
class RecordingReference:
    """The gold transcript of a recording, merged from its records' references.

    Attributes:
        transcript: The references on the recording's time, speakers labelled.
        timed: True when every record gave `reference_segments`; otherwise a record's
            text only spans its whole record, and time order says nothing.
    """

    transcript: Transcript
    timed: bool


def merge_references(records: Sequence[TimedRecord]) -> RecordingReference:
    """Merge the records' references the way their transcripts are merged.

    A record's `reference_segments` keep their times (and their channels, when they
    name them); a plain `reference` covers its record.

    Raises:
        ValueError: If a record has no reference (silence has an empty one, not none),
            or the records are not of one group.
    """
    missing = [record.id for record, _ in records if record.reference is None]
    if missing:
        raise ValueError(f"records without a reference: {', '.join(missing)}")
    parts = [
        RecordPart(record=record, transcription=_as_transcription(record), timeline=timeline)
        for record, timeline in records
    ]
    timed = all(record.reference_segments is not None for record, _ in records)
    return RecordingReference(transcript=merge_recording(parts), timed=timed)


def _as_transcription(record: SampleRecord) -> Transcription:
    """A record's reference in the shape `merge_recording` reads: one transcript.

    It is marked `per_channel` False unless its segments name their channels, so a
    reference written for all channels at once is not credited to channel 0; scoring
    then joins the transcript's channels of that track to match (see `_by_speaker`).
    """
    segments = record.reference_segments
    named = segments is not None and all(s.channel is not None for s in segments)
    reference = Transcript(text=record.reference or "", segments=segments)
    return Transcription(
        transcripts=(reference,), wall_ms=None, engine_ms=None, cost=None, per_channel=named
    )


@dataclass(frozen=True)
class RecordingScore:
    """Errors of a merged transcript against a merged reference.

    Attributes:
        per_speaker: Each speaker's errors, for every speaker in the reference or the
            transcript; a speaker only the transcript has is all insertions.
        attributed: The per-speaker errors summed.
        agnostic: Errors with speakers ignored, words in time order; None when the
            reference is not timed (`RecordingReference.timed`).
    """

    per_speaker: dict[Speaker, Errors]
    attributed: Errors
    agnostic: Errors | None

    @property
    def attribution_errors(self) -> int | None:
        """Edits caused only by words on the wrong speaker; None without `agnostic`."""
        return None if self.agnostic is None else self.attributed.total - self.agnostic.total


def score_recording(
    hypothesis: Transcript, reference: RecordingReference, language: str | None
) -> RecordingScore:
    """Score a merged transcript against a merged reference, per speaker and as a whole.

    Args:
        hypothesis: The pipeline's transcript of the recording (`merge_recording`).
        reference: The gold transcript of the recording (`merge_references`).
        language: Decides the units errors are counted in (see `scoring.units`).
    """
    reference_text = _by_speaker(reference.transcript, frozenset())
    whole_tracks = frozenset(track for track, channel in reference_text if channel is None)
    hypothesis_text = _by_speaker(hypothesis, whole_tracks)
    per_speaker = {
        speaker: align(
            units(reference_text.get(speaker, ""), language),
            units(hypothesis_text.get(speaker, ""), language),
        )
        for speaker in sorted(reference_text.keys() | hypothesis_text.keys(), key=_order)
    }
    attributed = sum(per_speaker.values(), Errors())
    agnostic = None
    if reference.timed:
        agnostic = align(
            units(_in_time_order(reference.transcript.segments or []), language),
            units(_in_time_order(hypothesis.segments or []), language),
        )
    return RecordingScore(per_speaker=per_speaker, attributed=attributed, agnostic=agnostic)


def _by_speaker(transcript: Transcript, whole_tracks: frozenset[int | None]) -> dict[Speaker, str]:
    """Each speaker's text, segments in time order.

    On a track in `whole_tracks` the channels are one speaker, `(track, None)`: its
    reference does not say which channel spoke, so the transcript is scored the same way.
    """
    texts: dict[Speaker, list[str]] = {}
    for segment in sorted(transcript.segments or [], key=lambda s: s.start):
        channel = None if segment.track in whole_tracks else segment.channel
        texts.setdefault((segment.track, channel), []).append(segment.text)
    return {speaker: " ".join(parts) for speaker, parts in texts.items()}


def _in_time_order(segments: Sequence[TextSegment]) -> str:
    """All segments' text in order of their start, whoever spoke."""
    return " ".join(segment.text for segment in sorted(segments, key=lambda s: s.start))


def _order(speaker: Speaker) -> tuple[int, int]:
    """Sort key for speakers: by track, then channel, None first."""
    track, channel = speaker
    return (-1 if track is None else track, -1 if channel is None else channel)
