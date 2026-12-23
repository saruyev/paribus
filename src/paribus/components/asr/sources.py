"""Where a record's transcription comes from: the pipeline's own output, or a run.

Most of an investigation needs no model at all: if the user already has what their
pipeline wrote (production transcripts, `SampleRecord.output`), profiling, signals and
slices work on that (offline mode, architecture section 10). Only experiments run a
pipeline. Both are a `TranscriptSource`, so the code downstream does not care which:
`ExistingOutputs` here, and a pipeline whose runs are stored (`stored.py`).

An existing output is one `Transcript` per record. A pipeline answers per channel, so
the output is split by the channel its segments name; when they name none, it stays one
transcript for all channels mixed, marked `per_channel=False` rather than guessed.
"""

from collections.abc import Sequence
from typing import Protocol

from paribus.components.asr.pipeline import Transcription
from paribus.engine.types import SampleRecord, TextSegment, Transcript


class TranscriptSource(Protocol):
    """Gives the transcription of a record, whatever produced it."""

    @property
    def name(self) -> str:
        """Return the source's name in reports: a pipeline's name, or `existing`."""
        ...

    def transcription(self, record: SampleRecord) -> Transcription | None:
        """Return the record's transcription, or None if this source has none for it."""
        ...


class ExistingOutputs:
    """The pipeline's own outputs, as the records carry them; nothing is run.

    Attributes:
        output: The name of the transcript to read from `SampleRecord.outputs` (a
            competitor, a variant); None reads the record's default `output`.
    """

    def __init__(self, output: str | None = None) -> None:
        """Choose which of the records' transcripts this source reads."""
        self.output = output

    @property
    def name(self) -> str:
        """Return `existing`, or `existing:<output>` for a named transcript."""
        return "existing" if self.output is None else f"existing:{self.output}"

    def transcription(self, record: SampleRecord) -> Transcription | None:
        """Return the record's chosen output split by channel, unmeasured and unpriced.

        None when the record has no such output (not a provider that ran and said nothing).

        Time, usage and cost are None: paribus did not run the request, and a time
        nobody measured is not reported as zero.
        """
        output = record.output_named(self.output)
        if output is None:
            return None
        transcripts, per_channel = split_channels(output, record.channel)
        return Transcription(
            transcripts=transcripts,
            wall_ms=None,
            engine_ms=None,
            cost=None,
            per_channel=per_channel,
        )


def split_channels(output: Transcript, channel: int | None) -> tuple[tuple[Transcript, ...], bool]:
    """Split one output into one transcript per channel, where the output says how.

    - A record on one `channel` has one channel: the output is its transcript.
    - When every segment names its channel, channel k gets the segments of k, in their
      order, with the output's language. Channels up to the highest named one are
      kept, an empty transcript for one with no segment (a silent side). Silent
      channels after the highest named one cannot be known without the audio.
    - Otherwise (no segments, or some without a channel), the output stays one
      transcript for all channels mixed.

    The output's own signals go to a channel only when it is the only one: a value
    for the whole record does not belong to either side.

    Returns:
        The transcripts, and True if they are one per channel.
    """
    if channel is not None:
        return (output,), True
    segments = output.segments or []
    if not segments or any(segment.channel is None for segment in segments):
        return (output,), False
    count = 1 + max(segment.channel or 0 for segment in segments)
    if count == 1:
        return (output,), True
    by_channel: list[list[TextSegment]] = [[] for _ in range(count)]
    for segment in segments:
        by_channel[segment.channel or 0].append(segment)
    return tuple(_channel_transcript(part, output.language) for part in by_channel), True


def _channel_transcript(segments: Sequence[TextSegment], language: str | None) -> Transcript:
    """One channel's transcript: its segments, their text joined, the output's language."""
    return Transcript(
        text=" ".join(segment.text for segment in segments if segment.text),
        segments=list(segments),
        language=language,
    )
