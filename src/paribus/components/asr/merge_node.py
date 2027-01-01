"""The `merge` node: the transcripts of a record's parts back into one transcript.

A node that cuts the audio (VAD trim, chunking) hands the model several parts, each with
its `offset_s` in the record. The model answers each in the part's own time, so this node
moves every segment and word to the record's time and joins the parts, channel by
channel: channels are never mixed (architecture section 5.1). Words duplicated where two
parts overlap are not removed here; that needs word timestamps of a measured accuracy
(architecture section 10.4).

A record with no parts (the VAD found no speech) gives an empty transcript per channel
and no request, so nothing was paid and nothing was said.
"""

from dataclasses import replace
from typing import Any

from paribus.engine.nodes import Flow, Node, NodeConfig, Part, register_node
from paribus.engine.types import TextSegment, Transcript, Word

# The transcript signal in which a runtime reports its own engine time (sidecar protocol).
_ENGINE_MS = "engine_ms"


class MergeNode:
    """Joins the transcripts of the flow's parts into one transcript per channel.

    Attributes:
        name: The node's name in timings.
    """

    def __init__(self, config: NodeConfig) -> None:
        """Keep the node's name."""
        self.name = config.label

    def run(self, flow: Flow) -> Flow:
        """Return the flow with one merged transcript per channel in place of per-part ones."""
        if flow.error is not None:
            return flow
        channels = len(flow.transcripts[0]) if flow.transcripts else flow.channels
        merged = tuple(
            _merge_channel(flow.parts, [answer[channel] for answer in flow.transcripts])
            for channel in range(channels)
        )
        return replace(flow, transcripts=(merged,))

    def describe(self) -> dict[str, Any]:
        """Return the node's type; it has no settings."""
        return {"type": "merge"}

    def close(self) -> None:
        """Hold nothing."""


def _merge_channel(parts: tuple[Part, ...], answers: list[Transcript]) -> Transcript:
    """Join one channel's transcripts of the parts, in the order of the parts' offsets."""
    ordered = sorted(zip(parts, answers, strict=True), key=lambda pair: pair[0].offset_s)
    if not ordered:
        return Transcript(text="")
    has_segments = any(answer.segments is not None for _, answer in ordered)
    segments = (
        [segment for part, answer in ordered for segment in _segments(part, answer)]
        if has_segments
        else None
    )
    texts = [answer.text for _, answer in ordered if answer.text]
    languages = [answer.language for _, answer in ordered if answer.language is not None]
    return Transcript(
        text=" ".join(texts),
        segments=segments,
        signals=_engine_time(answers),
        language=languages[0] if languages else None,
    )


def _segments(part: Part, answer: Transcript) -> list[TextSegment]:
    """Return the answer's segments in record time; text without segments becomes one."""
    if answer.segments is None:
        if not answer.text:
            return []
        return [
            TextSegment(
                start=part.offset_s, end=part.offset_s + part.audio.duration, text=answer.text
            )
        ]
    return [_shifted(segment, part.offset_s) for segment in answer.segments]


def _shifted(segment: TextSegment, offset_s: float) -> TextSegment:
    """Return the segment, and its words, moved by `offset_s`."""
    words = (
        None
        if segment.words is None
        else [
            Word(
                text=word.text,
                start=word.start + offset_s,
                end=word.end + offset_s,
                signals=word.signals,
            )
            for word in segment.words
        ]
    )
    return segment.model_copy(
        update={"start": segment.start + offset_s, "end": segment.end + offset_s, "words": words}
    )


def _engine_time(answers: list[Transcript]) -> dict[str, float]:
    """Sum the engine time over parts, the one transcript signal that adds up.

    Returns nothing unless every part reports one: a partial sum would read as the whole.
    """
    if not answers or any(_ENGINE_MS not in answer.signals for answer in answers):
        return {}
    return {_ENGINE_MS: sum(answer.signals[_ENGINE_MS] for answer in answers)}


def _build(config: NodeConfig) -> Node:
    """Build the node; the registry's factory."""
    return MergeNode(config)


register_node("merge", NodeConfig, _build)
