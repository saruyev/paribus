"""What flows through a pipeline: audio parts, the state around them, and the node protocol.

A pipeline is a list of nodes, one per step of the experiment flow (architecture section
10.6). A node takes a `Flow` and returns the next one, so any node can be swapped for
another in an experiment without the rest knowing. A `Flow` starts as the record's
decoded audio in one `Part`; a node that cuts the audio (chunking, VAD trim) hands on
several parts with their offsets in the record's time, and the node that merges
transcripts puts them back.

The audio contract (section 5.1) holds here: a node gets the audio the step before handed
on, a node whose model needs another rate resamples its own copy, and nothing mixes
channels. Only a node the user switched on changes the audio it hands on.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from paribus.components.asr.cost import Usage
from paribus.engine.audio import AudioData
from paribus.engine.types import SampleRecord, Transcript


@dataclass(frozen=True)
class Part:
    """A stretch of the record's audio on its way through the pipeline.

    Not `audio.Piece`, which says where decoded samples sit in the file; a part says
    where it sits in the record.

    Attributes:
        audio: The samples of this part, all channels, at the rate the step before
            handed on.
        offset_s: Where the part starts, in seconds from the start of the record's
            decoded audio.
    """

    audio: AudioData
    offset_s: float = 0.0


@dataclass(frozen=True)
class Flow:
    """The state handed from node to node for one record.

    Attributes:
        record: The record being processed; never changes.
        parts: The audio to work on; one part until a node cuts it.
        channels: Channels of the record's audio, so a flow with no parts left (no speech
            found) can still answer one empty transcript per channel.
        language: The language to tell the model; None leaves it to the model. A
            language-ID node sets it.
        transcripts: Per part, one transcript per channel; empty until a transcribing
            node has run, and empty again when the model failed.
        usages: What each request to the model used, one per part it was asked about,
            a failed request included, so every request can be priced.
        timings_ms: Wall time of each node that has run, by node name.
        error: `ErrorType: message` when the model failed; later nodes do not run.
        notes: What a node did that the result should be read with, in words: the model
            was not told the language because it does not know it, and the like.
    """

    record: SampleRecord
    parts: tuple[Part, ...]
    channels: int = 1
    language: str | None = None
    transcripts: tuple[tuple[Transcript, ...], ...] = ()
    usages: tuple[Usage, ...] = ()
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    error: str | None = None
    notes: tuple[str, ...] = ()


class Node(Protocol):
    """One step of a pipeline, as the pipeline sees it.

    Attributes:
        name: Tells the node apart in timings and reports; unique within a pipeline.
    """

    name: str

    def run(self, flow: Flow) -> Flow:
        """Return the flow after this step; the argument is not changed."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return the node's type, every setting it applied and what it runs on."""
        ...

    def close(self) -> None:
        """Free what the node holds (model weights, GPU memory, a process)."""
        ...
