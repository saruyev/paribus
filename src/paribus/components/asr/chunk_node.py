"""The `chunk` node: cut the audio into windows the model is asked about one by one.

Whether to cut at all, and how, is an experiment (architecture section 8): it trades
latency and memory against accuracy at the seams. This node is the first way to cut,
windows of a fixed length without overlap, so the experiment has an uncut and a cut
pipeline to compare. The `merge` node puts the transcripts back in record time; removing
words that two overlapping windows both heard needs word timestamps of a measured
accuracy (section 10.4), so overlap waits for them.

A hard cut can fall in the middle of a word. With a `vad`, each cut moves to the middle of
the longest pause in the last `search_s` seconds of its window, and falls back to the
hard cut where there is none. The audio contract (section 5.1) holds: windows are copies
of the audio the node got, all channels, same rate, each with its `offset_s`.

```yaml
nodes:
  - {type: chunk, window_s: 30, vad: {type: silero}, search_s: 5}
  - {type: asr, asr: {type: faster-whisper, model: large-v3-turbo}}
  - {type: merge}
```
"""

import itertools
from dataclasses import replace
from typing import Any

from pydantic import Field, field_validator

from paribus.components.vad import Span, Vad, build_vad, union
from paribus.engine.audio import slice_audio
from paribus.engine.nodes import Flow, Node, NodeConfig, Part, register_node


class ChunkConfig(NodeConfig):
    """A `chunk` node as written in YAML.

    Attributes:
        window_s: The length windows are cut at; audio no longer than this is not cut.
        min_tail_s: A last window shorter than this joins the one before it, so the
            model is not asked about a fragment.
        vad: The VAD that finds pauses to cut in, as `build_vad` takes it; None cuts at
            exactly `window_s`.
        search_s: How far back from a window's end a pause is looked for; at most half
            the window counts, so no window shrinks below half its length.
    """

    window_s: float = Field(default=30.0, gt=0)
    min_tail_s: float = Field(default=1.0, ge=0)
    vad: dict[str, Any] | None = None
    search_s: float = Field(default=5.0, gt=0)

    @field_validator("vad")
    @classmethod
    def _has_type(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Require the VAD's `type`, so a typo fails before the model loads."""
        if value is not None and "type" not in value:
            raise ValueError("vad needs a 'type'")
        return value


class ChunkNode:
    """Cuts every part of the flow into windows.

    Attributes:
        name: The node's name in timings.
        vad: The VAD that finds pauses; None when windows are cut where they end.
    """

    def __init__(self, config: ChunkConfig) -> None:
        """Load the VAD if the config names one."""
        self.name = config.label
        self.config = config
        self.vad: Vad | None = None if config.vad is None else build_vad(config.vad)

    def run(self, flow: Flow) -> Flow:
        """Return the flow with each part replaced by its windows, in order."""
        return replace(flow, parts=tuple(w for part in flow.parts for w in self._cut(part)))

    def describe(self) -> dict[str, Any]:
        """Return the node's type and its settings."""
        return {
            "type": "chunk",
            "settings": {
                "window_s": self.config.window_s,
                "min_tail_s": self.config.min_tail_s,
                "vad": self.config.vad,
                "search_s": self.config.search_s,
            },
        }

    def close(self) -> None:
        """Hold nothing the VAD needs freed."""

    def _cut(self, part: Part) -> list[Part]:
        """Return the windows of one part; the part itself if it fits in one."""
        duration = part.audio.duration
        if duration <= self.config.window_s:
            return [part]
        speech = [] if self.vad is None else union(self.vad.speech(part.audio))
        edges = [0.0]
        while duration - edges[-1] > self.config.window_s:
            edges.append(self._edge(speech, edges[-1]))
        if duration - edges[-1] >= self.config.min_tail_s:
            edges.append(duration)
        else:
            edges[-1] = duration
        return [
            Part(slice_audio(part.audio, start, end), offset_s=part.offset_s + start)
            for start, end in itertools.pairwise(edges)
        ]

    def _edge(self, speech: list[Span], start: float) -> float:
        """Return where the window starting at `start` ends: its length, or a pause near it."""
        end = start + self.config.window_s
        if self.vad is None:
            return end
        earliest = max(start + self.config.window_s / 2, end - self.config.search_s)
        gaps = _gaps(speech, earliest, end)
        if not gaps:
            return end
        first, last = max(gaps, key=lambda gap: gap[1] - gap[0])
        return (first + last) / 2


def _gaps(speech: list[Span], first: float, last: float) -> list[Span]:
    """Return the stretches of [`first`, `last`] with no speech."""
    gaps: list[Span] = []
    cursor = first
    for start, end in speech:
        if end <= cursor:
            continue
        if start >= last:
            break
        if start > cursor:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < last:
        gaps.append((cursor, last))
    return gaps


def _build(config: ChunkConfig) -> Node:
    """Build the node; the registry's factory."""
    return ChunkNode(config)


register_node("chunk", ChunkConfig, _build)
