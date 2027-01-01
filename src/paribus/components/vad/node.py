"""The `vad-trim` node: send the model only the audio that has speech in it.

Silence, music and noise are where ASR models write text nobody said, and they are billed
like speech. This node runs a VAD on each channel, takes the union of where any channel
speaks, pads it, joins speech that is close together and hands on one part per stretch.
What lies outside the parts is not sent, so a record without speech costs no request at
all (the `merge` node turns that into an empty transcript).

The audio contract (architecture section 5.1) holds: the VAD reads every channel
separately on its own resampled copy, and the parts are slices of the audio the node got,
at its rate and with all its channels. It changes nothing but where the audio starts and
ends, and each part says where it starts in the record.

```yaml
nodes:
  - {type: vad-trim, vad: {type: silero, threshold: 0.7}, pad_s: 0.2, merge_gap_s: 1.0}
  - {type: asr, asr: {type: faster-whisper, model: large-v3-turbo}}
  - {type: merge}
```
"""

from dataclasses import replace
from typing import Any

from pydantic import Field, field_validator

from paribus.components.vad import Span, Vad, build_vad, union
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, Node, NodeConfig, Part, register_node


class VadTrimConfig(NodeConfig):
    """A `vad-trim` node as written in YAML.

    Attributes:
        vad: The VAD's settings, as `build_vad` takes them; its `type` is required.
        pad_s: Speech is widened by this on both sides, so a word's edge is not cut.
        merge_gap_s: Stretches closer than this (after padding) become one part, so a
            pause inside a sentence does not split it.
    """

    vad: dict[str, Any]
    pad_s: float = Field(default=0.2, ge=0)
    merge_gap_s: float = Field(default=1.0, ge=0)

    @field_validator("vad")
    @classmethod
    def _has_type(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Require the VAD's `type`, so a typo fails before the model loads."""
        if "type" not in value:
            raise ValueError("vad needs a 'type'")
        return value


class VadTrimNode:
    """Cuts every part of the flow down to the stretches with speech in them.

    Attributes:
        name: The node's name in timings.
        vad: The VAD; loaded when the node is built.
    """

    def __init__(self, config: VadTrimConfig) -> None:
        """Load the VAD the config describes and keep the trimming settings."""
        self.name = config.label
        self.config = config
        self.vad: Vad = build_vad(config.vad)

    def run(self, flow: Flow) -> Flow:
        """Return the flow with each part replaced by its speech stretches, possibly none."""
        trimmed = tuple(piece for part in flow.parts for piece in self._trim(part))
        return replace(flow, parts=trimmed)

    def describe(self) -> dict[str, Any]:
        """Return the node's type, its trimming settings and the VAD's."""
        return {
            "type": "vad-trim",
            "settings": {
                "vad": self.config.vad,
                "pad_s": self.config.pad_s,
                "merge_gap_s": self.config.merge_gap_s,
            },
        }

    def close(self) -> None:
        """Hold nothing the VAD needs freed."""

    def _trim(self, part: Part) -> list[Part]:
        """Return the speech stretches of one part as parts of their own."""
        spans = _joined(
            _padded(union(self.vad.speech(part.audio)), self.config.pad_s, part.audio.duration),
            self.config.merge_gap_s,
        )
        return [
            Part(_slice(part.audio, start, end), offset_s=part.offset_s + start)
            for start, end in spans
        ]


def _padded(spans: list[Span], pad_s: float, duration: float) -> list[Span]:
    """Widen each span by `pad_s` on both sides, inside the audio."""
    return [(max(0.0, start - pad_s), min(duration, end + pad_s)) for start, end in spans]


def _joined(spans: list[Span], gap_s: float) -> list[Span]:
    """Join sorted spans that are no more than `gap_s` apart."""
    joined: list[Span] = []
    for start, end in spans:
        if joined and start - joined[-1][1] <= gap_s:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


def _slice(audio: AudioData, start_s: float, end_s: float) -> AudioData:
    """Return a copy of `audio` from `start_s` to `end_s`, every channel, at its rate.

    The copy carries no timeline: it is a piece of audio in memory, and its place in the
    record is the part's `offset_s`.
    """
    first = round(start_s * audio.sample_rate)
    last = round(end_s * audio.sample_rate)
    return AudioData(audio.samples[:, first:last].copy(), audio.sample_rate)


def _build(config: VadTrimConfig) -> Node:
    """Build the node; the registry's factory."""
    return VadTrimNode(config)


register_node("vad-trim", VadTrimConfig, _build)
