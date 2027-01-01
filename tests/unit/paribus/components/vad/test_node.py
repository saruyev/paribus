"""Tests for the `vad-trim` node: speech stretches out, offsets kept, no speech no parts."""

import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from paribus.components.asr import ASRS, AsrConfig, register_asr
from paribus.components.asr.pipeline import build_pipeline
from paribus.components.vad import VADS, Span, VadConfig, register_vad
from paribus.components.vad.node import VadTrimConfig, VadTrimNode
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, Part
from paribus.engine.types import SampleRecord, TextSegment, Transcript

_RATE = 1000


class _FakeVadConfig(VadConfig):
    """Settings of the fake VAD.

    Attributes:
        channels: The speech spans it finds, one list per channel.
    """

    type: str = "fake-vad"
    channels: list[list[Span]]


class _FakeVad:
    """A VAD that answers the spans it was configured with, whatever the audio."""

    def __init__(self, config: _FakeVadConfig) -> None:
        """Keep the spans."""
        self.config = config

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the configured spans, one list per channel."""
        return [list(spans) for spans in self.config.channels]


class _AsrConfig(AsrConfig):
    """Settings of the fake model (none beyond the base)."""

    languages: list[str] = ["en"]  # noqa: RUF012


class _FakeAsr:
    """A model that says one segment over the whole part it was given."""

    languages: ClassVar[Sequence[str]] = ("en",)
    forces_language = True

    def __init__(self, config: _AsrConfig) -> None:
        """Count the requests it gets."""
        self.config = config
        self.requests = 0

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Return one transcript per channel with a segment over the whole part."""
        self.requests += 1
        end = audio.duration
        return [
            Transcript(text=f"ch{c}", segments=[TextSegment(start=0.0, end=end, text=f"ch{c}")])
            for c in range(audio.samples.shape[0])
        ]

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "fake"}

    def settings(self) -> dict[str, Any]:
        """Return the config as applied settings."""
        return self.config.model_dump()

    def close(self) -> None:
        """Hold nothing."""


@pytest.fixture(autouse=True)
def fakes() -> Iterator[None]:
    """Register the fake VAD and model for one test only."""
    with VADS.restored(), ASRS.restored():
        register_vad("fake-vad", _FakeVadConfig, _FakeVad)
        register_asr("fake", _AsrConfig, _FakeAsr)
        yield


def _node(channels: list[list[Span]], **settings: float) -> VadTrimNode:
    """A trim node over the fake VAD that hears `channels`."""
    config = VadTrimConfig.model_validate(
        {"type": "vad-trim", "vad": {"type": "fake-vad", "channels": channels}, **settings}
    )
    return VadTrimNode(config)


def _flow(seconds: float = 10.0, channels: int = 1) -> Flow:
    """A flow with the record's audio as one part."""
    audio = AudioData(np.ones((channels, int(_RATE * seconds)), dtype=np.float32), _RATE)
    record = SampleRecord(id="r", audio=Path("r.wav"))
    return Flow(record=record, parts=(Part(audio),), channels=channels)


def test_speech_is_padded_joined_and_kept_with_its_offset() -> None:
    """Close stretches become one part; each part says where it starts in the record."""
    node = _node([[(1.0, 2.0), (2.5, 3.0), (6.0, 7.0)]], pad_s=0.2, merge_gap_s=1.0)

    parts = node.run(_flow()).parts

    assert [round(p.offset_s, 3) for p in parts] == [0.8, 5.8]
    assert [p.audio.samples.shape[1] for p in parts] == [2400, 1400]


def test_the_union_of_channels_is_cut_and_every_channel_kept() -> None:
    """Speech in either channel counts, and each part still has both channels."""
    node = _node([[(1.0, 2.0)], [(1.5, 3.0)]], pad_s=0.0)

    [part] = node.run(_flow(channels=2)).parts

    assert (part.offset_s, part.audio.samples.shape) == (1.0, (2, 2000))


def test_no_speech_leaves_no_parts() -> None:
    """Nothing to send is the result, not an error."""
    assert _node([[]]).run(_flow()).parts == ()


def test_padding_stays_inside_the_audio() -> None:
    """Speech at the very edges is padded only as far as the audio goes."""
    node = _node([[(0.1, 0.2), (9.9, 10.0)]], pad_s=0.5, merge_gap_s=0.0)

    parts = node.run(_flow()).parts

    assert [(p.offset_s, p.audio.duration) for p in parts] == [(0.0, 0.7), (9.4, 0.6)]


def test_the_input_audio_is_not_changed() -> None:
    """Parts are copies: writing to one leaves the record's audio as it was."""
    flow = _flow()
    [part] = _node([[(1.0, 2.0)]]).run(flow).parts
    part.audio.samples[:] = 0

    assert float(flow.parts[0].audio.samples.min()) == 1.0


def test_a_vad_without_type_is_refused() -> None:
    """A missing VAD type fails when the config is read, before any model loads."""
    with pytest.raises(ValueError, match="vad needs a 'type'"):
        VadTrimConfig.model_validate({"type": "vad-trim", "vad": {}})


def _wav(folder: Path, seconds: float = 10.0) -> SampleRecord:
    """A record on a silent mono 16-bit wav at the test rate."""
    path = folder / "a.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes(np.zeros(int(_RATE * seconds), dtype="<i2").tobytes())
    return SampleRecord(id="a", audio=path)


def _pipeline(speech: list[list[Span]]) -> Any:
    """Trim, transcribe and merge, priced at $1 per audio second."""
    return build_pipeline(
        {
            "name": "trimmed",
            "nodes": [
                {"type": "vad-trim", "vad": {"type": "fake-vad", "channels": speech}, "pad_s": 0},
                {"type": "asr", "asr": {"type": "fake"}},
                {"type": "merge"},
            ],
            "cost": {"type": "per-audio", "price": 1, "unit_s": 1},
        }
    )


def test_pipeline_pays_only_for_the_speech_and_times_it_in_record_time(tmp_path: Path) -> None:
    """Two seconds of speech in ten cost two dollars; segments sit where the speech was."""
    result = _pipeline([[(1.0, 2.0), (6.0, 7.0)]]).transcribe(_wav(tmp_path))

    assert result.cost == pytest.approx(2.0)
    assert [(s.start, s.end) for s in result.transcripts[0].segments or []] == [
        (1.0, 2.0),
        (6.0, 7.0),
    ]
    assert set(result.node_ms) == {"vad-trim", "asr", "merge"}


def test_pipeline_on_a_record_without_speech_asks_nothing_and_pays_nothing(tmp_path: Path) -> None:
    """No speech: no request, no price, an empty transcript instead of a hallucination."""
    pipeline = _pipeline([[]])

    result = pipeline.transcribe(_wav(tmp_path))

    assert not result.failed
    assert result.cost == 0
    assert result.usage is None
    assert [t.text for t in result.transcripts] == [""]
    assert pipeline.asr.requests == 0
