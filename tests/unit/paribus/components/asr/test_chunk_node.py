"""Tests for the `chunk` node: windows, pauses to cut in, tails, offsets and copies."""

import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paribus.components.asr import ASRS, AsrConfig, register_asr
from paribus.components.asr.chunk_node import ChunkConfig, ChunkNode
from paribus.components.asr.pipeline import build_pipeline
from paribus.components.vad import VADS, Span, VadConfig, register_vad
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, Part
from paribus.engine.types import SampleRecord, TextSegment, Transcript

_RATE = 1000


class _FakeVadConfig(VadConfig):
    """Settings of the fake VAD.

    Attributes:
        spans: The speech spans it finds, in the only channel.
    """

    type: str = "fake-vad"
    spans: list[Span]


class _FakeVad:
    """A VAD that answers the spans it was configured with."""

    def __init__(self, config: _FakeVadConfig) -> None:
        """Keep the spans."""
        self.config = config

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the configured spans as the only channel's."""
        return [list(self.config.spans)]


@pytest.fixture(autouse=True)
def fake_type() -> Iterator[None]:
    """Register the fake VAD for one test only."""
    with VADS.restored():
        register_vad("fake-vad", _FakeVadConfig, _FakeVad)
        yield


def _flow(seconds: float, offset_s: float = 0.0) -> Flow:
    """A flow with one stereo part of `seconds` starting `offset_s` into the record."""
    audio = AudioData(np.ones((2, int(_RATE * seconds)), dtype=np.float32), _RATE)
    record = SampleRecord(id="r", audio=Path("r.wav"))
    return Flow(record=record, parts=(Part(audio, offset_s),), channels=2)


def _node(**settings: object) -> ChunkNode:
    """A chunk node with the given settings."""
    return ChunkNode(ChunkConfig.model_validate({"type": "chunk", **settings}))


def _shape(flow: Flow) -> list[tuple[float, float]]:
    """Each part as (offset, duration), rounded."""
    return [(round(p.offset_s, 3), round(p.audio.duration, 3)) for p in flow.parts]


def test_windows_are_cut_at_their_length_with_offsets() -> None:
    """25 s in 10 s windows: 10, 10 and a 5 s tail, each placed in the record."""
    cut = _node(window_s=10).run(_flow(25.0, offset_s=100.0))

    assert _shape(cut) == [(100.0, 10.0), (110.0, 10.0), (120.0, 5.0)]
    assert cut.parts[0].audio.samples.shape[0] == 2


def test_audio_that_fits_is_not_cut() -> None:
    """A part no longer than the window goes on as it is."""
    flow = _flow(8.0)

    assert _node(window_s=10).run(flow).parts == flow.parts


def test_a_short_tail_joins_the_window_before() -> None:
    """A fragment of 0.5 s is not sent alone; the window before it grows."""
    cut = _node(window_s=10, min_tail_s=1.0).run(_flow(20.5))

    assert _shape(cut) == [(0.0, 10.0), (10.0, 10.5)]


def test_the_cut_moves_into_the_longest_pause_near_the_end() -> None:
    """Speech covers 0-7.5 s and 9.5-30 s: the first cut goes to 8.5 s, the middle of the gap."""
    node = _node(
        window_s=10, search_s=5, vad={"type": "fake-vad", "spans": [(0.0, 7.5), (9.5, 30.0)]}
    )

    cut = node.run(_flow(30.0))

    assert cut.parts[1].offset_s == pytest.approx(8.5)
    assert cut.parts[0].audio.duration == pytest.approx(8.5)


def test_without_a_pause_the_cut_is_hard() -> None:
    """Continuous speech is cut exactly at the window length."""
    node = _node(window_s=10, vad={"type": "fake-vad", "spans": [(0.0, 30.0)]})

    assert _shape(node.run(_flow(25.0)))[:2] == [(0.0, 10.0), (10.0, 10.0)]


def test_windows_are_copies() -> None:
    """Changing a window leaves the record's audio as it was."""
    flow = _flow(25.0)
    cut = _node(window_s=10).run(flow)
    cut.parts[0].audio.samples[:] = 0

    assert float(flow.parts[0].audio.samples.min()) == 1.0


def test_a_vad_without_type_is_refused() -> None:
    """A missing VAD type fails when the config is read."""
    with pytest.raises(ValueError, match="vad needs a 'type'"):
        ChunkConfig.model_validate({"type": "chunk", "vad": {}})


class _AsrConfig(AsrConfig):
    """Settings of the fake model (none beyond the base)."""

    languages: list[str] = ["en"]  # noqa: RUF012


class _FakeAsr:
    """A model that says one segment over the whole window it was given."""

    languages = ("en",)
    forces_language = True

    def __init__(self, config: _AsrConfig) -> None:
        """Keep the config."""
        self.config = config

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Return one transcript per channel with a segment over the whole window."""
        return [
            Transcript(text="w", segments=[TextSegment(start=0.0, end=audio.duration, text="w")])
            for _ in range(audio.samples.shape[0])
        ]

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "fake"}

    def settings(self) -> dict[str, Any]:
        """Return the config as applied settings."""
        return self.config.model_dump()

    def close(self) -> None:
        """Hold nothing."""


def test_chunk_model_merge_puts_the_windows_back_in_record_time(tmp_path: Path) -> None:
    """25 s in 10 s windows: three requests, and three segments tiling the record."""
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes(np.zeros(25 * _RATE, dtype="<i2").tobytes())
    with ASRS.restored():
        register_asr("fake", _AsrConfig, _FakeAsr)
        pipeline = build_pipeline(
            {
                "name": "chunked",
                "nodes": [
                    {"type": "chunk", "window_s": 10},
                    {"type": "asr", "asr": {"type": "fake"}},
                    {"type": "merge"},
                ],
                "cost": {"type": "per-audio", "price": 0, "unit_s": 1, "per_request": 1},
            }
        )
        result = pipeline.transcribe(SampleRecord(id="a", audio=path))

    segments = result.transcripts[0].segments or []
    assert [(s.start, s.end) for s in segments] == [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0)]
    assert result.cost == pytest.approx(3.0)
