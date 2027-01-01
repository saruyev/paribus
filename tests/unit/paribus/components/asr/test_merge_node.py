"""Tests for the `merge` node: parts' transcripts back into one per channel, in record time."""

from pathlib import Path

import numpy as np

from paribus.components.asr.merge_node import MergeNode
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, NodeConfig, Part
from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word

_RATE = 1000


def _part(offset_s: float, seconds: float = 2.0, channels: int = 1) -> Part:
    """A silent part of `seconds` starting `offset_s` into the record."""
    samples = np.zeros((channels, int(_RATE * seconds)), dtype=np.float32)
    return Part(AudioData(samples, _RATE), offset_s=offset_s)


def _flow(parts: tuple[Part, ...], transcripts: tuple[tuple[Transcript, ...], ...]) -> Flow:
    """A flow after the model: the parts and the model's answer per part."""
    record = SampleRecord(id="r", audio=Path("r.wav"))
    return Flow(record=record, parts=parts, channels=1, transcripts=transcripts)


def _said(text: str, start: float, end: float, **signals: float) -> Transcript:
    """A transcript with one segment and one word, in the part's own time."""
    word = Word(text=text, start=start, end=end)
    segment = TextSegment(start=start, end=end, text=text, words=[word])
    return Transcript(text=text, segments=[segment], signals=signals, language="en")


def _node() -> MergeNode:
    """A merge node with default settings."""
    return MergeNode(NodeConfig(type="merge"))


def test_segments_and_words_move_to_record_time() -> None:
    """A part starting at 5 s puts its words 5 s later; parts join in offset order."""
    parts = (_part(5.0), _part(1.0))
    flow = _flow(parts, ((_said("late", 0.5, 1.0),), (_said("early", 0.0, 0.4),)))

    merged = _node().run(flow).transcripts[0][0]

    assert merged.text == "early late"
    assert merged.segments is not None
    assert [(s.start, s.end) for s in merged.segments] == [(1.0, 1.4), (5.5, 6.0)]
    assert merged.segments[1].words is not None
    assert merged.segments[1].words[0].start == 5.5
    assert merged.language == "en"


def test_engine_time_adds_up_only_when_every_part_reports_it() -> None:
    """A partial sum would read as the whole, so it is left out."""
    parts = (_part(0.0), _part(3.0))
    both = _flow(parts, ((_said("a", 0, 1, engine_ms=10.0),), (_said("b", 0, 1, engine_ms=5.0),)))
    one = _flow(parts, ((_said("a", 0, 1, engine_ms=10.0),), (_said("b", 0, 1),)))

    assert _node().run(both).transcripts[0][0].signals == {"engine_ms": 15.0}
    assert _node().run(one).transcripts[0][0].signals == {}


def test_text_without_segments_becomes_one_segment_over_its_part() -> None:
    """A model that gives only text is placed over the stretch it was asked about."""
    parts = (_part(4.0, seconds=2.0), _part(0.0, seconds=1.0))
    flow = _flow(
        parts,
        ((Transcript(text="second"),), (_said("first", 0.0, 0.5),)),
    )

    merged = _node().run(flow).transcripts[0][0]

    assert merged.segments is not None
    assert [(s.text, s.start, s.end) for s in merged.segments] == [
        ("first", 0.0, 0.5),
        ("second", 4.0, 6.0),
    ]


def test_all_text_only_stays_text_only() -> None:
    """Without segments anywhere, the merged transcript has none either."""
    flow = _flow((_part(0.0), _part(3.0)), ((Transcript(text="a"),), (Transcript(text="b"),)))

    merged = _node().run(flow).transcripts[0][0]

    assert (merged.text, merged.segments) == ("a b", None)


def test_channels_are_merged_apart() -> None:
    """Channel 0 and channel 1 each get their own joined transcript; nothing is mixed."""
    parts = (_part(0.0, channels=2), _part(3.0, channels=2))
    flow = _flow(
        parts,
        (
            (_said("a0", 0, 1), _said("a1", 0, 1)),
            (_said("b0", 0, 1), _said("b1", 0, 1)),
        ),
    )

    merged = _node().run(flow).transcripts[0]

    assert [t.text for t in merged] == ["a0 b0", "a1 b1"]


def test_no_parts_gives_an_empty_transcript_per_channel() -> None:
    """No speech, no request: the record answers nothing, in every channel."""
    flow = Flow(record=_flow((), ()).record, parts=(), channels=2)

    merged = _node().run(flow).transcripts[0]

    assert [t.text for t in merged] == ["", ""]
    assert all(t.segments is None for t in merged)


def test_a_failed_flow_is_left_as_it_is() -> None:
    """The model's failure is the result; merging around it would hide it."""
    failed = Flow(record=_flow((), ()).record, parts=(_part(0.0),), error="RuntimeError: x")

    assert _node().run(failed) is failed
