"""Tests for offline mode: existing outputs as transcriptions, split by channel."""

from pathlib import Path

from paribus.components.asr.sources import ExistingOutputs, split_channels
from paribus.engine.types import SampleRecord, TextSegment, Transcript


def _segment(text: str, channel: int | None, start: float = 0.0) -> TextSegment:
    """A one-second segment on `channel` starting at `start`."""
    return TextSegment(start=start, end=start + 1, text=text, channel=channel)


def _output(*segments: TextSegment) -> Transcript:
    """An output in English whose text is its segments' texts, with one signal."""
    return Transcript(
        text=" ".join(s.text for s in segments),
        segments=list(segments),
        language="en",
        signals={"avg_logprob": -0.3},
    )


def test_record_on_one_channel_keeps_the_output() -> None:
    """A record that is one channel already has its transcript, signals and all."""
    output = _output(_segment("hi", None))
    assert split_channels(output, 1) == ((output,), True)


def test_segments_with_channels_are_split() -> None:
    """Each channel gets its own segments in order, the language, and no record signals."""
    output = _output(_segment("hello", 0), _segment("hi", 1, 0.5), _segment("bye", 0, 2))

    transcripts, per_channel = split_channels(output, None)

    assert per_channel
    assert [t.text for t in transcripts] == ["hello bye", "hi"]
    assert all(t.language == "en" and t.signals == {} for t in transcripts)


def test_silent_channel_in_between_is_empty() -> None:
    """A channel with no segment below the highest named one is an empty transcript."""
    transcripts, _ = split_channels(_output(_segment("a", 0), _segment("c", 2)), None)
    assert [t.text for t in transcripts] == ["a", "", "c"]


def test_only_channel_zero_keeps_the_output() -> None:
    """Segments all on channel 0 are one channel: the output is kept as it is."""
    output = _output(_segment("a", 0))
    assert split_channels(output, None) == ((output,), True)


def test_unknown_channels_stay_mixed() -> None:
    """No segments, or a segment without a channel, leave one mixed transcript."""
    plain = Transcript(text="hi")
    partial = _output(_segment("a", 0), _segment("b", None))

    assert split_channels(plain, None) == ((plain,), False)
    assert split_channels(partial, None) == ((partial,), False)


def test_existing_outputs_are_unmeasured(tmp_path: Path) -> None:
    """An existing output has transcripts but no time, usage or price."""
    record = SampleRecord(
        id="r", audio=tmp_path / "a.wav", output=_output(_segment("a", 0), _segment("b", 1))
    )

    result = ExistingOutputs().transcription(record)

    assert result is not None
    assert [t.text for t in result.transcripts] == ["a", "b"]
    assert (result.wall_ms, result.usage, result.cost) == (None, None, None)
    assert result.per_channel and not result.failed and not result.cached


def test_record_without_output_has_none(tmp_path: Path) -> None:
    """A record the pipeline has no output for gives no transcription, not an empty one."""
    record = SampleRecord(id="r", audio=tmp_path / "a.wav")
    assert ExistingOutputs().transcription(record) is None
    assert ExistingOutputs().name == "existing"


def test_a_named_output_is_read_by_its_name(tmp_path: Path) -> None:
    """`ExistingOutputs("google")` reads that competitor's transcript, not the default."""
    record = SampleRecord(
        id="r",
        audio=tmp_path / "a.wav",
        output=_output(_segment("ours", 0)),
        outputs={"google": _output(_segment("theirs", 0))},
    )
    source = ExistingOutputs("google")

    result = source.transcription(record)

    assert source.name == "existing:google"
    assert result is not None and [t.text for t in result.transcripts] == ["theirs"]


def test_a_record_without_the_named_output_has_none(tmp_path: Path) -> None:
    """A provider that was not run on a record gives no transcription, never an empty one."""
    record = SampleRecord(id="r", audio=tmp_path / "a.wav", output=_output(_segment("a", 0)))
    assert ExistingOutputs("google").transcription(record) is None
