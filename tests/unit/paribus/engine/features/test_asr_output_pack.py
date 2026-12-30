"""Tests for paribus.engine.features.asr_output_pack: output heuristics per channel."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest

from paribus.components import tagger as tagger_module
from paribus.components import vad as vad_module
from paribus.components.asr.pipeline import Transcription
from paribus.components.tagger import TaggerConfig, register_tagger
from paribus.components.vad import Span, VadConfig, register_vad
from paribus.engine.audio import AudioData
from paribus.engine.features import Components, FeatureRow, RecordContext, build_pack
from paribus.engine.features.asr_output_pack import (
    SPECS,
    compression_ratio,
    repetition_ratio,
    text_in_silence_ratio,
    text_values,
)
from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word
from paribus.store.feature_cache import FeatureCache

_RATE = 16000


class _HalfVadConfig(VadConfig):
    """Settings of a fake VAD: half a second of speech on channel 0, none on channel 1."""

    type: Literal["half"] = "half"


class _HalfVad:
    """A fake VAD: 0-0.5 s on channel 0, no speech on any other channel."""

    def __init__(self, config: _HalfVadConfig) -> None:
        """Nothing to load."""

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return half a second on channel 0 and nothing elsewhere."""
        return [[(0.0, 0.5)] if i == 0 else [] for i in range(len(audio.samples))]


class _UnusedTaggerConfig(TaggerConfig):
    """Settings of a tagger the pack must never build."""

    type: Literal["unused"] = "unused"


def _no_tagger(config: _UnusedTaggerConfig) -> tagger_module.Tagger:
    """Fail the test: `asr_output` needs no tagger."""
    raise AssertionError("asr_output built the tagger")


class _Fixed:
    """A transcript source that gives one fixed transcription."""

    def __init__(self, transcription: Transcription) -> None:
        """Keep the transcription."""
        self._transcription = transcription

    @property
    def name(self) -> str:
        """Return a fixed name."""
        return "fixed"

    def transcription(self, record: SampleRecord) -> Transcription | None:
        """Return the fixed transcription."""
        return self._transcription


@pytest.fixture(autouse=True)
def _fakes() -> Iterator[None]:
    """Register the fake VAD and the tagger that must stay unbuilt."""
    with vad_module.VADS.restored(), tagger_module.TAGGERS.restored():
        register_vad("half", _HalfVadConfig, _HalfVad)
        register_tagger("unused", _UnusedTaggerConfig, _no_tagger)
        yield


def _stereo_record(tmp_path: Path) -> SampleRecord:
    """Write one second of stereo silence as 16-bit WAV and return a record on it."""
    samples = np.zeros((2, _RATE), dtype=np.float32)
    path = tmp_path / "r.wav"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=_RATE, layout="stereo")
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = _RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return SampleRecord(id="r", audio=path, language="en")


def _rows(tmp_path: Path, transcription: Transcription | None) -> list[FeatureRow]:
    """Compute the pack on a stereo record with the given transcription."""
    source = None if transcription is None else _Fixed(transcription)
    components = Components({"type": "half"}, {"type": "unused"}, source)
    pack = build_pack({"type": "asr_output"})
    with FeatureCache(tmp_path / "cache.sqlite") as cache:
        return pack.compute(RecordContext(_stereo_record(tmp_path), components, cache))


def _run(*texts: str, per_channel: bool = True, error: str | None = None) -> Transcription:
    """Return a transcription of the given texts, one transcript each."""
    transcripts = tuple(Transcript(text=text) for text in texts)
    return Transcription(transcripts, 1.0, None, None, error=error, per_channel=per_channel)


def test_one_row_per_channel_against_that_channels_speech(tmp_path: Path) -> None:
    """Each channel is measured on its own speech; a channel without text is empty."""
    left, right = _rows(tmp_path, _run("hello there world"))

    assert (left.channel, right.channel) == (0, 1)
    assert list(left.values) == [spec.name for spec in SPECS]
    assert left.values["words"] == 3
    assert left.values["words_per_speech_s"] == pytest.approx(6.0)
    assert (right.values["empty"], right.values["words"]) == (True, 0)
    assert right.values["words_per_speech_s"] is None


def test_text_without_speech_under_it_has_no_rate(tmp_path: Path) -> None:
    """Words on a channel the VAD calls silent have no rate; they are not divided by zero."""
    _, right = _rows(tmp_path, _run("", "thank you"))
    assert (right.values["words"], right.values["words_per_speech_s"]) == (2, None)


def test_a_mixed_transcript_gives_one_row_against_all_speech(tmp_path: Path) -> None:
    """An output that does not say which channel spoke is one row, channel None."""
    (row,) = _rows(tmp_path, _run("one two", per_channel=False))
    assert row.channel is None
    assert row.values["words_per_speech_s"] == pytest.approx(4.0)


def test_a_failure_is_a_row_not_a_gap(tmp_path: Path) -> None:
    """A failed model gives a row per channel, `failed` set and nothing else measured."""
    rows = _rows(tmp_path, _run(error="RuntimeError: out of memory"))
    assert [row.channel for row in rows] == [0, 1]
    for row in rows:
        assert row.values["failed"] is True
        assert all(value is None for name, value in row.values.items() if name != "failed")


def test_no_transcription_gives_no_rows(tmp_path: Path) -> None:
    """A record the source has nothing for has no `asr_output` features at all."""
    assert _rows(tmp_path, None) == []


def test_text_values_of_empty_text() -> None:
    """Empty text is empty, zero words, and has no repetition or compression to measure."""
    assert text_values("", "en", [(0.0, 1.0)], 3) == {
        "failed": False,
        "empty": True,
        "words": 0,
        "words_per_speech_s": 0.0,
        "repetition_ratio": None,
        "compression_ratio": None,
    }


def test_words_are_characters_in_chinese() -> None:
    """Chinese and Japanese text is counted in characters, the way WER counts it."""
    assert text_values("你好世界", "zh", [], 3)["words"] == 4


def test_repetition_ratio_flags_a_loop_and_not_a_sentence() -> None:
    """A phrase said over and over scores high; ordinary text and short text score 0."""
    loop = "thank you so " * 10
    assert repetition_ratio(loop.split(), 3) == pytest.approx(1 - 3 / 28)
    assert repetition_ratio(["the", "cat", "sat", "on", "the", "mat"], 3) == 0.0
    assert repetition_ratio(["hi", "hi"], 3) == 0.0


def test_compression_ratio_is_high_for_repetitive_text() -> None:
    """A loop compresses far better than a sentence, as Whisper's check expects."""
    looped = compression_ratio("thank you " * 30)
    sentence = compression_ratio("the quick brown fox jumps over the lazy dog")
    assert looped > 2.4 > sentence


def _timed(*spans: Span) -> Transcript:
    """Return a transcript with one word `w` per span, in one segment."""
    words = [Word(text="w", start=start, end=end) for start, end in spans]
    segment = TextSegment(start=0, end=9, text="", words=words)
    return Transcript(text="w " * len(words), segments=[segment])


def test_text_in_silence_counts_words_whose_middle_is_outside_speech() -> None:
    """Words are judged by their middle: on the edge of speech counts as speech."""
    transcript = _timed((0.1, 0.3), (0.9, 1.1), (1.4, 1.6), (3.0, 3.2))

    # Speech is 0-0.5 and 1.0-1.5: the second word's middle (1.0) is in, the last two are out.
    assert text_in_silence_ratio(transcript, [(0.0, 0.5), (1.0, 1.5)]) == pytest.approx(0.5)


def test_text_over_no_speech_is_all_in_silence() -> None:
    """With no speech at all, every timestamped word is in silence."""
    assert text_in_silence_ratio(_timed((0.0, 0.2), (0.5, 0.7)), []) == 1.0


@pytest.mark.parametrize(
    "transcript",
    [
        Transcript(text="hello"),
        Transcript(text="hello", segments=[TextSegment(start=0, end=1, text="hello")]),
        Transcript(text=""),
    ],
    ids=["no segments", "segments without words", "empty"],
)
def test_text_in_silence_is_unknown_without_word_timestamps(transcript: Transcript) -> None:
    """No timestamps is None, not zero: it says nothing about silence."""
    assert text_in_silence_ratio(transcript, [(0.0, 1.0)]) is None


def test_the_pack_gives_text_in_silence_per_channel(tmp_path: Path) -> None:
    """Channel 0 has speech to 0.5 s; the same words on silent channel 1 are all in silence."""
    transcript = _timed((0.1, 0.3), (0.6, 0.8))
    left, right = _rows(
        tmp_path, Transcription((transcript, transcript), 1.0, None, None, per_channel=True)
    )

    assert left.values["text_in_silence_ratio"] == pytest.approx(0.5)
    assert right.values["text_in_silence_ratio"] == 1.0
    assert _rows(tmp_path, _run("hello"))[0].values["text_in_silence_ratio"] is None
