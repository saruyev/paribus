"""Tests for paribus.engine.features.asr_model_pack: the model's signals as features."""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest
from pydantic import ValidationError

from paribus.components import tagger as tagger_module
from paribus.components import vad as vad_module
from paribus.components.asr.pipeline import Transcription
from paribus.components.tagger import TaggerConfig, register_tagger
from paribus.components.vad import VadConfig, register_vad
from paribus.engine.features import Components, FeatureRow, RecordContext, build_pack
from paribus.engine.features.asr_model_pack import (
    AsrModelConfig,
    feature_name,
    observations,
    parse_key,
    statistic,
)
from paribus.engine.types import SampleRecord, TextSegment, Transcript, Word
from paribus.store.feature_cache import FeatureCache

_RATE = 16000


class _UnusedVadConfig(VadConfig):
    """Settings of a VAD the pack must never build."""

    type: Literal["unused"] = "unused"


class _UnusedTaggerConfig(TaggerConfig):
    """Settings of a tagger the pack must never build."""

    type: Literal["unused"] = "unused"


def _no_vad(config: _UnusedVadConfig) -> vad_module.Vad:
    """Fail the test: `asr_model` needs no VAD."""
    raise AssertionError("asr_model built the VAD")


def _no_tagger(config: _UnusedTaggerConfig) -> tagger_module.Tagger:
    """Fail the test: `asr_model` needs no tagger."""
    raise AssertionError("asr_model built the tagger")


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
    """Register the VAD and tagger that must stay unbuilt."""
    with vad_module.VADS.restored(), tagger_module.TAGGERS.restored():
        register_vad("unused", _UnusedVadConfig, _no_vad)
        register_tagger("unused", _UnusedTaggerConfig, _no_tagger)
        yield


def _stereo_wav(tmp_path: Path) -> Path:
    """Write one second of stereo silence as 16-bit WAV and return its path."""
    samples = np.zeros((2, _RATE), dtype=np.float32)
    path = tmp_path / "r.wav"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=_RATE, layout="stereo")
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = _RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return path


def _rows(tmp_path: Path, transcription: Transcription, **config: object) -> list[FeatureRow]:
    """Compute the pack, with `config` over its defaults, on a stereo record."""
    components = Components({"type": "unused"}, {"type": "unused"}, _Fixed(transcription))
    pack = build_pack({"type": "asr_model", **config})
    record = SampleRecord(id="r", audio=_stereo_wav(tmp_path))
    with FeatureCache(tmp_path / "cache.sqlite") as cache:
        return pack.compute(RecordContext(record, components, cache))


def _segment(start: float, end: float, **signals: float) -> TextSegment:
    """Return a segment over `[start, end]` with the given signals."""
    return TextSegment(start=start, end=end, text="x", signals=signals)


def _run(*transcripts: Transcript, per_channel: bool = True) -> Transcription:
    """Return a successful transcription of the given transcripts."""
    return Transcription(tuple(transcripts), 1.0, None, None, per_channel=per_channel)


def test_segment_signals_become_mean_min_and_max_per_channel(tmp_path: Path) -> None:
    """The mean is weighted by segment length; a channel without a transcript is None."""
    transcript = Transcript(
        text="x x",
        segments=[_segment(0.0, 3.0, no_speech_prob=0.2), _segment(3.0, 4.0, no_speech_prob=0.6)],
    )
    left, right = _rows(tmp_path, _run(transcript), signals=["segment:no_speech_prob"])

    assert (left.channel, right.channel) == (0, 1)
    assert left.values["segment_no_speech_prob_mean"] == pytest.approx(0.3)
    assert left.values["segment_no_speech_prob_min"] == pytest.approx(0.2)
    assert left.values["segment_no_speech_prob_max"] == pytest.approx(0.6)
    assert set(right.values.values()) == {None}


def test_a_transcription_without_channels_gives_one_mixed_row(tmp_path: Path) -> None:
    """An output that does not say which channel spoke is one row about all channels."""
    transcript = Transcript(text="x", signals={"language_probability": 0.9})
    (row,) = _rows(
        tmp_path,
        _run(transcript, per_channel=False),
        signals=["transcript:language_probability"],
        stats=["mean"],
    )

    assert row.channel is None
    assert row.values == {"transcript_language_probability_mean": pytest.approx(0.9)}


def test_a_failed_transcription_has_no_values(tmp_path: Path) -> None:
    """A model that failed gave no signals: every value is None, the rows are still there."""
    failed = Transcription((), 1.0, None, None, error="RuntimeError: boom")
    rows = _rows(tmp_path, failed)

    assert len(rows) == 2
    assert all(value is None for row in rows for value in row.values.values())


def test_specs_follow_the_config_order(tmp_path: Path) -> None:
    """One float feature per signal and statistic, signals outer, stats inner."""
    pack = build_pack(
        {
            "type": "asr_model",
            "signals": ["word:probability", "segment:avg_logprob"],
            "stats": ["max", "mean"],
        }
    )

    assert [spec.name for spec in pack.specs] == [
        "word_probability_max",
        "word_probability_mean",
        "segment_avg_logprob_max",
        "segment_avg_logprob_mean",
    ]
    assert {spec.kind for spec in pack.specs} == {"float"}


def test_word_signals_are_read_from_every_segments_words() -> None:
    """Word-level values come with each word's length; other words and segments are skipped."""
    words = [
        Word(text="a", start=0.0, end=0.5, signals={"probability": 0.9}),
        Word(text="b", start=0.5, end=0.6),
    ]
    transcript = Transcript(
        text="a b c",
        segments=[
            TextSegment(start=0.0, end=0.6, text="a b", words=words, signals={"probability": 0.1}),
            TextSegment(
                start=1.0,
                end=2.0,
                text="c",
                words=[Word(text="c", start=1.0, end=2.0, signals={"probability": 0.3})],
            ),
        ],
    )

    assert list(observations(transcript, ("word", "probability"))) == [(0.9, 0.5), (0.3, 1.0)]


def test_non_finite_values_are_left_out() -> None:
    """A -inf log-probability is no value to average."""
    transcript = Transcript(
        text="x x",
        segments=[
            _segment(0.0, 1.0, avg_logprob=float("-inf")),
            _segment(1.0, 2.0, avg_logprob=-0.5),
        ],
    )

    assert list(observations(transcript, ("segment", "avg_logprob"))) == [(-0.5, 1.0)]


def test_statistic_falls_back_to_a_plain_mean_without_duration() -> None:
    """Zero-length values all count the same; nothing observed is None."""
    assert statistic([(1.0, 0.0), (3.0, 0.0)], "mean") == pytest.approx(2.0)
    assert statistic([], "max") is None


def test_parse_key_reads_level_and_name() -> None:
    """`level:name` becomes the key a declaration is found by."""
    assert parse_key("segment:no_speech_prob") == ("segment", "no_speech_prob")
    assert feature_name(("word", "probability"), "min") == "word_probability_min"


@pytest.mark.parametrize("entry", ["no_speech_prob", "frame:x", "segment:Avg-Logprob", "segment:"])
def test_parse_key_refuses_what_cannot_be_a_feature(entry: str) -> None:
    """A missing level, an unknown level or a name unfit for a feature name fails early."""
    with pytest.raises(ValueError, match=r"segment:<name>|must match"):
        parse_key(entry)


def test_config_refuses_repeats() -> None:
    """A signal or a statistic listed twice would make two features of one name."""
    with pytest.raises(ValidationError, match="signal is listed twice"):
        AsrModelConfig(signals=["segment:a", "segment:a"])
    with pytest.raises(ValidationError, match="statistic is listed twice"):
        AsrModelConfig(stats=["max", "max"])
