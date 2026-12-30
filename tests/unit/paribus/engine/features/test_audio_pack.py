"""Tests for paribus.engine.features.audio_pack: one row per channel, nothing mixed."""

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import av
import numpy as np
import pytest

from paribus.components import tagger as tagger_module
from paribus.components import vad as vad_module
from paribus.components.tagger import TaggerConfig, Tags, WindowScores, register_tagger
from paribus.components.vad import Span, VadConfig, register_vad
from paribus.engine.audio import AudioData
from paribus.engine.features import Components, RecordContext, build_pack
from paribus.engine.features.audio_pack import SPECS, longest_gap, speech_values
from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import FeatureCache

_RATE = 16000


class _SidesVadConfig(VadConfig):
    """Settings of a fake VAD: speech on the first channel only."""

    type: Literal["sides"] = "sides"


class _SidesVad:
    """A fake VAD: 0.2-0.5 s and 0.7-1.05 s on channel 0, nothing on the others."""

    def __init__(self, config: _SidesVadConfig) -> None:
        """Nothing to load."""

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return two spans (the second past the end, as padding does) on channel 0."""
        return [[(0.2, 0.5), (0.7, 1.05)] if i == 0 else [] for i in range(len(audio.samples))]


class _SidesTaggerConfig(TaggerConfig):
    """Settings of a fake tagger."""

    type: Literal["sides"] = "sides"


class _SidesTagger:
    """A fake tagger: music on channel 0, noise on channel 1."""

    def __init__(self, config: _SidesTaggerConfig) -> None:
        """Nothing to load."""

    @property
    def labels(self) -> Sequence[str]:
        """Return the two classes."""
        return ["Music", "Static"]

    def tags(self, audio: AudioData) -> list[Tags]:
        """Return music on the first channel, noise on the second."""
        return [{"music": 0.9, "noise": 0.1}, {"music": 0.05, "noise": 0.6}]

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Not used by the pack."""
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _fakes() -> Iterator[None]:
    """Register the fake VAD and tagger for one test."""
    with vad_module.VADS.restored(), tagger_module.TAGGERS.restored():
        register_vad("sides", _SidesVadConfig, _SidesVad)
        register_tagger("sides", _SidesTaggerConfig, _SidesTagger)
        yield


def _write_stereo(path: Path) -> Path:
    """Write one second of 16-bit WAV: a 997 Hz tone at 0.1 on the left, silence on the right."""
    t = np.arange(_RATE) / _RATE
    tone = (0.1 * np.sin(2 * np.pi * 997 * t)).astype(np.float32)
    samples = np.stack([tone, np.zeros_like(tone)])
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=_RATE, layout="stereo")
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = _RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return path


def test_every_channel_gets_its_own_row(tmp_path: Path) -> None:
    """Levels, speech and tags are per channel; what the file is repeats on each row."""
    record = SampleRecord(id="r", audio=_write_stereo(tmp_path / "r.wav"))
    pack = build_pack({"type": "audio"})
    with FeatureCache(tmp_path / "cache.sqlite") as cache:
        context = RecordContext(record, Components({"type": "sides"}, {"type": "sides"}), cache)
        left, right = pack.compute(context)

    assert (left.record_id, left.channel, right.channel) == ("r", 0, 1)
    assert list(left.values) == [spec.name for spec in SPECS]
    for row in (left, right):
        assert row.values["duration_s"] == pytest.approx(1.0)
        assert (row.values["sample_rate"], row.values["channels"]) == (_RATE, 2)
        assert row.values["codec"] == "pcm_s16le"
    assert left.values["peak_dbfs"] == pytest.approx(-20.0, abs=0.01)
    assert left.values["speech_ratio"] == pytest.approx(0.6)
    # Only 0.4 s of pause on the left (under the 0.5 s the estimate needs), no speech on the right.
    assert (left.values["snr_db"], right.values["snr_db"]) == (None, None)
    assert (left.values["music_prob"], left.values["noise_prob"]) == (0.9, 0.1)
    assert (right.values["peak_dbfs"], right.values["loudness_lufs"]) == (None, None)
    assert (right.values["speech_ratio"], right.values["speech_segments"]) == (0.0, 0)
    assert right.values["longest_gap_s"] == pytest.approx(1.0)
    assert (right.values["music_prob"], right.values["noise_prob"]) == (0.05, 0.6)


def test_speech_values_clip_spans_to_the_audio() -> None:
    """A padded span past either end is cut at the audio's edges before measuring."""
    values = speech_values([(-0.05, 0.5), (0.8, 1.2)], 1.0)
    assert values["speech_ratio"] == pytest.approx(0.7)
    assert values["speech_segments"] == 2
    assert values["longest_gap_s"] == pytest.approx(0.3)


def test_empty_audio_has_no_speech_ratio() -> None:
    """Zero seconds of audio has no share of anything: None, not 0."""
    assert speech_values([], 0.0) == {
        "speech_ratio": None,
        "speech_segments": 0,
        "longest_gap_s": 0.0,
    }


def test_longest_gap_counts_leading_and_trailing_silence() -> None:
    """Silence before the first span and after the last is a gap like any other."""
    assert longest_gap([(2.0, 3.0), (3.5, 9.0)], 10.0) == 2.0
    assert longest_gap([(0.0, 1.0)], 10.0) == 9.0
    assert longest_gap([], 4.0) == 4.0
