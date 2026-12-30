"""Tests for paribus.engine.features.context: each answer fetched once, models built late."""

from collections.abc import Callable, Iterator, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import ClassVar, Literal

import pytest

from paribus.components import tagger as tagger_module
from paribus.components import vad as vad_module
from paribus.components.asr.pipeline import Transcription
from paribus.components.tagger import TaggerConfig, Tags, WindowScores, register_tagger
from paribus.components.vad import Span, VadConfig, register_vad
from paribus.engine.audio import AudioData
from paribus.engine.features import Components, RecordContext
from paribus.engine.types import SampleRecord, Transcript
from paribus.store.feature_cache import FeatureCache

# Writes a file at the path with one silent track per entry, of that many channels.
type TrackWriter = Callable[[Path, list[int]], Path]

# Fake components built in a test, in build order, so a test can see what was loaded.
_BUILT: list[str] = []
# Audio each fake component was run on, one entry per run.
_RUNS: list[str] = []


class _FakeVadConfig(VadConfig):
    """Settings of a fake VAD whose answer depends on one setting."""

    packages: ClassVar[tuple[str, ...]] = ("pydantic",)

    type: Literal["fake"] = "fake"
    end: float = 0.05


class _FakeVad:
    """A fake VAD: speech from 0 to `end` on every channel; records each run."""

    def __init__(self, config: _FakeVadConfig) -> None:
        """Keep the config and note that a VAD was built."""
        self.config = config
        _BUILT.append("vad")

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return one span per channel and note the run."""
        _RUNS.append("vad")
        return [[(0.0, self.config.end)] for _ in audio.samples]


class _FakeTaggerConfig(TaggerConfig):
    """Settings of a fake tagger."""

    type: Literal["fake"] = "fake"


class _FakeTagger:
    """A fake tagger: music 0.25 on every channel; records each run."""

    def __init__(self, config: _FakeTaggerConfig) -> None:
        """Note that a tagger was built."""
        _BUILT.append("tagger")

    @property
    def labels(self) -> Sequence[str]:
        """Return one class."""
        return ["Music"]

    def tags(self, audio: AudioData) -> list[Tags]:
        """Return the same score on every channel and note the run."""
        _RUNS.append("tagger")
        return [{"music": 0.25} for _ in audio.samples]

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Return the score as one window per channel."""
        return [{"music": [0.25]} for _ in audio.samples]


class _Source:
    """A transcript source that counts how often it is asked."""

    def __init__(self) -> None:
        """Start with no questions."""
        self.asked = 0

    @property
    def name(self) -> str:
        """Return a fixed name."""
        return "fake"

    def transcription(self, record: SampleRecord) -> Transcription | None:
        """Return one transcript of `hello`, counting the call."""
        self.asked += 1
        return Transcription((Transcript(text="hello"),), None, None, None)


@pytest.fixture(autouse=True)
def _fakes() -> Iterator[None]:
    """Register the fake VAD and tagger for one test, with empty build and run logs."""
    _BUILT.clear()
    _RUNS.clear()
    with vad_module.VADS.restored(), tagger_module.TAGGERS.restored():
        register_vad("fake", _FakeVadConfig, _FakeVad)
        register_tagger("fake", _FakeTaggerConfig, _FakeTagger)
        yield


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[FeatureCache]:
    """Open an empty feature cache in the test's folder."""
    with FeatureCache(tmp_path / "features.sqlite") as opened:
        yield opened


@pytest.fixture
def record(tmp_path: Path, write_tracks: TrackWriter) -> SampleRecord:
    """Write a stereo file of silence and return a record on it."""
    path = write_tracks(tmp_path / "a.mkv", [2])
    return SampleRecord(id="a", audio=path)


def _components(source: _Source | None = None, end: float = 0.05) -> Components:
    """Return components with the fake VAD (speech up to `end`) and the fake tagger."""
    return Components({"type": "fake", "end": end}, {"type": "fake"}, source)


def test_settings_are_checked_before_any_model_is_built() -> None:
    """A typo in a setting fails when the components are made, and nothing is loaded."""
    with pytest.raises(ValueError, match="unknown VAD type 'silerro'"):
        Components({"type": "silerro"}, {"type": "fake"})
    components = _components()
    assert _BUILT == []
    assert components.vad.config == _FakeVadConfig(end=0.05)


def test_the_fingerprint_needs_no_model_and_follows_settings_and_packages() -> None:
    """The fingerprint is known without building, and follows packages and settings.

    It holds the versions of the config's packages and changes with a setting.
    """
    first = _components().vad.fingerprint
    assert _BUILT == []
    assert first.kind == "vad"
    assert first.versions["pydantic"] == version("pydantic")
    assert first.digest != _components(end=0.07).vad.fingerprint.digest


def test_answers_are_fetched_once_per_record_and_shared(
    record: SampleRecord, cache: FeatureCache
) -> None:
    """Asking twice in one context runs each component once, per channel, on one decode."""
    context = RecordContext(record, _components(), cache)

    assert context.speech() == [[(0.0, 0.05)], [(0.0, 0.05)]]
    assert context.speech() == [[(0.0, 0.05)], [(0.0, 0.05)]]
    assert context.tags() == [{"music": 0.25}, {"music": 0.25}]
    assert context.tags() == [{"music": 0.25}, {"music": 0.25}]
    assert _RUNS == ["vad", "tagger"]
    assert context.audio() is context.audio()


def test_a_second_run_reads_the_cache_and_loads_no_model(
    record: SampleRecord, cache: FeatureCache
) -> None:
    """A new context on the same audio gets the stored answers; no model is built."""
    RecordContext(record, _components(), cache).speech()
    _BUILT.clear()
    _RUNS.clear()

    again = RecordContext(record, _components(), cache)

    assert again.speech() == [[(0.0, 0.05)], [(0.0, 0.05)]]
    assert _BUILT == []
    assert _RUNS == []


def test_changed_settings_miss_the_cache(record: SampleRecord, cache: FeatureCache) -> None:
    """Another VAD setting is another answer: it runs instead of reading the old one."""
    RecordContext(record, _components(), cache).speech()

    assert RecordContext(record, _components(end=0.07), cache).speech()[0] == [(0.0, 0.07)]
    assert _RUNS == ["vad", "vad"]


def test_the_transcription_is_asked_for_once(record: SampleRecord, cache: FeatureCache) -> None:
    """The source is asked once per context; without a source there is no transcription."""
    source = _Source()
    context = RecordContext(record, _components(source), cache)

    first = context.transcription()
    assert first is not None
    assert first.transcripts[0].text == "hello"
    assert context.transcription() is first
    assert source.asked == 1
    assert RecordContext(record, _components(), cache).transcription() is None


def test_levels_are_stored_and_read_back_without_decoding(
    record: SampleRecord, cache: FeatureCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second context reads duration, codec and levels from the cache, decoding nothing."""
    first = RecordContext(record, _components(), cache).levels()
    assert (first.codec, len(first.channels)) == ("pcm_s16le", 2)

    def no_decoding(record: SampleRecord) -> AudioData:
        """Fail the test if anything decodes the audio."""
        raise AssertionError("the audio was decoded")

    monkeypatch.setattr("paribus.engine.features.context.load_audio", no_decoding)
    assert RecordContext(record, _components(), cache).levels() == first


def test_snr_is_cached_per_vad_and_read_back_without_decoding(
    record: SampleRecord, cache: FeatureCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The estimate is stored; a second context decodes nothing, another VAD misses."""
    first = RecordContext(record, _components(), cache).snr()
    # A silent file has no speech power, so the estimate is None on each of two channels.
    assert first == [None, None]

    def no_decoding(record: SampleRecord) -> AudioData:
        """Fail the test if anything decodes the audio."""
        raise AssertionError("the audio was decoded")

    monkeypatch.setattr("paribus.engine.features.context.load_audio", no_decoding)
    assert RecordContext(record, _components(), cache).snr() == first
    with pytest.raises(AssertionError, match="decoded"):
        RecordContext(record, _components(end=0.07), cache).snr()
