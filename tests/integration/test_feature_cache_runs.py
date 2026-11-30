"""The feature cache end to end: real audio files, a component, two runs.

The done criterion of the cache: a re-run hits it; a changed setting, a changed
component version or changed audio misses it.
"""

import wave
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel, TypeAdapter

from paribus.engine.audio import load_audio
from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import CacheKey, FeatureCache, Fingerprint, cached

_RATE = 16000
_SPANS = TypeAdapter(list[list[tuple[float, float]]])


class _EnergyConfig(BaseModel):
    """Settings of the stand-in VAD."""

    type: str = "energy"
    name: str | None = None
    threshold: float = 0.1


class _EnergyVad:
    """A stand-in VAD: a channel is speech end to end when its peak tops the threshold.

    It counts its calls, so a test can tell a cache hit (no call) from a miss.
    """

    def __init__(self, config: _EnergyConfig) -> None:
        """Keep the settings and start counting at zero."""
        self.config = config
        self.calls = 0

    def speech(self, record: SampleRecord) -> list[list[tuple[float, float]]]:
        """Decode the record and answer per channel, as a real VAD would."""
        self.calls += 1
        audio = load_audio(record)
        return [
            [(0.0, audio.duration)] if np.abs(channel).max() > self.config.threshold else []
            for channel in audio.samples
        ]


def _wav(path: Path, amplitudes: tuple[float, ...]) -> Path:
    """Write a one-second 16-bit wav, one 440 Hz tone per channel at the given amplitude."""
    t = np.arange(_RATE) / _RATE
    samples = np.stack([a * np.sin(2 * np.pi * 440 * t) for a in amplitudes])
    with wave.open(str(path), "wb") as out:
        out.setnchannels(len(amplitudes))
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes((samples.T * 32767).astype("<i2").tobytes())
    return path


def _run(cache_file: Path, vad: _EnergyVad, record: SampleRecord, version: str = "1") -> object:
    """One investigation run: open the cache, answer through it, close it."""
    fingerprint = Fingerprint.of("vad", vad.config, {"feature": version})
    with FeatureCache(cache_file) as cache:
        key = CacheKey.for_record(record, fingerprint)
        return cached(cache, key, _SPANS, lambda: vad.speech(record))


@pytest.fixture
def record(tmp_path: Path) -> SampleRecord:
    """A stereo call: a loud left side and a quiet right side."""
    return SampleRecord(id="call", audio=_wav(tmp_path / "call.wav", (0.5, 0.05)))


def test_a_rerun_hits_the_cache(tmp_path: Path, record: SampleRecord) -> None:
    """The second run, in a new cache connection, does not call the VAD."""
    vad = _EnergyVad(_EnergyConfig())
    first = _run(tmp_path / "features.sqlite", vad, record)
    second = _run(tmp_path / "features.sqlite", vad, record)

    assert first == second == [[(0.0, 1.0)], []]
    assert vad.calls == 1


def test_a_renamed_config_still_hits(tmp_path: Path, record: SampleRecord) -> None:
    """A new report label is not a new answer."""
    _run(tmp_path / "features.sqlite", _EnergyVad(_EnergyConfig()), record)
    renamed = _EnergyVad(_EnergyConfig(name="energy-default"))
    _run(tmp_path / "features.sqlite", renamed, record)

    assert renamed.calls == 0


def test_a_changed_setting_misses(tmp_path: Path, record: SampleRecord) -> None:
    """Another threshold recomputes, and gives its own answer."""
    _run(tmp_path / "features.sqlite", _EnergyVad(_EnergyConfig()), record)
    strict = _EnergyVad(_EnergyConfig(threshold=0.01))

    assert _run(tmp_path / "features.sqlite", strict, record) == [[(0.0, 1.0)], [(0.0, 1.0)]]
    assert strict.calls == 1


def test_a_changed_version_misses(tmp_path: Path, record: SampleRecord) -> None:
    """A bumped component version recomputes."""
    vad = _EnergyVad(_EnergyConfig())
    _run(tmp_path / "features.sqlite", vad, record, version="1")
    _run(tmp_path / "features.sqlite", vad, record, version="2")

    assert vad.calls == 2


def test_changed_audio_misses(tmp_path: Path, record: SampleRecord) -> None:
    """The same path with other content is other audio."""
    vad = _EnergyVad(_EnergyConfig())
    _run(tmp_path / "features.sqlite", vad, record)
    _wav(record.audio, (0.05, 0.5))

    assert _run(tmp_path / "features.sqlite", vad, record) == [[], [(0.0, 1.0)]]
    assert vad.calls == 2


def test_a_failure_is_not_cached(tmp_path: Path, record: SampleRecord) -> None:
    """A component that crashed is asked again on the next run."""

    def crash() -> list[list[tuple[float, float]]]:
        """Fail the way a model out of memory would."""
        raise MemoryError

    fingerprint = Fingerprint.of("vad", _EnergyConfig(), {"feature": "1"})
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        key = CacheKey.for_record(record, fingerprint)
        with pytest.raises(MemoryError):
            cached(cache, key, _SPANS, crash)
        assert cache.get(key, _SPANS) is None
