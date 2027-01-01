"""Tests for stored pipeline runs: hits, misses, repricing, failures and the key."""

import itertools
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from paribus.components.asr import ASRS, AsrConfig, register_asr
from paribus.components.asr.pipeline import Pipeline, build_pipeline
from paribus.components.asr.stored import StoredPipeline, transcription_key
from paribus.engine.audio import AudioData
from paribus.engine.types import SampleRecord, Transcript
from paribus.store.feature_cache import FeatureCache

_RATE = 8000

# A fresh number per model, like the sidecar's new log file per run.
_RUNS = itertools.count()


class _Config(AsrConfig):
    """Settings of the counting model.

    Attributes:
        device: Reported in `runtime()`, so a change of it must miss.
    """

    device: str = "cpu"


class _CountingAsr:
    """A model that counts its calls and can be made to fail."""

    def __init__(self, config: _Config) -> None:
        """Start with no calls, not failing, with a new log path."""
        self.config = config
        self.calls = 0
        self.fail = False
        self.log = f"/tmp/run-{next(_RUNS)}.log"

    @property
    def languages(self) -> Sequence[str]:
        """Return the languages from the config."""
        return self.config.languages

    @property
    def forces_language(self) -> bool:
        """Return True: it can be told the language."""
        return True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Return one transcript per channel naming the language, or fail if told to."""
        self.calls += 1
        if self.fail:
            raise RuntimeError("out of memory")
        return [Transcript(text=f"said in {language}") for _ in range(audio.samples.shape[0])]

    def runtime(self) -> dict[str, str]:
        """Return the device and a log path that changes with every model."""
        return {"framework": "counting", "device": self.config.device, "log": self.log}

    def settings(self) -> dict[str, Any]:
        """Return the config."""
        return self.config.model_dump()

    def close(self) -> None:
        """Nothing to free."""


@pytest.fixture(autouse=True)
def counting_type() -> Iterator[None]:
    """Register the counting ASR type for one test only."""
    with ASRS.restored():
        register_asr("counting", _Config, _CountingAsr)
        yield


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[FeatureCache]:
    """An empty feature cache in the test's folder."""
    with FeatureCache(tmp_path / "features.sqlite") as opened:
        yield opened


def _record(folder: Path, language: str | None = None) -> SampleRecord:
    """A record on two seconds of silent mono 16-bit wav at 8 kHz."""
    path = folder / "a.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes(np.zeros(2 * _RATE, dtype="<i2").tobytes())
    return SampleRecord(id="a", audio=path, language=language)


def _pipeline(price: float = 1.0, **asr: Any) -> Pipeline:
    """A pipeline on the counting model at `price` per audio second."""
    return build_pipeline(
        {
            "name": "counted",
            "asr": {"type": "counting", "languages": ["en", "es"], **asr},
            "cost": {"type": "per-audio", "price": price, "unit_s": 1},
        }
    )


def _calls(pipeline: Pipeline) -> int:
    """How many times the pipeline's counting model ran."""
    assert isinstance(pipeline.asr, _CountingAsr)
    return pipeline.asr.calls


def test_second_read_is_a_hit(tmp_path: Path, cache: FeatureCache) -> None:
    """The model runs once; the second read is marked cached with the same text and times."""
    pipeline = _pipeline()
    stored = StoredPipeline(pipeline, cache)
    record = _record(tmp_path)

    first = stored.transcription(record)
    second = stored.transcription(record)

    assert _calls(pipeline) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.transcripts == first.transcripts
    assert second.wall_ms == first.wall_ms
    assert second.usage == first.usage


def test_new_price_needs_no_new_run(tmp_path: Path, cache: FeatureCache) -> None:
    """A new tariff reprices a stored run instead of transcribing again."""
    record = _record(tmp_path)
    StoredPipeline(_pipeline(price=1.0), cache).transcription(record)
    dearer = _pipeline(price=3.0)

    again = StoredPipeline(dearer, cache).transcription(record)

    assert _calls(dearer) == 0
    assert again.cost == pytest.approx(6.0)


def test_unstable_log_path_does_not_miss(tmp_path: Path, cache: FeatureCache) -> None:
    """Two loads of the same model differ only by log path, and share the stored run."""
    record = _record(tmp_path)
    StoredPipeline(_pipeline(), cache).transcription(record)
    reloaded = _pipeline()

    StoredPipeline(reloaded, cache).transcription(record)

    assert _calls(reloaded) == 0


def test_runtime_change_misses(tmp_path: Path, cache: FeatureCache) -> None:
    """Another device is another model run: it misses."""
    record = _record(tmp_path)
    StoredPipeline(_pipeline(), cache).transcription(record)
    on_gpu = _pipeline(device="cuda")

    StoredPipeline(on_gpu, cache).transcription(record)

    assert _calls(on_gpu) == 1


def test_name_does_not_change_the_key(tmp_path: Path) -> None:
    """Renaming the ASR config only relabels it: the key is the same."""
    record = _record(tmp_path)
    plain, named = _pipeline(), _pipeline(name="turbo")
    assert isinstance(named.asr, _CountingAsr)
    named.asr.log = plain.runtime()["log"]

    assert transcription_key(plain, record, None) == transcription_key(named, record, None)


def test_failed_run_is_not_stored(tmp_path: Path, cache: FeatureCache) -> None:
    """A failure is returned, not kept: the next read runs the model again."""
    pipeline = _pipeline()
    assert isinstance(pipeline.asr, _CountingAsr)
    stored = StoredPipeline(pipeline, cache)
    record = _record(tmp_path)

    pipeline.asr.fail = True
    assert stored.transcription(record).failed
    pipeline.asr.fail = False
    retried = stored.transcription(record)

    assert _calls(pipeline) == 2
    assert not retried.failed and not retried.cached


def test_language_from_record(tmp_path: Path, cache: FeatureCache) -> None:
    """`record` tells the model the record's language, and the language is in the key."""
    pipeline = _pipeline()
    record = _record(tmp_path, language="es")

    told = StoredPipeline(pipeline, cache, language_from="record").transcription(record)
    auto = StoredPipeline(pipeline, cache).transcription(record)

    assert told.transcripts[0].text == "said in es"
    assert auto.transcripts[0].text == "said in None"
    assert _calls(pipeline) == 2


def test_one_asr_node_keys_as_the_short_form(tmp_path: Path) -> None:
    """`nodes: [asr]` and `asr:` are one pipeline, so they share stored runs."""
    asr = {"type": "counting", "languages": ["en"]}
    short = build_pipeline({"name": "p", "asr": asr})
    long = build_pipeline({"name": "p", "nodes": [{"type": "asr", "asr": asr}]})
    record = _record(tmp_path)

    assert transcription_key(short, record, None) == transcription_key(long, record, None)
