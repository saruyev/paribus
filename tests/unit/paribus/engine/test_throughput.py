"""Tests for paribus.engine.throughput: levels, saturation, failures and the sizing input."""

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from paribus.components.asr.pipeline import Transcription
from paribus.engine.throughput import (
    LoadConfig,
    Throughput,
    measure_throughput,
    service_model,
)
from paribus.engine.types import SampleRecord, Transcript

_SECONDS = 0.02


class _Gpu:
    """A GPU with room for `capacity` requests at once; the rest wait their turn."""

    def __init__(self, capacity: int) -> None:
        """Start with every slot free and nothing built."""
        self.slots = threading.Semaphore(capacity)
        self.built = 0
        self.closed = 0


class _FakePipeline:
    """A pipeline whose every request holds a GPU slot for a fixed time and is 1 s of audio."""

    name = "fake"

    def __init__(self, gpu: _Gpu, fail: frozenset[str] = frozenset()) -> None:
        """Keep the GPU and the record ids the model fails on."""
        self.gpu = gpu
        self.fail = fail

    def check_language(self, language: str | None) -> None:
        """Accept any language."""

    def transcribe(self, record: SampleRecord, language: str | None = None) -> Transcription:
        """Hold a slot for a while; fail for the ids in `fail`; raise for a broken file."""
        if record.id == "broken":
            raise ValueError("does not decode")
        with self.gpu.slots:
            time.sleep(_SECONDS)
        failed = record.id in self.fail
        return Transcription(
            transcripts=() if failed else (Transcript(text="x"),),
            wall_ms=_SECONDS * 1000,
            engine_ms=None,
            cost=None,
            error="RuntimeError: x" if failed else None,
            audio_s=1.0,
        )

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "fake"}

    def describe(self) -> list[dict[str, Any]]:
        """Return one node."""
        return [{"type": "asr"}]

    def close(self) -> None:
        """Count the close."""
        self.gpu.closed += 1


def _records(count: int, *ids: str) -> list[SampleRecord]:
    """`count` records named r0, r1, ... and then the extra `ids`."""
    names = [f"r{i}" for i in range(count)] + list(ids)
    return [SampleRecord(id=name, audio=Path(f"{name}.wav")) for name in names]


def _builder(gpu: _Gpu, fail: frozenset[str] = frozenset()) -> Any:
    """A `build` that makes pipelines on `gpu`."""

    def build() -> _FakePipeline:
        """Make one pipeline, counting it."""
        gpu.built += 1
        return _FakePipeline(gpu, fail)

    return build


def test_throughput_grows_until_the_gpu_is_full_and_stops_there() -> None:
    """A GPU with room for two: 2 clients beat 1, 4 add nothing, so it saturates at 2."""
    gpu = _Gpu(capacity=2)
    config = LoadConfig(workers=[1, 2, 4, 8], gain_floor=0.3)

    result = measure_throughput(_builder(gpu), _records(16), config)

    assert [level.workers for level in result.levels] == [1, 2, 4]
    assert result.levels[1].throughput_x > result.levels[0].throughput_x * 1.4
    assert result.saturated_at == 2
    assert result.best.workers in (2, 4)
    assert gpu.built == 7
    assert gpu.closed == 7


def test_a_gpu_that_never_fills_is_not_called_saturated() -> None:
    """With room for everyone, the last level is still growing: a lower bound, not a limit."""
    result = measure_throughput(
        _builder(_Gpu(capacity=8)), _records(16), LoadConfig(workers=[1, 2], gain_floor=0.3)
    )

    assert result.saturated_at is None
    assert [level.workers for level in result.levels] == [1, 2]


def test_failed_requests_count_but_their_audio_does_not() -> None:
    """A model that fails on 4 of 8 records finishes half the audio."""
    records = _records(8)
    fail = frozenset(r.id for r in records[:4])

    level = measure_throughput(_builder(_Gpu(8), fail), records, LoadConfig(workers=[1])).levels[0]

    assert (level.requests, level.failed) == (8, 4)
    assert level.audio_s == pytest.approx(4.0)


def test_a_level_that_cannot_be_built_ends_the_run_and_says_why() -> None:
    """Out of memory at 4 copies: the levels before it stand, and the reason is kept."""
    gpu = _Gpu(8)

    def build() -> _FakePipeline:
        """Fail from the seventh pipeline on, as a full GPU does."""
        if gpu.built >= 3:
            raise MemoryError("CUDA out of memory")
        gpu.built += 1
        return _FakePipeline(gpu)

    result = measure_throughput(build, _records(8), LoadConfig(workers=[1, 2, 4], gain_floor=0))

    assert [level.workers for level in result.levels] == [1, 2]
    assert result.stopped == "could not build 4 pipelines: MemoryError: CUDA out of memory"
    assert result.saturated_at is None


def test_a_record_that_does_not_decode_is_raised_not_counted() -> None:
    """The data's fault stops the run, as it does for a single pipeline."""
    with pytest.raises(ValueError, match="does not decode"):
        measure_throughput(
            _builder(_Gpu(8)), _records(4, "broken"), LoadConfig(workers=[2], repeats=1)
        )


def test_no_records_is_an_error() -> None:
    """There is nothing to send."""
    with pytest.raises(ValueError, match="no records"):
        measure_throughput(_builder(_Gpu(1)), [])


def test_workers_must_increase() -> None:
    """Levels in the wrong order, repeated or below one are refused."""
    for bad in ([], [2, 1], [1, 1], [0, 1]):
        with pytest.raises(ValidationError):
            LoadConfig(workers=bad)


def test_the_best_level_is_the_sizing_input() -> None:
    """`service_model` takes the highest throughput, with the mode and headroom asked for."""
    result = measure_throughput(
        _builder(_Gpu(8)), _records(8), LoadConfig(workers=[1, 2], gain_floor=0.3)
    )

    model = service_model(result, mode="offline", utilisation=0.5)

    assert model.throughput_x == pytest.approx(result.best.throughput_x)
    assert (model.mode, model.utilisation) == ("offline", 0.5)


def test_no_throughput_cannot_size_anything() -> None:
    """If every request failed, there is no number to hand to the sizing."""
    records = _records(4)
    fail = frozenset(r.id for r in records)
    result = measure_throughput(_builder(_Gpu(8), fail), records, LoadConfig(workers=[1]))

    with pytest.raises(ValueError, match="no throughput"):
        service_model(result)
    assert isinstance(result, Throughput)
