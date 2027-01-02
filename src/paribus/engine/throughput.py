"""How much audio a pipeline finishes per second when it is kept busy (architecture 10.7).

`measure.py` times one request at a time, which is latency. The number a GPU budget needs
is different: the seconds of audio one GPU finishes per second of its time, `throughput_x`,
with enough requests in flight to keep it busy. It is measured here by running the same
records with 1, 2, 4... clients at once and watching the audio finished per second of wall
time. It grows while the GPU has room and stops growing when it is full; that level is the
saturated throughput, and the growth between levels says how far from it one client is.

Each client has its own pipeline from `build`, because an in-process model or a sidecar
serves one request at a time. So for those runtimes N clients are N copies of the model on
the GPU, which is not the batching one server does for many clients; `openai-http` is
the runtime where many clients share one model. The result names the workers and the
runtime, so it is read as what it is. When a level cannot be built (the GPU's memory is
full of copies) the run stops there and says why: the memory limit is a result too.
"""

import contextlib
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from paribus.engine.load.sizing import ServiceModel
from paribus.engine.measure import Measurable
from paribus.engine.types import SampleRecord


class Loadable(Measurable, Protocol):
    """A pipeline a client can hold: one that is measurable and can be freed."""

    def close(self) -> None:
        """Free the model."""
        ...


class LoadConfig(BaseModel):
    """How throughput is measured.

    Attributes:
        workers: The numbers of clients to try, in increasing order; each gets its own
            pipeline.
        repeats: How many times the records are sent at each level, so a level runs long
            enough to mean something.
        gain_floor: The level is saturated when going up a level adds less than this share
            of the throughput before it; the run stops there.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    workers: list[int] = Field(default=[1, 2, 4, 8], min_length=1)
    repeats: int = Field(default=1, ge=1)
    gain_floor: float = Field(default=0.05, ge=0, lt=1)

    @field_validator("workers")
    @classmethod
    def _increasing(cls, value: list[int]) -> list[int]:
        """Require positive numbers in strictly increasing order."""
        if any(n < 1 for n in value) or value != sorted(set(value)):
            raise ValueError(f"workers must be positive and strictly increasing, got {value}")
        return value


@dataclass(frozen=True)
class Level:
    """What one number of clients achieved.

    Attributes:
        workers: Clients at once, each with its own pipeline.
        requests: Requests made, failed ones included.
        failed: Requests where the model failed.
        audio_s: Audio of the successful requests, in seconds.
        wall_s: Real time the level took, from the moment every client was ready.
        throughput_x: `audio_s / wall_s`: audio seconds finished per second.
    """

    workers: int
    requests: int
    failed: int
    audio_s: float
    wall_s: float
    throughput_x: float


@dataclass(frozen=True)
class Throughput:
    """Throughput at each number of clients, and where it stopped growing.

    Attributes:
        pipeline: The pipeline's name.
        runtime: What the model ran on.
        levels: The levels measured, in order.
        saturated_at: The clients at which throughput stopped growing, or None when it
            was still growing at the last level, so the best level is a lower bound.
        stopped: Why the run ended before the last level asked for (a level that could
            not be built), or None.
    """

    pipeline: str
    runtime: dict[str, str]
    levels: tuple[Level, ...]
    saturated_at: int | None
    stopped: str | None = None

    @property
    def best(self) -> Level:
        """Return the level with the highest throughput."""
        return max(self.levels, key=lambda level: level.throughput_x)


def measure_throughput(
    build: Callable[[], Loadable], records: Sequence[SampleRecord], config: LoadConfig | None = None
) -> Throughput:
    """Send `records` to the pipeline with more and more clients at once.

    Args:
        build: Makes one pipeline; called once per client, so each has its own model.
        records: What to send; they are shared out among the clients of a level.
        config: The levels to try and when to stop.

    Raises:
        ValueError: If there are no records, or a record does not decode (the data's
            fault, as for `Pipeline.transcribe`).
    """
    config = config or LoadConfig()
    if not records:
        raise ValueError("nothing to measure: no records")
    levels: list[Level] = []
    saturated_at: int | None = None
    stopped: str | None = None
    name, runtime = "", {}
    for workers in config.workers:
        try:
            pipelines = [build() for _ in range(workers)]
        except Exception as failure:
            stopped = f"could not build {workers} pipelines: {type(failure).__name__}: {failure}"
            break
        try:
            name, runtime = pipelines[0].name, pipelines[0].runtime()
            level = _run_level(pipelines, records, config.repeats)
        finally:
            for pipeline in pipelines:
                pipeline.close()
        if levels and level.throughput_x < levels[-1].throughput_x * (1 + config.gain_floor):
            levels.append(level)
            saturated_at = levels[-2].workers
            break
        levels.append(level)
    if not levels:
        raise ValueError(stopped or "no level was measured")
    return Throughput(name, runtime, tuple(levels), saturated_at, stopped)


def service_model(
    result: Throughput,
    mode: Literal["realtime", "offline"] = "realtime",
    utilisation: float = 0.7,
) -> ServiceModel:
    """Return the sizing input from the best level: what one GPU delivers.

    Raises:
        ValueError: If no request succeeded, so there is no throughput to size with.
    """
    best = result.best
    if best.throughput_x <= 0:
        raise ValueError("no request succeeded at any level, there is no throughput")
    return ServiceModel(mode=mode, throughput_x=best.throughput_x, utilisation=utilisation)


def _run_level(
    pipelines: Sequence[Loadable], records: Sequence[SampleRecord], repeats: int
) -> Level:
    """Send the records to `pipelines` at once, one thread per pipeline, and time it.

    Every client first runs one record to warm up; the clock starts when all are ready.
    """
    queue = [record for _ in range(repeats) for record in records]
    lock = threading.Lock()
    ready = threading.Barrier(len(pipelines) + 1)
    results: list[tuple[float, bool]] = []
    errors: list[BaseException] = []

    def take() -> SampleRecord | None:
        """Hand out the next record to send, or None when none is left."""
        with lock:
            return queue.pop() if queue else None

    def client(pipeline: Loadable) -> None:
        """Warm up, wait for the others, then send records until none is left."""
        try:
            pipeline.transcribe(records[0])
        except BaseException as failure:
            errors.append(failure)
            ready.abort()
            return
        try:
            ready.wait()
        except threading.BrokenBarrierError:
            return
        while (record := take()) is not None:
            try:
                run = pipeline.transcribe(record)
            except BaseException as failure:
                errors.append(failure)
                return
            with lock:
                results.append((run.audio_s or 0.0, run.failed))

    threads = [threading.Thread(target=client, args=(p,)) for p in pipelines]
    for thread in threads:
        thread.start()
    with contextlib.suppress(threading.BrokenBarrierError):
        ready.wait()
    started = time.perf_counter()
    for thread in threads:
        thread.join()
    wall_s = time.perf_counter() - started
    if errors:
        raise errors[0]
    audio_s = sum(audio for audio, failed in results if not failed)
    return Level(
        workers=len(pipelines),
        requests=len(results),
        failed=sum(1 for _, failed in results if failed),
        audio_s=audio_s,
        wall_s=wall_s,
        throughput_x=audio_s / wall_s if wall_s > 0 else 0.0,
    )
