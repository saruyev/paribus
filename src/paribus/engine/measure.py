"""Run a pipeline on records as it is and measure how fast it is (architecture section 10.7).

One request at a time: this is the pipeline's latency and its real-time factor, node by
node, and it says where the time goes (the VAD, the language ID or the model). It does
not say how many requests a GPU serves at once; that needs load, see `throughput.py`.

The pipeline runs directly, never through the stored runs of `StoredPipeline`: a stored
answer carries the times of the day it was made. A model that fails on a record is a
result, counted in `failed` and left out of the speed, because a model that breaks at once
would otherwise look fast (architecture section 10.2). `warmup` runs come first and are
not counted, so the model's load and the GPU's warm-up do not land in the first records.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from paribus.components.asr.pipeline import Transcription
from paribus.engine.load.profile import quantile
from paribus.engine.types import SampleRecord


class Measurable(Protocol):
    """What `measure` needs from a pipeline: a name, a run, and a description of itself."""

    @property
    def name(self) -> str:
        """Return the pipeline's name in reports."""
        ...

    def check_language(self, language: str | None) -> None:
        """Raise `ValueError` if the model cannot be told `language`."""
        ...

    def transcribe(self, record: SampleRecord, language: str | None = None) -> Transcription:
        """Run the pipeline on one record."""
        ...

    def runtime(self) -> dict[str, str]:
        """Return what the model runs on."""
        ...

    def describe(self) -> list[dict[str, Any]]:
        """Return every node's type, applied settings and runtime."""
        ...


class MeasureConfig(BaseModel):
    """How a pipeline is measured.

    Attributes:
        warmup: Runs made first and not counted; they cycle through the records when
            there are fewer records than warm-up runs.
        repeats: How many times each record is timed; every pass goes through all the
            records in the same order.
        language_from: `model` leaves the language to the model; `record` tells it the
            record's own `language`, as a pipeline that passes it from metadata does.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    warmup: int = Field(default=1, ge=0)
    repeats: int = Field(default=1, ge=1)
    language_from: Literal["model", "record"] = "model"


@dataclass(frozen=True)
class RecordTiming:
    """One timed run of one record.

    Attributes:
        record_id: The record's id.
        audio_s: Length of the record's decoded audio, in seconds.
        wall_ms: The whole pipeline's wall time for it.
        engine_ms: The model's own time when the runtime reports one, else None.
        node_ms: Wall time of each node, by node name.
        cost: The price of the run; None without a cost model.
        failed: Whether the model failed on the record.
        notes: What the nodes did that the run should be read with.
    """

    record_id: str
    audio_s: float
    wall_ms: float
    engine_ms: float | None
    node_ms: Mapping[str, float]
    cost: float | None
    failed: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Speed:
    """How fast a pipeline was on some records.

    Attributes:
        records: Timed runs counted, failed ones included.
        failed: Runs where the model failed; they are left out of the numbers below.
        failed_wall_s: Wall time the failed runs took, in seconds: paid for, though left out
            of the speed.
        audio_s: Audio of the successful runs, in seconds.
        wall_rtf: Wall time over audio time, the whole round trip: 0.05 is 20 audio
            seconds per second. None when no run succeeded.
        rtf: The same with the model's own time; None if any run did not report one.
        latency_ms_p50: Median wall time of a run.
        latency_ms_p95: 95th percentile of the wall time of a run.
        node_share: The share of the total wall time each node took, summing to 1.
    """

    records: int
    failed: int
    failed_wall_s: float
    audio_s: float
    wall_rtf: float | None
    rtf: float | None
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    node_share: Mapping[str, float]


@dataclass(frozen=True)
class Measurement:
    """What was measured, and on what.

    Attributes:
        pipeline: The pipeline's name.
        runtime: What the model ran on, as it reported it.
        nodes: Every node's type, applied settings and runtime, so two runs can be told
            apart and repeated.
        config: How it was measured.
        timings: Every counted run, in the order it was made.
    """

    pipeline: str
    runtime: Mapping[str, str]
    nodes: list[dict[str, Any]]
    config: MeasureConfig
    timings: tuple[RecordTiming, ...]

    def speed(self, record_ids: Collection[str] | None = None) -> Speed:
        """Return the speed over all runs, or only those of `record_ids` (a stratum)."""
        chosen = [t for t in self.timings if record_ids is None or t.record_id in record_ids]
        return _speed(chosen)


def measure(
    pipeline: Measurable, records: Sequence[SampleRecord], config: MeasureConfig | None = None
) -> Measurement:
    """Run `pipeline` on every record, `config.repeats` times, and time each run.

    Raises:
        ValueError: If there are no records, or (with `language_from="record"`) the
            model cannot be told the language of some of them; that is checked for all
            records before the first run, not after an hour of them.
    """
    config = config or MeasureConfig()
    if not records:
        raise ValueError("nothing to measure: no records")
    if config.language_from == "record":
        for record in records:
            pipeline.check_language(record.language)
    for index in range(config.warmup):
        record = records[index % len(records)]
        pipeline.transcribe(record, _language(record, config))
    timings = tuple(
        _timing(record, pipeline.transcribe(record, _language(record, config)))
        for _ in range(config.repeats)
        for record in records
    )
    return Measurement(
        pipeline=pipeline.name,
        runtime=pipeline.runtime(),
        nodes=pipeline.describe(),
        config=config,
        timings=timings,
    )


def _language(record: SampleRecord, config: MeasureConfig) -> str | None:
    """Return the language to tell the model for `record`."""
    return record.language if config.language_from == "record" else None


def _timing(record: SampleRecord, run: Transcription) -> RecordTiming:
    """Turn one run of the pipeline into a timing."""
    if run.audio_s is None or run.wall_ms is None:
        raise ValueError(f"the run of {record.id!r} carries no audio length or wall time")
    return RecordTiming(
        record_id=record.id,
        audio_s=run.audio_s,
        wall_ms=run.wall_ms,
        engine_ms=run.engine_ms,
        node_ms=dict(run.node_ms),
        cost=run.cost,
        failed=run.failed,
        notes=run.notes,
    )


def _speed(timings: Sequence[RecordTiming]) -> Speed:
    """Summarise runs; failed ones are counted and left out of the speed."""
    done = [t for t in timings if not t.failed]
    audio_s = sum(t.audio_s for t in done)
    wall_s = sum(t.wall_ms for t in done) / 1000
    engines = [t.engine_ms for t in done]
    engine_s = None if not done or None in engines else sum(e for e in engines if e) / 1000
    shares: dict[str, float] = {}
    for t in done:
        for node, ms in t.node_ms.items():
            shares[node] = shares.get(node, 0.0) + ms
    total_ms = sum(shares.values())
    return Speed(
        records=len(timings),
        failed=len(timings) - len(done),
        failed_wall_s=sum(t.wall_ms for t in timings if t.failed) / 1000,
        audio_s=audio_s,
        wall_rtf=wall_s / audio_s if audio_s > 0 else None,
        rtf=engine_s / audio_s if engine_s is not None and audio_s > 0 else None,
        latency_ms_p50=quantile([t.wall_ms for t in done], 0.5) if done else None,
        latency_ms_p95=quantile([t.wall_ms for t in done], 0.95) if done else None,
        node_share={n: ms / total_ms for n, ms in shares.items()} if total_ms > 0 else {},
    )
