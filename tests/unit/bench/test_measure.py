"""Tests for bench.measure: the records it picks, the strata it reports and the report."""

from pathlib import Path

import pytest

from bench.measure import pick_records, render, speed_by_stratum, speed_row, stratum_of
from paribus.engine.measure import MeasureConfig, Measurement, RecordTiming
from paribus.engine.throughput import Level, Throughput
from paribus.engine.types import SampleRecord


def _record(name: str, condition: str | None = None) -> SampleRecord:
    """A record with an optional `condition` in its meta."""
    meta = {} if condition is None else {"condition": condition}
    return SampleRecord(id=name, audio=Path(f"{name}.wav"), meta=meta)


def _timing(name: str, wall_ms: float, failed: bool = False) -> RecordTiming:
    """Ten seconds of audio that took `wall_ms`."""
    return RecordTiming(
        record_id=name,
        audio_s=10.0,
        wall_ms=wall_ms,
        engine_ms=None,
        node_ms={"asr": wall_ms},
        cost=None,
        failed=failed,
    )


def test_every_record_is_taken_without_a_stratum() -> None:
    """With no stratum or no count the picking does nothing."""
    records = [_record("a"), _record("b")]

    assert pick_records(records, None, None) == records
    assert pick_records(records, "condition", None) == records


def test_per_stratum_takes_n_of_each_value_the_same_way_every_time() -> None:
    """Two of each condition, in a hash order that does not depend on the input order."""
    records = [_record(f"c{i}", "clean") for i in range(5)] + [
        _record(f"n{i}", "noise") for i in range(3)
    ]

    first = pick_records(records, "condition", 2)
    again = pick_records(list(reversed(records)), "condition", 2)

    assert sorted(r.id for r in first) == sorted(r.id for r in again)
    assert sum(stratum_of(r, "condition") == "clean" for r in first) == 2
    assert sum(stratum_of(r, "condition") == "noise" for r in first) == 2


def test_a_stratum_smaller_than_n_gives_all_it_has() -> None:
    """A rare stratum is kept whole, and a record with no value has a stratum of its own."""
    records = [_record("a", "rare"), _record("b")]

    picked = pick_records(records, "condition", 5)

    assert {stratum_of(r, "condition") for r in picked} == {"rare", "none"}


def test_speed_is_reported_per_stratum() -> None:
    """The slow stratum shows apart from the fast one."""
    records = [_record("fast", "clean"), _record("slow", "noise")]
    result = Measurement(
        pipeline="p",
        runtime={"framework": "fake"},
        nodes=[],
        config=MeasureConfig(),
        timings=(_timing("fast", 1000.0), _timing("slow", 5000.0)),
    )

    by = speed_by_stratum(result, records, "condition")

    assert list(by) == ["clean", "noise"]
    assert by["clean"].wall_rtf == pytest.approx(0.1)
    assert by["noise"].wall_rtf == pytest.approx(0.5)
    assert speed_row("noise", by["noise"])["failed"] == 0


def test_the_report_says_what_the_throughput_is_not() -> None:
    """Copies of the model, not batching; a level still growing is a lower bound."""
    result = Measurement(
        pipeline="p",
        runtime={"framework": "fake"},
        nodes=[],
        config=MeasureConfig(),
        timings=(_timing("a", 1000.0),),
    )
    load = Throughput(
        pipeline="p",
        runtime={},
        levels=(Level(1, 4, 0, 40.0, 4.0, 10.0), Level(2, 4, 0, 40.0, 2.5, 16.0)),
        saturated_at=None,
    )

    report = render(result, [speed_row("all", result.speed())], load)

    assert "N copies of the model" in report
    assert "lower bound" in report
    assert "16.00 audio seconds per second at 2 clients" in report
