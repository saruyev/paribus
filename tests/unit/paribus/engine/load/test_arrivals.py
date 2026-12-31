"""Tests for paribus.engine.load.arrivals: logs and records become arrivals from time 0."""

from pathlib import Path

import pytest

from paribus.engine.load.arrivals import (
    Arrival,
    arrivals_from_records,
    build_arrivals,
    from_absolute,
)
from paribus.engine.types import SampleRecord


def _write(path: Path, text: str) -> Path:
    """Write `text` to `path` and return it."""
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_arrivals_are_ordered_and_start_at_zero(tmp_path: Path) -> None:
    """Rows in any order come out sorted by start, the first arrival moved to 0."""
    log = _write(tmp_path / "log.csv", "start,duration,id\n130,20,b\n100,60,a\n")
    source = build_arrivals({"type": "csv", "path": log, "key_column": "id"})

    assert source.arrivals() == [Arrival(0.0, 60.0, "a"), Arrival(30.0, 20.0, "b")]


def test_csv_reads_iso_times_and_milliseconds(tmp_path: Path) -> None:
    """ISO dates are differenced to seconds and a millisecond column is scaled."""
    log = _write(
        tmp_path / "log.csv",
        "at,len\n2026-01-01T10:00:00+00:00,1500\n2026-01-01T10:01:00+00:00,500\n",
    )
    source = build_arrivals(
        {
            "type": "csv",
            "path": log,
            "start_column": "at",
            "duration_column": "len",
            "time_format": "iso",
            "duration_unit": "ms",
        }
    )

    assert source.arrivals() == [Arrival(0.0, 1.5), Arrival(60.0, 0.5)]


def test_csv_errors_name_the_file_column_and_line(tmp_path: Path) -> None:
    """A missing column, an unreadable cell and an empty log all fail with where."""
    no_column = _write(tmp_path / "a.csv", "start,len\n1,2\n")
    bad_cell = _write(tmp_path / "b.csv", "start,duration\n1,2\nx,3\n")
    empty = _write(tmp_path / "c.csv", "start,duration\n")

    with pytest.raises(ValueError, match="no column 'duration'"):
        build_arrivals({"type": "csv", "path": no_column}).arrivals()
    with pytest.raises(ValueError, match=r"b\.csv, line 3"):
        build_arrivals({"type": "csv", "path": bad_cell}).arrivals()
    with pytest.raises(ValueError, match="no arrivals"):
        build_arrivals({"type": "csv", "path": empty}).arrivals()


def test_negative_duration_is_refused() -> None:
    """A negative duration is a broken log, not a request of zero length."""
    with pytest.raises(ValueError, match="negative duration"):
        from_absolute([Arrival(0.0, -1.0)])


def test_records_give_arrivals_by_meta_start() -> None:
    """The start comes from the record's meta, the duration from the caller's function."""
    records = [
        SampleRecord(id="late", audio=Path("l.wav"), meta={"t": 50.0}),
        SampleRecord(id="early", audio=Path("e.wav"), meta={"t": 10.0}),
    ]

    found = arrivals_from_records(records, "t", lambda record: 5.0)

    assert found == [Arrival(0.0, 5.0, "early"), Arrival(40.0, 5.0, "late")]


def test_records_without_the_start_key_are_refused() -> None:
    """A record that has no arrival time cannot be placed on the timeline."""
    records = [SampleRecord(id="a", audio=Path("a.wav"))]

    with pytest.raises(ValueError, match="no meta 't'"):
        arrivals_from_records(records, "t", lambda record: 1.0)
