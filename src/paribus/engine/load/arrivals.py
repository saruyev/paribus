"""Arrivals: when each recording reached the pipeline and how long it lasted.

An arrival is one unit the pipeline received (a recording, a group, a chunk: whatever the
user's pipeline counts as one request), with its start on the traffic timeline and its
duration. Sources read arrivals from where the user has them: a CSV log, or the
`meta` of records. Another source (a database export, a synthetic shape) is added with
`register_arrivals` from a plugin, the way cost models are.

All times are seconds from the first arrival, so a log in epoch time or ISO dates and a
log in plain seconds read the same.
"""

import csv
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from paribus.engine.registry import Registry
from paribus.engine.types import SampleRecord

type TimeFormat = Literal["seconds", "iso"]
type DurationUnit = Literal["s", "ms"]

_DURATION_FACTORS: dict[DurationUnit, float] = {"s": 1.0, "ms": 0.001}


@dataclass(frozen=True)
class Arrival:
    """One request on the traffic timeline.

    Attributes:
        start_s: When the request arrived, in seconds from the first arrival.
        duration_s: Seconds of audio in the request.
        key: The record, group or log row it came from, for tracing; None if unknown.
    """

    start_s: float
    duration_s: float
    key: str | None = None


class ArrivalSource(Protocol):
    """Reads the arrivals of one traffic log."""

    def arrivals(self) -> list[Arrival]:
        """Return every arrival, ordered by start, the first at 0."""
        ...


class ArrivalConfig(BaseModel):
    """Settings every arrival source has.

    Attributes:
        type: The registered source type.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str


class CsvArrivalConfig(ArrivalConfig):
    """A CSV log with one row per request.

    Attributes:
        type: Always `csv`.
        path: The file; its first row names the columns.
        start_column: Column with the arrival time.
        duration_column: Column with the audio duration.
        key_column: Column naming the request, if there is one.
        time_format: `seconds` for a number (any origin), `iso` for ISO 8601 dates.
        duration_unit: Unit of the duration column.
    """

    type: Literal["csv"] = "csv"
    path: Path
    start_column: str = "start"
    duration_column: str = "duration"
    key_column: str | None = None
    time_format: TimeFormat = "seconds"
    duration_unit: DurationUnit = "s"


class CsvArrivals:
    """Arrivals read from a CSV log."""

    def __init__(self, config: CsvArrivalConfig) -> None:
        """Keep the settings; the file is read by `arrivals`."""
        self.config = config

    def arrivals(self) -> list[Arrival]:
        """Read the file and return its arrivals.

        Raises:
            ValueError: If a column is missing, a cell cannot be read, a duration is
                negative, or the file has no rows.
        """
        config = self.config
        with config.path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            wanted = [config.start_column, config.duration_column]
            wanted += [config.key_column] if config.key_column else []
            missing = [name for name in wanted if name not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{config.path}: no column {', '.join(map(repr, missing))}")
            rows = [self._row(number, row) for number, row in enumerate(reader, start=2)]
        return from_absolute(rows)

    def _row(self, number: int, row: Mapping[str, str]) -> Arrival:
        """Convert one CSV row; `number` is its line in the file, for error messages."""
        config = self.config
        try:
            start = _parse_time(row[config.start_column], config.time_format)
            duration = float(row[config.duration_column]) * _DURATION_FACTORS[config.duration_unit]
        except ValueError as error:
            raise ValueError(f"{config.path}, line {number}: {error}") from error
        key = row[config.key_column] if config.key_column else None
        return Arrival(start_s=start, duration_s=duration, key=key)


def _parse_time(text: str, time_format: TimeFormat) -> float:
    """Return `text` as a number of seconds: a plain number, or an ISO date as epoch time."""
    if time_format == "seconds":
        return float(text)
    return datetime.fromisoformat(text).timestamp()


def from_absolute(arrivals: Iterable[Arrival]) -> list[Arrival]:
    """Order arrivals by start and move the first to 0.

    Raises:
        ValueError: If there are no arrivals, or a duration is negative.
    """
    ordered = sorted(arrivals, key=lambda arrival: arrival.start_s)
    if not ordered:
        raise ValueError("no arrivals")
    negative = next((a for a in ordered if a.duration_s < 0), None)
    if negative is not None:
        raise ValueError(f"negative duration {negative.duration_s} at start {negative.start_s}")
    origin = ordered[0].start_s
    return [Arrival(a.start_s - origin, a.duration_s, a.key) for a in ordered]


def arrivals_from_records(
    records: Sequence[SampleRecord],
    start_key: str,
    duration_of: Callable[[SampleRecord], float],
    time_format: TimeFormat = "seconds",
) -> list[Arrival]:
    """Take arrivals from records whose `meta[start_key]` holds the arrival time.

    The duration comes from `duration_of`, so the caller decides where it is read: a
    meta key, or the decoded audio.

    Args:
        records: The records, in any order.
        start_key: The `meta` key with the arrival time.
        duration_of: Returns a record's audio duration in seconds.
        time_format: `seconds` for a number, `iso` for an ISO 8601 date.

    Returns:
        One arrival per record, keyed by record id, ordered by start, the first at 0.

    Raises:
        ValueError: If a record lacks `start_key` or its time cannot be read.
    """
    found: list[Arrival] = []
    for record in records:
        if start_key not in record.meta:
            raise ValueError(f"record {record.id!r} has no meta {start_key!r}")
        start = _parse_time(str(record.meta[start_key]), time_format)
        found.append(Arrival(start, duration_of(record), record.id))
    return from_absolute(found)


# Arrival source types by the `type` key of their config.
ARRIVALS: Registry[ArrivalConfig, ArrivalSource] = Registry("arrival source")


def register_arrivals[C: ArrivalConfig](
    source_type: str, config_cls: type[C], factory: Callable[[C], ArrivalSource]
) -> None:
    """Make `source_type` buildable by `build_arrivals`; a type can be registered only once.

    Raises:
        ValueError: If `source_type` is already registered.
    """
    ARRIVALS.register(source_type, config_cls, factory)


def build_arrivals(raw: Mapping[str, Any]) -> ArrivalSource:
    """Build an arrival source from its YAML settings, validated by its `type`'s config.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return ARRIVALS.build(raw)


register_arrivals("csv", CsvArrivalConfig, CsvArrivals)
