"""Tests for paribus.engine.features.duplicates: exact copies of the same audio in a set."""

from pathlib import Path

import pytest

from paribus.engine.features.duplicates import DUPLICATE_SPECS, duplicate_features
from paribus.engine.types import SampleRecord


def _record(
    tmp_path: Path,
    record_id: str,
    content: bytes,
    track: int | None = None,
    channel: int | None = None,
) -> SampleRecord:
    """Write a file with the given bytes (it is only hashed, never decoded) and return a record."""
    path = tmp_path / f"{record_id}.bin"
    path.write_bytes(content)
    return SampleRecord(id=record_id, audio=path, track=track, channel=channel)


def test_records_with_the_same_bytes_are_copies_of_each_other(tmp_path: Path) -> None:
    """Every copy, the first too, counts the whole group; a unique record counts itself."""
    records = [
        _record(tmp_path, "a", b"one"),
        _record(tmp_path, "b", b"one"),
        _record(tmp_path, "c", b"one"),
        _record(tmp_path, "d", b"two"),
    ]

    values = duplicate_features(records)

    assert values["a"] == {"duplicate_count": 3, "is_duplicate": True}
    assert values["c"] == {"duplicate_count": 3, "is_duplicate": True}
    assert values["d"] == {"duplicate_count": 1, "is_duplicate": False}


def test_different_tracks_or_channels_of_one_file_are_not_copies(tmp_path: Path) -> None:
    """The speakers of one recording share a file but are not duplicates of each other."""
    records = [
        _record(tmp_path, "left", b"x", channel=0),
        _record(tmp_path, "right", b"x", channel=1),
        _record(tmp_path, "whole", b"x"),
    ]

    counts = [values["duplicate_count"] for values in duplicate_features(records).values()]

    assert counts == [1, 1, 1]


def test_no_track_is_the_same_as_track_zero(tmp_path: Path) -> None:
    """A record without a track is on the file's only track, as the feature cache has it."""
    records = [_record(tmp_path, "a", b"x"), _record(tmp_path, "b", b"x", track=0)]

    assert duplicate_features(records)["a"]["duplicate_count"] == 2


def test_repeated_record_ids_are_refused(tmp_path: Path) -> None:
    """Counting by id would be wrong with two records of one id."""
    records = [_record(tmp_path, "a", b"x"), _record(tmp_path, "a", b"y")]

    with pytest.raises(ValueError, match="unique"):
        duplicate_features(records)


def test_the_specs_name_what_is_given(tmp_path: Path) -> None:
    """The described features are exactly the values a record gets."""
    values = duplicate_features([_record(tmp_path, "a", b"x")])

    assert [spec.name for spec in DUPLICATE_SPECS] == list(values["a"])
