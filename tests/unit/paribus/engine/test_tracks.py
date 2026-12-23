"""Tests for paribus.engine.tracks: a multi-track file becomes one record per track."""

from collections.abc import Callable
from pathlib import Path

import pytest

from paribus.engine.tracks import split_tracks
from paribus.engine.types import SampleRecord, TextSegment, Transcript

# The `write_tracks` fixture (conftest.py): writes a file with one track per entry,
# of that many channels.
type TrackWriter = Callable[[Path, list[int]], Path]


def test_a_one_track_file_is_left_as_it_is(tmp_path: Path, write_tracks: TrackWriter) -> None:
    """Nothing to split: the record comes back unchanged, not a copy with a new id."""
    record = SampleRecord(id="solo", audio=write_tracks(tmp_path / "solo.mkv", [2]))

    assert split_tracks(record) == [record]


def test_a_record_that_names_its_track_is_not_split(
    tmp_path: Path, write_tracks: TrackWriter
) -> None:
    """A manifest that already says which track a record is on is taken at its word."""
    path = write_tracks(tmp_path / "meeting.mkv", [1, 1])
    record = SampleRecord(id="m-1", audio=path, track=1, reference="hello")

    assert split_tracks(record) == [record]


def test_tracks_become_records_of_one_group(tmp_path: Path, write_tracks: TrackWriter) -> None:
    """Two tracks: two records, ids `#t<k>`, the record's id as their group."""
    path = write_tracks(tmp_path / "meeting.mkv", [1, 2])
    record = SampleRecord(id="meeting", audio=path, language="en", meta={"room": "a"})

    parts = split_tracks(record)

    assert [(part.id, part.track, part.group_id) for part in parts] == [
        ("meeting#t0", 0, "meeting"),
        ("meeting#t1", 1, "meeting"),
    ]
    assert all(part.language == "en" and part.meta == {"room": "a"} for part in parts)


def test_an_existing_group_and_offset_are_kept(tmp_path: Path, write_tracks: TrackWriter) -> None:
    """A chunk the pipeline cut stays in its group, at its place on the group's timeline."""
    path = write_tracks(tmp_path / "chunk-3.mkv", [1, 1])
    record = SampleRecord(id="chunk-3", audio=path, group_id="meeting", offset=90.0)

    parts = split_tracks(record)

    assert {(part.group_id, part.offset) for part in parts} == {("meeting", 90.0)}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reference", "hello there"),
        ("output", Transcript(text="hello there")),
        ("outputs", {"google": Transcript(text="hello there")}),
        ("speech_segments", [(0.0, 0.05)]),
        ("reference_segments", [TextSegment(start=0.0, end=0.05, text="hi")]),
    ],
)
def test_data_for_the_whole_file_is_not_divided(
    tmp_path: Path, write_tracks: TrackWriter, field: str, value: object
) -> None:
    """Which track said what is unknown, so the record must name its track instead."""
    path = write_tracks(tmp_path / "meeting.mkv", [1, 1])
    record = SampleRecord.model_validate({"id": "m", "audio": path, field: value})

    with pytest.raises(ValueError, match=rf"has 2 audio tracks and the record sets .*{field}"):
        split_tracks(record)


def test_a_file_that_is_not_media_is_an_error(tmp_path: Path) -> None:
    """A broken file fails here, at validation, rather than later in a model."""
    path = tmp_path / "bad.mkv"
    path.write_bytes(b"not media" * 10)

    with pytest.raises(ValueError, match=r"cannot open .*bad\.mkv"):
        split_tracks(SampleRecord(id="bad", audio=path))
