"""Splitting a file with several audio tracks into one record per track.

Meeting, streaming and browser recorders write one audio track per participant into one
webm, mkv or mp4 file. A pipeline transcribes each track on its own, so paribus does
too: a record on such a file becomes one record per track, all in one group (the
recording), and the tracks are scored, merged and compared as one recording.

Where each track starts is not copied into the records: it lives in the decoded
audio's timeline (`AudioData.timeline`), on the file's own clock, which every track of
the file shares. A time in the group is the record's `offset` plus the file time the
timeline gives for a local time.
"""

from paribus.engine.audio import probe_tracks
from paribus.engine.types import SampleRecord

# Record fields that hold one value for the whole file or times local to one track's
# audio. There is no way to know how they divide between tracks, so a record that sets
# any of them must name its track instead of being split.
_WHOLE_FILE_FIELDS = (
    "output",
    "reference",
    "reference_segments",
    "speech_segments",
    "language_spans",
)


def split_tracks(record: SampleRecord) -> list[SampleRecord]:
    """Return the records `record` stands for: itself, or one per audio track.

    A record that names its track, or is on a file with one audio track, is returned as
    it is. Otherwise each track k becomes a record with id `<id>#t<k>` and `track` k,
    in the record's group (or a new group named by its id), at its `offset`; every
    other field is copied. The copies are not validated again: every value in them
    is one `SampleRecord` already accepted.

    Raises:
        ValueError: If the file cannot be opened, or has several tracks and the record
            carries data that cannot be divided between them (see `_WHOLE_FILE_FIELDS`).
    """
    if record.track is not None:
        return [record]
    tracks = probe_tracks(record.audio)
    if len(tracks) <= 1:
        return [record]
    held = [name for name in _WHOLE_FILE_FIELDS if getattr(record, name) is not None]
    if record.outputs:
        held.append("outputs")
    if held:
        raise ValueError(
            f"{record.audio} has {len(tracks)} audio tracks and the record sets "
            f"{', '.join(held)}, which cannot be divided between them; "
            "give one record per track with `track` set"
        )
    group = record.group_id if record.group_id is not None else record.id
    return [
        record.model_copy(
            update={"id": f"{record.id}#t{info.index}", "track": info.index, "group_id": group}
        )
        for info in tracks
    ]
