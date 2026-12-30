"""Exact duplicates: records whose audio is the same bytes, a feature of the whole set.

A duplicate is not a property of one record but of the set it sits in, so it cannot be a
`FeaturePack` (a pack sees one record). `duplicate_features` looks at all records at once
and gives each its copy count; the result is `FeatureValues`, merged with the packs'
values (`merge_feature_values`) before strata or slices read them.

Two records are the same audio when they have the same file bytes (sha256, already
computed for the feature cache), the same track and the same channel. A record on one
channel and a record on the whole file are not compared: telling them apart would need
decoding. Near-duplicates (the same recording re-encoded or trimmed) are not found here;
that needs an audio fingerprint and is a separate decision.
"""

from collections import Counter
from collections.abc import Iterable

from paribus.engine.audio import audio_hash
from paribus.engine.features import FeatureSpec
from paribus.engine.strata import FeatureValues
from paribus.engine.types import SampleRecord

# What `duplicate_features` gives, described like a pack's features for the agent and reports.
DUPLICATE_SPECS = (
    FeatureSpec(
        name="duplicate_count",
        kind="int",
        means=(
            "Records in the set with exactly the same audio (file bytes, track, channel), "
            "this one included; 1 means unique. Near-duplicates are not found."
        ),
    ),
    FeatureSpec(
        name="is_duplicate",
        kind="bool",
        means="The audio occurs more than once in the set; true for every copy, the first too.",
    ),
)


def duplicate_features(records: Iterable[SampleRecord]) -> FeatureValues:
    """Return every record's `duplicate_count` and `is_duplicate`, by record id.

    Reads each distinct file once (the hash is remembered per file within a process).

    Args:
        records: The whole set the duplicates are looked for in.

    Raises:
        ValueError: If two records share an id.
    """
    records = list(records)
    keys = {record.id: _audio_key(record) for record in records}
    if len(keys) != len(records):
        raise ValueError("record ids must be unique to count duplicates")
    counts = Counter(keys.values())
    return {
        record_id: {"duplicate_count": counts[key], "is_duplicate": counts[key] > 1}
        for record_id, key in keys.items()
    }


def _audio_key(record: SampleRecord) -> tuple[str, int, int | None]:
    """Return what makes two records the same audio: file bytes, track and channel.

    A record with no track is on the file's only track, the same as track 0.
    """
    return audio_hash(record.audio), record.track or 0, record.channel
