"""One value per feature for a whole record, for strata and sampling.

Packs answer per channel (architecture section 5.1), but a stratum axis wants one number
per record. `record_values` combines the channels' numbers by the rule each feature
declares (`FeatureSpec.across_channels`); the audio itself is never mixed or downmixed.
A record with several channels also keeps every channel's own number under
`<feature>.ch<N>`, so an axis can be cut on one channel (`key: speech_ratio.ch1`).
"""

import statistics
from collections.abc import Mapping, Sequence

from paribus.engine.features import FeatureRow, FeatureSpec
from paribus.engine.strata import FeatureValues
from paribus.engine.types import MetaValue


def record_values(rows: Sequence[FeatureRow], specs: Sequence[FeatureSpec]) -> dict[str, MetaValue]:
    """Return the record's one value per feature; a feature with no value is left out.

    A feature takes the values of the per-channel rows that have it, combined by its
    rule. If no channel has it, it takes the value of the mixed row (`channel=None`),
    which is where features of a transcript without channels live. A feature nobody
    has is absent, which a stratum axis reads as `(missing)`.

    Args:
        rows: The record's rows, as `FeatureRunner.compute` returns them.
        specs: The features of the run, with their rules.
    """
    channel_rows = [row for row in rows if row.channel is not None]
    mixed_rows = [row for row in rows if row.channel is None]
    values: dict[str, MetaValue] = {}
    for spec in specs:
        per_channel = _present(channel_rows, spec.name)
        if per_channel:
            combined = _combine(
                [value for _, value in per_channel], spec.channel_rule, len(channel_rows)
            )
            if len(channel_rows) > 1 and spec.kind in ("float", "int"):
                for channel, value in per_channel:
                    values[f"{spec.name}.ch{channel}"] = value
        else:
            mixed = _present(mixed_rows, spec.name)
            combined = mixed[0][1] if mixed else None
        if combined is not None:
            values[spec.name] = combined
    return values


def feature_values(
    rows_by_record: Mapping[str, Sequence[FeatureRow]], specs: Sequence[FeatureSpec]
) -> FeatureValues:
    """Return `record_values` of every record by record id, ready for `group_strata`."""
    return {record_id: record_values(rows, specs) for record_id, rows in rows_by_record.items()}


def merge_feature_values(*parts: FeatureValues) -> FeatureValues:
    """Merge feature values of several sources (packs, set-level features) by record id.

    A name two sources give for the same record is refused rather than overwritten.

    Raises:
        ValueError: If two parts give the same feature for the same record.
    """
    merged: dict[str, dict[str, MetaValue]] = {}
    for part in parts:
        for record_id, values in part.items():
            target = merged.setdefault(record_id, {})
            clash = target.keys() & values.keys()
            if clash:
                raise ValueError(f"record {record_id!r}: feature {sorted(clash)[0]!r} given twice")
            target.update(values)
    return merged


def _present(rows: Sequence[FeatureRow], name: str) -> list[tuple[int | None, MetaValue]]:
    """Return `(channel, value)` of the rows that have a value of `name`."""
    return [(row.channel, row.values[name]) for row in rows if row.values.get(name) is not None]  # type: ignore[misc]


def _combine(values: Sequence[MetaValue], rule: str, channels: int) -> MetaValue | None:
    """Combine the channels' values by `rule`.

    `same` needs every one of the `channels` to have the same value, else none; the
    numeric rules use the channels that have a value.
    """
    match rule:
        case "same":
            return values[0] if len(values) == channels and len(set(values)) == 1 else None
        case "min":
            return min(values)
        case "max":
            return max(values)
        case _:
            return statistics.fmean(values)  # type: ignore[arg-type]
