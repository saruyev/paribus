"""Tests for paribus.engine.strata: axes, their registry and the stratum of each group."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from paribus.engine.strata import (
    MISSING,
    STRATIFIERS,
    BinsConfig,
    BinsStratifier,
    Stratifier,
    StratifierConfig,
    build_stratifier,
    group_key,
    group_strata,
    register_stratifier,
)
from paribus.engine.types import MetaValue, SampleRecord


def _record(record_id: str, group: str | None = None, **meta: MetaValue) -> SampleRecord:
    """Return a record with the given id, group and metadata; the audio is never read."""
    return SampleRecord(id=record_id, audio=Path(f"{record_id}.wav"), group_id=group, meta=meta)


def test_meta_axis_labels_by_value_and_missing_when_absent() -> None:
    """A category is its value as text; a record without the key gets `(missing)`."""
    axis = build_stratifier({"type": "meta", "key": "customer"})

    assert axis.name == "customer"
    assert axis.label(_record("a", customer="acme"), {}) == "acme"
    assert axis.label(_record("b", customer=7), {}) == "7"
    assert axis.label(_record("c"), {}) == MISSING


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.05, "< 0.1"),
        (0.1, "[0.1, 0.5)"),
        (0.49, "[0.1, 0.5)"),
        (0.5, ">= 0.5"),
        (3, ">= 0.5"),
        (float("nan"), MISSING),
    ],
)
def test_bins_include_the_lower_edge(value: float, expected: str) -> None:
    """Every value lands in exactly one bin; NaN is treated as no value."""
    axis = BinsStratifier(BinsConfig(key="speech_ratio", edges=[0.1, 0.5]))

    assert axis.label(_record("a"), {"speech_ratio": value}) == expected


def test_bins_read_the_configured_source() -> None:
    """A feature axis ignores meta and a meta axis ignores features."""
    record = _record("a", duration=40.0)
    from_features = build_stratifier({"type": "bins", "key": "duration", "edges": [30]})
    from_meta = build_stratifier(
        {"type": "bins", "key": "duration", "source": "meta", "edges": [30]}
    )

    assert from_features.label(record, {}) == MISSING
    assert from_meta.label(record, {}) == ">= 30"


@pytest.mark.parametrize("value", ["long", True])
def test_bins_reject_a_value_that_is_not_a_number(value: MetaValue) -> None:
    """Text or a bool under a binned key means a wrong column; it fails with the record id."""
    axis = BinsStratifier(BinsConfig(key="duration", source="meta", edges=[30]))

    with pytest.raises(ValueError, match="record 'a': meta 'duration' must be a number"):
        axis.label(_record("a", duration=value), {})


@pytest.mark.parametrize("edges", [[0.5, 0.1], [0.1, 0.1], [float("inf")], []])
def test_bins_config_rejects_bad_edges(edges: list[float]) -> None:
    """Edges must be finite, strictly increasing and not empty."""
    with pytest.raises(ValidationError):
        BinsConfig(key="x", edges=edges)


def test_a_typo_in_the_config_fails() -> None:
    """Unknown keys are refused, like everywhere else in YAML."""
    with pytest.raises(ValidationError, match="keys"):
        build_stratifier({"type": "meta", "keys": "customer"})


def test_own_axis_types_plug_in_through_the_registry() -> None:
    """A user registers an axis type without editing paribus."""

    class _Channels:
        """Labels a record by whether it names a channel."""

        name = "channel"

        def label(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> str:
            """Return `one` for a single-channel record, `all` otherwise."""
            return "all" if record.channel is None else "one"

    class _ChannelsConfig(StratifierConfig):
        """Settings of the fake axis: only its type."""

        type: Literal["channels"] = "channels"

    def _build(config: _ChannelsConfig) -> Stratifier:
        """Build the fake axis; the config is not used."""
        return _Channels()

    with STRATIFIERS.restored():
        register_stratifier("channels", _ChannelsConfig, _build)
        axis = build_stratifier({"type": "channels"})
        assert axis.label(_record("a"), {}) == "all"


def test_group_key_keeps_groups_and_lone_records_apart() -> None:
    """A group id equal to another record's id does not merge the two."""
    assert group_key(_record("x", group="call-1")) == "group:call-1"
    assert group_key(_record("call-1")) == "record:call-1"


def test_group_strata_groups_records_and_takes_the_majority_stratum() -> None:
    """Chunks of one call form one group; disagreeing chunks mark it mixed."""
    axes = [build_stratifier({"type": "bins", "key": "speech_ratio", "edges": [0.1]})]
    records = [_record("c1", "call"), _record("c2", "call"), _record("c3", "call"), _record("x")]
    features = {
        "c1": {"speech_ratio": 0.0},
        "c2": {"speech_ratio": 0.9},
        "c3": {"speech_ratio": 0.8},
    }

    call, lone = group_strata(records, axes, features)

    assert (call.key, call.records, call.stratum, call.mixed) == (
        "group:call",
        ("c1", "c2", "c3"),
        (">= 0.1",),
        True,
    )
    assert (lone.records, lone.stratum, lone.mixed) == (("x",), (MISSING,), False)


def test_group_strata_breaks_a_tie_by_sort_order() -> None:
    """With as many records in each stratum, the first one in sort order wins."""
    axes = [build_stratifier({"type": "meta", "key": "codec"})]
    records = [_record("a", "g", codec="opus"), _record("b", "g", codec="mulaw")]

    (group,) = group_strata(records, axes)

    assert group.stratum == ("mulaw",)


def test_group_strata_without_axes_puts_everything_in_one_stratum() -> None:
    """No axes means one stratum, `()`, for every group."""
    groups = group_strata([_record("a"), _record("b")], [])

    assert [group.stratum for group in groups] == [(), ()]


def test_group_strata_rejects_duplicate_ids() -> None:
    """Two records with one id would be counted twice; that fails."""
    with pytest.raises(ValueError, match="record id 'a' appears twice"):
        group_strata([_record("a"), _record("a")], [])
