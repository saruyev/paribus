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
    unit_keys,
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
    assert group_key(_record("x", group="rec-1")) == "group:rec-1"
    assert group_key(_record("rec-1")) == "record:rec-1"


def test_group_strata_groups_records_and_takes_the_majority_stratum() -> None:
    """Chunks of one recording form one group; disagreeing chunks mark it mixed."""
    axes = [build_stratifier({"type": "bins", "key": "speech_ratio", "edges": [0.1]})]
    records = [_record("c1", "rec"), _record("c2", "rec"), _record("c3", "rec"), _record("x")]
    features = {
        "c1": {"speech_ratio": 0.0},
        "c2": {"speech_ratio": 0.9},
        "c3": {"speech_ratio": 0.8},
    }

    rec, lone = group_strata(records, axes, features)

    assert (rec.key, rec.records, rec.stratum, rec.mixed) == (
        "group:rec",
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


def test_unit_keys_join_groups_through_a_chain_of_shared_values() -> None:
    """A duplicate links to its original, the original to its speaker's other phrase."""
    records = [
        _record("dup", source_id="p1"),
        _record("orig", source_id="p1", speaker="s1"),
        _record("other", source_id="p2", speaker="s1"),
        _record("alone", source_id="p3", speaker="s2"),
    ]

    units = unit_keys(records, ["source_id", "speaker"])

    assert units == {
        "record:dup": "record:dup",
        "record:orig": "record:dup",
        "record:other": "record:dup",
        "record:alone": "record:alone",
    }


def test_unit_keys_do_not_depend_on_record_order() -> None:
    """A unit takes its smallest group key, whichever record comes first."""
    records = [_record("b", "g2", customer=1), _record("a", "g1", customer="1"), _record("c")]

    forward = unit_keys(records, ["customer"])

    assert forward == unit_keys(list(reversed(records)), ["customer"])
    assert forward == {"group:g2": "group:g1", "group:g1": "group:g1", "record:c": "record:c"}


def test_unit_keys_leave_records_without_the_key_alone() -> None:
    """Records without the key are not linked to each other by its absence."""
    records = [_record("a"), _record("b"), _record("c", speaker="s"), _record("d", speaker="s")]

    units = unit_keys(records, ["speaker"])

    assert units == {
        "record:a": "record:a",
        "record:b": "record:b",
        "record:c": "record:c",
        "record:d": "record:c",
    }


def test_group_strata_draws_joined_groups_as_one_unit() -> None:
    """Groups joined by `keep_together` become one unit with all their records."""
    axes = [build_stratifier({"type": "meta", "key": "codec"})]
    records = [
        _record("a1", "a", codec="opus", customer="x"),
        _record("b1", "b", codec="opus", customer="x"),
        _record("c1", "c", codec="mulaw", customer="y"),
    ]

    joined, lone = group_strata(records, axes, keep_together=["customer"])

    assert (joined.key, joined.records, joined.stratum) == ("group:a", ("a1", "b1"), ("opus",))
    assert (lone.key, lone.records) == ("group:c", ("c1",))


def test_group_strata_rejects_duplicate_ids() -> None:
    """Two records with one id would be counted twice; that fails."""
    with pytest.raises(ValueError, match="record id 'a' appears twice"):
        group_strata([_record("a"), _record("a")], [])


def test_bins_take_exactly_one_of_edges_and_quantiles() -> None:
    """Neither, or both, is a config error."""
    with pytest.raises(ValidationError, match="exactly one"):
        BinsConfig(key="x")
    with pytest.raises(ValidationError, match="exactly one"):
        BinsConfig(key="x", edges=[1.0], quantiles=4)


def test_quantile_bins_are_computed_from_the_groups_values() -> None:
    """Edges are the data's quartiles and the labels show them."""
    records = [_record(f"r{i}") for i in range(1, 9)]
    features = {f"r{i}": {"v": float(i)} for i in range(1, 9)}
    axis = BinsStratifier(BinsConfig(key="v", quantiles=4))

    groups = group_strata(records, [axis], features)

    labels = {group.records[0]: group.stratum[0] for group in groups}
    assert labels["r1"] == "< 2.75"
    assert labels["r4"] == "[2.75, 4.5)"
    assert labels["r8"] == ">= 6.25"
    assert len(set(labels.values())) == 4


def test_quantile_bins_count_a_group_once_by_its_mean() -> None:
    """A recording cut into many chunks does not outweigh the others."""
    records = [_record("a1", "a"), _record("a2", "a"), _record("b", "b"), _record("c", "c")]
    features = {"a1": {"v": 0.0}, "a2": {"v": 0.0}, "b": {"v": 5.0}, "c": {"v": 10.0}}
    axis = BinsStratifier(BinsConfig(key="v", quantiles=2))

    axis.fit(records, features)

    assert axis.label(_record("x"), {"v": 4.9}) == "< 5"
    assert axis.label(_record("x"), {"v": 5.0}) == ">= 5"


def test_quantile_bins_merge_equal_edges() -> None:
    """Many equal values give fewer bins than asked, not an error."""
    records = [_record(f"r{i}") for i in range(6)]
    features = {f"r{i}": {"v": 0.0} for i in range(5)} | {"r5": {"v": 1.0}}
    axis = BinsStratifier(BinsConfig(key="v", quantiles=4))

    axis.fit(records, features)

    # Five of six values are 0, so every quartile is 0: one edge, and 0 cannot be split off.
    assert axis.label(_record("x"), {"v": -1.0}) == "< 0"
    assert axis.label(_record("x"), {"v": 0.0}) == ">= 0"


def test_quantile_bins_need_fit_and_data() -> None:
    """Labelling before fitting, or fitting on one group, is a clear error."""
    axis = BinsStratifier(BinsConfig(key="v", quantiles=4))

    with pytest.raises(RuntimeError, match="not fitted"):
        axis.label(_record("a"), {"v": 1.0})
    with pytest.raises(ValueError, match="at least 2 groups"):
        axis.fit([_record("a")], {"a": {"v": 1.0}})


def test_quantile_bins_build_from_yaml_settings() -> None:
    """`quantiles` works through the registry like `edges`."""
    axis = build_stratifier({"type": "bins", "key": "duration", "quantiles": 3})

    assert isinstance(axis, BinsStratifier)
