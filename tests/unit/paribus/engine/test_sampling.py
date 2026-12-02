"""Tests for paribus.engine.sampling: whole groups per side, per stratum, by seed."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paribus.engine.sampling import SamplePlan, SplitPlan, holdout_count, sample, split
from paribus.engine.types import MetaValue, SampleRecord


def _record(record_id: str, group: str | None = None, **meta: MetaValue) -> SampleRecord:
    """Return a record with the given id, group and metadata; the audio is never read."""
    return SampleRecord(id=record_id, audio=Path(f"{record_id}.wav"), group_id=group, meta=meta)


def _recordings(customer: str, count: int, chunks: int = 1) -> list[SampleRecord]:
    """Return `count` recordings of one customer, each cut into `chunks` records."""
    return [
        _record(f"{customer}-{item}-{chunk}", f"{customer}-{item}", customer=customer)
        for item in range(count)
        for chunk in range(chunks)
    ]


_BY_CUSTOMER = SplitPlan(strata=[{"type": "meta", "key": "customer"}], min_groups=10)


@pytest.mark.parametrize(
    ("groups", "share", "expected"),
    [(0, 0.5, 0), (1, 0.5, 0), (2, 0.5, 1), (3, 0.5, 2), (10, 0.3, 3), (2, 0.01, 1), (2, 0.99, 1)],
)
def test_holdout_count_rounds_half_up_and_keeps_both_sides(
    groups: int, share: float, expected: int
) -> None:
    """A share of the groups, rounded half up, with at least one group on each side."""
    assert holdout_count(groups, share) == expected


def test_a_group_never_lands_on_both_sides() -> None:
    """All chunks of a recording go to the same side."""
    records = _recordings("a", 20, chunks=3)

    result = split(records, _BY_CUSTOMER)

    sides = {record_id.rsplit("-", 1)[0]: "explore" for record_id in result.explore}
    for record_id in result.holdout:
        assert sides.get(record_id.rsplit("-", 1)[0]) is None
    assert sorted(result.explore + result.holdout) == sorted(record.id for record in records)


def test_every_stratum_is_split_by_its_own_share() -> None:
    """A small customer is not swallowed by a big one: each gets its holdout share."""
    result = split(_recordings("big", 40) + _recordings("tiny", 4), _BY_CUSTOMER)

    by_label = {report.labels["customer"]: report for report in result.strata}
    assert (by_label["big"].groups, by_label["big"].holdout_groups) == (40, 20)
    assert (by_label["tiny"].groups, by_label["tiny"].holdout_groups) == (4, 2)
    assert (by_label["big"].small, by_label["tiny"].small) == (False, True)


def test_the_same_seed_draws_the_same_groups_in_any_input_order() -> None:
    """Determinism: the draw depends on seed and keys, not on the order of the input."""
    records = _recordings("a", 30)

    first = split(records, _BY_CUSTOMER)
    again = split(list(reversed(records)), _BY_CUSTOMER)
    other = split(records, _BY_CUSTOMER.model_copy(update={"seed": 1}))

    assert set(first.holdout) == set(again.holdout)
    assert set(first.holdout) != set(other.holdout)


def test_adding_a_group_moves_at_most_one_old_group() -> None:
    """New data does not reshuffle the split: one new group moves at most one old group."""
    for seed in range(50):
        plan = _BY_CUSTOMER.model_copy(update={"seed": seed})
        before = split(_recordings("a", 40), plan)
        after = split(_recordings("a", 41), plan)

        old_ids = set(before.explore) | set(before.holdout)
        moved = (set(before.holdout) ^ set(after.holdout)) & old_ids
        assert len(moved) <= 1


def test_report_counts_records_and_mixed_groups() -> None:
    """Records are counted per side; a recording whose chunks disagree is reported as mixed."""
    records = [
        *_recordings("a", 4, chunks=2),
        _record("m-1", "mixed", customer="a"),
        _record("m-2", "mixed", customer="a"),
        _record("m-3", "mixed", customer="b"),
    ]

    (report_a,) = [r for r in split(records, _BY_CUSTOMER).strata if r.labels["customer"] == "a"]

    assert (report_a.groups, report_a.records, report_a.mixed_groups) == (5, 11, 1)
    assert report_a.holdout_groups == 3
    assert report_a.holdout_records in {5, 6, 7}


def test_a_lone_group_stays_in_explore() -> None:
    """One group cannot be on both sides; it is kept where slices are searched for."""
    result = split([_record("only", customer="x")], _BY_CUSTOMER)

    assert (result.explore, result.holdout) == (["only"], [])
    assert result.strata[0].small


def test_without_axes_everything_is_one_stratum() -> None:
    """No strata configured: one stratum with empty labels."""
    result = split(_recordings("a", 10), SplitPlan())

    assert [report.labels for report in result.strata] == [{}]
    assert len(result.holdout) == 5


def test_plan_fails_when_read_if_an_axis_is_bad() -> None:
    """A typo in an axis or two axes with one name fail before any record is touched."""
    with pytest.raises(ValidationError, match="keys"):
        SplitPlan(strata=[{"type": "meta", "keys": "customer"}])
    with pytest.raises(ValidationError, match="different names"):
        SplitPlan(strata=[{"type": "meta", "key": "a"}, {"type": "meta", "key": "a"}])
    with pytest.raises(ValidationError, match="holdout"):
        SplitPlan(holdout=1.0)


def test_split_round_trips_through_json() -> None:
    """A split is stored as JSON and read back unchanged, plan included."""
    result = split(_recordings("a", 6), _BY_CUSTOMER)

    assert type(result).model_validate_json(result.model_dump_json()) == result


_SAMPLE_BY_CUSTOMER = SamplePlan(
    strata=[{"type": "meta", "key": "customer"}], per_stratum=5, min_groups=5
)


def test_sample_draws_the_same_number_from_every_stratum() -> None:
    """A rare stratum gets as many groups as a big one; a smaller one is taken whole."""
    result = sample(
        _recordings("big", 100) + _recordings("mid", 10) + _recordings("tiny", 3),
        _SAMPLE_BY_CUSTOMER,
    )

    by_label = {report.labels["customer"]: report for report in result.strata}
    assert [by_label[name].sampled_groups for name in ("big", "mid", "tiny")] == [5, 5, 3]
    assert [by_label[name].weight for name in ("big", "mid", "tiny")] == [20.0, 2.0, 1.0]
    assert [by_label[name].small for name in ("big", "mid", "tiny")] == [False, False, True]
    assert len(result.records) == 13


def test_sample_takes_whole_groups() -> None:
    """Every record of a drawn group is in the sample, and records are counted."""
    result = sample(_recordings("a", 20, chunks=3), _SAMPLE_BY_CUSTOMER)

    assert len(result.records) == 15
    assert result.strata[0].sampled_records == 15
    drawn = {record_id.rsplit("-", 1)[0] for record_id in result.records}
    assert len(drawn) == 5


def test_sample_is_independent_of_a_split_with_the_same_seed() -> None:
    """A sample is not just the split's holdout: draws of different kinds use their own order."""
    records = _recordings("a", 200)
    held = set(split(records, _BY_CUSTOMER).holdout)

    drawn = set(
        sample(records, _SAMPLE_BY_CUSTOMER.model_copy(update={"per_stratum": 100})).records
    )

    assert drawn != held


def test_sample_is_deterministic_and_round_trips_through_json() -> None:
    """The same seed draws the same groups; the result is stored as JSON unchanged."""
    records = _recordings("a", 30)

    first = sample(records, _SAMPLE_BY_CUSTOMER)

    assert set(sample(list(reversed(records)), _SAMPLE_BY_CUSTOMER).records) == set(first.records)
    assert type(first).model_validate_json(first.model_dump_json()) == first


def test_sample_plan_needs_a_positive_size() -> None:
    """`per_stratum` is required and at least one."""
    with pytest.raises(ValidationError, match="per_stratum"):
        SamplePlan()  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="per_stratum"):
        SamplePlan(per_stratum=0)


def test_keep_together_puts_a_duplicate_on_its_originals_side() -> None:
    """With `keep_together: [source_id]`, a copy never lands across the split from its original."""
    records = [
        _record(f"{name}-{item}", source_id=f"p{item}")
        for item in range(40)
        for name in ("orig", "dup")
    ]
    plan = SplitPlan(keep_together=["source_id"])

    result = split(records, plan)

    held = set(result.holdout)
    assert all((f"orig-{item}" in held) == (f"dup-{item}" in held) for item in range(40))
    assert result.strata[0].groups == 40


def test_keep_together_counts_joined_groups_once_in_a_sample() -> None:
    """A sample draws joined groups whole, and its report counts them as one group."""
    records = [_record(f"r{item}", speaker=f"s{item % 5}") for item in range(20)]
    plan = SamplePlan(per_stratum=2, keep_together=["speaker"])

    result = sample(records, plan)

    (report,) = result.strata
    assert (report.groups, report.sampled_groups, report.sampled_records) == (5, 2, 8)
    assert report.weight == 2.5
