"""Held-out splits and samples of real records, drawn per stratum and by whole groups.

A split puts every group (the pieces of one recording, or a lone record, or the groups
a plan's `keep_together` joins) wholly on one side: `explore`, where slices are searched
for, or `holdout`, where fixes are tested on data the search never saw (architecture
section 8). Nothing is cut inside a record or a group; a split only decides which whole
groups go where.

A sample takes a fixed number of groups from every stratum, for profiling or labelling
on a budget, and says how many groups each sampled one stands for, so an estimate can
be weighted back to the traffic.

Which groups are drawn is decided by no property of the data: inside each stratum,
groups are ordered by `sha256(purpose, seed, group key)` and the first ones are taken.
That order is random-looking but reproducible, and a group's place in it depends only on
the seed and its own key. Adding one group to a stratum moves at most one old group to
the other side of a split; adding many moves a few (in a simulation, 40 groups grown to
80 moved about one), where a reshuffle would move half of them.
"""

import hashlib
import math
from collections.abc import Iterable, Sequence
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from paribus.engine.strata import (
    FeatureValues,
    Group,
    Stratifier,
    Stratum,
    build_stratifier,
    group_strata,
)
from paribus.engine.types import SampleRecord

# Draw purposes, mixed into every group's rank so different draws are independent.
_SPLIT = "split"
_SAMPLE = "sample"


class _Frozen(BaseModel):
    """Base of the plans and results here: immutable, unknown fields are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class _StratifiedPlan(_Frozen):
    """What every draw has: the stratum axes, a seed and the small-stratum threshold.

    Attributes:
        strata: The stratum axes, each as its YAML settings (`{type: meta, key: customer}`);
            none means one stratum for everything.
        seed: Changes which groups are drawn; the same seed always draws the same ones.
        min_groups: A stratum with fewer groups than this is flagged `small` in reports:
            an estimate on it is too noisy to act on alone.
        keep_together: `meta` keys whose records must be drawn together, besides the
            records of one group: `[customer]` keeps a customer's recordings on one
            side of a split, `[source_id]` a test set's duplicates with their originals.
            Groups joined this way count as one group in every report.
    """

    strata: list[dict[str, Any]] = Field(default_factory=list)
    seed: int = 0
    min_groups: int = Field(default=30, ge=1)
    keep_together: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid_axes(self) -> Self:
        """Build every axis once, so a bad axis fails when the plan is read, not later."""
        axis_names(self.stratifiers())
        return self

    def stratifiers(self) -> list[Stratifier]:
        """Build the axes from their settings.

        Raises:
            ValueError: If an axis type is missing or not registered.
            ValidationError: If an axis's settings do not match its type.
        """
        return [build_stratifier(raw) for raw in self.strata]


class SplitPlan(_StratifiedPlan):
    """How to split records into explore and holdout, as written in YAML.

    Attributes:
        holdout: Share of each stratum's groups that goes to the holdout.
    """

    holdout: float = Field(default=0.5, gt=0, lt=1)


class StratumSplit(_Frozen):
    """How one stratum was split: sizes on each side and warnings.

    Attributes:
        labels: The stratum's label on each axis, by axis name.
        groups: Groups in the stratum, both sides together.
        records: Records in those groups.
        holdout_groups: Groups that went to the holdout.
        holdout_records: Records in those groups.
        mixed_groups: Groups whose records do not all have this stratum.
        small: True if the stratum has fewer groups than the plan's `min_groups`.
    """

    labels: dict[str, str]
    groups: int
    records: int
    holdout_groups: int
    holdout_records: int
    mixed_groups: int
    small: bool


class Split(_Frozen):
    """Record ids on each side of a split, and how every stratum was split.

    Attributes:
        plan: The plan that made it, so the split can be made again.
        explore: Ids of the records where slices are searched for, in input order.
        holdout: Ids of the records where fixes are tested, in input order.
        strata: One entry per stratum, in sort order of the labels.
    """

    plan: SplitPlan
    explore: list[str]
    holdout: list[str]
    strata: list[StratumSplit]


def split(
    records: Iterable[SampleRecord], plan: SplitPlan, features: FeatureValues | None = None
) -> Split:
    """Split records into explore and holdout, per stratum and by whole groups.

    Args:
        records: The records to split.
        plan: Axes, holdout share, seed and the small-stratum threshold.
        features: Computed feature values by record id, for feature axes.

    Raises:
        ValueError: If two records share an id, or a binned value is not a number.
    """
    stratifiers = plan.stratifiers()
    groups = group_strata(records, stratifiers, features, plan.keep_together)
    names = axis_names(stratifiers)
    held: set[str] = set()
    reports = []
    for stratum, members in by_stratum(groups).items():
        ranked = ranked_groups(members, plan.seed, _SPLIT)
        chosen = ranked[: holdout_count(len(ranked), plan.holdout)]
        held.update(group.key for group in chosen)
        reports.append(_split_report(names, stratum, members, chosen, plan.min_groups))
    explore, holdout = _sides(groups, held)
    return Split(plan=plan, explore=explore, holdout=holdout, strata=reports)


def axis_names(stratifiers: Sequence[Stratifier]) -> list[str]:
    """Return the axes' names, which label strata in reports.

    Raises:
        ValueError: If two axes share a name, so their labels would overwrite each other.
    """
    names = [axis.name for axis in stratifiers]
    if len(set(names)) != len(names):
        raise ValueError(f"stratum axes must have different names, got {names}")
    return names


def by_stratum(groups: Iterable[Group]) -> dict[Stratum, list[Group]]:
    """Collect groups by stratum, strata in sort order so reports are stable."""
    collected: dict[Stratum, list[Group]] = {}
    for group in groups:
        collected.setdefault(group.stratum, []).append(group)
    return dict(sorted(collected.items()))


def ranked_groups(groups: Iterable[Group], seed: int, purpose: str) -> list[Group]:
    """Return the groups in draw order, the same for any input order.

    The order is by `sha256(purpose, seed, key)`. `purpose` keeps draws of different
    kinds independent: a sample with the same seed as a split does not simply take the
    split's holdout groups.
    """
    return sorted(groups, key=lambda group: _rank(purpose, seed, group.key))


def _rank(purpose: str, seed: int, key: str) -> str:
    """Return a group's place in a draw order; it depends only on its arguments."""
    return hashlib.sha256(f"{purpose}\0{seed}\0{key}".encode()).hexdigest()


def holdout_count(groups: int, share: float) -> int:
    """Return how many of a stratum's groups go to the holdout.

    `share` of them, rounded half up, but at least one on each side when there are two
    or more; a lone group stays in explore, where it can still show a slice.
    """
    if groups < 2:
        return 0
    return min(max(math.floor(groups * share + 0.5), 1), groups - 1)


def _split_report(
    names: Sequence[str],
    stratum: Stratum,
    members: Sequence[Group],
    chosen: Sequence[Group],
    min_groups: int,
) -> StratumSplit:
    """Summarize how one stratum was split."""
    return StratumSplit(
        labels=dict(zip(names, stratum, strict=True)),
        groups=len(members),
        records=sum(len(group.records) for group in members),
        holdout_groups=len(chosen),
        holdout_records=sum(len(group.records) for group in chosen),
        mixed_groups=sum(group.mixed for group in members),
        small=len(members) < min_groups,
    )


def _sides(groups: Iterable[Group], chosen: set[str]) -> tuple[list[str], list[str]]:
    """Return the record ids of the other groups and of the chosen ones, in input order."""
    rest: list[str] = []
    taken: list[str] = []
    for group in groups:
        (taken if group.key in chosen else rest).extend(group.records)
    return rest, taken


class SamplePlan(_StratifiedPlan):
    """How many groups to draw from every stratum, as written in YAML.

    Attributes:
        per_stratum: Groups drawn from each stratum; a smaller stratum is taken whole.
            The same number everywhere, so a rare stratum is not drowned by a big one.
    """

    per_stratum: int = Field(ge=1)


class StratumSample(_Frozen):
    """What was drawn from one stratum and how much of the traffic it stands for.

    Attributes:
        labels: The stratum's label on each axis, by axis name.
        groups: Groups in the stratum.
        records: Records in those groups.
        sampled_groups: Groups drawn.
        sampled_records: Records in the drawn groups.
        weight: Groups each drawn group stands for (`groups / sampled_groups`); weight
            a per-group estimate by it to get the share of the whole traffic.
        mixed_groups: Groups in the stratum whose records do not all have this stratum.
        small: True if fewer groups than the plan's `min_groups` were drawn: an
            estimate from them is too noisy to act on alone.
    """

    labels: dict[str, str]
    groups: int
    records: int
    sampled_groups: int
    sampled_records: int
    weight: float
    mixed_groups: int
    small: bool


class Sample(_Frozen):
    """Record ids drawn per stratum, and what every stratum's draw stands for.

    Attributes:
        plan: The plan that drew it, so the sample can be drawn again.
        records: Ids of the drawn records, in input order.
        strata: One entry per stratum, in sort order of the labels.
    """

    plan: SamplePlan
    records: list[str]
    strata: list[StratumSample]


def sample(
    records: Iterable[SampleRecord], plan: SamplePlan, features: FeatureValues | None = None
) -> Sample:
    """Draw `per_stratum` whole groups from every stratum.

    To draw only from one side of a split, pass only that side's records.

    Args:
        records: The records to draw from.
        plan: Axes, groups per stratum, seed and the small-stratum threshold.
        features: Computed feature values by record id, for feature axes.

    Raises:
        ValueError: If two records share an id, or a binned value is not a number.
    """
    stratifiers = plan.stratifiers()
    groups = group_strata(records, stratifiers, features, plan.keep_together)
    names = axis_names(stratifiers)
    drawn: set[str] = set()
    reports = []
    for stratum, members in by_stratum(groups).items():
        chosen = ranked_groups(members, plan.seed, _SAMPLE)[: plan.per_stratum]
        drawn.update(group.key for group in chosen)
        reports.append(_sample_report(names, stratum, members, chosen, plan.min_groups))
    _, taken = _sides(groups, drawn)
    return Sample(plan=plan, records=taken, strata=reports)


def _sample_report(
    names: Sequence[str],
    stratum: Stratum,
    members: Sequence[Group],
    chosen: Sequence[Group],
    min_groups: int,
) -> StratumSample:
    """Summarize what was drawn from one stratum; `chosen` is never empty."""
    return StratumSample(
        labels=dict(zip(names, stratum, strict=True)),
        groups=len(members),
        records=sum(len(group.records) for group in members),
        sampled_groups=len(chosen),
        sampled_records=sum(len(group.records) for group in chosen),
        weight=len(members) / len(chosen),
        mixed_groups=sum(group.mixed for group in members),
        small=len(chosen) < min_groups,
    )
