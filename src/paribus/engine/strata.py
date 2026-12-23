"""Strata: which part of the traffic a record belongs to, for sampling and splits.

Real traffic depends on the customer, the region, the codec, how much speech a clip
has; a random sample hides the strata where an estimate is badly wrong (architecture
section 1, "What counts as evidence"). A stratum is a record's labels on a few axes, one
label per `Stratifier`: `("customer-a", "[0.1, 0.5)")` for customer x speech-ratio bin.

Axes come from YAML through a registry, like every other component: `meta` takes a
category from `record.meta`, `bins` cuts a number (from `meta` or from computed
features) at fixed edges or at quantiles of the data. Your own axis types are registered with
`register_stratifier`.

Sampling and splits work on groups, not records: all records cut from one recording
share a `group_id`, and putting them on both sides of a split would leak. Records of
different recordings can leak too: a byte-identical duplicate, the same phrase in several
conditions, one customer's or one speaker's calls. `keep_together` names `meta` keys
that join such records into one unit, drawn whole like a group. A unit's stratum is the
one most of its records have; `group_strata` says when they disagree.
"""

import math
import statistics
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from paribus.engine.registry import Registry
from paribus.engine.types import MetaValue, SampleRecord

# A record's labels, one per axis, in the order the axes are configured.
type Stratum = tuple[str, ...]
# Computed feature values of each record, by record id, then by feature name.
type FeatureValues = Mapping[str, Mapping[str, MetaValue]]

# The label of a record that has no value on an axis. It is a stratum of its own, not a
# dropped record: records without metadata are part of the traffic too.
MISSING = "(missing)"


class Stratifier(Protocol):
    """One axis of a stratum: it gives every record a label on that axis."""

    @property
    def name(self) -> str:
        """Return the axis name shown in reports, e.g. `customer` or `speech_ratio`."""
        ...

    def label(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> str:
        """Return the record's label on this axis; `features` are the record's own."""
        ...


@runtime_checkable
class Fitted(Protocol):
    """An axis whose labels depend on the data (e.g. quantile bins), so it is fitted first."""

    def fit(self, records: Sequence[SampleRecord], features: FeatureValues) -> None:
        """Learn the axis from all records before any of them is labelled."""
        ...


class StratifierConfig(BaseModel):
    """Settings every axis has: its type. Unknown keys are an error, as everywhere."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str


class MetaConfig(StratifierConfig):
    """A category taken as it is from the record's metadata.

    Attributes:
        key: The `meta` key, e.g. `customer`, `region`, `codec`.
    """

    type: Literal["meta"] = "meta"
    key: str = Field(min_length=1)


class BinsConfig(StratifierConfig):
    """A number cut into bins at fixed edges or at quantiles of the data.

    Attributes:
        key: The name of the value, e.g. `speech_ratio` or `duration`.
        source: Where the value is: in computed features or in the record's `meta`.
        edges: Strictly increasing bin edges; `[0.1, 0.5]` gives the bins `< 0.1`,
            `[0.1, 0.5)` and `>= 0.5`. Exactly one of `edges` and `quantiles` is set.
        quantiles: Cut into this many bins of about equal size; the edges are computed
            from the groups' values when the axis is fitted (see `Fitted`), and the bin
            labels show them.
    """

    type: Literal["bins"] = "bins"
    key: str = Field(min_length=1)
    source: Literal["feature", "meta"] = "feature"
    edges: list[float] | None = Field(default=None, min_length=1)
    quantiles: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def _increasing(self) -> Self:
        """Require exactly one of `edges` and `quantiles`; edges finite and increasing."""
        if (self.edges is None) == (self.quantiles is None):
            raise ValueError("bins takes exactly one of `edges` and `quantiles`")
        if self.edges is None:
            return self
        if not all(math.isfinite(edge) for edge in self.edges):
            raise ValueError(f"edges must be finite numbers, got {self.edges}")
        if any(low >= high for low, high in pairwise(self.edges)):
            raise ValueError(f"edges must be strictly increasing, got {self.edges}")
        return self


class MetaStratifier:
    """Labels a record with its metadata value under one key, `(missing)` if absent."""

    def __init__(self, config: MetaConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the metadata key."""
        return self.config.key

    def label(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> str:
        """Return the metadata value as text; features are not used by this axis."""
        value = record.meta.get(self.config.key)
        return MISSING if value is None else str(value)


class BinsStratifier:
    """Labels a record with the bin its value falls in, `(missing)` if it has none.

    With fixed `edges` the bins are known at once. With `quantiles` they are known after
    `fit`, which `group_strata` calls; labelling before that is an error.
    """

    def __init__(self, config: BinsConfig) -> None:
        """Keep the config; fixed edges give their labels now, quantiles wait for `fit`."""
        self.config = config
        self._edges: list[float] | None = None
        self._labels: list[str] = []
        if config.edges is not None:
            self._set_edges(config.edges)

    @property
    def name(self) -> str:
        """Return the value's name."""
        return self.config.key

    def fit(self, records: Sequence[SampleRecord], features: FeatureValues) -> None:
        """Compute the quantile edges from one value per group; fixed edges stay as they are.

        A group's value is the mean of its records' values, so a recording cut into many
        chunks counts once, like it does in sampling. Equal quantiles (many zeros) are
        merged, so there can be fewer bins than asked. The result is deterministic.

        Raises:
            ValueError: If fewer than two groups have a value, or a value is not a number.
        """
        if self.config.quantiles is None:
            return
        by_group: dict[str, list[float]] = defaultdict(list)
        for record in records:
            value = self._value(record, features.get(record.id, {}))
            if value is not None:
                by_group[group_key(record)].append(value)
        values = [statistics.fmean(group) for group in by_group.values()]
        if len(values) < 2:
            raise ValueError(
                f"{self.config.key!r}: quantiles need values in at least 2 groups, "
                f"got {len(values)}"
            )
        cuts = statistics.quantiles(values, n=self.config.quantiles, method="inclusive")
        self._set_edges(sorted(set(cuts)))

    def label(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> str:
        """Return the label of the value's bin; NaN counts as missing.

        Raises:
            ValueError: If the value is not a number (text, or a bool), which means the
                key points at the wrong column.
            RuntimeError: If the axis uses quantiles and has not been fitted.
        """
        if self._edges is None:
            raise RuntimeError(f"{self.config.key!r}: quantile bins are not fitted yet")
        value = self._value(record, features)
        if value is None:
            return MISSING
        return self._labels[bisect_right(self._edges, value)]

    def _set_edges(self, edges: list[float]) -> None:
        """Store the edges and the label of every bin."""
        self._edges = edges
        self._labels = _bin_labels(edges)

    def _value(self, record: SampleRecord, features: Mapping[str, MetaValue]) -> float | None:
        """Return the record's number, or None if it has none or it is NaN.

        Raises:
            ValueError: If the value is not a number.
        """
        source = features if self.config.source == "feature" else record.meta
        value = source.get(self.config.key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(
                f"record {record.id!r}: {self.config.source} {self.config.key!r} "
                f"must be a number to be binned, got {value!r}"
            )
        return None if math.isnan(value) else float(value)


def _bin_labels(edges: Sequence[float]) -> list[str]:
    """Return one label per bin, the bin below the first edge first.

    Bins include their lower edge, so `bisect_right(edges, value)` is the bin's index.
    """
    inner = [f"[{low:g}, {high:g})" for low, high in pairwise(edges)]
    return [f"< {edges[0]:g}", *inner, f">= {edges[-1]:g}"]


# Axis types by the `type` key of their config.
STRATIFIERS: Registry[StratifierConfig, Stratifier] = Registry("stratifier")


def register_stratifier[C: StratifierConfig](
    stratifier_type: str, config_cls: type[C], factory: Callable[[C], Stratifier]
) -> None:
    """Make `stratifier_type` buildable by `build_stratifier`; once per type.

    Raises:
        ValueError: If `stratifier_type` is already registered.
    """
    STRATIFIERS.register(stratifier_type, config_cls, factory)


def build_stratifier(raw: Mapping[str, Any]) -> Stratifier:
    """Build an axis from its YAML settings, validated by the config class of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return STRATIFIERS.build(raw)


register_stratifier("meta", MetaConfig, MetaStratifier)
register_stratifier("bins", BinsConfig, BinsStratifier)


@dataclass(frozen=True)
class Group:
    """The records of one unit, drawn whole, and the stratum it is sampled in.

    A unit is one group (see `group_key`), or several joined by `keep_together`.

    Attributes:
        key: `group:<group_id>`, or `record:<id>` for a record without a group, so a
            group id and a record id that happen to be equal never merge. A unit of
            several groups takes the smallest of their keys, so the key does not depend
            on the order of the records.
        records: Ids of the group's records, in input order.
        stratum: The stratum most of the records have; on a tie, the first in sort order.
        mixed: True if the records do not all have that stratum (e.g. chunks of one
            recording in different speech-ratio bins); reports count such groups.
    """

    key: str
    records: tuple[str, ...]
    stratum: Stratum
    mixed: bool


def group_key(record: SampleRecord) -> str:
    """Return the key of the group a record belongs to (see `Group.key`)."""
    return f"group:{record.group_id}" if record.group_id is not None else f"record:{record.id}"


def group_strata(
    records: Iterable[SampleRecord],
    stratifiers: Sequence[Stratifier],
    features: FeatureValues | None = None,
    keep_together: Sequence[str] = (),
) -> list[Group]:
    """Collect records into units and give every unit its stratum.

    With no stratifiers every unit is in the one stratum `()`. Units come in the order
    their first record does.

    Args:
        records: The records to stratify.
        stratifiers: The axes, in the order their labels appear in a stratum.
        features: Computed feature values by record id; a record that is not in it has
            no features, so a feature axis labels it `(missing)`.
        keep_together: `meta` keys; records with the same value of any of them are one
            unit, and so is everything joined to them in a chain (see `unit_keys`).

    Raises:
        ValueError: If two records share an id, or a binned value is not a number.
    """
    records = list(records)
    features = features or {}
    for axis in stratifiers:
        if isinstance(axis, Fitted):
            axis.fit(records, features)
    units = unit_keys(records, keep_together)
    members: dict[str, list[tuple[str, Stratum]]] = {}
    seen: set[str] = set()
    for record in records:
        if record.id in seen:
            raise ValueError(f"record id {record.id!r} appears twice")
        seen.add(record.id)
        own = features.get(record.id, {})
        stratum = tuple(axis.label(record, own) for axis in stratifiers)
        members.setdefault(units[group_key(record)], []).append((record.id, stratum))
    return [_group(key, pairs) for key, pairs in members.items()]


def unit_keys(records: Iterable[SampleRecord], keep_together: Sequence[str]) -> dict[str, str]:
    """Map every group key to the key of the unit it is drawn in.

    Two groups are one unit when a record of one and a record of the other have the
    same value of a `keep_together` key, or when a chain of such links joins them
    (a duplicate of a phrase whose speaker also has other phrases). A record without
    the key is linked by it to nothing. Values are compared as text, so
    a customer `7` and `"7"` are one customer.

    Args:
        records: The records whose groups are joined.
        keep_together: The `meta` keys that link records.

    Returns:
        For every group key, the smallest group key of its unit.
    """
    parent: dict[str, str] = {}
    for record in records:
        group = group_key(record)
        parent.setdefault(group, group)
        for key in keep_together:
            value = record.meta.get(key)
            if value is not None:
                _join(parent, group, f"meta:{key}={value}")
    return {group: _root(parent, group) for group in parent if not group.startswith("meta:")}


def _root(parent: dict[str, str], node: str) -> str:
    """Return the root of a node's set, pointing the nodes on the way at it (union-find).

    Args:
        parent: Every node's parent; a root is its own parent.
        node: A node already in `parent`.
    """
    root = node
    while parent[root] != root:
        root = parent[root]
    while parent[node] != root:
        parent[node], node = root, parent[node]
    return root


def _join(parent: dict[str, str], first: str, second: str) -> None:
    """Merge the sets of two nodes, adding the second if it is new.

    The root of the merged set is the smaller of the two roots, preferring a group
    key over a `meta:` link node, so a unit's root is always its smallest group key.

    Args:
        parent: Every node's parent; a root is its own parent.
        first: A node already in `parent`.
        second: Any node; a new one starts as its own set.
    """
    parent.setdefault(second, second)
    a, b = _root(parent, first), _root(parent, second)
    if a != b:
        low, high = sorted((a, b), key=lambda node: (node.startswith("meta:"), node))
        parent[high] = low


def _group(key: str, pairs: Sequence[tuple[str, Stratum]]) -> Group:
    """Build a group from its (record id, stratum) pairs, picking the majority stratum."""
    counts = Counter(stratum for _, stratum in pairs)
    majority = min(counts, key=lambda stratum: (-counts[stratum], stratum))
    return Group(
        key=key,
        records=tuple(record_id for record_id, _ in pairs),
        stratum=majority,
        mixed=len(counts) > 1,
    )
