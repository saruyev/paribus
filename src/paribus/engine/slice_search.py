"""Build observation frames and rank slice proposals with statistics and impact.

Hypotheses, tree leaves, and threshold scans share one correction and selection
pipeline; only reported slices receive bootstrap intervals.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paribus.engine.features import FeatureRow, FeatureSpec, FeatureValue
from paribus.engine.impact import SliceImpact, slice_impact
from paribus.engine.signals import SignalRow
from paribus.engine.slices import (
    Constraints,
    Frame,
    Observation,
    OverlapMatrix,
    Slice,
    SliceStats,
    StatsConfig,
    correct,
    fit_tree,
    overlaps,
    scan_thresholds,
    select_distinct,
    slice_stats,
)

type _RowId = tuple[str, int | None]
type _Source = Literal["hypothesis", "scan", "tree"]
type _Mask = NDArray[np.bool_]

_DEFAULT_CONSTRAINTS = Constraints()
_DEFAULT_CONFIG = StatsConfig()


@dataclass(frozen=True)
class RowCost:
    """What one row cost to process; None means not measured.

    Attributes:
        audio_s: Audio duration in seconds, if measured.
        cost: Monetary cost, if measured.
        wall_s: Processing time in seconds, if measured.
    """

    audio_s: float | None = None
    cost: float | None = None
    wall_s: float | None = None


@dataclass(frozen=True)
class FrameInputs:
    """Declarations and row metadata needed to build a frame.

    Attributes:
        specs: Feature declarations from all packs, concatenated.
        signal: Name of the signal whose flag is the symptom.
        groups: Record IDs mapped to strata group keys.
        costs: Row keys (``record_id#channel`` or ``record_id#all``) mapped to
            measured costs; absent entries are unmeasured.
    """

    specs: Sequence[FeatureSpec]
    signal: str
    groups: Mapping[str, str]
    costs: Mapping[str, RowCost] = field(default_factory=dict)


def _row_key(row_id: _RowId) -> str:
    """Format a record and channel as the key used by observations and costs.

    Args:
        row_id: Record ID and optional channel.

    Returns:
        The record/channel key, using ``all`` for a mixed-channel row.
    """
    record_id, channel = row_id
    return f"{record_id}#{channel if channel is not None else 'all'}"


def _merge_features(rows: Sequence[FeatureRow]) -> dict[_RowId, dict[str, FeatureValue]]:
    """Merge pack values per row in order of first appearance.

    Args:
        rows: Feature rows from all packs.

    Returns:
        Feature dictionaries indexed by record and channel.

    Raises:
        ValueError: If a feature is supplied more than once for a row.
    """
    merged: dict[_RowId, dict[str, FeatureValue]] = {}
    for row in rows:
        row_id = (row.record_id, row.channel)
        values = merged.setdefault(row_id, {})
        repeated = values.keys() & row.values.keys()
        if repeated:
            raise ValueError(f"duplicate features for row {_row_key(row_id)!r}: {sorted(repeated)}")
        values.update(row.values)
    return merged


def build_frame(
    feature_rows: Sequence[FeatureRow], signal_rows: Sequence[SignalRow], inputs: FrameInputs
) -> Frame:
    """Merge pack features, signal answers, groups and costs into one frame.

    Row order follows first appearance in the feature rows. A missing signal row
    or a signal without an answer gives the observation a None symptom.

    Args:
        feature_rows: Per-pack feature values, keyed by record and channel.
        signal_rows: Signal answers, including the selected signal's rows.
        inputs: Feature declarations, selected signal, groups and optional costs.

    Returns:
        A frame with one observation for each distinct feature row key.

    Raises:
        ValueError: If feature rows are empty, a feature is repeated on a row,
            a group is missing, the signal name is unknown, or frame validation fails.
    """
    if not feature_rows:
        raise ValueError("feature rows must not be empty")
    answers = [row for row in signal_rows if row.signal == inputs.signal]
    if not answers:
        raise ValueError(f"unknown signal: {inputs.signal!r}")
    flags = {(row.record_id, row.channel): row.flag for row in answers}
    observations: list[Observation] = []
    for row_id, values in _merge_features(feature_rows).items():
        record_id, _ = row_id
        if record_id not in inputs.groups:
            raise ValueError(f"missing group for record: {record_id!r}")
        key = _row_key(row_id)
        cost = inputs.costs.get(key, RowCost())
        observations.append(
            Observation(
                key,
                inputs.groups[record_id],
                values,
                flags.get(row_id),
                cost.audio_s,
                cost.cost,
                cost.wall_s,
            )
        )
    return Frame(observations, inputs.specs)


@dataclass(frozen=True)
class SliceResult:
    """One reported slice and its source, statistics and impact.

    Attributes:
        slice: The slice rule.
        source: Candidate source: hypothesis, scan or tree.
        stats: Corrected statistics and bootstrap interval.
        impact: Traffic, symptom and measured resource impact.
    """

    slice: Slice
    source: Literal["hypothesis", "scan", "tree"]
    stats: SliceStats
    impact: SliceImpact


@dataclass(frozen=True, eq=False)
class SearchResult:
    """Ranked slices, their overlaps and the number of rows and trials.

    Attributes:
        slices: Reported slices in rank order, best first.
        overlaps: Pairwise overlaps in the same order as slices.
        n_tried: Number of distinct candidates used for multiple-testing correction.
        n_rows: Number of rows in the frame.
    """

    slices: list[SliceResult]
    overlaps: OverlapMatrix
    n_tried: int
    n_rows: int


@dataclass(frozen=True, eq=False)
class _Candidate:
    """A proposed rule with its source, cached mask and screening statistics.

    Attributes:
        slice: Proposed rule.
        source: Origin of the first matching description.
        mask: Membership vector aligned to the frame.
        stats: Screening statistics, possibly corrected.
    """

    slice: Slice
    source: _Source
    mask: _Mask
    stats: SliceStats


def _candidates(
    frame: Frame, hypotheses: Sequence[Slice], constraints: Constraints, config: StatsConfig
) -> list[_Candidate]:
    """Deduplicate and screen proposals in source priority order.

    Args:
        frame: Rows to evaluate.
        hypotheses: Agent-proposed rules.
        constraints: Limits on generated candidates.
        config: Statistics settings, with bootstrap disabled for screening.

    Returns:
        Distinct screened candidates in source priority order.
    """
    sources: tuple[tuple[_Source, Sequence[Slice]], ...] = (
        ("hypothesis", hypotheses),
        ("tree", fit_tree(frame, constraints)),
        ("scan", scan_thresholds(frame, constraints)),
    )
    seen: set[str] = set()
    result: list[_Candidate] = []
    screening = replace(config, bootstrap=0)
    for source, rules in sources:
        for rule in rules:
            description = rule.describe()
            if description in seen:
                continue
            seen.add(description)
            mask = rule.mask(frame)
            result.append(_Candidate(rule, source, mask, slice_stats(frame, mask, screening)))
    return result


def _eligible(candidate: _Candidate, constraints: Constraints) -> bool:
    """Determine whether a screened candidate is eligible for correction.

    Args:
        candidate: Candidate and its screening statistics.
        constraints: Minimum support and symptomatic count.

    Returns:
        True for every hypothesis and for sufficiently supported enriched candidates.
    """
    stats = candidate.stats
    return candidate.source == "hypothesis" or (
        stats.rows >= constraints.min_rows
        and stats.symptomatic_in >= constraints.min_symptomatic
        and stats.rate_in is not None
        and stats.rate_out is not None
        and stats.rate_in > stats.rate_out
    )


def _rank(candidate: _Candidate) -> tuple[float, float, str]:
    """Return the ascending rank key for a corrected candidate.

    Args:
        candidate: Candidate with a corrected screening statistic.

    Returns:
        Q-value, negative inside rate, and description for deterministic ties.
    """
    q_value = candidate.stats.q_value
    assert q_value is not None
    return q_value, -(candidate.stats.rate_in or 0.0), candidate.slice.describe()


def _select(candidates: list[_Candidate], constraints: Constraints) -> list[_Candidate]:
    """Keep every hypothesis and greedily choose distinct non-hypotheses.

    Args:
        candidates: Eligible, corrected candidates in rank order.
        constraints: Overlap threshold and non-hypothesis limit.

    Returns:
        All hypotheses and up to the configured number of distinct other candidates.
    """
    hypotheses = [candidate for candidate in candidates if candidate.source == "hypothesis"]
    others = [
        candidate
        for candidate in candidates
        if candidate.source != "hypothesis"
        and all(
            len(select_distinct([hypothesis.mask, candidate.mask], constraints.max_jaccard)) == 2
            for hypothesis in hypotheses
        )
    ]
    indices = select_distinct([candidate.mask for candidate in others], constraints.max_jaccard)
    return hypotheses + [others[index] for index in indices[: constraints.max_slices]]


def search_slices(
    frame: Frame,
    hypotheses: Sequence[Slice] = (),
    constraints: Constraints = _DEFAULT_CONSTRAINTS,
    config: StatsConfig = _DEFAULT_CONFIG,
) -> SearchResult:
    """Rank hypotheses, tree leaves and threshold scans with corrected statistics.

    All distinct candidates count toward BH correction, even when screened out.
    Hypotheses are always retained; other slices must be enriched and distinct.
    Bootstrap intervals are calculated only for reported slices.

    Args:
        frame: Feature values, signal answers, groups and impact measures.
        hypotheses: Agent-proposed rules, kept even when not enriched.
        constraints: Candidate, support, overlap and result limits.
        config: Seeded bootstrap settings for the final statistics.

    Returns:
        Ranked slice results, their overlaps, the number tried and frame size.

    Raises:
        ValueError: If a hypothesis is incompatible with the frame.
    """
    candidates = _candidates(frame, hypotheses, constraints, config)
    eligible = [candidate for candidate in candidates if _eligible(candidate, constraints)]
    adjusted = correct([candidate.stats for candidate in eligible], tried=len(candidates))
    ranked = sorted(
        (
            replace(candidate, stats=stats)
            for candidate, stats in zip(eligible, adjusted, strict=True)
        ),
        key=_rank,
    )
    kept = sorted(_select(ranked, constraints), key=_rank)
    results = [
        SliceResult(
            candidate.slice,
            candidate.source,
            replace(slice_stats(frame, candidate.mask, config), q_value=candidate.stats.q_value),
            slice_impact(frame, candidate.mask),
        )
        for candidate in kept
    ]
    return SearchResult(
        results,
        overlaps([candidate.mask for candidate in kept], frame.symptomatic),
        len(candidates),
        len(frame),
    )
