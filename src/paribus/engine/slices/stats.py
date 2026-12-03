"""Slice rates, whole-group bootstrap intervals, multiple testing and overlaps.

Support includes every row, while symptom rates exclude unanswered rows. The z test is
the usual pooled two-proportion test on answered rows; unlike the bootstrap, it does not
adjust for within-group dependence. Bootstrap draws resample groups, retaining all rows
in each drawn group. Undefined lift draws are omitted from the interval.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from paribus.engine.slices.frame import Frame

type _Mask = NDArray[np.bool_]
type _Interval = tuple[float, float]


@dataclass(frozen=True)
class StatsConfig:
    """Settings for percentile group bootstrap intervals.

    Attributes:
        bootstrap: Number of resamples; zero disables the interval.
        seed: Seed for the NumPy random generator, restarted for each slice.
        alpha: Probability outside the central percentile interval.
    """

    bootstrap: int = 1000
    seed: int = 0
    alpha: float = 0.05

    def __post_init__(self) -> None:
        """Reject settings that cannot define a bootstrap.

        Raises:
            ValueError: If the bootstrap count, seed, or alpha is invalid.
        """
        if self.bootstrap < 0 or not 0 < self.alpha < 1 or self.seed < 0:
            raise ValueError("Invalid bootstrap settings")


@dataclass(frozen=True)
class SliceStats:
    """Statistics for a mask; undefined rates, lifts and intervals are None.

    Attributes:
        rows: Number of rows inside the slice, including unanswered rows.
        support: Fraction of all rows in the slice, or zero for an empty frame.
        answered_in: Number of answered rows inside.
        symptomatic_in: Number of symptomatic answered rows inside.
        rate_in: Symptom rate among answered rows inside.
        rate_out: Symptom rate among answered rows outside.
        lift: Inside rate divided by outside rate; None when the latter is zero.
        lift_ci: Percentile interval for lift, if enough draws are defined.
        p_value: Two-sided normal-approximation p-value, or one when undefined.
        q_value: BH-adjusted p-value, populated by `correct`.
    """

    rows: int
    support: float
    answered_in: int
    symptomatic_in: int
    rate_in: float | None
    rate_out: float | None
    lift: float | None
    lift_ci: _Interval | None
    p_value: float
    q_value: float | None = None


def check_mask(mask: _Mask, length: int) -> _Mask:
    """Validate a one-dimensional Boolean mask without silently coercing values.

    Args:
        mask: Boolean membership array.
        length: Expected number of rows.

    Returns:
        The validated mask.

    Raises:
        ValueError: If the mask is not a Boolean vector of the expected length.
    """
    result = np.asarray(mask)
    if result.dtype != np.bool_ or result.ndim != 1 or len(result) != length:
        raise ValueError("Mask must be a one-dimensional Boolean array of the frame length")
    return result


def _cells(frame: Frame, mask: _Mask) -> NDArray[np.int64]:
    """Count inside/outside positive/negative answers once per group.

    Args:
        frame: Rows with contiguous group codes and signal columns.
        mask: Slice membership for each row.

    Returns:
        Per-group counts in inside-positive, inside-negative, outside-positive,
        outside-negative order.
    """
    answered = frame.answered
    symptomatic = frame.symptomatic
    n_groups = frame.n_groups
    cells = np.zeros((n_groups, 4), dtype=np.int64)
    for column, selected in enumerate(
        (
            mask & answered & symptomatic,
            mask & answered & ~symptomatic,
            ~mask & answered & symptomatic,
            ~mask & answered & ~symptomatic,
        )
    ):
        cells[:, column] = np.bincount(frame.group_codes[selected], minlength=n_groups)
    return cells


def _estimates(cells: NDArray[np.int64]) -> tuple[float | None, float | None, float | None]:
    """Calculate rates and lift from four cell counts.

    Args:
        cells: Inside/outside positive/negative answer counts.

    Returns:
        Inside rate, outside rate, and lift, with None for undefined values.
    """
    inside_positive, inside_negative, outside_positive, outside_negative = map(int, cells)
    inside_n = inside_positive + inside_negative
    outside_n = outside_positive + outside_negative
    inside = inside_positive / inside_n if inside_n else None
    outside = outside_positive / outside_n if outside_n else None
    lift = inside / outside if inside is not None and outside is not None and outside > 0 else None
    return inside, outside, lift


def _test(cells: NDArray[np.int64]) -> float:
    """Calculate the two-sided pooled z-test p-value.

    Args:
        cells: Inside/outside positive/negative answer counts.

    Returns:
        The normal p-value, or one if either sample or the variance is zero.
    """
    a, b, c, d = map(int, cells)
    n_inside, n_outside = a + b, c + d
    if not n_inside or not n_outside:
        return 1.0
    pooled = (a + c) / (n_inside + n_outside)
    variance = pooled * (1 - pooled) * (1 / n_inside + 1 / n_outside)
    if not variance:
        return 1.0
    z = (a / n_inside - c / n_outside) / math.sqrt(variance)
    return math.erfc(abs(z) / math.sqrt(2))


def _interval(cells: NDArray[np.int64], config: StatsConfig) -> _Interval | None:
    """Resample precomputed group cells and take defined lift percentiles.

    Args:
        cells: Per-group counts of inside/outside positive/negative answers.
        config: Bootstrap count, seed, and significance level.

    Returns:
        The lift interval, or None if disabled or fewer than half the draws are defined.
    """
    if len(cells) < 2 or not config.bootstrap:
        return None
    rng = np.random.default_rng(config.seed)
    values: list[float] = []
    for _ in range(config.bootstrap):
        draw = rng.integers(0, len(cells), size=len(cells))
        lift = _estimates(cells[draw].sum(axis=0))[2]
        if lift is not None:
            values.append(lift)
    if len(values) * 2 < config.bootstrap:
        return None
    low, high = np.percentile(values, [config.alpha * 50, 100 - config.alpha * 50])
    return float(low), float(high)


def slice_stats(frame: Frame, mask: _Mask, config: StatsConfig) -> SliceStats:
    """Calculate slice statistics and whole-group bootstrap percentile intervals.

    Args:
        frame: Rows with answered and symptomatic masks and contiguous group codes.
        mask: Boolean membership for each row.
        config: Bootstrap settings.

    Returns:
        Counts, rates, test and intervals; undefined estimates are None.

    Raises:
        ValueError: If the mask is not Boolean and aligned with the frame.
    """
    row_count = len(frame.answered)
    mask = check_mask(mask, row_count)
    cells = _cells(frame, mask)
    totals = cells.sum(axis=0)
    inside, outside, lift = _estimates(totals)
    lift_ci = _interval(cells, config) if lift is not None else None
    size = int(mask.sum())
    return SliceStats(
        rows=size,
        support=size / row_count if row_count else 0.0,
        answered_in=int(totals[0] + totals[1]),
        symptomatic_in=int(totals[0]),
        rate_in=inside,
        rate_out=outside,
        lift=lift,
        lift_ci=lift_ci,
        p_value=_test(totals),
    )


def _adjust(p_values: Sequence[float], tried: int) -> list[float]:
    """Adjust observed p-values, counting unreported trials as p=1.

    Args:
        p_values: Observed p-values in their original order.
        tried: Total number of trials, including unreported trials.

    Returns:
        Adjusted p-values in their original order.

    Raises:
        ValueError: If tried is too small or any p-value is invalid.
    """
    if tried < len(p_values):
        raise ValueError("tried must include every supplied candidate")
    ranked = [(p, i) for i, p in enumerate(p_values)]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p, _ in ranked):
        raise ValueError("p-values must be finite and between 0 and 1")
    ranked.sort()
    adjusted = [1.0] * len(p_values)
    running = 1.0
    for rank in range(len(ranked), 0, -1):
        p, index = ranked[rank - 1]
        running = min(running, p * tried / rank)
        adjusted[index] = running
    return adjusted


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values using the Benjamini-Hochberg procedure.

    Args:
        p_values: Finite p-values in the range [0, 1].

    Returns:
        Adjusted p-values in the same order as the input.

    Raises:
        ValueError: If any p-value is invalid.
    """
    return _adjust(p_values, len(p_values))


def correct(stats: Sequence[SliceStats], tried: int | None = None) -> list[SliceStats]:
    """Return copies of statistics with BH q-values across all tried slices.

    Args:
        stats: Slice statistics with unadjusted p-values.
        tried: Total number tried; extra trials count as p=1. Defaults to len(stats).

    Returns:
        Copies in input order with q-values populated.

    Raises:
        ValueError: If tried is too small or a p-value is invalid.
    """
    q_values = _adjust([item.p_value for item in stats], len(stats) if tried is None else tried)
    return [replace(item, q_value=q) for item, q in zip(stats, q_values, strict=True)]


@dataclass(frozen=True, eq=False)
class OverlapMatrix:
    """Pairwise overlap measures in input order, with zeros for empty denominators.

    Attributes:
        jaccard: Intersection divided by union for each pair.
        containment: Intersection divided by the row mask's size, for each pair.
        shared_symptom: Jaccard similarity restricted to symptomatic rows.
    """

    jaccard: NDArray[np.float64]
    containment: NDArray[np.float64]
    shared_symptom: NDArray[np.float64]


def overlaps(masks: Sequence[_Mask], symptomatic: _Mask) -> OverlapMatrix:
    """Compute Jaccard, directional containment, and symptomatic Jaccard.

    Args:
        masks: Slice membership vectors in input order.
        symptomatic: Boolean vector indicating symptomatic rows.

    Returns:
        Pairwise matrices in input order, using zero for empty denominators.

    Raises:
        ValueError: If vectors are not one-dimensional, Boolean, and equally sized.
    """
    symptom_array = np.asarray(symptomatic)
    if symptom_array.ndim != 1 or symptom_array.dtype != np.bool_:
        raise ValueError("symptomatic must be a one-dimensional Boolean array")
    length = len(symptom_array)
    checked = [check_mask(mask, length) for mask in masks]
    count = len(checked)
    jaccard = np.zeros((count, count), dtype=np.float64)
    containment = np.zeros((count, count), dtype=np.float64)
    shared_symptom = np.zeros((count, count), dtype=np.float64)
    sizes = [int(mask.sum()) for mask in checked]
    symptom_masks = [mask & symptom_array for mask in checked]
    symptom_sizes = [int(mask.sum()) for mask in symptom_masks]
    for i in range(count):
        for j in range(i, count):
            intersection = int(np.count_nonzero(checked[i] & checked[j]))
            union = sizes[i] + sizes[j] - intersection
            jaccard[i, j] = jaccard[j, i] = intersection / union if union else 0.0
            containment[i, j] = intersection / sizes[i] if sizes[i] else 0.0
            containment[j, i] = intersection / sizes[j] if sizes[j] else 0.0
            symptom_intersection = int(np.count_nonzero(symptom_masks[i] & symptom_masks[j]))
            symptom_union = symptom_sizes[i] + symptom_sizes[j] - symptom_intersection
            similarity = symptom_intersection / symptom_union if symptom_union else 0.0
            shared_symptom[i, j] = shared_symptom[j, i] = similarity
    return OverlapMatrix(jaccard, containment, shared_symptom)


def select_distinct(masks: Sequence[_Mask], max_jaccard: float) -> list[int]:
    """Greedily retain indices whose Jaccard is at most the threshold.

    Args:
        masks: Slice membership vectors in priority order.
        max_jaccard: Maximum similarity to each previously retained mask.

    Returns:
        Indices of retained masks, in input order.

    Raises:
        ValueError: If the threshold is not in [0, 1] or masks are invalid.
    """
    if not 0 <= max_jaccard <= 1:
        raise ValueError("max_jaccard must be between 0 and 1")
    length = np.asarray(masks[0]).size if masks else 0
    checked = [check_mask(mask, length) for mask in masks]
    sizes = [int(mask.sum()) for mask in checked]
    selected: list[int] = []
    for i, mask in enumerate(checked):
        for j in selected:
            intersection = int(np.count_nonzero(mask & checked[j]))
            union = sizes[i] + sizes[j] - intersection
            if union and intersection / union > max_jaccard:
                break
        else:
            selected.append(i)
    return selected
