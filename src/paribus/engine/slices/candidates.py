"""Propose single-feature slice rules without evaluating their outcomes."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from paribus.engine.slices.frame import Frame
from paribus.engine.slices.rules import Condition, Slice


@dataclass(frozen=True)
class Constraints:
    """Limits of one slice search, including limits for subsequent selection.

    Attributes:
        min_rows: Fewest rows (tree: answered rows) a slice or a leaf may have. Default 30.
        min_symptomatic: Fewest symptomatic rows inside a slice to keep it. Default 5.
        max_depth: Deepest tree, from one to three. Default 3.
        quantiles: Number of quantile bins for numeric cut points. Default 20.
        max_categories: Maximum number of distinct values in a scanned categorical feature.
            Default 30.
        max_slices: Most slices a search reports, excluding hypotheses. Default 20.
        max_jaccard: Maximum Jaccard overlap between two reported slices. Default 0.8.
    """

    min_rows: int = 30
    min_symptomatic: int = 5
    max_depth: int = 3
    quantiles: int = 20
    max_categories: int = 30
    max_slices: int = 20
    max_jaccard: float = 0.8

    def __post_init__(self) -> None:
        """Validate the ranges of all search limits.

        Raises:
            ValueError: If any limit is outside its permitted range.
        """
        if self.min_rows < 1 or self.min_symptomatic < 0:
            raise ValueError("invalid minimum row count")
        if not 1 <= self.max_depth <= 3 or self.quantiles < 2:
            raise ValueError("invalid depth or quantile count")
        if self.max_categories < 1 or self.max_slices < 1:
            raise ValueError("invalid category or slice limit")
        if not 0 <= self.max_jaccard <= 1:
            raise ValueError("max_jaccard must be between zero and one")


def cut_points(values: NDArray[np.float64], quantiles: int) -> list[float]:
    """Return sorted, distinct interior quantiles of the nonmissing values.

    Args:
        values: Numeric values, with NaN representing missing values.
        quantiles: Number of equal-probability bins.

    Returns:
        Unrounded Python float cuts strictly between the minimum and maximum, or
        an empty list when fewer than two distinct nonmissing values are present.
    """
    present = values[~np.isnan(values)]
    if present.size < 2:
        return []
    low, high = float(np.min(present)), float(np.max(present))
    if low == high:
        return []
    cuts = np.quantile(present, [k / quantiles for k in range(1, quantiles)])
    return sorted({float(cut) for cut in cuts if low < cut < high})


def _feature_splits(
    frame: Frame, feature: str, rows: NDArray[np.intp], constraints: Constraints
) -> list[tuple[Condition, Condition]]:
    """Construct ordered complementary rules for one feature on selected rows.

    Args:
        frame: Frame containing feature columns and declarations.
        feature: Declared feature name.
        rows: Indices used to find cuts or categories.
        constraints: Quantile and category limits.

    Returns:
        Pairs of left and right conditions, excluding missing values on both sides.
    """
    column = frame.column(feature)[rows]
    if frame.specs[feature].kind in ("float", "int"):
        cuts = cut_points(cast(NDArray[np.float64], column), constraints.quantiles)
        return [(Condition(feature, "<=", cut), Condition(feature, ">", cut)) for cut in cuts]
    categories = sorted({cast(str | bool, value) for value in column if value is not None}, key=str)
    if len(categories) > constraints.max_categories:
        return []
    return [
        (Condition(feature, "==", value), Condition(feature, "!=", value)) for value in categories
    ]


def scan_thresholds(frame: Frame, constraints: Constraints) -> list[Slice]:
    """Propose every one-condition threshold or category slice in feature order.

    Args:
        frame: Feature values to scan, including unanswered observations.
        constraints: Quantile and category limits; size and selection limits are not applied.

    Returns:
        All numeric <= and > rules and categorical equality rules, without outcome
        or size filtering, so the caller can count all attempted hypotheses.
    """
    rows = np.arange(len(frame), dtype=np.intp)
    result: list[Slice] = []
    for feature, spec in frame.specs.items():
        for left, right in _feature_splits(frame, feature, rows, constraints):
            result.append(Slice((left,)))
            if spec.kind in ("float", "int"):
                result.append(Slice((right,)))
    return result
