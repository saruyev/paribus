"""Propose conjunctive slice rules from a deterministic shallow CART tree."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from paribus.engine.slices.candidates import Constraints, _feature_splits
from paribus.engine.slices.frame import Frame
from paribus.engine.slices.rules import Condition, Slice


@dataclass(frozen=True)
class _Split:
    """Represent a candidate split and its exact weighted Gini decrease.

    Attributes:
        left_condition: Condition for the left branch.
        right_condition: Condition for the right branch.
        left: Answered row indices in the left branch.
        right: Answered row indices in the right branch.
        gain: Decrease in weighted Gini impurity relative to the parent.
    """

    left_condition: Condition
    right_condition: Condition
    left: NDArray[np.intp]
    right: NDArray[np.intp]
    gain: Fraction


def _gini(symptomatic: int, total: int) -> Fraction:
    """Calculate exact binary Gini impurity for a nonempty group.

    Args:
        symptomatic: Number of symptomatic rows.
        total: Number of answered rows.

    Returns:
        The group's Gini impurity as an exact fraction.
    """
    return Fraction(2 * symptomatic * (total - symptomatic), total * total)


def _gain(
    frame: Frame, rows: NDArray[np.intp], left: NDArray[np.intp], right: NDArray[np.intp]
) -> Fraction:
    """Calculate a split's weighted Gini decrease relative to its whole parent.

    Args:
        frame: Source of the answered symptom flags.
        rows: Answered parent row indices, including rows missing the feature.
        left: Answered row indices matching the left condition.
        right: Answered row indices matching the right condition.

    Returns:
        Parent impurity minus child impurities weighted by their parent proportions.
    """
    total = len(rows)
    parent = _gini(int(frame.symptomatic[rows].sum()), total)
    left_gini = _gini(int(frame.symptomatic[left].sum()), len(left))
    right_gini = _gini(int(frame.symptomatic[right].sum()), len(right))
    return (
        parent - left_gini * Fraction(len(left), total) - right_gini * Fraction(len(right), total)
    )


def _best_split(frame: Frame, constraints: Constraints, rows: NDArray[np.intp]) -> _Split | None:
    """Find the first maximum-gain valid split in feature and candidate order.

    Args:
        frame: Features and symptom flags to split.
        constraints: Minimum branch size and candidate-generation limits.
        rows: Answered indices at this node.

    Returns:
        The best strictly positive-gain split, or None when no split is useful.
    """
    best: _Split | None = None
    for feature in frame.specs:
        for left_condition, right_condition in _feature_splits(frame, feature, rows, constraints):
            left = rows[left_condition.mask(frame)[rows]]
            right = rows[right_condition.mask(frame)[rows]]
            if len(left) < constraints.min_rows or len(right) < constraints.min_rows:
                continue
            gain = _gain(frame, rows, left, right)
            if gain > 0 and (best is None or gain > best.gain):
                best = _Split(left_condition, right_condition, left, right, gain)
    return best


def _leaves(
    frame: Frame, constraints: Constraints, rows: NDArray[np.intp], path: tuple[Condition, ...]
) -> list[tuple[Slice, Fraction]]:
    """Grow both branches recursively and collect non-root leaves with their rates.

    Args:
        frame: Features and symptom flags to fit.
        constraints: Tree depth and minimum branch size.
        rows: Answered indices at this node.
        path: Conditions from the root to this node in traversal order.

    Returns:
        Leaf slices paired with their exact symptom rates, excluding the root.
    """
    positives = int(frame.symptomatic[rows].sum())
    stop = len(path) >= constraints.max_depth or len(rows) < 2 * constraints.min_rows
    split = None if stop or positives in (0, len(rows)) else _best_split(frame, constraints, rows)
    if split is None:
        return [(Slice(path), Fraction(positives, len(rows)))] if path else []
    return _leaves(frame, constraints, split.left, (*path, split.left_condition)) + _leaves(
        frame, constraints, split.right, (*path, split.right_condition)
    )


def fit_tree(frame: Frame, constraints: Constraints) -> list[Slice]:
    """Fit a greedy binary Gini tree on answered rows and propose its elevated leaves.

    Args:
        frame: Feature and symptom columns; unanswered rows are excluded from fitting.
        constraints: Maximum depth and minimum answered rows per branch.

    Returns:
        Leaf path conjunctions whose symptom rates exceed the rate of all answered
        rows, ordered by decreasing rate. Returns an empty list if no row answered
        or no useful split exists.
    """
    rows = np.flatnonzero(frame.answered)
    if len(rows) == 0:
        return []
    average = Fraction(int(frame.symptomatic[rows].sum()), len(rows))
    leaves = _leaves(frame, constraints, rows, ())
    leaves.sort(key=lambda leaf: leaf[1], reverse=True)
    return [rule for rule, rate in leaves if rate > average]
