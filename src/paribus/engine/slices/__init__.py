"""Share observation tables, slice proposals, interpretable rules, and statistics.

These primitives support discovering, measuring, and comparing slices without
estimating their impact.
"""

from paribus.engine.slices.candidates import Constraints, feature_splits, scan_thresholds
from paribus.engine.slices.frame import Frame, Observation
from paribus.engine.slices.rules import Condition, Slice
from paribus.engine.slices.stats import (
    OverlapMatrix,
    SliceStats,
    StatsConfig,
    benjamini_hochberg,
    check_mask,
    correct,
    overlaps,
    select_distinct,
    slice_stats,
)
from paribus.engine.slices.tree import fit_tree

__all__ = [
    "Condition",
    "Constraints",
    "Frame",
    "Observation",
    "OverlapMatrix",
    "Slice",
    "SliceStats",
    "StatsConfig",
    "benjamini_hochberg",
    "check_mask",
    "correct",
    "feature_splits",
    "fit_tree",
    "overlaps",
    "scan_thresholds",
    "select_distinct",
    "slice_stats",
]
