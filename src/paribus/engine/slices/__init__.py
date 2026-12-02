"""Share observation tables, interpretable slice rules, and slice statistics.

These primitives support measuring and comparing slices without prescribing how
candidate rules are discovered or how their impact is estimated.
"""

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

__all__ = [
    "Condition",
    "Frame",
    "Observation",
    "OverlapMatrix",
    "Slice",
    "SliceStats",
    "StatsConfig",
    "benjamini_hochberg",
    "check_mask",
    "correct",
    "overlaps",
    "select_distinct",
    "slice_stats",
]
