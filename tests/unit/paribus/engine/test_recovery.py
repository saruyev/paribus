"""Check recovery scoring on hand-built conditions and slices."""

import numpy as np
import pytest

from paribus.engine.recovery import RecoveryConfig, recover, relevant_conditions
from paribus.engine.slices import Frame, Observation

# 10 clean rows, then 5 of "a", then 5 of "b".
_KEYS = [f"r{i}#all" for i in range(20)]
_TRUTH = {key: "clean" if i < 10 else "a" if i < 15 else "b" for i, key in enumerate(_KEYS)}


def _mask(*rows: range) -> np.ndarray:
    """Return a mask that is true on every index of the given ranges."""
    mask = np.zeros(len(_KEYS), dtype=bool)
    for span in rows:
        mask[list(span)] = True
    return mask


def test_exact_slices_recover_everything() -> None:
    """One slice per condition gives recall 1.0, precision 1.0 and no false slices."""
    result = recover(_KEYS, _TRUTH, [_mask(range(10, 15)), _mask(range(15, 20))], ["a", "b"])
    assert result.recall == 1.0
    assert result.precision == 1.0
    assert result.false_slices == []


def test_union_slice_is_true_but_recovers_nothing_alone() -> None:
    """A slice of both corruptions is pure, yet its Jaccard with each is only 0.5."""
    both = _mask(range(10, 20))
    result = recover(_KEYS, _TRUTH, [both], ["a", "b"], RecoveryConfig(min_jaccard=0.6))
    assert result.precision == 1.0
    assert result.recall == 0.0
    assert result.conditions[0].coverage == 1.0
    assert result.covered_recall == 1.0  # the pure union holds every row of both, at 2x size


def test_slice_on_clean_rows_is_false() -> None:
    """A slice mostly of clean rows is reported as false and lowers precision."""
    result = recover(_KEYS, _TRUTH, [_mask(range(10, 15)), _mask(range(0, 8))], ["a"])
    assert result.precision == 0.5
    assert [v.index for v in result.false_slices] == [1]
    assert result.false_slices[0].best_condition == "clean"


def test_no_slices_and_no_targets_are_undefined() -> None:
    """Without slices precision is None; without targets recall is None."""
    result = recover(_KEYS, _TRUTH, [], [])
    assert result.precision is None
    assert result.recall is None


def test_bad_inputs_raise() -> None:
    """A clean target, an unknown target, a missing row and a bad mask are errors."""
    with pytest.raises(ValueError, match="not corrupted"):
        recover(_KEYS, _TRUTH, [], ["clean"])
    with pytest.raises(ValueError, match="not corrupted"):
        recover(_KEYS, _TRUTH, [], ["zzz"])
    with pytest.raises(ValueError, match="without a condition"):
        recover(_KEYS, {}, [], [])
    with pytest.raises(ValueError, match="aligned"):
        recover(_KEYS, _TRUTH, [np.zeros(3, dtype=bool)], [])


def test_relevant_conditions_need_enrichment() -> None:
    """Only the condition where the symptom concentrates is relevant, even at rate_out 0."""
    rows = [
        Observation(key, f"g{i}", {}, symptom=10 <= i < 15)  # symptom only inside "a"
        for i, key in enumerate(_KEYS)
    ]
    frame = Frame(rows, [])
    assert relevant_conditions(frame, _TRUTH) == ["a"]


def test_covering_slice_must_be_true_and_not_huge() -> None:
    """A slice of everything is impure here; a pure slice 5x the condition does not cover it."""
    everything = _mask(range(20))
    assert recover(_KEYS, _TRUTH, [everything], ["a"]).covered_recall == 0.0
    tight = RecoveryConfig(max_size_ratio=1.5)
    both = _mask(range(10, 20))
    assert recover(_KEYS, _TRUTH, [both], ["a"], tight).covered_recall == 0.0
