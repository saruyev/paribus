"""Tests for grouped slice statistics, multiple testing and overlap selection."""

import math
from collections.abc import Sequence
from dataclasses import FrozenInstanceError, fields, replace

import numpy as np
import pytest

from paribus.engine.slices.frame import Frame, Observation
from paribus.engine.slices.stats import (
    OverlapMatrix,
    SliceStats,
    StatsConfig,
    benjamini_hochberg,
    correct,
    overlaps,
    select_distinct,
    slice_stats,
)


def _frame(flags: Sequence[bool | None], groups: list[str] | None = None) -> Frame:
    """Build a featureless frame with the supplied answers and group membership.

    Args:
        flags: Symptom answers in row order.
        groups: Group IDs, or one group per row if omitted.

    Returns:
        The constructed frame.
    """
    if groups is None:
        groups = [str(i) for i in range(len(flags))]
    return Frame(
        [
            Observation(str(i), group, {}, flag)
            for i, (group, flag) in enumerate(zip(groups, flags, strict=True))
        ],
        [],
    )


def test_check_mask_public_validation() -> None:
    """The public validator preserves valid masks and rejects malformed vectors."""
    from paribus.engine.slices import check_mask
    from paribus.engine.slices.stats import check_mask as stats_check_mask

    assert check_mask is stats_check_mask
    mask = np.array([True, False])
    assert check_mask(mask, 2) is mask
    np.testing.assert_array_equal(check_mask([True, False], 2), mask)  # type: ignore[arg-type]
    assert check_mask(np.array([], dtype=bool), 0).shape == (0,)
    for invalid in (np.array([True]), np.array([1, 0]), np.array([[True, False]]), np.array(True)):
        with pytest.raises(ValueError, match="one-dimensional Boolean array of the frame length"):
            check_mask(invalid, 2)


def test_statistics_use_public_mask_validator(monkeypatch: pytest.MonkeyPatch) -> None:
    """All mask-consuming statistics use the shared public validator.

    Args:
        monkeypatch: Fixture for recording validator calls.
    """
    from paribus.engine.slices import stats

    original = stats.check_mask
    calls: list[int] = []

    def record(mask: np.ndarray, length: int) -> np.ndarray:
        """Record a validation and return the original validator's result.

        Args:
            mask: Boolean membership vector.
            length: Expected vector length.

        Returns:
            The validated mask.
        """
        calls.append(length)
        return original(mask, length)

    monkeypatch.setattr(stats, "check_mask", record)
    mask = np.array([True, False])
    slice_stats(_frame([True, False]), mask, StatsConfig(bootstrap=0))
    overlaps([mask], mask)
    select_distinct([mask], 0.5)
    assert calls == [2, 2, 2]


def test_rates_z_and_missing_answers() -> None:
    """Support counts all rows; rates and the pooled z test use only answered rows."""
    assert StatsConfig() == StatsConfig(bootstrap=1000, seed=0, alpha=0.05)
    assert [field.name for field in fields(SliceStats)] == [
        "rows",
        "support",
        "answered_in",
        "symptomatic_in",
        "rate_in",
        "rate_out",
        "lift",
        "lift_ci",
        "p_value",
        "q_value",
    ]
    frame = _frame([True, True, False, None, True, False, False, False, None])
    result = slice_stats(frame, np.array([True] * 4 + [False] * 5), StatsConfig(seed=5))
    assert result.rows == 4
    assert result.support == pytest.approx(4 / 9)
    assert (result.answered_in, result.symptomatic_in) == (3, 2)
    assert result.rate_in == pytest.approx(2 / 3)
    assert result.rate_out == pytest.approx(1 / 4)
    assert result.lift == pytest.approx(8 / 3)
    expected_z = (2 / 3 - 1 / 4) / math.sqrt((3 / 7) * (4 / 7) * (1 / 3 + 1 / 4))
    assert result.p_value == pytest.approx(math.erfc(abs(expected_z) / math.sqrt(2)))
    with pytest.raises(FrozenInstanceError):
        result.support = 0.0  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        StatsConfig().seed = 1  # type: ignore[misc]


def test_standard_p_value_and_empty_slices() -> None:
    """The two-sided test matches z=2 and missing sides yield p=1."""
    frame = _frame([True] * 6 + [False] * 2 + [True] * 2 + [False] * 6)
    mask = np.array([True] * 8 + [False] * 8)
    config = StatsConfig(bootstrap=0)
    assert slice_stats(frame, mask, config).p_value == pytest.approx(0.0455002638963584)
    assert slice_stats(frame, ~mask, config).p_value == pytest.approx(0.0455002638963584)
    empty = slice_stats(frame, np.zeros(16, dtype=bool), config)
    full = slice_stats(frame, np.ones(16, dtype=bool), config)
    assert (empty.rows, empty.support, empty.p_value) == (0, 0, 1)
    assert (full.rows, full.support, full.p_value) == (16, 1, 1)
    assert empty.rate_in is None and empty.lift is None
    assert full.rate_out is None and full.lift is None


def test_undefined_rates_lift_and_one_group_ci() -> None:
    """No answers and zero baseline are undefined; one group cannot give an interval."""
    config = StatsConfig(bootstrap=50)
    single = _frame([True, True, None], ["same"] * 3)
    result = slice_stats(single, np.array([True, False, False]), config)
    assert result.rate_in == 1
    assert result.rate_out == 1
    assert result.lift == 1
    assert result.lift_ci is None
    missing = slice_stats(_frame([None, False]), np.array([True, False]), config)
    assert missing.rate_in is None
    assert missing.lift is None
    assert missing.p_value == 1
    outside_missing = slice_stats(_frame([True, None]), np.array([True, False]), config)
    assert outside_missing.rate_out is None
    assert outside_missing.p_value == 1
    zero = slice_stats(_frame([True, False]), np.array([True, False]), config)
    assert zero.rate_out == 0
    assert zero.lift is None
    assert zero.lift_ci is None
    disabled = slice_stats(_frame([True, True]), np.array([True, False]), StatsConfig(bootstrap=0))
    assert disabled.lift_ci is None


def test_bootstrap_seed_and_whole_groups() -> None:
    """With identical rows, clustered outcomes have wider intervals than spread ones."""
    flags = [True] * 20 + [False] * 20 + [True, False] * 20
    mask = np.array([True] * 40 + [False] * 40)
    clustered = [f"g{i // 10}" for i in range(80)]
    spread = [f"g{i % 4 if i < 40 else ((i - 40) // 2) % 4}" for i in range(80)]
    config = StatsConfig(bootstrap=2000, seed=7)
    first = slice_stats(_frame(flags, clustered), mask, config)
    repeat = slice_stats(_frame(flags, clustered), mask, config)
    distributed = slice_stats(_frame(flags, spread), mask, config)
    assert first == repeat
    assert first.lift_ci is not None
    assert distributed.lift_ci is not None
    assert first.lift_ci[1] - first.lift_ci[0] > (distributed.lift_ci[1] - distributed.lift_ci[0])


def test_bootstrap_matches_direct_row_resampling() -> None:
    """The optimized group cells reproduce a row-wise resampling calculation."""
    flags = [True, False, None, False, True, True, False, False, True, False, True, None]
    groups = [f"g{i // 2}" for i in range(len(flags))]
    frame = _frame(flags, groups)
    mask = np.array([True, True, False, True, False, True] * 2)
    config = StatsConfig(bootstrap=101, alpha=0.2, seed=25)
    result = slice_stats(frame, mask, config)
    random = np.random.default_rng(config.seed)
    samples: list[float] = []
    for _ in range(config.bootstrap):
        draw = random.integers(0, 6, size=6)
        indices = np.concatenate([np.flatnonzero(frame.group_codes == group) for group in draw])
        inside = mask[indices] & frame.answered[indices]
        outside = ~mask[indices] & frame.answered[indices]
        values = frame.symptomatic[indices]
        a = float(values[inside].mean()) if inside.any() else None
        b = float(values[outside].mean()) if outside.any() else None
        if a is not None and b is not None and b > 0:
            samples.append(a / b)
    assert len(samples) * 2 >= config.bootstrap
    assert result.lift_ci == pytest.approx(tuple(np.percentile(samples, [10, 90])))
    other = slice_stats(frame, mask, StatsConfig(bootstrap=101, alpha=0.2, seed=26))
    assert other.lift_ci != result.lift_ci


def test_bootstrap_minimum_defined_resamples() -> None:
    """Exactly half defined draws are sufficient, but fewer are not."""
    frame = _frame([True, True])
    mask = np.array([True, False])
    assert slice_stats(frame, mask, StatsConfig(bootstrap=10, seed=0)).lift_ci is None
    assert slice_stats(frame, mask, StatsConfig(bootstrap=10, seed=7)).lift_ci == (1, 1)
    assert slice_stats(frame, mask, StatsConfig(bootstrap=10, seed=2)).lift_ci == (1, 1)
    assert slice_stats(frame, mask, StatsConfig(bootstrap=3, seed=0)).lift_ci is None
    assert slice_stats(frame, mask, StatsConfig(bootstrap=3, seed=2)).lift_ci == (1, 1)


def test_invalid_masks_and_degenerate_tests() -> None:
    """Reject malformed input and return p=1 for identical constant rates."""
    frame = _frame([False, False, None])
    result = slice_stats(frame, np.array([True, False, False]), StatsConfig())
    assert result.p_value == 1
    assert result.lift is None
    assert result.lift_ci is None
    assert slice_stats(_frame([True, True]), np.array([True, False]), StatsConfig()).p_value == 1
    for mask in (np.array([True]), np.array([1, 0, 0]), np.array([[True, False, False]])):
        with pytest.raises(ValueError):
            slice_stats(frame, mask, StatsConfig())
    with pytest.raises(ValueError):
        StatsConfig(bootstrap=-1)
    for alpha in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            StatsConfig(alpha=alpha)
    with pytest.raises(ValueError):
        StatsConfig(seed=-1)


def test_bh_accounts_for_all_tried() -> None:
    """BH includes unreported trials and keeps original order and monotonicity."""
    assert benjamini_hochberg([0.04, 0.001, 0.03, 0.5]) == pytest.approx(
        [0.05333333333333334, 0.004, 0.05333333333333334, 0.5]
    )
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([1, 0, 0.01, 0.01]) == pytest.approx([1, 0, 1 / 75, 1 / 75])
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            benjamini_hochberg([bad])
    frame = _frame([True, False, True, False])
    base = slice_stats(frame, np.array([True, True, False, False]), StatsConfig(bootstrap=0))
    stats = [replace(base, p_value=p) for p in (0.04, 0.001, 0.03)]
    assert [item.q_value for item in correct(stats)] == pytest.approx([0.04, 0.003, 0.04])
    assert [item.q_value for item in correct(stats, tried=5)] == pytest.approx(
        [1 / 15, 0.005, 1 / 15]
    )
    assert all(item.q_value is None for item in stats)
    assert correct([], tried=3) == []
    with pytest.raises(ValueError):
        correct(stats, tried=2)
    with pytest.raises(ValueError):
        correct([], tried=-1)


def test_overlap_matrix_and_distinct_selection() -> None:
    """Compute all overlaps, including directional containment and empty unions."""
    masks = [
        np.array([True, True, False, False]),
        np.array([True, True, True, False]),
        np.array([False, True, True, False]),
        np.array([False, False, False, False]),
        np.array([False, False, False, False]),
    ]
    symptomatic = np.array([True, False, True, False])
    matrix = overlaps(masks, symptomatic)
    assert [field.name for field in fields(OverlapMatrix)] == [
        "jaccard",
        "containment",
        "shared_symptom",
    ]
    np.testing.assert_allclose(
        matrix.jaccard,
        np.array(
            [
                [1, 2 / 3, 1 / 3, 0, 0],
                [2 / 3, 1, 2 / 3, 0, 0],
                [1 / 3, 2 / 3, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        ),
    )
    np.testing.assert_allclose(
        matrix.containment,
        np.array(
            [
                [1, 1, 1 / 2, 0, 0],
                [2 / 3, 1, 2 / 3, 0, 0],
                [1 / 2, 1, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        ),
    )
    np.testing.assert_allclose(
        matrix.shared_symptom,
        np.array(
            [
                [1, 1 / 2, 0, 0, 0],
                [1 / 2, 1, 1 / 2, 0, 0],
                [0, 1 / 2, 1, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float64,
        ),
    )
    assert select_distinct(masks, max_jaccard=1 / 3) == [0, 2, 3, 4]
    assert select_distinct(masks, max_jaccard=1) == [0, 1, 2, 3, 4]
    assert select_distinct([masks[0], masks[0]], max_jaccard=0) == [0]
    assert overlaps([], symptomatic).jaccard.shape == (0, 0)
    assert select_distinct([], max_jaccard=0.8) == []
    no_symptoms = overlaps([np.array([False, True, False, False])], symptomatic)
    assert no_symptoms.jaccard[0, 0] == 1
    assert no_symptoms.shared_symptom[0, 0] == 0
    with pytest.raises(FrozenInstanceError):
        matrix.jaccard = np.zeros((0, 0))  # type: ignore[misc]


def test_overlap_invalid_inputs() -> None:
    """Reject non-Boolean, differently sized, and non-vector masks and bad thresholds."""
    for masks, symptomatic in [
        ([np.array([True]), np.array([True, False])], np.array([True])),
        ([np.array(True)], np.array([True])),
        ([np.array([1])], np.array([True])),
        ([np.array([True])], np.array([1])),
        ([np.array([True])], np.array([True, False])),
        ([], np.array(True)),
    ]:
        with pytest.raises(ValueError):
            overlaps(masks, symptomatic)
    for threshold in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            select_distinct([], max_jaccard=threshold)
    with pytest.raises(ValueError):
        select_distinct([np.array([True]), np.array([True, False])], max_jaccard=0.5)
