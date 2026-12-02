"""Test candidate-search constraints, quantile cuts, and single-feature scans."""

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from functools import partial

import numpy as np
import numpy.typing as npt
import pytest

from paribus.engine.features import FeatureSpec
from paribus.engine.slices.candidates import Constraints, cut_points, scan_thresholds
from paribus.engine.slices.frame import Frame, Observation


def test_constraints_defaults_and_immutability() -> None:
    """The search defaults are stable and cannot be mutated after construction."""
    constraints = Constraints()
    assert constraints.min_rows == 30
    assert constraints.min_symptomatic == 5
    assert constraints.max_depth == 3
    assert constraints.quantiles == 20
    assert constraints.max_categories == 30
    assert constraints.max_slices == 20
    assert constraints.max_jaccard == 0.8
    with pytest.raises(FrozenInstanceError):
        constraints.min_rows = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    "make_constraints",
    [
        partial(Constraints, min_rows=0),
        partial(Constraints, min_rows=-1),
        partial(Constraints, min_symptomatic=-1),
        partial(Constraints, max_depth=0),
        partial(Constraints, max_depth=4),
        partial(Constraints, quantiles=1),
        partial(Constraints, quantiles=0),
        partial(Constraints, max_categories=0),
        partial(Constraints, max_slices=0),
        partial(Constraints, max_jaccard=-0.01),
        partial(Constraints, max_jaccard=1.01),
        partial(Constraints, max_jaccard=float("nan")),
    ],
)
def test_constraints_reject_out_of_range_values(
    make_constraints: Callable[[], Constraints],
) -> None:
    """Every documented invalid constraint raises rather than silently changing the search.

    Args:
        make_constraints: Constructor with one invalid field.
    """
    with pytest.raises(ValueError):
        make_constraints()


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("jaccard", [0.0, 1.0])
def test_constraints_accept_inclusive_boundaries(depth: int, jaccard: float) -> None:
    """All allowed depths and both Jaccard endpoints are accepted.

    Args:
        depth: Inclusive tree-depth boundary or intermediate value.
        jaccard: Inclusive overlap boundary.
    """
    constraints = Constraints(
        min_rows=1,
        min_symptomatic=0,
        max_depth=depth,
        quantiles=2,
        max_categories=1,
        max_slices=1,
        max_jaccard=jaccard,
    )
    assert constraints.max_depth == depth
    assert constraints.max_jaccard == jaccard


def test_cut_points_are_unrounded_interior_quantiles() -> None:
    """A ramp is cut at each interior quantile, as plain Python floats."""
    cuts = cut_points(np.arange(100, dtype=np.float64), 4)
    assert cuts == [24.75, 49.5, 74.25]
    assert [type(cut) for cut in cuts] == [float, float, float]


def test_cut_points_ignore_nan_and_input_order() -> None:
    """Explicit NaNs do not affect quantiles or their sorted order."""
    values = np.array([3.0, np.nan, 0.0, 2.0, np.nan, 1.0])
    assert cut_points(values, 4) == [0.75, 1.5, 2.25]
    assert cut_points(values[::-1], 4) == [0.75, 1.5, 2.25]


@pytest.mark.parametrize(
    "values",
    [
        np.array([], dtype=np.float64),
        np.array([np.nan, np.nan]),
        np.array([7.0]),
        np.array([7.0, np.nan, 7.0]),
    ],
)
def test_cut_points_need_two_distinct_values(values: npt.NDArray[np.float64]) -> None:
    """Empty, all-missing, singleton, and constant columns cannot be split.

    Args:
        values: Numeric column with fewer than two distinct non-NaN values.
    """
    assert cut_points(values, 4) == []


def test_cut_points_drop_endpoints_and_deduplicate() -> None:
    """Repeated quantiles yield one interior cut and never an endpoint."""
    assert cut_points(np.array([0.0, 1.0, 1.0, 1.0, 2.0]), 4) == [1.0]
    assert cut_points(np.array([0.0, 1.0, 1.0, 1.0]), 4) == [0.75]
    assert cut_points(np.array([0.0, 0.0, 0.0, 1.0]), 4) == [0.25]


@pytest.fixture
def scan_frame() -> Frame:
    """Provide ordered numeric, categorical, high-cardinality and missing columns.

    Returns:
        Four observations with signal and feature values deliberately out of sort order.
    """
    specs = [
        FeatureSpec(name="score", kind="float", means="A score."),
        FeatureSpec(name="active", kind="bool", means="An indicator."),
        FeatureSpec(name="language", kind="str", means="A category."),
        FeatureSpec(name="identifier", kind="str", means="An identifier."),
        FeatureSpec(name="missing", kind="float", means="Unavailable."),
    ]
    rows = [
        Observation(
            "a", "a", {"score": 3.0, "active": True, "language": "z", "identifier": "a"}, True
        ),
        Observation(
            "b",
            "b",
            {"score": 0.0, "active": False, "language": "rock and roll", "identifier": "b"},
            False,
        ),
        Observation("c", "c", {"score": 2.0, "identifier": "c"}, None),
        Observation(
            "d", "d", {"score": 1.0, "active": True, "language": "z", "identifier": "d"}, False
        ),
    ]
    return Frame(rows, specs)


def test_scan_descriptions_order_and_no_filtering(scan_frame: Frame) -> None:
    """Scan all eligible features even when every downstream limit would remove candidates.

    Args:
        scan_frame: Mixed-kind frame with two eligible categories and missing data.
    """
    constraints = Constraints(
        min_rows=100,
        min_symptomatic=100,
        quantiles=2,
        max_categories=2,
        max_slices=1,
        max_jaccard=0.0,
    )
    slices = scan_thresholds(scan_frame, constraints)
    descriptions = [candidate.describe() for candidate in slices]
    assert len(descriptions) == 6
    assert descriptions[:2] == ["score <= 1.5", "score > 1.5"]
    assert set(descriptions[2:4]) == {"active == false", "active == true"}
    assert set(descriptions[4:]) == {"language == 'rock and roll'", "language == 'z'"}
    assert len(set(descriptions)) == len(descriptions)
    assert all(len(candidate.conditions) == 1 for candidate in slices)
    assert descriptions == [rule.describe() for rule in scan_thresholds(scan_frame, constraints)]


def test_scan_orders_multiple_numeric_cuts(scan_frame: Frame) -> None:
    """Numeric cuts are ascending, with the less-than-or-equal slice before its complement.

    Args:
        scan_frame: Mixed-kind frame whose numeric values have three interior quartiles.
    """
    slices = scan_thresholds(scan_frame, Constraints(quantiles=4, max_categories=2))
    assert [rule.describe() for rule in slices[:6]] == [
        "score <= 0.75",
        "score > 0.75",
        "score <= 1.5",
        "score > 1.5",
        "score <= 2.25",
        "score > 2.25",
    ]


def test_scanned_conditions_exclude_missing_rows(scan_frame: Frame) -> None:
    """Generated rules preserve row alignment and exclude missing category values.

    Args:
        scan_frame: Mixed-kind frame with missing bool and string values.
    """
    slices = scan_thresholds(scan_frame, Constraints(quantiles=2, max_categories=2))
    masks = {candidate.describe(): candidate.mask(scan_frame) for candidate in slices}
    np.testing.assert_array_equal(masks["score <= 1.5"], [False, True, False, True])
    np.testing.assert_array_equal(masks["score > 1.5"], [True, False, True, False])
    np.testing.assert_array_equal(masks["active == true"], [True, False, False, True])
    np.testing.assert_array_equal(masks["active == false"], [False, True, False, False])
    np.testing.assert_array_equal(masks["language == 'z'"], [True, False, False, True])
    np.testing.assert_array_equal(masks["language == 'rock and roll'"], [False, True, False, False])


def test_scan_numeric_nan_and_repeated_quantiles() -> None:
    """NaNs do not produce cuts or match either side; repeated cuts produce no duplicates."""
    spec = FeatureSpec(name="count", kind="int", means="A count.")
    rows = [
        Observation("a", "a", {"count": 0}, True),
        Observation("b", "b", {"count": 1}, False),
        Observation("c", "c", {"count": 1}, None),
        Observation("d", "d", {"count": 1}, True),
        Observation("e", "e", {"count": 2}, False),
        Observation("f", "f", {}, True),
    ]
    frame = Frame(rows, [spec])
    slices = scan_thresholds(frame, Constraints(quantiles=4))
    assert [rule.describe() for rule in slices] == ["count <= 1.0", "count > 1.0"]
    assert [type(rule.conditions[0].value) for rule in slices] == [float, float]
    np.testing.assert_array_equal(slices[0].mask(frame), [True, True, True, True, False, False])
    np.testing.assert_array_equal(slices[1].mask(frame), [False, False, False, False, True, False])


def test_scan_ignores_explicit_nan_and_omitted_numeric_values() -> None:
    """Both forms of missing numeric value are excluded from cuts and generated masks."""
    spec = FeatureSpec(name="score", kind="float", means="A score.")
    frame = Frame(
        [
            Observation("a", "a", {"score": 0.0}, True),
            Observation("b", "b", {"score": float("nan")}, False),
            Observation("c", "c", {}, None),
            Observation("d", "d", {"score": 2.0}, False),
        ],
        [spec],
    )
    slices = scan_thresholds(frame, Constraints(quantiles=2))
    assert [rule.describe() for rule in slices] == ["score <= 1.0", "score > 1.0"]
    np.testing.assert_array_equal(slices[0].mask(frame), [True, False, False, False])
    np.testing.assert_array_equal(slices[1].mask(frame), [False, False, False, True])


def test_scan_keeps_distinct_rules_with_identical_masks() -> None:
    """Deduplication is by rule, not by support, outcome, or equivalent row masks."""
    specs = [
        FeatureSpec(name="first", kind="bool", means="First flag."),
        FeatureSpec(name="second", kind="bool", means="Second flag."),
    ]
    frame = Frame(
        [
            Observation("a", "a", {"first": True, "second": True}, None),
            Observation("b", "b", {"first": False, "second": False}, None),
        ],
        specs,
    )
    slices = scan_thresholds(frame, Constraints())
    descriptions = [rule.describe() for rule in slices]
    assert set(descriptions[:2]) == {"first == false", "first == true"}
    assert set(descriptions[2:]) == {"second == false", "second == true"}
    assert len(descriptions) == len(set(descriptions)) == 4
    masks = {rule.describe(): rule.mask(frame) for rule in slices}
    np.testing.assert_array_equal(masks["first == true"], masks["second == true"])


def test_scan_skips_over_limit_and_all_missing_categories() -> None:
    """The category limit is inclusive, applies to booleans too, and ignores None."""
    specs = [
        FeatureSpec(name="many", kind="str", means="Too many categories."),
        FeatureSpec(name="one", kind="str", means="One category."),
        FeatureSpec(name="flag", kind="bool", means="Two categories."),
        FeatureSpec(name="absent", kind="bool", means="Unavailable."),
    ]
    frame = Frame(
        [
            Observation("a", "a", {"many": "x", "one": "only", "flag": True}, True),
            Observation("b", "b", {"many": "y", "flag": False}, False),
            Observation("c", "c", {}, None),
        ],
        specs,
    )
    slices = scan_thresholds(frame, Constraints(max_categories=1))
    assert [rule.describe() for rule in slices] == ["one == 'only'"]


def test_scan_empty_and_constant_features() -> None:
    """Empty declarations and unsplittable numeric columns yield no candidates."""
    row = Observation("a", "a", {"constant": 5.0, "missing": float("nan")}, None)
    specs = [
        FeatureSpec(name="constant", kind="float", means="A constant."),
        FeatureSpec(name="missing", kind="float", means="A missing value."),
    ]
    assert scan_thresholds(Frame([row], specs), Constraints()) == []
    assert scan_thresholds(Frame([Observation("b", "b", {}, None)], []), Constraints()) == []
