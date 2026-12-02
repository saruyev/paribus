"""Exercise shallow tree candidates against known signals and incomplete observations."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from paribus.engine.features import FeatureSpec, FeatureValue
from paribus.engine.slices.candidates import Constraints
from paribus.engine.slices.frame import Frame, Observation
from paribus.engine.slices.rules import Slice
from paribus.engine.slices.tree import fit_tree


def _planted_rows() -> list[Observation]:
    """Build 400 rows balanced across feature quadrants, with one symptomatic quadrant.

    Returns:
        Rows whose symptom is present exactly when both features equal one.
    """
    return [
        Observation(
            f"row-{i}#all",
            f"group-{i // 2}",
            {"x": (i // 100) % 2, "y": (i // 200) % 2},
            i >= 300,
        )
        for i in range(400)
    ]


def _planted_frame(rows: Sequence[Observation]) -> Frame:
    """Declare the two numeric features used by the planted-signal rows.

    Args:
        rows: Observations to columnize.

    Returns:
        Frame containing the supplied observations.
    """
    return Frame(
        rows,
        [
            FeatureSpec(name="x", kind="int", means="First binary feature."),
            FeatureSpec(name="y", kind="int", means="Second binary feature."),
        ],
    )


def _has_mask(rules: Sequence[Slice], frame: Frame, expected: NDArray[np.bool_]) -> bool:
    """Check whether a candidate selects exactly the expected rows.

    Args:
        rules: Candidate conjunctions returned by the tree.
        frame: Rows against which to evaluate the candidates.
        expected: Desired Boolean membership mask.

    Returns:
        Whether any candidate has exactly the desired membership.
    """
    return any(np.array_equal(rule.mask(frame), expected) for rule in rules)


def test_depth_two_recovers_planted_conjunction() -> None:
    """A depth-two tree finds the 100 symptomatic rows among 400 observations."""
    frame = _planted_frame(_planted_rows())
    rules = fit_tree(frame, Constraints(max_depth=2, min_rows=20))

    assert rules
    assert all(isinstance(rule, Slice) for rule in rules)
    assert all(1 <= len(rule.conditions) <= 2 for rule in rules)
    assert _has_mask(rules, frame, frame.symptomatic)
    planted = next(rule for rule in rules if np.array_equal(rule.mask(frame), frame.symptomatic))
    assert {condition.feature for condition in planted.conditions} == {"x", "y"}
    assert Slice.parse(planted.describe()) == planted


def test_randomized_numeric_boolean_conjunction() -> None:
    """The highest-rate leaf recovers a planted numeric and Boolean conjunction."""
    rng = np.random.default_rng(0)
    a = np.concatenate((rng.uniform(0, 0.49, 200), rng.uniform(0.51, 1, 200)))
    b = np.tile(np.repeat([False, True], 100), 2)
    order = rng.permutation(400)
    rows = [
        Observation(str(i), str(i), {"a": float(a[i]), "b": bool(b[i])}, bool(a[i] > 0.5 and b[i]))
        for i in order
    ]
    frame = Frame(
        rows,
        [
            FeatureSpec(name="a", kind="float", means="A score."),
            FeatureSpec(name="b", kind="bool", means="A flag."),
        ],
    )
    rules = fit_tree(frame, Constraints(min_rows=20))
    assert rules
    np.testing.assert_array_equal(rules[0].mask(frame), frame.symptomatic)


def test_independent_signal_does_not_create_a_split() -> None:
    """Zero-gain features cannot separate a balanced independent symptom."""
    rows = [
        Observation(str(i), str(i), {"x": (i // 2) % 2, "y": (i // 4) % 2}, bool(i % 2))
        for i in range(400)
    ]
    assert fit_tree(_planted_frame(rows), Constraints(min_rows=20)) == []


def test_depth_one_limits_rules_to_single_feature() -> None:
    """A stump cannot recover the conjunction but can identify a predictive half."""
    frame = _planted_frame(_planted_rows())
    rules = fit_tree(frame, Constraints(max_depth=1, min_rows=20))

    assert rules
    assert all(len(rule.conditions) == 1 for rule in rules)
    assert not _has_mask(rules, frame, frame.symptomatic)
    assert any(
        int(mask.sum()) == 200 and int((mask & frame.symptomatic).sum()) == 100
        for mask in (rule.mask(frame) for rule in rules)
    )


@pytest.mark.parametrize("symptom", [True, False])
def test_constant_signal_produces_no_candidates(symptom: bool) -> None:
    """A single answer class cannot be separated by any feature.

    Args:
        symptom: The constant answered symptom value.
    """
    rows = [Observation(f"{i}#all", str(i), {"x": i % 2, "y": i % 2}, symptom) for i in range(100)]
    assert not fit_tree(_planted_frame(rows), Constraints(max_depth=2, min_rows=10))


def test_all_unanswered_produces_no_candidates() -> None:
    """An entirely unanswered signal cannot be used as a healthy training class."""
    rows = [Observation(f"{i}#all", str(i), {"x": i % 2, "y": i % 2}, None) for i in range(100)]
    assert not fit_tree(_planted_frame(rows), Constraints(max_depth=2, min_rows=10))


def test_unanswered_rows_do_not_change_the_fitted_rules() -> None:
    """Unanswered rows with symptom-associated features are not negative examples."""
    answered = _planted_rows()
    extra = [
        Observation(f"unknown-{i}#all", f"unknown-{i}", {"x": 1, "y": 1}, None) for i in range(800)
    ]
    base = _planted_frame(answered)
    augmented = _planted_frame(answered + extra)
    original = fit_tree(base, Constraints(max_depth=2, min_rows=20))
    repeated = fit_tree(augmented, Constraints(max_depth=2, min_rows=20))

    assert original
    assert [rule.describe() for rule in repeated] == [rule.describe() for rule in original]
    expected = np.array([False] * 300 + [True] * 900, dtype=np.bool_)
    assert _has_mask(repeated, augmented, expected)


def test_missing_feature_values_do_not_match_returned_conditions() -> None:
    """Missing numeric values stay outside both branches and do not prevent a useful split."""
    rows = [Observation(f"known-{i}#all", str(i), {"x": i % 2}, bool(i % 2)) for i in range(200)]
    rows += [
        Observation("omitted#all", "omitted", {}, True),
        Observation("none#all", "none", {"x": None}, False),
        Observation("nan#all", "nan", {"x": float("nan")}, True),
    ]
    frame = Frame(rows, [FeatureSpec(name="x", kind="float", means="A score.")])
    rules = fit_tree(frame, Constraints(max_depth=1, min_rows=20))

    assert rules
    assert all(not rule.mask(frame)[-3:].any() for rule in rules)
    expected = np.array([bool(i % 2) for i in range(200)] + [False] * 3, dtype=np.bool_)
    assert _has_mask(rules, frame, expected)


def test_missing_categories_do_not_match_returned_conditions() -> None:
    """A categorical split excludes missing values, including from inequality rules."""
    rows = [
        Observation(f"{i}#all", str(i), {"kind": "bad" if i % 2 else "good"}, bool(i % 2))
        for i in range(100)
    ]
    rows += [Observation("missing#all", "missing", {}, True)]
    frame = Frame(rows, [FeatureSpec(name="kind", kind="str", means="A category.")])
    rules = fit_tree(frame, Constraints(max_depth=1, min_rows=10))

    assert rules
    assert all(not rule.mask(frame)[-1] for rule in rules)
    expected = np.array([bool(i % 2) for i in range(100)] + [False], dtype=np.bool_)
    assert _has_mask(rules, frame, expected)


@pytest.mark.parametrize(
    ("kind", "negative", "positive"),
    [
        ("float", -1.5, 2.5),
        ("int", -1, 2),
        ("bool", False, True),
        ("str", "quiet", "music and speech"),
    ],
)
def test_single_feature_kinds(
    kind: Literal["float", "int", "bool", "str"],
    negative: FeatureValue,
    positive: FeatureValue,
) -> None:
    """Each supported feature kind can express an exactly predictive split.

    Args:
        kind: Declared kind of the feature.
        negative: Feature value on healthy rows.
        positive: Feature value on symptomatic rows.
    """
    rows = [
        Observation(f"{i}#all", str(i), {"feature": positive if i % 2 else negative}, bool(i % 2))
        for i in range(100)
    ]
    frame = Frame(rows, [FeatureSpec(name="feature", kind=kind, means="A feature.")])
    rules = fit_tree(frame, Constraints(max_depth=1, min_rows=10))

    assert rules
    assert _has_mask(rules, frame, frame.symptomatic)
    assert all(Slice.parse(rule.describe()) == rule for rule in rules)


def test_min_rows_is_inclusive_for_both_sides_of_a_split() -> None:
    """A leaf with exactly min_rows is allowed; an undersized split is not."""
    rows = [Observation(f"{i}#all", str(i), {"x": i // 20}, i >= 20) for i in range(40)]
    frame = Frame(rows, [FeatureSpec(name="x", kind="int", means="A count.")])
    boundary = fit_tree(frame, Constraints(max_depth=1, min_rows=20))

    assert _has_mask(boundary, frame, frame.symptomatic)
    assert all(int(rule.mask(frame).sum()) >= 20 for rule in boundary)
    assert not fit_tree(frame, Constraints(max_depth=1, min_rows=21))


def test_min_rows_rejects_an_undersized_child_even_with_enough_total_rows() -> None:
    """A 21/19 split is invalid for a minimum of 20 despite having 40 training rows."""
    rows = [Observation(f"{i}#all", str(i), {"x": int(i >= 21)}, i >= 21) for i in range(40)]
    frame = Frame(rows, [FeatureSpec(name="x", kind="int", means="A count.")])

    assert not fit_tree(frame, Constraints(max_depth=1, min_rows=20))


def test_unanswered_rows_do_not_satisfy_minimum_training_size() -> None:
    """Unanswered observations cannot turn an undersized training leaf into a valid one."""
    rows = [Observation(f"{i}#all", str(i), {"x": int(i >= 20)}, i >= 20) for i in range(39)]
    rows += [Observation(f"u-{i}#all", f"u-{i}", {"x": 1}, None) for i in range(100)]
    frame = Frame(rows, [FeatureSpec(name="x", kind="int", means="A count.")])

    assert not fit_tree(frame, Constraints(max_depth=1, min_rows=20))


def test_tree_can_split_the_same_numeric_feature_twice() -> None:
    """A bounded middle interval requires two conditions on the same feature."""
    rows = [Observation(f"{i}#all", str(i), {"x": i // 100}, 100 <= i < 200) for i in range(300)]
    frame = Frame(rows, [FeatureSpec(name="x", kind="int", means="A count.")])
    rules = fit_tree(frame, Constraints(max_depth=2, min_rows=20))

    assert _has_mask(rules, frame, frame.symptomatic)
    middle = next(rule for rule in rules if np.array_equal(rule.mask(frame), frame.symptomatic))
    assert len(middle.conditions) == 2
    assert all(condition.feature == "x" for condition in middle.conditions)


def test_no_features_or_no_feature_variation_produces_no_candidates() -> None:
    """Mixed answers alone cannot create a rule without a usable feature split."""
    rows = [Observation(f"{i}#all", str(i), {}, bool(i % 2)) for i in range(100)]
    assert not fit_tree(Frame(rows, []), Constraints(max_depth=2, min_rows=10))
    missing = Frame(rows, [FeatureSpec(name="x", kind="float", means="A score.")])
    assert not fit_tree(missing, Constraints(max_depth=2, min_rows=10))
    constant_rows = [Observation(f"{i}#all", str(i), {"x": 1}, bool(i % 2)) for i in range(100)]
    constant = Frame(constant_rows, [FeatureSpec(name="x", kind="int", means="A count.")])
    assert not fit_tree(constant, Constraints(max_depth=2, min_rows=10))


def test_repeated_fits_are_deterministic_with_tied_features() -> None:
    """Equal-quality root splits lead to identical ordered rules across repeated fits."""
    frame = _planted_frame(_planted_rows())
    first = fit_tree(frame, Constraints(max_depth=2, min_rows=20))
    second = fit_tree(frame, Constraints(max_depth=2, min_rows=20))
    rebuilt = fit_tree(_planted_frame(_planted_rows()), Constraints(max_depth=2, min_rows=20))

    assert first
    assert first[0].conditions[0].feature == "x"
    assert [rule.describe() for rule in first] == [rule.describe() for rule in second]
    assert [rule.describe() for rule in first] == [rule.describe() for rule in rebuilt]
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.mask(frame), right.mask(frame))


def test_tied_numeric_cuts_choose_the_smaller_cut() -> None:
    """Equivalent best cuts use the first, smaller numeric threshold."""
    rows = [Observation(str(i), str(i), {"x": i // 20}, i // 20 in (0, 3)) for i in range(80)]
    frame = Frame(rows, [FeatureSpec(name="x", kind="int", means="A score.")])
    rules = fit_tree(frame, Constraints(min_rows=10, max_depth=1, quantiles=4))
    assert [rule.describe() for rule in rules] == ["x <= 0.75"]


def test_tied_categories_choose_the_earlier_value() -> None:
    """Complementary categorical splits choose their earlier value deterministically."""
    rows = [
        Observation(str(i), str(i), {"kind": "z" if i % 2 else "a"}, bool(i % 2)) for i in range(80)
    ]
    frame = Frame(rows, [FeatureSpec(name="kind", kind="str", means="A category.")])
    rules = fit_tree(frame, Constraints(min_rows=10, max_depth=1))
    assert [rule.describe() for rule in rules] == ["kind != 'a'"]


def test_elevated_leaves_are_ordered_without_downstream_filters() -> None:
    """All elevated leaves are ordered by rate, ignoring later selection constraints."""
    rows = [
        Observation(
            str(i),
            str(i),
            {"x": i // 200, "y": (i // 100) % 2},
            i % 100 < (0, 25, 75, 100)[i // 100],
        )
        for i in range(400)
    ]
    frame = _planted_frame(rows)
    rules = fit_tree(
        frame, Constraints(min_rows=20, max_depth=2, min_symptomatic=200, max_slices=1)
    )
    assert len(rules) == 2
    rates = [float(frame.symptomatic[rule.mask(frame)].mean()) for rule in rules]
    assert rates == [1.0, 0.75]
