"""Exercise slice rules against tiny feature tables and their textual representations."""

import numpy as np
import pytest

from paribus.engine.features import FeatureSpec
from paribus.engine.slices.frame import Frame, Observation
from paribus.engine.slices.rules import Condition, Slice


@pytest.fixture
def frame() -> Frame:
    """Provide numeric, categorical, and missing values to compare against rules."""
    specs = [
        FeatureSpec(name="score", kind="float", means="A score."),
        FeatureSpec(name="count", kind="int", means="A count."),
        FeatureSpec(name="language", kind="str", means="A language."),
        FeatureSpec(name="music", kind="bool", means="Music is present."),
    ]
    return Frame(
        [
            Observation(
                "a", "a", {"score": -1.0, "count": 1, "language": "en", "music": True}, True
            ),
            Observation(
                "b", "b", {"score": 0.0, "count": 2, "language": "fr", "music": False}, False
            ),
            Observation(
                "c", "c", {"score": 1.0, "count": None, "language": None, "music": None}, None
            ),
        ],
        specs,
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("<", [True, False, False]),
        ("<=", [True, True, False]),
        (">", [False, False, True]),
        (">=", [False, True, True]),
        ("==", [False, True, False]),
        ("!=", [True, False, True]),
    ],
)
def test_numeric_operators(frame: Frame, op: str, expected: list[bool]) -> None:
    """Each comparison includes exactly the rows matching its numeric relation."""
    condition = Condition("score", op, 0.0)  # type: ignore[arg-type]
    np.testing.assert_array_equal(condition.mask(frame), expected)


def test_missing_values_never_match_inequality(frame: Frame) -> None:
    """Missing numeric and object values are excluded even by not-equal rules."""
    np.testing.assert_array_equal(Condition("count", "!=", 1).mask(frame), [False, True, False])
    np.testing.assert_array_equal(
        Condition("language", "!=", "en").mask(frame), [False, True, False]
    )
    np.testing.assert_array_equal(Condition("music", "==", True).mask(frame), [True, False, False])
    np.testing.assert_array_equal(
        Condition("language", "==", "fr").mask(frame), [False, True, False]
    )


def test_specs_accessed_once_per_condition(frame: Frame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each condition fetches feature declarations only once when evaluated.

    Args:
        frame: Feature table to evaluate.
        monkeypatch: Fixture for recording property access.
    """
    original = vars(Frame)["specs"].fget
    assert original is not None
    calls = 0

    def recorded_specs(instance: Frame) -> object:
        """Record a declaration lookup and return the original mapping.

        Args:
            instance: Frame whose declarations are requested.

        Returns:
            The frame's feature declarations.
        """
        nonlocal calls
        calls += 1
        return original(instance)

    monkeypatch.setattr(Frame, "specs", property(recorded_specs))
    rule = Slice((Condition("score", ">=", 0), Condition("music", "==", False)))
    np.testing.assert_array_equal(rule.mask(frame), [False, True, False])
    assert calls == len(rule.conditions)


def test_nan_never_matches_inequality() -> None:
    """An explicit NaN is unknown, not evidence that a feature differs from a threshold."""
    frame = Frame(
        [Observation("a#all", "a", {"score": float("nan")}, True)],
        [FeatureSpec(name="score", kind="float", means="A score.")],
    )
    np.testing.assert_array_equal(Condition("score", "!=", 1).mask(frame), [False])


def test_invalid_condition_types_and_operators(frame: Frame) -> None:
    """Reject incompatible values, ordering categories, and unknown feature names."""
    for condition in (
        Condition("language", "<", "fr"),
        Condition("music", ">", True),
        Condition("score", "==", True),
        Condition("music", "==", 1),
        Condition("language", "==", False),
        Condition("missing", "==", 1),
        Condition("score", "~", 1),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            condition.mask(frame)


def test_conjunction_and_round_trip(frame: Frame) -> None:
    """Descriptions preserve negative numbers, booleans, quotes, and embedded conjunctions."""
    rule = Slice((Condition("score", ">=", -1.5), Condition("music", "==", True)))
    np.testing.assert_array_equal(rule.mask(frame), [True, False, False])
    assert Slice.parse(rule.describe()) == rule
    quoted = Slice((Condition("language", "==", "it's rock and roll"),))
    assert Slice.parse(quoted.describe()) == quoted
    assert Slice.parse('language == "en" AND count < -2.5').describe() == (
        "language == 'en' and count < -2.5"
    )
    assert Slice.parse("language == en and music != FALSE") == Slice(
        (Condition("language", "==", "en"), Condition("music", "!=", False))
    )


@pytest.mark.parametrize(
    "text", ["", "score <", "score ~ 1", "score == 1 and", "and score == 1", "score == 'oops"]
)
def test_bad_rules_report_the_bad_part(text: str) -> None:
    """Malformed input cannot silently produce a partially parsed conjunction."""
    with pytest.raises(ValueError):
        Slice.parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "score == 1 and",
        "score == 1 AND   ",
        "score == 1\tAnD\n",
        "score == 1 and music == true and",
    ],
)
def test_trailing_and_reports_missing_condition(text: str) -> None:
    """A trailing conjunction reports its missing condition, regardless of spacing.

    Args:
        text: Rule ending with a conjunction and no following condition.
    """
    with pytest.raises(ValueError, match=r"^missing condition after 'and'$"):
        Slice.parse(text)


def test_empty_slice_is_rejected() -> None:
    """An empty conjunction must not masquerade as an unrestricted slice."""
    with pytest.raises(ValueError):
        Slice(())
