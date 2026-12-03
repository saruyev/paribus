"""Tests for the columnar slice-search frame and its input observations."""

from collections.abc import Mapping
from dataclasses import FrozenInstanceError, fields
from inspect import signature
from types import MappingProxyType
from typing import get_type_hints

import numpy as np
import pytest

from paribus.engine.features import FeatureSpec, FeatureValue
from paribus.engine.slices.frame import Frame, Observation


@pytest.fixture
def specs() -> list[FeatureSpec]:
    """Declare the four kinds of features used by the frame tests.

    Returns:
        Feature declarations covering all supported kinds.
    """
    return [
        FeatureSpec(name="ratio", kind="float", means="A ratio."),
        FeatureSpec(name="count", kind="int", means="A count."),
        FeatureSpec(name="active", kind="bool", means="An indicator."),
        FeatureSpec(name="codec", kind="str", means="A category."),
    ]


def test_columns_preserve_rows_missing_values_groups_and_measures(specs: list[FeatureSpec]) -> None:
    """Features and measures align with keys; missing answers are not healthy answers.

    Args:
        specs: Declarations covering all feature kinds.
    """
    rows = [
        Observation(
            "a:0",
            "call-b",
            {"ratio": 1, "count": 2, "active": False, "codec": "wav"},
            True,
            audio_s=30.0,
            cost=0.1,
            wall_s=2.0,
        ),
        Observation("b", "call-a", {"ratio": None, "active": None}, None),
        Observation(
            "a:1",
            "call-b",
            {"ratio": 0.25, "count": 0, "active": True, "codec": ""},
            False,
            audio_s=0,
            wall_s=0.0,
        ),
    ]
    frame = Frame(rows, specs)

    assert len(frame) == 3
    assert frame.keys == ["a:0", "b", "a:1"]
    frame.keys.append("not-a-row")
    assert frame.keys == ["a:0", "b", "a:1"]
    assert frame.column(feature="ratio") is frame.column("ratio")
    assert frame.specs == {spec.name: spec for spec in specs}
    assert frame.n_groups == 2
    np.testing.assert_array_equal(frame.group_codes, [0, 1, 0])
    assert frame.column("ratio").dtype == np.dtype(np.float64)
    assert frame.column("count").dtype == np.dtype(np.float64)
    np.testing.assert_equal(frame.column("ratio"), [1.0, np.nan, 0.25])
    np.testing.assert_equal(frame.column("count"), [2.0, np.nan, 0.0])
    assert frame.column("active").dtype == np.dtype(object)
    assert frame.column("codec").dtype == np.dtype(object)
    assert frame.column("active").tolist() == [False, None, True]
    assert frame.column("codec").tolist() == ["wav", None, ""]
    np.testing.assert_array_equal(frame.answered, [True, False, True])
    np.testing.assert_array_equal(frame.symptomatic, [True, False, False])
    assert frame.answered.dtype == np.dtype(bool)
    assert frame.symptomatic.dtype == np.dtype(bool)
    for name in ("audio_s", "cost", "wall_s"):
        assert frame.measure(name).dtype == np.dtype(np.float64)
    np.testing.assert_equal(frame.measure("audio_s"), [30.0, np.nan, 0.0])
    np.testing.assert_equal(frame.measure("cost"), [0.1, np.nan, np.nan])
    np.testing.assert_equal(frame.measure("wall_s"), [2.0, np.nan, 0.0])


def test_observation_is_immutable_and_copies_mappings() -> None:
    """Mutation of the original dictionaries cannot alter a frozen observation."""
    values: dict[str, FeatureValue] = {"x": 1}
    row = Observation("a", "a", values, None, cost=1.0)
    values["x"] = 2
    assert row.features["x"] == 1
    assert row.cost == 1.0
    with pytest.raises(FrozenInstanceError):
        row.symptom = True  # type: ignore[misc]
    with pytest.raises(TypeError):
        row.features["x"] = 3  # type: ignore[index]


def test_specs_are_a_cached_read_only_snapshot(specs: list[FeatureSpec]) -> None:
    """Declarations retain their order and cannot be changed through the public mapping.

    Args:
        specs: Feature declarations to snapshot.
    """
    frame = Frame([Observation("a", "a", {}, None)], specs)
    declarations = frame.specs
    assert isinstance(declarations, MappingProxyType)
    assert declarations is frame.specs
    assert list(declarations) == [spec.name for spec in specs]
    with pytest.raises(TypeError):
        declarations["ratio"] = specs[0]  # type: ignore[index]
    with pytest.raises(TypeError):
        del declarations["ratio"]  # type: ignore[attr-defined]
    specs.clear()
    assert list(frame.specs) == ["ratio", "count", "active", "codec"]
    assert frame.column("ratio").shape == (1,)


def test_observation_signature_and_defaults() -> None:
    """The dataclass exposes exactly the requested fields and optional measures."""
    expected = ["key", "group", "features", "symptom", "audio_s", "cost", "wall_s"]
    assert [field.name for field in fields(Observation)] == expected
    assert list(signature(Observation).parameters) == expected
    assert get_type_hints(Observation) == {
        "key": str,
        "group": str,
        "features": Mapping[str, FeatureValue],
        "symptom": bool | None,
        "audio_s": float | None,
        "cost": float | None,
        "wall_s": float | None,
    }
    row = Observation(key="a", group="g", features={}, symptom=None)
    assert (row.audio_s, row.cost, row.wall_s) == (None, None, None)
    row = Observation("a", "g", {}, True, 1.0, 2.0, 3.0)
    assert (row.audio_s, row.cost, row.wall_s) == (1.0, 2.0, 3.0)


def test_empty_rows_are_rejected(specs: list[FeatureSpec]) -> None:
    """A frame needs at least one observation.

    Args:
        specs: Feature declarations.
    """
    with pytest.raises(ValueError, match="rows"):
        Frame([], specs)


def test_duplicate_keys_are_rejected(specs: list[FeatureSpec]) -> None:
    """Two rows cannot have the same key, even in different groups.

    Args:
        specs: Feature declarations.
    """
    rows = [Observation("a", "one", {}, True), Observation("a", "two", {}, False)]
    with pytest.raises(ValueError, match="key"):
        Frame(rows, specs)


def test_duplicate_feature_names_are_rejected() -> None:
    """A column cannot have two competing declarations."""
    spec = FeatureSpec(name="x", kind="int", means="A count.")
    with pytest.raises(ValueError, match="x"):
        Frame([Observation("a", "a", {}, None)], [spec, spec])


def test_unknown_feature_is_rejected(specs: list[FeatureSpec]) -> None:
    """Even a missing value cannot introduce an undeclared feature.

    Args:
        specs: Feature declarations.
    """
    with pytest.raises(ValueError, match="unknown"):
        Frame([Observation("a", "a", {"unknown": None}, True)], specs)


def test_unknown_column_is_rejected(specs: list[FeatureSpec]) -> None:
    """Looking up an undeclared column reports it and all known feature names.

    Args:
        specs: Feature declarations.
    """
    frame = Frame([Observation("a", "a", {}, True)], specs)
    with pytest.raises(ValueError) as error:
        frame.column("unknown")
    assert "unknown" in str(error.value)
    for spec in specs:
        assert spec.name in str(error.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ratio", True),
        ("ratio", "1"),
        ("count", True),
        ("count", 1.0),
        ("active", 1),
        ("active", "true"),
        ("codec", False),
        ("codec", 1),
    ],
)
def test_wrong_feature_kind_is_rejected(
    specs: list[FeatureSpec], name: str, value: FeatureValue
) -> None:
    """Kinds are checked before NumPy can silently coerce invalid values.

    Args:
        specs: Feature declarations.
        name: Name of the feature to test.
        value: Invalid value for the feature's kind.
    """
    with pytest.raises(ValueError, match=name):
        Frame([Observation("a", "a", {name: value}, True)], specs)


def test_empty_specs_and_all_missing_values() -> None:
    """Empty feature sets work, as do declared columns missing on every row."""
    row = Observation("a", "a", {}, None, cost=None)
    empty = Frame([row], [])
    assert empty.specs == {}
    assert empty.n_groups == 1
    np.testing.assert_equal(empty.measure("cost"), [np.nan])
    np.testing.assert_equal(empty.measure("audio_s"), [np.nan])
    np.testing.assert_equal(empty.measure("wall_s"), [np.nan])
    with pytest.raises(ValueError, match="unknown"):
        empty.column("unknown")
    spec = FeatureSpec(name="active", kind="bool", means="An indicator.")
    assert Frame([row], [spec]).column("active").tolist() == [None]


def test_all_declared_kinds_can_be_missing(specs: list[FeatureSpec]) -> None:
    """Explicit and omitted missing values use the representation of their kind.

    Args:
        specs: Feature declarations.
    """
    rows = [
        Observation("a:0", "a", {"ratio": None, "active": None}, False),
        Observation("a:1", "a", {"count": None, "codec": None}, None),
    ]
    frame = Frame(rows, specs)
    np.testing.assert_equal(frame.column("ratio"), [np.nan, np.nan])
    np.testing.assert_equal(frame.column("count"), [np.nan, np.nan])
    assert frame.column("active").tolist() == [None, None]
    assert frame.column("codec").tolist() == [None, None]
    assert frame.n_groups == 1
    np.testing.assert_array_equal(frame.group_codes, [0, 0])
    np.testing.assert_array_equal(frame.answered, [True, False])
    np.testing.assert_array_equal(frame.symptomatic, [False, False])


def test_nonfinite_numeric_values_are_preserved(specs: list[FeatureSpec]) -> None:
    """Numerical NaN and infinity are not silently replaced or rejected.

    Args:
        specs: Feature declarations.
    """
    rows = [
        Observation("a", "a", {"ratio": float("nan")}, True, wall_s=float("inf")),
        Observation("b", "b", {"ratio": float("-inf")}, False, wall_s=None),
    ]
    frame = Frame(rows, specs)
    np.testing.assert_equal(frame.column("ratio"), [np.nan, -np.inf])
    np.testing.assert_equal(frame.measure("wall_s"), [np.inf, np.nan])


def test_invalid_measure_is_rejected() -> None:
    """Boolean measures cannot silently turn into numerical amounts."""
    rows = [
        ("audio_s", Observation("a", "a", {}, True, audio_s=True)),
        ("cost", Observation("a", "a", {}, True, cost=True)),
        ("wall_s", Observation("a", "a", {}, True, wall_s=True)),
    ]
    for name, row in rows:
        with pytest.raises(ValueError, match=name):
            Frame([row], [])


def test_invalid_flag_is_rejected() -> None:
    """A numeric flag is not accepted as a Boolean answer."""
    row = Observation("a", "a", {}, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="symptom"):
        Frame([row], [])


def test_invalid_string_measure_is_rejected() -> None:
    """A string measure is not coerced into a number."""
    row = Observation("a", "a", {}, True, cost="1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cost"):
        Frame([row], [])


def test_unknown_measure_is_rejected() -> None:
    """Invalid runtime measure names cannot access arbitrary observation attributes."""
    frame = Frame([Observation("a", "a", {}, None)], [])
    with pytest.raises(ValueError, match="unknown measure"):
        frame.measure("key")  # type: ignore[arg-type]
