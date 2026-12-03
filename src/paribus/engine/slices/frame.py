"""Turn observations into aligned columns for slice search.

An observation is one record/channel, with a nullable symptom flag and optional
numeric measures. The frame preserves row order and assigns group codes in order of
first appearance. Numeric feature and measure columns use NaN for missing values;
categorical and Boolean feature columns retain None.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paribus.engine.features import FeatureSpec, FeatureValue

type _FeatureColumn = NDArray[np.float64] | NDArray[np.object_]
type _MeasureName = Literal["audio_s", "cost", "wall_s"]

_MEASURE_NAMES: tuple[_MeasureName, ...] = ("audio_s", "cost", "wall_s")


@dataclass(frozen=True)
class Observation:
    """One row's features, signal answer and impact measures.

    Attributes:
        key: Row ID, formatted as ``record_id#channel`` or ``record_id#all``.
        group: Strata group key shared by rows resampled together.
        features: Feature values by declared name; omitted features are missing.
        symptom: Whether the symptom is present, or None when the signal cannot answer.
        audio_s: Audio duration in seconds, if available.
        cost: Monetary cost, if available.
        wall_s: Wall-clock duration in seconds, if available.
    """

    key: str
    group: str
    features: Mapping[str, FeatureValue]
    symptom: bool | None
    audio_s: float | None = None
    cost: float | None = None
    wall_s: float | None = None

    def __post_init__(self) -> None:
        """Take an immutable snapshot of the supplied features."""
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))


class Frame:
    """Aligned feature, signal and impact columns over a nonempty set of rows.

    Attributes:
        keys: Row keys, in input order.
        specs: Read-only feature declarations indexed by name, in declaration order.
        group_codes: Group index for each row, assigned in first-appearance order.
        n_groups: Number of distinct groups.
        answered: Whether the signal answered for each row.
        symptomatic: Whether the signal flagged each row; false for unanswered rows.
    """

    def __init__(self, rows: Sequence[Observation], specs: Sequence[FeatureSpec]) -> None:
        """Validate and columnize rows against a snapshot of their feature declarations.

        Args:
            rows: Nonempty observations in the desired column order.
            specs: Declarations for all permitted features.

        Raises:
            ValueError: If rows are empty, keys or declarations repeat, or a value
                is unknown or incompatible with its declared kind.
        """
        if not rows:
            raise ValueError("frame needs nonempty rows")
        declarations: dict[str, FeatureSpec] = {}
        for spec in specs:
            if spec.name in declarations:
                raise ValueError(f"duplicate feature declaration: {spec.name!r}")
            declarations[spec.name] = spec
        self._specs = MappingProxyType(declarations)

        self._keys = [row.key for row in rows]
        if len(set(self._keys)) != len(self._keys):
            raise ValueError("duplicate row key")

        for row in rows:
            _validate_row(row, self._specs)

        self._values: dict[str, _FeatureColumn] = {}
        for spec in specs:
            values = [row.features.get(spec.name) for row in rows]
            if spec.kind in ("float", "int"):
                self._values[spec.name] = _numeric_column(values)
            else:
                self._values[spec.name] = np.array(values, dtype=object)

        group_indices: dict[str, int] = {}
        codes = []
        for row in rows:
            if row.group not in group_indices:
                group_indices[row.group] = len(group_indices)
            codes.append(group_indices[row.group])
        self._n_groups = len(group_indices)
        self._group_codes: NDArray[np.intp] = np.array(codes, dtype=np.intp)
        self._answered: NDArray[np.bool_] = np.array(
            [row.symptom is not None for row in rows], dtype=bool
        )
        self._symptomatic: NDArray[np.bool_] = np.array(
            [row.symptom is True for row in rows], dtype=bool
        )
        self._measures = {
            name: _numeric_column([getattr(row, name) for row in rows]) for name in _MEASURE_NAMES
        }

    def __len__(self) -> int:
        """Return the number of observations in the frame.

        Returns:
            The number of rows.
        """
        return len(self._keys)

    @property
    def keys(self) -> list[str]:
        """Return the ordered row keys.

        Returns:
            A copy of the row keys in input order.
        """
        return self._keys.copy()

    @property
    def specs(self) -> Mapping[str, FeatureSpec]:
        """Return read-only feature declarations indexed by name.

        Returns:
            The shared read-only mapping of declarations, preserving their order.
        """
        return self._specs

    @property
    def answered(self) -> NDArray[np.bool_]:
        """Identify rows whose signal supplied an answer.

        Returns:
            A boolean mask aligned to the input rows.
        """
        return self._answered

    @property
    def symptomatic(self) -> NDArray[np.bool_]:
        """Identify rows whose signal flagged the selected symptom.

        Returns:
            A boolean mask that excludes unanswered rows.
        """
        return self._symptomatic

    @property
    def group_codes(self) -> NDArray[np.intp]:
        """Identify the resampling group associated with each row.

        Returns:
            Integer codes from zero to one less than the number of groups.
        """
        return self._group_codes

    @property
    def n_groups(self) -> int:
        """Return the number of distinct sampling groups.

        Returns:
            The number of groups represented in the frame.
        """
        return self._n_groups

    def column(self, feature: str) -> _FeatureColumn:
        """Return a declared feature's aligned column.

        Args:
            feature: Name of the declared feature.

        Returns:
            The feature column, aligned to the input rows.

        Raises:
            ValueError: If the feature was not declared, listing the known names.
        """
        if feature not in self._values:
            raise ValueError(f"unknown feature {feature!r}; known features: {list(self._specs)}")
        return self._values[feature]

    def measure(self, name: Literal["audio_s", "cost", "wall_s"]) -> NDArray[np.float64]:
        """Return one aligned numeric impact measure.

        Args:
            name: The measure to retrieve.

        Returns:
            A float64 column with NaN where the measure is absent.

        Raises:
            ValueError: If the measure name is not supported.
        """
        if name not in self._measures:
            raise ValueError(f"unknown measure {name!r}; known measures: {list(_MEASURE_NAMES)}")
        return self._measures[name]


def _validate_row(row: Observation, specs: Mapping[str, FeatureSpec]) -> None:
    """Refuse undeclared or mistyped features, symptoms and measures on one row.

    Args:
        row: The observation to validate.
        specs: Declared features indexed by name.

    Raises:
        ValueError: If a value does not match its contract.
    """
    if row.symptom is not None and type(row.symptom) is not bool:
        raise ValueError(f"invalid symptom on row {row.key!r}")
    for name, value in row.features.items():
        if name not in specs:
            raise ValueError(f"unknown feature {name!r} on row {row.key!r}")
        if value is not None and not _matches_kind(value, specs[name].kind):
            raise ValueError(f"feature {name!r} has wrong kind on row {row.key!r}")
    for name in _MEASURE_NAMES:
        value = getattr(row, name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int | float)):
            raise ValueError(f"measure {name!r} is not numeric on row {row.key!r}")


def _matches_kind(value: FeatureValue, kind: str) -> bool:
    """Return whether a nonmissing feature value matches its declared kind.

    Args:
        value: Feature value to validate.
        kind: Declared feature kind.

    Returns:
        Whether the value matches the kind without coercion.
    """
    if kind == "float":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "bool":
        return isinstance(value, bool)
    return isinstance(value, str)


def _numeric_column(values: Sequence[FeatureValue]) -> NDArray[np.float64]:
    """Convert validated numbers and missing values to a float64 column.

    Args:
        values: Numeric values or None in row order.

    Returns:
        A float64 column with missing values represented as NaN.
    """
    return np.array([np.nan if value is None else value for value in values], dtype=np.float64)
