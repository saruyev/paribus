"""Represent interpretable conjunctions and evaluate them over a shared feature frame.

The textual form is intended for reports and user input, so quoted categories can contain
spaces or the word "and" without being mistaken for another condition.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from paribus.engine.slices.frame import Frame

type _Operator = Literal["<", "<=", ">", ">=", "==", "!="]

_CONDITION = re.compile(
    r"\s*([a-z][a-z0-9_]*)\s*(<=|>=|==|!=|<|>)\s*"
    r"('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|[^\s<>=!'\"]+)"
)
_SEPARATOR = re.compile(r"\s+and(?:\s+|\Z)", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")
_WORD = re.compile(r"[\w-]+\Z")


@dataclass(frozen=True)
class Condition:
    """One comparison against a feature; missing values never match, even for inequality.

    Attributes:
        feature: Name of the feature to compare.
        op: Comparison operator, with ordering limited to numeric features.
        value: Numeric threshold, category, or boolean to compare against.
    """

    feature: str
    op: _Operator
    value: float | str | bool

    def mask(self, frame: Frame) -> npt.NDArray[np.bool_]:
        """Evaluate this comparison, excluding missing values before returning matches.

        Args:
            frame: Observations and feature kinds used to interpret the comparison.

        Returns:
            A boolean array aligned to the rows of the frame.

        Raises:
            ValueError: If the feature, operator, or value type is incompatible.
        """
        column = frame.column(self.feature)
        kind = frame.specs[self.feature].kind
        numeric = kind in ("float", "int")
        valid_value = (
            isinstance(self.value, (int, float)) and not isinstance(self.value, bool)
            if numeric
            else isinstance(self.value, bool if kind == "bool" else str)
        )
        if not valid_value:
            raise ValueError(f"value {self.value!r} does not match {kind} feature {self.feature!r}")
        if self.op not in ("<", "<=", ">", ">=", "==", "!="):
            raise ValueError(f"unknown operator {self.op!r}")
        if not numeric and self.op not in ("==", "!="):
            raise ValueError(f"ordering is not supported for {kind} feature {self.feature!r}")

        present = (
            ~np.isnan(column)
            if numeric
            else np.fromiter(
                (value is not None for value in column), dtype=np.bool_, count=len(frame)
            )
        )
        operations = {
            "<": np.less,
            "<=": np.less_equal,
            ">": np.greater,
            ">=": np.greater_equal,
            "==": np.equal,
            "!=": np.not_equal,
        }
        return np.asarray(present & operations[self.op](column, self.value), dtype=np.bool_)

    def describe(self) -> str:
        """Return a parseable comparison with quoted categories and lowercase booleans.

        Returns:
            A human-readable representation of this condition.
        """
        value = str(self.value).lower() if isinstance(self.value, bool) else repr(self.value)
        return f"{self.feature} {self.op} {value}"


@dataclass(frozen=True)
class Slice:
    """A nonempty conjunction of feature conditions.

    Attributes:
        conditions: Comparisons that must all hold for a row to belong to the slice.
    """

    conditions: tuple[Condition, ...]

    def __post_init__(self) -> None:
        """Reject an empty rule, which would otherwise match every observation.

        Raises:
            ValueError: If no conditions were supplied.
        """
        if not self.conditions:
            raise ValueError("a slice needs at least one condition")

    def mask(self, frame: Frame) -> npt.NDArray[np.bool_]:
        """Return the rows satisfying every condition in this slice.

        Args:
            frame: Observations against which to evaluate the conditions.

        Returns:
            A boolean array aligned to the rows of the frame.
        """
        result = np.ones(len(frame), dtype=np.bool_)
        for condition in self.conditions:
            result &= condition.mask(frame)
        return result

    def describe(self) -> str:
        """Join parseable descriptions of each condition into a single rule.

        Returns:
            A conjunction in the same order as the stored conditions.
        """
        return " and ".join(condition.describe() for condition in self.conditions)

    @classmethod
    def parse(cls, text: str) -> Slice:
        """Parse a conjunction of comparisons, respecting quoted string values.

        Args:
            text: Conditions joined by the case-insensitive word ``and``.

        Returns:
            The parsed slice, preserving the conditions' original order.

        Raises:
            ValueError: If any part is missing or malformed, including after a trailing ``and``.
        """
        conditions: list[Condition] = []
        rest = text.strip()
        while rest:
            match = _CONDITION.match(rest)
            if match is None:
                raise ValueError(f"invalid condition: {rest!r}")
            feature, op, token = match.groups()
            conditions.append(Condition(feature, cast(_Operator, op), _parse_value(token)))
            rest = rest[match.end() :]
            if not rest.strip():
                return cls(tuple(conditions))
            separator = _SEPARATOR.match(rest)
            if separator is None:
                raise ValueError(f"invalid condition separator: {rest!r}")
            rest = rest[separator.end() :]
            if not rest.strip():
                raise ValueError("missing condition after 'and'")
        raise ValueError("empty slice rule")


def _parse_value(token: str) -> float | str | bool:
    """Decode one literal without interpreting quoted categories as numbers or booleans.

    Args:
        token: A quoted string, numeric literal, boolean, or bare category.

    Returns:
        The value represented by the token.

    Raises:
        ValueError: If the token is not a supported value.
    """
    if token.startswith(("'", '"')):
        try:
            value = ast.literal_eval(token)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"invalid value: {token!r}") from exc
        if isinstance(value, str):
            return value
    elif token.lower() in ("true", "false"):
        return token.lower() == "true"
    elif _NUMBER.fullmatch(token):
        return float(token)
    elif _WORD.fullmatch(token):
        return token
    raise ValueError(f"invalid value: {token!r}")
