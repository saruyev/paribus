"""Tests for paribus.engine.features: feature specs, rows and the pack registry."""

from collections.abc import Iterator, Sequence
from typing import Literal

import pytest
from pydantic import ValidationError

from paribus.engine import features as features_module
from paribus.engine.features import (
    FeaturePack,
    FeatureRow,
    FeatureSpec,
    PackConfig,
    RecordContext,
    build_pack,
    register_pack,
)


class _ConstConfig(PackConfig):
    """Settings of a fake pack that reports one fixed value."""

    type: Literal["const"] = "const"
    value: float = 1.0


class _ConstPack:
    """A fake pack: `const` = the configured value, on one mixed row."""

    def __init__(self, config: _ConstConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the config's label."""
        return self.config.label

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Declare the one feature."""
        return [FeatureSpec(name="const", kind="float", means="A fixed value.")]

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return the value on one row about the whole record."""
        return [FeatureRow(context.record.id, None, {"const": self.config.value})]


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    """Give each test the registry as it was, so test packs never leak."""
    with features_module.PACKS.restored():
        yield


def test_build_pack_validates_and_builds() -> None:
    """A registered pack is built from its settings and labelled by name, else type."""
    register_pack("const", _ConstConfig, _ConstPack)

    pack: FeaturePack = build_pack({"type": "const", "value": 2.0})

    assert pack.name == "const"
    assert [spec.name for spec in pack.specs] == ["const"]
    assert build_pack({"type": "const", "name": "c2"}).name == "c2"


def test_a_pack_type_cannot_be_registered_twice() -> None:
    """A second registration under one type is refused, so a plugin cannot replace one."""
    register_pack("const", _ConstConfig, _ConstPack)
    with pytest.raises(ValueError, match="feature pack type 'const' is already registered"):
        register_pack("const", _ConstConfig, _ConstPack)


def test_build_pack_names_the_known_types() -> None:
    """An unknown type lists the registered ones, built-in packs included."""
    register_pack("const", _ConstConfig, _ConstPack)
    with pytest.raises(
        ValueError,
        match="unknown feature pack type 'x', known: asr_model, asr_output, audio, const",
    ):
        build_pack({"type": "x"})


def test_a_spec_needs_a_snake_case_name_a_kind_and_a_meaning() -> None:
    """Names are what slice rules are written in; an empty meaning tells the agent nothing."""
    spec = FeatureSpec(name="speech_ratio", kind="float", means="Share of speech.")
    assert spec.unit == ""
    with pytest.raises(ValidationError, match="name"):
        FeatureSpec(name="Speech Ratio", kind="float", means="x")
    with pytest.raises(ValidationError, match="kind"):
        FeatureSpec(name="x", kind="text", means="x")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="means"):
        FeatureSpec(name="x", kind="float", means="")
