"""Tests for paribus.engine.registry: one type per name, validated before it is built."""

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from paribus.engine.registry import Registry


class _Config(BaseModel):
    """Settings of a fake component: its type and a positive size."""

    model_config = ConfigDict(extra="forbid")

    type: str
    size: int = 1


def test_build_validates_the_settings_before_the_factory_runs() -> None:
    """The factory gets a validated config; a bad key fails without calling it."""
    registry: Registry[_Config, int] = Registry("widget")
    registry.register("box", _Config, lambda config: config.size * 2)

    assert registry.build({"type": "box", "size": 3}) == 6
    with pytest.raises(ValidationError, match="colour"):
        registry.build({"type": "box", "colour": "red"})


def test_errors_name_the_kind_and_the_known_types() -> None:
    """A missing or unknown type says what exists; a second registration is refused."""
    registry: Registry[_Config, int] = Registry("widget")
    registry.register("box", _Config, lambda config: 0)

    with pytest.raises(ValueError, match="widget config needs a 'type', one of: box"):
        registry.build({})
    with pytest.raises(ValueError, match="unknown widget type 'ball', known: box"):
        registry.build({"type": "ball"})
    with pytest.raises(ValueError, match="widget type 'box' is already registered"):
        registry.register("box", _Config, lambda config: 1)


def test_restored_undoes_registrations_made_inside() -> None:
    """A test can register a fake type without leaking it into the next test."""
    registry: Registry[_Config, int] = Registry("widget")

    with registry.restored():
        registry.register("fake", _Config, lambda config: 0)
        assert registry.build({"type": "fake"}) == 0

    with pytest.raises(ValueError, match="unknown"):
        registry.build({"type": "fake"})


def test_prepare_validates_without_building() -> None:
    """`prepare` gives the config with defaults filled in, and builds only when asked."""
    built: list[int] = []
    registry: Registry[_Config, int] = Registry("widget")
    registry.register("box", _Config, lambda config: built.append(config.size) or config.size)

    prepared = registry.prepare({"type": "box"})

    assert prepared.config == _Config(type="box", size=1)
    assert built == []
    assert prepared.build() == 1
    assert built == [1]
