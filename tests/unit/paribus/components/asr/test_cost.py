"""Tests for cost models: per-audio billing with rounding and minimums, compute by wall time."""

from typing import Any

import pytest
from pydantic import ValidationError

from paribus.components.asr.cost import (
    COSTS,
    CostConfig,
    Usage,
    build_cost,
    register_cost,
)


def _usage(audio_s: float, channels: int = 1, wall_s: float = 0.0) -> Usage:
    """A request's usage, with defaults for the fields a test does not care about."""
    return Usage(audio_s=audio_s, channels=channels, wall_s=wall_s)


def test_per_audio_exact_duration_by_default() -> None:
    """Without an increment, the exact duration is billed: 90 s at $0.006/min."""
    model = build_cost({"type": "per-audio", "price": 0.006})
    assert model.cost(_usage(90)) == pytest.approx(0.009)


def test_per_audio_rounds_up_to_increment() -> None:
    """16 s with a 15 s increment bills 30 s; exactly 30 s stays 30 s."""
    model = build_cost({"type": "per-audio", "price": 1.0, "unit_s": 1, "increment_s": 15})
    assert model.cost(_usage(16)) == pytest.approx(30)
    assert model.cost(_usage(30)) == pytest.approx(30)


def test_per_audio_float_noise_is_not_an_extra_increment() -> None:
    """A duration a hair over a whole increment, from float maths, is not rounded up."""
    model = build_cost({"type": "per-audio", "price": 1.0, "unit_s": 1, "increment_s": 1})
    assert model.cost(_usage(0.1 + 0.2 + 2.7)) == pytest.approx(3)


def test_per_audio_minimum_and_fee_make_short_requests_dear() -> None:
    """Two 5 s requests with a 15 s minimum and a fee cost more than one 10 s request."""
    model = build_cost(
        {"type": "per-audio", "price": 1.0, "unit_s": 1, "minimum_s": 15, "per_request": 2}
    )
    assert model.cost(_usage(10)) == pytest.approx(17)
    assert 2 * model.cost(_usage(5)) == pytest.approx(34)


def test_per_audio_per_channel_bills_each_channel() -> None:
    """A stereo request billed per channel costs twice the mono price."""
    model = build_cost({"type": "per-audio", "price": 1.0, "unit_s": 1, "per_channel": True})
    assert model.cost(_usage(10, channels=2)) == pytest.approx(20)


def test_compute_bills_wall_time() -> None:
    """Half a minute of wall time at $1.20/h is one cent, whatever the audio length."""
    model = build_cost({"type": "compute", "price_per_hour": 1.2})
    assert model.cost(_usage(600, wall_s=30)) == pytest.approx(0.01)


def test_describe_returns_settings() -> None:
    """The settings come back as written, defaults included, for the run's record."""
    described = build_cost({"type": "compute", "price_per_hour": 1.2}).describe()
    assert described == {"type": "compute", "currency": "USD", "price_per_hour": 1.2}


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "per-audio", "price": -1},
        {"type": "per-audio", "price": 1, "unit_s": 0},
        {"type": "per-audio", "price": 1, "increment_s": 0},
        {"type": "per-audio", "price": 1, "pricee": 2},
        {"type": "compute"},
    ],
)
def test_bad_settings_fail(raw: dict[str, Any]) -> None:
    """Negative prices, zero units, typos and missing prices fail when the YAML is read."""
    with pytest.raises(ValidationError):
        build_cost(raw)


def test_unknown_type_names_the_known_ones() -> None:
    """An unknown type says which types exist."""
    with pytest.raises(ValueError, match="compute, per-audio"):
        build_cost({"type": "per-token"})


def test_plugin_cost_model() -> None:
    """A plugin registers its own bill the way built-ins do."""

    class _Flat:
        """A flat fee per request, whatever was sent."""

        def __init__(self, config: CostConfig) -> None:
            """Keep nothing; the fee is fixed."""

        def cost(self, usage: Usage) -> float:
            """Return the fixed fee."""
            return 0.5

        def describe(self) -> dict[str, Any]:
            """Return the type only."""
            return {"type": "flat"}

    with COSTS.restored():
        register_cost("flat", CostConfig, _Flat)
        assert build_cost({"type": "flat"}).cost(_usage(1000)) == 0.5
