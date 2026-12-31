"""Tests for paribus.engine.load.shapes: seeded Poisson shapes with real durations."""

from itertools import pairwise

import pytest
from pydantic import ValidationError

from paribus.engine.load.arrivals import build_arrivals
from paribus.engine.load.shapes import Segment, poisson_arrivals


def test_poisson_is_repeatable_and_draws_given_durations() -> None:
    """The same seed gives the same arrivals, and durations come only from the pool."""
    raw = {"type": "poisson", "rate_per_s": 2.0, "horizon_s": 100.0, "durations_s": [5.0, 30.0]}

    first = build_arrivals(raw).arrivals()
    second = build_arrivals(raw).arrivals()

    assert first == second
    assert first[0].start_s == 0.0
    assert {arrival.duration_s for arrival in first} == {5.0, 30.0}
    assert 150 < len(first) < 250  # mean 200, far beyond any plausible seed


def test_diurnal_puts_traffic_where_the_rate_is() -> None:
    """A step with rate 0 gets no arrivals; the busy step gets all of them."""
    raw = {
        "type": "diurnal",
        "rates_per_s": [0.0, 1.0],
        "step_s": 1000.0,
        "durations_s": [1.0],
    }

    starts = [arrival.start_s for arrival in build_arrivals(raw).arrivals()]
    origin = min(starts)

    assert len(starts) > 800  # mean 1000
    assert max(starts) - origin < 1000.0  # all inside one step's length


def test_bursty_has_more_traffic_inside_bursts() -> None:
    """With no base traffic, arrivals come in three clusters with silence between them."""
    raw = {
        "type": "bursty",
        "base_rate_per_s": 0.0,
        "burst_rate_per_s": 5.0,
        "period_s": 100.0,
        "burst_s": 10.0,
        "horizon_s": 300.0,
        "durations_s": [1.0],
    }

    arrivals = build_arrivals(raw).arrivals()

    starts = [arrival.start_s for arrival in arrivals]
    long_gaps = [later - earlier for earlier, later in pairwise(starts) if later - earlier > 50]

    assert len(long_gaps) == 2  # three bursts, nothing between them


def test_no_arrivals_is_an_error_not_an_empty_profile() -> None:
    """A shape too thin for its horizon fails loudly instead of returning nothing."""
    with pytest.raises(ValueError, match="no arrivals"):
        poisson_arrivals([Segment(1.0, 0.0)], [1.0], seed=0)


def test_bad_settings_fail_before_drawing() -> None:
    """A burst as long as its period, or a negative duration, is refused by the config."""
    bursty = {
        "type": "bursty",
        "base_rate_per_s": 1.0,
        "burst_rate_per_s": 5.0,
        "period_s": 10.0,
        "burst_s": 10.0,
        "horizon_s": 100.0,
        "durations_s": [1.0],
    }
    with pytest.raises(ValidationError, match="shorter than period_s"):
        build_arrivals(bursty)
    with pytest.raises(ValidationError, match="negative"):
        build_arrivals(
            {"type": "poisson", "rate_per_s": 1.0, "horizon_s": 1.0, "durations_s": [-1.0]}
        )
