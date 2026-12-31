"""Tests for paribus.engine.load.profile: peaks and percentiles on hand-checked traffic."""

import pytest

from paribus.engine.load.arrivals import Arrival
from paribus.engine.load.profile import build_profile, concurrency_curve, quantile


def test_curve_counts_overlaps() -> None:
    """Three requests overlapping in the middle give a peak of three there."""
    arrivals = [Arrival(0, 10), Arrival(5, 10), Arrival(8, 10)]

    assert concurrency_curve(arrivals) == [(0, 1), (5, 2), (8, 3), (10, 2), (15, 1), (18, 0)]


def test_touching_requests_do_not_overlap() -> None:
    """A request that starts the moment another ends reuses its slot: the peak stays 1."""
    profile = build_profile([Arrival(0, 10), Arrival(10, 10)])

    assert profile.peak_concurrency == 1
    assert profile.span_s == 20


def test_peak_time_and_time_weighted_percentiles() -> None:
    """The peak is found where it first happens; percentiles weight by how long a count lasts."""
    # 1 in flight for 10 s, 2 for 10 s, 1 for 10 s: mean 4/3, median 1, p95 2.
    arrivals = [Arrival(0, 20), Arrival(10, 20)]

    profile = build_profile(arrivals)

    assert profile.peak_concurrency == 2
    assert profile.peak_at_s == 10
    assert profile.mean_concurrency == pytest.approx(4 / 3)
    assert profile.concurrency_p50 == 1
    assert profile.concurrency_p95 == 2


def test_windows_sum_arrivals_and_audio_by_start() -> None:
    """Requests are counted in the window they start in, with their whole audio."""
    arrivals = [Arrival(0, 30), Arrival(59, 10), Arrival(130, 5)]

    profile = build_profile(arrivals, window_s=60)

    assert profile.arrivals_per_window == (2, 0, 1)
    assert profile.audio_s_per_window == (40, 0, 5)


def test_durations_and_totals() -> None:
    """Totals and nearest-rank duration quantiles are read off the requests."""
    profile = build_profile([Arrival(0, 1), Arrival(1, 2), Arrival(2, 3), Arrival(3, 100)])

    assert profile.total_audio_s == 106
    assert profile.duration_p50 == 2
    assert profile.duration_max == 100
    assert quantile([1, 2, 3, 4], 0.95) == 4


def test_zero_length_traffic_has_no_concurrency() -> None:
    """Requests with no audio are counted but never in flight."""
    profile = build_profile([Arrival(0, 0), Arrival(5, 0)])

    assert profile.arrivals == 2
    assert profile.peak_concurrency == 0
    assert profile.span_s == 0


def test_bad_input_is_refused() -> None:
    """No arrivals and a non-positive window fail instead of returning a vague profile."""
    with pytest.raises(ValueError, match="no arrivals"):
        build_profile([])
    with pytest.raises(ValueError, match="window_s"):
        build_profile([Arrival(0, 1)], window_s=0)
