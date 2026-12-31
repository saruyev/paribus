"""Tests for paribus.engine.load.sizing: hand-checked GPU counts."""

import pytest
from pydantic import ValidationError

from paribus.components.asr.cost import ComputeConfig
from paribus.engine.load.arrivals import Arrival
from paribus.engine.load.profile import build_profile
from paribus.engine.load.sizing import ServiceModel, fleet_cost_per_hour, gpus_needed


def test_realtime_sizes_by_requests_in_flight() -> None:
    """100 live streams at 40x and 100% use need 2.5 GPUs, so 3 whole ones."""
    arrivals = [Arrival(0, 1000) for _ in range(100)]
    service = ServiceModel(mode="realtime", throughput_x=40, utilisation=1)

    estimate = gpus_needed(build_profile(arrivals), service)

    assert estimate.peak == pytest.approx(2.5)
    assert estimate.peak_gpus == 3


def test_headroom_raises_the_count() -> None:
    """Planning for 50% use of a GPU doubles what the same load needs."""
    arrivals = [Arrival(0, 1000) for _ in range(40)]
    full = ServiceModel(throughput_x=40, utilisation=1)
    half = ServiceModel(throughput_x=40, utilisation=0.5)
    profile = build_profile(arrivals)

    assert gpus_needed(profile, full).peak_gpus == 1
    assert gpus_needed(profile, half).peak_gpus == 2


def test_offline_sizes_by_audio_per_window() -> None:
    """A busy window of 6000 audio s in 60 s is 100 audio s/s: 2.5 GPUs at 40x."""
    arrivals = [Arrival(0, 3000), Arrival(30, 3000), Arrival(70, 60)]
    service = ServiceModel(mode="offline", throughput_x=40, utilisation=1)

    estimate = gpus_needed(build_profile(arrivals, window_s=60), service)

    assert estimate.peak == pytest.approx(2.5)
    assert estimate.mean == pytest.approx((100 + 1) / 2 / 40)
    assert estimate.peak_gpus == 3


def test_exact_fit_is_not_rounded_up() -> None:
    """Float noise must not turn exactly 2 GPUs into 3."""
    arrivals = [Arrival(0, 100) for _ in range(80)]

    estimate = gpus_needed(build_profile(arrivals), ServiceModel(throughput_x=40, utilisation=1))

    assert estimate.peak_gpus == 2


def test_fleet_cost_uses_whole_gpus() -> None:
    """Three GPUs at 2.5 per hour cost 7.5 per hour."""
    arrivals = [Arrival(0, 1000) for _ in range(100)]
    estimate = gpus_needed(build_profile(arrivals), ServiceModel(throughput_x=40, utilisation=1))

    assert fleet_cost_per_hour(estimate, ComputeConfig(price_per_hour=2.5)) == pytest.approx(7.5)


def test_service_model_refuses_nonsense() -> None:
    """Zero throughput and a utilisation above 100% are refused."""
    with pytest.raises(ValidationError):
        ServiceModel(throughput_x=0)
    with pytest.raises(ValidationError):
        ServiceModel(throughput_x=10, utilisation=1.5)
