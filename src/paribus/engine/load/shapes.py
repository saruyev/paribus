"""Synthetic traffic shapes: what-if scenarios for a load profile.

When the user has no log of real arrivals, a shape stands in for one: a steady rate, a
daily cycle, or bursts on a base rate. Every shape is a list of constant-rate segments
(`Segment`) filled by a Poisson process, so the three types differ only in how the
segments are laid out. Durations are drawn with replacement from durations the user
gives, normally those of real records, so the audio length is real and only the timing is
invented.

A shape is a scenario to size a fleet against, not evidence about the user's traffic:
reports mark it as synthetic. Shapes are registered as arrival sources, so
`build_arrivals({"type": "poisson", ...})` works like the `csv` source.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from paribus.engine.load.arrivals import (
    Arrival,
    ArrivalConfig,
    from_absolute,
    register_arrivals,
)


@dataclass(frozen=True)
class Segment:
    """A stretch of time with a constant arrival rate.

    Attributes:
        length_s: How long the stretch lasts, in seconds.
        rate_per_s: Mean arrivals per second inside it.
    """

    length_s: float
    rate_per_s: float


class ShapeConfig(ArrivalConfig):
    """Settings every synthetic shape has.

    Attributes:
        durations_s: Audio durations to draw from, with replacement; normally those of
            the user's real records.
        seed: Seed of the random generator: the same settings give the same arrivals.
    """

    durations_s: list[float] = Field(min_length=1)
    seed: int = 0

    @model_validator(mode="after")
    def _durations_not_negative(self) -> "ShapeConfig":
        """Refuse a negative duration, as a log would be refused."""
        if min(self.durations_s) < 0:
            raise ValueError("durations_s must not be negative")
        return self


class PoissonConfig(ShapeConfig):
    """A steady rate.

    Attributes:
        type: Always `poisson`.
        rate_per_s: Mean arrivals per second.
        horizon_s: Length of the traffic, in seconds.
    """

    type: Literal["poisson"] = "poisson"
    rate_per_s: float = Field(gt=0)
    horizon_s: float = Field(gt=0)


class DiurnalConfig(ShapeConfig):
    """A cycle of rates, repeated: the hours of a day, the days of a week.

    Attributes:
        type: Always `diurnal`.
        rates_per_s: Mean arrivals per second in each step of one cycle.
        step_s: Length of one step, 3600 for hourly rates.
        cycles: How many times the cycle repeats.
    """

    type: Literal["diurnal"] = "diurnal"
    rates_per_s: list[float] = Field(min_length=1)
    step_s: float = Field(default=3600.0, gt=0)
    cycles: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _rates_not_negative(self) -> "DiurnalConfig":
        """Refuse a negative rate."""
        if min(self.rates_per_s) < 0:
            raise ValueError("rates_per_s must not be negative")
        return self


class BurstyConfig(ShapeConfig):
    """A base rate with regular bursts on top.

    Attributes:
        type: Always `bursty`.
        base_rate_per_s: Mean arrivals per second between bursts.
        burst_rate_per_s: Mean arrivals per second inside a burst.
        period_s: Time from the start of one burst to the start of the next.
        burst_s: How long a burst lasts; shorter than `period_s`.
        horizon_s: Length of the traffic, in seconds.
    """

    type: Literal["bursty"] = "bursty"
    base_rate_per_s: float = Field(ge=0)
    burst_rate_per_s: float = Field(gt=0)
    period_s: float = Field(gt=0)
    burst_s: float = Field(gt=0)
    horizon_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _burst_fits_in_period(self) -> "BurstyConfig":
        """Refuse a burst as long as its period: there would be no base traffic."""
        if self.burst_s >= self.period_s:
            raise ValueError("burst_s must be shorter than period_s")
        return self


def poisson_arrivals(
    segments: Sequence[Segment], durations_s: Sequence[float], seed: int
) -> list[Arrival]:
    """Fill consecutive segments with a Poisson process and draw a duration for each arrival.

    In each segment the number of arrivals is Poisson with mean `rate * length`, placed
    uniformly inside it, which is exactly a Poisson process of that rate.

    Args:
        segments: Constant-rate stretches, laid one after another from time 0.
        durations_s: Durations to draw from, with replacement.
        seed: Seed of the random generator.

    Returns:
        The arrivals ordered by start, the first at 0.

    Raises:
        ValueError: If the segments produced no arrival (rates too low for the horizon).
    """
    rng = np.random.default_rng(seed)
    starts: list[float] = []
    begin = 0.0
    for segment in segments:
        count = int(rng.poisson(segment.rate_per_s * segment.length_s))
        starts.extend(begin + rng.uniform(0.0, segment.length_s, size=count))
        begin += segment.length_s
    drawn = rng.choice(np.asarray(durations_s, dtype=float), size=len(starts))
    return from_absolute(Arrival(s, float(d)) for s, d in zip(starts, drawn, strict=True))


class PoissonArrivals:
    """A steady-rate shape."""

    def __init__(self, config: PoissonConfig) -> None:
        """Keep the settings; nothing is drawn until `arrivals`."""
        self.config = config

    def arrivals(self) -> list[Arrival]:
        """Draw the arrivals of one run of the process."""
        config = self.config
        segments = [Segment(config.horizon_s, config.rate_per_s)]
        return poisson_arrivals(segments, config.durations_s, config.seed)


class DiurnalArrivals:
    """A repeating cycle of rates."""

    def __init__(self, config: DiurnalConfig) -> None:
        """Keep the settings; nothing is drawn until `arrivals`."""
        self.config = config

    def arrivals(self) -> list[Arrival]:
        """Draw the arrivals, one segment per step of every cycle."""
        config = self.config
        segments = [Segment(config.step_s, rate) for rate in config.rates_per_s] * config.cycles
        return poisson_arrivals(segments, config.durations_s, config.seed)


class BurstyArrivals:
    """A base rate with regular bursts."""

    def __init__(self, config: BurstyConfig) -> None:
        """Keep the settings; nothing is drawn until `arrivals`."""
        self.config = config

    def arrivals(self) -> list[Arrival]:
        """Draw the arrivals: each period starts with a burst, then the base rate."""
        config = self.config
        segments: list[Segment] = []
        begin = 0.0
        while begin < config.horizon_s:
            burst = min(config.burst_s, config.horizon_s - begin)
            segments.append(Segment(burst, config.burst_rate_per_s))
            rest = min(config.period_s - config.burst_s, config.horizon_s - begin - burst)
            if rest > 0:
                segments.append(Segment(rest, config.base_rate_per_s))
            begin += config.period_s
        return poisson_arrivals(segments, config.durations_s, config.seed)


register_arrivals("poisson", PoissonConfig, PoissonArrivals)
register_arrivals("diurnal", DiurnalConfig, DiurnalArrivals)
register_arrivals("bursty", BurstyConfig, BurstyArrivals)
