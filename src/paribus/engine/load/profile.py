"""The load profile: how many recordings are in flight at once, and how that changes.

From the arrivals (start and duration of every request) this module computes what a
fleet is sized for: the concurrency curve (requests in flight over time), its peak and
percentiles, how many arrive per window, and how long they are. Concurrency here counts
requests that are live for their audio duration, as in streaming ASR; an offline pipeline
turns the same arrivals into work with `window_s` sums, which the GPU sizing uses.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from paribus.engine.load.arrivals import Arrival

# Percentiles reported for concurrency and for durations.
_PERCENTILES = (0.5, 0.95, 0.99)


@dataclass(frozen=True)
class LoadProfile:
    """What a traffic log says about load.

    Attributes:
        arrivals: How many requests there are.
        span_s: Time from the first arrival to the end of the last request.
        total_audio_s: Seconds of audio over all requests.
        peak_concurrency: The most requests in flight at one moment.
        peak_at_s: When the peak first happens, in seconds from the first arrival.
        mean_concurrency: Concurrency averaged over the span.
        concurrency_p50: Median concurrency over the span, weighted by time.
        concurrency_p95: 95th percentile of concurrency over the span, weighted by time.
        concurrency_p99: 99th percentile of concurrency over the span, weighted by time.
        window_s: Length of the windows below.
        arrivals_per_window: Requests that start in each window, from time 0.
        audio_s_per_window: Seconds of audio of the requests that start in each window.
        duration_p50: Median request duration, in seconds.
        duration_p95: 95th percentile of request duration, in seconds.
        duration_max: Longest request, in seconds.
    """

    arrivals: int
    span_s: float
    total_audio_s: float
    peak_concurrency: int
    peak_at_s: float
    mean_concurrency: float
    concurrency_p50: float
    concurrency_p95: float
    concurrency_p99: float
    window_s: float
    arrivals_per_window: tuple[int, ...]
    audio_s_per_window: tuple[float, ...]
    duration_p50: float
    duration_p95: float
    duration_max: float


def concurrency_curve(arrivals: Sequence[Arrival]) -> list[tuple[float, int]]:
    """Return the requests in flight as a step function: `(time, count from then on)`.

    A request is in flight from its start up to, not including, its end, so one that
    starts the moment another ends does not overlap it. A zero-length request is never
    in flight. The curve ends with the count 0 at the last end.

    Args:
        arrivals: The requests, in any order.

    Returns:
        Points ordered by time, one per moment the count changes.
    """
    events: list[tuple[float, int]] = []
    for arrival in arrivals:
        if arrival.duration_s > 0:
            events.append((arrival.start_s, 1))
            events.append((arrival.start_s + arrival.duration_s, -1))
    events.sort()  # at one time, -1 sorts before +1: an end frees its slot first
    curve: list[tuple[float, int]] = []
    count = 0
    for time, change in events:
        count += change
        if curve and curve[-1][0] == time:
            curve[-1] = (time, count)
        else:
            curve.append((time, count))
    return curve


def weighted_quantile(values: Sequence[tuple[float, float]], q: float) -> float:
    """Return the smallest value whose cumulative weight reaches the share `q`.

    Args:
        values: `(value, weight)` pairs, any order, total weight above 0.
        q: The share, between 0 and 1.
    """
    ordered = sorted(values)
    needed = q * sum(weight for _, weight in ordered)
    reached = 0.0
    for value, weight in ordered:
        reached += weight
        if reached >= needed - 1e-12:
            return value
    return ordered[-1][0]


def quantile(values: Sequence[float], q: float) -> float:
    """Return the nearest-rank quantile of `values` (non-empty), between 0 and 1."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def build_profile(arrivals: Sequence[Arrival], window_s: float = 60.0) -> LoadProfile:
    """Summarise a traffic log as a load profile.

    Args:
        arrivals: The requests, from `build_arrivals`, at least one.
        window_s: Length of the windows the arrival counts and audio are summed in.

    Returns:
        The profile; concurrency percentiles are weighted by time over the whole span.

    Raises:
        ValueError: If there are no arrivals or `window_s` is not positive.
    """
    if not arrivals:
        raise ValueError("no arrivals")
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    curve = concurrency_curve(arrivals)
    spans = _held(curve)
    span_s = sum(length for _, length in spans)
    peak, peak_at = max(((count, time) for time, count in curve), key=_peak_order, default=(0, 0.0))
    counts, audio = _windows(arrivals, window_s)
    durations = [arrival.duration_s for arrival in arrivals]
    quantiles = [weighted_quantile(spans, q) if span_s else 0.0 for q in _PERCENTILES]
    return LoadProfile(
        arrivals=len(arrivals),
        span_s=span_s,
        total_audio_s=sum(durations),
        peak_concurrency=peak,
        peak_at_s=peak_at,
        mean_concurrency=sum(c * length for c, length in spans) / span_s if span_s else 0.0,
        concurrency_p50=quantiles[0],
        concurrency_p95=quantiles[1],
        concurrency_p99=quantiles[2],
        window_s=window_s,
        arrivals_per_window=tuple(counts),
        audio_s_per_window=tuple(audio),
        duration_p50=quantile(durations, 0.5),
        duration_p95=quantile(durations, 0.95),
        duration_max=max(durations),
    )


def _peak_order(point: tuple[int, float]) -> tuple[int, float]:
    """Order `(count, time)` points by count, the earlier time winning a tie."""
    return point[0], -point[1]


def _held(curve: Sequence[tuple[float, int]]) -> list[tuple[float, float]]:
    """Turn a step curve into `(count, seconds it lasts)` pairs from the first point on."""
    return [(float(count), later - time) for (time, count), (later, _) in pairwise(curve)]


def _windows(arrivals: Sequence[Arrival], window_s: float) -> tuple[list[int], list[float]]:
    """Count the requests, and sum their audio, by the window each one starts in."""
    last = max(arrival.start_s for arrival in arrivals)
    size = int(last // window_s) + 1
    counts = [0] * size
    audio = [0.0] * size
    for arrival in arrivals:
        index = int(arrival.start_s // window_s)
        counts[index] += 1
        audio[index] += arrival.duration_s
    return counts, audio
