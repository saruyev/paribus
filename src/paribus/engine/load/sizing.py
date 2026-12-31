"""From a load profile to GPUs: how many a pipeline needs for a traffic shape.

The GPU budget ("at most 70 at peak") is a statement about traffic, so the number of GPUs
follows from two things: the load (`LoadProfile`) and what one GPU delivers
(`ServiceModel`). The throughput comes from a measurement of the pipeline on the target
GPU, at the batch size and concurrency it would run in production; it is an input here,
never guessed, and a throughput measured on one setup says nothing about another.

Two ways of serving are sized:

- **realtime**: a request holds its share of a GPU for as long as its audio plays, as in
  streaming ASR. The load is the number of requests in flight.
- **offline**: a request may wait; the work that arrives in a window must be done within
  that window. The load is the audio seconds that arrive per second of the window.
"""

import math
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from paribus.components.asr.cost import ComputeConfig
from paribus.engine.load.profile import LoadProfile, quantile


class ServiceModel(BaseModel):
    """What one GPU delivers, and how much of it may be used.

    Attributes:
        mode: `realtime` (sized by requests in flight) or `offline` (sized by the audio
            arriving per window, finished within that window).
        throughput_x: Seconds of audio one GPU transcribes per second of its time, that
            is 1 / RTF; 40 means 40 audio seconds per GPU second, so 40 live streams.
        utilisation: The share of a GPU's capacity that may be planned for, below 1 to
            leave headroom for bursts, retries and slower slices.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["realtime", "offline"] = "realtime"
    throughput_x: float = Field(gt=0)
    utilisation: float = Field(default=0.7, gt=0, le=1)


@dataclass(frozen=True)
class GpuEstimate:
    """GPUs needed for a traffic shape, as fractions and as whole machines.

    Attributes:
        mode: How the load was sized, as in `ServiceModel`.
        peak: GPUs needed at the highest load, as a fraction.
        p95: GPUs needed at the 95th percentile of the load, as a fraction.
        mean: GPUs needed at the average load, as a fraction.
        peak_gpus: `peak` rounded up: the number to compare with a budget.
        p95_gpus: `p95` rounded up: what a fleet that may be late in the worst 5% needs.
    """

    mode: str
    peak: float
    p95: float
    mean: float
    peak_gpus: int
    p95_gpus: int


def gpus_needed(profile: LoadProfile, service: ServiceModel) -> GpuEstimate:
    """Turn a load profile into GPUs for one service model.

    Args:
        profile: The traffic, from `build_profile`.
        service: What one GPU delivers.

    Returns:
        The GPUs needed at peak, at p95 and on average.
    """
    per_gpu = service.throughput_x * service.utilisation
    if service.mode == "realtime":
        loads = (
            float(profile.peak_concurrency),
            profile.concurrency_p95,
            profile.mean_concurrency,
        )
    else:
        loads = _offline_loads(profile)
    peak, p95, mean = (load / per_gpu for load in loads)
    return GpuEstimate(
        mode=service.mode,
        peak=peak,
        p95=p95,
        mean=mean,
        peak_gpus=_whole(peak),
        p95_gpus=_whole(p95),
    )


def fleet_cost_per_hour(estimate: GpuEstimate, price: ComputeConfig) -> float:
    """Return what the peak fleet costs per hour: whole GPUs at the compute price."""
    return estimate.peak_gpus * price.price_per_hour


def _offline_loads(profile: LoadProfile) -> tuple[float, float, float]:
    """Return peak, p95 and mean audio seconds arriving per second of the window."""
    rates = [audio / profile.window_s for audio in profile.audio_s_per_window]
    return max(rates), quantile(rates, 0.95), sum(rates) / len(rates)


def _whole(gpus: float) -> int:
    """Round a fraction of GPUs up, ignoring float noise (3.0000000001 is 3)."""
    return math.ceil(gpus - 1e-9)
