"""What one transcription request costs: the pipeline's cost model.

A fix is worth making only if it is worth its price, so every transcription is priced
the way the pipeline is really billed (architecture section 8). There are two kinds of
bill:

- **per-audio**: a hosted API bills the audio sent, by its own unit, rounding and
  minimum per request, sometimes once per channel, sometimes with a fee per request. The
  rounding and the minimum are kept exactly, because they decide whether a fix that
  shortens audio but sends more requests saves money or costs it.
- **compute**: a model on one's own GPU costs the time the GPU is busy: the request's
  wall time at an hourly price.

A cost model is built from the pipeline's YAML by `build_cost`; another kind of bill is
added with `register_cost` from a plugin, the way ASR types are.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.registry import Registry

# How close to a whole number of billing increments a duration may be and still count as
# that number, so float noise (60.000000001 s) is not billed one increment more.
_ROUNDING_SLACK = 1e-9


@dataclass(frozen=True)
class Usage:
    """What one transcription request used, the input to every cost model.

    Attributes:
        audio_s: Duration of the audio sent, in seconds.
        channels: Channels in the audio sent.
        wall_s: Wall time of the request, in seconds, as the pipeline measured it.
    """

    audio_s: float
    channels: int
    wall_s: float


class CostModel(Protocol):
    """Prices one transcription request."""

    def cost(self, usage: Usage) -> float:
        """Return the price of one request, in the model's currency."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return the model's settings, for a run's record and the report."""
        ...


class CostConfig(BaseModel):
    """Settings every cost model has.

    Attributes:
        type: The registered cost model type.
        currency: The currency prices are given in, as written in reports.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    currency: str = "USD"


class PerAudioConfig(CostConfig):
    """A bill by audio duration, as hosted ASR APIs charge.

    Attributes:
        type: Always `per-audio`.
        price: Price of one `unit_s` of billed audio.
        unit_s: Seconds of audio `price` is quoted for: 60 for a price per minute.
        increment_s: The step billed audio is rounded up to (15 s, 1 s); None bills the
            exact duration.
        minimum_s: Seconds billed at least, per request (and per channel, see below).
        per_request: A fixed fee per request, on top of the audio.
        per_channel: Whether each channel is billed as its own audio, as some APIs bill
            multichannel requests.
    """

    type: Literal["per-audio"] = "per-audio"
    price: float = Field(ge=0)
    unit_s: float = Field(default=60.0, gt=0)
    increment_s: float | None = Field(default=None, gt=0)
    minimum_s: float = Field(default=0.0, ge=0)
    per_request: float = Field(default=0.0, ge=0)
    per_channel: bool = False


class PerAudioCost:
    """Prices a request by its billed audio: rounded up, at least the minimum."""

    def __init__(self, config: PerAudioConfig) -> None:
        """Keep the settings; nothing to load."""
        self.config = config

    def cost(self, usage: Usage) -> float:
        """Return the price of the billed audio plus the request fee."""
        config = self.config
        billed = max(config.minimum_s, _rounded_up(usage.audio_s, config.increment_s))
        if config.per_channel:
            billed *= usage.channels
        return billed / config.unit_s * config.price + config.per_request

    def describe(self) -> dict[str, Any]:
        """Return the settings as YAML would write them."""
        return self.config.model_dump(mode="json")


class ComputeConfig(CostConfig):
    """A bill by busy time, for a model on one's own hardware.

    Attributes:
        type: Always `compute`.
        price_per_hour: Price of one hour of the machine (or the GPU share) the model
            runs on.
    """

    type: Literal["compute"] = "compute"
    price_per_hour: float = Field(ge=0)


class ComputeCost:
    """Prices a request by its wall time: the machine is paid for while it waits too."""

    def __init__(self, config: ComputeConfig) -> None:
        """Keep the settings; nothing to load."""
        self.config = config

    def cost(self, usage: Usage) -> float:
        """Return the hourly price times the request's wall time."""
        return usage.wall_s / 3600 * self.config.price_per_hour

    def describe(self) -> dict[str, Any]:
        """Return the settings as YAML would write them."""
        return self.config.model_dump(mode="json")


def _rounded_up(seconds: float, increment: float | None) -> float:
    """Round `seconds` up to a whole number of `increment`s; None leaves it as it is."""
    if increment is None:
        return seconds
    return math.ceil(seconds / increment - _ROUNDING_SLACK) * increment


# Cost model types by the `type` key of their config.
COSTS: Registry[CostConfig, CostModel] = Registry("cost model")


def register_cost[C: CostConfig](
    cost_type: str, config_cls: type[C], factory: Callable[[C], CostModel]
) -> None:
    """Make `cost_type` buildable by `build_cost`; a type can be registered only once.

    Raises:
        ValueError: If `cost_type` is already registered.
    """
    COSTS.register(cost_type, config_cls, factory)


def build_cost(raw: Mapping[str, Any]) -> CostModel:
    """Build a cost model from its YAML settings, validated by the config of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return COSTS.build(raw)


register_cost("per-audio", PerAudioConfig, PerAudioCost)
register_cost("compute", ComputeConfig, ComputeCost)
