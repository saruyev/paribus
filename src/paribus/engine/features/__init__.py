"""Feature packs: interpretable values computed per record and channel, for slices and strata.

A feature pack declares its features (`FeatureSpec`: name, kind, unit and one line the
agent reads to know what the number means) and computes them from a `RecordContext`,
which hands out the audio and the shared component answers (VAD spans, tagger scores,
the transcription), each fetched once and cached by content hash (architecture
section 6).

A pack answers per channel, as every component does (section 5.1): one `FeatureRow`
per channel of the record, or one row with `channel=None` when its input does not say
which channel spoke (a transcript of all channels mixed).

Packs are built from YAML by `build_pack`; a new pack is a class plus a
`register_pack`, from a plugin or from paribus itself, never an edit of this module.
The models packs use live in `paribus.components`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from paribus.engine.features.context import Component, Components, RecordContext
from paribus.engine.registry import Registry

__all__ = [
    "Component",
    "Components",
    "FeaturePack",
    "FeatureRow",
    "FeatureSpec",
    "FeatureValue",
    "PackConfig",
    "RecordContext",
    "build_pack",
    "register_pack",
]

# A feature's value on one row; None when it cannot be computed there (no speech to
# divide by, a failed transcription), which is a value of its own, never a zero. Text is
# for categories (a codec), which slice rules compare for equality.
type FeatureValue = float | int | bool | str | None


class FeatureSpec(BaseModel):
    """What one feature is, for the agent, the report and slice search.

    Attributes:
        name: The feature's name in `FeatureRow.values` (`speech_ratio`); unique across
            the packs of one run.
        kind: Its type: `float`, `int`, `bool`, or `str` for a category.
        unit: Its unit (`s`, `dBFS`, `LUFS`); empty for a ratio or a count.
        means: One line on what it measures and its known limits.
        across_channels: How the channels' values become one value for the record (strata,
            sampling): `min`, `max`, `mean`, or `same` (the value if every channel has it,
            else none). Unset means `mean` for numbers and `same` for `str` and `bool`.
            Audio is never mixed for this; only the numbers are combined.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: Literal["float", "int", "bool", "str"]
    unit: str = ""
    means: str = Field(min_length=1)
    across_channels: Literal["min", "max", "mean", "same"] | None = None

    @model_validator(mode="after")
    def _rule_fits_kind(self) -> Self:
        """Refuse `min`, `max` and `mean` on a feature that is not a number."""
        if self.across_channels in ("min", "max", "mean") and self.kind not in ("float", "int"):
            raise ValueError(
                f"feature {self.name!r}: {self.across_channels} needs a number, not {self.kind}"
            )
        return self

    @property
    def channel_rule(self) -> Literal["min", "max", "mean", "same"]:
        """Return the rule that combines channels, the default for the kind if unset."""
        if self.across_channels is not None:
            return self.across_channels
        return "mean" if self.kind in ("float", "int") else "same"


@dataclass(frozen=True)
class FeatureRow:
    """A pack's features for one channel of one record.

    Attributes:
        record_id: The record's `id`.
        channel: The channel within the record's audio, or None for a row about all
            channels mixed.
        values: Feature name -> value, one entry per feature the pack declares.
    """

    record_id: str
    channel: int | None
    values: Mapping[str, FeatureValue]


class FeaturePack(Protocol):
    """A set of features computed together from one record."""

    @property
    def name(self) -> str:
        """Return the pack's name in reports: its config's `name`, else its type."""
        ...

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Return the features the pack computes, in the order of its rows' values."""
        ...

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return the record's rows: one per channel, or one with `channel=None`."""
        ...


class PackConfig(BaseModel):
    """Settings every pack has: its type and an optional name for reports."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


# Pack types by the `type` key of their config.
PACKS: Registry[PackConfig, FeaturePack] = Registry("feature pack")


def register_pack[C: PackConfig](
    pack_type: str, config_cls: type[C], factory: Callable[[C], FeaturePack]
) -> None:
    """Make `pack_type` buildable by `build_pack`; a type can be registered only once.

    Raises:
        ValueError: If `pack_type` is already registered.
    """
    PACKS.register(pack_type, config_cls, factory)


def build_pack(raw: Mapping[str, Any]) -> FeaturePack:
    """Build a pack from its YAML settings, validated by the config class of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return PACKS.build(raw)


# Built-in packs register themselves on import, the same way a plugin's packs do.
from paribus.engine.features import asr_model_pack as _asr_model_pack  # noqa: E402, F401
from paribus.engine.features import asr_output_pack as _asr_output_pack  # noqa: E402, F401
from paribus.engine.features import audio_pack as _audio_pack  # noqa: E402, F401
