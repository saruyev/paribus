"""Run feature packs over records: one config, shared components, rows merged per channel.

A features config (`config/features/*.yaml`) names the VAD and the tagger every pack
shares and the packs to run:

    vad: {type: silero}
    tagger: {type: efficientat}
    packs:
      - {type: audio}
      - {type: asr_output, repetition_n: 3}

`FeatureRunner` builds the packs, checks that no two declare the same feature, and
computes a record: every pack sees the same `RecordContext`, so the audio is decoded at
most once and every component answers at most once per record. Rows of different packs
about the same channel are merged into one; a row about all channels mixed
(`channel=None`) stays a row of its own.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.features import (
    Components,
    FeaturePack,
    FeatureRow,
    FeatureSpec,
    FeatureValue,
    RecordContext,
    build_pack,
)
from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import FeatureCache


class FeaturesConfig(BaseModel):
    """A features config as written in YAML.

    Attributes:
        vad: The VAD every pack uses, as `build_vad` takes it.
        tagger: The tagger every pack uses, as `build_tagger` takes it.
        packs: The packs to run, in order, each as `build_pack` takes it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vad: dict[str, Any]
    tagger: dict[str, Any]
    packs: list[dict[str, Any]] = Field(min_length=1)


def load_features_config(path: Path) -> FeaturesConfig:
    """Read and validate a features config file.

    Raises:
        ValidationError: If the file does not match `FeaturesConfig`.
    """
    with path.open(encoding="utf-8") as handle:
        return FeaturesConfig.model_validate(yaml.safe_load(handle))


class FeatureRunner:
    """The packs of one config, run record by record on shared components.

    Attributes:
        packs: The built packs, in config order.
        specs: Every feature of every pack, in row order.
    """

    def __init__(self, packs: Sequence[FeaturePack], components: Components) -> None:
        """Keep the packs and components, refusing a feature name used by two packs.

        Raises:
            ValueError: If two packs declare a feature of the same name.
        """
        self.packs = list(packs)
        self.specs = _unique_specs(self.packs)
        self._components = components

    @classmethod
    def from_config(cls, config: FeaturesConfig, components: Components) -> "FeatureRunner":
        """Build the config's packs; `components` come from the same config's `vad` and `tagger`.

        Raises:
            ValueError: If a pack type is unknown or two packs share a feature name.
            ValidationError: If a pack's settings do not match its config.
        """
        return cls([build_pack(raw) for raw in config.packs], components)

    def compute(self, record: SampleRecord, cache: FeatureCache) -> list[FeatureRow]:
        """Return the record's rows: each channel's values of every pack merged, in order.

        Rows are ordered by channel, a mixed row (`channel=None`) last.
        """
        context = RecordContext(record, self._components, cache)
        return merge_rows(row for pack in self.packs for row in pack.compute(context))


def merge_rows(rows: Iterable[FeatureRow]) -> list[FeatureRow]:
    """Merge rows about the same record and channel into one, values in arrival order."""
    merged: dict[tuple[str, int | None], dict[str, FeatureValue]] = {}
    for row in rows:
        merged.setdefault((row.record_id, row.channel), {}).update(row.values)
    keys = sorted(merged, key=lambda key: (key[0], key[1] is None, key[1] or 0))
    return [
        FeatureRow(record_id, channel, merged[record_id, channel]) for record_id, channel in keys
    ]


def _unique_specs(packs: Sequence[FeaturePack]) -> list[FeatureSpec]:
    """Return every pack's specs in order, refusing a name two packs declare.

    Raises:
        ValueError: If two packs declare a feature of the same name.
    """
    owners: dict[str, str] = {}
    specs: list[FeatureSpec] = []
    for pack in packs:
        for spec in pack.specs:
            if spec.name in owners:
                raise ValueError(
                    f"feature {spec.name!r} is declared by both {owners[spec.name]!r} "
                    f"and {pack.name!r}"
                )
            owners[spec.name] = pack.name
            specs.append(spec)
    return specs
