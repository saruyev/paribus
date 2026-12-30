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

from collections.abc import Iterable, Mapping, Sequence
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
        keep: A short list per pack: pack name (its `name`, else its type) to the features
            of that pack to compute; the pack's other features are left out of rows and
            specs. A pack not named here keeps all of its features. Empty keeps all.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vad: dict[str, Any]
    tagger: dict[str, Any]
    packs: list[dict[str, Any]] = Field(min_length=1)
    keep: dict[str, list[str]] = Field(default_factory=dict)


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

    def __init__(
        self,
        packs: Sequence[FeaturePack],
        components: Components,
        keep: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Keep the packs and components, refusing a feature name used by two packs.

        Args:
            packs: The packs, in order.
            components: The VAD, tagger and transcript source they share.
            keep: Per pack name, the features of that pack to keep (`FeaturesConfig.keep`).

        Raises:
            ValueError: If two packs declare a feature of the same name, or `keep` names a
                pack or a feature that does not exist.
        """
        self.packs = list(packs)
        every = _unique_specs(self.packs)
        self._dropped = _dropped_by(self.packs, keep or {})
        self.specs = [spec for spec in every if spec.name not in self._dropped]
        self._components = components

    @classmethod
    def from_config(cls, config: FeaturesConfig, components: Components) -> "FeatureRunner":
        """Build the config's packs; `components` come from the same config's `vad` and `tagger`.

        Raises:
            ValueError: If a pack type is unknown or two packs share a feature name.
            ValidationError: If a pack's settings do not match its config.
        """
        return cls([build_pack(raw) for raw in config.packs], components, config.keep)

    def compute(self, record: SampleRecord, cache: FeatureCache) -> list[FeatureRow]:
        """Return the record's rows: each channel's values of every pack merged, in order.

        Rows are ordered by channel, a mixed row (`channel=None`) last.
        """
        context = RecordContext(record, self._components, cache)
        rows = merge_rows(row for pack in self.packs for row in pack.compute(context))
        if not self._dropped:
            return rows
        return [
            FeatureRow(
                row.record_id,
                row.channel,
                {name: value for name, value in row.values.items() if name not in self._dropped},
            )
            for row in rows
        ]


def merge_rows(rows: Iterable[FeatureRow]) -> list[FeatureRow]:
    """Merge rows about the same record and channel into one, values in arrival order."""
    merged: dict[tuple[str, int | None], dict[str, FeatureValue]] = {}
    for row in rows:
        merged.setdefault((row.record_id, row.channel), {}).update(row.values)
    keys = sorted(merged, key=lambda key: (key[0], key[1] is None, key[1] or 0))
    return [
        FeatureRow(record_id, channel, merged[record_id, channel]) for record_id, channel in keys
    ]


def _dropped_by(packs: Sequence[FeaturePack], keep: Mapping[str, Sequence[str]]) -> set[str]:
    """Return the features `keep` leaves out: those of a pack it names, not in its list.

    Raises:
        ValueError: If `keep` names a pack that is not among `packs`, or a feature the
            named pack does not have.
    """
    by_name = {pack.name: pack for pack in packs}
    dropped: set[str] = set()
    for pack_name, wanted in keep.items():
        if pack_name not in by_name:
            raise ValueError(f"keep names pack {pack_name!r}, which is not in packs")
        own = {spec.name for spec in by_name[pack_name].specs}
        unknown = sorted(set(wanted) - own)
        if unknown:
            raise ValueError(f"keep: pack {pack_name!r} has no feature {unknown[0]!r}")
        dropped |= own - set(wanted)
    return dropped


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
