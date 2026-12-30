"""The input portrait: which input features say something, and which say the same thing.

Usage: `python -m bench.portrait --features-jsonl F --features CONFIG --manifest M
[--label META_KEY] [--stratum META_KEY] [--packs audio] [--threshold 0.9] --out DIR`

Reads the `features.jsonl` that `bench.features` wrote, never runs a model. Only input
features are looked at (the packs named by `--packs`, default `audio`, plus the
duplicate count of the whole set): what the ASR wrote or how sure it was is a signal,
not a property of the input. Per-channel rows become one value per record
(`record_values`), then for every feature:

- how often it is missing, and whether it is constant (it separates nothing);
- how well it separates records: the AUROC against a yes/no label (`--label`, a `meta`
  key such as a symptom flag) and the best one-against-rest AUROC over the values of
  `--stratum` (the condition of a built set, a customer of a real one), both folded so
  0.5 is nothing and 1 is perfect; on a synthetic set this is sensitivity only;
- which features move together: Spearman correlation, features linked by |rho| of at
  least `--threshold` form a group.

A group keeps one representative, the member that separates best, else the one with
fewest gaps. Writes `portrait.md`, `portrait.csv` and `keep.yaml` (the proposed short list,
in the form the `keep` of a features config takes).
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench.common import cell, read_records, write_csv
from paribus.engine.features import FeatureRow, FeatureSpec, build_pack
from paribus.engine.features.duplicates import DUPLICATE_SPECS, duplicate_features
from paribus.engine.features.record_values import merge_feature_values, record_values
from paribus.engine.features.runner import load_features_config
from paribus.engine.reliability import auroc, average_ranks
from paribus.engine.strata import FeatureValues
from paribus.engine.types import MetaValue, SampleRecord

# The owner of the set-level duplicate features in `input_specs` (they are not a pack).
DUPLICATES = "duplicates"

# Records two features must have in common before their correlation means anything.
MIN_COMMON = 10


@dataclass(frozen=True)
class FeatureStats:
    """What one feature looks like over the records.

    Attributes:
        name: The feature's name.
        records: Records in the set.
        missing: Records with no value for it.
        distinct: Number of different values among those that have one.
        numeric: Whether its values are numbers (bools count as 0 and 1).
        label_strength: Folded AUROC against the yes/no label, None without a label or
            without both answers among the records that have a value.
        stratum_strength: Best folded one-against-rest AUROC over the strata, or None.
    """

    name: str
    records: int
    missing: int
    distinct: int
    numeric: bool
    label_strength: float | None = None
    stratum_strength: float | None = None

    @property
    def constant(self) -> bool:
        """Return True if it has at most one value, so it separates nothing."""
        return self.distinct <= 1

    @property
    def strength(self) -> float | None:
        """Return the better of the two separations, None if neither could be measured."""
        found = [s for s in (self.label_strength, self.stratum_strength) if s is not None]
        return max(found) if found else None


def read_feature_rows(path: Path) -> dict[str, list[FeatureRow]]:
    """Read `features.jsonl` into rows by record id; lines of failed records are skipped."""
    rows: dict[str, list[FeatureRow]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            data = json.loads(line)
            if "values" in data:
                rows[data["record"]].append(
                    FeatureRow(data["record"], data["channel"], data["values"])
                )
    return rows


def input_specs(
    config_packs: Sequence[Mapping[str, Any]], kinds: Sequence[str]
) -> dict[str, list[FeatureSpec]]:
    """Return the input features by owner: the config's packs of the given types, then the set's.

    The owner is the pack's name (what `FeaturesConfig.keep` is keyed by) or `duplicates`.
    """
    owned: dict[str, list[FeatureSpec]] = {}
    for raw in config_packs:
        if raw["type"] in kinds:
            pack = build_pack(raw)
            owned[pack.name] = list(pack.specs)
    owned[DUPLICATES] = list(DUPLICATE_SPECS)
    return owned


def keep_file(owned: Mapping[str, Sequence[FeatureSpec]], keep: Sequence[str]) -> dict[str, Any]:
    """Return the `keep.yaml` content: kept features per pack, as `FeaturesConfig.keep` takes them.

    The set-level duplicate features are not a pack, so they are listed apart.
    """
    kept = set(keep)
    names = {owner: [s.name for s in specs if s.name in kept] for owner, specs in owned.items()}
    set_level = names.pop(DUPLICATES, [])
    return {
        "keep": {owner: found for owner, found in names.items() if found},
        "set_level": set_level,
    }


def input_values(
    rows: Mapping[str, Sequence[FeatureRow]],
    records: Sequence[SampleRecord],
    specs: Sequence[FeatureSpec],
) -> FeatureValues:
    """Return one value per input feature for every record that has rows, duplicates included."""
    known = [record for record in records if record.id in rows]
    pack_values = {record.id: record_values(rows[record.id], specs) for record in known}
    return merge_feature_values(pack_values, duplicate_features(known))


def numeric_columns(
    values: FeatureValues, specs: Sequence[FeatureSpec]
) -> dict[str, dict[str, float]]:
    """Return each numeric or bool feature's value by record id."""
    columns: dict[str, dict[str, float]] = {}
    for spec in specs:
        if spec.kind == "str":
            continue
        column = {
            record_id: float(row[spec.name])
            for record_id, row in values.items()
            if isinstance(row.get(spec.name), int | float | bool)
        }
        columns[spec.name] = column
    return columns


def spearman(first: Mapping[str, float], second: Mapping[str, float]) -> float | None:
    """Return Spearman's rho over the records both have; None if too few or one is constant."""
    common = sorted(first.keys() & second.keys())
    if len(common) < MIN_COMMON:
        return None
    ranks_a = np.array(average_ranks([first[r] for r in common]))
    ranks_b = np.array(average_ranks([second[r] for r in common]))
    if ranks_a.std() == 0 or ranks_b.std() == 0:
        return None
    return float(np.corrcoef(ranks_a, ranks_b)[0, 1])


def correlation_groups(
    columns: Mapping[str, Mapping[str, float]], threshold: float
) -> list[list[str]]:
    """Group features linked, directly or through others, by |Spearman rho| >= threshold.

    Every feature is in exactly one group; a feature correlated with nothing is alone.
    """
    parent = {name: name for name in columns}

    def root(name: str) -> str:
        """Return the group's root, flattening the path as it goes."""
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    names = list(columns)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            rho = spearman(columns[first], columns[second])
            if rho is not None and abs(rho) >= threshold:
                parent[root(second)] = root(first)
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        groups[root(name)].append(name)
    return list(groups.values())


def folded_auroc(scored: Sequence[tuple[float, bool]]) -> float | None:
    """Return the AUROC folded to 0.5-1: high-for-the-label and low-for-the-label count the same."""
    value = auroc(scored)
    return None if value is None else max(value, 1 - value)


def label_strength(column: Mapping[str, float], labels: Mapping[str, bool]) -> float | None:
    """Return the folded AUROC of a feature against a yes/no label over the records with both."""
    return folded_auroc([(value, labels[r]) for r, value in column.items() if r in labels])


def stratum_strength(column: Mapping[str, float], strata: Mapping[str, str]) -> float | None:
    """Return the best folded one-against-rest AUROC of a feature over the strata."""
    best: float | None = None
    for stratum in sorted(set(strata.values())):
        scored = [(value, strata[r] == stratum) for r, value in column.items() if r in strata]
        strength = folded_auroc(scored)
        if strength is not None and (best is None or strength > best):
            best = strength
    return best


def feature_stats(
    values: FeatureValues,
    specs: Sequence[FeatureSpec],
    labels: Mapping[str, bool],
    strata: Mapping[str, str],
) -> list[FeatureStats]:
    """Describe every feature: gaps, distinct values, and how well it separates records."""
    columns = numeric_columns(values, specs)
    stats = []
    for spec in specs:
        present: list[MetaValue] = [row[spec.name] for row in values.values() if spec.name in row]
        column = columns.get(spec.name)
        stats.append(
            FeatureStats(
                name=spec.name,
                records=len(values),
                missing=len(values) - len(present),
                distinct=len(set(present)),
                numeric=column is not None,
                label_strength=label_strength(column, labels) if column and labels else None,
                stratum_strength=stratum_strength(column, strata) if column and strata else None,
            )
        )
    return stats


def choose_keep(groups: Sequence[Sequence[str]], stats: Sequence[FeatureStats]) -> list[str]:
    """Return one representative per group, constants dropped, in the order of `stats`.

    The representative separates best; without a measurement, or on a tie, the one with
    fewest gaps; then the first by name, so the choice does not depend on input order.
    """
    by_name = {s.name: s for s in stats}
    keep = set()
    for group in groups:
        members = [by_name[name] for name in group if not by_name[name].constant]
        if members:
            best = min(
                members,
                key=lambda s: (
                    -(s.strength if s.strength is not None else -1.0),
                    s.missing,
                    s.name,
                ),
            )
            keep.add(best.name)
    return [s.name for s in stats if s.name in keep]


def render(
    stats: Sequence[FeatureStats],
    groups: Sequence[Sequence[str]],
    keep: Sequence[str],
    threshold: float,
) -> str:
    """Return the report as markdown: the table, the groups, the proposed short list."""
    lines = [
        "# Input portrait",
        "",
        "| feature | missing | distinct | by label | by stratum | note |",
        "|---|---|---|---|---|---|",
    ]
    for s in stats:
        note = "constant" if s.constant else ("kept" if s.name in keep else "")
        lines.append(
            f"| {s.name} | {s.missing}/{s.records} | {s.distinct} | "
            f"{cell(s.label_strength)} | {cell(s.stratum_strength)} | {note} |"
        )
    lines += ["", f"## Groups that move together (|rho| >= {threshold:g})", ""]
    linked = [group for group in groups if len(group) > 1]
    lines += [f"- {', '.join(group)}" for group in linked] or ["- none"]
    lines += ["", "## Proposed short list", "", *[f"- {name}" for name in keep], ""]
    return "\n".join(lines)


def read_flags(records: Sequence[SampleRecord], key: str | None) -> dict[str, bool]:
    """Return the yes/no label of every record that has `key` in its `meta` as a bool."""
    if key is None:
        return {}
    return {r.id: r.meta[key] for r in records if isinstance(r.meta.get(key), bool)}  # type: ignore[misc]


def read_strata(records: Sequence[SampleRecord], key: str | None) -> dict[str, str]:
    """Return the value of `meta[key]` as text for every record that has it."""
    if key is None:
        return {}
    return {r.id: str(r.meta[key]) for r in records if key in r.meta}


def main() -> None:
    """Command line: describe the input features of one features run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--features-jsonl", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="features config YAML")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--label", help="meta key holding a yes/no flag, e.g. a symptom")
    parser.add_argument("--stratum", help="meta key whose values are compared (condition)")
    parser.add_argument("--packs", nargs="+", default=["audio"], help="pack types that are input")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = list(read_records(args.manifest))
    owned = input_specs(load_features_config(args.features).packs, args.packs)
    specs = [spec for group in owned.values() for spec in group]
    values = input_values(read_feature_rows(args.features_jsonl), records, specs)
    columns = numeric_columns(values, specs)
    stats = feature_stats(
        values, specs, read_flags(records, args.label), read_strata(records, args.stratum)
    )
    groups = correlation_groups(columns, args.threshold)
    keep = choose_keep(groups, stats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "portrait.md").write_text(
        render(stats, groups, keep, args.threshold), encoding="utf-8"
    )
    write_csv(
        [{**vars(s), "constant": s.constant, "strength": s.strength} for s in stats],
        args.out / "portrait.csv",
    )
    (args.out / "keep.yaml").write_text(yaml.safe_dump(keep_file(owned, keep)), encoding="utf-8")
    print(f"{len(keep)} of {len(stats)} features kept; wrote {args.out}")


if __name__ == "__main__":
    main()
