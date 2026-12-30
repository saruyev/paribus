"""Tests for bench.portrait: correlation groups, separation and the short list."""

import json
from pathlib import Path

import pytest

from bench.portrait import (
    FeatureStats,
    choose_keep,
    correlation_groups,
    feature_stats,
    folded_auroc,
    input_specs,
    input_values,
    keep_file,
    numeric_columns,
    read_feature_rows,
    render,
    spearman,
    stratum_strength,
)
from paribus.engine.features import FeatureRow, FeatureSpec
from paribus.engine.strata import FeatureValues
from paribus.engine.types import SampleRecord


def _spec(name: str, kind: str = "float") -> FeatureSpec:
    """Return a spec of the given name and kind."""
    return FeatureSpec(name=name, kind=kind, means="test")  # type: ignore[arg-type]


def _column(*values: float) -> dict[str, float]:
    """Return a feature column over records r0, r1, ... with the given values."""
    return {f"r{i}": value for i, value in enumerate(values)}


def test_spearman_sees_monotone_relations_and_ignores_scale() -> None:
    """A monotone but nonlinear link is rho 1, a reversed one -1."""
    base = _column(*range(1, 13))
    squared = _column(*(float(i * i) for i in range(1, 13)))
    reversed_ = _column(*(float(-i) for i in range(1, 13)))

    assert spearman(base, squared) == pytest.approx(1.0)
    assert spearman(base, reversed_) == pytest.approx(-1.0)


def test_spearman_needs_enough_records_and_some_variation() -> None:
    """Too few common records, or a constant feature, give no correlation."""
    assert spearman(_column(1, 2, 3), _column(1, 2, 3)) is None
    assert spearman(_column(*range(12)), _column(*[5.0] * 12)) is None


def test_features_that_move_together_form_one_group() -> None:
    """Linked directly or through a third feature; an independent one stays alone."""
    ramp = _column(*range(1, 13))
    columns = {
        "a": ramp,
        "b": _column(*(float(i * 2) for i in range(1, 13))),
        "c": _column(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8),
    }

    groups = correlation_groups(columns, 0.9)

    assert sorted(sorted(group) for group in groups) == [["a", "b"], ["c"]]


def test_folded_auroc_does_not_care_about_direction() -> None:
    """A feature low for the label separates as well as one high for it."""
    high = [(0.1, False), (0.2, False), (0.8, True), (0.9, True)]
    low = [(0.9, False), (0.8, False), (0.2, True), (0.1, True)]

    assert folded_auroc(high) == folded_auroc(low) == 1.0
    assert folded_auroc([(0.5, True), (0.6, True)]) is None


def test_stratum_strength_takes_the_best_one_against_rest() -> None:
    """One stratum that sits apart is enough for the feature to separate."""
    column = _column(1, 1, 1, 2, 2, 2, 9, 9, 9)
    strata = dict(zip(column, ["a"] * 3 + ["b"] * 3 + ["c"] * 3, strict=True))

    assert stratum_strength(column, strata) == 1.0


def test_stats_count_gaps_constants_and_text() -> None:
    """Missing, distinct values and whether a feature is numeric."""
    values: FeatureValues = {
        "r0": {"x": 1.0, "k": 5, "codec": "opus"},
        "r1": {"x": 2.0, "k": 5, "codec": "opus"},
        "r2": {"k": 5},
    }
    specs = [_spec("x"), _spec("k", "int"), _spec("codec", "str")]

    by_name = {s.name: s for s in feature_stats(values, specs, {}, {})}

    assert (by_name["x"].missing, by_name["x"].distinct, by_name["x"].numeric) == (1, 2, True)
    assert by_name["k"].constant
    assert by_name["codec"].numeric is False


def _stats(
    name: str, missing: int = 0, label: float | None = None, distinct: int = 5
) -> FeatureStats:
    """Return stats of a feature with the given gaps and separation."""
    return FeatureStats(name, 10, missing, distinct, True, label_strength=label)


def test_a_group_keeps_its_best_separating_member_and_constants_go() -> None:
    """The representative separates best; fewest gaps decides without measurements."""
    stats = [
        _stats("snr", label=0.7),
        _stats("loudness", label=0.9),
        _stats("peak", missing=3),
        _stats("clipping", missing=1),
        _stats("rate", distinct=1),
    ]

    keep = choose_keep([["snr", "loudness"], ["peak", "clipping"], ["rate"]], stats)

    assert keep == ["loudness", "clipping"]


def test_numeric_columns_skip_text_and_missing_values() -> None:
    """Bools count as numbers; text features and absent values are not columns."""
    values: FeatureValues = {"a": {"x": 1.5, "flag": True}, "b": {"flag": False, "codec": "opus"}}
    specs = [_spec("x"), _spec("flag", "bool"), _spec("codec", "str")]

    assert numeric_columns(values, specs) == {"x": {"a": 1.5}, "flag": {"a": 1.0, "b": 0.0}}


def test_feature_rows_are_read_and_failed_records_skipped(tmp_path: Path) -> None:
    """A line with an error has no values and is left out."""
    path = tmp_path / "features.jsonl"
    lines = [
        {"record": "a", "channel": 0, "stratum": "s", "values": {"x": 1.0}},
        {"record": "b", "stratum": "s", "error": "ValueError: bad"},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")

    rows = read_feature_rows(path)

    assert list(rows) == ["a"]
    assert rows["a"][0].values == {"x": 1.0}


def test_input_values_add_duplicates_and_the_report_lists_the_short_list(tmp_path: Path) -> None:
    """Rows become one value per record, copies are counted, the report names the keepers."""
    records = []
    for record_id, content in (("a", b"same"), ("b", b"same"), ("c", b"other")):
        path = tmp_path / f"{record_id}.bin"
        path.write_bytes(content)
        records.append(SampleRecord(id=record_id, audio=path))
    rows = {r.id: [FeatureRow(r.id, 0, {"snr_db": 10.0 + i})] for i, r in enumerate(records)}
    specs = [_spec("snr_db"), _spec("duplicate_count", "int"), _spec("is_duplicate", "bool")]

    values = input_values(rows, records, specs)
    stats = feature_stats(values, specs, {}, {})
    keep = choose_keep([[s.name] for s in stats], stats)
    report = render(stats, [[s.name] for s in stats], keep, 0.9)

    assert values["a"] == {"snr_db": 10.0, "duplicate_count": 2, "is_duplicate": True}
    assert values["c"]["duplicate_count"] == 1
    assert "- snr_db" in report and "## Proposed short list" in report


def test_keep_file_is_per_pack_and_sets_duplicates_apart() -> None:
    """The short list comes out as `FeaturesConfig.keep` takes it; a pack with none is omitted."""
    owned = input_specs([{"type": "audio"}, {"type": "asr_output"}], ["audio"])

    content = keep_file(owned, ["snr_db", "peak_dbfs", "duplicate_count"])

    assert content == {
        "keep": {"audio": ["peak_dbfs", "snr_db"]},
        "set_level": ["duplicate_count"],
    }
