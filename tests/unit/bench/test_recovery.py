"""Tests for bench.recovery: a synthetic population searched end to end, then its tables."""

from bench.recovery import (
    Collected,
    condition_rows,
    gold_signal_rows,
    run_symptom,
    slice_lines,
    summary_rows,
)
from paribus.engine.features import FeatureRow, FeatureSpec
from paribus.engine.gold import GoldRow

_SPECS = [FeatureSpec(name="x", kind="float", means="Planted: high where the condition is bad.")]


def _collected() -> Collected:
    """Return 200 records: x < 5 clean, x >= 5 condition `bad`; gold hallucination only in `bad`."""
    collected = Collected()
    for i in range(200):
        rid = f"r{i}"
        bad = i % 2 == 0
        collected.features.append(FeatureRow(rid, None, {"x": 8.0 + i % 3 if bad else 1.0 + i % 3}))
        collected.gold.append(GoldRow(rid, None, {"hallucination": bad and i % 4 == 0}))
        collected.condition_of[rid] = "bad" if bad else "clean"
        collected.groups[rid] = f"record:{rid}"
    return collected


def test_gold_signal_rows_carry_the_label_as_flag() -> None:
    """The gold ceiling is a signal named gold:<symptom> whose flag is the true label."""
    rows = gold_signal_rows(
        [GoldRow("a", 0, {"hallucination": True, "high_error": None})], "high_error"
    )

    assert [(r.signal, r.symptom, r.flag) for r in rows] == [
        ("gold:high_error", "high_error", None)
    ]


def test_planted_slice_is_recovered_and_tables_agree() -> None:
    """A threshold on x finds the planted condition; the three tables describe the same search."""
    collected = _collected()
    searches = run_symptom(collected, _SPECS, "hallucination")

    assert [s.signal for s in searches] == ["gold:hallucination"]
    search = searches[0]
    assert search.recovery.targets == ("bad",)
    assert search.recovery.recall == 1.0
    # The scan also reports `x > 2`, which leaks into the clean rows with x == 3: a false slice.
    assert search.recovery.precision == 0.8
    assert len(search.recovery.false_slices) == 1
    (summary,) = summary_rows(searches)
    assert summary["recall"] == 1.0 and summary["false_slices"] == 1
    (row,) = condition_rows(searches)
    assert row["condition"] == "bad" and row["recovered"] is True and row["best_slice"]
    assert sum(not line["true"] for line in slice_lines(searches)) == 1
