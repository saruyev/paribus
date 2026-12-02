"""Tests for paribus.engine.reliability: signals against gold, per stratum."""

import pytest

from paribus.engine.gold import GoldRow
from paribus.engine.reliability import ALL, Judged, auroc, measure, reliability, wilson
from paribus.engine.signals import SignalRow
from paribus.engine.strata import MISSING


def test_wilson_matches_the_textbook_interval() -> None:
    """5 of 10 gives about 0.237-0.763; nothing observed has no interval."""
    assert wilson(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson(0, 0) is None


def test_auroc_ranks_without_a_threshold() -> None:
    """Perfect order is 1, reversed is 0, all ties are 0.5, one class is None."""
    assert auroc([(0.1, False), (0.9, True)]) == 1.0
    assert auroc([(0.9, False), (0.1, True)]) == 0.0
    assert auroc([(0.5, False), (0.5, True), (0.5, True)]) == 0.5
    assert auroc([(0.5, True)]) is None


def test_measure_counts_the_confusion_and_the_silent_rows() -> None:
    """A row the signal could not answer is counted apart, not as healthy."""
    judged = [
        Judged(0.9, True, True),
        Judged(0.8, True, False),
        Judged(0.2, False, True),
        Judged(0.1, False, False),
        Judged(None, None, True),
    ]
    result = measure(("s", "hallucination", ALL), judged, min_n=10)

    assert (result.rows, result.unanswered, result.positives) == (5, 1, 2)
    assert (result.tp, result.fp, result.fn, result.tn) == (1, 1, 1, 1)
    assert (result.precision, result.recall) == (0.5, 0.5)
    assert result.auroc == 0.75
    assert result.too_few


def test_reliability_judges_each_signal_on_its_own_symptom_per_stratum() -> None:
    """Rows join gold on record and channel; each signal is read overall and per stratum."""
    signals = [
        SignalRow("a", 0, "loop", "hallucination", 3.0, True),
        SignalRow("b", 0, "loop", "hallucination", 1.0, False),
        SignalRow("c", 0, "loop", "hallucination", 2.0, True),
        SignalRow("a", 0, "empty", "high_error", 0.0, False),
        SignalRow("z", 0, "loop", "hallucination", 9.0, True),
    ]
    gold = [
        GoldRow("a", 0, {"hallucination": True, "high_error": None}),
        GoldRow("b", 0, {"hallucination": False, "high_error": False}),
        GoldRow("c", 0, {"hallucination": False, "high_error": True}),
    ]
    results = reliability(signals, gold, {"a": "music", "b": "music"}, min_n=1)

    assert [(r.signal, r.stratum, r.rows) for r in results] == [
        ("loop", ALL, 3),
        ("loop", MISSING, 1),
        ("loop", "music", 2),
    ]
    overall = results[0]
    assert (overall.tp, overall.fp, overall.tn) == (1, 1, 1)
    assert results[2].auroc == 1.0
