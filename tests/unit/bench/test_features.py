"""Tests for bench.features: a failing record is a result, summaries per stratum, timing."""

import io
import json

from bench.features import Outcome, summary_rows, timing, write_outcome
from paribus.engine.features import FeatureRow


def _ok(record: str, stratum: str, ratio: float | None, seconds: float = 0.1) -> Outcome:
    """Return an outcome with one row carrying a speech ratio and a codec."""
    values = {"speech_ratio": ratio, "codec": "opus", "empty": False}
    return Outcome(record, stratum, [FeatureRow(record, 0, values)], seconds)


def test_an_error_is_written_as_a_line_of_its_own() -> None:
    """A failed record leaves a line with its error, so it is counted, not lost."""
    out = io.StringIO()
    write_outcome(Outcome("r", "music", [], 0.5, "ValueError: bad file"), out)
    write_outcome(_ok("s", "music", 0.5), out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert lines[0] == {"record": "r", "stratum": "music", "error": "ValueError: bad file"}
    assert lines[1]["values"]["speech_ratio"] == 0.5
    assert lines[1]["channel"] == 0


def test_summary_takes_medians_per_stratum_of_numbers_only() -> None:
    """Medians skip None, text and booleans; errors are counted per stratum."""
    outcomes = [
        _ok("a", "music", 0.2),
        _ok("b", "music", 0.6),
        _ok("c", "music", None),
        Outcome("d", "music", [], 0.1, "RuntimeError: boom"),
        _ok("e", "baseline", 0.9),
    ]
    assert summary_rows(outcomes) == [
        {"stratum": "baseline", "records": 1, "errors": 0, "median_speech_ratio": 0.9},
        {"stratum": "music", "records": 4, "errors": 1, "median_speech_ratio": 0.4},
    ]


def test_timing_reports_mean_and_p95_per_record() -> None:
    """Times are per record in milliseconds; an empty run has none."""
    outcomes = [_ok(str(i), "x", 0.5, seconds=i / 1000) for i in range(1, 21)]
    assert timing(outcomes) == {
        "records": 20,
        "errors": 0,
        "total_s": 0.21,
        "mean_ms": 10.5,
        "p95_ms": 20.0,
    }
    assert timing([]) == {"records": 0, "errors": 0, "total_s": 0.0}
