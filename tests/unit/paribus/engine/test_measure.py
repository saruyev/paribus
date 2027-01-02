"""Tests for paribus.engine.measure: timings, speed, failures, warm-up and strata."""

from pathlib import Path
from typing import Any

import pytest

from paribus.components.asr.pipeline import Transcription
from paribus.engine.measure import MeasureConfig, measure
from paribus.engine.types import SampleRecord, Transcript


class _StubPipeline:
    """A pipeline that answers scripted timings per record id, and remembers its calls."""

    name = "stub"

    def __init__(self, script: dict[str, Transcription], unknown: frozenset[str] = frozenset()):
        """Keep the script and the languages the model cannot be told."""
        self.script = script
        self.unknown = unknown
        self.calls: list[tuple[str, str | None]] = []

    def check_language(self, language: str | None) -> None:
        """Raise for a language in `unknown`."""
        if language in self.unknown:
            raise ValueError(f"the model does not transcribe {language!r}")

    def transcribe(self, record: SampleRecord, language: str | None = None) -> Transcription:
        """Return the scripted answer for the record."""
        self.calls.append((record.id, language))
        return self.script[record.id]

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "stub"}

    def describe(self) -> list[dict[str, Any]]:
        """Return one node."""
        return [{"type": "asr", "name": "asr"}]


def _run(
    wall_ms: float,
    audio_s: float = 10.0,
    engine_ms: float | None = None,
    node_ms: dict[str, float] | None = None,
    error: str | None = None,
) -> Transcription:
    """A scripted answer of the pipeline."""
    return Transcription(
        transcripts=() if error else (Transcript(text="x"),),
        wall_ms=wall_ms,
        engine_ms=engine_ms,
        cost=None,
        error=error,
        node_ms=node_ms or {"asr": wall_ms},
        audio_s=audio_s,
    )


def _record(name: str, language: str | None = None) -> SampleRecord:
    """A record that the stub never decodes."""
    return SampleRecord(id=name, audio=Path(f"{name}.wav"), language=language)


def test_rtf_is_time_over_audio_and_engine_time_is_kept_apart() -> None:
    """1 s of wall time for 10 s of audio is 0.1; the engine's own 0.6 s is rtf 0.06."""
    stub = _StubPipeline({"a": _run(1000.0, engine_ms=600.0)})

    speed = measure(stub, [_record("a")], MeasureConfig(warmup=0)).speed()

    assert speed.wall_rtf == pytest.approx(0.1)
    assert speed.rtf == pytest.approx(0.06)
    assert (speed.latency_ms_p50, speed.latency_ms_p95) == (1000.0, 1000.0)


def test_engine_rtf_is_none_unless_every_run_reports_it() -> None:
    """A partial engine time would read as the whole."""
    stub = _StubPipeline({"a": _run(1000.0, engine_ms=600.0), "b": _run(1000.0)})

    speed = measure(stub, [_record("a"), _record("b")], MeasureConfig(warmup=0)).speed()

    assert speed.rtf is None
    assert speed.wall_rtf == pytest.approx(0.1)


def test_a_failure_is_counted_and_left_out_of_the_speed() -> None:
    """A model that breaks at once does not look fast."""
    stub = _StubPipeline({"ok": _run(2000.0), "bad": _run(1.0, error="RuntimeError: x")})

    speed = measure(stub, [_record("ok"), _record("bad")], MeasureConfig(warmup=0)).speed()

    assert (speed.records, speed.failed) == (2, 1)
    assert speed.failed_wall_s == pytest.approx(0.001)
    assert speed.wall_rtf == pytest.approx(0.2)


def test_only_failures_leave_no_speed() -> None:
    """Nothing succeeded: no rtf, no latency, and the failure is still counted."""
    stub = _StubPipeline({"bad": _run(1.0, error="RuntimeError: x")})

    speed = measure(stub, [_record("bad")], MeasureConfig(warmup=0)).speed()

    assert (speed.failed, speed.wall_rtf, speed.latency_ms_p50) == (1, None, None)


def test_warmup_runs_are_made_and_not_counted() -> None:
    """Two warm-up runs cycle through one record; only the timed run is in the result."""
    stub = _StubPipeline({"a": _run(1000.0)})

    result = measure(stub, [_record("a")], MeasureConfig(warmup=2, repeats=1))

    assert len(stub.calls) == 3
    assert len(result.timings) == 1


def test_repeats_make_full_passes_in_the_same_order() -> None:
    """Two passes over a and b are a, b, a, b."""
    stub = _StubPipeline({"a": _run(1000.0), "b": _run(1000.0)})

    result = measure(stub, [_record("a"), _record("b")], MeasureConfig(warmup=0, repeats=2))

    assert [t.record_id for t in result.timings] == ["a", "b", "a", "b"]


def test_speed_of_a_stratum_counts_only_its_records() -> None:
    """A slow stratum shows up apart from the rest."""
    stub = _StubPipeline({"fast": _run(500.0), "slow": _run(5000.0)})
    result = measure(stub, [_record("fast"), _record("slow")], MeasureConfig(warmup=0))

    assert result.speed({"fast"}).wall_rtf == pytest.approx(0.05)
    assert result.speed({"slow"}).wall_rtf == pytest.approx(0.5)
    assert result.speed().wall_rtf == pytest.approx(0.275)


def test_node_share_says_where_the_time_went() -> None:
    """A VAD that takes a fifth of the time is a fifth of the share."""
    stub = _StubPipeline({"a": _run(1000.0, node_ms={"vad-trim": 200.0, "asr": 800.0})})

    share = measure(stub, [_record("a")], MeasureConfig(warmup=0)).speed().node_share

    assert share == pytest.approx({"vad-trim": 0.2, "asr": 0.8})


def test_record_language_is_told_only_when_asked() -> None:
    """`language_from="record"` passes the record's language; the default leaves it."""
    stub = _StubPipeline({"a": _run(1000.0)})
    measure(stub, [_record("a", "en")], MeasureConfig(warmup=0))
    measure(stub, [_record("a", "en")], MeasureConfig(warmup=0, language_from="record"))

    assert stub.calls == [("a", None), ("a", "en")]


def test_a_language_the_model_cannot_be_told_fails_before_any_run() -> None:
    """Checked for all records up front, so a long run does not die on its last record."""
    stub = _StubPipeline({"a": _run(1000.0), "b": _run(1000.0)}, unknown=frozenset({"he"}))

    with pytest.raises(ValueError, match="does not transcribe 'he'"):
        measure(
            stub, [_record("a", "en"), _record("b", "he")], MeasureConfig(language_from="record")
        )
    assert stub.calls == []


def test_no_records_is_an_error() -> None:
    """There is nothing to take a speed of."""
    with pytest.raises(ValueError, match="no records"):
        measure(_StubPipeline({}), [])
