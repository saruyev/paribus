"""Tests for bench.signals: rows written per channel, reliability rows, text per row."""

import io
import json

from bench.signals import Judgement, measure_all, reliability_rows, row_text, write_judgement
from paribus.components.asr.pipeline import Transcription
from paribus.engine.gold import GoldRow
from paribus.engine.reliability import ALL
from paribus.engine.signals import SignalRow
from paribus.engine.types import Transcript


def _transcription(*texts: str, error: str | None = None) -> Transcription:
    """Return a transcription of the given texts, one per channel."""
    return Transcription(tuple(Transcript(text=t) for t in texts), 1.0, None, None, error=error)


def test_row_text_reads_the_rows_channel() -> None:
    """A channel reads its own transcript; past the last one it was given no text."""
    two = _transcription("left", "right")

    assert row_text(two, 1) == "right"
    assert row_text(two, None) == "left"
    assert row_text(_transcription("only"), 3) == ""


def test_row_text_is_none_without_text_to_read() -> None:
    """No transcription, or a failed one, leaves the text-based signals without an answer."""
    assert row_text(None, 0) is None
    assert row_text(_transcription(error="RuntimeError: x"), 0) is None


def _judged(record: str, stratum: str, flag: bool, gold: bool) -> Judgement:
    """Return a judgement of one row by one signal, with its gold label."""
    answer = SignalRow(record, 0, "loop", "hallucination", 1.0 if flag else 0.0, flag)
    label = GoldRow(record, 0, {"hallucination": gold, "high_error": False})
    return Judgement(record, stratum, [answer], [label])


def test_a_judgement_is_one_line_per_channel_with_its_gold() -> None:
    """Each row carries every signal's answer and the gold of that channel."""
    out = io.StringIO()
    write_judgement(_judged("r", "music", True, False), out)
    write_judgement(Judgement("e", "music", error="ValueError: bad"), out)
    first, second = (json.loads(line) for line in out.getvalue().splitlines())

    assert first == {
        "record": "r",
        "channel": 0,
        "stratum": "music",
        "signals": {"loop": {"score": 1.0, "flag": True}},
        "gold": {"hallucination": False, "high_error": False},
    }
    assert second == {"record": "e", "stratum": "music", "error": "ValueError: bad"}


def test_reliability_rows_are_flat_and_rounded() -> None:
    """Intervals become low and high columns; missing values stay empty."""
    judgements = [
        _judged("a", "music", True, True),
        _judged("b", "music", False, False),
        _judged("c", "clean", False, False),
    ]
    rows = reliability_rows(measure_all(judgements, min_n=2))

    assert [(row["stratum"], row["rows"]) for row in rows] == [(ALL, 3), ("clean", 1), ("music", 2)]
    overall = rows[0]
    assert (overall["precision"], overall["recall"], overall["auroc"]) == (1.0, 1.0, 1.0)
    assert overall["precision_low"] == 0.2065
    assert rows[1]["recall"] is None
    assert (rows[1]["too_few"], rows[2]["too_few"]) == (True, False)
