"""Measure the rung-1 signals against gold on a built test set, per stratum.

Usage: `python -m bench.signals --manifest M --features CONFIG --signals CONFIG
[--pipeline YAML] [--stratum KEY] [--min-n N] --out DIR`

Every record gets the packs of the features config and the transcription of the
pipeline (or its own output), as in `bench.features`, and both come from the feature
cache when stored. Each signal of the signals config then answers about every row, and
the record's reference gives the gold labels. The reliability of each signal against
gold, on its own symptom, is reported overall and per stratum (`engine/reliability.py`).

A built test set is synthetic: these numbers measure how a signal reacts to a known
corruption, not how it does on real traffic (architecture section 1).

Writes `signals.jsonl` (one line per row: record, channel, stratum, each signal's score
and flag, the gold labels), `reliability.csv` and `run.json`.
"""

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from bench.common import read_records, run_info, write_csv
from bench.features import compute, transcript_source
from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.sources import TranscriptSource
from paribus.engine.features import Components
from paribus.engine.features.runner import FeatureRunner, load_features_config
from paribus.engine.gold import GoldConfig, GoldRow, gold_rows
from paribus.engine.reliability import Reliability, reliability
from paribus.engine.signals import Signal, SignalRow, evaluate, load_signals
from paribus.engine.types import SampleRecord
from paribus.settings.app import AppSettings
from paribus.store.feature_cache import FeatureCache

# Packages whose versions go into run.json.
_PACKAGES = ("paribus", "silero-vad", "onnxruntime", "torch", "pyloudnorm", "faster-whisper")


@dataclass(frozen=True)
class Setup:
    """What every record is judged with.

    Attributes:
        runner: The feature packs.
        signals: The signals, in config order.
        transcripts: Where a record's transcription comes from.
        gold: Where gold symptoms start.
        stratum_key: The metadata key results are grouped by.
    """

    runner: FeatureRunner
    signals: Sequence[Signal]
    transcripts: TranscriptSource
    gold: GoldConfig
    stratum_key: str


@dataclass(frozen=True)
class Judgement:
    """What one record gave: its signal answers and gold, or its error.

    Attributes:
        record_id: The record's id.
        stratum: Its value of the stratum key.
        signals: Every signal's answer about every row of the record.
        gold: Its gold rows; empty when it has none.
        error: `ErrorType: message` when its features failed, else None.
    """

    record_id: str
    stratum: str
    signals: list[SignalRow] = field(default_factory=list)
    gold: list[GoldRow] = field(default_factory=list)
    error: str | None = None


def row_text(transcription: Transcription | None, channel: int | None) -> str | None:
    """Return what the model wrote for one row; None without a transcription or on failure.

    A row about all channels reads the one transcript; a channel past the last
    transcript was given no text.
    """
    if transcription is None or transcription.failed:
        return None
    transcripts = transcription.transcripts
    index = channel or 0
    return transcripts[index].text if index < len(transcripts) else ""


def judge(record: SampleRecord, setup: Setup, cache: FeatureCache) -> Judgement:
    """Compute the record's features, then every signal's answer and the record's gold."""
    outcome = compute(record, setup.runner, cache, setup.stratum_key)
    if outcome.error is not None:
        return Judgement(record.id, outcome.stratum, error=outcome.error)
    transcription = setup.transcripts.transcription(record)
    answers = [
        answer
        for row in outcome.rows
        for answer in evaluate(setup.signals, row, row_text(transcription, row.channel))
    ]
    gold = [] if transcription is None else gold_rows(record, transcription, setup.gold)
    return Judgement(record.id, outcome.stratum, answers, gold)


def write_judgement(judgement: Judgement, out: TextIO) -> None:
    """Write one line per row of the record (signals and gold), or one with its error."""
    if judgement.error is not None:
        line: dict[str, Any] = {
            "record": judgement.record_id,
            "stratum": judgement.stratum,
            "error": judgement.error,
        }
        out.write(json.dumps(line, ensure_ascii=False) + "\n")
        return
    gold = {row.channel: dict(row.labels) for row in judgement.gold}
    channels = dict.fromkeys(answer.channel for answer in judgement.signals)
    for channel in channels:
        line = {
            "record": judgement.record_id,
            "channel": channel,
            "stratum": judgement.stratum,
            "signals": {
                a.signal: {"score": a.score, "flag": a.flag}
                for a in judgement.signals
                if a.channel == channel
            },
            "gold": gold.get(channel),
        }
        out.write(json.dumps(line, ensure_ascii=False) + "\n")


def reliability_rows(results: Sequence[Reliability]) -> list[dict[str, Any]]:
    """Return one CSV row per result, intervals split into low and high, rounded."""
    return [
        {
            "signal": r.signal,
            "symptom": r.symptom,
            "stratum": r.stratum,
            "rows": r.rows,
            "unanswered": r.unanswered,
            "positives": r.positives,
            "tp": r.tp,
            "fp": r.fp,
            "fn": r.fn,
            "tn": r.tn,
            "precision": _round(r.precision),
            "precision_low": _round(r.precision_ci and r.precision_ci[0]),
            "precision_high": _round(r.precision_ci and r.precision_ci[1]),
            "recall": _round(r.recall),
            "recall_low": _round(r.recall_ci and r.recall_ci[0]),
            "recall_high": _round(r.recall_ci and r.recall_ci[1]),
            "auroc": _round(r.auroc),
            "too_few": r.too_few,
        }
        for r in results
    ]


def _round(value: float | None) -> float | None:
    """Return `value` to 4 decimals, None kept."""
    return None if value is None else round(value, 4)


def run(
    records: Iterable[SampleRecord], setup: Setup, cache: FeatureCache, out_dir: Path
) -> list[Judgement]:
    """Judge every record, writing `signals.jsonl` into `out_dir` as it goes (line-buffered)."""
    judgements = []
    with (out_dir / "signals.jsonl").open("w", encoding="utf-8", buffering=1) as out:
        for record in records:
            judgement = judge(record, setup, cache)
            write_judgement(judgement, out)
            judgements.append(judgement)
    return judgements


def measure_all(judgements: Sequence[Judgement], min_n: int) -> list[Reliability]:
    """Return every signal's reliability vs gold over the judged records, per stratum."""
    strata = {j.record_id: j.stratum for j in judgements}
    answers = [answer for j in judgements for answer in j.signals]
    gold = [row for j in judgements for row in j.gold]
    return reliability(answers, gold, strata, min_n)


def main() -> None:
    """Command line: judge one signals config against gold on one test set."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.jsonl of a set")
    parser.add_argument("--features", type=Path, required=True, help="features config YAML")
    parser.add_argument("--signals", type=Path, required=True, help="signals config YAML")
    parser.add_argument("--pipeline", type=Path, help="pipeline YAML for transcripts")
    parser.add_argument("--stratum", default="condition", help="meta key to report by")
    parser.add_argument("--min-n", type=int, default=30, help="rows below which a stratum is thin")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    args = parser.parse_args()
    features = load_features_config(args.features)
    signals = load_signals(args.signals)
    args.out.mkdir(parents=True, exist_ok=True)
    with FeatureCache.open(AppSettings()) as cache:
        source = transcript_source(args.pipeline, cache)
        runner = FeatureRunner.from_config(
            features, Components(features.vad, features.tagger, source)
        )
        setup = Setup(runner, signals, source, GoldConfig(), args.stratum)
        judgements = run(read_records(args.manifest), setup, cache, args.out)
    write_csv(reliability_rows(measure_all(judgements, args.min_n)), args.out / "reliability.csv")
    info = {
        "manifest": str(args.manifest),
        "features": features.model_dump(),
        "signals": str(args.signals),
        "pipeline": None if args.pipeline is None else str(args.pipeline),
        "gold": setup.gold.model_dump(),
        "records": len(judgements),
        "errors": sum(j.error is not None for j in judgements),
        "gold_rows": sum(len(j.gold) for j in judgements),
        **run_info(_PACKAGES),
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
