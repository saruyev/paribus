"""Compute feature packs over a built test set: what they say per stratum, and how fast.

Usage: `python -m bench.features --manifest M --features CONFIG [--pipeline YAML]
[--stratum KEY] --out DIR`

Every record gets the packs of the features config (`config/features/default.yaml`),
one row per channel. Transcripts for the `asr_output` pack come from the records'
own outputs, or, with `--pipeline`, from that pipeline run once per record and stored
in the feature cache. Everything expensive (VAD, tagger, levels, transcripts) is cached
by content hash, so the second run of the same set shows what a re-run costs.

A record that fails (audio that does not decode, a model that crashes) is written with
its error and counted; the run goes on.

Writes `features.jsonl` (one line per row: record, channel, stratum, values),
`summary.csv` (per stratum: records, errors, and the median of every numeric feature)
and `run.json` (what was run, where, and how long a record took).
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import yaml

from bench.common import read_records, run_info, write_csv
from paribus.components.asr.pipeline import build_pipeline
from paribus.components.asr.sources import ExistingOutputs, TranscriptSource
from paribus.components.asr.stored import StoredPipeline
from paribus.engine.features import Components, FeatureRow
from paribus.engine.features.runner import FeatureRunner, load_features_config
from paribus.engine.strata import MISSING
from paribus.engine.types import SampleRecord
from paribus.settings.app import AppSettings
from paribus.store.feature_cache import FeatureCache

# Packages whose versions go into run.json.
_PACKAGES = ("paribus", "silero-vad", "onnxruntime", "torch", "pyloudnorm", "faster-whisper")


@dataclass(frozen=True)
class Outcome:
    """What one record gave: its rows or its error, its stratum and how long it took.

    Attributes:
        record_id: The record's id.
        stratum: The record's value of the stratum key, `(missing)` without one.
        rows: Its merged feature rows; empty when it failed.
        seconds: Wall time of computing every pack on it.
        error: `ErrorType: message` when it failed, else None.
    """

    record_id: str
    stratum: str
    rows: list[FeatureRow]
    seconds: float
    error: str | None = None


def compute(record: SampleRecord, runner: FeatureRunner, cache: FeatureCache, key: str) -> Outcome:
    """Compute every pack on one record, timing it; an exception becomes the outcome's error."""
    stratum = str(record.meta.get(key, MISSING)) if key else MISSING
    start = time.perf_counter()
    try:
        rows = runner.compute(record, cache)
    except Exception as error:  # a failing record is a result, not a crash of the run
        seconds = time.perf_counter() - start
        return Outcome(record.id, stratum, [], seconds, f"{type(error).__name__}: {error}")
    return Outcome(record.id, stratum, rows, time.perf_counter() - start)


def write_outcome(outcome: Outcome, out: TextIO) -> None:
    """Write one line per row of `outcome`, or one line with its error."""
    if outcome.error is not None:
        line: dict[str, Any] = {
            "record": outcome.record_id,
            "stratum": outcome.stratum,
            "error": outcome.error,
        }
        out.write(json.dumps(line, ensure_ascii=False) + "\n")
    for row in outcome.rows:
        line = {
            "record": row.record_id,
            "channel": row.channel,
            "stratum": outcome.stratum,
            "values": dict(row.values),
        }
        out.write(json.dumps(line, ensure_ascii=False) + "\n")


def summary_rows(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    """Return one row per stratum: records, errors, and each numeric feature's median.

    A feature that is None on a row (no speech, a failed model) does not count towards
    its median; a stratum where it is never set gets an empty cell.
    """
    by_stratum: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_stratum[outcome.stratum].append(outcome)
    return [_stratum_row(name, by_stratum[name]) for name in sorted(by_stratum)]


def _stratum_row(name: str, outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """Summarize the outcomes of one stratum: counts, then medians in feature order."""
    values: dict[str, list[float]] = defaultdict(list)
    for outcome in outcomes:
        for feature_row in outcome.rows:
            for feature, value in feature_row.values.items():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    values[feature].append(float(value))
    row: dict[str, Any] = {
        "stratum": name,
        "records": len(outcomes),
        "errors": sum(outcome.error is not None for outcome in outcomes),
    }
    row.update({f"median_{k}": round(statistics.median(v), 4) for k, v in values.items()})
    return row


def timing(outcomes: Sequence[Outcome]) -> dict[str, float | int]:
    """Return records, errors, total seconds and mean and p95 milliseconds per record."""
    times = sorted(outcome.seconds * 1000 for outcome in outcomes)
    if not times:
        return {"records": 0, "errors": 0, "total_s": 0.0}
    return {
        "records": len(times),
        "errors": sum(outcome.error is not None for outcome in outcomes),
        "total_s": round(sum(times) / 1000, 2),
        "mean_ms": round(statistics.fmean(times), 1),
        "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 1),
    }


def transcript_source(pipeline: Path | None, cache: FeatureCache) -> TranscriptSource:
    """Return the records' own outputs, or the pipeline in `pipeline`, run once and stored."""
    if pipeline is None:
        return ExistingOutputs()
    with pipeline.open(encoding="utf-8") as handle:
        return StoredPipeline(build_pipeline(yaml.safe_load(handle)), cache)


def run(
    records: Iterable[SampleRecord],
    runner: FeatureRunner,
    cache: FeatureCache,
    out_dir: Path,
    key: str,
) -> list[Outcome]:
    """Compute every record, writing `features.jsonl` into `out_dir` as it goes.

    The file is line-buffered, so a long run shows its progress and a run that is
    killed keeps every record it finished.
    """
    outcomes = []
    with (out_dir / "features.jsonl").open("w", encoding="utf-8", buffering=1) as out:
        for record in records:
            outcome = compute(record, runner, cache, key)
            write_outcome(outcome, out)
            outcomes.append(outcome)
    return outcomes


def main() -> None:
    """Command line: compute one features config over one test set."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.jsonl of a set")
    parser.add_argument("--features", type=Path, required=True, help="features config YAML")
    parser.add_argument("--pipeline", type=Path, help="pipeline YAML for transcripts")
    parser.add_argument("--stratum", default="condition", help="meta key to summarize by")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    args = parser.parse_args()
    config = load_features_config(args.features)
    args.out.mkdir(parents=True, exist_ok=True)
    with FeatureCache.open(AppSettings()) as cache:
        components = Components(config.vad, config.tagger, transcript_source(args.pipeline, cache))
        runner = FeatureRunner.from_config(config, components)
        outcomes = run(read_records(args.manifest), runner, cache, args.out, args.stratum)
    rows = summary_rows(outcomes)
    write_csv(rows, args.out / "summary.csv")
    info = {
        "manifest": str(args.manifest),
        "features": config.model_dump(),
        "pipeline": None if args.pipeline is None else str(args.pipeline),
        "timing": timing(outcomes),
        **run_info(_PACKAGES),
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info["timing"]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
