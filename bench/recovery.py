"""Score slice search on a population test set: which injected slices it finds, which it invents.

Usage: `python -m bench.recovery --manifest M --features CONFIG --signals CONFIG
[--pipeline YAML] --out DIR`

Every record gets the packs of the features config and the transcription of the pipeline
(from the feature cache when stored), as in `bench.signals`. For each symptom (`hallucination`,
`high_error`) the truth comes from the record's reference: the gold label of every row, and
from it the injected conditions the symptom is truly enriched in (`relevant_conditions`).
Then one no-agent search (`search_slices` without hypotheses) runs per signal of that symptom,
plus one on the gold label itself, the ceiling a perfect signal would give. Each search is
scored against the injected conditions (`engine/recovery.py`): recall over the symptom's
relevant conditions, precision over the reported slices, false slices listed.

A condition the set cannot judge is not scored as lost: `switch_en` has no gold (a mid-clip
insert leaves the reference unknown), and duplicates need a feature that does not exist yet.
The set is synthetic: these numbers measure sensitivity to a known corruption, not how a
search does on real traffic (architecture section 1).

Writes `recovery.csv` (one line per search and condition: the condition's rows, whether it is a
target, whether it was recovered, the best slice), `summary.csv` (one line per search: recall,
precision, false slices), `slices.jsonl` (every reported slice with its verdict) and `run.json`.
"""

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.common import read_records, run_info, write_csv
from bench.features import compute, transcript_source
from bench.signals import Setup, row_text
from paribus.engine.features import Components, FeatureRow, FeatureSpec
from paribus.engine.features.runner import FeatureRunner, load_features_config
from paribus.engine.gold import SYMPTOMS, GoldConfig, GoldRow, gold_rows
from paribus.engine.recovery import Recovery, recover, relevant_conditions
from paribus.engine.signals import SignalRow, evaluate, load_signals
from paribus.engine.slice_search import FrameInputs, SearchResult, build_frame, search_slices
from paribus.engine.slices import Frame
from paribus.engine.strata import group_key
from paribus.engine.types import SampleRecord
from paribus.settings.app import AppSettings
from paribus.store.feature_cache import FeatureCache

# Packages whose versions go into run.json.
_PACKAGES = ("paribus", "silero-vad", "onnxruntime", "torch", "pyloudnorm", "faster-whisper")

# The meta key that names the condition a row was built with.
CONDITION_KEY = "condition"


@dataclass
class Collected:
    """Everything the searches need from one pass over the records.

    Attributes:
        features: Feature rows of every record that did not fail.
        signals: Rung-1 signal answers about those rows.
        gold: Gold rows of the records that have a reference.
        condition_of: Record id -> the condition it was built with.
        groups: Record id -> its group key (what the bootstrap resamples).
        errors: Record id -> error, for the records whose features failed.
    """

    features: list[FeatureRow] = field(default_factory=list)
    signals: list[SignalRow] = field(default_factory=list)
    gold: list[GoldRow] = field(default_factory=list)
    condition_of: dict[str, str] = field(default_factory=dict)
    groups: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Search:
    """One scored search.

    Attributes:
        symptom: The symptom searched for.
        signal: The signal whose flag was the symptom (`gold:<symptom>` for the ceiling).
        positives: Rows the signal flagged.
        answered: Rows the signal answered about.
        result: The search's ranked slices.
        recovery: Its score against the injected conditions.
    """

    symptom: str
    signal: str
    positives: int
    answered: int
    result: SearchResult
    recovery: Recovery


def collect(records: Iterable[SampleRecord], setup: Setup, cache: FeatureCache) -> Collected:
    """Compute features, signals and gold for every record; a failed record is recorded."""
    collected = Collected()
    for record in records:
        outcome = compute(record, setup.runner, cache, setup.stratum_key)
        if outcome.error is not None:
            collected.errors[record.id] = outcome.error
            continue
        transcription = setup.transcripts.transcription(record)
        collected.features.extend(outcome.rows)
        for row in outcome.rows:
            text = row_text(transcription, row.channel)
            collected.signals.extend(evaluate(setup.signals, row, text))
        if transcription is not None:
            collected.gold.extend(gold_rows(record, transcription, setup.gold))
        collected.condition_of[record.id] = str(record.meta.get(CONDITION_KEY, "(missing)"))
        collected.groups[record.id] = group_key(record)
    return collected


def gold_signal_rows(gold: Sequence[GoldRow], symptom: str) -> list[SignalRow]:
    """Return gold as an ideal signal named `gold:<symptom>`: its flag is the true label."""
    name = f"gold:{symptom}"
    return [
        SignalRow(g.record_id, g.channel, name, symptom, None, g.labels.get(symptom)) for g in gold
    ]


def _frame(
    collected: Collected, specs: Sequence[FeatureSpec], rows: list[SignalRow], name: str
) -> Frame:
    """Build the frame whose symptom is the flag of signal `name` in `rows`."""
    return build_frame(collected.features, rows, FrameInputs(specs, name, collected.groups))


def _truth(frame: Frame, collected: Collected) -> dict[str, str]:
    """Return every frame row's condition; a row key is `record_id#channel`."""
    return {key: collected.condition_of[key.rsplit("#", 1)[0]] for key in frame.keys}


def search_one(
    collected: Collected,
    specs: Sequence[FeatureSpec],
    rows: list[SignalRow],
    name: str,
) -> tuple[Frame, SearchResult]:
    """Run the no-agent search on the frame whose symptom is signal `name`."""
    frame = _frame(collected, specs, rows, name)
    return frame, search_slices(frame)


def run_symptom(collected: Collected, specs: Sequence[FeatureSpec], symptom: str) -> list[Search]:
    """Search `symptom` with every signal of it and with gold, scoring all by the gold truth.

    Targets are the conditions where gold shows the symptom enriched, so a weak rung-1 signal
    is judged by what a search could have found, not by what the signal happened to see.
    """
    gold_signals = gold_signal_rows(collected.gold, symptom)
    gold_name = f"gold:{symptom}"
    gold_frame = _frame(collected, specs, gold_signals, gold_name)
    truth = _truth(gold_frame, collected)
    targets = relevant_conditions(gold_frame, truth)
    names = sorted({r.signal for r in collected.signals if r.symptom == symptom})
    searches = []
    for name, rows in [(gold_name, gold_signals)] + [(n, collected.signals) for n in names]:
        frame, result = search_one(collected, specs, rows, name)
        masks = [item.slice.mask(frame) for item in result.slices]
        flags = [r.flag for r in rows if r.signal == name]
        searches.append(
            Search(
                symptom,
                name,
                sum(f is True for f in flags),
                sum(f is not None for f in flags),
                result,
                recover(frame.keys, truth, masks, targets),
            )
        )
    return searches


def summary_rows(searches: Sequence[Search]) -> list[dict[str, Any]]:
    """Return one summary line per search: recall, precision and the false slices."""
    return [
        {
            "symptom": s.symptom,
            "signal": s.signal,
            "positives": s.positives,
            "answered": s.answered,
            "targets": " ".join(s.recovery.targets),
            "slices": len(s.result.slices),
            "recall": _round(s.recovery.recall),
            "covered_recall": _round(s.recovery.covered_recall),
            "precision": _round(s.recovery.precision),
            "false_slices": len(s.recovery.false_slices),
        }
        for s in searches
    ]


def condition_rows(searches: Sequence[Search]) -> list[dict[str, Any]]:
    """Return one line per search and corrupted condition: target, recovered, best slice."""
    rows = []
    for s in searches:
        for c in s.recovery.conditions:
            best = None if c.best_slice is None else s.result.slices[c.best_slice].slice.describe()
            rows.append(
                {
                    "symptom": s.symptom,
                    "signal": s.signal,
                    "condition": c.condition,
                    "rows": c.rows,
                    "target": c.condition in s.recovery.targets,
                    "recovered": c.recovered,
                    "covered": c.covered,
                    "jaccard": _round(c.jaccard),
                    "coverage": _round(c.coverage),
                    "best_slice": best,
                }
            )
    return rows


def slice_lines(searches: Sequence[Search]) -> list[dict[str, Any]]:
    """Return one record per reported slice with its statistics and verdict."""
    lines = []
    for s in searches:
        for item, verdict in zip(s.result.slices, s.recovery.slices, strict=True):
            lines.append(
                {
                    "symptom": s.symptom,
                    "signal": s.signal,
                    "slice": item.slice.describe(),
                    "source": item.source,
                    "rows": verdict.rows,
                    "lift": _round(item.stats.lift),
                    "q_value": _round(item.stats.q_value),
                    "purity": _round(verdict.purity),
                    "closest": verdict.best_condition,
                    "jaccard": _round(verdict.jaccard),
                    "true": verdict.true,
                }
            )
    return lines


def _round(value: float | None) -> float | None:
    """Return `value` to 4 decimals, None kept."""
    return None if value is None else round(value, 4)


def main() -> None:
    """Command line: score the no-agent slice search on one population test set."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.jsonl of a set")
    parser.add_argument("--features", type=Path, required=True, help="features config YAML")
    parser.add_argument("--signals", type=Path, required=True, help="signals config YAML")
    parser.add_argument("--pipeline", type=Path, help="pipeline YAML for transcripts")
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
        setup = Setup(runner, signals, source, GoldConfig(), CONDITION_KEY)
        collected = collect(read_records(args.manifest), setup, cache)
    searches = [s for symptom in SYMPTOMS for s in run_symptom(collected, runner.specs, symptom)]
    write_csv(summary_rows(searches), args.out / "summary.csv")
    write_csv(condition_rows(searches), args.out / "recovery.csv")
    with (args.out / "slices.jsonl").open("w", encoding="utf-8") as out:
        for line in slice_lines(searches):
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
    info = {
        "manifest": str(args.manifest),
        "features": features.model_dump(),
        "signals": str(args.signals),
        "pipeline": None if args.pipeline is None else str(args.pipeline),
        "records": len(collected.condition_of),
        "errors": collected.errors,
        "gold_rows": len(collected.gold),
        **run_info(_PACKAGES),
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
