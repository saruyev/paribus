"""Benchmark language-ID models on built test sets: is each clip given its language?

Usage: `python -m bench.lid --manifest M [--manifest M ...] --grid GRID --out DIR`

The truth is each record's `language`, and for clips with a phrase of another language
inserted, its `language_spans` (see `paribus.components.lid.scoring`). A set whose
records carry no language is refused: there is nothing to judge against.

Every clip is decoded once, at its own rate and with all its channels, and every model
gets that same audio; only `window_scores()` is timed. A record that names a `channel`
is decoded as that channel alone; any other record has one language for the whole file,
so its channels are averaged window by window. Each model runs once per clip, and its window
scores are judged every way the grid allows: each of `pools`, and both over every
language the model knows (`open`) and over the grid's `allowed` ones (`closed`), when
the grid lists them. The window length changes what a model hears, so it is a setting of
the model, and comparing lengths means listing the model once per length.

The run writes `clips.jsonl` (the window scores of every clip and model, per channel, so
it can be rescored without running the models again), `summary.csv` (one row per set,
model, pool, mode, condition, language and duration bucket, each also as `all`, with
the threads each model had next to its speed) and `run.json` (what was run, where, with
which package versions).
"""

import argparse
import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bench.common import cell, read_records, repeated, run_info, write_csv
from paribus.components.lid import LangScores, LanguageId, LidConfig, build_lid
from paribus.components.lid.scoring import (
    ClipResult,
    Judging,
    LidClip,
    Scoring,
    score_clip,
    summarize,
)
from paribus.engine.audio import load_audio
from paribus.engine.plugins import PLUGIN_MODULE, import_plugins
from paribus.engine.types import SampleRecord

# Packages whose versions decide the results, recorded in run.json.
_PACKAGES = ("speechbrain", "torch", "torchaudio", "numpy", "soxr", "av")
# Said in run.json, so nobody reads the numbers as more than they are.
_ASSUMPTION = (
    "Each clip's language is the one its test set says it is in, and inserted phrases "
    "are where its language_spans say. Read speech (FLEURS) is cleaner than calls, so "
    "these numbers are an upper bound for real data."
)
# Duration buckets by upper bound in seconds: where LID stops being sure is the question.
_BUCKETS = ((3.0, "<3s"), (10.0, "3-10s"), (float("inf"), ">10s"))
# What a summary row is keyed by, in order.
_ROW = ("set", "lid", "pool", "mode", "condition", "language", "duration")


class ScoringConfig(BaseModel):
    """The `scoring` block of a grid; see `lid.scoring.Scoring`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: float = Field(default=0.5, gt=0, lt=1)


class Grid(BaseModel):
    """A language-ID benchmark grid: models to compare and how to judge them.

    Attributes:
        plugins: Modules imported first, so that models they register can be listed.
        allowed: The languages a caller expects. When set, every clip is judged twice:
            over every language the model knows (`open`) and over these only (`closed`).
        scoring: The abstain threshold.
        pools: Ways of pooling window scores to compare. The model runs once per clip;
            each pool is applied to the same window scores, whatever `pool` a model's
            own config says.
        lids: Model settings as `build_lid` takes them; labels must be unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plugins: list[Annotated[str, Field(pattern=PLUGIN_MODULE)]] = Field(default_factory=list)
    allowed: list[str] | None = Field(default=None, min_length=1)
    scoring: ScoringConfig = ScoringConfig()
    pools: list[Literal["mean", "log_mean"]] = Field(default=["mean", "log_mean"], min_length=1)
    lids: list[dict[str, Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_labels(self) -> "Grid":
        """Reject two models with one label: their results would land in one row."""
        twice = repeated([_label(raw) for raw in self.lids])
        if twice:
            raise ValueError(f"LID labels must be unique, repeated: {', '.join(twice)}")
        return self

    @property
    def modes(self) -> dict[str, Sequence[str] | None]:
        """The ways of restricting languages, by name: `open`, and `closed` if allowed."""
        return {"open": None} | ({"closed": self.allowed} if self.allowed else {})


@dataclass(frozen=True)
class Judged:
    """One clip as one model saw it, judged one way.

    Attributes:
        set_name: The test set, named after the manifest's folder.
        lid: The model's label.
        pool: How its window scores were pooled.
        mode: `open` or `closed`, see `Grid.allowed`.
        result: How the model did.
        duration: Length of the audio in seconds.
        elapsed: Seconds the model took on it (the same for every pool and mode).
    """

    set_name: str
    lid: str
    pool: str
    mode: str
    result: ClipResult
    duration: float
    elapsed: float


@dataclass
class _Run:
    """What one benchmark run needs everywhere: the grid, the models and the results.

    Attributes:
        grid: The validated grid.
        lids: Built models by label, in grid order.
        judged: Every clip run, by every model, pool and mode.
    """

    grid: Grid
    lids: dict[str, LanguageId]
    judged: list[Judged] = field(default_factory=list)

    @property
    def threads(self) -> dict[str, int]:
        """CPU threads each model was given, by label, so speeds are read in context."""
        return {_label(raw): int(raw.get("threads", 1)) for raw in self.grid.lids}

    @property
    def window_s(self) -> dict[str, float]:
        """The window length of each model, by label, as its config defaults it."""
        default = float(LidConfig.model_fields["window_s"].default)
        return {_label(raw): float(raw.get("window_s", default)) for raw in self.grid.lids}


def load_grid(path: Path) -> Grid:
    """Read a grid file, import its plugins, and validate it.

    A plugin is found on `sys.path` or next to the grid file.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    grid = Grid.model_validate(raw)
    import_plugins(grid.plugins, path.resolve().parent)
    return grid


def iter_records(manifest: Path) -> Iterator[SampleRecord]:
    """Yield every record of a set, refusing one without a language to judge against.

    Raises:
        ValueError: If a record has no `language`, naming the set and the record.
    """
    for record in read_records(manifest):
        if record.language is None:
            raise ValueError(
                f"set {manifest.parent.name!r}: record {record.id!r} has no language, "
                "so language ID cannot be judged on it"
            )
        yield record


def combine(channels: list[list[LangScores]]) -> list[LangScores]:
    """Average the channels window by window: one language for the whole file.

    A record that names a channel is decoded as that one channel, which this returns as it is.
    """
    return [
        {code: sum(window[code] for window in group) / len(group) for code in group[0]}
        for group in zip(*channels, strict=True)
    ]


def run_clip(set_name: str, record: SampleRecord, run: _Run, out: Any) -> None:
    """Decode one record once, run every model on it once, judge it every grid way.

    One `clips.jsonl` line per model holds the window scores per channel, so any other
    pool, mode or threshold can be applied later without the model.
    """
    audio = load_audio(record)
    for label, lid in run.lids.items():
        started = time.perf_counter()
        channels = lid.window_scores(audio)
        elapsed = time.perf_counter() - started
        clip = LidClip(
            condition=str(record.meta.get("condition", "")),
            language=str(record.language),
            language_spans=record.language_spans,
            seconds=audio.duration,
            window_s=run.window_s[label],
            windows=combine(channels),
        )
        for how, (mode, allowed) in product(run.grid.pools, run.grid.modes.items()):
            judging = Judging(
                pool=how, allowed=allowed, scoring=Scoring(run.grid.scoring.threshold)
            )
            try:
                result = score_clip(clip, judging)
            except ValueError as error:
                raise ValueError(f"set {set_name!r}, record {record.id!r}: {error}") from None
            run.judged.append(Judged(set_name, label, how, mode, result, audio.duration, elapsed))
        line = _clip_line(record, label, channels, run.judged[-1], clip.window_s)
        out.write(json.dumps(line) + "\n")
        out.flush()  # so a long run\'s progress shows in the file as it goes


def summary_rows(run: _Run) -> list[dict[str, Any]]:
    """Return a row per set, model, pool, mode, condition, language and duration bucket.

    Condition, language and bucket each also come as `all`, so a row can be read for one
    language over every condition, or for one condition over every language.
    """
    groups: dict[tuple[str, ...], list[Judged]] = {}
    for item in run.judged:
        result = item.result
        for condition, language, bucket in product(
            (result.condition, "all"), (result.language, "all"), (bucket_of(item.duration), "all")
        ):
            key = (item.set_name, item.lid, item.pool, item.mode, condition, language, bucket)
            groups.setdefault(key, []).append(item)
    rows = []
    for names, group in sorted(groups.items()):
        row = dict(zip(_ROW, names, strict=True)) | asdict(summarize([i.result for i in group]))
        rows.append(row | {"rtf": _rtf(group), "threads": run.threads.get(names[1])})
    return rows


def bucket_of(seconds: float) -> str:
    """Return the duration bucket of a clip: `<3s`, `3-10s` or `>10s`."""
    return next(name for bound, name in _BUCKETS if seconds < bound)


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print every condition's headline numbers over all languages and durations."""
    columns = ("accuracy", "mean_p_truth", "abstain_rate", "insert_found_rate", "rtf")
    head = f"{'set':<12}{'lid':<14}{'pool':<10}{'mode':<8}{'condition':<18}"
    print(head + "".join(f"{c:>18}" for c in columns))
    for row in rows:
        if row["language"] != "all" or row["duration"] != "all":
            continue
        name = f"{row['set']:<12}{row['lid']:<14}{row['pool']:<10}{row['mode']:<8}"
        print(name + f"{row['condition']:<18}" + "".join(f"{cell(row[c]):>18}" for c in columns))


def write_run(grid: Grid, manifests: list[Path], run: _Run, path: Path) -> None:
    """Write what was run: grid, manifests, counts, the assumption, code and machine."""
    document = {
        "grid": grid.model_dump(),
        "manifests": [str(manifest.resolve()) for manifest in manifests],
        "assumption": _ASSUMPTION,
        "judged": len(run.judged),
        **run_info(_PACKAGES),
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Command line: run one grid on one or more test sets."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
        help="manifest.jsonl of a built test set; repeat for several",
    )
    parser.add_argument("--grid", type=Path, required=True, help="grid YAML file")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    args = parser.parse_args()
    grid = load_grid(args.grid)
    run = _Run(grid, {_label(raw): build_lid(raw) for raw in grid.lids})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.jsonl").open("w", encoding="utf-8") as out:
        for manifest in args.manifest:
            for record in iter_records(manifest):
                run_clip(manifest.parent.name, record, run, out)
    rows = summary_rows(run)
    write_csv(rows, args.out / "summary.csv")
    print_table(rows)
    write_run(grid, args.manifest, run, args.out / "run.json")
    print(f"judged {len(run.judged)} clip runs; wrote {args.out}")


def _rtf(group: list[Judged]) -> float | None:
    """Seconds of `window_scores()` per second of audio over a group's clips.

    A group holds one pool and one mode, so every item is a separate model run.
    """
    heard = sum(item.duration for item in group)
    return sum(item.elapsed for item in group) / heard if heard else None


def _clip_line(
    record: SampleRecord,
    label: str,
    channels: list[list[LangScores]],
    item: Judged,
    window_s: float,
) -> dict[str, Any]:
    """Return one `clips.jsonl` line: the record, the model, its window scores per channel."""
    return {
        "set": item.set_name,
        "id": record.id,
        "condition": item.result.condition,
        "channel": record.channel,
        "language": record.language,
        "language_spans": record.language_spans,
        "lid": label,
        "window_s": window_s,
        "windows": channels,
        "duration": item.duration,
        "elapsed": item.elapsed,
    }


def _label(raw: dict[str, Any]) -> str:
    """Return the report label of model settings, as `LidConfig.label` would."""
    return str(raw.get("name") or raw.get("type", ""))


if __name__ == "__main__":
    main()
