"""Benchmark audio taggers on built test sets: does each one notice the added background?

Usage: `python -m bench.tagger --manifest M [--manifest M ...] --grid GRID --out DIR`

Only known corruption is judged (see `paribus.components.tagger.scoring`): a clip
with music or noise mixed in is compared with the same phrase in the `baseline`
condition, and a clip that is only background is held to a threshold. Clips nobody
corrupted are never scored on their own, since a "noise" score there may be real noise
in the source. So only the baseline and the clips with a known background are run; a
set without any known background is refused.

Every clip is decoded once, at its own rate and with all its channels, and every tagger
gets that same audio; only `tags()` is timed. A record that names a `channel` gets that
channel alone; any other record has one truth for the whole file, so its channels are
combined by taking each group's highest score. Each tagger runs once per clip; its
window scores are pooled every way the grid's `pools` lists. The run writes
`clips.jsonl` (the window scores of every clip and tagger, per channel, so it can be
rescored or pooled anew without running the models again), `summary.csv` (one row per
set, condition, tagger, pool and added group, plus `all` rows, with the threads each
tagger had next to its speed) and `run.json` (what was run, where, with which package
versions).
"""

import argparse
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from bench.common import cell, read_records, repeated, run_info, write_csv
from paribus.components.tagger import Tagger, Tags, WindowScores, build_tagger, pool
from paribus.components.tagger.scoring import (
    ClipResult,
    Scoring,
    TaggedClip,
    added_tag,
    score_clips,
    summarize,
)
from paribus.engine.audio import load_audio
from paribus.engine.plugins import PLUGIN_MODULE, import_plugins
from paribus.engine.types import SampleRecord

# Packages whose versions decide the results, recorded in run.json.
_PACKAGES = ("transformers", "torch", "numpy", "soxr", "av")
# Said in run.json, so nobody reads the numbers as more than they are.
_ASSUMPTION = (
    "Only backgrounds the test set added are judged, against the same phrase without "
    "them. Clips nobody corrupted are not scored: a score there may be real noise or "
    "music in the source, so precision on real data is not measured here."
)


class ScoringConfig(BaseModel):
    """The `scoring` block of a grid; see `tagger.scoring.Scoring` for each value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: str = "clean"
    margin: float = Field(default=0.1, ge=0, lt=1)
    threshold: float = Field(default=0.5, gt=0, lt=1)


class Grid(BaseModel):
    """A tagger benchmark grid: taggers to compare, what was added, how to judge it.

    Attributes:
        plugins: Modules imported first, so that taggers they register can be listed.
        truth: Group -> the background sources (the part of `background_id` before
            `/`) that count as that group.
        scoring: Baseline condition, margin and threshold for every clip.
        pools: Ways of pooling window scores to compare. The model runs once per clip;
            each pool is applied to the same window scores, whatever `pool` a tagger's
            own config says.
        taggers: Tagger settings as `build_tagger` takes them; labels must be unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plugins: list[Annotated[str, Field(pattern=PLUGIN_MODULE)]] = Field(default_factory=list)
    truth: dict[str, list[str]] = Field(min_length=1)
    scoring: ScoringConfig = ScoringConfig()
    pools: list[Literal["max", "mean"]] = Field(default=["max", "mean"], min_length=1)
    taggers: list[dict[str, Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_labels(self) -> "Grid":
        """Reject two taggers with one label: their results would land in one row."""
        twice = repeated([_label(raw) for raw in self.taggers])
        if twice:
            raise ValueError(f"tagger labels must be unique, repeated: {', '.join(twice)}")
        return self


@dataclass(frozen=True)
class Tagged:
    """One clip as one tagger saw it, pooled one way.

    Attributes:
        set_name: The test set, named after the manifest's folder.
        tagger: The tagger's label.
        pool: How its window scores were pooled.
        clip: Its combined tags and what is known about it.
        duration: Length of the audio in seconds.
        elapsed: Seconds the tagger took on it (the same for every pool).
    """

    set_name: str
    tagger: str
    pool: str
    clip: TaggedClip
    duration: float
    elapsed: float


@dataclass
class _Run:
    """What one benchmark run needs everywhere: the grid, the taggers and the results.

    Attributes:
        grid: The validated grid.
        taggers: Built taggers by label, in grid order.
        tagged: Every clip run, by every tagger and pool.
        not_run: Records left out: neither baseline nor with a known background.
        unpaired: Corrupted clips without a baseline, by (set, tagger).
    """

    grid: Grid
    taggers: dict[str, Tagger]
    tagged: list[Tagged] = field(default_factory=list)
    not_run: int = 0
    unpaired: dict[str, int] = field(default_factory=dict)

    @property
    def threads(self) -> dict[str, int]:
        """CPU threads each tagger was given, by label, so speeds are read in context."""
        return {_label(raw): int(raw.get("threads", 1)) for raw in self.grid.taggers}

    @property
    def scoring(self) -> Scoring:
        """The grid's scoring settings as `tagger.scoring` takes them."""
        return Scoring(**self.grid.scoring.model_dump())


def load_grid(path: Path) -> Grid:
    """Read a grid file, import its plugins, and validate it.

    A plugin is found on `sys.path` or next to the grid file.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    grid = Grid.model_validate(raw)
    import_plugins(grid.plugins, path.resolve().parent)
    return grid


def iter_records(manifest: Path, run: _Run) -> Iterator[SampleRecord]:
    """Yield the records worth running: the baseline and those with a background."""
    for record in read_records(manifest):
        baseline = record.meta.get("condition") == run.grid.scoring.baseline
        if baseline or record.meta.get("background_id") is not None:
            yield record
        else:
            run.not_run += 1


def combine(channels: list[Tags]) -> Tags:
    """Return each group's highest score over the channels: "heard on any channel"."""
    return {group: max(tags[group] for tags in channels) for group in channels[0]}


def run_clip(set_name: str, record: SampleRecord, run: _Run, out: Any) -> None:
    """Decode one record once, run every tagger on it once, pool every grid way.

    One `clips.jsonl` line per tagger holds the window scores per channel, so any
    pooling can be recomputed later without the model.
    """
    audio = load_audio(record)
    background = record.meta.get("background_id")
    added = added_tag(str(background) if background is not None else None, run.grid.truth)
    source_id = record.meta.get("source_id")
    for label, tagger in run.taggers.items():
        started = time.perf_counter()
        channels = tagger.window_scores(audio)
        elapsed = time.perf_counter() - started
        for how in run.grid.pools:
            tags = combine([pool(scores, how) for scores in channels])
            _check_groups(label, tags, run.grid.truth)
            clip = TaggedClip(
                condition=str(record.meta.get("condition", "")),
                source_id=str(source_id) if source_id is not None else None,
                channel=record.channel,
                added=added,
                tags=tags,
            )
            run.tagged.append(Tagged(set_name, label, how, clip, audio.duration, elapsed))
        out.write(json.dumps(_clip_line(record, label, channels, run.tagged[-1])) + "\n")
        out.flush()  # so a long run\'s progress shows in the file as it goes


def summary_rows(run: _Run) -> list[dict[str, Any]]:
    """Return a row per set, condition, tagger, pool and added group, plus `all` rows.

    Raises:
        ValueError: If a set has no clip with a known added background.
    """
    rows = []
    for (set_name, label, how), tagged in sorted(_by(run.tagged, _key).items()):
        clips = [item.clip for item in tagged]
        try:
            results, unpaired = score_clips(clips, list(run.grid.truth), run.scoring)
        except ValueError as error:
            raise ValueError(f"set {set_name!r}: {error}") from None
        run.unpaired[f"{set_name}/{label}"] = unpaired
        speeds = _rtf(tagged)
        threads = run.threads.get(label)
        groups: dict[tuple[str, str], list[ClipResult]] = {}
        for result in results:
            for condition in (result.condition, "all"):
                groups.setdefault((condition, result.target), []).append(result)
        for (condition, target), group in sorted(groups.items()):
            row = {"set": set_name, "condition": condition, "tagger": label, "pool": how}
            row |= {"target": target} | asdict(summarize(group))
            rows.append(row | {"rtf": speeds.get(condition), "threads": threads})
    return rows


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print the headline numbers of every row, `-` where there is no basis for one."""
    columns = ("win_rate", "mean_rise", "found_rate", "confused_rate", "rtf")
    head = f"{'set':<16}{'condition':<16}{'tagger':<20}{'pool':<6}{'target':<8}"
    print(head + "".join(f"{c:>15}" for c in columns))
    for row in rows:
        cells = "".join(f"{cell(row[c]):>15}" for c in columns)
        name = f"{row['set']:<16}{row['condition']:<16}{row['tagger']:<20}{row['pool']:<6}"
        name += f"{row['target']:<8}"
        print(name + cells)


def write_run(grid: Grid, manifests: list[Path], run: _Run, path: Path) -> None:
    """Write what was run: grid, manifests, counts, the assumption, code and machine."""
    document = {
        "grid": grid.model_dump(),
        "manifests": [str(manifest.resolve()) for manifest in manifests],
        "assumption": _ASSUMPTION,
        "tagged": len(run.tagged),
        "not_run": run.not_run,
        "unpaired": run.unpaired,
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
    run = _Run(grid, {_label(raw): build_tagger(raw) for raw in grid.taggers})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.jsonl").open("w", encoding="utf-8") as out:
        for manifest in args.manifest:
            for record in iter_records(manifest, run):
                run_clip(manifest.parent.name, record, run, out)
    rows = summary_rows(run)
    write_csv(rows, args.out / "summary.csv")
    print_table(rows)
    write_run(grid, args.manifest, run, args.out / "run.json")
    print(f"tagged {len(run.tagged)} clip runs, {run.not_run} records not needed; wrote {args.out}")


def _check_groups(label: str, tags: Tags, truth: dict[str, list[str]]) -> None:
    """Fail when a tagger has no score for a truth group, naming both.

    Raises:
        ValueError: If a truth group is missing from the tagger's groups.
    """
    missing = sorted(set(truth) - set(tags))
    if missing:
        raise ValueError(f"tagger {label!r} has no group for truth {missing}; add it to groups")


def _by[K](tagged: list[Tagged], key: Callable[[Tagged], K]) -> dict[K, list[Tagged]]:
    """Group tagged clips by `key(item)`."""
    groups: dict[K, list[Tagged]] = {}
    for item in tagged:
        groups.setdefault(key(item), []).append(item)
    return groups


def _key(item: Tagged) -> tuple[str, str, str]:
    """Group key: the set, the tagger and the pool."""
    return (item.set_name, item.tagger, item.pool)


def _rtf(tagged: list[Tagged]) -> dict[str, float]:
    """Seconds of tagging per second of audio, per condition and for `all`."""
    totals: dict[str, list[float]] = {}
    for item in tagged:
        for condition in (item.clip.condition, "all"):
            spent, heard = totals.setdefault(condition, [0.0, 0.0])
            totals[condition] = [spent + item.elapsed, heard + item.duration]
    return {condition: spent / heard for condition, (spent, heard) in totals.items() if heard}


def _clip_line(
    record: SampleRecord, label: str, channels: list[WindowScores], item: Tagged
) -> dict[str, Any]:
    """Return one `clips.jsonl` line: the record, the tagger, its window scores per channel."""
    return {
        "set": item.set_name,
        "id": record.id,
        "condition": item.clip.condition,
        "source_id": item.clip.source_id,
        "channel": item.clip.channel,
        "added": item.clip.added,
        "tagger": label,
        "windows": channels,
        "duration": item.duration,
        "elapsed": item.elapsed,
    }


def _label(raw: dict[str, Any]) -> str:
    """Return the report label of tagger settings, as `TaggerConfig.label` would."""
    return str(raw.get("name") or raw.get("type", ""))


if __name__ == "__main__":
    main()
