"""Benchmark VADs on built test sets: frame scores per set, condition and VAD config.

Usage: `python -m bench.vad --manifest M [--manifest M ...] --grid GRID --out DIR`

Every clip is decoded once, at its own rate and with all its channels, and every VAD of
the grid gets that same audio, the way a pipeline would hand it over. A VAD whose model
needs another rate resamples its own copy, so that cost is in its timing; loading the
model is not. A record that names a `channel` gets that channel only and is scored
against its own truth; any other record is scored as "speech on any channel" against the
file's one truth. The run writes three files:
`clips.jsonl` (one line per clip and VAD, with the predicted spans, so scores can be
recomputed with other settings without running the models again), `summary.csv` (one
row per set, condition and VAD, plus `all` per set and VAD) and `run.json` (what was
run, where and with which package versions).
"""

import argparse
import csv
import importlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from paribus.engine.audio import load_audio
from paribus.engine.data import build_source
from paribus.engine.features.vad import Span, Vad, VadConfig, build_vad, union
from paribus.engine.features.vad_eval import (
    ClipScore,
    Scoring,
    Truth,
    TruthKind,
    score_clip,
    summarize,
)
from paribus.engine.types import SampleRecord

# A dotted Python module name, as `plugins` lists them.
_MODULE = r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"
# Packages whose versions decide the results, recorded in run.json.
_PACKAGES = ("silero-vad", "onnxruntime", "webrtcvad-wheels", "torch", "numpy", "soxr", "av")


class ScoringConfig(BaseModel):
    """The `scoring` block of a grid; see `Scoring` for what each value means."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_ms: float = Field(default=10.0, gt=0)
    collar_ms: float = Field(default=50.0, ge=0)
    min_gap_ms: float = Field(default=250.0, ge=0)


class Grid(BaseModel):
    """A benchmark grid: VAD configs to compare and how to score them.

    Attributes:
        plugins: Modules imported first, so that VADs they register can be listed.
        scoring: Frame length, collar and gap merging for every clip.
        vads: VAD settings as `build_vad` takes them; their labels must be unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plugins: list[Annotated[str, Field(pattern=_MODULE)]] = Field(default_factory=list)
    scoring: ScoringConfig = ScoringConfig()
    vads: list[dict[str, Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_labels(self) -> "Grid":
        """Reject two VADs with one label: their results would land in one row."""
        labels = [_label(raw) for raw in self.vads]
        repeated = sorted({label for label in labels if labels.count(label) > 1})
        if repeated:
            raise ValueError(f"VAD labels must be unique, repeated: {', '.join(repeated)}")
        return self


@dataclass(frozen=True)
class Clip:
    """One test-set record, ready to score: where it is from and what it truly holds.

    Attributes:
        set_name: The test set, named after the manifest's folder.
        record_id: The record's id in the manifest.
        condition: The recipe condition that made it (`meta.condition`).
        truth: Its ground-truth speech.
    """

    set_name: str
    record_id: str
    condition: str
    truth: Truth


@dataclass
class _Run:
    """What one benchmark run needs everywhere: the VADs, the scoring and the results.

    Attributes:
        vads: Built VADs by label, in grid order.
        scoring: How every clip is scored.
        scores: Every (clip, label, score), collected for the summary.
        skipped: Records left out because they carry no ground truth.
    """

    vads: dict[str, Vad]
    scoring: Scoring
    scores: list[tuple[Clip, str, ClipScore]] = field(default_factory=list)
    skipped: int = 0


def load_grid(path: Path) -> Grid:
    """Read a grid file, import its plugins, and validate it.

    Plugins are imported before validation, so their VAD types exist when the VAD
    settings are built. A plugin is found on `sys.path` or next to the grid file.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    grid = Grid.model_validate(raw)
    _import_plugins(grid.plugins, path.resolve().parent)
    return grid


def iter_records(manifest: Path, run: _Run) -> Iterator[SampleRecord]:
    """Yield the scorable records of one test set; those without truth are counted."""
    source = build_source({"type": "manifest", "path": manifest, "license": "see sources.json"})
    for record in source.records():
        if record.speech_segments is None:
            run.skipped += 1
            continue
        yield record


def run_clip(set_name: str, record: SampleRecord, run: _Run, out: Any) -> None:
    """Decode one record once, run every VAD on it, and write a `clips.jsonl` line per VAD."""
    audio = load_audio(record)
    clip = _clip(set_name, record, audio.duration)
    for label, vad in run.vads.items():
        started = time.perf_counter()
        channels = vad.speech(audio)
        elapsed = time.perf_counter() - started
        score = score_clip(clip.truth, union(channels), elapsed, run.scoring)
        run.scores.append((clip, label, score))
        out.write(json.dumps(_clip_line(clip, label, channels, score)) + "\n")


def summary_rows(run: _Run) -> list[dict[str, Any]]:
    """Return one row per set, condition and VAD, plus an `all` row per set and VAD."""
    groups: dict[tuple[str, str, str], list[ClipScore]] = {}
    for clip, label, score in run.scores:
        for condition in (clip.condition, "all"):
            groups.setdefault((clip.set_name, condition, label), []).append(score)
    return [
        {"set": set_name, "condition": condition, "vad": label} | asdict(summarize(scores))
        for (set_name, condition, label), scores in sorted(groups.items())
    ]


def write_summary(rows: list[dict[str, Any]], path: Path) -> None:
    """Write the summary rows as CSV; a value missing for lack of data is an empty cell."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["set"])
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print the headline numbers of every row, `-` where there is no basis for one."""
    columns = ("f1", "recall_bounds", "false_alarm_rate", "false_trigger_rate", "rtf")
    print(f"{'set':<16}{'condition':<22}{'vad':<14}" + "".join(f"{c:>19}" for c in columns))
    for row in rows:
        cells = "".join(f"{_cell(row[c]):>19}" for c in columns)
        print(f"{row['set']:<16}{row['condition']:<22}{row['vad']:<14}{cells}")


def write_run(grid: Grid, manifests: list[Path], run: _Run, path: Path) -> None:
    """Write what was run: grid, manifests, counts, code version, packages and machine."""
    document = {
        "grid": grid.model_dump(),
        "manifests": [str(manifest.resolve()) for manifest in manifests],
        "scored": len(run.scores),
        "skipped_without_truth": run.skipped,
        "git_sha": _git_sha(),
        "packages": {name: _version(name) for name in _PACKAGES},
        "python": platform.python_version(),
        "machine": f"{platform.system()} {platform.machine()} {platform.processor()}".strip(),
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
    run = _Run(
        {_label(raw): build_vad(raw) for raw in grid.vads}, Scoring(**grid.scoring.model_dump())
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.jsonl").open("w", encoding="utf-8") as out:
        for manifest in args.manifest:
            for record in iter_records(manifest, run):
                run_clip(manifest.parent.name, record, run, out)
    rows = summary_rows(run)
    write_summary(rows, args.out / "summary.csv")
    print_table(rows)
    write_run(grid, args.manifest, run, args.out / "run.json")
    print(f"scored {len(run.scores)} clip runs, skipped {run.skipped} records; wrote {args.out}")


def _clip(set_name: str, record: SampleRecord, duration: float) -> Clip:
    """Build a `Clip` from a test-set record; the truth kind is `meta.speech_truth`."""
    bounds = record.meta.get("speech_truth") == "utterance_bounds"
    kind: TruthKind = "utterance_bounds" if bounds else "alignment"
    truth = Truth(spans=record.speech_segments or [], kind=kind, duration=duration)
    return Clip(set_name, record.id, str(record.meta.get("condition", "")), truth)


def _clip_line(
    clip: Clip, label: str, channels: list[list[Span]], score: ClipScore
) -> dict[str, Any]:
    """Return one `clips.jsonl` line: the clip, the VAD, its spans per channel, its score."""
    return {
        "set": clip.set_name,
        "id": clip.record_id,
        "condition": clip.condition,
        "vad": label,
        "speech": channels,
        **asdict(score),
    }


def _label(raw: dict[str, Any]) -> str:
    """Return the report label of VAD settings, as `VadConfig.label` would."""
    return VadConfig(type=str(raw.get("type", "")), name=raw.get("name")).label


def _cell(value: float | None) -> str:
    """Format one number of the console table."""
    return "-" if value is None else f"{value:.4f}"


def _import_plugins(names: list[str], folder: Path) -> None:
    """Import each module, looking in `folder` too, so their `register_vad` calls run.

    Raises:
        ImportError: If a module is not found; an import failing inside it is raised as it is.
    """
    sys.path.insert(0, str(folder))
    try:
        for name in names:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as error:
                missing = error.name or ""
                if name != missing and not name.startswith(missing + "."):
                    raise
                raise ImportError(
                    f"grid plugin {name!r} not found on sys.path or in {folder}"
                ) from error
    finally:
        sys.path.remove(str(folder))


def _git_sha() -> str | None:
    """Return the commit the code runs from, or None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _version(package: str) -> str | None:
    """Return an installed package's version, or None if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


if __name__ == "__main__":
    main()
