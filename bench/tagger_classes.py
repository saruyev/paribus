"""Which AudioSet classes a tagger hears when a test set adds a background: per-class misses.

Usage: `python -m bench.tagger_classes --manifest M [--manifest M ...] --grid GRID --out DIR`

`bench.tagger` says how often a group (`noise`) is found; this says why it is missed.
It takes the same grid and sets, keeps only the baseline and the clips whose background
belongs to `--target` (default `noise`), and gives every tagger one extra group per
model class (`class:<label>` -> [label]). A group's score is its most likely class, so a
one-class group is that class's probability, and no tagger needs to change.

Each corrupted clip is judged as `bench.tagger` judges it (found or not, by the same
margin and threshold), and every class gets a signal on it: its rise over the same
phrase without the background, or its score itself on a background-only clip. The run
writes `classes.csv` (per tagger and class: which group the class is in, its mean
signal, and how often it is among the clip's strongest signals on missed and on found
clips), `backgrounds.csv` (per tagger and background file: how often it was found and
which classes it raised most) and `run.json`.

A class that rises on missed clips but sits in no group, or in the wrong one, is a
mapping problem; a background file that is missed at every SNR and raises nothing is a
problem of the test set, not of the tagger.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bench.common import read_records, run_info, write_csv
from bench.tagger import Grid, combine, load_grid
from paribus.components.tagger import Tagger, build_tagger, default_groups, pool
from paribus.components.tagger.scoring import (
    ClipResult,
    Scoring,
    TaggedClip,
    added_tag,
    score_clips,
)
from paribus.engine.audio import load_audio
from paribus.engine.types import SampleRecord

# Prefix of the one-class groups added to every tagger.
CLASS_PREFIX = "class:"
# Packages whose versions decide the results, recorded in run.json.
_PACKAGES = ("transformers", "torch", "numpy", "soxr", "av")


@dataclass(frozen=True)
class Judged:
    """One corrupted clip as one tagger saw it, with its baseline and verdict.

    Attributes:
        tagger: The tagger's label.
        background_id: The background mixed in, `<source>/<record>`.
        clip: The clip's scores, every one-class group included.
        base: The same phrase without the background; None for a background-only clip.
        result: Found or not, judged as `bench.tagger` judges it.
    """

    tagger: str
    background_id: str
    clip: TaggedClip
    base: TaggedClip | None
    result: ClipResult


@dataclass(frozen=True)
class ClassRow:
    """How one class behaved on one tagger's corrupted clips.

    Attributes:
        tagger: The tagger's label.
        label: The model class.
        group: The group the class is in (`noise`, `music`, ...), or None if in none.
        clips: Corrupted clips judged.
        mean_signal: Mean rise over the baseline (or score, background-only) of the class.
        top_in_missed: Share of missed clips where the class is among the `top` strongest.
        top_in_found: The same over found clips.
    """

    tagger: str
    label: str
    group: str | None
    clips: int
    mean_signal: float
    top_in_missed: float | None
    top_in_found: float | None


@dataclass(frozen=True)
class BackgroundRow:
    """How one background file fared with one tagger, over every clip it was mixed into.

    Attributes:
        tagger: The tagger's label.
        background_id: The background, `<source>/<record>`.
        conditions: The conditions it appeared in, sorted and joined by `;`.
        clips: Corrupted clips it was in.
        found_rate: Share of them where the target group was found.
        top_classes: Its strongest classes by mean signal, as `label=signal;...`.
    """

    tagger: str
    background_id: str
    conditions: str
    clips: int
    found_rate: float
    top_classes: str


@dataclass
class _Run:
    """What one run needs everywhere: the grid, the target, the taggers, the clips.

    Attributes:
        grid: The validated grid.
        target: The truth group whose misses are explained.
        taggers: Taggers built with one-class groups, by label.
        clips: Every clip run, by tagger label, with its background id (None: baseline).
        not_run: Records left out: neither baseline nor with a `target` background.
    """

    grid: Grid
    target: str
    taggers: dict[str, Tagger]
    clips: dict[str, list[tuple[TaggedClip, str | None]]] = field(default_factory=dict)
    not_run: int = 0

    @property
    def scoring(self) -> Scoring:
        """The grid's scoring settings as `tagger.scoring` takes them."""
        return Scoring(**self.grid.scoring.model_dump())


def per_class_groups(
    labels: Sequence[str], groups: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    """Return `groups` plus one group per model class, named `class:<label>`.

    A group scores its most likely class, so a group of one class is that class's
    probability: the tagger reports every class through the same `window_scores`.
    """
    one_class = {f"{CLASS_PREFIX}{label}": [label] for label in labels}
    return {name: list(classes) for name, classes in groups.items()} | one_class


def class_group(label: str, groups: Mapping[str, Sequence[str]]) -> str | None:
    """Return the first group that holds `label`, or None if the class is in no group."""
    return next((name for name, classes in groups.items() if label in classes), None)


def build_with_classes(raw: Mapping[str, Any]) -> Tagger:
    """Build a tagger from grid settings, with a one-class group for each of its classes.

    The class names come from the tagger itself, so it is built twice: once to read
    `labels`, once with the extra groups. A model loads twice; this is a diagnostic.
    """
    labels = build_tagger(raw).labels
    groups = raw.get("groups") or default_groups()
    return build_tagger({**raw, "groups": per_class_groups(labels, groups)})


def keep(record: SampleRecord, run: _Run) -> str | None:
    """Return why a record is run (`baseline` or `target`), or None to leave it out."""
    if record.meta.get("condition") == run.grid.scoring.baseline:
        return "baseline"
    background = record.meta.get("background_id")
    if background is None:
        return None
    return "target" if added_tag(str(background), run.grid.truth) == run.target else None


def tag_record(record: SampleRecord, run: _Run) -> None:
    """Decode one record once and keep every tagger's scores, pooled by the grid's first pool.

    Channels combine as in `bench.tagger`: a record that names a channel is scored on it
    alone, any other takes each group's highest score over its channels.
    """
    audio = load_audio(record)
    background = record.meta.get("background_id")
    source_id = record.meta.get("source_id")
    for label, tagger in run.taggers.items():
        channels = tagger.window_scores(audio)
        clip = TaggedClip(
            condition=str(record.meta.get("condition", "")),
            source_id=str(source_id) if source_id is not None else None,
            channel=record.channel,
            added=added_tag(str(background), run.grid.truth) if background else None,
            tags=combine([pool(scores, run.grid.pools[0]) for scores in channels]),
        )
        run.clips.setdefault(label, []).append((clip, str(background) if background else None))


def judge_all(run: _Run) -> tuple[list[Judged], int]:
    """Pair every corrupted clip with its baseline and judge it; return them and the unpaired.

    Pairing and the verdict are `tagger.scoring`'s: same `source_id` and channel, same
    margin and threshold. A clip whose baseline is missing is counted, not guessed at.
    """
    groups, scoring = list(run.grid.truth), run.scoring
    judged, unpaired = [], 0
    for label, clips in run.clips.items():
        bases = {(c.source_id, c.channel): c for c, bg in clips if bg is None and c.source_id}
        for clip, background in clips:
            if background is None:
                continue
            base = bases.get((clip.source_id, clip.channel)) if clip.source_id else None
            if clip.source_id and base is None:
                unpaired += 1
                continue
            results, _ = score_clips([clip] + ([base] if base else []), groups, scoring)
            judged.append(Judged(label, background, clip, base, results[0]))
    return judged, unpaired


def class_signals(item: Judged) -> dict[str, float]:
    """Return each class's signal on a clip: its rise over the baseline, or its score alone."""
    signals = {}
    for group, score in item.clip.tags.items():
        if group.startswith(CLASS_PREFIX):
            before = item.base.tags[group] if item.base else 0.0
            signals[group.removeprefix(CLASS_PREFIX)] = score - before
    return signals


def strongest(signals: Mapping[str, float], top: int) -> list[str]:
    """Return the `top` classes with the largest signal, strongest first."""
    return sorted(signals, key=lambda label: signals[label], reverse=True)[:top]


def class_rows(
    judged: Sequence[Judged], groups: Mapping[str, Sequence[str]], top: int
) -> list[ClassRow]:
    """Return a row per tagger and class that was among a clip's `top` strongest at least once.

    Rows come per tagger, the classes most often strong on missed clips first: those are
    what the tagger heard where the target group stayed quiet.
    """
    rows = []
    for tagger in sorted({item.tagger for item in judged}):
        mine = [item for item in judged if item.tagger == tagger]
        signals = [class_signals(item) for item in mine]
        tops = [set(strongest(s, top)) for s in signals]
        missed = [t for t, item in zip(tops, mine, strict=True) if not item.result.found]
        found = [t for t, item in zip(tops, mine, strict=True) if item.result.found]
        for label in sorted(set().union(*tops)):
            rows.append(
                ClassRow(
                    tagger=tagger,
                    label=label,
                    group=class_group(label, groups),
                    clips=len(mine),
                    mean_signal=sum(s[label] for s in signals) / len(signals),
                    top_in_missed=_share(label, missed),
                    top_in_found=_share(label, found),
                )
            )
    return sorted(rows, key=lambda r: (r.tagger, -(r.top_in_missed or 0.0), -r.mean_signal))


def background_rows(judged: Sequence[Judged], top: int) -> list[BackgroundRow]:
    """Return a row per tagger and background file, the most often missed first."""
    by_key: dict[tuple[str, str], list[Judged]] = {}
    for item in judged:
        by_key.setdefault((item.tagger, item.background_id), []).append(item)
    rows = []
    for (tagger, background), items in by_key.items():
        signals = [class_signals(item) for item in items]
        mean = {label: sum(s[label] for s in signals) / len(signals) for label in signals[0]}
        rows.append(
            BackgroundRow(
                tagger=tagger,
                background_id=background,
                conditions=";".join(sorted({item.clip.condition for item in items})),
                clips=len(items),
                found_rate=sum(item.result.found for item in items) / len(items),
                top_classes=";".join(f"{c}={mean[c]:.2f}" for c in strongest(mean, top)),
            )
        )
    return sorted(rows, key=lambda r: (r.tagger, r.found_rate, r.background_id))


def write_run(run: _Run, manifests: list[Path], counts: Mapping[str, int], path: Path) -> None:
    """Write what was run: grid, target, manifests, counts, code and machine."""
    document = {
        "grid": run.grid.model_dump(),
        "target": run.target,
        "pool": run.grid.pools[0],
        "manifests": [str(manifest.resolve()) for manifest in manifests],
        **counts,
        **run_info(_PACKAGES),
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Command line: explain one target group's misses on one or more test sets."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--grid", type=Path, required=True, help="a bench.tagger grid")
    parser.add_argument("--out", type=Path, required=True, help="folder for the results")
    parser.add_argument("--target", default="noise", help="truth group to explain")
    parser.add_argument("--top", type=int, default=3, help="strongest classes per clip")
    args = parser.parse_args()
    grid = load_grid(args.grid)
    if args.target not in grid.truth:
        parser.error(f"--target {args.target!r} is not a truth group: {sorted(grid.truth)}")
    taggers = {_label(raw): build_with_classes(raw) for raw in grid.taggers}
    run = _Run(grid, args.target, taggers)
    for manifest in args.manifest:
        for record in read_records(manifest):
            if keep(record, run):
                tag_record(record, run)
            else:
                run.not_run += 1
    judged, unpaired = judge_all(run)
    groups = grid.taggers[0].get("groups") or default_groups()
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(
        [asdict(row) for row in class_rows(judged, groups, args.top)], args.out / "classes.csv"
    )
    write_csv(
        [asdict(row) for row in background_rows(judged, args.top)], args.out / "backgrounds.csv"
    )
    counts = {"judged": len(judged), "unpaired": unpaired, "not_run": run.not_run}
    write_run(run, args.manifest, counts, args.out / "run.json")
    print(
        f"judged {len(judged)} clip runs, {unpaired} unpaired, "
        f"{run.not_run} not needed; wrote {args.out}"
    )


def _share(label: str, tops: Sequence[set[str]]) -> float | None:
    """Return the share of clips whose strongest classes include `label`; None if no clips."""
    return sum(label in t for t in tops) / len(tops) if tops else None


def _label(raw: Mapping[str, Any]) -> str:
    """Return the report label of tagger settings, as `TaggerConfig.label` would."""
    return str(raw.get("name") or raw.get("type", ""))


if __name__ == "__main__":
    main()
