"""Benchmark ASR models on built test sets: what each writes, how wrong, and how fast.

Usage: `python -m bench.asr --manifest M [--manifest M ...] --grid GRID --out DIR`

A model is any ASR config `build_asr` takes, so one model in two runtimes, or one runtime
with two settings, is two entries of the grid. Models are loaded one at a time and
closed before the next, so their weights never share memory, and only `transcribe` is
timed.

Each model runs every clip in each of the grid's `modes`, which differ only in where the
language comes from:

- `auto`: the model decides;
- `forced-lid`: the language an external LID model gave the clip, read from a LID bench
  run (`lid.clips`), so the LID model is not run again; where it abstained, the model
  decides, as a pipeline would;
- `hybrid`: `auto` first, run again forced to the LID language when the model's own
  `language_probability` is below `hybrid.threshold` or its language is not the LID's;
  both runs are paid for;
- `oracle`: the language the set says the clip is in: the most any LID could give.

A clip the mode has no language for (music in `oracle`), or whose language the model
does not know, is skipped in that mode and counted in `run.json`. A model that cannot be
told the language runs `auto` only.

Records with an `offset` are pieces of one recording, cut by the pipeline (a set's
`split3` condition): each piece is transcribed on its own, as the pipeline sends it, and
the pieces of a group are joined in `offset` order and scored once against the group's
reference. A group is one clip in every count, sampled whole, its length their sum.

The run writes `clips.jsonl` (every transcript, per channel, so it can be rescored
without running the models again), `summary.csv` (one row per set, model, mode,
condition, language and duration bucket, each also as `all`) and `run.json` (what was
run, the runtime and settings every model reported, the skips, and the machine).
"""

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bench.common import cell, read_records, repeated, run_info, write_csv
from bench.lid import bucket_of, combine
from paribus.components.asr import Asr, build_asr
from paribus.components.asr.scoring import AsrClip, ClipScore, score_clip, summarize
from paribus.components.lid.scoring import Judging, LidClip, Scoring
from paribus.components.lid.scoring import score_clip as judge_language
from paribus.engine.audio import load_audio
from paribus.engine.plugins import PLUGIN_MODULE, import_plugins
from paribus.engine.types import SampleRecord, Transcript

# Packages whose versions decide the results, recorded in run.json.
_PACKAGES = ("faster-whisper", "ctranslate2", "transformers", "torch", "numpy", "soxr", "av")
# Said in run.json, so nobody reads the numbers as more than they are.
_ASSUMPTION = (
    "References are the test sets' own transcripts of read speech (LibriSpeech, FLEURS), "
    "cleaner than calls, so error rates are a lower bound for real data. Speed is the "
    "speed of this machine only."
)
# What a summary row is keyed by, in order.
_ROW = ("set", "model", "mode", "condition", "language", "duration")

type Mode = Literal["auto", "forced-lid", "hybrid", "oracle"]


class LidSource(BaseModel):
    """Where `forced-lid` and `hybrid` get their language: a LID bench run.

    Attributes:
        clips: The `clips.jsonl` of a LID bench run on the same sets.
        lid: The label of the LID model in that run whose answers to use.
        pool: How its window scores are pooled, as the LID bench names it.
        allowed: The languages a caller expects (closed set); None is every language.
        threshold: Below this pooled probability the LID abstains and the model decides.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    clips: Path
    lid: str
    pool: Literal["mean", "log_mean"] = "log_mean"
    allowed: list[str] | None = Field(default=None, min_length=1)
    threshold: float = Field(default=0.5, ge=0, lt=1)

    @field_validator("clips")
    @classmethod
    def _home(cls, value: Path) -> Path:
        """Expand `~`, so a grid can name the default results folder."""
        return value.expanduser()


class SampleConfig(BaseModel):
    """Run a few clips of every stratum instead of every clip.

    A random sample of a whole set over-represents its biggest strata; a fixed number per
    stratum keeps every condition and language in the table. The same seed picks the
    same clips, so two grids run on the same sample.

    Attributes:
        per: What a stratum is keyed by.
        n: Clips per stratum (all of them where a stratum has fewer).
        seed: Which clips are picked.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    per: list[Literal["set", "condition", "language"]] = Field(
        default=["set", "condition", "language"], min_length=1
    )
    n: int = Field(ge=1)
    seed: int = 0


class HybridConfig(BaseModel):
    """When `hybrid` overrules the model: its own language probability below this."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    threshold: float = Field(default=0.5, gt=0, lt=1)


class Grid(BaseModel):
    """An ASR benchmark grid: models to compare and where their language comes from.

    Attributes:
        plugins: Modules imported first, so that models they register can be listed.
        modes: The language sources to compare, see the module docstring.
        lid: The LID run `forced-lid` and `hybrid` read; required by them.
        hybrid: When `hybrid` overrules the model.
        sample: A few clips per stratum instead of all; None runs every clip.
        models: Model settings as `build_asr` takes them; labels must be unique.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plugins: list[Annotated[str, Field(pattern=PLUGIN_MODULE)]] = Field(default_factory=list)
    modes: list[Mode] = Field(default=["auto", "oracle"], min_length=1)
    lid: LidSource | None = None
    hybrid: HybridConfig = HybridConfig()
    sample: SampleConfig | None = None
    models: list[dict[str, Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "Grid":
        """Unique labels, and a LID source for the modes that read one."""
        twice = repeated([_label(raw) for raw in self.models])
        if twice:
            raise ValueError(f"ASR labels must be unique, repeated: {', '.join(twice)}")
        if self.lid is None and {"forced-lid", "hybrid"} & set(self.modes):
            raise ValueError("modes forced-lid and hybrid need a `lid` source")
        return self


@dataclass(frozen=True)
class Clip:
    """One record of a set, with what every mode needs to know about it.

    Attributes:
        set_name: The test set, named after the manifest's folder.
        record: The record.
        lid_language: The external LID's language for it; None if it abstained or
            has no answer for this clip.
    """

    set_name: str
    record: SampleRecord
    lid_language: str | None


# What a model is scored on: one record, or the pieces of one group in `offset` order.
type Unit = tuple[Clip, ...]


@dataclass(frozen=True)
class Scored:
    """One clip as one model transcribed it in one mode.

    Attributes:
        clip: The clip; for a group, its first piece, which stands for the group's set,
            condition, language and reference.
        model: The model's label.
        mode: The language source.
        score: How it did.
        rerun: For `hybrid`, whether the LID overruled the model.
    """

    clip: Clip
    model: str
    mode: str
    score: ClipScore
    rerun: bool


@dataclass
class _Run:
    """What one benchmark run needs everywhere: the grid, the clips and the results.

    Attributes:
        grid: The validated grid.
        units: What is scored: every record of every set, pieces grouped, in order.
        scored: Every clip a model ran, by model and mode.
        skipped: Clips left out, by (model, mode, reason).
        failed: Clips the model raised an error on, each with the error.
        models: Per model, what it ran on and the settings it applied.
    """

    grid: Grid
    units: list[Unit]
    scored: list[Scored] = field(default_factory=list)
    skipped: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    failed: list[dict[str, str]] = field(default_factory=list)
    models: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_grid(path: Path) -> Grid:
    """Read a grid file, import its plugins, and validate it.

    A plugin is found on `sys.path` or next to the grid file.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    grid = Grid.model_validate(raw)
    import_plugins(grid.plugins, path.resolve().parent)
    return grid


def lid_languages(source: LidSource) -> dict[tuple[str, str, int | None], str | None]:
    """The LID's language for each (set, record id, channel) of a LID bench run.

    It is judged exactly as the LID bench judges it, so a language here is the answer
    that bench reported for this pool, set of languages and threshold; None where the
    LID abstained.

    Raises:
        ValueError: If the run has no clips by `source.lid`.
    """
    judging = Judging(pool=source.pool, allowed=source.allowed, scoring=Scoring(source.threshold))
    answers: dict[tuple[str, str, int | None], str | None] = {}
    with source.clips.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["lid"] != source.lid:
                continue
            clip = LidClip(
                condition=row["condition"],
                language=row["language"],
                language_spans=row["language_spans"],
                seconds=row["duration"],
                window_s=row["window_s"],
                windows=combine(row["windows"]),
            )
            result = judge_language(clip, judging)
            answers[(row["set"], row["id"], row["channel"])] = (
                result.top if result.answered else None
            )
    if not answers:
        raise ValueError(f"{source.clips} has no clips by LID {source.lid!r}")
    return answers


def read_clips(manifests: list[Path], grid: Grid) -> list[Unit]:
    """Every record of every set, pieces grouped, with the external LID's language.

    The language is per record, as the LID bench judged it, and only when the grid has a LID.
    """
    answers = lid_languages(grid.lid) if grid.lid else {}
    clips = []
    for manifest in manifests:
        set_name = manifest.parent.name
        for record in read_records(manifest):
            language = answers.get((set_name, record.id, record.channel))
            clips.append(Clip(set_name, record, language))
    found = units(clips)
    return sampled(found, grid.sample) if grid.sample else found


def units(clips: list[Clip]) -> list[Unit]:
    """Group the pieces of a recording (records with an `offset`) by set and `group_id`.

    A group sits where its first piece was, its pieces in `offset` order; every other
    record is a unit of its own. Channels of a file share a `group_id` too, but have no
    offset: they are separate tracks, not pieces, and stay apart.
    """
    found: list[list[Clip]] = []
    groups: dict[tuple[str, str], list[Clip]] = {}
    for clip in clips:
        record = clip.record
        if record.offset is None or record.group_id is None:
            found.append([clip])
            continue
        key = (clip.set_name, record.group_id)
        if key not in groups:
            groups[key] = []
            found.append(groups[key])
        groups[key].append(clip)
    return [tuple(sorted(unit, key=lambda c: c.record.offset or 0.0)) for unit in found]


def sampled(found: list[Unit], sample: SampleConfig) -> list[Unit]:
    """Up to `sample.n` units of every stratum, picked by the seed, in their set order.

    A group is picked whole, in the stratum of its first piece. Each stratum is shuffled
    with its own seed made of `sample.seed` and its key, so adding a set or a condition
    does not change which units the others get.
    """
    strata: dict[tuple[str, ...], list[Unit]] = {}
    for unit in found:
        strata.setdefault(_stratum(unit[0], sample.per), []).append(unit)
    picked: set[int] = set()
    for key, members in strata.items():
        chosen = random.Random(f"{sample.seed}:{key}").sample(members, min(sample.n, len(members)))
        picked.update(id(unit) for unit in chosen)
    return [unit for unit in found if id(unit) in picked]


def _stratum(clip: Clip, per: Sequence[str]) -> tuple[str, ...]:
    """A clip's stratum: its set, condition and language, as `per` asks."""
    values = {
        "set": clip.set_name,
        "condition": str(clip.record.meta.get("condition", "")),
        "language": clip.record.language or "none",
    }
    return tuple(values[name] for name in per)


@dataclass(frozen=True)
class _Piece:
    """One record as the model transcribed it in one mode.

    Attributes:
        clip: The record.
        transcripts: One per channel.
        wall_ms: The bench's time around `transcribe`, both runs for a hybrid rerun.
        rerun: For `hybrid`, whether the LID overruled the model.
        duration_s: The record's length.
    """

    clip: Clip
    transcripts: list[Transcript]
    wall_ms: float
    rerun: bool
    duration_s: float


def run_model(label: str, asr: Asr, run: _Run, out: Any) -> None:
    """Run one model on every unit in every mode, then record what it ran on.

    A unit is skipped in a mode, and counted once, if any of its pieces is. A unit the
    model raises an error on is not scored but recorded as failed, with the error, and
    the run goes on: a model that breaks on long audio is a result, not a crash.
    """
    for unit, mode in product(run.units, run.grid.modes):
        skip = next((r for r in (_skip_reason(asr, clip, mode) for clip in unit) if r), "")
        if skip:
            run.skipped[(label, mode, skip)] += 1
            continue
        try:
            pieces = [_run_piece(asr, clip, mode, run.grid) for clip in unit]
        except ModelError as error:
            failure = {"model": label, "mode": mode, "clip": _unit_id(unit)}
            run.failed.append(failure | {"error": str(error)[:500]})
            continue
        record = unit[0].record
        asr_clip = AsrClip(
            language=record.language,
            reference=record.reference,
            has_speech=any(_has_speech(clip.record) for clip in unit),
            transcript=_stitched(pieces),
            duration_s=sum(piece.duration_s for piece in pieces),
            wall_ms=sum(piece.wall_ms for piece in pieces),
            also_spoken=frozenset(
                span[2] for clip in unit for span in clip.record.language_spans or []
            ),
        )
        rerun = any(piece.rerun for piece in pieces)
        run.scored.append(Scored(unit[0], label, mode, score_clip(asr_clip), rerun))
        out.write(json.dumps(_clip_line(run.scored[-1], pieces)) + "\n")
        out.flush()  # so a long run's progress shows in the file as it goes
    run.models[label] = {"runtime": asr.runtime(), "settings": asr.settings()}


class ModelError(RuntimeError):
    """A model raised an error on a clip; the message names the error's type."""


def _unit_id(unit: Unit) -> str:
    """The id a unit is reported by: its group's, or its one record's."""
    record = unit[0].record
    return str(record.group_id) if len(unit) > 1 else record.id


def _run_piece(asr: Asr, clip: Clip, mode: str, grid: Grid) -> _Piece:
    """Load one record and transcribe it in `mode`.

    Raises:
        ModelError: If the model raises any error; a record that does not load is not
            the model's failure and is raised as it is.
    """
    audio = load_audio(clip.record)
    try:
        transcripts, wall_ms, rerun = _transcribe(asr, clip, mode, audio, grid)
    except Exception as error:
        raise ModelError(f"{type(error).__name__}: {error}") from error
    return _Piece(clip, transcripts, wall_ms, rerun, audio.duration)


def _has_speech(record: SampleRecord) -> bool:
    """Whether a record holds speech: its truth spans say so, or else its reference."""
    if record.speech_segments is not None:
        return bool(record.speech_segments)
    return bool(record.reference)


def summary_rows(run: _Run) -> list[dict[str, Any]]:
    """Return a row per set, model, mode, condition, language and duration bucket.

    Condition, language and bucket each also come as `all`, so a row can be read for one
    language over every condition, or for one condition over every language.
    """
    groups: dict[tuple[str, ...], list[Scored]] = {}
    for item in run.scored:
        record = item.clip.record
        condition = str(record.meta.get("condition", ""))
        language = record.language or "none"
        bucket = bucket_of(item.score.duration_s)
        for keys in product((condition, "all"), (language, "all"), (bucket, "all")):
            key = (item.clip.set_name, item.model, item.mode, *keys)
            groups.setdefault(key, []).append(item)
    rows = []
    for names, group in sorted(groups.items()):
        row = dict(zip(_ROW, names, strict=True)) | asdict(summarize([i.score for i in group]))
        rows.append(row | {"rerun_rate": sum(i.rerun for i in group) / len(group)})
    return rows


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print every condition's headline numbers over all languages and durations."""
    columns = (
        "error_rate",
        "deletion_rate",
        "insertion_rate",
        "hallucination_rate",
        "wrong_language_rate",
        "rtf",
    )
    head = f"{'set':<16}{'model':<22}{'mode':<12}{'condition':<18}"
    print(head + "".join(f"{c[:16]:>17}" for c in columns))
    for row in rows:
        if row["language"] != "all" or row["duration"] != "all":
            continue
        name = f"{row['set']:<16}{row['model']:<22}{row['mode']:<12}{row['condition']:<18}"
        print(name + "".join(f"{cell(row[c]):>17}" for c in columns))


def write_run(manifests: list[Path], run: _Run, path: Path) -> None:
    """Write what was run.

    That is the grid, manifests, models' runtime and settings, skips, failures and machine.
    """
    document = {
        "grid": run.grid.model_dump(mode="json"),
        "manifests": [str(manifest.resolve()) for manifest in manifests],
        "assumption": _ASSUMPTION,
        "scored": len(run.scored),
        "skipped": [
            {"model": model, "mode": mode, "reason": reason, "clips": count}
            for (model, mode, reason), count in sorted(run.skipped.items())
        ],
        "failed": run.failed,
        "models": run.models,
        **run_info(_PACKAGES),
    }
    path.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")


def iter_models(grid: Grid) -> Iterator[tuple[str, Asr]]:
    """Build each model in turn and close it after its run, so two never share memory."""
    for raw in grid.models:
        asr = build_asr(raw)
        try:
            yield _label(raw), asr
        finally:
            asr.close()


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
    run = _Run(grid, read_clips(args.manifest, grid))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.jsonl").open("w", encoding="utf-8") as out:
        for label, asr in iter_models(grid):
            run_model(label, asr, run, out)
    rows = summary_rows(run)
    write_csv(rows, args.out / "summary.csv")
    print_table(rows)
    write_run(args.manifest, run, args.out / "run.json")
    print(
        f"scored {len(run.scored)} clip runs, skipped {sum(run.skipped.values())}, "
        f"failed {len(run.failed)}; wrote {args.out}"
    )


def _skip_reason(asr: Asr, clip: Clip, mode: str) -> str:
    """Why `mode` cannot run `clip` on `asr`, or "" if it can."""
    if mode != "auto" and not asr.forces_language:
        return "model cannot be told the language"
    language = _forced_language(clip, mode)
    if mode == "oracle" and language is None:
        return "set gives no language"
    if mode == "forced-lid" and language is None:
        return "LID gave no language"  # the model decides: that is `auto`, not run twice
    if language is not None and language not in asr.languages:
        return "model does not know the language"
    return ""


def _forced_language(clip: Clip, mode: str) -> str | None:
    """The language a mode tells the model at first: none for auto and hybrid."""
    return {"oracle": clip.record.language, "forced-lid": clip.lid_language}.get(mode)


def _transcribe(
    asr: Asr, clip: Clip, mode: str, audio: Any, grid: Grid
) -> tuple[list[Transcript], float, bool]:
    """Transcribe in `mode`: the transcripts, the time paid in ms, and whether it reran."""
    started = time.perf_counter()
    transcripts = asr.transcribe(audio, _forced_language(clip, mode))
    wall_ms = (time.perf_counter() - started) * 1000
    if mode != "hybrid" or not _overrule(transcripts, clip, asr, grid.hybrid.threshold):
        return transcripts, wall_ms, False
    first = transcripts
    started = time.perf_counter()
    transcripts = asr.transcribe(audio, clip.lid_language)
    wall_ms += (time.perf_counter() - started) * 1000
    paid = [
        again.model_copy(update={"signals": _paid(before.signals, again.signals)})
        for before, again in zip(first, transcripts, strict=True)
    ]
    return paid, wall_ms, True


def _overrule(transcripts: list[Transcript], clip: Clip, asr: Asr, threshold: float) -> bool:
    """Whether the LID should overrule the model's own language on this clip."""
    lid = clip.lid_language
    if lid is None or lid not in asr.languages:
        return False
    for transcript in transcripts:
        probability = transcript.signals.get("language_probability")
        if transcript.language != lid or (probability is not None and probability < threshold):
            return True
    return False


def _paid(first: dict[str, float], second: dict[str, float]) -> dict[str, float]:
    """The second run's signals, its engine time including the first run's."""
    timing = {
        key: first[key] + second[key]
        for key in ("engine_ms", "state_ms")
        if key in first and key in second
    }
    return second | timing


def _joined(transcripts: list[Transcript]) -> Transcript:
    """One transcript for a record: a record holds one reference for all its channels.

    A one-channel record is its transcript; channels of a multi-channel record are joined
    in channel order, with engine times added, and the language of the first channel.
    """
    if len(transcripts) == 1:
        return transcripts[0]
    signals = {
        key: sum(t.signals[key] for t in transcripts)
        for key in ("engine_ms", "state_ms")
        if all(key in t.signals for t in transcripts)
    }
    text = " ".join(t.text for t in transcripts if t.text)
    return Transcript(text=text, signals=signals, language=transcripts[0].language)


def _stitched(pieces: list[_Piece]) -> Transcript:
    """One transcript for a unit: its record's, or a group's pieces joined in order.

    Each piece's channels are joined first (`_joined`); a group's texts then follow one
    another, its segments moved onto the group's timeline by each piece's `offset`, its
    engine times added, and the language of the first piece.
    """
    joined = [_joined(piece.transcripts) for piece in pieces]
    if len(joined) == 1:
        return joined[0]
    segments = []
    for piece, transcript in zip(pieces, joined, strict=True):
        offset = piece.clip.record.offset or 0.0
        for segment in transcript.segments or []:
            moved = {"start": segment.start + offset, "end": segment.end + offset}
            segments.append(segment.model_copy(update=moved))
    signals = {
        key: sum(t.signals[key] for t in joined)
        for key in ("engine_ms", "state_ms")
        if all(key in t.signals for t in joined)
    }
    return Transcript(
        text=" ".join(t.text for t in joined if t.text),
        segments=segments,
        signals=signals,
        language=joined[0].language,
    )


def _clip_line(item: Scored, pieces: list[_Piece]) -> dict[str, Any]:
    """Return one `clips.jsonl` line: the unit, the model and mode, every transcript.

    A group is written under its `group_id`, with each piece's id, offset, transcripts
    and rerun under `pieces`, so it can be rescored piece by piece without a model.
    """
    record = item.clip.record
    grouped = len(pieces) > 1 or record.offset is not None
    line: dict[str, Any] = {
        "set": item.clip.set_name,
        "id": record.group_id if grouped else record.id,
        "channel": record.channel,
        "condition": record.meta.get("condition", ""),
        "language": record.language,
        "lid_language": item.clip.lid_language,
        "model": item.model,
        "mode": item.mode,
        "rerun": item.rerun,
        "reference": record.reference,
        "duration": item.score.duration_s,
        "wall_ms": item.score.wall_ms,
    }
    if not grouped:
        return line | {"transcripts": [t.model_dump(mode="json") for t in pieces[0].transcripts]}
    return line | {
        "pieces": [
            {
                "id": piece.clip.record.id,
                "offset": piece.clip.record.offset,
                "lid_language": piece.clip.lid_language,
                "rerun": piece.rerun,
                "transcripts": [t.model_dump(mode="json") for t in piece.transcripts],
            }
            for piece in pieces
        ]
    }


def _label(raw: dict[str, Any]) -> str:
    """Return the report label of model settings, as `AsrConfig.label` would."""
    return str(raw.get("name") or raw.get("type", ""))


if __name__ == "__main__":
    main()
