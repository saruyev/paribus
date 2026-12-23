"""Take real records into a set as they are: no operations, no corruption, no new audio.

An observed set is how a user's own pipeline data enters paribus: recordings with the
transcripts the pipeline wrote, symptom flags and metadata. Every record a source reads
reaches the manifest unchanged (`output`, `reference`, `meta`, `group_id`, `track`,
`channel`, ...), so a pipeline's output is never mistaken for gold and nothing is lost on
the way, which the corrupting builder (`testsets.build`) does not promise.

The set is a folder with `manifest.jsonl` (read it with a `manifest` source) and
`sources.json` (every input with its config and license). The audio stays where it is
(`audio: link`, absolute paths) or is copied byte for byte (`audio: copy`).
"""

import json
import shutil
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from paribus.engine.data import build_source
from paribus.engine.types import SampleRecord
from testsets.recipe import ObservedRecipe


def observed_records(recipe: ObservedRecipe) -> Iterator[SampleRecord]:
    """Read the recipe's sources in order and yield their records as they come.

    Raises:
        ValueError: If two records, in one source or in two, share an id: a manifest
            with repeated ids cannot say which record a later label or output is for.
    """
    seen: set[str] = set()
    for item in recipe.records:
        records = build_source(item.source).records()
        for record in islice(records, item.limit):
            if record.id in seen:
                raise ValueError(f"record id {record.id!r} appears twice in the observed set")
            seen.add(record.id)
            yield record


def write_observed(recipe: ObservedRecipe, out_dir: Path, force: bool = False) -> Path:
    """Write the observed set under `out_dir` and return its manifest path.

    The set is written to a temporary folder and moved into place at the end, so an
    interrupted run never leaves a half-written set behind.

    Raises:
        FileExistsError: If the set already exists and `force` is not set.
        ValueError: If two records share an id.
    """
    target = out_dir / recipe.name
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pass --force to rebuild it")
    partial = out_dir / f".{recipe.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    records = _place_audio(list(observed_records(recipe)), partial, recipe.audio)
    _write_manifest(partial / "manifest.jsonl", records)
    _write_sources(partial / "sources.json", recipe, len(records))
    shutil.rmtree(target, ignore_errors=True)
    partial.rename(target)
    return target / "manifest.jsonl"


def _place_audio(records: list[SampleRecord], root: Path, mode: str) -> list[SampleRecord]:
    """Point each record at its audio: where it is (`link`) or a byte-identical copy.

    Records that share a file (the tracks or channels of one recording) share one copy.
    A link is the absolute path; a copy is `audio/<number><suffix>` beside the manifest,
    numbered in the order the files first appear, so a name never depends on an id.
    """
    copies: dict[Path, Path] = {}
    placed: list[SampleRecord] = []
    for record in records:
        source = record.audio.resolve()
        if mode == "link":
            placed.append(record.model_copy(update={"audio": source}))
            continue
        if source not in copies:
            relative = Path("audio") / f"{len(copies):06d}{source.suffix.lower()}"
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, root / relative)
            copies[source] = relative
        placed.append(record.model_copy(update={"audio": copies[source]}))
    return placed


def _write_manifest(path: Path, records: list[SampleRecord]) -> None:
    """Write records as JSONL, one per line, with every field the record has."""
    with path.open("w", encoding="utf-8") as out:
        for record in records:
            row = record.model_dump(mode="json", exclude_none=True)
            row["audio"] = record.audio.as_posix()
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_sources(path: Path, recipe: ObservedRecipe, count: int) -> None:
    """Write every input with its full config (including license) and the record count."""
    inputs: list[dict[str, Any]] = [
        {"role": "records", "source": item.source, "limit": item.limit} for item in recipe.records
    ]
    document = {
        "recipe": recipe.name,
        "design": recipe.design,
        "audio": recipe.audio,
        "inputs": inputs,
        "records": count,
    }
    path.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")
