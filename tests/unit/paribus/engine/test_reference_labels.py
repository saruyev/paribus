"""Tests for paribus.engine.reference_labels: gold merged into records from a later file."""

import json
import wave
from pathlib import Path
from typing import Any

import pytest

from paribus.engine.data import SourceError, build_source


def _audio(folder: Path, *names: str) -> None:
    """Create tiny one-track wav files, which sources open to count their tracks."""
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(bytes(320))


def _jsonl(path: Path, *rows: dict[str, Any] | str) -> Path:
    """Write rows as JSONL; a str row is written verbatim, for broken lines."""
    lines = [row if isinstance(row, str) else json.dumps(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def prod(tmp_path: Path) -> Path:
    """A manifest of three records that carry only the pipeline's output, no gold."""
    _audio(tmp_path, "a.wav", "b.wav", "c.wav")
    rows = [{"id": i, "audio": f"{i}.wav", "output": {"text": f"out {i}"}} for i in "abc"]
    return _jsonl(tmp_path / "m.jsonl", *rows)


def _source(manifest: Path, labels: Path | None, **extra: Any) -> Any:
    """A manifest source with `labels` set, as the YAML would write it."""
    raw: dict[str, Any] = {"type": "manifest", "path": manifest, "license": "private", **extra}
    if labels is not None:
        raw["labels"] = labels
    return build_source(raw)


def test_labelled_records_get_gold_and_the_rest_stay_without(prod: Path, tmp_path: Path) -> None:
    """A label sets the reference of its record; an unlabelled record stays unlabelled."""
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "a", "reference": "hello"})

    a, b, c = _source(prod, labels).records()

    assert a.reference == "hello"
    assert b.reference is None and c.reference is None


def test_the_pipeline_output_is_left_alone(prod: Path, tmp_path: Path) -> None:
    """Gold goes to `reference`; the pipeline's `output` is never touched or turned into gold."""
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "a", "reference": "hello"})

    a, *_ = _source(prod, labels).records()

    assert a.output is not None and a.output.text == "out a"
    assert a.reference != a.output.text


def test_timed_gold_fills_the_text(prod: Path, tmp_path: Path) -> None:
    """Segments alone are a label: the reference text is their text."""
    segments = [{"start": 0.0, "end": 1.0, "text": "good", "channel": 1}]
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "b", "reference_segments": segments})

    _, b, _ = _source(prod, labels).records()

    assert b.reference == "good"
    assert b.reference_segments is not None and b.reference_segments[0].channel == 1


def test_a_newer_labels_file_adds_records(prod: Path, tmp_path: Path) -> None:
    """Labelling goes on by appending lines, with no rebuild of the data."""
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "a", "reference": "one"})
    first = [r.reference for r in _source(prod, labels).records()]
    _jsonl(labels, {"id": "a", "reference": "one"}, {"id": "c", "reference": "three"})
    second = [r.reference for r in _source(prod, labels).records()]
    assert first == ["one", None, None]
    assert second == ["one", None, "three"]


def test_a_folder_source_takes_labels_too(tmp_path: Path) -> None:
    """Labels are a source setting, so every source type accepts them."""
    _audio(tmp_path / "wav", "x.wav")
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "x", "reference": "gold"})

    source = build_source(
        {"type": "folder", "root": tmp_path / "wav", "license": "private", "labels": labels}
    )

    (record,) = source.records()
    assert record.reference == "gold"
    assert source.name == "wav" and source.license == "private"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"id": "zzz", "reference": "x"}], "unknown record 'zzz'"),
        ([{"id": "a", "reference": "x"}, {"id": "a", "reference": "y"}], "labelled twice"),
        ([{"id": "a"}], "needs reference or reference_segments"),
        ([{"id": "a", "reference": "x", "output": {"text": "y"}}], "output"),
        (["not json"], "not valid JSON"),
    ],
    ids=["unknown-id", "repeated-id", "empty-label", "pipeline-output", "broken-line"],
)
def test_label_mistakes_are_reported(
    prod: Path, tmp_path: Path, rows: list[dict[str, Any] | str], message: str
) -> None:
    """A label that is wrong stops the read with the problem named, never skipped silently."""
    labels = _jsonl(tmp_path / "labels.jsonl", *rows)
    with pytest.raises(SourceError, match=message):
        list(_source(prod, labels).records())


def test_an_existing_reference_is_not_overwritten(tmp_path: Path) -> None:
    """A record that already has gold is not silently re-labelled."""
    _audio(tmp_path, "a.wav")
    manifest = _jsonl(tmp_path / "m.jsonl", {"id": "a", "audio": "a.wav", "reference": "old"})
    labels = _jsonl(tmp_path / "labels.jsonl", {"id": "a", "reference": "new"})
    with pytest.raises(SourceError, match="already has a reference"):
        list(_source(manifest, labels).records())


def test_without_labels_the_source_is_not_wrapped(prod: Path) -> None:
    """No `labels` setting means the plain source, exactly as before."""
    assert type(_source(prod, None)).__name__ == "ManifestSource"
