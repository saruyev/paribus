"""Tests for testsets.observed: real records reach the set exactly as the source read them."""

import json
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from paribus.engine.data import ManifestConfig, ManifestSource
from testsets.build import main
from testsets.observed import write_observed
from testsets.recipe import ObservedRecipe, load_observed

_LICENSE = "private"


def _write_wav(path: Path, frames: int = 1600) -> None:
    """Write a tiny mono wav; its content only has to differ from file to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes((path.stem.encode() * frames)[: frames * 2])


def _recipe(*records: dict[str, Any], audio: str = "link") -> ObservedRecipe:
    """An observed recipe over the given `records` entries."""
    return ObservedRecipe.model_validate(
        {"name": "prod", "design": "observed", "audio": audio, "records": list(records)}
    )


def _manifest_input(path: Path, **extra: Any) -> dict[str, Any]:
    """A `records` entry that reads a manifest."""
    return {"source": {"type": "manifest", "path": str(path), "license": _LICENSE}, **extra}


@pytest.fixture
def prod(tmp_path: Path) -> Path:
    """A manifest of two records: one with a full pipeline output, a flag and metadata."""
    _write_wav(tmp_path / "in" / "a.wav")
    _write_wav(tmp_path / "in" / "b.wav")
    rows = [
        {
            "id": "a",
            "audio": "a.wav",
            "group_id": "call-1",
            "offset": 2.5,
            "output": {
                "text": "hello world",
                "language": "en",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 1.0,
                        "text": "hello world",
                        "channel": 1,
                        "signals": {"avg_logprob": -1.4},
                    }
                ],
            },
            "meta": {"customer": "A", "flag.hallucination": True},
        },
        {"id": "b", "audio": "b.wav"},
    ]
    manifest = tmp_path / "in" / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return manifest


def _read(manifest: Path) -> list[Any]:
    """Read a written manifest back with the ordinary manifest source."""
    config = ManifestConfig(path=manifest, license=_LICENSE)
    return list(ManifestSource(config).records())


def test_records_pass_through_unchanged(prod: Path, tmp_path: Path) -> None:
    """Output, flag, metadata, group and offset arrive as read; nothing becomes gold."""
    manifest = write_observed(_recipe(_manifest_input(prod)), tmp_path / "out")
    original = list(ManifestSource(ManifestConfig(path=prod, license=_LICENSE)).records())
    written = _read(manifest)
    assert [r.model_dump() for r in written] == [r.model_dump() for r in original]
    assert written[0].reference is None
    assert written[0].output is not None and written[0].output.text == "hello world"
    assert written[0].meta["flag.hallucination"] is True


def test_link_keeps_audio_in_place(prod: Path, tmp_path: Path) -> None:
    """Link writes the absolute path of the recording and copies nothing."""
    manifest = write_observed(_recipe(_manifest_input(prod)), tmp_path / "out")
    assert _read(manifest)[0].audio == (prod.parent / "a.wav").resolve()
    assert not (manifest.parent / "audio").exists()


def test_copy_is_byte_identical_and_shared_by_records_of_one_file(
    prod: Path, tmp_path: Path
) -> None:
    """Copy keeps the bytes; two records on one file share one copy."""
    rows = [json.loads(line) for line in prod.read_text(encoding="utf-8").splitlines()]
    rows[1]["audio"] = "a.wav"  # b is now another record on a's file
    prod.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    manifest = write_observed(_recipe(_manifest_input(prod), audio="copy"), tmp_path / "out")
    copies = sorted((manifest.parent / "audio").iterdir())
    assert [c.name for c in copies] == ["000000.wav"]
    assert copies[0].read_bytes() == (prod.parent / "a.wav").read_bytes()
    assert {r.audio.name for r in _read(manifest)} == {"000000.wav"}


def test_folder_transcripts_stay_outputs(tmp_path: Path) -> None:
    """A folder read with `transcripts: output` gives pipeline text, never a reference."""
    _write_wav(tmp_path / "wav" / "x.wav")
    (tmp_path / "wav" / "x.txt").write_text("pipeline text", encoding="utf-8")
    source = {
        "type": "folder",
        "root": str(tmp_path / "wav"),
        "license": _LICENSE,
        "transcripts": "output",
    }
    manifest = write_observed(_recipe({"source": source}), tmp_path / "out")
    (record,) = _read(manifest)
    assert record.output is not None and record.output.text == "pipeline text"
    assert record.reference is None


def test_limit_keeps_the_first_records(prod: Path, tmp_path: Path) -> None:
    """`limit` takes the first records in the source's order."""
    manifest = write_observed(_recipe(_manifest_input(prod, limit=1)), tmp_path / "out")
    assert [r.id for r in _read(manifest)] == ["a"]


def test_a_repeated_id_is_an_error(prod: Path, tmp_path: Path) -> None:
    """The same source twice repeats every id, and the set refuses it."""
    recipe = _recipe(_manifest_input(prod), _manifest_input(prod))
    with pytest.raises(ValueError, match="appears twice"):
        write_observed(recipe, tmp_path / "out")


def test_an_existing_set_needs_force(prod: Path, tmp_path: Path) -> None:
    """A set is never overwritten silently, and `force` rebuilds it."""
    recipe = _recipe(_manifest_input(prod))
    write_observed(recipe, tmp_path / "out")
    with pytest.raises(FileExistsError):
        write_observed(recipe, tmp_path / "out")
    write_observed(recipe, tmp_path / "out", force=True)


def test_sources_json_records_the_input_and_license(prod: Path, tmp_path: Path) -> None:
    """`sources.json` names every input with its license and the record count."""
    manifest = write_observed(_recipe(_manifest_input(prod)), tmp_path / "out")
    sources = json.loads((manifest.parent / "sources.json").read_text(encoding="utf-8"))
    assert sources["design"] == "observed"
    assert sources["records"] == 2
    assert sources["inputs"][0]["source"]["license"] == _LICENSE


def test_the_command_line_builds_an_observed_recipe(
    prod: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`python -m testsets.build` picks the observed path from `design: observed`."""
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        f"name: prod\ndesign: observed\nrecords:\n"
        f"  - source: {{type: manifest, path: {prod}, license: private}}\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["build", str(recipe), "--out", str(out)])
    main()
    assert (out / "prod" / "manifest.jsonl").is_file()


@pytest.mark.parametrize("name", ["earnings22-full", "ami-sdm"])
def test_the_shipped_real_data_recipes_load_and_pin_a_revision(name: str) -> None:
    """The recipes for real recordings are valid, read one Hub source and pin a commit sha."""
    recipe = load_observed(Path("testsets/recipes") / f"{name}.yaml")

    (entry,) = recipe.records
    assert entry.limit is not None
    assert len(str(entry.source["revision"])) == 40
