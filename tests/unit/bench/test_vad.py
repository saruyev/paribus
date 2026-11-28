"""Tests for the VAD benchmark runner, on a tiny manifest and a fake VAD."""

import csv
import json
import sys
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from bench import vad as bench
from paribus.engine.audio import Samples
from paribus.engine.features import vad as vad_module
from paribus.engine.features.vad import Span, VadConfig, register_vad


class _HalfConfig(VadConfig):
    """Settings of a fake VAD that calls the first half of every clip speech."""


class _HalfVad:
    """A fake VAD: speech over the first half of the samples it is given."""

    sample_rate = 16000

    def __init__(self, config: _HalfConfig) -> None:
        """Ignore the config; the fake has no settings."""

    def speech(self, samples: Samples) -> list[Span]:
        """Return the first half of the clip."""
        return [(0.0, len(samples) / 2 / self.sample_rate)]


@pytest.fixture(autouse=True)
def _fake_vad() -> Iterator[None]:
    """Register the fake VAD for one test and restore the registry afterwards."""
    saved = dict(vad_module._VAD_TYPES)
    register_vad("half", _HalfConfig, _HalfVad)
    yield
    vad_module._VAD_TYPES.clear()
    vad_module._VAD_TYPES.update(saved)


def _wav(path: Path, seconds: float) -> None:
    """Write a silent 16 kHz mono wav file."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(np.zeros(int(seconds * 16000), dtype="<i2").tobytes())


def _test_set(root: Path) -> Path:
    """Write a set of three records: aligned speech, no speech, and one without truth."""
    root.mkdir()
    rows = [
        {
            "id": "a",
            "speech_segments": [[0.0, 1.0]],
            "meta": {"condition": "clean", "speech_truth": "alignment"},
        },
        {"id": "b", "speech_segments": [], "meta": {"condition": "only_noise"}},
        {"id": "c", "meta": {"condition": "clean"}},
    ]
    for row in rows:
        _wav(root / f"{row['id']}.wav", 2.0)
        row["audio"] = f"{row['id']}.wav"
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return manifest


def _grid(path: Path, text: str) -> Path:
    """Write a grid file."""
    path.write_text(text, encoding="utf-8")
    return path


def test_run_writes_clips_summary_and_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two sets, one VAD: lines per clip, summary rows per condition and all, run facts."""
    manifests = [_test_set(tmp_path / "one"), _test_set(tmp_path / "two")]
    grid = _grid(tmp_path / "grid.yaml", "scoring: {collar_ms: 0}\nvads: [{type: half}]\n")
    out = tmp_path / "out"
    argv = ["bench.vad", "--grid", str(grid), "--out", str(out)]
    for manifest in manifests:
        argv += ["--manifest", str(manifest)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()

    lines = [json.loads(line) for line in (out / "clips.jsonl").read_text().splitlines()]
    assert [(line["set"], line["id"]) for line in lines] == [
        ("one", "a"),
        ("one", "b"),
        ("two", "a"),
        ("two", "b"),
    ]
    assert lines[0]["speech"] == [[0.0, 1.0]]

    rows = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
    keys = [(row["set"], row["condition"], row["vad"]) for row in rows]
    assert ("one", "all", "half") in keys
    assert ("two", "only_noise", "half") in keys
    clean = next(row for row in rows if row["set"] == "one" and row["condition"] == "clean")
    assert float(clean["f1"]) == pytest.approx(1.0)  # the fake is exactly right on "a"
    noise = next(row for row in rows if row["set"] == "one" and row["condition"] == "only_noise")
    assert float(noise["false_trigger_rate"]) == pytest.approx(1.0)

    facts = json.loads((out / "run.json").read_text())
    assert facts["scored"] == 4
    assert facts["skipped_without_truth"] == 2


def test_grid_rejects_repeated_labels(tmp_path: Path) -> None:
    """Two VADs with one label would share a row."""
    grid = _grid(tmp_path / "grid.yaml", "vads: [{type: half}, {type: half}]\n")
    with pytest.raises(ValidationError, match="repeated: half"):
        bench.load_grid(grid)


def test_grid_rejects_unknown_keys(tmp_path: Path) -> None:
    """A typo in the grid fails before any model is built."""
    grid = _grid(tmp_path / "grid.yaml", "vads: [{type: half}]\nscorng: {}\n")
    with pytest.raises(ValidationError):
        bench.load_grid(grid)


def test_grid_plugins_are_imported(tmp_path: Path) -> None:
    """A plugin next to the grid is imported, and a missing one is named."""
    (tmp_path / "my_vads_plugin.py").write_text("IMPORTED = True\n", encoding="utf-8")
    grid = _grid(tmp_path / "grid.yaml", "plugins: [my_vads_plugin]\nvads: [{type: half}]\n")
    bench.load_grid(grid)
    assert sys.modules["my_vads_plugin"].IMPORTED
    missing = _grid(tmp_path / "missing.yaml", "plugins: [no_such_plugin]\nvads: [{type: half}]\n")
    with pytest.raises(ImportError, match="no_such_plugin"):
        bench.load_grid(missing)
