"""Tests for bench.lid: open and closed judging, inserts, channels, rows and refusals."""

import csv
import json
import sys
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from bench import lid as bench
from paribus.engine.audio import AudioData
from paribus.engine.features import lid as lid_module
from paribus.engine.features.lid import LangScores, LidConfig, register_lid

_GRID = "allowed: [fr, en]\npools: [mean]\nlids: [{type: level, window_s: 1}]\n"
# What the fake model says of a loud second and of a quiet one.
_LOUD = {"fr": 0.8, "en": 0.1, "gl": 0.1}
_QUIET = {"fr": 0.1, "en": 0.3, "gl": 0.6}


class _LevelConfig(LidConfig):
    """Settings of a fake LID; it has none of its own."""


class _LevelLid:
    """A fake LID: a loud second is French; a quiet one is Galician, then English."""

    def __init__(self, config: _LevelConfig) -> None:
        """Ignore the config."""

    @property
    def languages(self) -> Sequence[str]:
        """The three languages it knows."""
        return list(_LOUD)

    def scores(self, audio: AudioData) -> list[LangScores]:
        """Not used by the bench."""
        raise NotImplementedError

    def window_scores(self, audio: AudioData) -> list[list[LangScores]]:
        """One window per second of every channel, by its peak level."""
        rate = audio.sample_rate
        return [
            [
                dict(_LOUD if np.abs(channel[i : i + rate]).max() > 0.5 else _QUIET)
                for i in range(0, channel.shape[0], rate)
            ]
            for channel in audio.samples
        ]


@pytest.fixture(autouse=True)
def _fake_lid() -> Iterator[None]:
    """Register the fake LID for one test and restore the registry afterwards."""
    with lid_module.LIDS.restored():
        register_lid("level", _LevelConfig, _LevelLid)
        yield


def _wav(path: Path, levels: Sequence[Sequence[float]], rate: int = 1000) -> None:
    """Write one constant level per second, per channel."""
    frames = np.array([np.repeat(channel, rate) for channel in levels]).T
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(len(levels))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((frames * 32767).astype("<i2").tobytes())


def _test_set(
    root: Path, rows: list[tuple[str, Sequence[Sequence[float]], dict[str, Any]]]
) -> Path:
    """Write a set: (id, levels per channel per second, other manifest fields) per record."""
    root.mkdir()
    lines = []
    for record_id, levels, fields in rows:
        _wav(root / f"{record_id}.wav", levels)
        lines.append({"id": record_id, "audio": f"{record_id}.wav"} | fields)
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return manifest


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path) -> list[dict[str, str]]:
    """Run the command line on one set with the test grid; return the summary rows."""
    grid = tmp_path / "grid.yaml"
    grid.write_text(_GRID, encoding="utf-8")
    out = tmp_path / "out"
    argv = ["bench.lid", "--grid", str(grid), "--out", str(out), "--manifest", str(manifest)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    return list(csv.DictReader((out / "summary.csv").read_text().splitlines()))


def _row(rows: list[dict[str, str]], **key: str) -> dict[str, str]:
    """The one row matching `key`, every other key column being `all`."""
    wanted = {"condition": "all", "language": "all", "duration": "all"} | key
    found = [row for row in rows if all(row[k] == v for k, v in wanted.items())]
    assert len(found) == 1, found
    return found[0]


def test_closed_mode_keeps_a_neighbour_language_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A quiet English clip is Galician over every language, English over fr and en."""
    manifest = _test_set(
        tmp_path / "t0",
        [
            ("fr1", [[0.9, 0.9]], {"language": "fr", "meta": {"condition": "clean"}}),
            ("en1", [[0.1, 0.1]], {"language": "en", "meta": {"condition": "clean"}}),
        ],
    )
    rows = _main(tmp_path, monkeypatch, manifest)

    opened = _row(rows, mode="open", language="en")
    assert (float(opened["accuracy"]), opened["top_wrong"]) == (0.0, "gl")
    closed = _row(rows, mode="closed", language="en")
    assert (float(closed["accuracy"]), closed["top_wrong"]) == (1.0, "")
    assert float(_row(rows, mode="closed")["accuracy"]) == 1.0
    assert _row(rows, mode="open")["threads"] == "1"


def test_an_insert_is_found_in_its_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two French seconds, then one English: the clip is French and the insert is heard."""
    spans = [[0.0, 2.0, "fr"], [2.0, 3.0, "en"]]
    fields = {"language": "fr", "language_spans": spans, "meta": {"condition": "switch"}}
    manifest = _test_set(tmp_path / "t0", [("sw", [[0.9, 0.9, 0.1]], fields)])
    rows = _main(tmp_path, monkeypatch, manifest)

    row = _row(rows, mode="closed", condition="switch")
    assert float(row["accuracy"]) == 1.0
    assert float(row["insert_found_rate"]) == 1.0
    assert float(row["window_accuracy"]) == 1.0
    lines = (tmp_path / "out" / "clips.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["language_spans"] == spans


def test_rows_come_per_duration_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2-second clip lands in `<3s`, a 4-second one in `3-10s`, both in `all`."""
    manifest = _test_set(
        tmp_path / "t0",
        [
            ("short", [[0.9] * 2], {"language": "fr", "meta": {"condition": "clean"}}),
            ("long", [[0.9] * 4], {"language": "fr", "meta": {"condition": "clean"}}),
        ],
    )
    rows = _main(tmp_path, monkeypatch, manifest)

    assert _row(rows, mode="open", duration="<3s")["clips"] == "1"
    assert _row(rows, mode="open", duration="3-10s")["clips"] == "1"
    assert _row(rows, mode="open")["clips"] == "2"
    assert [bench.bucket_of(s) for s in (2.9, 3.0, 10.0)] == ["<3s", "3-10s", ">10s"]


def test_a_set_without_languages_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing to judge against, and the run says which set and record."""
    manifest = _test_set(tmp_path / "plain", [("a", [[0.1]], {"meta": {"condition": "clean"}})])

    with pytest.raises(ValueError, match=r"'plain'.*'a' has no language"):
        _main(tmp_path, monkeypatch, manifest)


def test_channels_average_unless_the_record_names_one(tmp_path: Path) -> None:
    """A file-level record averages its channels; a per-channel one gets its own."""
    manifest = _test_set(
        tmp_path / "calls",
        [("call", [[0.9], [0.1]], {"language": "fr", "meta": {"condition": "clean"}})],
    )
    lines = manifest.read_text().splitlines()
    side = json.loads(lines[0]) | {"id": "call/ch1", "channel": 1}
    manifest.write_text(lines[0] + "\n" + json.dumps(side) + "\n", encoding="utf-8")
    grid = bench.Grid.model_validate({"pools": ["mean"], "lids": [{"type": "level"}]})
    run = bench._Run(grid, {"level": _LevelLid(_LevelConfig(type="level"))})

    with (tmp_path / "clips.jsonl").open("w", encoding="utf-8") as out:
        for record in bench.iter_records(manifest):
            bench.run_clip("calls", record, run, out)

    assert [item.result.p_truth for item in run.judged] == [
        pytest.approx(0.45),
        pytest.approx(0.1),
    ]


def test_grid_modes_and_unique_labels() -> None:
    """Without `allowed` there is only `open`; one label twice would merge rows."""
    assert list(bench.Grid.model_validate({"lids": [{"type": "level"}]}).modes) == ["open"]
    with pytest.raises(ValidationError, match="repeated: level"):
        bench.Grid.model_validate({"lids": [{"type": "level"}] * 2})
