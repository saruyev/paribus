"""Tests for bench.tagger_classes: one-class groups, signals, rows, the command line."""

import csv
import json
import sys
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bench import tagger_classes as bench
from paribus.components import tagger as tagger_module
from paribus.components.tagger import (
    Probs,
    TaggerConfig,
    Tags,
    WindowScores,
    register_tagger,
    tag_channels,
    window_channels,
)
from paribus.components.tagger.scoring import ClipResult, TaggedClip
from paribus.engine.audio import AudioData

_GROUPS = {"music": ["Guitar"], "noise": ["Dog", "Hum"], "speech": ["Speech"]}
_GRID = (
    "truth: {music: [musan_music], noise: [musan_noise]}\n"
    "taggers: [{type: level, groups: {music: [Guitar], noise: [Dog, Hum], speech: [Speech]}}]\n"
)


class _LevelConfig(TaggerConfig):
    """Settings of a fake tagger; it has none of its own."""


class _LevelTagger:
    """A fake tagger whose classes follow a window's peak level.

    `Dog` is the level when above 0.6 and 0 below, `Cough` (in no group) is the level
    itself, `Hum`, `Guitar` and `Speech` are fixed: a loud background is heard as a dog,
    a quieter one only as a cough.
    """

    sample_rate = 16000

    def __init__(self, config: _LevelConfig) -> None:
        """Keep the config, whose groups decide what `window_scores` reports."""
        self._config = config

    @property
    def labels(self) -> Sequence[str]:
        """The classes `_classify` scores, in its output order."""
        return ["Dog", "Hum", "Guitar", "Cough", "Speech"]

    def tags(self, audio: AudioData) -> list[Tags]:
        """Score every channel, pooled as the config says."""
        return tag_channels(audio, self.sample_rate, self._classify, self.labels, self._config)

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Score every window of every channel."""
        return window_channels(audio, self.sample_rate, self._classify, self.labels, self._config)

    def _classify(self, windows: np.ndarray) -> Probs:
        """One row per window: (Dog, Hum, Guitar, Cough, Speech) from its peak level."""
        level = np.abs(windows).max(axis=1)
        dog = np.where(level > 0.6, level, 0.0)
        fixed = np.full_like(level, 0.05)
        return np.stack([dog, fixed, fixed, level, fixed], axis=1).astype(np.float32)


@pytest.fixture(autouse=True)
def _fake_tagger() -> Iterator[None]:
    """Register the fake tagger for one test and restore the registry afterwards."""
    with tagger_module.TAGGERS.restored():
        register_tagger("level", _LevelConfig, _LevelTagger)
        yield


def _wav(path: Path, level: float, rate: int = 16000) -> None:
    """Write 1 s of mono audio at a constant level."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.full(rate, level) * 32767).astype("<i2").tobytes())


def _noise_set(root: Path) -> Path:
    """Two phrases with noise (one loud, found; one quiet, missed), music, noise alone."""
    rows: list[tuple[str, float, dict[str, Any]]] = [
        ("p1_clean", 0.2, {"condition": "clean", "source_id": "p1"}),
        ("p1_noise", 0.9, {"condition": "noise_snr0", "source_id": "p1"} | _bg("musan_noise/a")),
        ("p2_clean", 0.2, {"condition": "clean", "source_id": "p2"}),
        ("p2_noise", 0.5, {"condition": "noise_snr20", "source_id": "p2"} | _bg("musan_noise/b")),
        ("p2_music", 0.9, {"condition": "music_snr0", "source_id": "p2"} | _bg("musan_music/m")),
        ("n1", 0.3, {"condition": "only_noise"} | _bg("musan_noise/b")),
    ]
    root.mkdir()
    lines = []
    for record_id, level, meta in rows:
        _wav(root / f"{record_id}.wav", level)
        lines.append({"id": record_id, "audio": f"{record_id}.wav", "meta": meta})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return manifest


def _bg(background_id: str) -> dict[str, str]:
    """Return the meta a test set writes for a mixed-in background."""
    return {"background_id": background_id}


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the command line on the noise set with the test grid; return the out folder."""
    grid = tmp_path / "grid.yaml"
    grid.write_text(_GRID, encoding="utf-8")
    out = tmp_path / "out"
    manifest = _noise_set(tmp_path / "t0")
    argv = ["bench.tagger_classes", "--grid", str(grid), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--manifest", str(manifest), "--top", "1"])
    bench.main()
    return out


def test_per_class_groups_keep_the_groups_and_add_one_per_class() -> None:
    """Every class gets a group of its own next to the groups it already belongs to."""
    groups = bench.per_class_groups(["Dog", "Cough"], {"noise": ["Dog"]})

    assert groups == {"noise": ["Dog"], "class:Dog": ["Dog"], "class:Cough": ["Cough"]}


def test_class_group_names_the_holding_group_or_none() -> None:
    """A class in no group is reported as such: that is what a mapping gap looks like."""
    assert bench.class_group("Hum", _GROUPS) == "noise"
    assert bench.class_group("Cough", _GROUPS) is None


def test_signals_are_rises_when_paired_and_scores_when_alone() -> None:
    """Paired: the clip minus its baseline. Background-only: the score itself."""
    base = TaggedClip("clean", "p1", None, None, {"class:Dog": 0.1, "class:Hum": 0.2})
    clip = TaggedClip("noise_snr0", "p1", None, "noise", {"class:Dog": 0.7, "class:Hum": 0.1})
    result = ClipResult("noise_snr0", "noise", True, 0.6, True, False)

    paired = bench.class_signals(bench.Judged("t", "musan_noise/a", clip, base, result))
    alone = bench.class_signals(bench.Judged("t", "musan_noise/a", clip, None, result))

    assert paired == pytest.approx({"Dog": 0.6, "Hum": -0.1})
    assert alone == pytest.approx({"Dog": 0.7, "Hum": 0.1})
    assert bench.strongest(paired, 1) == ["Dog"]


def test_classes_show_what_rose_on_the_missed_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The quiet noise is missed and only `Cough`, in no group, rose; music is not run."""
    out = _main(tmp_path, monkeypatch)

    rows = {
        row["label"]: row for row in csv.DictReader((out / "classes.csv").read_text().splitlines())
    }
    assert set(rows) == {"Cough", "Dog"}
    cough, dog = rows["Cough"], rows["Dog"]
    assert (cough["group"], float(cough["top_in_missed"])) == ("", 1.0)
    assert (dog["group"], float(dog["top_in_found"])) == ("noise", 1.0)
    assert cough["clips"] == "3"
    facts = json.loads((out / "run.json").read_text())
    assert (facts["judged"], facts["unpaired"], facts["not_run"]) == (3, 0, 1)


def test_backgrounds_show_the_file_that_is_always_missed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`musan_noise/b` is missed under speech and alone; it comes first."""
    out = _main(tmp_path, monkeypatch)

    rows = list(csv.DictReader((out / "backgrounds.csv").read_text().splitlines()))
    assert [row["background_id"] for row in rows] == ["musan_noise/b", "musan_noise/a"]
    missed = rows[0]
    assert (missed["clips"], float(missed["found_rate"])) == ("2", 0.0)
    assert missed["conditions"] == "noise_snr20;only_noise"
    assert missed["top_classes"].startswith("Cough=")


def test_a_target_outside_the_truth_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explaining a group the grid has no truth for would judge nothing."""
    grid = tmp_path / "grid.yaml"
    grid.write_text(_GRID, encoding="utf-8")
    argv = ["x", "--grid", str(grid), "--out", str(tmp_path), "--manifest", "m", "--target", "x"]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):
        bench.main()
