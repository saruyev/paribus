"""Tests for bench.tagger: what is run, how channels combine, rows and refusals."""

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

from bench import tagger as bench
from paribus.engine.audio import AudioData
from paribus.engine.features import tagger as tagger_module
from paribus.engine.features.tagger import TaggerConfig, Tags, WindowScores, register_tagger

_GRID = "truth: {music: [musan_music], noise: [musan_noise]}\ntaggers: [{type: loud}]\n"


class _LoudConfig(TaggerConfig):
    """Settings of a fake tagger; it has none of its own."""


class _LoudTagger:
    """A fake tagger: music is how loud a channel is, noise and speech are fixed."""

    def __init__(self, config: _LoudConfig) -> None:
        """Ignore the config."""

    @property
    def labels(self) -> Sequence[str]:
        """No real classes."""
        return []

    def tags(self, audio: AudioData) -> list[Tags]:
        """Score every channel by its peak level."""
        return [
            {"music": float(np.abs(channel).max()), "noise": 0.1, "speech": 0.5}
            for channel in audio.samples
        ]

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Two windows per channel: silence, then the channel's peak level."""
        return [{group: [0.0, score] for group, score in tags.items()} for tags in self.tags(audio)]


@pytest.fixture(autouse=True)
def _fake_tagger() -> Iterator[None]:
    """Register the fake tagger for one test and restore the registry afterwards."""
    saved = dict(tagger_module._TAGGER_TYPES)
    register_tagger("loud", _LoudConfig, _LoudTagger)
    yield
    tagger_module._TAGGER_TYPES.clear()
    tagger_module._TAGGER_TYPES.update(saved)


def _wav(path: Path, levels: Sequence[float], rate: int = 16000) -> None:
    """Write 1 s of constant level per channel."""
    frames = np.array([[level] * rate for level in levels]).T
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(len(levels))
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((frames * 32767).astype("<i2").tobytes())


def _test_set(root: Path, rows: list[tuple[str, Sequence[float], dict[str, Any]]]) -> Path:
    """Write a set: (id, level per channel, meta) per record."""
    root.mkdir()
    lines = []
    for record_id, levels, meta in rows:
        _wav(root / f"{record_id}.wav", levels)
        lines.append({"id": record_id, "audio": f"{record_id}.wav", "meta": meta})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return manifest


def _corrupted_set(root: Path) -> Path:
    """Clean phrase, the same phrase with music, a telephone copy, and music alone."""
    return _test_set(
        root,
        [
            ("p1_clean", [0.1], {"condition": "clean", "source_id": "p1"}),
            (
                "p1_music",
                [0.8],
                {"condition": "music_snr10", "source_id": "p1", "background_id": "musan_music/a"},
            ),
            ("p1_phone", [0.1], {"condition": "telephone", "source_id": "p1"}),
            ("m1", [0.9], {"condition": "only_music", "background_id": "musan_music/b"}),
        ],
    )


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: Path) -> Path:
    """Run the command line on one set with the default test grid; return the out folder."""
    grid = tmp_path / "grid.yaml"
    grid.write_text(_GRID, encoding="utf-8")
    out = tmp_path / "out"
    argv = ["bench.tagger", "--grid", str(grid), "--out", str(out), "--manifest", str(manifest)]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    return out


def test_only_the_baseline_and_corrupted_clips_are_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`telephone` has no background, so there is nothing to judge and it is skipped."""
    out = _main(tmp_path, monkeypatch, _corrupted_set(tmp_path / "t0"))

    lines = [json.loads(line) for line in (out / "clips.jsonl").read_text().splitlines()]
    assert [line["id"] for line in lines] == ["p1_clean", "p1_music", "m1"]
    assert [line["added"] for line in lines] == [None, "music", "music"]
    facts = json.loads((out / "run.json").read_text())
    assert facts["not_run"] == 1
    assert "not scored" in facts["assumption"]


def test_summary_judges_the_rise_and_the_background_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Music under speech rose from 0.1 to 0.8; music alone reached the threshold."""
    out = _main(tmp_path, monkeypatch, _corrupted_set(tmp_path / "t0"))

    table = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
    rows = {row["condition"]: row for row in table if row["pool"] == "max"}
    means = {row["condition"]: row for row in table if row["pool"] == "mean"}
    assert set(rows) == {"music_snr10", "only_music", "all"}
    mixed = rows["music_snr10"]
    assert (mixed["target"], mixed["paired"], float(mixed["win_rate"])) == ("music", "1", 1.0)
    assert float(mixed["mean_rise"]) == pytest.approx(0.7, abs=1e-3)
    alone = rows["only_music"]
    assert (alone["paired"], alone["win_rate"], float(alone["found_rate"])) == ("0", "", 1.0)
    assert float(rows["all"]["found_rate"]) == 1.0
    # The same model run, pooled by mean over a silent and a loud window: half the rise.
    assert float(means["music_snr10"]["mean_rise"]) == pytest.approx(0.35, abs=1e-3)
    assert rows["all"]["threads"] == "1"


def test_a_set_without_corruption_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean-only set has nothing to measure, and the run says which set."""
    manifest = _test_set(tmp_path / "plain", [("a", [0.1], {"condition": "clean"})])

    with pytest.raises(ValueError, match=r"'plain'.*cannot be measured"):
        _main(tmp_path, monkeypatch, manifest)


def test_channels_combine_unless_the_record_names_one(tmp_path: Path) -> None:
    """A file-level truth hears music on any channel; a per-channel record, its own."""
    manifest = _test_set(
        tmp_path / "calls",
        [("call", [0.1, 0.7], {"condition": "clean", "source_id": "c1"})],
    )
    lines = (tmp_path / "calls" / "manifest.jsonl").read_text().splitlines()
    side = json.loads(lines[0]) | {"id": "call/ch0", "channel": 0}
    manifest.write_text(lines[0] + "\n" + json.dumps(side) + "\n", encoding="utf-8")
    grid = bench.Grid.model_validate({"truth": {"music": ["m"]}, "taggers": [{"type": "loud"}]})
    run = bench._Run(grid, {"loud": _LoudTagger(_LoudConfig(type="loud"))})

    with (tmp_path / "clips.jsonl").open("w", encoding="utf-8") as out:
        for record in bench.iter_records(manifest, run):
            bench.run_clip("calls", record, run, out)

    pooled_by_max = [item for item in run.tagged if item.pool == "max"]
    assert [item.clip.tags["music"] for item in pooled_by_max] == [
        pytest.approx(0.7, abs=1e-3),
        pytest.approx(0.1, abs=1e-3),
    ]


def test_a_truth_group_the_tagger_lacks_fails() -> None:
    """Judging `hum` needs a `hum` score; the error names the tagger and the group."""
    with pytest.raises(ValueError, match="'loud' has no group for truth \\['hum'\\]"):
        bench._check_groups("loud", {"music": 0.1}, {"music": ["m"], "hum": ["h"]})


def test_grid_needs_truth_and_unique_labels() -> None:
    """No truth means nothing to judge; one label twice would merge rows."""
    with pytest.raises(ValidationError, match="truth"):
        bench.Grid.model_validate({"taggers": [{"type": "loud"}]})
    with pytest.raises(ValidationError, match="repeated: loud"):
        bench.Grid.model_validate({"truth": {"music": ["m"]}, "taggers": [{"type": "loud"}] * 2})
