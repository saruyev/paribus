"""Tests for bench.asr: language modes, skips, hybrid reruns, rows and run.json."""

import csv
import json
import sys
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import Field, ValidationError

from bench import asr as bench
from paribus.engine.audio import AudioData
from paribus.engine.features import asr as asr_module
from paribus.engine.features.asr import AsrConfig, register_asr
from paribus.engine.types import TextSegment, Transcript


class _ParrotConfig(AsrConfig):
    """Settings of a fake ASR.

    `forces` says whether it can be told the language, and `breaks` makes it raise whenever
    it is left to decide.
    """

    languages: list[str] = Field(default_factory=lambda: ["en", "es"])
    forces: bool = True
    breaks: bool = False


class _Parrot:
    """A fake ASR: unsure English when left alone, the right words when told Spanish."""

    def __init__(self, config: _ParrotConfig) -> None:
        """Keep the config; count calls."""
        self._config = config
        self.calls: list[str | None] = []

    @property
    def languages(self) -> Sequence[str]:
        """English and Spanish."""
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        """As configured."""
        return self._config.forces

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """`hola mundo` in Spanish when told so, else `hello world` in English, 40% sure."""
        self.calls.append(language)
        if self._config.breaks and language is None:
            raise IndexError("index 1024 is out of bounds")
        if language == "es":
            heard = Transcript(text="Hola, mundo.", language="es", signals={"engine_ms": 10.0})
        else:
            signals = {"engine_ms": 10.0, "language_probability": 0.4}
            heard = Transcript(text="hello world", language="en", signals=signals)
        return [heard for _ in audio.samples]

    def runtime(self) -> dict[str, str]:
        """A fake framework."""
        return {"framework": "parrot"}

    def settings(self) -> dict[str, Any]:
        """Nothing to set."""
        return {"forces": self._config.forces}

    def close(self) -> None:
        """Nothing to free."""


@pytest.fixture(autouse=True)
def _fake_asr() -> Iterator[None]:
    """Register the fake ASR for one test and restore the registry afterwards."""
    with asr_module.ASRS.restored():
        register_asr("parrot", _ParrotConfig, _Parrot)
        yield


def _test_set(root: Path, rows: list[tuple[str, dict[str, Any]]]) -> Path:
    """Write a set of one-second silent clips: (id, manifest fields) per record."""
    root.mkdir()
    lines = []
    for record_id, fields in rows:
        with wave.open(str(root / f"{record_id}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(np.zeros(16000, dtype="<i2").tobytes())
        lines.append({"id": record_id, "audio": f"{record_id}.wav"} | fields)
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return manifest


def _lid_run(path: Path, languages: dict[str, dict[str, float]]) -> Path:
    """A LID bench `clips.jsonl` whose model gives each record one window of scores."""
    lines = [
        {
            "set": "t0",
            "id": record_id,
            "channel": None,
            "condition": "clean",
            "language": "es",
            "language_spans": None,
            "lid": "ecapa",
            "window_s": 5.0,
            "windows": [[scores]],
            "duration": 1.0,
            "elapsed": 0.1,
        }
        for record_id, scores in languages.items()
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return path


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, grid: str) -> Path:
    """Run the command line on the standard set with `grid`; return the output folder."""
    manifest = _test_set(
        tmp_path / "t0",
        [
            ("es1", {"language": "es", "reference": "hola mundo", "meta": {"condition": "clean"}}),
            ("music", {"speech_segments": [], "meta": {"condition": "only_music"}}),
            ("fr1", {"language": "fr", "reference": "bonjour", "meta": {"condition": "clean"}}),
        ],
    )
    _lid_run(tmp_path / "lid.jsonl", {"es1": {"es": 0.9, "en": 0.1}})
    (tmp_path / "grid.yaml").write_text(grid.format(lid=tmp_path / "lid.jsonl"), encoding="utf-8")
    out = tmp_path / "out"
    argv = ["bench.asr", "--grid", str(tmp_path / "grid.yaml"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--manifest", str(manifest)])
    bench.main()
    return out


_GRID = """
modes: [auto, forced-lid, hybrid, oracle]
lid: {{clips: {lid}, lid: ecapa}}
models: [{{type: parrot, name: parrot}}]
"""


def _rows(out: Path) -> list[dict[str, str]]:
    """The summary rows."""
    return list(csv.DictReader((out / "summary.csv").read_text().splitlines()))


def _row(rows: list[dict[str, str]], **key: str) -> dict[str, str]:
    """The one row matching `key`, every other key column being `all`."""
    wanted = {"condition": "all", "language": "all", "duration": "all"} | key
    found = [row for row in rows if all(row[k] == v for k, v in wanted.items())]
    assert len(found) == 1, found
    return found[0]


def test_each_mode_takes_its_language_from_its_own_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left alone the parrot writes English; told Spanish by LID or truth, it is right."""
    rows = _rows(_main(tmp_path, monkeypatch, _GRID))

    auto = _row(rows, mode="auto", language="es")
    assert (float(auto["error_rate"]), float(auto["wrong_language_rate"])) == (1.0, 1.0)
    for mode in ("forced-lid", "oracle"):
        right = _row(rows, mode=mode, language="es")
        assert (float(right["error_rate"]), float(right["wrong_language_rate"])) == (0.0, 0.0)


def test_hybrid_overrules_an_unsure_model_and_pays_for_both_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """40% sure of English, LID says Spanish: rerun forced, 10 + 10 ms of engine time."""
    out = _main(tmp_path, monkeypatch, _GRID)
    hybrid = _row(_rows(out), mode="hybrid", language="es")
    assert (float(hybrid["error_rate"]), float(hybrid["rerun_rate"])) == (0.0, 1.0)
    assert float(hybrid["rtf"]) == pytest.approx(0.02)  # 20 ms over 1 s
    lines = [json.loads(line) for line in (out / "clips.jsonl").read_text().splitlines()]
    [line] = [x for x in lines if x["mode"] == "hybrid" and x["id"] == "es1"]
    assert line["transcripts"][0]["signals"]["engine_ms"] == 20.0


def test_music_is_scored_as_made_up_text_and_skips_are_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Music has no language to force; French is one the parrot does not know."""
    out = _main(tmp_path, monkeypatch, _GRID)
    music = _row(_rows(out), mode="auto", condition="only_music")
    assert float(music["hallucination_rate"]) == 1.0
    skipped = {
        (s["mode"], s["reason"]): s["clips"]
        for s in json.loads((out / "run.json").read_text())["skipped"]
    }
    assert skipped[("oracle", "set gives no language")] == 1
    assert skipped[("oracle", "model does not know the language")] == 1
    assert skipped[("forced-lid", "LID gave no language")] == 2  # music, fr1: not in LID run
    assert json.loads((out / "run.json").read_text())["models"]["parrot"]["runtime"] == {
        "framework": "parrot"
    }


def test_a_model_that_cannot_be_told_the_language_runs_auto_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every other mode is skipped for it, with the reason."""
    grid = "modes: [auto, oracle]\nmodels: [{{type: parrot, forces: false}}]\n"
    out = _main(tmp_path, monkeypatch, grid)
    assert {row["mode"] for row in _rows(out)} == {"auto"}
    [skip] = json.loads((out / "run.json").read_text())["skipped"]
    assert (skip["reason"], skip["clips"]) == ("model cannot be told the language", 3)


def test_a_model_error_on_a_clip_is_recorded_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every auto clip fails with its error in run.json; oracle is still scored."""
    grid = "modes: [auto, oracle]\nmodels: [{{type: parrot, name: p, breaks: true}}]\n"
    out = _main(tmp_path, monkeypatch, grid)
    failed = json.loads((out / "run.json").read_text())["failed"]
    assert sorted(f["clip"] for f in failed) == ["es1", "fr1", "music"]
    assert {(f["model"], f["mode"], f["error"]) for f in failed} == {
        ("p", "auto", "IndexError: index 1024 is out of bounds")
    }
    assert {row["mode"] for row in _rows(out)} == {"oracle"}


def test_modes_that_read_a_lid_run_need_one() -> None:
    """forced-lid without `lid` is refused when the grid is read, not mid-run."""
    with pytest.raises(ValidationError, match="need a `lid` source"):
        bench.Grid.model_validate({"modes": ["forced-lid"], "models": [{"type": "parrot"}]})


def test_a_sample_keeps_every_stratum_and_the_same_seed_the_same_clips(tmp_path: Path) -> None:
    """Two clips per condition out of five and one: every condition stays, picks repeat."""
    rows = [(f"a{i}", {"meta": {"condition": "clean"}}) for i in range(5)]
    manifest = _test_set(tmp_path / "t0", [*rows, ("m", {"meta": {"condition": "music"}})])
    grid = bench.Grid.model_validate(
        {"sample": {"n": 2, "per": ["condition"]}, "models": [{"type": "parrot"}]}
    )
    first = [unit[0].record.id for unit in bench.read_clips([manifest], grid)]
    again = [unit[0].record.id for unit in bench.read_clips([manifest], grid)]
    assert first == again
    assert len(first) == 3 and "m" in first


class _Halves:
    """A fake ASR that hears one word per call, in turn: `hola`, then `mundo`."""

    def __init__(self, config: AsrConfig) -> None:
        """Count calls."""
        self.heard = iter(["hola", "mundo", "hola", "mundo"])

    languages = ("es",)
    forces_language = True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """The next word, at 0.2-0.6 s of the piece, 10 ms of engine time."""
        word = next(self.heard)
        segment = TextSegment(start=0.2, end=0.6, text=word)
        heard = Transcript(
            text=word, segments=[segment], language="es", signals={"engine_ms": 10.0}
        )
        return [heard for _ in audio.samples]

    def runtime(self) -> dict[str, str]:
        """A fake framework."""
        return {"framework": "halves"}

    def settings(self) -> dict[str, Any]:
        """Nothing to set."""
        return {}

    def close(self) -> None:
        """Nothing to free."""


def test_pieces_of_a_recording_are_joined_and_scored_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two 1 s pieces of `hola mundo`: one clip of 2 s, right, segments on one timeline."""
    register_asr("halves", AsrConfig, _Halves)
    piece = {"language": "es", "reference": "hola mundo", "group_id": "split3/s1"}
    manifest = _test_set(
        tmp_path / "t0",
        [
            ("s1-001", piece | {"offset": 1.0, "meta": {"condition": "split3"}}),
            ("s1-000", piece | {"offset": 0.0, "meta": {"condition": "split3"}}),
            ("whole", {"language": "es", "reference": "hola", "meta": {"condition": "clean"}}),
        ],
    )
    grid = bench.Grid.model_validate(
        {"models": [{"type": "halves", "languages": ["es"]}], "modes": ["oracle"]}
    )
    found = bench.read_clips([manifest], grid)
    assert [[c.record.id for c in unit] for unit in found] == [["s1-000", "s1-001"], ["whole"]]
    out = tmp_path / "out"
    argv = ["bench.asr", "--grid", str(tmp_path / "grid.yaml"), "--out", str(out)]
    (tmp_path / "grid.yaml").write_text(
        "modes: [oracle]\nmodels: [{type: halves, languages: [es]}]\n"
    )
    monkeypatch.setattr(sys, "argv", [*argv, "--manifest", str(manifest)])
    bench.main()
    split = _row(_rows(out), mode="oracle", condition="split3")
    assert (split["clips"], float(split["error_rate"])) == ("1", 0.0)
    assert float(split["rtf"]) == pytest.approx(0.01)  # 20 ms over 2 s
    [group, _] = [json.loads(line) for line in (out / "clips.jsonl").read_text().splitlines()]
    assert (group["id"], group["duration"]) == ("split3/s1", 2.0)
    assert [p["offset"] for p in group["pieces"]] == [0.0, 1.0]
