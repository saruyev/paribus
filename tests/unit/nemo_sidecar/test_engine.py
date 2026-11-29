"""Tests for the NeMo sidecar's engine, on fake NeMo models: no NeMo, no torch."""

import contextlib
import copy
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nemo_sidecar.__main__ import parse_args
from nemo_sidecar.engine import (
    Library,
    NemoEngine,
    Source,
    checkpoint,
    flat,
    parse_request,
    segments,
    snapshot_commit,
    with_overrides,
)
from paribus_sidecar import RequestError


class _Transducer:
    """A fake Parakeet: a decoding config, and `transcribe` that records its arguments."""

    def __init__(self) -> None:
        """Greedy decoding, 16 kHz."""
        decoding = {"strategy": "greedy_batch", "beam": {"beam_size": 4}}
        self.cfg = SimpleNamespace(sample_rate=16000, decoding=decoding)
        self.rebuilt: list[Any] = []
        self.calls: list[dict[str, Any]] = []

    def change_decoding_strategy(self, config: Any) -> None:
        """NeMo merges None with its defaults; anything else replaces the config."""
        self.rebuilt.append(config)
        if config is not None:
            self.cfg.decoding = config

    def transcribe(self, audio: list[Any], **kwargs: Any) -> list[Any]:
        """One hypothesis with the sample count as text, and a segment if timestamps were asked."""
        self.calls.append(kwargs)
        asked = kwargs.get("timestamps")
        stamps = {"segment": [{"segment": "hi", "start": 0.1, "end": 0.5}]} if asked else {}
        return [SimpleNamespace(text=f"{len(audio[0])}", timestamp=stamps)]


class _Prompted(_Transducer):
    """A fake Canary: told what to do by a prompt."""


_LIBRARY = Library(
    versions={"nemo": "3.0.0", "torch": "2.15.0", "cuda": "None"},
    prompted=_Prompted,
    to_dict=copy.deepcopy,
    to_config=copy.deepcopy,
    inference=contextlib.nullcontext,
)


def _engine(model: _Transducer) -> NemoEngine:
    """The engine around a fake model."""
    return NemoEngine(model, Source("nvidia/x", languages=("en", "es")), _LIBRARY)


def test_settings_are_sorted_and_unknown_ones_refused() -> None:
    """decoding.* to the config, the rest by name; a prompt-only setting needs a prompt."""
    request = parse_request({"decoding.strategy": "beam", "language": "es"}, prompted=True)
    assert (request.decoding, request.language, request.pnc) == ({"strategy": "beam"}, "es", True)
    with pytest.raises(RequestError, match="unknown setting"):
        parse_request({"paribus_no_such_setting": 1}, prompted=True)
    with pytest.raises(RequestError, match="takes no prompt"):
        parse_request({"language": "es"}, prompted=False)
    with pytest.raises(RequestError, match="true or false"):
        parse_request({"timestamps": "yes"}, prompted=False)


def test_decoding_overrides_must_name_a_field_the_config_has() -> None:
    """A typo would be ignored by NeMo, so it is refused here; the defaults stay untouched."""
    defaults = {"strategy": "greedy", "beam": {"beam_size": 4}}
    assert with_overrides(defaults, {"beam.beam_size": 8})["beam"] == {"beam_size": 8}
    assert defaults["beam"] == {"beam_size": 4}
    with pytest.raises(RequestError, match=r"no `beam\.size`"):
        with_overrides(defaults, {"beam.size": 8})
    assert flat(defaults, "decoding.") == {
        "decoding.strategy": "greedy",
        "decoding.beam.beam_size": 4,
    }


def test_segments_are_nemos_own_or_one_over_the_clip() -> None:
    """With timestamps NeMo's segments; without, the text over the whole clip."""
    stamped = SimpleNamespace(
        text="hi", timestamp={"segment": [{"segment": "hi", "start": 0.1, "end": 0.5}]}
    )
    assert segments(stamped, 2.0) == [{"t0": 0.1, "t1": 0.5, "text": "hi"}]
    plain = SimpleNamespace(text=None, timestamp={})
    assert segments(plain, 2.0) == [{"t0": 0.0, "t1": 2.0, "text": ""}]


def test_a_transducer_says_it_cannot_be_told_the_language() -> None:
    """hello: no prompt, the languages from the command line, versions and the model class."""
    hello = _engine(_Transducer()).hello()
    assert (hello["forces_language"], hello["languages"]) == (False, ["en", "es"])
    assert hello["engine"]["version"] == "3.0.0" and hello["model"]["class"] == "_Transducer"


def test_a_prompted_model_gets_the_language_in_its_prompt() -> None:
    """Canary is told source and target language and punctuation; the echo says so."""
    model = _Prompted()
    answer = _engine(model).run(array("f", [0.0] * 1600), {"language": "es"})
    assert model.calls[-1] == {
        "batch_size": 1,
        "verbose": False,
        "return_hypotheses": True,
        "timestamps": False,
        "pnc": "yes",
        "source_lang": "es",
        "target_lang": "es",
    }
    assert answer["params"] == {
        "language": "es",
        "pnc": True,
        "decoding.strategy": "greedy_batch",
        "timestamps": False,
        "decoding.beam.beam_size": 4,
    }
    assert answer["segments"] == [{"t0": 0.0, "t1": 0.1, "text": "1600"}]
    assert answer["engine_ms"] >= 0 and answer["language"] == "es"


def test_the_decoder_is_rebuilt_only_when_settings_change_and_reset_after() -> None:
    """Beam, beam again (no rebuild), then defaults (rebuilt back): nothing carries over."""
    model = _Transducer()
    engine = _engine(model)
    samples = array("f", [0.0] * 160)
    for params in ({"decoding.strategy": "beam"}, {"decoding.strategy": "beam"}, {}):
        engine.run(samples, params)
    assert [None if c is None else c["strategy"] for c in model.rebuilt] == [
        None,
        "beam",
        "greedy_batch",
    ]


def test_timestamps_give_nemos_segments() -> None:
    """Asked for, timestamps reach `transcribe` and NeMo's segments come back."""
    model = _Transducer()
    answer = _engine(model).run(array("f", [0.0] * 160), {"timestamps": True})
    assert model.calls[-1]["timestamps"] is True
    assert answer["segments"] == [{"t0": 0.1, "t1": 0.5, "text": "hi"}]


def test_the_checkpoint_is_a_local_file_or_the_one_in_the_repo(tmp_path: Path) -> None:
    """A .nemo path is loaded as it is; a repo is downloaded at its revision."""
    local = tmp_path / "mine.nemo"
    local.touch()
    assert checkpoint(Source(str(local)), download=lambda **_: "") == local
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "parakeet.nemo").touch()
    asked: dict[str, Any] = {}

    def download(**kwargs: Any) -> str:
        asked.update(kwargs)
        return str(repo)

    assert checkpoint(Source("nvidia/x", revision="abc"), download) == repo / "parakeet.nemo"
    assert asked == {"repo_id": "nvidia/x", "revision": "abc", "allow_patterns": "*.nemo"}


def test_the_command_line_gives_the_source() -> None:
    """Model, revision, device and languages."""
    source = parse_args(["--model", "m", "--device", "cuda", "--languages", "en, es"])
    assert source == Source("m", "main", "cuda", ("en", "es"))


def test_the_commit_is_the_snapshot_folder_or_unknown(tmp_path: Path) -> None:
    """A Hugging Face snapshot names the sha that ran; a file of yours has none."""
    cached = tmp_path / "models--nvidia--x" / "snapshots" / "541d1f99" / "x.nemo"
    assert snapshot_commit(cached) == "541d1f99"
    assert snapshot_commit(tmp_path / "mine.nemo") == "unknown"
