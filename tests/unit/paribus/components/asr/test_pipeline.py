"""Tests for the pipeline: a fake model run on real wav files, timed, priced, failing."""

import wave
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from paribus.components.asr import ASRS, AsrConfig, register_asr
from paribus.components.asr.cost import Usage
from paribus.components.asr.pipeline import Pipeline, build_pipeline
from paribus.components.asr.signals import SignalSpec
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, Part, build_node
from paribus.engine.types import SampleRecord, Transcript

_RATE = 8000


class _FakeConfig(AsrConfig):
    """Settings of the fake model.

    Attributes:
        fail: Raise from `transcribe`, as a crashed model does.
        engine_ms: Report this engine time in each transcript's signals, or none.
    """

    fail: bool = False
    engine_ms: float | None = None


class _FakeAsr:
    """A model that writes one line per channel, naming the channel and its rate."""

    def __init__(self, config: _FakeConfig) -> None:
        """Keep the settings; count calls to `transcribe` and `close`."""
        self.config = config
        self.calls = 0
        self.closed = False

    @property
    def languages(self) -> Sequence[str]:
        """Return the languages from the config."""
        return self.config.languages

    @property
    def forces_language(self) -> bool:
        """Return True: the fake can be told the language."""
        return True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Return one transcript per channel, or raise if the config says to fail."""
        self.calls += 1
        if self.config.fail:
            raise RuntimeError("encoder index out of range")
        signals = {} if self.config.engine_ms is None else {"engine_ms": self.config.engine_ms}
        return [
            Transcript(text=f"ch{i} {audio.sample_rate}", signals=signals, language=language)
            for i in range(audio.samples.shape[0])
        ]

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "fake"}

    def settings(self) -> dict[str, Any]:
        """Return the config as applied settings."""
        return self.config.model_dump()

    def close(self) -> None:
        """Remember that the model was closed."""
        self.closed = True


@pytest.fixture(autouse=True)
def fake_type() -> Iterator[None]:
    """Register the fake ASR type for one test only."""
    with ASRS.restored():
        register_asr("fake", _FakeConfig, _FakeAsr)
        yield


def _record(folder: Path, channels: int = 2, seconds: float = 1.5) -> SampleRecord:
    """A record on a silent 16-bit wav of `channels` channels at 8 kHz."""
    path = folder / "a.wav"
    frames = np.zeros((int(_RATE * seconds), channels), dtype="<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes(frames.tobytes())
    return SampleRecord(id="a", audio=path)


def _pipeline(**asr: Any) -> Pipeline:
    """A pipeline on the fake model, priced at $1 per audio second per channel."""
    return build_pipeline(
        {
            "name": "fake-pipe",
            "asr": {"type": "fake", "languages": ["en"], **asr},
            "cost": {"type": "per-audio", "price": 1, "unit_s": 1, "per_channel": True},
        }
    )


def test_transcribes_every_channel_at_native_rate(tmp_path: Path) -> None:
    """The model gets all channels at the file's own rate: one transcript each."""
    result = _pipeline().transcribe(_record(tmp_path), "en")

    assert [t.text for t in result.transcripts] == ["ch0 8000", "ch1 8000"]
    assert not result.failed
    assert result.wall_ms is not None
    assert result.wall_ms >= 0


def test_prices_the_request(tmp_path: Path) -> None:
    """1.5 s of stereo at $1 per second per channel costs $3, and the usage is kept."""
    result = _pipeline().transcribe(_record(tmp_path), None)

    assert result.cost == pytest.approx(3.0)
    assert result.usage is not None
    assert (result.usage.audio_s, result.usage.channels) == (1.5, 2)
    assert (result.per_channel, result.cached) == (True, False)


def test_price_reprices_usage() -> None:
    """`price` applies the pipeline's cost model to any usage; None without one."""
    usage = Usage(audio_s=2.0, channels=1, wall_s=0.1)
    unpriced = build_pipeline({"name": "p", "asr": {"type": "fake", "languages": ["en"]}})

    assert _pipeline().price(usage) == pytest.approx(2.0)
    assert unpriced.price(usage) is None


def test_no_cost_model_leaves_it_unpriced(tmp_path: Path) -> None:
    """Without `cost`, a transcription carries no price rather than a zero."""
    pipeline = build_pipeline({"name": "p", "asr": {"type": "fake", "languages": ["en"]}})
    assert pipeline.transcribe(_record(tmp_path)).cost is None


def test_model_failure_is_a_result(tmp_path: Path) -> None:
    """A model that raises gives a failed transcription with the error, still priced."""
    result = _pipeline(fail=True).transcribe(_record(tmp_path))

    assert result.failed
    assert result.error == "RuntimeError: encoder index out of range"
    assert result.transcripts == ()
    assert result.cost == pytest.approx(3.0)


def test_language_the_model_does_not_know_is_raised(tmp_path: Path) -> None:
    """Asking for a language outside the model's list is the caller's error."""
    pipeline = _pipeline()
    with pytest.raises(ValueError, match="does not transcribe 'he'"):
        pipeline.transcribe(_record(tmp_path), "he")
    assert isinstance(pipeline.asr, _FakeAsr)
    assert pipeline.asr.calls == 0


def test_undecodable_audio_is_raised(tmp_path: Path) -> None:
    """A file that does not decode is the data's problem, not the model's failure."""
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not audio")
    with pytest.raises(ValueError):
        _pipeline().transcribe(SampleRecord(id="b", audio=broken))


def test_engine_time_summed_over_channels(tmp_path: Path) -> None:
    """Engine time reported by each channel is summed for the record."""
    result = _pipeline(engine_ms=40.0).transcribe(_record(tmp_path))
    assert result.engine_ms == pytest.approx(80.0)


def test_engine_time_none_when_not_reported(tmp_path: Path) -> None:
    """A model that does not time itself gives no engine time, not zero."""
    assert _pipeline().transcribe(_record(tmp_path)).engine_ms is None


def test_yaml_signals_join_the_type_declarations() -> None:
    """Signals from YAML are declared next to the type's own (the fake has none)."""
    spec = SignalSpec(name="conf", level="word", scale="probability", higher_is="better")
    pipeline = build_pipeline(
        {
            "name": "p",
            "asr": {"type": "fake", "languages": ["en"]},
            "signals": [spec.model_dump()],
        }
    )
    assert pipeline.signals == {("word", "conf"): spec}


def test_asr_without_type_fails_before_loading() -> None:
    """A missing ASR type is a config error, raised before any model is built."""
    with pytest.raises(ValidationError, match="needs a 'type'"):
        build_pipeline({"name": "p", "asr": {"languages": ["en"]}})


def test_bad_cost_fails_before_the_model_loads() -> None:
    """A cost typo fails first, so a slow model is not loaded for nothing."""
    built: list[_FakeConfig] = []

    def _counting(config: _FakeConfig) -> _FakeAsr:
        """Build the fake and remember that it was built."""
        built.append(config)
        return _FakeAsr(config)

    with ASRS.restored():
        register_asr("counted", _FakeConfig, _counting)
        with pytest.raises(ValidationError):
            build_pipeline(
                {
                    "name": "p",
                    "asr": {"type": "counted", "languages": ["en"]},
                    "cost": {"type": "compute", "price_per_huor": 1},
                }
            )
    assert built == []


def test_runtime_settings_and_close_reach_the_model() -> None:
    """The pipeline reports the model's runtime and settings and closes it."""
    pipeline = _pipeline()
    assert pipeline.name == "fake-pipe"
    assert pipeline.runtime() == {"framework": "fake"}
    assert pipeline.settings()["type"] == "fake"
    pipeline.close()
    assert isinstance(pipeline.asr, _FakeAsr)
    assert pipeline.asr.closed


def test_nodes_form_runs_like_the_short_form(tmp_path: Path) -> None:
    """`asr:` and `nodes: [asr]` are one pipeline: same transcripts, same price."""
    node = {"type": "asr", "asr": {"type": "fake", "languages": ["en"]}}
    cost = {"type": "per-audio", "price": 1, "unit_s": 1, "per_channel": True}
    by_nodes = build_pipeline({"name": "p", "nodes": [node], "cost": cost})
    record = _record(tmp_path)

    expected = _pipeline().transcribe(record, "en")
    result = by_nodes.transcribe(record, "en")

    assert result.transcripts == expected.transcripts
    assert result.cost == expected.cost
    assert set(result.node_ms) == {"asr"}
    assert result.wall_ms == pytest.approx(result.node_ms["asr"])


def test_asr_and_nodes_together_or_neither_are_refused() -> None:
    """A pipeline says its steps one way, and has exactly one ASR node."""
    asr = {"type": "fake", "languages": ["en"]}
    node = {"type": "asr", "asr": asr}
    with pytest.raises(ValidationError, match="either 'asr' or 'nodes'"):
        build_pipeline({"name": "p", "asr": asr, "nodes": [node]})
    with pytest.raises(ValidationError, match="either 'asr' or 'nodes'"):
        build_pipeline({"name": "p"})
    with pytest.raises(ValidationError, match="exactly one 'asr' node, got 2"):
        build_pipeline({"name": "p", "nodes": [node, {**node, "name": "again"}]})


def test_node_names_must_be_unique() -> None:
    """Timings are keyed by node name, so a node cannot take the ASR node's name."""
    node = {"type": "asr", "asr": {"type": "fake", "languages": ["en"]}}
    with pytest.raises(ValidationError, match="unique"):
        build_pipeline({"name": "p", "nodes": [node, {"type": "other", "name": "asr"}]})


def test_describe_lists_every_node_and_close_frees_them(tmp_path: Path) -> None:
    """`describe` names each node with its applied settings; `close` frees the model."""
    pipeline = _pipeline()
    [described] = pipeline.describe()

    assert described["name"] == "asr"
    assert described["runtime"] == {"framework": "fake"}
    assert described["settings"]["languages"] == ["en"]
    pipeline.close()
    assert isinstance(pipeline.asr, _FakeAsr)
    assert pipeline.asr.closed


def test_unmerged_parts_are_an_error_not_a_silent_loss(tmp_path: Path) -> None:
    """A node that cuts the audio without a merge step after it leaves two parts: refused."""
    pipeline = _pipeline()

    class _Cut:
        """A node that splits the audio in two, as an unmerged chunking node would."""

        name = "cut"

        def run(self, flow: Flow) -> Flow:
            """Return the flow with its one part halved."""
            audio = flow.parts[0].audio
            half = audio.samples.shape[1] // 2
            parts = (
                Part(AudioData(audio.samples[:, :half], audio.sample_rate)),
                Part(AudioData(audio.samples[:, half:], audio.sample_rate), offset_s=half / _RATE),
            )
            return replace(flow, parts=parts)

        def describe(self) -> dict[str, Any]:
            """Return the type."""
            return {"type": "cut"}

        def close(self) -> None:
            """Hold nothing."""

    cut = Pipeline(pipeline.config, (_Cut(), *pipeline.nodes), pipeline.cost, pipeline.signals)

    with pytest.raises(ValueError, match="left 2 parts of transcripts"):
        cut.transcribe(_record(tmp_path))


def test_asr_node_asks_the_model_once_per_part(tmp_path: Path) -> None:
    """Each part is one request with its own usage; a failure keeps the requests so far."""
    record = _record(tmp_path, channels=1, seconds=1.0)
    audio = AudioData(np.zeros((1, _RATE), dtype=np.float32), _RATE)
    flow = Flow(record=record, parts=(Part(audio), Part(audio, offset_s=1.0)), language="en")

    node = build_node({"type": "asr", "asr": {"type": "fake", "languages": ["en"]}})
    done = node.run(flow)
    broken = build_node(
        {"type": "asr", "asr": {"type": "fake", "languages": ["en"], "fail": True}}
    ).run(flow)

    assert len(done.transcripts) == 2
    assert [u.audio_s for u in done.usages] == [1.0, 1.0]
    assert done.error is None
    assert broken.transcripts == ()
    assert len(broken.usages) == 1
    assert broken.error == "RuntimeError: encoder index out of range"


def test_a_language_the_model_does_not_know_runs_in_auto_and_says_so() -> None:
    """A LID can be wrong: the model is not told a language it lacks, and a note says so."""
    node = build_node({"type": "asr", "asr": {"type": "fake", "languages": ["en"]}})
    audio = AudioData(np.zeros((1, _RATE), dtype=np.float32), _RATE)
    record = SampleRecord(id="r", audio=Path("r.wav"))
    flow = Flow(record=record, parts=(Part(audio),), language="he")

    done = node.run(flow)

    assert done.error is None
    assert done.transcripts[0][0].language is None
    assert done.notes == ("the model does not know 'he', ran in auto",)
    assert node.run(replace(flow, language="en")).notes == ()


def test_the_record_length_is_reported_even_when_nothing_is_sent(tmp_path: Path) -> None:
    """`audio_s` is the decoded record, and `check_language` refuses what `transcribe` would."""
    pipeline = _pipeline()

    assert pipeline.transcribe(_record(tmp_path, seconds=1.5)).audio_s == pytest.approx(1.5)
    with pytest.raises(ValueError, match="does not transcribe 'he'"):
        pipeline.check_language("he")
    pipeline.check_language(None)
