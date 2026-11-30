"""Tests for the transformers-asr type, on fake pipelines, processors and models.

No weights are downloaded: transformers' loaders are replaced.
"""

import sys
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import pytest
import torch
import transformers
from transformers import BatchFeature

from paribus.engine.audio import AudioData
from paribus.engine.features import transformers_asr
from paribus.engine.features.asr import build_asr
from paribus.engine.features.transformers_asr import (
    FAMILIES,
    TOKEN_MARGIN,
    TOKENS_PER_SECOND,
    Ask,
    Family,
    Heard,
    TransformersAsr,
    new_tokens,
    pipeline_pieces,
    register_family,
    snapshot_commit,
)


def _audio(frames: int = 32000, rate: int = 16000, channels: int = 1) -> AudioData:
    """Silent audio."""
    return AudioData(samples=np.zeros((channels, frames), dtype=np.float32), sample_rate=rate)


def _model(model_type: str, *, encoder_decoder: bool = False) -> SimpleNamespace:
    """What `_runtime` and `new_tokens` read of a model's config."""
    config = SimpleNamespace(model_type=model_type, is_encoder_decoder=encoder_decoder)
    return SimpleNamespace(config=config)


def _model_type(monkeypatch: pytest.MonkeyPatch, model_type: str) -> None:
    """Make `AutoConfig` say every repo holds a model of `model_type`."""
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(model_type=model_type),
    )


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch, fake: Any) -> None:
    """Replace `transformers.pipeline` where the code under test will look it up.

    The first read of `transformers.pipeline` swaps the lazy module in sys.modules for
    another one, so it is read once first, then patched in the module now there.
    """
    _ = sys.modules["transformers"].pipeline
    monkeypatch.setattr(sys.modules["transformers"], "pipeline", fake)


class _Pipe:
    """A fake CTC pipeline that logs its calls and answers with two timed words."""

    type = "ctc"
    feature_extractor = SimpleNamespace(sampling_rate=16000)

    def __init__(self) -> None:
        """No calls yet; a model with no generation config, as CTC has."""
        self.model = _model("parakeet_ctc")
        self.calls: list[dict[str, Any]] = []

    def __call__(self, inputs: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Two words, timed only when timestamps were asked for."""
        self.calls.append({"frames": inputs["raw"].shape[0]} | kwargs)
        result: dict[str, Any] = {"text": " hello world"}
        if "return_timestamps" in kwargs:
            result["chunks"] = [
                {"text": "hello", "timestamp": (0.0, 0.5)},
                {"text": "world", "timestamp": (0.6, None)},
            ]
        return result


def _unprompted(
    monkeypatch: pytest.MonkeyPatch, **fields: Any
) -> tuple[TransformersAsr, _Pipe, dict[str, Any]]:
    """A transformers-asr model on a fake pipeline, and what the pipeline was built with."""
    _model_type(monkeypatch, "parakeet_ctc")
    pipe, built = _Pipe(), {}

    def pipeline(task: str, **kwargs: Any) -> _Pipe:
        """Keep the arguments and hand out the fake."""
        built.update(task=task, **kwargs)
        return pipe

    _patch_pipeline(monkeypatch, pipeline)
    raw = {"type": "transformers-asr", "model": "org/ctc", "languages": ["en"]} | fields
    asr = build_asr(raw)
    assert isinstance(asr, TransformersAsr)
    return asr, pipe, built


def test_an_unprompted_model_reads_through_the_pipeline_as_one_piece(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No timestamps asked: the text is one segment over the whole clip, at 16 kHz."""
    asr, pipe, built = _unprompted(monkeypatch)
    [transcript] = asr.transcribe(_audio(frames=8000, rate=8000))

    assert transcript.text == "hello world"
    assert [(s.start, s.end) for s in transcript.segments or []] == [(0.0, 1.0)]
    assert transcript.language is None
    assert pipe.calls == [{"frames": 16000}]
    assert built["task"] == "automatic-speech-recognition"
    assert "chunk_length_s" not in built


def test_an_unprompted_model_cannot_be_told_the_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a prompted model forces a language; asking anyway is refused before decoding."""
    asr, pipe, _ = _unprompted(monkeypatch)
    assert asr.forces_language is False
    with pytest.raises(ValueError, match="cannot be told the language"):
        asr.transcribe(_audio(), "en")
    assert pipe.calls == []


def test_timestamps_and_chunking_reach_the_pipeline_and_the_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timed words become segments; the chunk stride defaults to a sixth of the chunk."""
    asr, pipe, built = _unprompted(monkeypatch, timestamps="word", chunk_length_s=12.0)
    [transcript] = asr.transcribe(_audio())

    assert transcript.text == "hello world"
    assert [(s.start, s.end, s.text) for s in transcript.segments or []] == [
        (0.0, 0.5, "hello"),
        (0.6, 2.0, "world"),
    ]
    assert pipe.calls[0]["return_timestamps"] == "word"
    assert (built["chunk_length_s"], built["stride_length_s"]) == (12.0, 2.0)
    assert asr.settings() == {
        "reader": "ctc",
        "dtype": "float32",
        "timestamps": "word",
        "chunk_length_s": 12.0,
        "stride_length_s": 2.0,
        "batch_size": 1,
    }


def test_runtime_names_the_weights_commit_and_the_reading_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two runs can be told apart by the snapshot the weights came from, and the path."""
    snapshot = "/hf/hub/models--org--ctc/snapshots/541d1f99/config.json"
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: snapshot)
    asr, _, _ = _unprompted(monkeypatch)
    runtime = asr.runtime()
    assert runtime["commit"] == "541d1f99"
    assert (runtime["model_type"], runtime["path"]) == ("parakeet_ctc", "pipeline")
    assert runtime["version"] == transformers.__version__


@pytest.mark.parametrize("found", [None, "/models/mine/config.json", ValueError("not a repo id")])
def test_a_commit_the_cache_does_not_tell_is_unknown(
    monkeypatch: pytest.MonkeyPatch, found: object
) -> None:
    """Not cached, a local folder, or a path that is no repo id: `unknown`."""

    def lookup(*args: Any, **kwargs: Any) -> object:
        """The canned answer, or the canned error."""
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    assert snapshot_commit("org/m", None) == "unknown"


def test_whisper_is_left_to_its_own_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whisper has `whisper-transformers`; a second, thinner path would blur a grid."""
    _model_type(monkeypatch, "whisper")
    with pytest.raises(ValueError, match="whisper-transformers"):
        build_asr({"type": "transformers-asr", "model": "openai/whisper-tiny", "languages": ["en"]})


def test_pipeline_pieces_without_chunks_are_all_the_text() -> None:
    """A result with no timed chunks is one open piece."""
    assert pipeline_pieces({"text": "hi"}) == [(0.0, None, "hi")]
    assert pipeline_pieces({"text": "hi", "chunks": [{"text": "hi", "timestamp": (None, 1)}]}) == [
        (0.0, 1.0, "hi")
    ]


class _Generating:
    """A fake decoder-only model: `generate` returns the 3-token prompt plus 2 new ones."""

    def __init__(self) -> None:
        """A model type with a family, a generation config, and no calls yet."""
        self.config = _model("fake_prompted").config
        self.generation_config = SimpleNamespace(to_dict=lambda: {"max_new_tokens": 64})
        self.calls: list[dict[str, Any]] = []

    def to(self, device: str) -> "_Generating":
        """Stay where it is."""
        return self

    def eval(self) -> None:
        """Nothing to switch off."""

    def generate(self, **kwargs: Any) -> torch.Tensor:
        """The prompt followed by the answer's two tokens."""
        self.calls.append(kwargs)
        return torch.tensor([[1, 2, 3, 40, 41]])


def _prompted(
    monkeypatch: pytest.MonkeyPatch, answer: Heard, **fields: Any
) -> tuple[TransformersAsr, _Generating, list[Ask], list[list[int]]]:
    """A transformers-asr model of a fake family: the asks it got and the tokens it read."""
    _model_type(monkeypatch, "fake_prompted")
    model, asks, reads = _Generating(), [], []

    def ask(processor: Any, request: Ask) -> BatchFeature:
        """A 3-token prompt and float features, as a processor returns them."""
        asks.append(request)
        features = torch.zeros((1, 4), dtype=torch.float32)
        return BatchFeature({"input_ids": torch.tensor([[1, 2, 3]]), "input_features": features})

    def read(processor: Any, ids: torch.Tensor) -> Heard:
        """Log the tokens and give the canned answer."""
        reads.append(ids.tolist())
        return answer

    monkeypatch.setitem(FAMILIES, "fake_prompted", Family(ask=ask, read=read))
    processor = SimpleNamespace(feature_extractor=SimpleNamespace(sampling_rate=16000))
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor
    )
    monkeypatch.setattr(
        transformers.AutoModelForSpeechSeq2Seq, "from_pretrained", lambda *args, **kwargs: model
    )
    raw = {"type": "transformers-asr", "model": "org/prompted", "languages": ["en", "es"]}
    asr = build_asr(raw | fields)
    assert isinstance(asr, TransformersAsr)
    return asr, model, asks, reads


def test_a_prompted_model_is_asked_and_only_its_answer_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The family gets the language and its prompt arguments.

    The prompt tokens are cut off before reading, and `options` reach `generate`.
    """
    asr, model, asks, reads = _prompted(
        monkeypatch, Heard(" hola "), prompt={"punctuation": False}, options={"num_beams": 2}
    )
    [transcript] = asr.transcribe(_audio(channels=1), "es")

    assert asr.forces_language is True
    assert (transcript.text, transcript.language) == ("hola", "es")
    assert (asks[0].language, asks[0].model, asks[0].prompt) == (
        "es",
        "org/prompted",
        {"punctuation": False},
    )
    assert reads == [[40, 41]]
    assert model.calls[0]["num_beams"] == 2
    assert model.calls[0]["max_new_tokens"] == 2 * TOKENS_PER_SECOND + TOKEN_MARGIN
    assert set(model.calls[0]) == {"input_ids", "input_features", "num_beams", "max_new_tokens"}


@pytest.mark.parametrize(
    ("fields", "limit"),
    [({"max_new_tokens": 300}, 300), ({"options": {"max_new_tokens": 7}}, 7)],
)
def test_a_fixed_token_limit_or_options_overrule_auto(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], limit: int
) -> None:
    """A number is one limit for every clip; `options` have the last word."""
    asr, model, _, _ = _prompted(monkeypatch, Heard("x"), **fields)
    asr.transcribe(_audio())
    assert model.calls[0]["max_new_tokens"] == limit


def test_a_language_the_model_names_wins_over_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Told nothing, the transcript's language is the one the model says it wrote in."""
    asr, _, asks, _ = _prompted(monkeypatch, Heard("hello", "en"))
    [transcript] = asr.transcribe(_audio())
    assert asks[0].language is None
    assert transcript.language == "en"


def test_prompted_settings_show_the_generation_config_and_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings carry the model's defaults and what this run added.

    That is what transformers does where the defaults are unset, the token limit, the
    family's arguments, and `options` last.
    """
    asr, _, _, _ = _prompted(monkeypatch, Heard("x"), prompt={"punctuation": True})
    assert asr.settings() == {
        "max_new_tokens": f"auto: {TOKENS_PER_SECOND} per second + {TOKEN_MARGIN}",
        "num_beams": 1,
        "do_sample": False,
        "reader": "prompted",
        "dtype": "float32",
        "prompt.punctuation": True,
    }
    tuned, _, _, _ = _prompted(monkeypatch, Heard("x"), options={"max_new_tokens": 9})
    assert tuned.settings()["max_new_tokens"] == 9
    assert asr.runtime()["path"] == "prompted"


def test_new_tokens_skip_the_decoder_prompt_of_an_encoder_decoder() -> None:
    """Canary's prompt is the decoder's; a decoder-only model's is `input_ids`."""
    ids = torch.tensor([[7, 8, 9, 10]])
    canary = _model("canary", encoder_decoder=True)
    inputs = {"decoder_input_ids": torch.tensor([[7, 8]]), "input_ids": torch.tensor([[1]])}
    assert new_tokens(canary, inputs, ids).tolist() == [9, 10]
    assert new_tokens(_model("qwen3_asr"), {"input_ids": torch.tensor([[7]])}, ids).tolist() == [
        8,
        9,
        10,
    ]
    assert new_tokens(canary, {}, ids).tolist() == [7, 8, 9, 10]


def test_a_family_registers_once() -> None:
    """A second family for one model type is refused."""
    family = FAMILIES["canary"]
    with pytest.raises(ValueError, match="already has a family"):
        register_family("canary", family)


def test_a_closed_model_refuses_to_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """After `close`, the weights are gone."""
    asr, _, _ = _unprompted(monkeypatch)
    asr.close()
    with pytest.raises(RuntimeError, match="closed"):
        asr.runtime()


def test_the_module_registers_its_type() -> None:
    """Built-in, like every type: importing the ASR module is enough."""
    assert transformers_asr.FAMILIES.keys() >= {"canary", "qwen3_asr"}
