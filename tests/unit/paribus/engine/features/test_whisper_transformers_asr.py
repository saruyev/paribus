"""Tests for the whisper-transformers ASR type, on a fake decoder: no weights, no torch."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.asr import build_asr
from paribus.engine.features.whisper_transformers_asr import (
    Decoded,
    Loaded,
    WhisperTransformersAsr,
    WhisperTransformersConfig,
    chunk_language,
    decoded_pieces,
    detect_language,
)


def _asr(**fields: object) -> tuple[WhisperTransformersAsr, list[tuple[int, str | None]]]:
    """An ASR whose decoder returns two pieces, the last one left open, and logs calls."""
    calls: list[tuple[int, str | None]] = []

    def decode(samples: Samples, language: str | None) -> Decoded:
        """Two pieces of text, the second left open; told nothing, Javanese at 70%."""
        calls.append((samples.shape[0], language))
        pieces = [(0.0, 1.0, " Hola "), (1.0, None, " mundo"), (1.5, 1.6, "  ")]
        return Decoded(pieces, language) if language else Decoded(pieces, "jw", 0.7)

    defaults = {"num_beams": None, "temperature": None, "max_length": 448}
    loaded = Loaded(decode, {"framework": "transformers"}, defaults)
    config = WhisperTransformersConfig.model_validate(fields)
    return WhisperTransformersAsr(config, loaded), calls


def _audio(frames: int = 32000, rate: int = 16000) -> AudioData:
    """Silent mono audio."""
    return AudioData(samples=np.zeros((1, frames), dtype=np.float32), sample_rate=rate)


def test_pieces_become_segments_an_open_end_closing_at_the_clip_end() -> None:
    """Text is trimmed, empty pieces dropped, and an open end set to the clip's length."""
    asr, calls = _asr()
    [transcript] = asr.transcribe(_audio(frames=16000, rate=8000), "jv")

    assert transcript.text == "Hola mundo"
    ends = [segment.end for segment in transcript.segments or []]
    assert ends == [1.0, pytest.approx(2.0)]
    assert transcript.signals == {}
    assert calls == [(32000, "jw")]


def test_the_language_comes_back_in_iso_with_its_probability_when_detected() -> None:
    """Whisper's `jw` is Javanese, `jv`; a detected language carries how sure it was."""
    asr, _ = _asr()
    [told] = asr.transcribe(_audio(), "jv")
    [detected] = asr.transcribe(_audio())
    assert (told.language, told.signals) == ("jv", {})
    assert (detected.language, detected.signals) == ("jv", {"language_probability": 0.7})


class _Logits:
    """What a Whisper forward pass returns, as far as language detection reads it."""

    def __init__(self, logits: object) -> None:
        """Keep the logits."""
        self.logits = logits


class _Whisper:
    """A fake Whisper whose one decoder step favours Spanish over English."""

    def __init__(self) -> None:
        """Language tokens 5 (en) and 7 (es); start token 1."""
        self.generation_config = SimpleNamespace(
            decoder_start_token_id=1, lang_to_id={"<|en|>": 5, "<|es|>": 7}
        )
        self.seen: dict[str, object] = {}

    def __call__(self, **inputs: object) -> _Logits:
        """Logits over 10 tokens: es high, en lower, a non-language token highest."""
        import torch

        self.seen = inputs
        logits = torch.zeros(1, 1, 10)
        logits[0, -1, 5], logits[0, -1, 7], logits[0, -1, 9] = 0.0, float(np.log(3.0)), 50.0
        return _Logits(logits)


def test_detection_keeps_the_softmax_over_language_tokens_only() -> None:
    """Non-language tokens do not count; only the first 30 s are read, after the start."""
    torch = pytest.importorskip("torch")
    model = _Whisper()
    code, probability = detect_language(model, torch.zeros(1, 128, 4500))
    assert (code, probability) == ("es", pytest.approx(0.75))
    assert model.seen["input_features"].shape[-1] == 3000  # type: ignore[attr-defined]
    assert model.seen["decoder_input_ids"].tolist() == [[1]]  # type: ignore[attr-defined]


def test_the_pipeline_s_language_name_becomes_whisper_s_code() -> None:
    """The first chunk that names a language decides; none named is None."""
    pytest.importorskip("transformers")
    chunks = [{"text": "", "language": None}, {"text": "hola", "language": "spanish"}]
    assert chunk_language(chunks) == "es"
    assert chunk_language([{"text": "x"}]) is None


def test_unset_fields_are_left_to_the_model_s_generation_config() -> None:
    """None means "as transformers would"; set fields and options are passed on."""
    config = WhisperTransformersConfig(num_beams=5, temperature=[0.0, 0.4], options={"x": 1})
    assert config.generation() == {"num_beams": 5, "temperature": (0.0, 0.4), "x": 1}
    assert WhisperTransformersConfig().generation() == {}


def test_settings_show_the_defaults_and_the_chunking_only_when_chunked() -> None:
    """The model's own defaults are reported, overridden by what the config sets."""
    asr, _ = _asr(num_beams=4)
    assert asr.settings()["num_beams"] == 4
    assert asr.settings()["max_length"] == 448
    assert "chunk_length_s" not in asr.settings()
    chunked, _ = _asr(long_form="chunked", batch_size=8)
    assert chunked.settings()["batch_size"] == 8
    assert chunked.settings()["long_form"] == "chunked"


def test_a_closed_model_refuses_to_transcribe() -> None:
    """Its weights are gone, so it says so."""
    asr, _ = _asr()
    asr.close()
    with pytest.raises(RuntimeError, match="closed"):
        asr.transcribe(_audio())


def test_without_transformers_the_error_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """The type is registered; building it without the framework says what to install."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="paribus\\[whisper-transformers\\]"):
        build_asr({"type": "whisper-transformers"})


def test_decoded_offsets_become_pieces_and_no_timestamps_one_open_piece() -> None:
    """The shape transformers 5.24 `decode` gives for one sequence, with and without times."""
    timed = {"text": " a b", "offsets": [{"text": " a", "timestamp": (0.0, 1.2)}]}
    assert decoded_pieces(timed) == [(0.0, 1.2, " a")]
    assert decoded_pieces({"text": " a b", "offsets": []}) == [(0.0, None, " a b")]


def test_settings_report_effective_values_not_the_config_s_nones() -> None:
    """None in the generation config is greedy decoding at temperature 0, with timestamps.

    The pipeline's stride defaults to a sixth of the chunk.
    """
    asr, _ = _asr(long_form="chunked")
    settings = asr.settings()
    assert (settings["num_beams"], settings["temperature"]) == (1, 0.0)
    assert settings["return_timestamps"] is True
    assert settings["stride_length_s"] == pytest.approx(5.0)
