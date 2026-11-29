"""Tests for the whisper-transformers ASR type, on a fake decoder: no weights, no torch."""

import sys

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.asr import build_asr
from paribus.engine.features.whisper_transformers_asr import (
    Loaded,
    Piece,
    WhisperTransformersAsr,
    WhisperTransformersConfig,
)


def _asr(**fields: object) -> tuple[WhisperTransformersAsr, list[tuple[int, str | None]]]:
    """An ASR whose decoder returns two pieces, the last one left open, and logs calls."""
    calls: list[tuple[int, str | None]] = []

    def decode(samples: Samples, language: str | None) -> list[Piece]:
        """Two pieces of text; Whisper left the end of the second one open."""
        calls.append((samples.shape[0], language))
        return [(0.0, 1.0, " Hola "), (1.0, None, " mundo"), (1.5, 1.6, "  ")]

    loaded = Loaded(decode, {"framework": "transformers"}, {"num_beams": 1, "max_length": 448})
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
