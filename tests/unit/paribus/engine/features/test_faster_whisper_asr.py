"""Tests for the faster-whisper ASR type, on a fake model: no weights, no framework."""

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.asr import build_asr
from paribus.engine.features.faster_whisper_asr import (
    FasterWhisperAsr,
    FasterWhisperConfig,
    Loaded,
)


@dataclass
class _Options:
    """What faster-whisper reports it applied: tokens expanded from `[-1]`."""

    beam_size: int
    suppress_tokens: tuple[int, ...] = (1, 2, 7)


class _Fake:
    """Answers one segment with two words and remembers how it was called."""

    def __init__(self) -> None:
        """Nothing called yet."""
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: Samples, **kwargs: Any) -> tuple[Iterable[Any], Any]:
        """Record the call; return a lazy segment list and the info."""
        self.calls.append({"frames": audio.shape[0]} | kwargs)
        words = [
            SimpleNamespace(word=" Bonjour", start=0.0, end=0.4, probability=0.9),
            SimpleNamespace(word=" monde", start=0.4, end=0.8, probability=0.7),
        ]
        segment = SimpleNamespace(
            text=" Bonjour monde ",
            start=0.0,
            end=0.8,
            words=words,
            avg_logprob=-0.2,
            compression_ratio=1.1,
            no_speech_prob=0.01,
            temperature=0.0,
        )
        info = SimpleNamespace(
            language="jw",
            language_probability=0.98,
            transcription_options=_Options(kwargs["beam_size"]),
        )
        return iter([segment]), info


def _asr(**fields: Any) -> tuple[FasterWhisperAsr, _Fake]:
    """A faster-whisper ASR on the fake model, with the framework defaults it would have."""
    fake = _Fake()
    loaded = Loaded(fake, {"framework": "faster-whisper"}, {"beam_size": 5, "patience": 1})
    return FasterWhisperAsr(FasterWhisperConfig(**fields), loaded), fake


def test_a_channel_becomes_text_segments_words_and_signals() -> None:
    """Text is trimmed, signals keep faster-whisper's names, audio goes in at 16 kHz."""
    asr, fake = _asr()
    audio = AudioData(samples=np.zeros((1, 8000), dtype=np.float32), sample_rate=8000)

    [transcript] = asr.transcribe(audio, "fr")

    assert transcript.text == "Bonjour monde"
    assert transcript.signals == {"language_probability": pytest.approx(0.98)}
    [segment] = transcript.segments or []
    assert segment.signals["no_speech_prob"] == pytest.approx(0.01)
    assert [w.text for w in segment.words or []] == ["Bonjour", "monde"]
    assert fake.calls[0]["frames"] == 16000
    assert fake.calls[0]["language"] == "fr"


def test_fields_and_options_reach_the_framework() -> None:
    """A field changes its argument; an option no field describes is passed as it is."""
    asr, fake = _asr(beam_size=1, vad_filter=True, options={"hotwords": "paribus"})
    asr.transcribe(AudioData(samples=np.zeros((1, 160), dtype=np.float32), sample_rate=16000))

    call = fake.calls[0]
    assert (call["beam_size"], call["vad_filter"], call["hotwords"]) == (1, True, "paribus")
    assert call["language"] is None


def test_settings_include_the_framework_defaults_nobody_set() -> None:
    """`patience` is no field and no option, yet it was applied, so it is reported."""
    asr, _ = _asr(beam_size=2)
    settings = asr.settings()
    assert settings["patience"] == 1
    assert settings["beam_size"] == 2


def test_javanese_is_asked_for_in_whisper_s_own_code() -> None:
    """Whisper calls it `jw`; we call it `jv`."""
    asr, fake = _asr()
    asr.transcribe(AudioData(samples=np.zeros((1, 160), dtype=np.float32), sample_rate=16000), "jv")
    assert fake.calls[0]["language"] == "jw"


def test_the_detected_language_is_reported_in_iso_codes() -> None:
    """Whisper says `jw`; the transcript says `jv`."""
    asr, _ = _asr()
    audio = AudioData(samples=np.zeros((1, 160), dtype=np.float32), sample_rate=16000)
    [transcript] = asr.transcribe(audio)
    assert transcript.language == "jv"


def test_the_type_is_registered_and_knows_whisper_s_languages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the framework installed, building it says which extra to install."""
    config = FasterWhisperConfig()
    assert "zh" in config.languages and "jv" in config.languages
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError, match="paribus\\[faster-whisper\\]"):
        build_asr({"type": "faster-whisper"})


def test_a_closed_model_refuses_to_transcribe() -> None:
    """Its weights are gone, so it says so instead of failing somewhere inside."""
    asr, _ = _asr()
    asr.close()
    with pytest.raises(RuntimeError, match="closed"):
        asr.transcribe(AudioData(samples=np.zeros((1, 160), dtype=np.float32), sample_rate=16000))


def test_settings_take_what_the_framework_reports_it_applied() -> None:
    """After a call, `[-1]` shows as the tokens faster-whisper actually suppressed."""
    asr, _ = _asr(options={"suppress_tokens": [-1]})
    asr.transcribe(AudioData(samples=np.zeros((1, 160), dtype=np.float32), sample_rate=16000))
    assert asr.settings()["suppress_tokens"] == (1, 2, 7)
