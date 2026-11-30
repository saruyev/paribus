"""Tests for the ASR protocol helpers: languages, channels and the registry."""

from collections.abc import Iterator, Sequence

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features import asr as asr_module
from paribus.engine.features.asr import (
    AsrConfig,
    build_asr,
    check_language,
    register_asr,
    transcribe_channels,
)
from paribus.engine.types import Transcript


class _EchoConfig(AsrConfig):
    """Settings of a fake model; it has none of its own."""


class _Echo:
    """A fake model: says how many frames it heard, and in which language."""

    sample_rate = 8000

    def __init__(self, config: _EchoConfig, forces: bool = True) -> None:
        """Keep the config and whether the language can be forced."""
        self._config = config
        self._forces = forces

    @property
    def languages(self) -> Sequence[str]:
        """The configured languages."""
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        """As constructed."""
        return self._forces

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Transcribe each channel at 8 kHz."""
        check_language(self, language)
        return transcribe_channels(audio, self.sample_rate, self._one, language)

    def runtime(self) -> dict[str, str]:
        """No real framework."""
        return {"framework": "echo"}

    def settings(self) -> dict[str, object]:
        """The options as given, and a default of its own."""
        return {"beam_size": 1} | self._config.options

    def close(self) -> None:
        """Nothing to free."""

    def _one(self, samples: Samples, language: str | None) -> Transcript:
        """One channel: its frame count and the language asked for."""
        return Transcript(text=f"{samples.shape[0]} {language or 'auto'}")


@pytest.fixture(autouse=True)
def _restored() -> Iterator[None]:
    """Leave the registry as it was."""
    with asr_module.ASRS.restored():
        yield


def _echo(forces: bool = True) -> _Echo:
    """A fake model that knows English and French."""
    return _Echo(_EchoConfig(type="echo", languages=["EN", "fr"]), forces)


def test_every_channel_is_transcribed_at_the_model_rate() -> None:
    """A stereo 16 kHz second becomes two 8 kHz transcripts; the audio is not changed."""
    audio = AudioData(samples=np.zeros((2, 16000), dtype=np.float32), sample_rate=16000)
    texts = [t.text for t in _echo().transcribe(audio, "fr")]
    assert texts == ["8000 fr", "8000 fr"]
    assert audio.samples.shape == (2, 16000)


def test_languages_are_normalized_and_checked() -> None:
    """`EN` is `en`; Spanish is refused before anything runs."""
    model = _echo()
    assert list(model.languages) == ["en", "fr"]
    check_language(model, None)
    check_language(model, "en")
    with pytest.raises(ValueError, match="does not transcribe 'es'"):
        check_language(model, "es")


def test_a_model_that_cannot_be_told_the_language_refuses_one() -> None:
    """Asking it would silently be ignored, so it is an error instead."""
    with pytest.raises(ValueError, match="cannot be told the language"):
        check_language(_echo(forces=False), "en")


def test_a_config_must_declare_languages() -> None:
    """A model with no declared languages could never be checked."""
    with pytest.raises(ValidationError, match="languages"):
        _EchoConfig(type="echo", languages=[])


def test_registered_types_are_built_from_yaml_settings() -> None:
    """A plugin type builds by `type`, and its label defaults to it."""
    register_asr("echo", _EchoConfig, _Echo)
    model = build_asr({"type": "echo", "languages": ["en"]})
    assert list(model.languages) == ["en"]
    tuned = build_asr({"type": "echo", "languages": ["en"], "options": {"beam_size": 5}})
    assert tuned.settings() == {"beam_size": 5}
    assert _EchoConfig(type="echo", languages=["en"]).label == "echo"
    with pytest.raises(ValueError, match="already registered"):
        register_asr("echo", _EchoConfig, _Echo)


def test_a_language_yaml_read_as_false_is_refused_with_the_fix() -> None:
    """Unquoted `no` is false in YAML; the error says to quote it."""
    raw = yaml.safe_load("type: echo\nlanguages: [en, no]\n")
    with pytest.raises(ValidationError, match="quote the codes"):
        AsrConfig.model_validate(raw)
