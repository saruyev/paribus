"""Tests for the VAD protocol registry: registering and building VADs from settings."""

from collections.abc import Iterator

import numpy as np
import pytest
from pydantic import ValidationError

from paribus.engine.audio import AudioData
from paribus.engine.features import vad as vad_module
from paribus.engine.features.vad import (
    SileroConfig,
    Span,
    Vad,
    VadConfig,
    WebRtcConfig,
    build_vad,
    frames_to_spans,
    per_channel,
    register_vad,
    union,
)


class _FixedConfig(VadConfig):
    """Settings of a fake VAD that always reports the same span."""

    end: float = 1.0


class _FixedVad:
    """A fake VAD: speech from 0 to `config.end`, whatever the audio."""

    def __init__(self, config: _FixedConfig) -> None:
        """Keep the config."""
        self.config = config

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the one configured span on every channel."""
        return [[(0.0, self.config.end)] for _ in audio.samples]


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    """Give each test the registry as it was, so test types never leak."""
    saved = dict(vad_module._VAD_TYPES)
    yield
    vad_module._VAD_TYPES.clear()
    vad_module._VAD_TYPES.update(saved)


def test_build_vad_validates_and_builds() -> None:
    """A registered type is built from its settings."""
    register_vad("fixed", _FixedConfig, _FixedVad)
    vad: Vad = build_vad({"type": "fixed", "end": 2.5})
    audio = AudioData(np.zeros((1, 16000), dtype=np.float32), 16000)
    assert vad.speech(audio) == [[(0.0, 2.5)]]


def test_register_vad_rejects_duplicates() -> None:
    """A type cannot be registered twice."""
    register_vad("fixed", _FixedConfig, _FixedVad)
    with pytest.raises(ValueError, match="already registered"):
        register_vad("fixed", _FixedConfig, _FixedVad)


def test_build_vad_needs_known_type() -> None:
    """A missing or unknown type is an error that lists the known ones."""
    register_vad("fixed", _FixedConfig, _FixedVad)
    with pytest.raises(ValueError, match="needs a 'type'"):
        build_vad({})
    with pytest.raises(ValueError, match="known: fixed"):
        build_vad({"type": "nope"})


def test_build_vad_rejects_unknown_keys() -> None:
    """A typo in a setting fails before the VAD is built."""
    register_vad("fixed", _FixedConfig, _FixedVad)
    with pytest.raises(ValidationError):
        build_vad({"type": "fixed", "edn": 2.0})


def test_label_prefers_name() -> None:
    """Reports show the name when set, else the type."""
    assert VadConfig(type="silero").label == "silero"
    assert VadConfig(type="silero", name="silero-t0.3").label == "silero-t0.3"


def test_frames_to_spans_keeps_full_precision() -> None:
    """Frame positions become seconds without rounding."""
    assert frames_to_spans([(160, 8016)], 16000) == [(0.01, 0.501)]


def test_silero_config_checks_ranges() -> None:
    """A threshold outside (0, 1) or a negative duration is rejected."""
    assert SileroConfig().threshold == 0.5
    with pytest.raises(ValidationError):
        SileroConfig(threshold=1.0)
    with pytest.raises(ValidationError):
        SileroConfig(min_silence_ms=-1)


def test_webrtc_config_checks_ranges() -> None:
    """Aggressiveness is 0-3 and frames are 10, 20 or 30 ms."""
    assert WebRtcConfig().frame_ms == 30
    with pytest.raises(ValidationError):
        WebRtcConfig(aggressiveness=4)
    with pytest.raises(ValidationError):
        WebRtcConfig(frame_ms=25)  # type: ignore[arg-type]


def test_per_channel_runs_each_channel_on_a_resampled_copy() -> None:
    """Two channels at 8 kHz: the detector sees each one at 16 kHz; the input is untouched."""
    samples = np.zeros((2, 8000), dtype=np.float32)
    samples[1] = 0.5
    audio = AudioData(samples, 8000)
    seen: list[int] = []

    def detect(channel: np.ndarray) -> list[Span]:
        """Record the channel length and call it speech if it is not silent."""
        seen.append(len(channel))
        return [(0.0, 1.0)] if np.abs(channel).max() > 0 else []

    assert per_channel(audio, 16000, detect) == [[], [(0.0, 1.0)]]
    assert seen == [16000, 16000]
    assert audio.sample_rate == 8000
    assert audio.samples.shape == (2, 8000)


def test_union_joins_channels() -> None:
    """Speech on any channel counts; overlapping and touching spans become one."""
    assert union([[(0.0, 1.0), (3.0, 4.0)], [(0.5, 2.0), (4.0, 5.0)]]) == [(0.0, 2.0), (3.0, 5.0)]
    assert union([[], []]) == []
